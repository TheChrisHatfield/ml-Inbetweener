"""CPU-only tests for the body fine-tune fixes (warm start, released normaliser, fp32 option, validation purge, preprocessor
folder filter, mirror augmentation). No GPU, no downloads: the clips are generated here.

Run from the repository root:  python -m pytest tests -q
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import synthetic_bvh  # noqa: E402
from core.bvh_io import forward_kinematics, rot6d_to_mat  # noqa: E402
from training import mirror_augment  # noqa: E402
from training.synthetic_data import build_mirror_tables, mirror_batch_x_gpu  # noqa: E402
from training.train import style_norm_stats_from_meta  # noqa: E402

NAMES = synthetic_bvh.NAMES
PARENTS = synthetic_bvh.PAR
OFFSETS = np.array([synthetic_bvh.off(n) for n in NAMES], dtype=np.float32) * 0.01
FEET = [NAMES.index(n) for n in ("RightAnkle", "RightToe", "LeftAnkle", "LeftToe")]


def run_py(args, cwd=ROOT):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable] + args, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, (r.stdout[-1500:], r.stderr[-1500:])
    return r.stdout + r.stderr


# --------------------------------------------------------------------------- mirror augmentation

def _random_clip(B=5, N=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    J = len(NAMES)
    aa = torch.randn(B, N, J, 3, generator=g) * 0.5
    r = rot6d_from_axis_angle(aa)
    root = torch.randn(B, N, 3, generator=g) * 0.3
    contacts = (torch.rand(B, N, 4, generator=g) > 0.5).float()
    x = torch.cat([root, r.reshape(B, N, 6 * J), contacts], dim=-1)
    sig = torch.randn(B, N, 17, generator=g)
    return x, sig, root, r


def rot6d_from_axis_angle(aa):
    th = aa.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    k = aa / th
    K = torch.zeros(*aa.shape[:-1], 3, 3)
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    I = torch.eye(3).expand(*aa.shape[:-1], 3, 3)
    R = I + torch.sin(th)[..., None] * K + (1 - torch.cos(th))[..., None] * (K @ K)
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def test_mirror_tables_equal_upstream_and_are_an_involution():
    j, c = mirror_augment.build_tables(NAMES, FEET)
    uj, uc = build_mirror_tables(NAMES, FEET, torch.device("cpu"))
    assert torch.equal(j, uj) and torch.equal(c, uc)
    jl = j.tolist()
    assert all(jl[jl[i]] == i for i in range(len(jl)))
    assert NAMES[jl[NAMES.index("LeftElbow")]] == "RightElbow" and jl[0] == 0
    assert c.tolist() == [2, 3, 0, 1]


@pytest.mark.parametrize("prob", [1.0, 0.5])
def test_mirror_batch_equals_upstream_bit_for_bit(prob):
    x, sig, *_ = _random_clip()
    j, c = mirror_augment.build_tables(NAMES, FEET)
    torch.manual_seed(7)
    ux, usig = mirror_batch_x_gpu(x, sig, j, c, mirror_prob=prob)
    torch.manual_seed(7)
    ox, osig = mirror_augment.mirror_batch(x, sig, j, c, prob=prob)
    assert torch.equal(ux, ox) and torch.equal(usig, osig)
    if prob == 1.0:
        assert not torch.equal(ox, x)


def test_mirror_is_off_at_prob_zero_and_does_not_modify_inputs():
    x, sig, *_ = _random_clip()
    x0, s0 = x.clone(), sig.clone()
    j, c = mirror_augment.build_tables(NAMES, FEET)
    ox, osig = mirror_augment.mirror_batch(x, sig, j, c, prob=0.0)
    assert ox is x and osig is sig
    mirror_augment.mirror_batch(x, sig, j, c, prob=1.0)
    assert torch.equal(x, x0) and torch.equal(sig, s0)


def test_mirror_round_trip_and_forward_kinematics_equivariance():
    x, sig, root, r6 = _random_clip()
    B, N, J = root.shape[0], root.shape[1], len(NAMES)
    j, c = mirror_augment.build_tables(NAMES, FEET)
    mx, ms = mirror_augment.mirror_batch(x, sig, j, c, prob=1.0)
    xx, ss = mirror_augment.mirror_batch(mx, ms, j, c, prob=1.0)
    assert (xx - x).abs().max() < 1e-6 and (ss - sig).abs().max() < 1e-6
    offsets = torch.tensor(OFFSETS)
    wp, _ = forward_kinematics(root, rot6d_to_mat(r6), PARENTS, offsets)
    wpm, _ = forward_kinematics(mx[..., :3], rot6d_to_mat(mx[..., 3:3 + 6 * J].reshape(B, N, J, 6)), PARENTS, offsets)
    ref = wp[:, :, j.tolist(), :] * torch.tensor([-1.0, 1.0, 1.0])
    assert (wpm - ref).abs().max() < 1e-5


def test_rig_symmetry_check_detects_a_perturbed_rig():
    assert mirror_augment.check_rig_mirror_symmetry(NAMES, OFFSETS) == []
    bad = OFFSETS.copy()
    bad[NAMES.index("LeftElbow"), 0] += 0.02
    flagged = mirror_augment.check_rig_mirror_symmetry(NAMES, bad)
    assert "LeftElbow" in flagged and "RightElbow" in flagged


# --------------------------------------------------------------------------- style statistics from the released metadata

def _fake_meta(pkg, knots=24):
    sn = {
        "axis_names": [f"a{i}" for i in range(12)],
        "speed_residualized_mask": [i % 2 == 0 for i in range(12)],
        "speed_knots": np.linspace(0.0, 4.0, knots).tolist(),
        "baseline_mean": np.full((knots, 12), 0.25).tolist(),
        "baseline_std": np.full((knots, 12), 1.5).tolist(),
        "clip_z": 3.0,
    }
    return {
        "mean": (pkg["mean"] + 0.1).tolist(),
        "std": (pkg["std"] * 1.1 + 0.01).tolist(),
        "style_norm_stats": sn,
        "style_presets": {"Released": {"x": 1.0}},
    }


def test_style_norm_stats_from_meta_gives_tensors():
    sn = style_norm_stats_from_meta(_fake_meta({"mean": torch.zeros(3), "std": torch.ones(3)}))
    assert sn["speed_knots"].shape == (24,) and sn["baseline_mean"].shape == (24, 12)
    assert sn["speed_residualized_mask"].dtype == torch.bool and sn["clip_z"] == 3.0


# --------------------------------------------------------------------------- preprocessor and trainer (tiny, CPU)

@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("body_ft")


def _preprocess(data_dir, out_pt, extra=()):
    return run_py(["-m", "dataset.preprocess_locomotion_data", "--data_dir", str(data_dir), "--out_pt", str(out_pt),
                   "--100styles", "ALL", "--lafan_mode", "none", "--sfu_mode", "none", "--cmu_mode", "none", "--accad_mode", "none",
                   "--window", "60", "--stride", "10", *extra])


@pytest.fixture(scope="module")
def package(work):
    # the data folder sits under a parent called "cmu": the old filter looked at ABSOLUTE path parts and would skip the clip
    d = work / "cmu" / "data"
    synthetic_bvh.write(d / "Neutral_FW.bvh", frames=700)
    out = work / "pkg.pt"
    log = _preprocess(d, out)
    return {"data_dir": d, "pt": out, "log": log}


def test_preprocessor_ignores_parent_folder_names(package):
    assert "Matched 1 100STYLE" in package["log"], package["log"][-800:]


def test_validation_purge_removes_overlapping_training_windows(package, work):
    purged = int(re.search(r"\[Val Purge\] Dropped (\d+)", package["log"]).group(1))
    assert purged > 0
    pkg = torch.load(package["pt"], weights_only=False)
    out2 = work / "pkg_keep.pt"
    log2 = _preprocess(package["data_dir"], out2, ["--keep_val_overlap"])
    assert "[Val Purge]" not in log2
    kept = torch.load(out2, weights_only=False)
    assert int(kept["is_val"].sum()) == int(pkg["is_val"].sum())
    assert int((~kept["is_val"]).sum()) == int((~pkg["is_val"]).sum()) + purged


def train(pkg_pt, out_dir, *extra, epochs=2):
    return run_py(["-m", "training.train", "--data_pt", str(pkg_pt), "--out_dir", str(out_dir), "--epochs", str(epochs),
                   "--batch_size", "8", "--d_model", "32", "--n_layers", "1", "--n_heads", "2", "--val_every", "1",
                   "--min_frames", "16", "--device", "cpu", *extra])


def val_losses(log):
    return [float(v) for v in re.findall(r"\| val=([0-9.]+)", log)]


def test_same_seed_gives_identical_runs(package, work):
    a = train(package["pt"], work / "seed_a", "--seed", "3")
    b = train(package["pt"], work / "seed_b", "--seed", "3")
    assert val_losses(a) == val_losses(b) and len(val_losses(a)) == 2


def test_precision_fp32_is_accepted_and_reported_off_on_cpu(package, work):
    log = train(package["pt"], work / "fp32", "--precision", "fp32", "--seed", "1", epochs=1)
    assert "amp=off" in log


def test_stock_meta_replaces_normaliser_and_style_statistics(package, work):
    pkg = torch.load(package["pt"], weights_only=False)
    meta = _fake_meta(pkg, knots=24)
    assert len(pkg["style_norm_stats"]["speed_knots"]) != 24  # the package fit has its own knots
    meta_path = work / "model_meta.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    log = train(package["pt"], work / "stock", "--stock_meta", str(meta_path), "--seed", "1", epochs=1)
    assert "[StockStats] replaced package mean/std" in log and "[StockStats] replaced style_norm_stats (24 speed knots)" in log
    ck = torch.load(work / "stock" / "latest.pt", weights_only=False)
    assert torch.allclose(ck["mean"], torch.tensor(meta["mean"], dtype=ck["mean"].dtype))
    std_expected = torch.tensor(meta["std"], dtype=ck["std"].dtype)
    assert torch.allclose(ck["std"][3 + 6 * len(NAMES):], std_expected[3 + 6 * len(NAMES):])  # un-floored tail untouched
    assert len(ck["style_norm_stats"]["speed_knots"]) == 24
    assert ck["style_presets"] == {"Released": {"x": 1.0}}
    # without the flag the package's own statistics are kept
    plain = torch.load(work / "seed_a" / "latest.pt", weights_only=False)
    assert len(plain["style_norm_stats"]["speed_knots"]) != 24


def test_init_ckpt_warm_start_and_resume_semantics(package, work):
    first = work / "first"
    train(package["pt"], first, "--seed", "1", epochs=2)
    # --resume on a finished checkpoint trains nothing and says so
    log = train(package["pt"], work / "resumed", "--resume", str(first / "latest.pt"), epochs=2)
    assert "nothing to train" in log
    # --resume with a longer schedule stretches the stored cosine instead of keeping the old T_max
    log = train(package["pt"], work / "resumed2", "--resume", str(first / "latest.pt"), "--seed", "1", epochs=4)
    assert "scheduler T_max 2 -> 4" in log
    # --init_ckpt loads weights only and trains from epoch 1 with a fresh schedule
    log = train(package["pt"], work / "warm", "--init_ckpt", str(first / "best.pt"), "--seed", "1", epochs=2)
    assert "[Init] loaded weights" in log and "Epoch 001" in log and "Epoch 002" in log
    # the warm start begins from the trained weights, not from random ones
    cold = val_losses(train(package["pt"], work / "cold", "--seed", "1", epochs=1))[0]
    warm1 = val_losses(train(package["pt"], work / "warm1", "--init_ckpt", str(first / "best.pt"), "--seed", "1", epochs=1))[0]
    assert warm1 < cold


def test_init_ckpt_and_resume_are_mutually_exclusive(package, work):
    r = subprocess.run([sys.executable, "-m", "training.train", "--data_pt", str(package["pt"]), "--out_dir", str(work / "x"),
                        "--epochs", "1", "--device", "cpu", "--init_ckpt", "a.pt", "--resume", "b.pt"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "not both" in r.stderr
