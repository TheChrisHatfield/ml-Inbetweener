import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.bvh_io import (
    BVHData,
    canonicalize_clip,
    compute_foot_contacts,
    forward_kinematics,
    mat_to_rot6d,
    read_bvh,
    rot6d_to_mat,
    write_bvh,
)
from core.motion_style import (
    FAST_FORWARD_STYLES,
    FRAME_SIGNAL_NAMES,
    STYLE_AXIS_NAMES,
    THEATRICAL_OUTLIER_STYLES,
    aggregate_per_frame_style_features,
    aggregate_raw_style_features,
    compute_rest_leg_length,
    compute_style_presets,
    extract_clip_frame_signals,
    fit_style_norm_stats,
    normalize_style_features,
    resolve_skeleton_groups,
)
from dataset.retarget_accad import (
    classify_accad_clip,
    is_accad_skeleton,
    retarget_accad_to_100style,
)
from dataset.retarget_cmu import (
    classify_cmu_clip,
    is_cmu_skeleton,
    load_cmu_descriptions,
    retarget_cmu_to_100style,
)
from dataset.retarget_lafan import (
    is_lafan_locomotion_file,
    is_lafan_skeleton,
    retarget_lafan_to_100style,
)
from dataset.retarget_sfu import (
    is_sfu_skeleton,
    retarget_sfu_to_100style,
)

DEFAULT_STYLES = [
    "Neutral", "Crouched", "Heavy", "Depressed", "Drunk", "Zombie",
    "Angry", "Proud", "Old", "BentForward", "Strutting",
]


def load_frame_cuts(csv_path: Path) -> Dict[Tuple[str, str], Tuple[int, int]]:
    """Parses 100STYLE Frame_Cuts.csv into {(style_lower, movement_upper): (start, stop)}."""
    cuts: Dict[Tuple[str, str], Tuple[int, int]] = {}
    if not csv_path.exists():
        print(f"[WARN] {csv_path} not found. Clips will NOT be trimmed.")
        return cuts

    with csv_path.open("r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        column_names = reader.fieldnames or []
        style_col = next((col for col in column_names if "style" in col.lower()), column_names[0])

        # Detect movement prefixes like FW_START / FW_STOP (or _END)
        movement_col_pairs: Dict[str, Tuple[str, str]] = {}
        for col_name in column_names:
            col_upper = col_name.strip().upper()
            if col_upper.endswith("_START"):
                movement = col_upper[:-6]
                stop_col = next(
                    (
                        candidate
                        for candidate in column_names
                        if candidate.strip().upper() in (f"{movement}_STOP", f"{movement}_END")
                    ),
                    None,
                )
                if stop_col:
                    movement_col_pairs[movement] = (col_name, stop_col)

        print(f"[Frame_Cuts] Style column: '{style_col}', Movements found: {sorted(movement_col_pairs.keys())}")
        for row in reader:
            style_key = row[style_col].strip().lower()
            for movement, (start_col, end_col) in movement_col_pairs.items():
                start_str, end_str = row.get(start_col, "").strip(), row.get(end_col, "").strip()
                if start_str and end_str and start_str.upper() != "N/A" and end_str.upper() != "N/A":
                    try:
                        start_frame, end_frame = int(float(start_str)), int(float(end_str))
                        if end_frame > start_frame:
                            cuts[(style_key, movement)] = (start_frame, end_frame)
                    except ValueError:
                        pass
    return cuts


def find_joint_indices(joint_names: List[str], keywords: Tuple[str, ...]) -> List[int]:
    return [
        joint_idx
        for joint_idx, joint_name in enumerate(joint_names)
        if any(keyword in joint_name.lower() for keyword in keywords)
    ]


def build_lr_swap_indices(joint_names: List[str]) -> np.ndarray:
    """Returns index permutation swapping every Left* joint with its matching Right* joint."""
    name_to_idx = {name: idx for idx, name in enumerate(joint_names)}
    swap = np.arange(len(joint_names), dtype=np.int64)
    for idx, name in enumerate(joint_names):
        if name.startswith("Left"):
            partner = "Right" + name[4:]
        elif name.startswith("Right"):
            partner = "Left" + name[5:]
        else:
            continue
        if partner in name_to_idx:
            swap[idx] = name_to_idx[partner]
    return swap


def mirror_clip_x(
    root_pos_m: np.ndarray,
    local_rots: np.ndarray,
    lr_swap: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact YZ-plane reflection (x -> -x) for mirror-symmetric Y-up +Z-facing +X-left rigs."""
    m_root = root_pos_m.copy()
    m_root[:, 0] *= -1.0
    m_rots = local_rots[:, lr_swap].copy()
    # M @ R @ M with M = diag(-1, 1, 1) negates off-diagonal row-0 and col-0 entries.
    m_rots[:, :, 0, 1] *= -1.0
    m_rots[:, :, 0, 2] *= -1.0
    m_rots[:, :, 1, 0] *= -1.0
    m_rots[:, :, 2, 0] *= -1.0
    return m_root, m_rots


def _classify_lafan_movement(action_prefix: str) -> str:
    """Buckets LAFAN1 clips into movement categories for balanced training sampling."""
    if action_prefix in ("run", "sprint"):
        return "LAFAN_RUN"
    if action_prefix in ("ground", "fallandgetup", "pushandfall"):
        return "LAFAN_FLOOR"
    if action_prefix in ("jumps", "fight", "fightandsports", "dance", "obstacles", "multipleactions"):
        return "LAFAN_ACTION"
    return "LAFAN_LOCO"


def _classify_sfu_clip(stem: str) -> Tuple[str, str]:
    """Extracts (style_label, movement_label) from an SFU filename like '0007_Crawling001'."""
    action_raw = stem.split("_", 1)[1] if "_" in stem else stem
    action_clean = action_raw.rstrip("0123456789") or action_raw
    action_low = action_clean.lower()
    style_label = f"SFU_{action_clean}"
    if any(k in action_low for k in ("crawl", "yoga", "bridge", "roll", "cartwheel")):
        return style_label, "SFU_FLOOR"
    if any(k in action_low for k in ("jump", "vault", "hop", "kendo", "kirikaeshi", "wushu", "dance", "chacha", "xinjiang", "moonwalk", "balance")):
        return style_label, "SFU_ACTION"
    return style_label, "SFU_LOCO"


def _window_has_elevated_terrain(
    win_wp: np.ndarray,
    foot_indices: List[int],
    fps: float = 30.0,
    elev_thresh_m: float = 0.15,
    static_speed_mps: float = 0.25,
    min_static_frames: int = 6,
    max_airborne_frames: int = 25,
) -> bool:
    """Detects elevated terrain (stairs, boxes, benches) without rejecting low floor poses or flat-ground jumps."""
    min_body_y = win_wp[:, :, 1].min(axis=-1)
    elevated = min_body_y > elev_thresh_m
    if not np.any(elevated):
        return False

    # Condition B: sustained elevation longer than flat-ground human hang-time.
    longest_run = 0
    cur_run = 0
    for is_elev in elevated:
        if is_elev:
            cur_run += 1
            if cur_run > longest_run:
                longest_run = cur_run
        else:
            cur_run = 0
    if longest_run >= max_airborne_frames:
        return True

    # Condition A: stationary foot support while entire body is elevated above the floor.
    foot_pos = win_wp[:, foot_indices, :]
    foot_speed = np.zeros(foot_pos.shape[:2], dtype=np.float32)
    foot_speed[1:] = np.linalg.norm(foot_pos[1:] - foot_pos[:-1], axis=-1) * fps
    foot_speed[0] = foot_speed[1]
    min_foot_speed = foot_speed.min(axis=-1)
    static_elevated_frames = int(np.sum(elevated & (min_foot_speed < static_speed_mps)))
    return static_elevated_frames >= min_static_frames


def _window_has_mocap_glitch(
    win_wp: np.ndarray,
    win_local_rots: np.ndarray,
    max_root_step_m: float = 0.35,
    max_joint_step_m: float = 0.45,
    max_joint_rot_deg: float = 120.0,
) -> bool:
    """Rejects optical mocap windows containing single-frame marker pops, teleports, or solver flips."""
    if len(win_wp) < 2:
        return False
    # 1. Root teleport check (> 0.35 m/frame at 30fps = 10.5 m/s).
    root_step = np.linalg.norm(win_wp[1:, 0] - win_wp[:-1, 0], axis=-1)
    if float(root_step.max()) > max_root_step_m:
        return True
    # 2. Any joint world-position pop (> 0.45 m/frame at 30fps = 13.5 m/s).
    joint_step = np.linalg.norm(win_wp[1:] - win_wp[:-1], axis=-1)
    if float(joint_step.max()) > max_joint_step_m:
        return True
    # 3. Single-frame local joint rotation snap (> max_joint_rot_deg in 1/30s).
    # trace(R_t^T @ R_{t+1}) = 1 + 2 cos(theta)
    rel_trace = np.einsum("fjik,fjik->fj", win_local_rots[:-1], win_local_rots[1:])
    min_cos = float(np.cos(np.deg2rad(max_joint_rot_deg)))
    min_trace = 1.0 + 2.0 * min_cos
    if float(rel_trace.min()) < min_trace:
        return True
    return False


def compute_movement_balanced_mean_std(
    train_motions: torch.Tensor,
    train_movement_ids: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes feature mean & std weighted equally across movement categories.

    Prevents abundant upright locomotion buckets from collapsing vertical/travel std
    and turning floor poses or fast sprints into extreme z-score outliers.
    """
    uniq_m, cnt_m = torch.unique(train_movement_ids, return_counts=True)
    if len(uniq_m) <= 1:
        return train_motions.mean(dim=(0, 1)), train_motions.std(dim=(0, 1))

    w_per_mov = torch.zeros(int(uniq_m.max().item()) + 1, dtype=torch.float64)
    for m_id, cnt in zip(uniq_m.tolist(), cnt_m.tolist()):
        w_per_mov[m_id] = 1.0 / (len(uniq_m) * max(cnt, 1))
    win_w = w_per_mov[train_movement_ids.cpu()]  # (M_train,), sums to 1.0

    # Chunked float64 accumulation to keep peak RAM tiny on large datasets.
    feat_dim = train_motions.shape[-1]
    sum_x = torch.zeros(feat_dim, dtype=torch.float64)
    sum_x2 = torch.zeros(feat_dim, dtype=torch.float64)
    for i in range(0, len(train_motions), 4096):
        chunk = train_motions[i : i + 4096].to(dtype=torch.float64)
        cw = win_w[i : i + 4096].unsqueeze(1)  # (B, 1)
        sum_x += (cw * chunk.mean(dim=1)).sum(dim=0)
        sum_x2 += (cw * (chunk * chunk).mean(dim=1)).sum(dim=0)
    mean = sum_x
    var = (sum_x2 - mean * mean).clamp(min=1e-8)
    return mean.float(), torch.sqrt(var).float()


def run_fk_and_roundtrip_check(bvh: BVHData, scale_to_m: float, debug_out: Path) -> None:
    """Phase 1 Verification: checks 6D->Mat->FK accuracy and BVH export round-trip."""
    sample_root_pos_m = torch.from_numpy(bvh.root_pos[:60] * scale_to_m)
    sample_local_rots = torch.from_numpy(bvh.local_rots[:60])
    offsets_m = torch.from_numpy(bvh.offsets * scale_to_m)
    parents = bvh.parents.tolist()

    world_pos_ref, _ = forward_kinematics(sample_root_pos_m, sample_local_rots, parents, offsets_m)
    local_rots_roundtrip = rot6d_to_mat(mat_to_rot6d(sample_local_rots))
    world_pos_roundtrip, _ = forward_kinematics(sample_root_pos_m, local_rots_roundtrip, parents, offsets_m)
    max_err_mm = (world_pos_ref - world_pos_roundtrip).abs().max().item() * 1000.0
    height_m = (world_pos_ref[0, :, 1].max() - world_pos_ref[0, :, 1].min()).item()
    print(f"[Phase 1 Check] Joints: {len(bvh.joint_names)} | Est. skeleton height: {height_m:.2f} m")
    print(f"[Phase 1 Check] 6D->Mat->FK max position error: {max_err_mm:.4f} mm")
    assert max_err_mm < 0.1, f"FK round-trip error too high: {max_err_mm} mm"

    write_bvh(
        debug_out,
        bvh.header_text,
        bvh.channels,
        bvh.rot_orders,
        (sample_root_pos_m.numpy() / scale_to_m),
        local_rots_roundtrip.numpy(),
        frame_time=bvh.frame_time,
    )
    bvh_back = read_bvh(debug_out)
    world_pos_bvh, _ = forward_kinematics(
        torch.from_numpy(bvh_back.root_pos * scale_to_m),
        torch.from_numpy(bvh_back.local_rots),
        parents,
        offsets_m,
    )
    bvh_err_mm = (world_pos_ref - world_pos_bvh).abs().max().item() * 1000.0
    print(f"[Phase 1 Check] BVH write/read round-trip max FK error: {bvh_err_mm:.4f} mm -> saved {debug_out}")
    assert bvh_err_mm < 1.0, f"BVH round-trip error too high: {bvh_err_mm} mm"


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess and retarget multi-source locomotion BVH datasets (100STYLE, CMU, ACCAD, LAFAN1, SFU) into a unified training .pt."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Root folder containing 100STYLE BVHs & Frame_Cuts.csv (and optional CMU/, ACCAD/, LAFAN1/, SFU/ subfolders)",
    )
    parser.add_argument("--out_pt", type=Path, default=Path("data/locomotion_dataset.pt"))
    parser.add_argument(
        "--100styles",
        "--styles",
        dest="styles_100style",
        nargs="+",
        default=DEFAULT_STYLES,
        help="100STYLE styles to include: ALL, FAST_FORWARD, NONE, or specific style names (default: 11 core styles)",
    )
    parser.add_argument(
        "--100style_movements",
        "--movements",
        dest="movements_100style",
        nargs="+",
        default=None,
        help="Optional 100STYLE movement filter (e.g., FW SW TR1)",
    )
    parser.add_argument(
        "--lafan_dir",
        type=Path,
        default=None,
        help="Optional LAFAN1 BVH folder (auto-detects <data_dir>/LAFAN1 if present)",
    )
    parser.add_argument(
        "--lafan_mode",
        choices=["locomotion", "all", "none"],
        default="all",
        help="Which LAFAN1 clips to include when LAFAN1 folder is present (default: all)",
    )
    parser.add_argument(
        "--sfu_dir",
        type=Path,
        default=None,
        help="Optional SFU Mocap BVH folder (auto-detects <data_dir>/SFU if present)",
    )
    parser.add_argument(
        "--sfu_mode",
        choices=["all", "none"],
        default="all",
        help="Whether to include SFU Mocap BVH clips when SFU folder is present (default: all)",
    )
    parser.add_argument(
        "--cmu_dir",
        type=Path,
        default=None,
        help="Optional CMU BVH folder (auto-detects <data_dir>/CMU if present)",
    )
    parser.add_argument(
        "--cmu_mode",
        choices=["clean", "acrobatic", "all", "none"],
        default="clean",
        help="Which CMU clips to include: clean (flat-ground), acrobatic (floor/jump/action only), all, or none (default: clean)",
    )
    parser.add_argument(
        "--accad_dir",
        type=Path,
        default=None,
        help="Optional ACCAD BVH folder (auto-detects <data_dir>/ACCAD if present)",
    )
    parser.add_argument(
        "--accad_mode",
        choices=["all", "none"],
        default="all",
        help="Whether to include ACCAD Open Motion Project BVH clips when ACCAD folder is present (default: all)",
    )
    parser.add_argument("--window", type=int, default=120, help="Max window length at 30 fps (120 = 4s)")
    parser.add_argument("--stride", type=int, default=30, help="Sliding window stride at 30 fps")
    parser.add_argument(
        "--rare_stride",
        type=int,
        default=10,
        help="Denser sliding window stride at 30 fps for rare floor/jump/SFU clips (default: 10)",
    )
    parser.add_argument(
        "--mirror_rare",
        action="store_true",
        help="Also store offline Left/Right X-mirrored rare windows in .pt (off by default since train.py mirrors on-the-fly)",
    )
    parser.add_argument(
        "--no_glitch_filter",
        action="store_true",
        help="Disable mocap marker-pop / teleport glitch filtering on CMU/ACCAD/SFU windows",
    )
    parser.add_argument(
        "--keep_val_overlap",
        action="store_true",
        help="Upstream behaviour: keep training windows that overlap the validation windows of the same clip (stride < window leaks 75-92 percent of the validation frames into training)",
    )
    parser.add_argument("--scale_to_m", type=float, default=0.01, help="0.01 for cm->m (100STYLE default)")
    args = parser.parse_args()

    cuts = load_frame_cuts(args.data_dir / "Frame_Cuts.csv")
    skip_100style = len(args.styles_100style) == 1 and args.styles_100style[0].lower() == "none"
    include_all_styles = (not skip_100style) and any(s.lower() in ("all", "*") for s in args.styles_100style)
    expanded_styles: List[str] = []
    if not skip_100style:
        for style in args.styles_100style:
            if style.lower() in ("fast_forward", "fast"):
                expanded_styles.extend(FAST_FORWARD_STYLES)
            else:
                expanded_styles.append(style)
    style_lookup = {style.lower(): style for style in expanded_styles}
    movement_filter = {mov.upper() for mov in args.movements_100style} if args.movements_100style else None

    def _resolve_opt_dir(mode: str, explicit_dir: Optional[Path], default_name: str) -> Optional[Path]:
        if mode == "none":
            return None
        cand = explicit_dir if explicit_dir is not None else (args.data_dir / default_name)
        return cand.resolve() if (cand.exists() and cand.is_dir()) else None

    lafan_dir = _resolve_opt_dir(args.lafan_mode, args.lafan_dir, "LAFAN1")
    sfu_dir = _resolve_opt_dir(args.sfu_mode, args.sfu_dir, "SFU")
    cmu_dir = _resolve_opt_dir(args.cmu_mode, args.cmu_dir, "CMU")
    accad_dir = _resolve_opt_dir(args.accad_mode, args.accad_dir, "ACCAD")

    bvh_files = sorted(args.data_dir.rglob("*.bvh"))
    assert bvh_files, f"No .bvh files found under {args.data_dir}"

    selected_files: List[Tuple[Path, str, str, str]] = []  # (path, style_name, movement, source_kind)
    available_styles = set()
    ref_100style_bvh_path: Optional[Path] = None
    for bvh_path in bvh_files:
        if any(part.lower() in ("lafan1", "sfu", "cmu", "accad") for part in bvh_path.relative_to(args.data_dir).parts[:-1]):
            continue
        stem_parts = bvh_path.stem.rsplit("_", 1)
        if len(stem_parts) != 2:
            continue
        if ref_100style_bvh_path is None:
            ref_100style_bvh_path = bvh_path
        if skip_100style:
            continue
        style_raw, movement = stem_parts[0], stem_parts[1].upper()
        available_styles.add(style_raw)
        if include_all_styles or style_raw.lower() in style_lookup:
            if movement_filter is None or movement in movement_filter:
                resolved_style = style_raw if include_all_styles else style_lookup[style_raw.lower()]
                selected_files.append((bvh_path, resolved_style, movement, "100style"))

    num_100style = len(selected_files)
    num_lafan = 0
    if lafan_dir is not None:
        for lf_path in sorted(lafan_dir.rglob("*.bvh")):
            if args.lafan_mode == "locomotion" and not is_lafan_locomotion_file(lf_path):
                continue
            stem_low = lf_path.stem.lower()
            action_prefix = "".join(ch for ch in stem_low.split("_")[0] if not ch.isdigit())
            style_label = f"LAFAN_{action_prefix.capitalize()}"
            mov_label = (
                ("LAFAN_RUN" if action_prefix in ("run", "sprint") else "LAFAN_LOCO")
                if args.lafan_mode == "locomotion"
                else _classify_lafan_movement(action_prefix)
            )
            selected_files.append((lf_path, style_label, mov_label, "lafan"))
            num_lafan += 1

    num_sfu = 0
    if sfu_dir is not None:
        for sfu_path in sorted(sfu_dir.rglob("*.bvh")):
            style_label, mov_label = _classify_sfu_clip(sfu_path.stem)
            selected_files.append((sfu_path, style_label, mov_label, "sfu"))
            num_sfu += 1

    num_cmu = 0
    if cmu_dir is not None:
        cmu_descs = load_cmu_descriptions(cmu_dir)
        for cmu_path in sorted(cmu_dir.rglob("*.bvh")):
            style_label, mov_label, is_excl = classify_cmu_clip(cmu_path.stem, cmu_descs.get(cmu_path.stem, ""))
            if args.cmu_mode in ("clean", "acrobatic") and is_excl:
                continue
            if args.cmu_mode == "acrobatic" and mov_label not in ("CMU_FLOOR", "CMU_JUMP", "CMU_ACTION"):
                continue
            selected_files.append((cmu_path, style_label, mov_label, "cmu"))
            num_cmu += 1

    num_accad = 0
    if accad_dir is not None:
        for accad_path in sorted(accad_dir.rglob("*.bvh")):
            style_label, mov_label = classify_accad_clip(accad_path.stem)
            selected_files.append((accad_path, style_label, mov_label, "accad"))
            num_accad += 1

    if not selected_files:
        raise RuntimeError(
            f"No matching BVHs found. 100styles={args.styles_100style}, found sample: {sorted(available_styles)[:15]}"
        )

    print(
        f"[Discovery] Matched {num_100style} 100STYLE + {num_lafan} LAFAN1 ({args.lafan_mode}) "
        f"+ {num_sfu} SFU ({args.sfu_mode}) + {num_cmu} CMU ({args.cmu_mode}) "
        f"+ {num_accad} ACCAD ({args.accad_mode}) = {len(selected_files)} BVH files across "
        f"{len({s for _, s, _, _ in selected_files})} styles."
    )

    ref_bvh_path = ref_100style_bvh_path if ref_100style_bvh_path is not None else selected_files[0][0]
    ref_bvh = read_bvh(ref_bvh_path)
    run_fk_and_roundtrip_check(ref_bvh, args.scale_to_m, args.out_pt.parent / "phase1_roundtrip_check.bvh")

    parents = ref_bvh.parents.tolist()
    offsets_m = torch.from_numpy(ref_bvh.offsets * args.scale_to_m)
    skel = resolve_skeleton_groups(ref_bvh.joint_names)
    left_hip_idx, right_hip_idx = int(skel["left_hip"]), int(skel["right_hip"])
    lr_swap = build_lr_swap_indices(ref_bvh.joint_names)
    foot_indices = find_joint_indices(ref_bvh.joint_names, ("ankle", "foot", "toe"))
    print(f"[Skeleton] Foot joints ({len(foot_indices)}): {[ref_bvh.joint_names[idx] for idx in foot_indices]}")

    style_to_id = {
        style: idx for idx, style in enumerate(sorted({style for _, style, _, _ in selected_files}))
    }
    movement_to_id = {
        mov: idx for idx, mov in enumerate(sorted({mov for _, _, mov, _ in selected_files}))
    }
    rest_leg_length = compute_rest_leg_length(parents, offsets_m.numpy(), ref_bvh.joint_names)
    print(f"[MotionStyle] Rest leg length: {rest_leg_length:.3f} m | Movements: {movement_to_id}")
    windows_list: List[np.ndarray] = []
    frame_signals_list: List[np.ndarray] = []
    style_ids: List[int] = []
    movement_ids: List[int] = []
    val_mask: List[bool] = []  # Hold out last 10% of each clip (non-overlapping) for validation
    terrain_skipped_windows = 0
    purged = [0]
    glitch_skipped_windows = 0

    for path, style_name, movement, source_kind in tqdm(selected_files, desc="Preprocessing BVHs"):
        bvh = read_bvh(path)
        if source_kind == "lafan" or is_lafan_skeleton(bvh.joint_names):
            root_pos_m, local_rots = retarget_lafan_to_100style(
                bvh, ref_bvh, scale_to_m=args.scale_to_m, trim_tpose=True
            )
            if bvh.frame_time < 0.022:
                root_pos_m = root_pos_m[::2]
                local_rots = local_rots[::2]
        elif source_kind == "sfu" or is_sfu_skeleton(bvh.joint_names):
            root_pos_m, local_rots = retarget_sfu_to_100style(
                bvh, ref_bvh, scale_to_m=args.scale_to_m, target_fps=30.0
            )
        elif source_kind == "cmu" or is_cmu_skeleton(bvh.joint_names):
            root_pos_m, local_rots = retarget_cmu_to_100style(
                bvh, ref_bvh, scale_to_m=args.scale_to_m, target_fps=30.0
            )
        elif source_kind == "accad" or is_accad_skeleton(bvh.joint_names):
            root_pos_m, local_rots = retarget_accad_to_100style(
                bvh, ref_bvh, scale_to_m=args.scale_to_m, target_fps=30.0
            )
        else:
            if len(bvh.joint_names) != len(ref_bvh.joint_names):
                print(f"[WARN] Skipping {path.name}: joint count {len(bvh.joint_names)} != {len(ref_bvh.joint_names)}")
                continue
            start_frame, end_frame = cuts.get((style_name.lower(), movement), (0, len(bvh.root_pos)))
            step = 2 if bvh.frame_time < 0.025 else 1
            root_pos_m = (bvh.root_pos[start_frame:end_frame:step] * args.scale_to_m).astype(np.float32)
            local_rots = bvh.local_rots[start_frame:end_frame:step].astype(np.float32)

        if len(root_pos_m) < args.window:
            continue

        with torch.no_grad():
            world_pos_m, world_rots_m = forward_kinematics(
                torch.from_numpy(root_pos_m), torch.from_numpy(local_rots), parents, offsets_m
            )
        world_pos_np = world_pos_m.numpy()
        world_rots_np = world_rots_m.numpy()
        contacts = compute_foot_contacts(world_pos_np, foot_indices, fps=30.0, joint_names=ref_bvh.joint_names)
        clip_frame_signals = extract_clip_frame_signals(
            root_pos_m=root_pos_m,
            local_rots=local_rots,
            world_pos_m=world_pos_np,
            world_rots=world_rots_np,
            contacts=contacts,
            joint_names=ref_bvh.joint_names,
            foot_indices=foot_indices,
            rest_leg_length=rest_leg_length,
            fps=30.0,
        )

        clip_stride = (
            args.rare_stride
            if (
                source_kind == "sfu"
                or movement in ("LAFAN_FLOOR", "CMU_FLOOR", "CMU_JUMP", "ACCAD_FLOOR", "ACCAD_JUMP", "ACCAD_RUN")
            )
            else args.stride
        )
        mirror_this_clip = args.mirror_rare and (
            source_kind == "sfu"
            or movement in (
                "LAFAN_FLOOR", "LAFAN_ACTION", "CMU_FLOOR", "CMU_JUMP", "CMU_ACTION",
                "ACCAD_FLOOR", "ACCAD_JUMP", "ACCAD_ACTION", "ACCAD_RUN",
            )
        )
        window_starts = list(range(0, len(root_pos_m) - args.window + 1, clip_stride))
        valid_windows: List[Tuple[int, float]] = []  # (win_start, floor_y_shift)
        for win_start in window_starts:
            win_end = win_start + args.window
            y_shift = 0.0
            if source_kind == "lafan" and args.lafan_mode == "locomotion":
                win_foot_y = world_pos_np[win_start:win_end, foot_indices, 1].min(axis=-1)
                slice_mins = [float(s.min()) for s in np.array_split(win_foot_y, 4)]
                if (max(slice_mins) - min(slice_mins)) > 0.12:
                    terrain_skipped_windows += 1
                    continue
                win_floor_y = float(np.percentile(win_foot_y, 2.0))
                rel_hip_y = root_pos_m[win_start:win_end, 1] - win_floor_y
                if float(rel_hip_y.min()) < 0.40 or float(rel_hip_y.max()) > 1.35:
                    terrain_skipped_windows += 1
                    continue
                if abs(win_floor_y - 0.015) > 0.02:
                    y_shift = win_floor_y - 0.015
            elif source_kind in ("lafan", "sfu", "cmu", "accad"):
                if _window_has_elevated_terrain(world_pos_np[win_start:win_end], foot_indices, fps=30.0):
                    terrain_skipped_windows += 1
                    continue
            if (not args.no_glitch_filter) and source_kind in ("cmu", "accad", "sfu"):
                if _window_has_mocap_glitch(world_pos_np[win_start:win_end], local_rots[win_start:win_end]):
                    glitch_skipped_windows += 1
                    continue
            valid_windows.append((win_start, y_shift))

        if not valid_windows:
            continue
        val_split_idx = max(1, int(len(valid_windows) * 0.9))
        # first frame of the validation part of this clip; training windows must end before it
        val_first_start = valid_windows[val_split_idx][0] if val_split_idx < len(valid_windows) else None

        def _append_windows(
            c_root: np.ndarray,
            c_rots: np.ndarray,
            c_wp: np.ndarray,
            c_contacts: np.ndarray,
            c_signals: np.ndarray,
            train_only: bool,
        ) -> None:
            for win_idx, (win_start, y_shift) in enumerate(valid_windows):
                is_val_win = win_idx >= val_split_idx
                if train_only and is_val_win:
                    continue
                if (not is_val_win) and (not args.keep_val_overlap) and val_first_start is not None and win_start + args.window > val_first_start:
                    purged[0] += 1
                    continue
                win_end = win_start + args.window
                win_root = c_root[win_start:win_end].copy()
                win_wp = c_wp[win_start:win_end]
                win_contacts = c_contacts[win_start:win_end]
                win_signals = c_signals[win_start:win_end]
                if y_shift != 0.0:
                    win_root[:, 1] -= y_shift
                    win_wp = win_wp.copy()
                    win_wp[:, :, 1] -= y_shift
                    win_contacts = compute_foot_contacts(win_wp, foot_indices, fps=30.0, joint_names=ref_bvh.joint_names)
                    win_signals = win_signals.copy()
                    win_signals[:, 3] = win_root[:, 1] / max(rest_leg_length, 0.5)
                    win_la_y = win_wp[:, int(skel["left_ankle"]), 1]
                    win_ra_y = win_wp[:, int(skel["right_ankle"]), 1]
                    win_ank_floor = float(np.percentile(np.concatenate([win_la_y, win_ra_y]), 2.0))
                    win_signals[:, 9] = np.maximum(win_la_y, win_ra_y) - win_ank_floor

                canon_root_pos, canon_local_rots = canonicalize_clip(
                    win_root,
                    c_rots[win_start:win_end],
                    win_wp,
                    left_hip_idx,
                    right_hip_idx,
                )
                rot6d_flat = mat_to_rot6d(torch.from_numpy(canon_local_rots)).numpy().reshape(args.window, -1)
                window_features = np.concatenate([canon_root_pos, rot6d_flat, win_contacts], axis=-1)
                windows_list.append(window_features)
                frame_signals_list.append(win_signals.astype(np.float16))
                style_ids.append(style_to_id[style_name])
                movement_ids.append(movement_to_id[movement])
                val_mask.append(is_val_win)

        _append_windows(root_pos_m, local_rots, world_pos_np, contacts, clip_frame_signals, train_only=False)

        if mirror_this_clip:
            m_root, m_rots = mirror_clip_x(root_pos_m, local_rots, lr_swap)
            with torch.no_grad():
                m_wp_t, m_wr_t = forward_kinematics(
                    torch.from_numpy(m_root), torch.from_numpy(m_rots), parents, offsets_m
                )
            m_wp_np = m_wp_t.numpy()
            m_wr_np = m_wr_t.numpy()
            m_contacts = compute_foot_contacts(m_wp_np, foot_indices, fps=30.0, joint_names=ref_bvh.joint_names)
            m_signals = extract_clip_frame_signals(
                root_pos_m=m_root,
                local_rots=m_rots,
                world_pos_m=m_wp_np,
                world_rots=m_wr_np,
                contacts=m_contacts,
                joint_names=ref_bvh.joint_names,
                foot_indices=foot_indices,
                rest_leg_length=rest_leg_length,
                fps=30.0,
            )
            _append_windows(m_root, m_rots, m_wp_np, m_contacts, m_signals, train_only=True)

    if purged[0] > 0:
        print(f"[Val Purge] Dropped {purged[0]} training windows that overlapped a validation window of the same clip.")
    if terrain_skipped_windows > 0:
        print(f"[Terrain Filter] Skipped {terrain_skipped_windows} elevated-terrain (stairs/boxes/benches) windows.")
    if glitch_skipped_windows > 0:
        print(f"[Glitch Filter] Skipped {glitch_skipped_windows} mocap marker-pop / teleport windows.")

    motions = torch.from_numpy(np.stack(windows_list, axis=0))  # (M, N, D)
    frame_style_signals = torch.from_numpy(np.stack(frame_signals_list, axis=0))  # (M, N, S) float16
    style_ids_tensor = torch.tensor(style_ids, dtype=torch.long)
    movement_ids_tensor = torch.tensor(movement_ids, dtype=torch.long)
    is_val = torch.tensor(val_mask, dtype=torch.bool)

    outlier_style_ids = {
        sid for name, sid in style_to_id.items() if name in THEATRICAL_OUTLIER_STYLES
    }
    non_loco_mov_ids = {
        mid
        for mov, mid in movement_to_id.items()
        if mov in (
            "LAFAN_FLOOR", "LAFAN_ACTION", "SFU_FLOOR", "SFU_ACTION",
            "CMU_FLOOR", "CMU_JUMP", "CMU_ACTION",
            "ACCAD_FLOOR", "ACCAD_JUMP", "ACCAD_ACTION",
        )
    }
    train_sig_all = frame_style_signals[~is_val]
    train_sids_all = style_ids_tensor[~is_val]
    train_mids_all = movement_ids_tensor[~is_val]
    train_clean_win = torch.tensor(
        [
            (int(sid) not in outlier_style_ids) and (int(mid) not in non_loco_mov_ids)
            for sid, mid in zip(train_sids_all.tolist(), train_mids_all.tolist())
        ],
        dtype=torch.bool,
    )
    fit_raw_chunks: List[torch.Tensor] = []
    fit_val_chunks: List[torch.Tensor] = []
    fit_spd_chunks: List[torch.Tensor] = []
    fit_clean_chunks: List[torch.Tensor] = []
    sample_step = max(1, (len(train_sig_all) * 8) // 60000)
    with torch.no_grad():
        for i in range(0, len(train_sig_all), 512):
            rf_b, vm_b, sp_b = aggregate_per_frame_style_features(train_sig_all[i : i + 512], fps=30.0)
            cl_b = train_clean_win[i : i + 512].unsqueeze(1).expand(rf_b.shape[0], rf_b.shape[1])
            fit_raw_chunks.append(rf_b[:, ::15].reshape(-1, rf_b.shape[-1])[::sample_step])
            fit_val_chunks.append(vm_b[:, ::15].reshape(-1, vm_b.shape[-1])[::sample_step])
            fit_spd_chunks.append(sp_b[:, ::15].reshape(-1)[::sample_step])
            fit_clean_chunks.append(cl_b[:, ::15].reshape(-1)[::sample_step])
    fit_clean_mask = torch.cat(fit_clean_chunks, dim=0)
    print(
        f"[Style Stats Fit] Using {int(fit_clean_mask.sum())}/{len(fit_clean_mask)} non-theatrical train slices "
        f"(excluded {len(outlier_style_ids)} theatrical outlier styles from normalization baselines)."
    )
    style_norm_stats = fit_style_norm_stats(
        torch.cat(fit_raw_chunks, dim=0),
        torch.cat(fit_val_chunks, dim=0),
        torch.cat(fit_spd_chunks, dim=0),
        num_knots=20,
        kernel_sigma_mps=0.22,
        sample_mask=fit_clean_mask,
    )

    raw_chunks, valid_chunks, spd_chunks = [], [], []
    with torch.no_grad():
        for i in range(0, len(frame_style_signals), 4096):
            rc, vc, sc = aggregate_raw_style_features(frame_style_signals[i : i + 4096], frame_pad_mask=None, fps=30.0)
            raw_chunks.append(rc)
            valid_chunks.append(vc)
            spd_chunks.append(sc)
    raw_style_feats = torch.cat(raw_chunks, dim=0)
    window_style_valid = torch.cat(valid_chunks, dim=0)
    window_speeds = torch.cat(spd_chunks, dim=0)
    window_style_vecs = normalize_style_features(
        raw_style_feats, window_style_valid, window_speeds, style_norm_stats
    )
    style_presets = compute_style_presets(
        window_style_vecs[~is_val], window_style_valid[~is_val], style_ids_tensor[~is_val], style_to_id
    )

    fw_id = movement_to_id.get("FW", -1)
    speeds_np = window_speeds.numpy()
    sids_np, mids_np = style_ids_tensor.numpy(), movement_ids_tensor.numpy()
    style_stats: Dict[str, Dict[str, float]] = {}
    for style_name, sid in sorted(style_to_id.items()):
        moving = (sids_np == sid) & (speeds_np > 0.25)
        fw_moving = moving & (mids_np == fw_id)
        sel = fw_moving if np.any(fw_moving) else moving
        avg_speed = float(np.median(speeds_np[sel])) if np.any(sel) else 1.15
        style_stats[style_name] = {"avg_speed_mps": avg_speed}

    train_motions = motions[~is_val]
    mean, std = compute_movement_balanced_mean_std(train_motions, train_mids_all)
    contact_start = 3 + 6 * len(parents)
    std[:3] = std[:3].clamp(min=0.05)
    std[3:contact_start] = std[3:contact_start].clamp(min=0.05)
    mean[contact_start:] = 0.5
    std[contact_start:] = 0.5
    print(
        f"[Norm Stats (movement-balanced)] root mean={[round(x, 4) for x in mean[:3].tolist()]}, "
        f"root std={[round(x, 4) for x in std[:3].tolist()]}"
    )

    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "motions": motions,
            "style_ids": style_ids_tensor,
            "movement_ids": movement_ids_tensor,
            "movement_to_id": movement_to_id,
            "is_val": is_val,
            "mean": mean,
            "std": std,
            "style_to_id": style_to_id,
            "style_stats": style_stats,
            "frame_style_signals": frame_style_signals,
            "frame_signal_names": list(FRAME_SIGNAL_NAMES),
            "style_axis_names": list(STYLE_AXIS_NAMES),
            "style_norm_stats": style_norm_stats,
            "window_style_vecs": window_style_vecs,
            "window_style_valid": window_style_valid,
            "window_speeds": window_speeds,
            "style_presets": style_presets,
            "rest_leg_length": rest_leg_length,
            "header_text": ref_bvh.header_text,
            "joint_names": ref_bvh.joint_names,
            "parents": parents,
            "offsets_m": offsets_m,
            "channels": ref_bvh.channels,
            "rot_orders": ref_bvh.rot_orders,
            "foot_indices": foot_indices,
            "scale_to_m": args.scale_to_m,
            "window": args.window,
            "fps": 30.0,
        },
        args.out_pt,
    )
    mem_mb = (motions.numel() * 4 + frame_style_signals.numel() * 2) / (1024 ** 2)
    print(
        f"[Done] Saved {len(motions)} windows ({int((~is_val).sum())} train / {int(is_val.sum())} val), "
        f"motions={tuple(motions.shape)}, signals={tuple(frame_style_signals.shape)}, "
        f"RAM~{mem_mb:.1f} MB -> {args.out_pt}"
    )


if __name__ == "__main__":
    main()
