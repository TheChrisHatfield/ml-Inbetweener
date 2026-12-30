# Body fine-tune notes (experimental)

These notes belong to a fork of [lopezmauro/ml-Inbetweener](https://github.com/lopezmauro/ml-Inbetweener) and describe a small set of
training-code fixes, plus one experiment run with them. The branch is based on upstream `main` (commit `1c23bf0`). It does
**not** contain any trained weights, checkpoints, datasets or release builds, and it does not change how the add-ons or the ONNX
runtime behave. Everything here concerns `training/` and `dataset/` only.

## 1. What changed and why

Upstream's recipe trains the model from scratch. We wanted to fine-tune the released v1.0.1 model on the newer upstream data
(ACCAD, LAFAN1 floor, jump and action clips) with upstream's own recipe, and found that the training code could not do that
safely as shipped. Defaults are unchanged unless noted: with no new flag, `training/train.py` behaves as upstream.

| Change | Where | Why |
|---|---|---|
| `--init_ckpt <ckpt>` warm start | `training/train.py` | Upstream's `--resume` cannot fine-tune a finished checkpoint: the released checkpoint already says epoch 250, the default is 250 epochs, so nothing trains. `--init_ckpt` loads the model weights only and starts a fresh optimizer and cosine schedule over `--epochs`. |
| `--resume` fixes | `training/train.py` | A resumed cosine schedule kept its stored `T_max` and climbed again past it when `--epochs` changed. It is now reset to `--epochs` (with a message), and a checkpoint already at or past `--epochs` says "nothing to train". |
| `--stock_meta <model_meta.json>` | `training/train.py` | The preprocessor fits its own movement-balanced mean/std. A warm-started model sees every input shifted: in a tiny CPU check the same weights scored 8.36 validation loss with the package's statistics against 2.51 with the released ones. `--stock_meta` swaps in the released model's mean/std **and its style statistics** (`style_norm_stats`, `style_presets`). The style statistics are fitted the same way and have to be carried over explicitly: overriding only mean/std would silently mix two normalisations. They are written into the saved checkpoint. |
| `--precision {bf16,fp32}` (default `bf16`, as upstream) | `training/train.py` | bfloat16 autocast diverged on a warm start from the released weights (section 2). `--precision fp32` turns autocast off. |
| `--seed`, `--device {auto,cpu,cuda}`, `--floor_weight` | `training/train.py` | Training was unseeded; `CUDA_VISIBLE_DEVICES=""` is not reliable under some Windows shells, so `--device cpu` is explicit; `--floor_weight 0` allows an ablation of the floor loss. |
| Validation purge, `--keep_val_overlap` | `dataset/preprocess_locomotion_data.py` | With stride 30 and window 120, 75 to 92 percent of a clip's validation frames also sit inside training windows. Training windows that overlap a validation window of the same clip are now dropped (`[Val Purge]` is printed). `--keep_val_overlap` restores the old behaviour. |
| Source-folder filter uses relative paths | `dataset/preprocess_locomotion_data.py` | The filter that keeps CMU/SFU/ACCAD/LAFAN1 folders out of the 100STYLE pass looked at absolute path parts, so a parent folder named `cmu` or `accad` hid every 100STYLE file. |
| `training/mirror_augment.py` | new, **not used by `train.py`** | A separate implementation of the left/right mirror augmentation for any joint count, with an explicit random generator and `check_rig_mirror_symmetry`. It matches `training/synthetic_data.py` bit for bit (tested). Upstream's `--mirror_prob` default of 0.5 is left alone. |

## 2. bf16 on a warm start diverged

Our first run followed the plan exactly (warm start, bf16 autocast, lr 1e-4) and failed: validation loss went from 0.865 (the
released model) to 272 after one epoch and the model was ruined. Lowering the learning rate to 1e-5 delayed the divergence to
epoch 3. Replay-only data, upstream-equivalent flags, floor loss only and mirror only all diverged within two epochs too. The same
replay-only setup in fp32 was stable. So the cause is bf16 arithmetic on this warm start, not the data, the new flags or the fixes
above. We could not test the unmodified upstream `train.py` on a warm start (it has no way to do one). We did not try to find out
which operation is numerically fragile. Training from scratch in bf16, as upstream does, was not tested by us.

Warm-start recipe that was stable:

```
python -m training.train --data_pt <package>.pt --out_dir <out> --init_ckpt <released checkpoint>.pt \
    --stock_meta <released model_meta.json> --precision fp32 --lr 1e-4 --epochs 45 --batch_size 128 --seed 1
```

`--init_ckpt` expects a `.pt` with `model` and `feat_dim` entries as written by `train.py`. Our run used a PyTorch checkpoint rebuilt
from the released ONNX model (weights matched node by node, parity checked); that converter is not part of this branch.

## 3. The experiment (one run, our own harness)

* Start: the released v1.0.1 weights. Recipe: upstream's, with the flags above, lr 1e-4 (3x lower than upstream's from-scratch
  default, chosen without tuning), 45 epochs, seed 1, fp32. Everything else is upstream's default, including `--mirror_prob 0.5`.
* Training data: a replay set (100STYLE plus LAFAN1 locomotion, as the released model saw) and new clips (ACCAD Female1 and Male2;
  LAFAN1 floor, jump and action clips of subjects 1 to 4). CMU and SFU were not used.
* Held-out data: ACCAD Male1 and LAFAN1 subject 5 non-locomotion clips, never in any training file (96 windows; checked for exact
  and 30-frame-block overlap with the training package: none). The released model very likely never saw ACCAD.
* Scoring: our own harness, not upstream's. Candidate and released model are sampled with the same sampler and noise, from a
  canonical first frame, hard keys at the first and last frame, 30/60/120 frames, 5 noise seeds. Pass limits were fixed before the
  run: every one of 72 cells (2 sets x 3 lengths x 12 metrics) at most 1.05 plus two standard deviations of a null control
  (the released model with other noise seeds).

Result (ratio of the fine-tuned model's error to the released model's, lower is better):

| | Result |
|---|---|
| Held-out clips, whole-body position error | 0.76 / 0.84 / 0.82 at 30 / 60 / 120 frames (16 to 24 percent lower) |
| Held-out clips, whole-body rotation error | 0.83 / 0.87 / 0.86 |
| Held-out clips, all 36 cells | all below 1; mean 0.81 (about 19 percent lower) |
| Floor penetrations on held-out floor clips | 0.12 of the released model's; released model plus upstream's sampler floor guidance alone: 0.45 |
| Hard keys | exact (raw error 4.8e-7 m, limit 1e-5) |
| Foot skate, t0 reconstruction, style response | no regression (skate 0.88 and 0.95, reconstruction 0.78, style error ratio 1.00) |
| Old (replay) clips, 36 cells | 35 of 36 above 1 (0.998 to 1.077, mean 1.04); whole-body rotation about 1.04 to 1.05, position 1.02 to 1.04; arm rotation 1.07 to 1.08 |

So held-out error fell by about 19 percent on average, and the old clips drift by 3 to 8 percent. Plain smoothstep interpolation of the
same keys is a useful yardstick: on the held-out clips the released model's rotation error was 1.6 to 1.8 times interpolation's, the
fine-tuned model's is 1.4 to 1.5 times, and position moved from 1.2 to 1.4 times to about level. It still loses to interpolation on
rotation for unseen clips.

**One strict gate was missed**: arm rotation on the old clips at 120 frames, ratio 1.070 against a limit of 1.064 (a miss of 0.006).
The drift itself is the same size at 30 and 60 frames; it only trips at 120 because the null control's spread happened to be
unusually small there (limits per cell ranged from 1.06 to 1.35). By the rule we fixed beforehand, the "nothing regresses" gate
fails.

Why it drifts, as far as we could tell (forward passes only, no further training):

* Mostly the mirror augmentation. Mirroring makes the fine-tuned model treat left and right evenly; the released model learned the
  handedness of the 100STYLE clips (which arm does what). On the original old clips that handedness is a free advantage for the
  released model. On the same old windows mirrored, the fine-tuned model's arm rotation error is 0.96 to 1.01 of the released
  model's. Averaged over both handednesses the drift on whole-body rotation falls to about 1 to 2 percent.
* Not forgetting in the usual sense: the one-step prediction loss on old validation windows did not get worse (0.533 for the
  released model, 0.520 after), and the mirror was checked exact (0.0 cm forward-kinematics error).
* Not explained: four LAFAN1 locomotion windows in the old set drift 3 to 9 percent even after mirroring, too few to analyse. We
  also could not say how much epoch count or learning rate contribute, because no per-epoch checkpoints were kept. Averaging the
  weights half-way back towards the released model gave no failed cell on the old clips and kept roughly 60 percent of the held-out gain (mean ratio 0.88 instead of 0.81), but
  that is a proxy and not an earlier checkpoint.

## 4. What this does not show

* One run, one seed, one learning rate, one fixed number of epochs, scored by our own harness on 96 + 48 windows. No second run.
* The fp32 choice was made after the bf16 run failed, from a stability check and not from scores, but it is still a change made after
  seeing a failure.
* How much of the gain comes from the new data, the mirror, the floor loss or the upsampling cap was not separated.
* Not tested: other learning rates, training from scratch, upstream's own movement-balanced normaliser on a warm start (it
  made the warm start 3.3 times worse in the tiny check above), CMU or SFU data, any longer schedule.
* The ACCAD retarget keeps joint angles but not bone directions, which leaves a constant bone-direction offset of up to about 12
  degrees and a relative position error of about 10 cm (LAFAN1: at most 2.6 degrees and 3.5 cm). We did not compensate.
* A model like this is not a drop-in release candidate: the one failed cell and the unexplained locomotion residual should be
  looked at first.
* The training code was run on a single rented GPU for the bf16 and fp32 runs. The unit tests in `tests/` run on CPU only; the GPU
  bf16 path (and its divergence) is therefore not covered by tests.

## 5. Tests

```
python -m pytest tests -q
```

CPU only, no downloads (about 2 minutes). They generate a tiny synthetic 23-joint clip, run the real preprocessor and a tiny real training
run, and check: the preprocessor finds 100STYLE files below a parent folder named `cmu`; the validation purge removes
overlapping windows and `--keep_val_overlap` restores them; same-seed runs are identical; `--stock_meta` really replaces mean, std
and style statistics in the saved checkpoint; `--init_ckpt` warm-starts from trained weights; `--resume` handling; `--precision fp32`
is accepted; the mirror module equals upstream's, round-trips, is forward-kinematics equivariant, and detects a non-symmetric rig.

## 6. Licences

* Code in this repository, including these changes: GPL-3.0 (`LICENSE`).
* Released model weights: CC BY-NC 4.0 (non-commercial). A model fine-tuned from them stays CC BY-NC 4.0 whatever data it was
  trained on.
* Data used in the experiment: 100STYLE is CC BY 4.0; ACCAD is CC BY 3.0; LAFAN1 is CC BY-NC-ND 4.0 (non-commercial, and its
  "no derivatives" term may matter for distributing models trained on it; we make no claim about that, check it yourself). The
  terms of CMU and SFU were not verified by us, and neither was used.
