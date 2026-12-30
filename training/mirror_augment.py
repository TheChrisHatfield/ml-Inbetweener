"""Left/right mirror augmentation for raw feature clips, written independently of ``training/synthetic_data.py``.

It does the same job as ``build_mirror_tables`` / ``mirror_batch_x_gpu`` there and is checked against them bit for bit in
``tests/test_body_finetune.py``. It works for any joint count (the feature width is ``3 + 6 * J + C``), takes an explicit
random generator so a run can be repeated, and ships ``check_rig_mirror_symmetry``, which tells you whether a rig is
mirror symmetric before you rely on the augmentation. ``training/train.py`` does not import this module: it keeps using
the upstream functions, so nothing changes unless you call this one yourself.

Rule (reflection through the YZ plane, x -> -x, Left <-> Right):
  * root position: x is negated;
  * each joint's local rotation R becomes M R M with M = diag(-1, 1, 1), and the joint takes its partner's slot. With the
    rot6d layout [R00, R10, R20, R01, R11, R21] that negates entries 1, 2 and 3 of the six numbers;
  * foot-contact channels swap with the partner foot's channel;
  * of the 17 per-frame style signals, the signed left/right ones (6, 7, 13, 14, 15) are negated and the two touchdown
    channels (11, 12) are swapped.
The result is exact only for rigs whose Left/Right rest offsets are mirror images (x negated) and whose local axes follow
the world axes at rest.
"""
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

SIGNED_SIGNALS = (6, 7, 13, 14, 15)
TOUCHDOWN_PAIR = (11, 12)


def partner_index(joint_names: Sequence[str]) -> List[int]:
    """For each joint, the index of its Left/Right partner (itself when it has none)."""
    idx = {n: i for i, n in enumerate(joint_names)}
    out = list(range(len(joint_names)))
    for i, n in enumerate(joint_names):
        if n.startswith("Left"):
            p = "Right" + n[4:]
        elif n.startswith("Right"):
            p = "Left" + n[5:]
        else:
            continue
        if p in idx:
            out[i] = idx[p]
    return out


def build_tables(joint_names: Sequence[str], foot_indices: Sequence[int], device="cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (joint swap of shape (J,), contact swap of shape (C,)) as long tensors."""
    j = partner_index(joint_names)
    pos = {jj: k for k, jj in enumerate(foot_indices)}
    c = [pos.get(j[jj], k) for k, jj in enumerate(foot_indices)]
    return torch.tensor(j, dtype=torch.long, device=device), torch.tensor(c, dtype=torch.long, device=device)


def check_rig_mirror_symmetry(joint_names: Sequence[str], offsets_m: np.ndarray, tol: float = 1e-4) -> List[str]:
    """Names whose rest offset is not the x-mirror of their partner's (an empty list means the rig is mirror symmetric)."""
    off = np.asarray(offsets_m, dtype=np.float64)
    j = partner_index(joint_names)
    flip = np.array([-1.0, 1.0, 1.0])
    bad = []
    for i, n in enumerate(joint_names):
        if np.abs(off[i] - off[j[i]] * flip).max() > tol:
            bad.append(n)
    return bad


def mirror_batch(
    raw: torch.Tensor,                      # (B, N, D) raw (un-normalised) features
    signals: Optional[torch.Tensor],        # (B, N, 17) per-frame style signals, or None
    joint_swap: torch.Tensor,
    contact_swap: torch.Tensor,
    prob: float = 0.5,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Mirror each clip with probability ``prob``. Returns new tensors; the inputs are not modified."""
    if prob <= 0.0:
        return raw, signals
    B, N, D = raw.shape
    do = torch.rand(B, device=raw.device, generator=generator) < prob
    if not bool(do.any()):
        return raw, signals
    m = do.nonzero(as_tuple=True)[0]
    J = int(joint_swap.shape[0])
    end = 3 + 6 * J
    out = raw.clone()
    out[m, :, 0] = -out[m, :, 0]
    r6 = out[m, :, 3:end].reshape(len(m), N, J, 6)[:, :, joint_swap, :].clone()
    r6[..., 1:4] = -r6[..., 1:4]
    out[m, :, 3:end] = r6.reshape(len(m), N, 6 * J)
    if D > end:
        out[m, :, end:] = out[m, :, end:][:, :, contact_swap]
    if signals is None:
        return out, None
    s = signals.clone()
    if s.shape[-1] >= 16:
        for k in SIGNED_SIGNALS:
            s[m, :, k] = -s[m, :, k]
        a, b = TOUCHDOWN_PAIR
        ta = s[m, :, a].clone()
        s[m, :, a] = s[m, :, b]
        s[m, :, b] = ta
    return out, s
