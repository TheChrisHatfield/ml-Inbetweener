"""Exact world-frame skeleton retargeter from ACCAD Open Motion Project (Ohio State Univ., CC BY 3.0)
to the 100STYLE BVH skeleton (23 joints, 30 fps, Y-up +Z-facing +X-left T-pose).

Supports both ACCAD BVH skeleton variants:
  - Standard ACCAD (22 or 21 joints, 30 fps or 120 fps): Hips, [ToSpine], Spine, Spine1, Neck, Head, ...
  - Legacy ACCAD (22 joints, 120 fps: flip, eric1, ericrun, swagger): root, lowerback, upperback, thorax, ...

How it works:
  1. Downsamples to target_fps (30 fps) before FK for speed.
  2. Computes ACCAD world rotations R_src_world via forward kinematics. Because ACCAD's rest skeleton
     shares 100STYLE's Y-up +Z-facing +X-left T-pose basis, world rotations transfer directly.
  3. Recovers 100STYLE parent-relative local rotations via R_parent^T @ R_child.
  4. Scales root trajectory by rest leg-length ratio (automatically converting ACCAD's native units
     to meters) and aligns the clip ground plane to 100STYLE toes (~0.015m).
"""

from typing import Dict, Sequence, Tuple
import numpy as np
import torch

from core.bvh_io import BVHData, forward_kinematics
from core.motion_style import compute_rest_leg_length

# Standard ACCAD 22-joint (or 21-joint without ToSpine) mapping -> 100STYLE 23 joints.
TARGET_TO_ACCAD_JOINT: Dict[str, str] = {
    "Hips": "Hips",
    "Chest": "ToSpine",
    "Chest2": "Spine",
    "Chest3": "Spine1",
    "Chest4": "Spine1",
    "Neck": "Neck",
    "Head": "Head",
    "RightCollar": "RightShoulder",
    "RightShoulder": "RightArm",
    "RightElbow": "RightForeArm",
    "RightWrist": "RightHand",
    "LeftCollar": "LeftShoulder",
    "LeftShoulder": "LeftArm",
    "LeftElbow": "LeftForeArm",
    "LeftWrist": "LeftHand",
    "RightHip": "RightUpLeg",
    "RightKnee": "RightLeg",
    "RightAnkle": "RightFoot",
    "RightToe": "RightToeBase",
    "LeftHip": "LeftUpLeg",
    "LeftKnee": "LeftLeg",
    "LeftAnkle": "LeftFoot",
    "LeftToe": "LeftToeBase",
}

# Legacy ACCAD 22-joint lowercase skeleton (flip, eric1, ericrun, swagger) -> 100STYLE 23 joints.
TARGET_TO_ACCAD_LEGACY_JOINT: Dict[str, str] = {
    "Hips": "root",
    "Chest": "lowerback",
    "Chest2": "upperback",
    "Chest3": "thorax",
    "Chest4": "thorax",
    "Neck": "neck",
    "Head": "head",
    "RightCollar": "rshoulderjoint",
    "RightShoulder": "rhumerus",
    "RightElbow": "rradius",
    "RightWrist": "rhand",
    "LeftCollar": "lshoulderjoint",
    "LeftShoulder": "lhumerus",
    "LeftElbow": "lradius",
    "LeftWrist": "lhand",
    "RightHip": "rfemur",
    "RightKnee": "rtibia",
    "RightAnkle": "rfoot",
    "RightToe": "rtoes",
    "LeftHip": "lfemur",
    "LeftKnee": "ltibia",
    "LeftAnkle": "lfoot",
    "LeftToe": "ltoes",
}

_FLOOR_KEYWORDS: Tuple[str, ...] = (
    "crawl",
    "lie",
    "crouch",
    "cartwheel",
    "flip",
)

_JUMP_KEYWORDS: Tuple[str, ...] = (
    "hop",
    "leap",
    "jump",
    "skip",
)

_ACTION_KEYWORDS: Tuple[str, ...] = (
    "kick",
    "jab",
    "hook",
    "cross",
    "uppercut",
    "backfist",
    "block",
    "dodge",
    "duck",
    "capoeira",
    "martial",
    "bow",
    "victory",
    "taunt",
    "ready",
    "stance",
    "form_",
    "extended_",
    "box",
    "gesture",
    "sway",
    "swing",
    "random",
    "urban",
)

_RUN_KEYWORDS: Tuple[str, ...] = (
    "run",
    "sprint",
    "fastadvance",
)


def is_accad_standard_skeleton(joint_names: Sequence[str]) -> bool:
    """Detects standard ACCAD 21/22-joint skeleton (distinct from SFU & CMU)."""
    name_set = set(joint_names)
    return {
        "Hips",
        "Spine",
        "Spine1",
        "LeftUpLeg",
        "LeftLeg",
        "LeftFoot",
        "LeftToeBase",
        "LeftForeArm",
    }.issubset(name_set) and "L_Wrist_End" not in name_set and "LHipJoint" not in name_set


def is_accad_legacy_skeleton(joint_names: Sequence[str]) -> bool:
    """Detects legacy lowercase ACCAD 22-joint skeleton (flip, eric1, ericrun, swagger)."""
    name_set = set(joint_names)
    return {
        "root",
        "lowerback",
        "upperback",
        "thorax",
        "lfemur",
        "ltibia",
        "lfoot",
        "lhumerus",
        "lradius",
    }.issubset(name_set)


def is_accad_skeleton(joint_names: Sequence[str]) -> bool:
    """Returns True if joint_names match either ACCAD skeleton variant."""
    return is_accad_standard_skeleton(joint_names) or is_accad_legacy_skeleton(joint_names)


def classify_accad_clip(stem: str) -> Tuple[str, str]:
    """Returns (style_label, movement_label) for an ACCAD BVH filename stem."""
    low = stem.lower()
    if any(k in low for k in _FLOOR_KEYWORDS):
        return "ACCAD_Floor", "ACCAD_FLOOR"
    if any(k in low for k in _JUMP_KEYWORDS):
        return "ACCAD_Jump", "ACCAD_JUMP"
    if any(k in low for k in _ACTION_KEYWORDS):
        return "ACCAD_Action", "ACCAD_ACTION"
    if any(k in low for k in _RUN_KEYWORDS):
        return "ACCAD_Run", "ACCAD_RUN"
    return "ACCAD_Loco", "ACCAD_LOCO"


def _compute_accad_leg_length(src_bvh: BVHData, is_legacy: bool) -> float:
    """Computes rest thigh+shin length directly from source hip->knee->ankle offsets."""
    if not is_legacy:
        return compute_rest_leg_length(
            src_bvh.parents.tolist(), src_bvh.offsets.astype(np.float32), src_bvh.joint_names, include_toe=False
        )
    name_to_idx = {n: i for i, n in enumerate(src_bvh.joint_names)}
    offsets = src_bvh.offsets.astype(np.float32)
    legs = []
    for knee_n, foot_n in (("ltibia", "lfoot"), ("rtibia", "rfoot")):
        if knee_n in name_to_idx and foot_n in name_to_idx:
            legs.append(float(np.linalg.norm(offsets[name_to_idx[knee_n]]) + np.linalg.norm(offsets[name_to_idx[foot_n]])))
    return float(np.mean(legs)) if legs else 80.0


def _is_accad_x_along_bone(src_bvh: BVHData) -> bool:
    """Detects Male1/Male2 ACCAD rigs that use +X-along-bone rest axes (vs Female1's identity T-pose)."""
    name_to_idx = {n: i for i, n in enumerate(src_bvh.joint_names)}
    if "Neck" in name_to_idx:
        off = src_bvh.offsets[name_to_idx["Neck"]]
        return bool(float(off[0]) > abs(float(off[1])) and float(off[0]) > 5.0)
    return False


def _build_accad_x_along_basis_offsets(target_joint_names: Sequence[str]) -> Dict[str, np.ndarray]:
    """Returns constant 3x3 basis matrices Q[tgt_joint] = R_src_tpose^T for ACCAD Male1/Male2 rigs."""
    r_eye = np.eye(3, dtype=np.float32)
    # Hips & Neck: local +X = +Y (up), +Y = -Z (back), +Z = -X (right)
    r_hips_neck = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float32)
    # Spine / Spine1 / Collars: local +X = +Y (up), +Y = +Z (fwd), +Z = +X (left)
    r_spine_collar = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    # Head: local +X = +Y (up), +Y = -X (right), +Z = +Z (fwd)
    r_head = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    # RightArm / RightForeArm / RightHand: local +X = -X (right), +Y = +Y (up), +Z = -Z (back)
    r_rarm = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float32)

    q_map: Dict[str, np.ndarray] = {}
    for name in target_joint_names:
        if name in ("Hips", "Neck"):
            q_map[name] = r_hips_neck.T
        elif name in ("Chest2", "Chest3", "Chest4", "LeftCollar", "RightCollar"):
            q_map[name] = r_spine_collar.T
        elif name == "Head":
            q_map[name] = r_head.T
        elif name in ("RightShoulder", "RightElbow", "RightWrist"):
            q_map[name] = r_rarm.T
        else:
            # Chest (ToSpine), LeftArm/ForeArm/Hand, and all Leg/Foot/Toe joints are identity T-pose.
            q_map[name] = r_eye
    return q_map


def retarget_accad_to_100style(
    src_bvh: BVHData,
    target_bvh: BVHData,
    scale_to_m: float = 0.01,
    target_fps: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Retargets an ACCAD BVH clip onto the 100STYLE 23-joint skeleton at target_fps (30 fps).

    Returns:
      root_pos_m : (F, 3) float32 meters, Y-up (scaled to 100STYLE proportions & ground-aligned)
      local_rots : (F, 23, 3, 3) float32 parent-relative rotation matrices on 100STYLE skeleton
    """
    is_legacy = is_accad_legacy_skeleton(src_bvh.joint_names)
    assert is_legacy or is_accad_standard_skeleton(src_bvh.joint_names), (
        f"Expected ACCAD rig, got {len(src_bvh.joint_names)} joints: {src_bvh.joint_names[:6]}"
    )

    step = max(1, int(round(1.0 / max(src_bvh.frame_time * target_fps, 1e-6))))
    src_root_raw = src_bvh.root_pos[::step].astype(np.float32)
    src_rots = src_bvh.local_rots[::step].astype(np.float32)
    if len(src_root_raw) < 2:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, len(target_bvh.joint_names), 3, 3), dtype=np.float32)

    src_offsets_raw = src_bvh.offsets.astype(np.float32)
    src_leg = _compute_accad_leg_length(src_bvh, is_legacy=is_legacy)
    tgt_leg = compute_rest_leg_length(
        target_bvh.parents.tolist(), target_bvh.offsets * scale_to_m, target_bvh.joint_names, include_toe=False
    )
    leg_scale = tgt_leg / max(src_leg, 1e-4)
    tgt_root_m = (src_root_raw * leg_scale).astype(np.float32)

    with torch.no_grad():
        _, src_wr = forward_kinematics(
            torch.from_numpy(tgt_root_m),
            torch.from_numpy(src_rots),
            src_bvh.parents.tolist(),
            torch.from_numpy((src_offsets_raw * leg_scale).astype(np.float32)),
        )
    src_wr_np = src_wr.numpy()
    num_frames = src_wr_np.shape[0]
    num_tgt = len(target_bvh.joint_names)
    src_name_to_idx = {name: i for i, name in enumerate(src_bvh.joint_names)}
    joint_map = TARGET_TO_ACCAD_LEGACY_JOINT if is_legacy else TARGET_TO_ACCAD_JOINT
    q_map = _build_accad_x_along_basis_offsets(target_bvh.joint_names) if (not is_legacy and _is_accad_x_along_bone(src_bvh)) else None

    # 1. Transfer world rotations (with per-bone T-pose basis alignment Q for Male1/Male2 rigs).
    tgt_world_rots = np.zeros((num_frames, num_tgt, 3, 3), dtype=np.float32)
    for tgt_idx, tgt_name in enumerate(target_bvh.joint_names):
        src_name = joint_map[tgt_name]
        # 21-joint ACCAD clips omit ToSpine -> fall back to Spine for Chest.
        if src_name not in src_name_to_idx and tgt_name == "Chest":
            src_name = "Spine"
        src_idx = src_name_to_idx[src_name]
        if q_map is not None:
            q_mat = q_map["Chest2"] if (tgt_name == "Chest" and src_name == "Spine") else q_map[tgt_name]
            tgt_world_rots[:, tgt_idx] = src_wr_np[:, src_idx] @ q_mat
        else:
            tgt_world_rots[:, tgt_idx] = src_wr_np[:, src_idx]

    # 2. Recover parent-relative 100STYLE local rotations.
    tgt_local_rots = np.zeros_like(tgt_world_rots)
    for tgt_idx, parent_idx in enumerate(target_bvh.parents.tolist()):
        if parent_idx < 0:
            tgt_local_rots[:, tgt_idx] = tgt_world_rots[:, tgt_idx]
        else:
            tgt_local_rots[:, tgt_idx] = np.einsum(
                "fji,fjk->fik", tgt_world_rots[:, parent_idx], tgt_world_rots[:, tgt_idx]
            )

    # 3. Align clip ground plane so lowest toes sit at ~0.015m (matching 100STYLE/LAFAN/SFU/CMU).
    tgt_offsets_m = torch.from_numpy((target_bvh.offsets * scale_to_m).astype(np.float32))
    with torch.no_grad():
        tgt_wp, _ = forward_kinematics(
            torch.from_numpy(tgt_root_m),
            torch.from_numpy(tgt_local_rots),
            target_bvh.parents.tolist(),
            tgt_offsets_m,
        )
    tgt_wp_np = tgt_wp.numpy()
    toe_indices = [i for i, n in enumerate(target_bvh.joint_names) if "toe" in n.lower()]
    if toe_indices:
        floor_y = float(np.percentile(tgt_wp_np[:, toe_indices, 1], 1.5))
        tgt_root_m[:, 1] -= (floor_y - 0.015)

    return tgt_root_m.astype(np.float32), tgt_local_rots.astype(np.float32)
