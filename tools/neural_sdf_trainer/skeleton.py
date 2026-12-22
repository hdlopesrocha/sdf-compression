"""Detailed analytical rabbit skeleton, pose rotations and skeleton-seeded shape plan.

The skeleton is expressed in the normalized mesh frame (y up, head toward -x, rear
toward +x, lateral z around +0.08).  It contains a 19-vertebra vertebral column
(3 sacral, 5 lumbar, 7 thoracic, 4 cervical), ribs, skull/jaw/snout, two 3-joint ears,
forelimbs (shoulder/elbow/wrist/paw), hindlimbs (hip/knee/hock/foot/toe), pelvis and
tail.  Every joint stores an orientation quaternion derived from its local bone
direction plus an explicit articulated pose rotation for the head and limb joints.
The skeleton also seeds a 25-primitive mixed-shape LOD-0 root using all nine basic SDF
primitive types; the primitives are placed along/around the skeleton bones with
non-uniform scale and quaternion rotations and are then jointly refined by the
skeleton-guided Nevo + NLM trainer.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .model import PRIM_NAMES, _quat_normalize, quat_from_matrix, rotate_points


def _quat_mul(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return _quat_normalize(np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64))


def _quat_axis_angle(axis: Sequence[float], angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-9)
    s = math.sin(0.5 * float(angle))
    return _quat_normalize(np.array([a[0] * s, a[1] * s, a[2] * s, math.cos(0.5 * float(angle))], dtype=np.float64))


def _euler_quat(deg: Sequence[float]) -> np.ndarray:
    rx, ry, rz = [math.radians(float(d)) for d in deg]
    qx = _quat_axis_angle((1, 0, 0), rx)
    qy = _quat_axis_angle((0, 1, 0), ry)
    qz = _quat_axis_angle((0, 0, 1), rz)
    return _quat_mul(_quat_mul(qy, qx), qz)


def quat_align_y(direction: Sequence[float], twist_deg: float = 0.0) -> np.ndarray:
    """Quaternion mapping world vector ``direction`` onto local +Y.

    Primitive evaluation computes ``rotate_points(p - center, quat) / scale``, so this is
    the world->local rotation whose local +Y axis follows the given bone direction.
    """
    y = np.asarray(direction, dtype=np.float64)
    ln = float(np.linalg.norm(y))
    if ln < 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0])
    y = y / ln
    ref = np.array([0.0, 1.0, 0.0]) if abs(y[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(y, ref)
    lx = float(np.linalg.norm(x))
    if lx < 1e-9:
        x = np.cross(y, np.array([0.0, 0.0, 1.0]))
        lx = max(float(np.linalg.norm(x)), 1e-9)
    x = x / lx
    z = np.cross(x, y)
    z = z / max(float(np.linalg.norm(z)), 1e-9)
    if abs(float(np.dot(np.cross(x, y), z))) < 0.5:
        z = -z
    tw = math.radians(float(twist_deg))
    if abs(tw) > 1e-9:
        c, s = math.cos(tw), math.sin(tw)
        x2 = c * x + s * z
        z2 = -s * x + c * z
        x, z = x2, z2
    R = np.stack([x, y, z], axis=0)
    return quat_from_matrix(R)


def _bezier(points: Sequence[Sequence[float]], t: float) -> np.ndarray:
    P = np.asarray(points, dtype=np.float64)
    n = len(P) - 1
    out = np.zeros(3, dtype=np.float64)
    for i, p in enumerate(P):
        out += math.comb(n, i) * ((1.0 - t) ** (n - i)) * (t ** i) * p
    return out


def _segment_shape(kind: str, a: Sequence[float], b: Sequence[float],
                   radius: float, *, half_scale: float = 0.5,
                   shape_override: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    d = b - a; length = float(np.linalg.norm(d))
    center = (a + b) * 0.5
    quat = quat_align_y(d)
    if kind == "capsule":
        shape = np.zeros(8)
        shape[0] = max(length * half_scale - radius * 0.35, 0.012)
        shape[1] = radius
    elif kind == "cylinder":
        shape = np.zeros(8)
        shape[0] = max(length * half_scale, 0.01)
        shape[1] = radius
    elif kind == "cone":
        shape = np.zeros(8)
        shape[0] = max(length * half_scale, 0.01)
        shape[1] = radius
        shape[2] = max(radius * 0.45, 0.008)
    elif kind in ("box", "rounded_box"):
        shape = np.zeros(8)
        shape[0] = max(length * half_scale, 0.01)
        shape[1] = max(radius, 0.01)
        shape[2] = max(radius * 0.85, 0.01)
        if kind == "rounded_box":
            shape[3] = min(radius * 0.45, 0.8 * float(np.min(shape[0:3])))
    if shape_override is not None:
        so = np.zeros(8)
        so[:min(8, len(shape_override))] = np.asarray(shape_override, dtype=np.float64)[:8]
        shape = so
    return {"type": PRIM_NAMES.index(kind), "center": center, "quat": quat,
            "scale": np.ones(3), "shape": shape, "length": length}


def build_rabbit_skeleton() -> Dict[str, Any]:
    """Construct the detailed articulated rabbit skeleton in normalized coordinates."""
    joints: List[Dict[str, Any]] = []
    by_name: Dict[str, Dict[str, Any]] = {}
    parent_of: Dict[str, Optional[str]] = {}

    def add_joint(name: str, group: str, parent: Optional[str], pos: Sequence[float],
                  radius: float = 0.012, pose_deg: Optional[Sequence[float]] = None,
                  role: str = "") -> None:
        p = np.asarray(pos, dtype=np.float64)
        j = {"name": name, "group": group, "parent": parent, "position": p,
             "radius": float(radius), "role": role or name,
             "pose_rotation_deg": [float(x) for x in (pose_deg or (0.0, 0.0, 0.0))],
             "pose_rotation": _euler_quat(pose_deg or (0.0, 0.0, 0.0)),
             "rotation": np.array([0.0, 0.0, 0.0, 1.0])}
        joints.append(j); by_name[name] = j; parent_of[name] = parent

    # --- Vertebral column: 19 vertebrae sampled along a smooth dorsal curve.
    spine_ctrl = [(0.16, -0.28, 0.07), (0.12, -0.20, 0.065), (0.02, -0.13, 0.07),
                  (-0.09, -0.05, 0.075), (-0.19, 0.02, 0.09), (-0.27, 0.09, 0.105),
                  (-0.315, 0.145, 0.12)]
    vert_names = ([f"S{i}" for i in range(1, 4)] + [f"L{i}" for i in range(1, 6)] +
                  [f"T{i}" for i in range(1, 8)] + [f"C{i}" for i in range(1, 5)])
    vert_roles = (["sacral"] * 3 + ["lumbar"] * 5 + ["thoracic"] * 7 + ["cervical"] * 4)
    vert_pos: Dict[str, np.ndarray] = {}
    prev = None
    for i, (name, role) in enumerate(zip(vert_names, vert_roles)):
        t = i / float(len(vert_names) - 1)
        p = _bezier(spine_ctrl, t)
        add_joint(name, "spine", prev, p, radius=0.0115,
                  role=f"vertebra {name} ({role})")
        vert_pos[name] = p
        prev = name

    # Spine joint orientations follow local tangent (alternating small twist).
    for i, name in enumerate(vert_names):
        a = vert_pos[vert_names[max(0, i - 1)]]; b = vert_pos[vert_names[min(len(vert_names) - 1, i + 1)]]
        by_name[name]["rotation"] = quat_align_y(b - a, twist_deg=(7.0 if i % 2 else -7.0))

    # --- Head, jaw, snout, ears.
    add_joint("skull", "head", "C4", (-0.325, 0.18, 0.125), radius=0.016,
              pose_deg=(4.0, 12.0, -6.0), role="skull (head rotation pivot)")
    add_joint("jaw", "head", "skull", (-0.37, 0.11, 0.14), radius=0.009,
              pose_deg=(0.0, -4.0, 0.0), role="lower jaw")
    add_joint("nose", "head", "skull", (-0.435, 0.11, 0.20), radius=0.008,
              role="snout tip")
    for side, zsign in (("L", -1.0), ("R", 1.0)):
        add_joint(f"ear{side}_base", "ear", "skull", (-0.32 if side == "L" else -0.20, 0.28, 0.02 if side == "L" else 0.05),
                  radius=0.009, pose_deg=(0.0, 0.0, 10.0 * zsign), role=f"ear {side} base")
        add_joint(f"ear{side}_mid", "ear", f"ear{side}_base", (-0.335, 0.35, -0.14) if side == "L" else (-0.13, 0.35, -0.01),
                  radius=0.008, role=f"ear {side} mid")
        add_joint(f"ear{side}_tip", "ear", f"ear{side}_mid", (-0.34, 0.41, -0.29) if side == "L" else (-0.03, 0.43, -0.09),
                  radius=0.006, role=f"ear {side} tip")

    # --- Tail.
    add_joint("tail_base", "tail", "S1", (0.30, -0.16, 0.07), radius=0.011, role="tail base")
    add_joint("tail_mid", "tail", "tail_base", (0.36, -0.18, 0.08), radius=0.009, role="tail mid")
    add_joint("tail_tip", "tail", "tail_mid", (0.39, -0.19, 0.09), radius=0.007, role="tail tip")

    # --- Forelimbs (shoulder -> elbow -> wrist -> paw), attached to T5.
    fore_P = {
        "L": {"shoulder": (-0.22, -0.03, -0.02), "elbow": (-0.19, -0.19, -0.02),
              "wrist": (-0.17, -0.35, 0.00), "paw": (-0.24, -0.43, 0.04)},
        "R": {"shoulder": (-0.22, -0.03, 0.20), "elbow": (-0.19, -0.19, 0.22),
              "wrist": (-0.17, -0.35, 0.22), "paw": (-0.24, -0.43, 0.18)},
    }
    for side, pts in fore_P.items():
        add_joint(f"shoulder_{side}", "forelimb", "T5", pts["shoulder"], radius=0.018,
                  pose_deg=(0.0, 8.0, -6.0 if side == "L" else 6.0), role=f"shoulder {side}")
        add_joint(f"elbow_{side}", "forelimb", f"shoulder_{side}", pts["elbow"], radius=0.013,
                  pose_deg=(0.0, 0.0, 8.0 if side == "L" else -8.0), role=f"elbow {side}")
        add_joint(f"wrist_{side}", "forelimb", f"elbow_{side}", pts["wrist"], radius=0.010,
                  pose_deg=(0.0, 0.0, -4.0 if side == "L" else 4.0), role=f"wrist {side}")
        add_joint(f"paw_{side}", "forelimb", f"wrist_{side}", pts["paw"], radius=0.010,
                  pose_deg=(0.0, 0.0, 0.0), role=f"paw {side}")

    # --- Hindlimbs (hip -> knee -> hock -> foot -> toe), attached to S2.
    hind_P = {
        "L": {"hip": (0.05, -0.23, -0.03), "knee": (0.16, -0.27, -0.02),
              "hock": (0.26, -0.36, -0.04), "foot": (0.36, -0.42, 0.00), "toe": (0.39, -0.42, 0.02)},
        "R": {"hip": (0.05, -0.23, 0.20), "knee": (0.16, -0.27, 0.24),
              "hock": (0.26, -0.36, 0.24), "foot": (0.36, -0.42, 0.16), "toe": (0.39, -0.42, 0.16)},
    }
    for side, pts in hind_P.items():
        add_joint(f"hip_{side}", "hindlimb", "S2", pts["hip"], radius=0.022,
                  pose_deg=(0.0, -5.0, 5.0 if side == "L" else -5.0), role=f"hip {side}")
        add_joint(f"knee_{side}", "hindlimb", f"hip_{side}", pts["knee"], radius=0.018,
                  pose_deg=(0.0, 0.0, -7.0 if side == "L" else 7.0), role=f"knee {side}")
        add_joint(f"hock_{side}", "hindlimb", f"knee_{side}", pts["hock"], radius=0.014,
                  pose_deg=(0.0, 0.0, 6.0 if side == "L" else -6.0), role=f"hock {side}")
        add_joint(f"foot_{side}", "hindlimb", f"hock_{side}", pts["foot"], radius=0.011,
                  role=f"foot {side}")
        add_joint(f"toe_{side}", "hindlimb", f"foot_{side}", pts["toe"], radius=0.008,
                  role=f"toe {side}")

    # --- Ribs: five thoracic pairs, two curved segments each.
    rib_bones = []
    for tname in ("T3", "T4", "T5", "T6", "T7"):
        p = vert_pos[tname]
        for side, s in (("L", -1.0), ("R", 1.0)):
            mid = p + np.array([0.02, -0.09, s * 0.10])
            end = p + np.array([-0.04, -0.19, s * 0.06])
            add_joint(f"rib_{tname}_{side}_mid", "rib", tname, mid, radius=0.006,
                      role=f"{tname} rib {side} mid")
            add_joint(f"rib_{tname}_{side}_end", "rib", f"rib_{tname}_{side}_mid", end, radius=0.005,
                      role=f"{tname} rib {side} end")
            rib_bones.extend([f"{tname}_rib_{side}_mid", f"{tname}_rib_{side}_mid_end"])

    # --- Bone list from joint parent relations, with orientation quaternions.
    bones: List[Dict[str, Any]] = []
    for j in joints:
        pn = j["parent"]
        if not pn:
            continue
        pj = by_name[pn]
        d = j["position"] - pj["position"]
        length = float(np.linalg.norm(d))
        if length < 1e-8:
            continue
        q = quat_align_y(d, twist_deg=0.0)
        # Joint orientation follows its bone, or the head pose for the skull pivot.
        if j["name"] == "skull":
            j["rotation"] = _quat_mul(j["pose_rotation"], q)
        else:
            j["rotation"] = q
        bones.append({
            "name": f"{pn}_{j['name']}", "a": pn, "b": j["name"], "group": j["group"],
            "rotation": q, "length": length,
            "radius": float(max(0.004, 0.5 * (pj["radius"] + j["radius"]))),
        })
    # Terminal head/ear/foot joints reuse parent direction.
    for name in ("jaw", "nose", "earL_tip", "earR_tip", "paw_L", "paw_R", "toe_L", "toe_R", "tail_tip"):
        if name in by_name and by_name[name]["parent"]:
            pn = by_name[name]["parent"]
            if by_name[name]["rotation"][3] == 1.0 and np.allclose(by_name[name]["rotation"][:3], 0.0):
                by_name[name]["rotation"] = by_name[pn]["rotation"].copy()

    # --- Pose summary for articulated head / arms / legs.
    pose = {
        "head": {"joint": "skull", "yaw_deg": 12.0, "pitch_deg": -6.0, "roll_deg": 4.0,
                 "quaternion": by_name["skull"]["pose_rotation"].tolist()},
        "forelimbs": {
            side: {jn: {"rotation_deg": by_name[f"{jn}_{side}"]["pose_rotation_deg"],
                        "quaternion": by_name[f"{jn}_{side}"]["pose_rotation"].tolist()}
                   for jn in ("shoulder", "elbow", "wrist")}
            for side in ("L", "R")
        },
        "hindlimbs": {
            side: {jn: {"rotation_deg": by_name[f"{jn}_{side}"]["pose_rotation_deg"],
                        "quaternion": by_name[f"{jn}_{side}"]["pose_rotation"].tolist()}
                   for jn in ("hip", "knee", "hock")}
            for side in ("L", "R")
        },
    }
    animation_rules = [
        {"name": "head_yaw", "joint": "skull", "axis": [0.0, 1.0, 0.0], "amplitude_deg": 7.0, "frequency_hz": 0.5, "phase_deg": 0.0},
        {"name": "head_pitch", "joint": "skull", "axis": [1.0, 0.0, 0.0], "amplitude_deg": 3.0, "frequency_hz": 0.5, "phase_deg": 90.0},
        {"name": "arm_L_swing", "joint": "shoulder_L", "axis": [0.0, 0.0, 1.0], "amplitude_deg": 7.0, "frequency_hz": 0.75, "phase_deg": 0.0},
        {"name": "arm_R_swing", "joint": "shoulder_R", "axis": [0.0, 0.0, 1.0], "amplitude_deg": 7.0, "frequency_hz": 0.75, "phase_deg": 180.0},
        {"name": "elbow_L_flex", "joint": "elbow_L", "axis": [0.0, 0.0, 1.0], "amplitude_deg": 5.0, "frequency_hz": 0.75, "phase_deg": 90.0},
        {"name": "elbow_R_flex", "joint": "elbow_R", "axis": [0.0, 0.0, 1.0], "amplitude_deg": 5.0, "frequency_hz": 0.75, "phase_deg": 270.0},
        {"name": "leg_L_swing", "joint": "hip_L", "axis": [0.0, 0.0, 1.0], "amplitude_deg": 5.0, "frequency_hz": 0.5, "phase_deg": 180.0},
        {"name": "leg_R_swing", "joint": "hip_R", "axis": [0.0, 0.0, 1.0], "amplitude_deg": 5.0, "frequency_hz": 0.5, "phase_deg": 0.0},
        {"name": "knee_L_flex", "joint": "knee_L", "axis": [0.0, 0.0, 1.0], "amplitude_deg": 4.0, "frequency_hz": 0.5, "phase_deg": 270.0},
        {"name": "knee_R_flex", "joint": "knee_R", "axis": [0.0, 0.0, 1.0], "amplitude_deg": 4.0, "frequency_hz": 0.5, "phase_deg": 90.0},
        {"name": "tail_wag", "joint": "tail_base", "axis": [0.0, 1.0, 0.0], "amplitude_deg": 5.0, "frequency_hz": 1.0, "phase_deg": 0.0},
    ]

    skeleton: Dict[str, Any] = {
        "name": "rabbit_detailed_skeleton_v1",
        "coordinate_system": "normalized-y-up",
        "description": ("Detailed articulated rabbit skeleton: 19-vertebra vertebral column "
                        "(3 sacral, 5 lumbar, 7 thoracic, 4 cervical), five rib pairs, skull/jaw/snout, "
                        "two 3-joint ears, four-joint forelimbs, five-joint hindlimbs and a three-joint tail; "
                        "head, shoulder/elbow/wrist and hip/knee/hock rotations are stored as pose quaternions."),
        "joints": joints,
        "bones": bones,
        "vertebral_column": list(vert_names),
        "vertebrae_by_region": {
            "sacral": [f"S{i}" for i in range(1, 4)],
            "lumbar": [f"L{i}" for i in range(1, 6)],
            "thoracic": [f"T{i}" for i in range(1,8)],
            "cervical": [f"C{i}" for i in range(1,5)],
        },
        "rib_bones": rib_bones,
        "pose": pose,
        "animation_rules": animation_rules,
        "shape_plan": _build_shape_plan(by_name, bones),
    }
    # Serialize for metadata helpers.
    skeleton["summary"] = {
        "name": skeleton["name"],
        "joint_count": len(joints),
        "bone_count": len(bones),
        "vertebra_count": len(vert_names),
        "rib_pair_count": 5,
        "ear_bones": 6,
        "forelimb_bones": sum(1 for b in bones if b["group"] == "forelimb"),
        "hindlimb_bones": sum(1 for b in bones if b["group"] == "hindlimb"),
        "head_rotation_deg": pose["head"],
        "forelimb_rotations_deg": pose["forelimbs"],
        "hindlimb_rotations_deg": pose["hindlimbs"],
        "animation_rule_count": len(animation_rules),
        "shape_primitive_count": len(skeleton["shape_plan"]),
        "shape_primitive_types": [PRIM_NAMES[int(s["type"])] for s in skeleton["shape_plan"]],
        "all_basic_types_used": bool(set(int(s["type"]) for s in skeleton["shape_plan"]) == set(range(9))),
        "uses_scale_and_rotation": True,
    }
    return skeleton


def _build_shape_plan(by_name: Dict[str, Dict[str, Any]], bones: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    plan: List[Dict[str, Any]] = []

    def add(name: str, group: str, anchor: str, typ: int, center: Sequence[float],
            quat: np.ndarray, scale: Sequence[float], shape: Sequence[float],
            amp: float = 1.0, bias: float = 0.0, op: int = 5) -> None:
        sh = np.zeros(8, dtype=np.float64)
        arr = np.asarray(shape, dtype=np.float64).ravel()
        sh[:min(8, int(arr.size))] = arr[:8]
        plan.append({
            "name": name, "group": group, "anchor": anchor, "type": int(typ),
            "center": np.asarray(center, dtype=np.float64), "quat": _quat_normalize(quat),
            "scale": np.asarray(scale, dtype=np.float64), "shape": sh,
            "amp": float(amp), "bias": float(bias), "op": int(op),
        })

    def seg_shapes(kind: str, a: str, b: str, radius: float, **kw) -> Dict[str, Any]:
        return _segment_shape(kind, by_name[a]["position"], by_name[b]["position"], radius, **kw)

    def add_seg(name: str, group: str, anchor: str, kind: str, a: str, b: str,
                radius: float, **kw) -> None:
        s = seg_shapes(kind, a, b, radius, **kw)
        add(name, group, anchor, s["type"], s["center"], s["quat"], s["scale"], s["shape"])

    # --- Torso: two oriented ellipsoids and a rounded pelvis box around the vertebral column.
    s = seg_shapes("ellipsoid", "L3", "L5", 0.0, shape_override=[0.34, 0.29, 0.25])
    add("torso", "body", "L3", s["type"], (-0.02, -0.11, 0.08),
        by_name["L3"]["rotation"], [1.0, 1.0, 1.0], [0.34, 0.30, 0.24])
    add("chest", "body", "T4", PRIM_NAMES.index("ellipsoid"), (-0.16, 0.0, 0.09),
        by_name["T4"]["rotation"], [1.0, 1.0, 1.0], [0.23, 0.21, 0.20])
    add("pelvis", "body", "S2", PRIM_NAMES.index("rounded_box"), (0.10, -0.25, 0.08),
        by_name["S2"]["rotation"], [1.0, 1.0, 1.0], [0.22, 0.17, 0.20, 0.065])

    # --- Neck and head.
    add_seg("neck", "body", "C2", "capsule", "C2", "skull", 0.085, half_scale=0.55)
    add("skull", "head", "skull", PRIM_NAMES.index("sphere"), (-0.325, 0.19, 0.125),
        by_name["skull"]["rotation"], [1.0, 1.0, 1.0], [0.135])
    snout_dir = by_name["nose"]["position"] - by_name["skull"]["position"]
    snout_q = quat_align_y(snout_dir)
    add("snout", "head", "nose", PRIM_NAMES.index("cone"),
        (by_name["skull"]["position"] + by_name["nose"]["position"]) * 0.5,
        snout_q, [1.0, 1.0, 1.0], [0.105, 0.105, 0.040])
    jaw_dir = by_name["nose"]["position"] - by_name["skull"]["position"]
    add("jaw", "head", "jaw", PRIM_NAMES.index("cylinder"), (-0.375, 0.105, 0.165),
        quat_align_y(jaw_dir), [1.0, 1.0, 1.0], [0.070, 0.075])

    # --- Ears (lower capsule + upper cone on each side).
    for side in ("L", "R"):
        add_seg(f"ear_{side}_lower", "ear", f"ear{side}_base", "capsule",
                f"ear{side}_base", f"ear{side}_mid", 0.038, half_scale=0.52)
        add_seg(f"ear_{side}_upper", "ear", f"ear{side}_tip", "cone",
                f"ear{side}_mid", f"ear{side}_tip", 0.042, half_scale=0.55)

    # --- Forelimbs.
    for side in ("L", "R"):
        add_seg(f"arm_{side}_upper", "forelimb", f"shoulder_{side}", "capsule",
                f"shoulder_{side}", f"elbow_{side}", 0.058, half_scale=0.50)
        add_seg(f"arm_{side}_fore", "forelimb", f"elbow_{side}", "capsule",
                f"elbow_{side}", f"wrist_{side}", 0.046, half_scale=0.50)
        ps = seg_shapes("rounded_box", f"wrist_{side}", f"paw_{side}", 0.038, half_scale=0.55)
        add(f"arm_{side}_paw", "forelimb", f"paw_{side}", ps["type"], ps["center"],
            ps["quat"], [1.0, 1.0, 1.0], [0.055, 0.060, 0.040, 0.020])

    # --- Hindlimbs: big haunch ellipsoid, shin capsule, foot box.
    for side in ("L", "R"):
        th = seg_shapes("ellipsoid", f"hip_{side}", f"knee_{side}", 0.11,
                        shape_override=[0.12, 0.15, 0.11])
        add(f"leg_{side}_thigh", "hindlimb", f"hip_{side}", th["type"], th["center"],
            th["quat"], [1.0, 1.0, 1.0], [0.12, 0.15, 0.11])
        add_seg(f"leg_{side}_shin", "hindlimb", f"knee_{side}", "capsule",
                f"knee_{side}", f"hock_{side}", 0.052, half_scale=0.50)
        fs = seg_shapes("box", f"hock_{side}", f"toe_{side}", 0.045, half_scale=0.62)
        add(f"leg_{side}_foot", "hindlimb", f"toe_{side}", fs["type"], fs["center"],
            fs["quat"], [1.0, 1.0, 1.0], [0.085, 0.055, 0.042])

    # --- Tail and ground plane.
    add("tail", "tail", "tail_mid", PRIM_NAMES.index("torus"), (0.34, -0.175, 0.08),
        quat_align_y(by_name["tail_mid"]["position"] - by_name["tail_base"]["position"]),
        [1.0, 1.0, 1.0], [0.040, 0.055])
    add("ground", "floor", "ground", PRIM_NAMES.index("plane"), (0.0, 0.0, 0.0),
        np.array([0.0, 0.0, 0.0, 1.0]), [1.0, 1.0, 1.0], [-0.47], amp=1.0, bias=0.0, op=7)
    return plan


def skeleton_to_jsonable(skeleton: Dict[str, Any]) -> Dict[str, Any]:
    """Convert numpy arrays in a skeleton dict into plain JSON-serializable values."""
    def conv(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, dict):
            return {str(k): conv(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        return v
    return conv(skeleton)


def write_skeleton_overlay(skeleton: Dict[str, Any], path: str) -> None:
    """Write the compact text overlay file consumed by the C++ renderer/animate overlay."""
    lines = ["# SDFC skeleton overlay v1"]
    for j in skeleton["joints"]:
        p = np.asarray(j["position"], dtype=np.float64)
        parent = j["parent"] if j["parent"] else "-"
        lines.append("J %s %s %s %.6f %.6f %.6f %.6f" % (
            j["name"], j["group"], parent, p[0], p[1], p[2], float(j["radius"])))
    for b in skeleton["bones"]:
        lines.append("B %s %s %s %s" % (b["name"], b["a"], b["b"], b["group"]))
    for r in skeleton.get("animation_rules", []):
        ax = np.asarray(r["axis"], dtype=np.float64)
        lines.append("R %s %s %.6f %.6f %.6f %.4f %.6f %.4f" % (
            r["name"], r["joint"], ax[0], ax[1], ax[2],
            float(r["amplitude_deg"]), float(r["frequency_hz"]), float(r["phase_deg"])))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_skeleton(skeleton: Dict[str, Any], output_dir: str) -> Dict[str, str]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    js_path = out_dir / "skeleton.json"
    ov_path = out_dir / "skeleton.overlay"
    js_path.write_text(json.dumps(skeleton_to_jsonable(skeleton), indent=2) + "\n", encoding="utf-8")
    write_skeleton_overlay(skeleton, str(ov_path))
    return {"skeleton_json": str(js_path), "skeleton_overlay": str(ov_path)}
