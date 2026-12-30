#!/usr/bin/env python3
"""Controlled scene library for the Prompt 10 SDF runtime scheduler prototype.

Builds ten deterministic, hierarchy-friendly procedural SDF scenes by union and
hard CSG subtraction of exact analytical primitives (sphere, box, rounded box,
capsule, cylinder and torus).  The scene field is exactly the same scalar SDF in
the GPU baseline and hierarchical paths (leaf-local primitive lists include every
primitive whose AABB intersects an expanded leaf cell; validation compares leaf
fields and rendered outputs against the brute-force reference).

Each scene binary contains:
  header: magic 8s, num_prims, num_nodes, num_leaf_prims, num_frames,
          width, height, flags (7 uint32)
  prims: 64 bytes each (4 vec4: a, b, c, meta)
  nodes: 112 bytes each (7 vec4: bmin, bmax, bounds, lod_error,
         child03, child47, meta)
  leaf_prims: uint32 array
  cameras: 64 bytes/frame (pos+tanHalf, fwd+aspect, right, up)
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SCENE_DIR = Path("/tmp/opencode/scheduler_scenes")
WIDTH = 256
HEIGHT = 192
FOV_DEG = 45.0

MAT_NAMES = {
    0: "stone", 1: "glass", 2: "metal", 3: "emissive", 4: "foliage",
    5: "terrain", 6: "organic", 7: "dark",
}

PRIM_STRIDE = 64
NODE_STRIDE = 112


@dataclass
class Prim:
    typ: int
    a: Tuple[float, float, float]
    b: Tuple[float, float, float, float]
    c: Tuple[float, float, float, float]
    mat: int = 0
    op: int = 0
    lod: int = 0

    def aabb(self) -> Tuple[np.ndarray, np.ndarray]:
        a = np.asarray(self.a, dtype=np.float64)
        if self.typ == 0:  # sphere
            r = self.b[0]
            return a - r, a + r
        if self.typ == 1:  # box
            h = np.asarray(self.b[:3], dtype=np.float64)
            return a - h, a + h
        if self.typ == 2:  # rounded box
            h = np.asarray(self.b[:3], dtype=np.float64)
            return a - h, a + h
        if self.typ == 3:  # capsule a->b
            p0 = a; p1 = np.asarray(self.b[:3], dtype=np.float64); r = self.c[0]
            return np.minimum(p0, p1) - r, np.maximum(p0, p1) + r
        if self.typ == 4:  # cylinder axis Y: center a, b=(radius,halfheight,..)
            r, hh = self.b[0], self.b[1]
            return a - np.array([r, hh, r]), a + np.array([r, hh, r])
        if self.typ == 5:  # torus axis Y: center a, b=(major,minor)
            R, r = self.b[0], self.b[1]
            ext = np.array([R + r, r, R + r])
            return a - ext, a + ext
        raise ValueError(self.typ)

    def pack(self) -> bytes:
        # a.xyz = center/point, a.w = primitive type id, b/c = parameters,
        # meta = (material, csg op, lod level, padding)
        return struct.pack("<16f", *self.a, float(self.typ), *self.b, *self.c,
                           float(self.mat), float(self.op), float(self.lod), 0.0)


def eval_prim_np(typ: int, a: np.ndarray, b: Tuple[float, ...], c: Tuple[float, ...],
                 P: np.ndarray) -> np.ndarray:
    """Vectorized exact primitive SDF matching common.glsl evalPrim()."""
    p = P - a[None, :]
    if typ == 0:
        return np.linalg.norm(p, axis=1) - b[0]
    if typ == 1:
        h = np.asarray(b[:3], dtype=np.float64)
        q = np.abs(p) - h[None, :]
        return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(np.max(q, axis=1), 0.0)
    if typ == 2:
        h = np.asarray(b[:3], dtype=np.float64); r = c[0]
        q = np.abs(p) - (h - r)[None, :]
        return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(np.max(q, axis=1), 0.0) - r
    if typ == 3:
        p0 = a; p1 = np.asarray(b[:3], dtype=np.float64); r = c[0]
        ba = p1 - p0
        pa = P - p0[None, :]
        denom = max(float(np.dot(ba, ba)), 1e-12)
        h = np.clip((pa @ ba) / denom, 0.0, 1.0)
        return np.linalg.norm(pa - h[:, None] * ba[None, :], axis=1) - r
    if typ == 4:
        r, hh = b[0], b[1]
        q0 = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2) - r
        q1 = np.abs(p[:, 1]) - hh
        return np.minimum(np.maximum(q0, q1), 0.0) + np.sqrt(np.maximum(q0, 0.0) ** 2 + np.maximum(q1, 0.0) ** 2)
    if typ == 5:
        R, r = b[0], b[1]
        q0 = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2) - R
        return np.sqrt(q0 * q0 + p[:, 1] ** 2) - r
    raise ValueError(typ)


def eval_scene_np(prims: Sequence[Prim], P: np.ndarray, include_mask: Optional[np.ndarray] = None) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    d = np.full(len(P), 1.0e6, dtype=np.float64)
    for i, pr in enumerate(prims):
        if include_mask is not None and not include_mask[i]:
            continue
        f = eval_prim_np(pr.typ, np.asarray(pr.a, dtype=np.float64), pr.b, pr.c, P)
        if pr.op == 0:
            d = np.minimum(d, f)
        else:
            d = np.maximum(d, -f)
    return d


def _overlap(mn: np.ndarray, mx: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> bool:
    return bool(np.all(mn <= bmax + 1e-9) and np.all(mx >= bmin - 1e-9))


# ---------------------------------------------------------------------------
# Scene construction helpers
# ---------------------------------------------------------------------------
def add_sphere(out: List[Prim], center, radius, mat=0, op=0, lod=0):
    out.append(Prim(0, tuple(center), (radius, 0, 0, 0), (0, 0, 0, 0), mat, op, lod))


def add_box(out: List[Prim], center, half, mat=0, op=0, lod=0):
    out.append(Prim(1, tuple(center), (*half, 0), (0, 0, 0, 0), mat, op, lod))


def add_rbox(out: List[Prim], center, half, r, mat=0, op=0, lod=0):
    out.append(Prim(2, tuple(center), (*half, 0), (r, 0, 0, 0), mat, op, lod))


def add_capsule(out: List[Prim], a, b, r, mat=0, op=0, lod=0):
    out.append(Prim(3, tuple(a), (*b, 0), (r, 0, 0, 0), mat, op, lod))


def add_cylinder(out: List[Prim], center, radius, halfheight, mat=0, op=0, lod=0):
    out.append(Prim(4, tuple(center), (radius, halfheight, 0, 0), (0, 0, 0, 0), mat, op, lod))


def add_torus(out: List[Prim], center, major, minor, mat=0, op=0, lod=0):
    out.append(Prim(5, tuple(center), (major, minor, 0, 0), (0, 0, 0, 0), mat, op, lod))


def _h01(i, j, seed=0.0):
    return 0.5 + 0.5 * math.sin(i * 12.9898 + j * 78.233 + seed * 37.719)


def scene_definitions() -> Dict[str, Dict[str, Any]]:
    defs: Dict[str, Dict[str, Any]] = {}

    # 1. Large terrain: tiled heightfield slabs + scattered rocks/ridges.
    p: List[Prim] = []
    n = 6
    for ix in range(n):
        for iz in range(n):
            x = -0.90 + ix * 0.36
            z = -0.90 + iz * 0.36
            h = 0.07 * math.sin(ix * 0.9) * math.cos(iz * 0.7) + 0.04 * math.sin((ix + iz) * 1.7)
            add_rbox(p, (x, -0.42 + h, z), (0.195, 0.065, 0.195), 0.035, mat=5, lod=0)
    for k in range(28):
        rng_i = int(k * 7 + 1); rng_j = int(k * 13 + 5)
        x = -1.0 + 2.0 * _h01(rng_i, rng_j, 1.0)
        z = -1.0 + 2.0 * _h01(rng_i + 3, rng_j + 7, 2.0)
        h = 0.07 * math.sin((x + 0.9) / 0.36 * 0.9) * math.cos((z + 0.9) / 0.36 * 0.7)
        rr = 0.035 + 0.05 * _h01(rng_i + 9, rng_j + 2, 3.0)
        add_sphere(p, (x, -0.31 + h + rr * 0.3, z), rr, mat=0, lod=2 if k % 3 else 1)
    defs["terrain"] = {"prims": p, "description": "Large tiled heightfield terrain with scattered rocks",
                       "max_depth": 5, "target_px": 2.5}

    # 2. Dense vegetation: forest of trunks and multi-sphere canopies.
    p = []
    add_rbox(p, (0, -0.62, 0), (1.35, 0.05, 1.35), 0.02, mat=5, lod=0)
    for k in range(36):
        ix = k % 6; iz = k // 6
        x = -0.95 + ix * 0.38 + 0.07 * math.sin(k * 2.1)
        z = -0.95 + iz * 0.38 + 0.07 * math.cos(k * 1.7)
        h = 0.32 + 0.22 * _h01(k, 3, 4.0)
        add_cylinder(p, (x, -0.55 + h * 0.5, z), 0.032, h * 0.5, mat=7, lod=0)
        add_sphere(p, (x - 0.06, -0.52 + h, z), 0.16 + 0.05 * _h01(k, 7, 5.0), mat=4, lod=1)
        add_sphere(p, (x + 0.10, -0.47 + h, z + 0.05), 0.13 + 0.04 * _h01(k, 11, 6.0), mat=4, lod=2)
        add_sphere(p, (x - 0.01, -0.37 + h, z - 0.07), 0.11, mat=4, lod=2)
    defs["vegetation"] = {"prims": p, "description": "Dense forest of 36 multi-sphere canopies on trunks",
                          "max_depth": 5, "target_px": 2.5}

    # 3. Complex organic geometry: smooth-like creature from overlapping spheres/capsules.
    p = []
    add_rbox(p, (0, -0.44, 0), (0.9, 0.05, 0.65), 0.04, mat=0, lod=0)
    add_sphere(p, (0, 0.02, 0), 0.42, mat=6, lod=0)
    add_sphere(p, (0, 0.26, 0.03), 0.24, mat=6, lod=0)
    add_capsule(p, (-0.28, 0.05, 0.0), (-0.58, -0.16, 0.10), 0.09, mat=6, lod=1)
    add_capsule(p, (0.28, 0.05, 0.0), (0.58, -0.16, -0.12), 0.09, mat=6, lod=1)
    add_capsule(p, (-0.16, -0.22, 0.0), (-0.24, -0.36, 0.05), 0.085, mat=6, lod=1)
    add_capsule(p, (0.16, -0.22, 0.0), (0.24, -0.36, -0.05), 0.085, mat=6, lod=1)
    add_sphere(p, (-0.10, 0.31, 0.16), 0.06, mat=3, lod=2)
    add_sphere(p, (0.10, 0.31, 0.16), 0.06, mat=3, lod=2)
    for k in range(44):
        ang = 2 * math.pi * k / 44
        phi = -0.5 + 1.0 * _h01(k, 2, 7.0)
        cx = 0.36 * math.sin(ang) * math.cos(phi)
        cz = 0.32 * math.cos(ang) * math.cos(phi)
        cy = 0.04 + 0.32 * math.sin(phi)
        add_sphere(p, (cx, cy, cz), 0.035 + 0.025 * _h01(k, 5, 8.0), mat=6 if k % 5 else 3, lod=2)
    for k in range(10):
        add_capsule(p, (0.15 * math.sin(k), -0.24, 0.18), (0.22 * math.sin(k * 1.3), 0.18 + 0.05 * math.cos(k), 0.22), 0.022, mat=6, lod=2)
    defs["organic"] = {"prims": p, "description": "Complex organic body with limbs, orbits and small surface bumps",
                       "max_depth": 5, "target_px": 2.5}

    # 4. Mechanical assembly: rounded base, gears, pillars, bolts and through-bores.
    p = []
    add_rbox(p, (0, -0.25, 0), (0.75, 0.075, 0.55), 0.035, mat=2, lod=0)
    add_cylinder(p, (0, -0.12, 0), 0.16, 0.10, mat=2, lod=0)
    add_cylinder(p, (0, -0.05, 0), 0.075, 0.20, mat=0, op=1, lod=0)
    for i in range(4):
        x = -0.46 + (i % 2) * 0.92; z = -0.27 + (i // 2) * 0.54
        add_cylinder(p, (x, -0.08, z), 0.085, 0.13, mat=2, lod=0)
        add_cylinder(p, (x, -0.02, z), 0.032, 0.18, mat=0, op=1, lod=1)
        add_cylinder(p, (x, 0.065, z), 0.12, 0.032, mat=2, lod=1)
    for i in range(8):
        a = 2 * math.pi * i / 8
        add_sphere(p, (0.53 * math.cos(a), 0.015, 0.40 * math.sin(a)), 0.032, mat=2, lod=2)
        add_cylinder(p, (0.53 * math.cos(a), 0.005, 0.40 * math.sin(a)), 0.014, 0.045, mat=0, op=1, lod=2)
    for i in range(6):
        add_torus(p, (0, 0.02 + i * 0.075, 0.24), 0.17 + 0.01 * i, 0.015, mat=2, lod=1 if i < 3 else 2)
    for i in range(18):
        a = i * 2.1; r = 0.68
        add_rbox(p, (r * math.cos(a), -0.17, r * math.sin(a) * 0.65), (0.04, 0.04, 0.04), 0.012, mat=2, lod=2)
    defs["mechanical"] = {"prims": p, "description": "Mechanical assembly: plate, gears, ring stack, bolts and through-bores",
                          "max_depth": 5, "target_px": 2.5}

    # 5. Repeated structures: colonnade grid with repeated capitals/architrave.
    p = []
    add_rbox(p, (0, -0.55, 0), (1.25, 0.04, 1.05), 0.025, mat=0, lod=0)
    for ix in range(5):
        for iz in range(4):
            x = -0.90 + ix * 0.45; z = -0.68 + iz * 0.45
            add_cylinder(p, (x, -0.16, z), 0.06, 0.36, mat=0, lod=0)
            add_rbox(p, (x, 0.20, z), (0.11, 0.025, 0.11), 0.015, mat=0, lod=1)
            add_sphere(p, (x, 0.235, z), 0.035, mat=2, lod=2)
    for iz in range(4):
        add_box(p, (0, 0.28, -0.68 + iz * 0.45), (1.15, 0.025, 0.035), mat=0, lod=0)
    for i in range(12):
        add_torus(p, (-0.92 + i * 0.17, 0.31, -0.68), 0.065, 0.012, mat=2, lod=1 if i % 2 else 2)
    defs["repeated"] = {"prims": p, "description": "Repeated colonnade grid with capitals, beams and repeated rings",
                        "max_depth": 5, "target_px": 2.5}

    # 6. Thin features: thin plate with louvers/fins and narrow rods.
    p = []
    add_box(p, (0, 0, 0), (0.62, 0.018, 0.50), mat=0, lod=0)
    add_box(p, (0, 0.0, 0.0), (0.12, 0.30, 0.12), mat=0, op=1, lod=0)
    for i in range(14):
        x = -0.49 + i * 0.075
        add_box(p, (x, 0.08, 0), (0.006, 0.14, 0.42), mat=2, lod=1)
        add_box(p, (x, 0.23, 0), (0.012, 0.008, 0.42), mat=0, lod=1)
    for i in range(8):
        y = -0.16 - (i % 3) * 0.045; z = -0.32 + (i // 3) * 0.23
        add_capsule(p, (-0.52, y, z), (0.52, y + 0.02, z + 0.04), 0.006, mat=2, lod=2)
    for i in range(10):
        add_torus(p, (-0.42 + i * 0.095, 0.05, 0.56), 0.045, 0.006, mat=2, lod=2)
    defs["thin"] = {"prims": p, "description": "Thin plate with fragile louvers, rails, rods and small rings",
                    "max_depth": 6, "target_px": 1.5}

    # 7. Transparent and reflective objects.
    p = []
    add_rbox(p, (0, -0.42, 0), (1.05, 0.05, 0.70), 0.03, mat=0, lod=0)
    add_sphere(p, (-0.28, -0.03, 0.0), 0.32, mat=1, lod=0)       # glass sphere
    add_sphere(p, (-0.28, -0.03, 0.0), 0.20, mat=3, lod=1)       # emissive inner core
    add_sphere(p, (-0.28, -0.03, 0.0), 0.055, mat=0, lod=2)      # tiny opaque detail inside
    add_sphere(p, (0.38, 0.04, 0.10), 0.26, mat=2, lod=0)        # mirror sphere
    add_torus(p, (0.35, 0.29, -0.03), 0.19, 0.035, mat=2, lod=1)
    add_rbox(p, (0.02, -0.16, -0.38), (0.22, 0.24, 0.02), 0.02, mat=1, lod=1)  # glass slab
    add_sphere(p, (-0.55, 0.20, -0.32), 0.10, mat=1, lod=2)
    add_sphere(p, (0.58, -0.28, 0.38), 0.075, mat=2, lod=2)
    add_sphere(p, (0.10, -0.33, 0.40), 0.06, mat=3, lod=2)
    defs["transparent_reflective"] = {"prims": p, "description": "Glass and mirror spheres/slab with transparent inner details",
                                      "max_depth": 5, "target_px": 2.0}

    # 8. High-detail foreground: large smooth base with many tiny studs/details.
    p = []
    add_rbox(p, (0, -0.28, 0), (0.62, 0.09, 0.48), 0.04, mat=0, lod=0)
    add_sphere(p, (0, 0.10, 0), 0.34, mat=6, lod=0)
    add_cylinder(p, (0, 0.06, 0), 0.12, 0.28, mat=2, lod=0)
    for i in range(90):
        ang = i * 2.3999632297; rad = 0.34 + 0.04 * math.sin(i * 3.1)
        x = rad * math.cos(ang); z = rad * math.sin(ang)
        y = -0.24 + 0.08 * _h01(i, 2, 9.0)
        if i % 3 == 0:
            add_sphere(p, (x, y + 0.30 * _h01(i, 5, 10.0), z * 0.8), 0.018 + 0.01 * _h01(i, 1, 11.0), mat=2, lod=2)
        elif i % 3 == 1:
            add_rbox(p, (x * 0.85, y, z), (0.018, 0.025, 0.018), 0.006, mat=3, lod=2)
        else:
            add_capsule(p, (x * 0.7, y - 0.02, z * 0.7), (x * 0.7, y + 0.12, z * 0.7), 0.011, mat=0, lod=2)
    for i in range(24):
        ang = i * math.pi / 12
        add_torus(p, (0.6 * math.cos(ang), -0.36, 0.45 * math.sin(ang)), 0.04, 0.008, mat=2, lod=2)
    defs["high_detail_foreground"] = {"prims": p, "description": "High-detail foreground sculpture with 90+ tiny studs and rings",
                                      "max_depth": 5, "target_px": 2.0}

    # 9. Large distant geometry: distant mountain ridge/monuments plus ground.
    p = []
    add_rbox(p, (0, -0.6, 0), (1.8, 0.06, 1.8), 0.04, mat=5, lod=0)
    for i in range(9):
        x = -1.4 + i * 0.35
        h = 0.55 + 0.45 * abs(math.sin(i * 1.7 + 0.5))
        add_rbox(p, (x, -0.5 + h * 0.45, -1.3), (0.22, h * 0.55, 0.28), 0.10, mat=5, lod=0)
        add_sphere(p, (x + 0.1, -0.4 + h * 0.9, -1.3), 0.13, mat=0, lod=1)
    for i in range(30):
        a = i * 1.9; r = 1.2 + 0.5 * _h01(i, 4, 12.0)
        add_sphere(p, (r * math.cos(a), -0.50, r * math.sin(a) - 0.6), 0.045 + 0.04 * _h01(i, 6, 13.0), mat=0, lod=2)
    for i in range(4):
        add_capsule(p, (-0.6 + i * 0.4, -0.52, -0.55), (-0.6 + i * 0.4, 0.25 + 0.1 * (i % 2), -0.55), 0.025, mat=2, lod=1)
    defs["large_distant"] = {"prims": p, "description": "Large distant mountain ridge/monuments with tiny distant debris",
                             "max_depth": 5, "target_px": 2.5}

    # 10. Rapid camera / mixed scene: repeated pillars, glass sphere, mirror and thin fins.
    p = []
    add_rbox(p, (0, -0.45, 0), (1.25, 0.05, 0.95), 0.03, mat=0, lod=0)
    for ix in range(4):
        add_cylinder(p, (-0.72 + ix * 0.48, -0.12, -0.55), 0.055, 0.30, mat=0, lod=0)
        add_cylinder(p, (-0.72 + ix * 0.48, 0.19, -0.55), 0.10, 0.025, mat=5, lod=1)
    add_sphere(p, (-0.42, 0.02, 0.22), 0.24, mat=1, lod=0)
    add_sphere(p, (-0.42, 0.02, 0.22), 0.10, mat=3, lod=2)
    add_sphere(p, (0.36, 0.04, 0.10), 0.21, mat=2, lod=0)
    for i in range(8):
        add_box(p, (-0.35 + i * 0.095, 0.02, -0.18), (0.006, 0.20, 0.22), mat=2, lod=1 if i % 2 else 2)
    for i in range(22):
        a = i * 2.2; r = 0.8
        add_sphere(p, (r * math.cos(a) * 0.8, -0.34 + 0.15 * _h01(i, 3, 14.0), r * math.sin(a) * 0.6), 0.03, mat=2 if i % 4 == 0 else 0, lod=2)
    defs["rapid_camera"] = {"prims": p, "description": "Mixed repeated/glass/mirror/thin scene for rapid camera stress",
                            "max_depth": 5, "target_px": 2.0}
    return defs


# ---------------------------------------------------------------------------
# Octree construction and scene packing
# ---------------------------------------------------------------------------
class SceneTree:
    def __init__(self, prims: Sequence[Prim], max_depth: int = 5, leaf_margin: float = 0.04):
        self.prims = list(prims)
        self.max_depth = int(max_depth)
        self.leaf_margin = float(leaf_margin)
        self.p_aabb = [pr.aabb() for pr in self.prims]
        mins = np.stack([a[0] for a in self.p_aabb]); maxs = np.stack([a[1] for a in self.p_aabb])
        self.root_min = np.min(mins, axis=0) - 0.02
        self.root_max = np.max(maxs, axis=0) + 0.02
        self.nodes: List[Dict[str, Any]] = []
        self.leaf_prims: List[int] = []
        self._build(0, np.arange(len(self.prims), dtype=np.int64), self.root_min.copy(), self.root_max.copy(), 0)
        self._compute_bounds_and_lod()

    def _overlap_list(self, ids, bmin, bmax):
        out = []
        for i in ids:
            mn, mx = self.p_aabb[int(i)]
            if _overlap(mn, mx, bmin, bmax):
                out.append(int(i))
        return out

    def _build(self, parent_idx: int, ids: np.ndarray, bmin: np.ndarray, bmax: np.ndarray, depth: int):
        idx = len(self.nodes)
        if parent_idx == 0:
            pass
        node = {"bmin": bmin.copy(), "bmax": bmax.copy(), "depth": depth, "children": [-1] * 8,
                "prim_ids": [int(v) for v in ids], "leaf_offset": 0, "leaf_count": 0, "is_leaf": 0,
                "lo": 0.0, "hi": 0.0, "center_sdf": 0.0, "rho": 0.0, "lod_error": [0.0, 0.0, 0.0]}
        self.nodes.append(node)
        if depth >= self.max_depth or len(ids) == 0:
            self._make_leaf(idx)
            return idx
        c = 0.5 * (bmin + bmax)
        for code in range(8):
            cbmin = bmin.copy(); cbmax = bmax.copy()
            if code & 1: cbmin[0] = c[0]
            else: cbmax[0] = c[0]
            if code & 2: cbmin[1] = c[1]
            else: cbmax[1] = c[1]
            if code & 4: cbmin[2] = c[2]
            else: cbmax[2] = c[2]
            child_ids = self._overlap_list(ids, cbmin, cbmax)
            if not child_ids:
                continue
            child_idx = self._build(idx, np.asarray(child_ids, dtype=np.int64), cbmin, cbmax, depth + 1)
            self.nodes[idx]["children"][code] = child_idx
        if all(v < 0 for v in self.nodes[idx]["children"]):
            self._make_leaf(idx)
        return idx

    def _make_leaf(self, idx: int):
        nd = self.nodes[idx]
        nd["is_leaf"] = 1
        bmin = nd["bmin"] - self.leaf_margin
        bmax = nd["bmax"] + self.leaf_margin
        # include every primitive whose AABB intersects expanded leaf cell
        ids = []
        for i in range(len(self.prims)):
            mn, mx = self.p_aabb[i]
            if _overlap(mn, mx, bmin, bmax):
                ids.append(i)
        nd["leaf_offset"] = len(self.leaf_prims)
        nd["leaf_count"] = len(ids)
        nd["leaf_ids"] = ids
        self.leaf_prims.extend(ids)

    def _compute_bounds_and_lod(self):
        centers = np.stack([0.5 * (n["bmin"] + n["bmax"]) for n in self.nodes])
        full = eval_scene_np(self.prims, centers)
        rhos = np.array([0.5 * float(np.linalg.norm(n["bmax"] - n["bmin"])) for n in self.nodes])
        for i, n in enumerate(self.nodes):
            n["center_sdf"] = float(full[i]); n["rho"] = float(rhos[i])
            n["lo"] = float(full[i] - rhos[i]); n["hi"] = float(full[i] + rhos[i])
        # Empirical leaf local approximation errors for LOD subset selection.
        rng = np.random.default_rng(20261230)
        for i, n in enumerate(self.nodes):
            if not n["is_leaf"]:
                continue
            ids = n["leaf_ids"]
            if not ids:
                continue
            bmin = n["bmin"]; bmax = n["bmax"]
            # 8 corners + center + 4 random samples inside the cell
            corners = np.stack([np.where([(k & 1), (k & 2), (k & 4)], bmax, bmin) for k in range(8)])
            center = 0.5 * (bmin + bmax)
            extra = rng.uniform(bmin, bmax, size=(4, 3))
            S = np.vstack([corners, center[None, :], extra])
            local_prims = [self.prims[j] for j in ids]
            full_vals = eval_scene_np(local_prims, S)
            for l in range(2):
                inc = np.array([local_prims[j].lod <= l for j in range(len(ids))], dtype=bool)
                if not np.any(inc):
                    sub = np.full(len(S), 1.0e6)
                else:
                    sub = eval_scene_np(local_prims, S, inc)
                err = float(np.max(np.abs(full_vals - sub)))
                n["lod_error"][l] = min(err, 1.0e4)
            n["lod_error"][2] = 0.0

    def pack(self) -> Tuple[bytes, bytes, bytes]:
        prim_bytes = b"".join(p.pack() for p in self.prims)
        node_bytes = bytearray()
        for n in self.nodes:
            bmin = n["bmin"]; bmax = n["bmax"]
            b0 = [float(bmin[0]), float(bmin[1]), float(bmin[2]), float(n["depth"])]
            b1 = [float(bmax[0]), float(bmax[1]), float(bmax[2]), 0.0]
            bd = [n["lo"], n["hi"], n["center_sdf"], n["rho"]]
            le = [n["lod_error"][0], n["lod_error"][1], n["lod_error"][2], 0.0]
            ch = n["children"]
            meta = [n["leaf_offset"], n["leaf_count"], n["is_leaf"], 0]
            node_bytes += struct.pack("<16f", *b0, *b1, *bd, *le)
            node_bytes += struct.pack("<12i", *ch, *meta)
        leaf_bytes = struct.pack(f"<{len(self.leaf_prims)}I", *self.leaf_prims) if self.leaf_prims else b""
        return prim_bytes, bytes(node_bytes), leaf_bytes

    def field_stats(self, samples: np.ndarray) -> Dict[str, Any]:
        vals = eval_scene_np(self.prims, samples)
        return {"min": float(np.min(vals)), "max": float(np.max(vals)),
                "mean": float(np.mean(vals)), "negative_fraction": float(np.mean(vals < 0))}


def camera_basis(pos: Sequence[float], target: Sequence[float], aspect: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ro = np.asarray(pos, dtype=np.float64)
    fwd = np.asarray(target, dtype=np.float64) - ro
    fwd /= max(np.linalg.norm(fwd), 1e-12)
    up0 = np.array([0.0, 1.0, 0.0])
    if abs(float(np.dot(fwd, up0))) > 0.98:
        up0 = np.array([1.0, 0.0, 0.0])
    right = np.cross(fwd, up0); right /= max(np.linalg.norm(right), 1e-12)
    up = np.cross(right, fwd); up /= max(np.linalg.norm(up), 1e-12)
    return ro, fwd, right, up


def default_camera(tree: SceneTree, azimuth: float = 0.0, elevation: float = 0.18, distance_scale: float = 1.0):
    center = 0.5 * (tree.root_min + tree.root_max)
    radius = 0.5 * float(np.linalg.norm(tree.root_max - tree.root_min))
    tan_half = math.tan(math.radians(FOV_DEG) * 0.5)
    dist = radius / tan_half * 1.12 * distance_scale
    base_dir = np.array([math.sin(0.25 + azimuth), elevation, math.cos(0.25 + azimuth)])
    base_dir /= np.linalg.norm(base_dir)
    pos = center + base_dir * dist
    return pos, center


def build_scene_file(name: str, defn: Dict[str, Any], out_path: Path,
                     width: int = WIDTH, height: int = HEIGHT,
                     camera_frames: Optional[List[Tuple[Sequence[float], Sequence[float]]]] = None) -> Dict[str, Any]:
    tree = SceneTree(defn["prims"], max_depth=int(defn.get("max_depth", 5)), leaf_margin=0.04)
    prim_bytes, node_bytes, leaf_bytes = tree.pack()
    aspect = width / height
    if camera_frames is None:
        pos0, tgt0 = default_camera(tree)
        camera_frames = [(pos0, tgt0), (pos0, tgt0), (pos0, tgt0)]
        # frame 2: rapid camera rotation (worst case) around scene center
        center = 0.5 * (tree.root_min + tree.root_max)
        rel = pos0 - center
        ang = math.radians(28.0); ce, se = math.cos(ang), math.sin(ang)
        pos2 = center + np.array([ce * rel[0] + se * rel[2], rel[1] * 0.75 + 0.25 * np.linalg.norm(rel) * 0.2,
                                  -se * rel[0] + ce * rel[2]]) * 0.82
        camera_frames[2] = (pos2, center)
    cam_bytes = bytearray()
    for pos, target in camera_frames:
        ro, fwd, right, up = camera_basis(pos, target, aspect)
        cam_bytes += struct.pack("<4f", *ro, math.tan(math.radians(FOV_DEG) * 0.5))
        cam_bytes += struct.pack("<4f", *fwd, aspect)
        cam_bytes += struct.pack("<4f", *right, 0.0)
        cam_bytes += struct.pack("<4f", *up, 0.0)
    header = struct.pack("<8s7I", b"SCHD1\x00\x00\x00", len(tree.prims), len(tree.nodes),
                         len(tree.leaf_prims), len(camera_frames), width, height, 0)
    out_path.write_bytes(header + prim_bytes + node_bytes + leaf_bytes + bytes(cam_bytes))
    # Field/points stats
    rng = np.random.default_rng(12345)
    cornersP = rng.uniform(tree.root_min, tree.root_max, size=(2000, 3))
    stats = tree.field_stats(cornersP)
    leaf_prim_counts = [n["leaf_count"] for n in tree.nodes if n["is_leaf"]]
    leaf_count = len(leaf_prim_counts)
    return {
        "name": name, "description": defn["description"],
        "width": width, "height": height, "frames": len(camera_frames),
        "num_prims": len(tree.prims), "num_nodes": len(tree.nodes), "num_leaves": leaf_count,
        "num_leaf_prim_entries": len(tree.leaf_prims),
        "avg_leaf_prims": float(np.mean(leaf_prim_counts)) if leaf_prim_counts else 0.0,
        "max_leaf_prims": int(max(leaf_prim_counts)) if leaf_prim_counts else 0,
        "max_depth": int(max(n["depth"] for n in tree.nodes)),
        "material_counts": {MAT_NAMES[k]: sum(1 for p in tree.prims if p.mat == k) for k in sorted(set(p.mat for p in tree.prims))},
        "lod_counts": {str(k): sum(1 for p in tree.prims if p.lod == k) for k in sorted(set(p.lod for p in tree.prims))},
        "op_counts": {"union": sum(1 for p in tree.prims if p.op == 0), "subtract": sum(1 for p in tree.prims if p.op == 1)},
        "root_min": tree.root_min.tolist(), "root_max": tree.root_max.tolist(),
        "root_radius": 0.5 * float(np.linalg.norm(tree.root_max - tree.root_min)),
        "field_samples": stats,
        "file_bytes": out_path.stat().st_size,
        "scene_file": str(out_path),
        "target_px": float(defn.get("target_px", 2.0)),
        "camera_frames": [
            {"position": [float(x) for x in pos], "target": [float(x) for x in tgt]}
            for pos, tgt in camera_frames
        ],
    }


def build_all(out_dir: Path = SCENE_DIR) -> Dict[str, Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    defs = scene_definitions()
    out = {}
    for name, defn in defs.items():
        p = out_dir / f"{name}.scene"
        out[name] = build_scene_file(name, defn, p)
        out[name]["target_px"] = float(defn.get("target_px", 2.0))
    return out


if __name__ == "__main__":
    meta = build_all()
    for k, v in meta.items():
        print(k, "prims", v["num_prims"], "nodes", v["num_nodes"], "leaves", v["num_leaves"],
              "leafPrims", v["num_leaf_prim_entries"], "avgLocal", round(v["avg_leaf_prims"], 1),
              "bytes", v["file_bytes"])


def build_smooth_scene(name: str, defn: Dict[str, Any], out_path: Path, frames: int = 8,
                       width: int = WIDTH, height: int = HEIGHT) -> Dict[str, Any]:
    """Build the same geometry with a small smooth orbital/zoom camera sequence."""
    tree = SceneTree(defn["prims"], max_depth=int(defn.get("max_depth", 5)), leaf_margin=0.04)
    center = 0.5 * (tree.root_min + tree.root_max)
    radius = 0.5 * float(np.linalg.norm(tree.root_max - tree.root_min))
    tan_half = math.tan(math.radians(FOV_DEG) * 0.5)
    base_dist = radius / tan_half * 1.12
    cams = []
    for k in range(frames):
        phase = 2.0 * math.pi * k / max(frames, 1)
        az = 0.25 + 0.12 * math.sin(phase)
        el = 0.18 + 0.05 * math.sin(phase * 0.5 + 0.4)
        dist = base_dist * (1.0 + 0.025 * math.sin(phase * 1.5))
        d = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
        pos = center + d * dist
        cams.append((pos, center))
    meta = build_scene_file(name, defn, out_path, width=width, height=height, camera_frames=cams)
    meta["camera_profile"] = "smooth_orbit_zoom"
    return meta
