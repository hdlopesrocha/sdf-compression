#!/usr/bin/env python3
"""Multi-resolution research dataset, reference fields and split protocol.

Dataset includes 10 analytic/reference geometries, three procedural aircraft
complexity levels (original deterministic CSG generator) and the committed
Stanford bunny reference (128^3 trilinear grid + 12,000 RSFC surface samples).
All shapes share one normalised model domain and disjoint deterministic
train/validation/test splits.
"""
from __future__ import annotations

import math
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import field_primitives as fp
import aircraft_generator as ag

SEED = 20261230
MODEL_HALF = 0.68
MODEL_MIN = np.array([-MODEL_HALF] * 3, dtype=np.float64)
MODEL_MAX = np.array([MODEL_HALF] * 3, dtype=np.float64)
UNIFORM_HALF = 0.62


def _ensure_basis_path():
    p = ROOT / "tools" / "report_prototypes" / "basis"
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def fd_gradient(fn, P: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return fp.fd_gradient(fn, P, eps=eps)


@dataclass
class Shape:
    name: str
    category: str
    value: Callable[[np.ndarray], np.ndarray]
    surf_sampler: Callable[[np.random.Generator, int], np.ndarray]
    description: str
    reference_kind: str
    tags: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)


def _normals(shape: Shape, P: np.ndarray) -> np.ndarray:
    g = fd_gradient(shape.value, P, eps=1e-5)
    n = np.linalg.norm(g, axis=1, keepdims=True)
    return g / np.maximum(n, 1e-12)


def _sample_mesh_surface(verts: np.ndarray, faces: np.ndarray):
    p0 = verts[faces[:, 0]]
    p1 = verts[faces[:, 1]]
    p2 = verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    cdf = np.cumsum(areas)
    cdf = cdf / max(cdf[-1], 1e-15)

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        fi = np.searchsorted(cdf, rng.random(n), side="right")
        fi = np.clip(fi, 0, len(faces) - 1)
        u = rng.random(n)
        v = rng.random(n)
        flip = (u + v) > 1.0
        u = np.where(flip, 1.0 - u, u)
        v = np.where(flip, 1.0 - v, v)
        return p0[fi] + u[:, None] * (p1[fi] - p0[fi]) + v[:, None] * (p2[fi] - p0[fi])

    return sampler


def _sphere_sampler(radius: float, center=(0, 0, 0)):
    c = np.asarray(center, dtype=np.float64)

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        d = rng.normal(size=(n, 3))
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        return c[None, :] + radius * d

    return sampler


def _ellipsoid_sampler(radii, center=(0, 0, 0)):
    c = np.asarray(center, dtype=np.float64)
    r = np.asarray(radii, dtype=np.float64)

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        d = rng.normal(size=(n, 3))
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        # Points on ellipsoid along direction are not radial; solve quadratic
        # along ray from centre: t = 1 / sqrt(sum((d/r)^2)).
        t = 1.0 / np.sqrt(np.sum((d / r[None, :]) ** 2, axis=1))
        return c[None, :] + d * t[:, None]

    return sampler


def _box_sampler(half, center=(0, 0, 0), rounding=0.0):
    c = np.asarray(center, dtype=np.float64)
    h = np.asarray(half, dtype=np.float64) - max(rounding, 0.0)

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        # sample faces proportional to area
        areas = np.array([h[1] * h[2], h[1] * h[2], h[0] * h[2], h[0] * h[2], h[0] * h[1], h[0] * h[1]])
        faces = rng.choice(6, size=n, p=areas / areas.sum())
        pts = rng.uniform(-1.0, 1.0, size=(n, 3)) * h[None, :]
        for face_id in range(6):
            mask = faces == face_id
            if not np.any(mask):
                continue
            ax = face_id // 2
            sgn = 1.0 if face_id % 2 == 0 else -1.0
            pts[mask, ax] = sgn * h[ax]
        return c[None, :] + pts

    return sampler


def _torus_sampler(major: float, minor: float, center=(0, 0, 0)):
    c = np.asarray(center, dtype=np.float64)

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        u = rng.uniform(0, 2 * math.pi, n)
        v = rng.uniform(0, 2 * math.pi, n)
        rad = major + minor * np.cos(v)
        return c[None, :] + np.stack([rad * np.cos(u), rad * np.sin(u), minor * np.sin(v)], axis=1)

    return sampler


def _capsule_sampler(a, b, radius):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        d = rng.normal(size=(n, 3))
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        u = rng.uniform(0.0, 1.0, n)
        axis_pts = a[None, :] + u[:, None] * (b - a)[None, :]
        # Add sphere caps: shift cap points by ±axis direction
        axis = (b - a) / np.linalg.norm(b - a)
        cap = np.where((u < 0.2)[:, None], -axis[None, :] * radius, 0.0)
        cap = np.where((u > 0.8)[:, None], axis[None, :] * radius, cap)
        return axis_pts + cap + d * radius

    return sampler


def _hollow_sampler(r_outer: float, r_inner: float):
    so = _sphere_sampler(r_outer)
    si = _sphere_sampler(r_inner)

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        k = int(n * 0.68)
        return np.concatenate([so(rng, k), si(rng, n - k)], axis=0)

    return sampler


def _repeated_sampler():
    centers = [(-0.42 + 0.168 * i, 0.10 * math.sin(i * 1.2), 0.04 * math.cos(i * 0.9)) for i in range(6)]
    r = 0.095

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        idx = rng.integers(0, len(centers), size=n)
        d = rng.normal(size=(n, 3))
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        c = np.asarray(centers)[idx]
        return c + d * r

    return sampler


def _ripple_value(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    r = np.linalg.norm(P, axis=1)
    theta = np.arctan2(P[:, 1], P[:, 0])
    phi = np.arccos(np.clip(P[:, 2] / np.maximum(r, 1e-9), -1.0, 1.0))
    R = 0.40 + 0.045 * np.sin(7.0 * theta) * np.sin(5.0 * phi) + 0.015 * np.cos(9.0 * phi)
    return r - R


def _ripple_sampler():
    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        d = rng.normal(size=(n, 3))
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        theta = np.arctan2(d[:, 1], d[:, 0])
        phi = np.arccos(np.clip(d[:, 2], -1.0, 1.0))
        R = 0.40 + 0.045 * np.sin(7.0 * theta) * np.sin(5.0 * phi) + 0.015 * np.cos(9.0 * phi)
        return d * R[:, None]

    return sampler


def _repeated_value(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    f = np.full(len(P), 10.0)
    for i in range(6):
        c = (-0.42 + 0.168 * i, 0.10 * math.sin(i * 1.2), 0.04 * math.cos(i * 0.9))
        f = fp.smin(f, fp.sphere(P, c, 0.095), 0.008)
    return f


def build_dataset(include_aircraft: bool = True, include_rabbit: bool = True) -> List[Shape]:
    shapes: List[Shape] = []
    shapes.append(Shape(
        "sphere", "simple", lambda P: fp.sphere(P, (0, 0, 0), 0.46), _sphere_sampler(0.46),
        "Analytic sphere radius 0.46", "exact Euclidean SDF", ("smooth", "simple")))
    shapes.append(Shape(
        "ellipsoid", "simple",
        lambda P: fp.ellipsoid(P, (0, 0, 0), (0.56, 0.34, 0.26)), _ellipsoid_sampler((0.56, 0.34, 0.26)),
        "Analytic ellipsoid radii (0.56,0.34,0.26)", "rational ellipsoid SDF (exact zero set)", ("curved", "anisotropic")))
    shapes.append(Shape(
        "box", "simple",
        lambda P: fp.box(P, (0, 0, 0), (0.42, 0.31, 0.23), rounding=0.03),
        _box_sampler((0.42, 0.31, 0.23), rounding=0.03),
        "Rounded box half-extents (0.42,0.31,0.23), radius 0.03", "exact rounded-box SDF", ("sharp", "flat")))
    shapes.append(Shape(
        "torus", "simple",
        lambda P: fp.torus(P, (0, 0, 0), 0.33, 0.14), _torus_sampler(0.33, 0.14),
        "Analytic torus major 0.33 minor 0.14", "exact Euclidean torus SDF", ("genus1", "curved")))
    shapes.append(Shape(
        "capsule", "simple",
        lambda P: fp.capsule(P, (-0.34, 0, 0), (0.34, 0, 0), 0.20), _capsule_sampler((-0.34, 0, 0), (0.34, 0, 0), 0.20),
        "Analytic capsule segment [-0.34,0.34]x radius 0.20", "exact Euclidean capsule SDF", ("elongated", "smooth")))
    shapes.append(Shape(
        "thin_slab", "adversarial",
        lambda P: fp.box(P, (0, 0, 0), (0.56, 0.40, 0.045), rounding=0.015),
        _box_sampler((0.56, 0.40, 0.045), rounding=0.015),
        "Thin rounded slab half-extents (0.56,0.40,0.045)", "exact rounded-box SDF", ("thin", "high_frequency")))
    shapes.append(Shape(
        "hollow_shell", "adversarial",
        lambda P: fp.smax(fp.sphere(P, (0, 0, 0), 0.46), -fp.sphere(P, (0, 0, 0), 0.34), 0.0),
        _hollow_sampler(0.46, 0.34),
        "Hollow spherical shell radii 0.46/0.34", "exact CSG SDF", ("cavity", "topology")))
    shapes.append(Shape(
        "disconnected_parts", "adversarial",
        lambda P: fp.smin(fp.sphere(P, (-0.32, 0, 0), 0.22), fp.sphere(P, (0.28, 0.09, 0.04), 0.17), 0.0),
        lambda rng, n: np.concatenate([_sphere_sampler(0.22, (-0.32, 0, 0))(rng, n // 2),
                                       _sphere_sampler(0.17, (0.28, 0.09, 0.04))(rng, n - n // 2)], axis=0),
        "Two disconnected spheres radii 0.22 and 0.17", "exact CSG SDF", ("disconnected", "topology")))
    shapes.append(Shape(
        "repeated_structures", "structural",
        _repeated_value, _repeated_sampler(),
        "Six smoothly-unioned spokes along x with small deterministic offsets",
        "exact CSG SDF", ("repeated", "structural")))
    shapes.append(Shape(
        "curved_ripple", "adversarial",
        _ripple_value, _ripple_sampler(),
        "Radially rippled sphere R(theta,phi)=0.40+0.045 sin7theta sin5phi+0.015 cos9phi",
        "analytic implicit zero-set field (not exact Euclidean distance)", ("high_frequency", "curved")))
    if include_aircraft:
        air = ag.generate_all()
        for level in ("low", "medium", "high"):
            d = air[level]
            verts, faces = d["verts"], d["faces"]
            shapes.append(Shape(
                f"aircraft_{level}", "aircraft",
                d["value"], _sample_mesh_surface(verts, faces),
                f"Original procedural aircraft ({level}) from {len(d['parts'])} CSG parts; "
                f"watertight mesh {len(verts)} vertices / {len(faces)} triangles",
                "analytic CSG field + deterministic marching-tetrahedra triangle mesh",
                ("aircraft", "structural", level),
                metadata={"mesh": d["meta"]["mesh"], "parts": len(d["parts"]),
                          "obj": str(d["obj"].relative_to(ROOT))}))
    if include_rabbit:
        _ensure_basis_path()
        from common import RabbitField  # type: ignore
        rabbit = RabbitField()
        surf = rabbit.surface_pos
        gmin = np.asarray(rabbit.gmin, dtype=np.float64)
        gmax = np.asarray(rabbit.gmax, dtype=np.float64)

        def rabbit_value(P, _r=rabbit):
            P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
            # Evaluate in grid domain; outside grid extrapolate with positive
            # far-field clamp (same convention as committed trilinear grid).
            return _r.value(P)

        def rabbit_sampler(rng, n, _surf=surf):
            return _surf[rng.choice(len(_surf), size=n, replace=False)]

        shapes.append(Shape(
            "rabbit", "organic", rabbit_value, rabbit_sampler,
            "Stanford bunny committed 128^3 trilinear FP32 reference grid + RSFC 12,000 surface samples",
            "high-quality mesh-derived trilinear reference (not an exact analytic SDF)",
            ("organic", "irregular", "high_frequency"),
            metadata={"grid_min": gmin.tolist(), "grid_max": gmax.tolist(),
                      "grid_dim": int(rabbit.grid.shape[0])}))
    return shapes


def _seed_for(name: str, salt: int = 0) -> int:
    return SEED + (zlib.crc32(name.encode()) & 0xFFFF) + salt * 1009


def make_splits(shape: Shape, n_surf_train: int = 320, n_surf_val: int = 160,
                n_surf_test: int = 192, n_uniform_train: int = 520,
                n_uniform_val: int = 180, n_near_train: int = 520,
                n_near_val: int = 240, n_near_test: int = 260,
                n_uniform_test: int = 220) -> Dict[str, Any]:
    """Deterministic disjoint surface/field splits in the common domain."""
    rng = np.random.default_rng(_seed_for(shape.name))
    s_tr = shape.surf_sampler(rng, n_surf_train)
    s_va = shape.surf_sampler(rng, n_surf_val)
    s_te = shape.surf_sampler(rng, n_surf_test)
    n_tr = _normals(shape, s_tr)
    n_va = _normals(shape, s_va)
    n_te = _normals(shape, s_te)

    rng_u = np.random.default_rng(_seed_for(shape.name, 1))
    u_tr = rng_u.uniform(-UNIFORM_HALF, UNIFORM_HALF, size=(n_uniform_train, 3))
    u_va = rng_u.uniform(-UNIFORM_HALF, UNIFORM_HALF, size=(n_uniform_val, 3))
    u_te = rng_u.uniform(-UNIFORM_HALF, UNIFORM_HALF, size=(n_uniform_test, 3))

    def near_set(s, n, rng2, n_off):
        idx = rng2.integers(0, len(s), size=n_off)
        off = rng2.uniform(-0.16, 0.16, size=(n_off, 1))
        q = s[idx] + n[idx] * off
        return np.clip(q, -MODEL_HALF + 0.005, MODEL_HALF - 0.005)

    rng_n = np.random.default_rng(_seed_for(shape.name, 2))
    near_tr = near_set(s_tr, n_tr, rng_n, n_near_train)
    near_va = near_set(s_va, n_va, rng_n, n_near_val)
    near_te = near_set(s_te, n_te, rng_n, n_near_test)
    P_tr = np.concatenate([u_tr, near_tr, s_tr], axis=0)
    P_va = np.concatenate([u_va, near_va, s_va], axis=0)
    P_te = np.concatenate([u_te, near_te], axis=0)
    V_tr = shape.value(P_tr)
    V_va = shape.value(P_va)
    V_te = shape.value(P_te)
    return {
        "shape": shape,
        "name": shape.name,
        "category": shape.category,
        "surface_train": s_tr, "normals_train": n_tr,
        "surface_val": s_va, "normals_val": n_va,
        "surface_test": s_te, "normals_test": n_te,
        "field_train_P": P_tr, "field_train_V": V_tr,
        "field_val_P": P_va, "field_val_V": V_va,
        "field_test_P": P_te, "field_test_V": V_te,
    }


def build_all_data(include_aircraft: bool = True, include_rabbit: bool = True) -> Dict[str, Dict[str, Any]]:
    out = {}
    for sh in build_dataset(include_aircraft, include_rabbit):
        out[sh.name] = make_splits(sh)
    return out


def surface_normals_fd(shape: Shape, P: np.ndarray) -> np.ndarray:
    return _normals(shape, P)


if __name__ == "__main__":
    import time
    t = time.perf_counter()
    data = build_all_data()
    print(f"built {len(data)} shapes in {time.perf_counter()-t:.2f}s")
    for k, d in data.items():
        print(k, len(d["field_train_P"]), len(d["field_test_P"]), len(d["surface_test"]),
              float(np.min(d["field_test_V"])), float(np.max(d["field_test_V"])))
