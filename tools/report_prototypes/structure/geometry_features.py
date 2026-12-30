#!/usr/bin/env python3
"""Geometry sampling, analytical reference fields and structural features.

Part of the standalone Prompt 06 structural SDF research prototype.  Defines a
diverse reproducible geometry suite (simple primitives, composites, repeated
and symmetric structures, adversarial cases and the Stanford bunny reference)
with explicitly documented reference conventions, plus multi-scale geometric
feature extraction (normals, curvature/concavity proxies, PCA scale/normal
distributions, connected components).
"""
from __future__ import annotations

import math
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import sdf_grammar as sg

SEED = 20261230
DOMAIN_HALF = 0.68
DOMAIN_MIN = np.array([-DOMAIN_HALF] * 3, dtype=np.float64)
DOMAIN_MAX = np.array([DOMAIN_HALF] * 3, dtype=np.float64)


# ---------------------------------------------------------------------------
# Reference fields and generic helpers
# ---------------------------------------------------------------------------

def fd_gradient(fn: Callable[[np.ndarray], np.ndarray], P: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    g = np.zeros_like(P)
    for j in range(3):
        d = np.zeros(3)
        d[j] = eps
        g[:, j] = (fn(P + d) - fn(P - d)) / (2.0 * eps)
    return g


def smooth_union_val(a, b, k: float):
    k = max(float(k), 1e-9)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + h * (a - b) - k * h * (1.0 - h)


def smooth_intersect_val(a, b, k: float):
    return -smooth_union_val(-a, -b, k)


@dataclass
class ReferenceShape:
    name: str
    category: str
    value: Callable[[np.ndarray], np.ndarray]
    sampler: Callable[[np.random.Generator, int], np.ndarray]
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    reference_kind: str = "exact analytic SDF"
    expected_primitives: Tuple[str, ...] = ()
    expected_tags: Tuple[str, ...] = ()
    expected_symmetry: Dict[str, Any] = field(default_factory=dict)
    expected_repetition: Dict[str, Any] = field(default_factory=dict)
    has_irregular: bool = False
    notes: str = ""

    def gradient(self, P: np.ndarray) -> np.ndarray:
        return fd_gradient(self.value, P)

    def surface_normals(self, P: np.ndarray) -> np.ndarray:
        g = self.gradient(P)
        n = np.linalg.norm(g, axis=-1, keepdims=True)
        n = np.where(n > 1e-8, n, 1.0)
        return g / n

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return self.sampler(rng, n)


# ---------------------------------------------------------------------------
# Primitive reference fields and samplers
# ---------------------------------------------------------------------------

def prim_value_fn(op: str, params: Sequence[float]):
    p = tuple(float(v) for v in params)

    def fn(P: np.ndarray) -> np.ndarray:
        return sg.primitive_value_grad(op, p, P)[0]

    return fn


def _radial_convex_sampler(op: str, params: Sequence[float], rng: np.random.Generator, n: int,
                           center: Optional[np.ndarray] = None) -> np.ndarray:
    cp = sg.canonical_primitive_params(op, params)
    if center is None:
        center = np.asarray(cp[:3], dtype=np.float64)
    if op == "plane":
        nrm = np.asarray(cp[:3], dtype=np.float64)
        off = cp[3]
        # two tangent directions
        a = np.array([1.0, 0.0, 0.0]) if abs(nrm[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(nrm, a); u /= np.linalg.norm(u)
        v = np.cross(nrm, u)
        pt0 = nrm * off
        ru = rng.uniform(-0.45, 0.45, n)
        rv = rng.uniform(-0.45, 0.45, n)
        return pt0[None, :] + ru[:, None] * u[None, :] + rv[:, None] * v[None, :]
    if op == "torus":
        R, r = float(cp[7]), float(cp[8])
        c = np.asarray(cp[:3])
        Rq = sg.quat_to_matrix(cp[3:7])
        u = rng.uniform(0.0, 2.0 * math.pi, n)
        v = rng.uniform(0.0, 2.0 * math.pi, n)
        rad = R + r * np.cos(v)
        local = np.stack([rad * np.cos(u), r * np.sin(v), rad * np.sin(u)], axis=1)
        return c[None, :] + local @ Rq.T
    # General convex primitive: radial bisection from an interior point.
    fn = prim_value_fn(op, params)
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    c, rb = sg.primitive_center_radius(op, params)
    if center is not None:
        c = np.asarray(center, dtype=np.float64)
    rb = max(rb, 0.05)
    lo = np.zeros(n)
    hi = np.full(n, rb * 1.8 + 0.05)
    # ensure hi outside the shape (some conservative radii may under-cover)
    for _ in range(8):
        q = c[None, :] + hi[:, None] * dirs
        f = fn(q)
        bad = f <= 0
        if not np.any(bad):
            break
        hi[bad] *= 1.5
    for _ in range(38):
        mid = 0.5 * (lo + hi)
        q = c[None, :] + mid[:, None] * dirs
        f = fn(q)
        inside = f < 0
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    t = 0.5 * (lo + hi)
    return c[None, :] + t[:, None] * dirs


def _surface_sampler_primitive(op: str, params: Sequence[float], center: Optional[np.ndarray] = None):
    pp = tuple(float(v) for v in sg.canonical_primitive_params(op, params))

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        return _radial_convex_sampler(op, pp, rng, n, center=center)
    return sampler


def _make_refined_sampler(part_samplers: Sequence[Callable], value_fn: Callable,
                          bounds_min: np.ndarray, bounds_max: np.ndarray,
                          max_attempts: int = 5,
                          part_weights: Optional[Sequence[float]] = None):
    """Sample candidate points on component surfaces and Newton-project onto the union field."""
    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        accepted: List[np.ndarray] = []
        got = 0
        for attempt in range(max_attempts):
            need = n - got
            if need <= 0:
                break
            mult = 2.2 if attempt == 0 else 3.0
            if part_weights is None:
                weights = np.ones(len(part_samplers), dtype=np.float64)
            else:
                weights = np.asarray(part_weights, dtype=np.float64)
                weights = np.maximum(weights, 1e-6)
            weights = weights / np.sum(weights)
            chunks = []
            for s, w in zip(part_samplers, weights):
                alloc = int(math.ceil(need * mult * float(w))) + 8
                chunks.append(s(rng, alloc))
            P = np.concatenate(chunks, axis=0)
            for _ in range(7):
                f = value_fn(P)
                g = fd_gradient(value_fn, P)
                g2 = np.sum(g * g, axis=1)
                good = g2 > 1e-8
                step = np.where(good, f / np.maximum(g2, 1e-12), 0.0)
                step = np.clip(step, -0.12, 0.12)
                P = P - step[:, None] * g
                P = np.clip(P, bounds_min[None, :], bounds_max[None, :])
            f = np.abs(value_fn(P))
            ok = f < 2.5e-4
            inb = np.all((P >= bounds_min[None, :] - 1e-6) & (P <= bounds_max[None, :] + 1e-6), axis=1)
            ok &= inb
            if np.any(ok):
                accepted.append(P[ok])
                got += int(np.sum(ok))
        if accepted:
            out = np.concatenate(accepted, axis=0)
            if out.shape[0] >= n:
                # Interleave components deterministically: slicing the raw
                # concatenation would bias toward the first component(s).
                idx = rng.permutation(out.shape[0])[:n]
                return out[idx]
            # repeat with a fresh attempt to reach n samples without biasing
        # final fallback: radial bisection along random directions around centroid
        # (only used when Newton cannot reach enough surface samples)
        fvals = value_fn(np.zeros((1, 3)))
        center = 0.5 * (bounds_min + bounds_max)
        fc = float(value_fn(center[None, :])[0])
        dirs = rng.normal(size=(n, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        lo = np.zeros(n); hi = np.full(n, float(np.linalg.norm(bounds_max - bounds_min)))
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            q = center[None, :] + mid[:, None] * dirs
            ff = value_fn(q)
            if fc < 0:
                inside = ff < 0
                lo = np.where(inside, mid, lo); hi = np.where(inside, hi, mid)
            else:
                # shape may surround center (e.g. shell): find last sign change
                inside = ff < 0
                lo = np.where(inside, mid, lo); hi = np.where(inside, hi, mid)
        return center[None, :] + (0.5 * (lo + hi))[:, None] * dirs
    return sampler


def _compose_value(op: str, a, b, k: float = 0.0):
    if op == "union":
        return lambda P: np.minimum(a(P), b(P))
    if op == "subtract":
        return lambda P: np.maximum(a(P), -b(P))
    if op == "intersect":
        return lambda P: np.maximum(a(P), b(P))
    if op == "smooth_union":
        return lambda P: smooth_union_val(a(P), b(P), k)
    if op == "smooth_intersect":
        return lambda P: smooth_intersect_val(a(P), b(P), k)
    if op == "smooth_subtract":
        return lambda P: -smooth_union_val(-a(P), b(P), k)
    if op == "add":
        return lambda P: a(P) + b(P)
    raise ValueError(op)


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------

def build_dataset() -> List[ReferenceShape]:
    shapes: List[ReferenceShape] = []

    def add(name, category, value_fn, sampler, expected_primitives=(), tags=(),
            sym=None, rep=None, irregular=False, kind="exact analytic SDF", notes="",
            bmin=None, bmax=None):
        shapes.append(ReferenceShape(
            name=name, category=category, value=value_fn, sampler=sampler,
            bounds_min=np.asarray(bmin if bmin is not None else DOMAIN_MIN, dtype=np.float64),
            bounds_max=np.asarray(bmax if bmax is not None else DOMAIN_MAX, dtype=np.float64),
            reference_kind=kind, expected_primitives=tuple(expected_primitives),
            expected_tags=tuple(tags), expected_symmetry=dict(sym or {}),
            expected_repetition=dict(rep or {}), has_irregular=irregular, notes=notes,
        ))

    # 1-7 simple primitives
    p = (0.0, 0.0, 0.0, 0.48)
    add("sphere", "simple", prim_value_fn("sphere", p), _surface_sampler_primitive("sphere", p),
        ("sphere",), ("primitive",), sym={"continuous_rot": True},
        notes="exact sphere SDF, centre origin r=0.48")
    q = sg.quat_mul(sg.quat_from_axis_angle((0, 0, 1), 0.32), sg.quat_from_axis_angle((0, 1, 0), -0.22))
    p = (0.03, -0.02, 0.02, *q, 0.50, 0.30, 0.37)
    add("ellipsoid", "simple", prim_value_fn("ellipsoid", p), _surface_sampler_primitive("ellipsoid", p),
        ("ellipsoid",), ("primitive", "oriented"), sym={"reflection_any": True},
        kind="implicit ellipsoid approximation (zero set exact; not exact distance)",
        notes="rotated anisotropic ellipsoid")
    q = sg.quat_mul(sg.quat_from_axis_angle((0, 1, 0), 0.42), sg.quat_from_axis_angle((1, 0, 0), 0.18))
    p = (0.02, 0.03, -0.01, *q, 0.41, 0.26, 0.33, 0.095)
    add("rounded_box", "simple", prim_value_fn("rounded_box", p), _surface_sampler_primitive("rounded_box", p),
        ("rounded_box",), ("primitive", "oriented"), sym={"reflection_any": True},
        notes="rotated rounded box")
    q = sg.quat_mul(sg.quat_from_axis_angle((0.2, 0.4, 1.0), 0.65), sg.quat_from_axis_angle((1, 0, 0), 0.2))
    p = (0.0, 0.02, -0.03, *q, 0.30, 0.16)
    add("capsule", "simple", prim_value_fn("capsule", p), _surface_sampler_primitive("capsule", p),
        ("capsule",), ("primitive", "oriented"), sym={"continuous_rot": True, "reflection_any": True},
        notes="arbitrarily oriented capsule")
    q = sg.quat_mul(sg.quat_from_axis_angle((1, 0.4, 0.1), 0.95), sg.quat_from_axis_angle((0, 1, 0), 0.15))
    p = (-0.02, 0.02, 0.0, *q, 0.34, 0.205)
    add("cylinder", "simple", prim_value_fn("cylinder", p), _surface_sampler_primitive("cylinder", p),
        ("cylinder",), ("primitive", "oriented"), sym={"continuous_rot": True, "reflection_any": True},
        notes="arbitrarily oriented cylinder")
    q = sg.quat_mul(sg.quat_from_axis_angle((0.4, 0.2, 1.0), 0.55), sg.quat_from_axis_angle((1, 0, 0), 0.25))
    p = (0.02, 0.0, 0.0, *q, 0.35, 0.20, 0.065)
    add("cone", "simple", prim_value_fn("cone", p), _surface_sampler_primitive("cone", p),
        ("cone",), ("primitive", "oriented", "approximate_value"),
        sym={"continuous_rot": True, "reflection_any": True},
        kind="explicit capped-cone implicit field (exact zero set; analytic subgradient; validity class B)",
        notes="arbitrary orientation capped cone; field max(rho-r(y),|y|-h)")
    q = sg.quat_mul(sg.quat_from_axis_angle((1, 0, 0.3), 0.35), sg.quat_from_axis_angle((0, 0, 1), -0.20))
    p = (0.0, 0.0, 0.0, *q, 0.34, 0.115)
    add("torus", "simple", prim_value_fn("torus", p), _surface_sampler_primitive("torus", p),
        ("torus",), ("primitive", "oriented"), sym={"continuous_rot_axis_local_y": True, "reflection_any": True},
        notes="rotated torus")

    # 8-13 composite structures
    f_sph = prim_value_fn("sphere", (-0.25, 0.05, 0.0, 0.26))
    qbx = sg.quat_from_axis_angle((0, 1, 0), 0.35)
    f_box = prim_value_fn("box", (0.25, -0.02, 0.0, *qbx, 0.22, 0.19, 0.18))
    val = _compose_value("smooth_union", f_sph, f_box, 0.06)
    smp = _make_refined_sampler([
        _surface_sampler_primitive("sphere", (-0.25, 0.05, 0.0, 0.26)),
        _surface_sampler_primitive("box", (0.25, -0.02, 0.0, *qbx, 0.22, 0.19, 0.18)),
    ], val, DOMAIN_MIN, DOMAIN_MAX)
    add("composite_smooth_union", "composite", val, smp, ("sphere", "box"), ("composite", "smooth_union"),
        notes="polynomial smooth union sphere+rotated box, k=0.06")

    outer = prim_value_fn("sphere", (0.0, 0.0, 0.0, 0.46))
    inner = prim_value_fn("sphere", (0.03, 0.0, 0.0, 0.275))
    val = _compose_value("subtract", outer, inner)
    smp = _make_refined_sampler([
        _surface_sampler_primitive("sphere", (0.0, 0.0, 0.0, 0.46)),
        _surface_sampler_primitive("sphere", (0.03, 0.0, 0.0, 0.275)),
    ], val, DOMAIN_MIN, DOMAIN_MAX)
    add("nested_shell", "composite", val, smp, ("sphere",), ("composite", "subtraction", "cavity"),
        notes="solid sphere minus off-centre spherical cavity")

    outer = prim_value_fn("rounded_box", (0.0, 0.0, 0.0, 1, 0, 0, 0, 0.42, 0.34, 0.35, 0.06))
    c1 = prim_value_fn("sphere", (-0.18, 0.0, 0.0, 0.13))
    c2 = prim_value_fn("sphere", (0.18, 0.0, 0.0, 0.13))
    cav = _compose_value("union", c1, c2)
    val = _compose_value("subtract", outer, cav)
    smp = _make_refined_sampler([
        _surface_sampler_primitive("rounded_box", (0.0, 0.0, 0.0, 1, 0, 0, 0, 0.42, 0.34, 0.35, 0.06)),
        _surface_sampler_primitive("sphere", (-0.18, 0.0, 0.0, 0.13)),
        _surface_sampler_primitive("sphere", (0.18, 0.0, 0.0, 0.13)),
    ], val, DOMAIN_MIN, DOMAIN_MAX)
    add("box_two_cavities", "composite", val, smp, ("rounded_box", "sphere"),
        ("composite", "subtraction", "multiple_primitives"), notes="rounded box with two spherical cavities")

    s1 = prim_value_fn("sphere", (-0.36, 0.0, 0.0, 0.20))
    s2 = prim_value_fn("sphere", (0.36, 0.0, 0.0, 0.20))
    cap = prim_value_fn("capsule", (0.0, 0.0, 0.0, 1, 0, 0, 0, 0.36, 0.045))
    val = _compose_value("union", _compose_value("union", s1, s2), cap)
    smp = _make_refined_sampler([
        _surface_sampler_primitive("sphere", (-0.36, 0.0, 0.0, 0.20)),
        _surface_sampler_primitive("sphere", (0.36, 0.0, 0.0, 0.20)),
        _surface_sampler_primitive("capsule", (0.0, 0.0, 0.0, 1, 0, 0, 0, 0.36, 0.045)),
    ], val, DOMAIN_MIN, DOMAIN_MAX)
    add("bridge_union", "composite", val, smp, ("sphere", "capsule"), ("composite", "thin_bridge", "union"),
        notes="two spheres connected by a capsule bridge")

    qb = sg.quat_from_axis_angle((1, 0, 0), 0.10)
    body = prim_value_fn("ellipsoid", (0.0, -0.07, 0.0, *qb, 0.25, 0.31, 0.20))
    head = prim_value_fn("sphere", (0.0, 0.34, 0.04, 0.15))
    earL = prim_value_fn("capsule", (0.15, 0.40, -0.01, 1, 0, 0, 0, 0.055, 0.045))
    earR = prim_value_fn("capsule", (-0.15, 0.40, -0.01, 1, 0, 0, 0, 0.055, 0.045))
    legL = prim_value_fn("capsule", (0.12, -0.25, 0.0, 1, 0, 0, 0, 0.12, 0.055))
    legR = prim_value_fn("capsule", (-0.12, -0.25, 0.0, 1, 0, 0, 0, 0.12, 0.055))
    val = _compose_value("smooth_union", _compose_value("smooth_union",
            _compose_value("smooth_union", body, head, 0.05),
            _compose_value("union", earL, earR), 0.025),
            _compose_value("union", legL, legR), 0.04)
    parts = [
        _surface_sampler_primitive("ellipsoid", (0.0, -0.07, 0.0, *qb, 0.25, 0.31, 0.20)),
        _surface_sampler_primitive("sphere", (0.0, 0.34, 0.04, 0.15)),
        _surface_sampler_primitive("capsule", (0.15, 0.40, -0.01, 1, 0, 0, 0, 0.055, 0.045)),
        _surface_sampler_primitive("capsule", (-0.15, 0.40, -0.01, 1, 0, 0, 0, 0.055, 0.045)),
        _surface_sampler_primitive("capsule", (0.12, -0.25, 0.0, 1, 0, 0, 0, 0.12, 0.055)),
        _surface_sampler_primitive("capsule", (-0.12, -0.25, 0.0, 1, 0, 0, 0, 0.12, 0.055)),
    ]
    smp = _make_refined_sampler(parts, val, DOMAIN_MIN, DOMAIN_MAX)
    add("multi_part_character", "composite", val, smp, ("ellipsoid", "sphere", "capsule"),
        ("composite", "multi_part", "symmetric"), sym={"reflection_plane": [1, 0, 0, 0]},
        notes="generic multi-part ellipsoid/sphere/capsule assembly identified only from geometry")

    base_s = prim_value_fn("sphere", (-0.17, 0.0, 0.0, 0.29))
    qbr = sg.quat_from_axis_angle((0, 1, 0), -0.15)
    base_b = prim_value_fn("rounded_box", (0.20, 0.0, 0.0, *qbr, 0.23, 0.26, 0.24, 0.06))
    base_val = _compose_value("smooth_union", base_s, base_b, 0.05)
    def irregular_val(P):
        ripple = 0.024 * np.cos(10.0 * P[:, 0]) * np.cos(10.0 * P[:, 1]) * np.cos(10.0 * P[:, 2])
        return base_val(P) + ripple
    smp_base = _make_refined_sampler([
        _surface_sampler_primitive("sphere", (-0.17, 0.0, 0.0, 0.29)),
        _surface_sampler_primitive("rounded_box", (0.20, 0.0, 0.0, *qbr, 0.23, 0.26, 0.24, 0.06)),
    ], base_val, DOMAIN_MIN, DOMAIN_MAX)
    def irregular_sampler(rng, n):
        P = smp_base(rng, n)
        for _ in range(8):
            f = irregular_val(P); g = fd_gradient(irregular_val, P)
            g2 = np.sum(g * g, axis=1)
            P = P - np.clip(f / np.maximum(g2, 1e-12), -0.08, 0.08)[:, None] * g
        return P
    add("regular_plus_irregular", "composite", irregular_val, irregular_sampler,
        ("sphere", "rounded_box"), ("composite", "regular", "irregular"),
        sym={"reflection_plane": [0, 1, 0, 0]}, irregular=True,
        kind="analytic implicit field (smooth union + bounded high-frequency ripple; zero set exact, not exact distance)",
        notes="regular smooth union plus bounded irregular ripple")

    # 14-20 repetition and symmetry structures
    spheres = [((-0.54 + 0.27 * i, 0.0, 0.0), 0.10) for i in range(5)]
    fparts = [prim_value_fn("sphere", (*c, r)) for c, r in spheres]
    val = fparts[0]
    for f in fparts[1:]:
        val = _compose_value("union", val, f)
    smp = _make_refined_sampler(
        [_surface_sampler_primitive("sphere", (*c, r)) for c, r in spheres], val, DOMAIN_MIN, DOMAIN_MAX)
    add("linear_repeated_spheres", "repetition_symmetry", val, smp, ("sphere",),
        ("repetition", "linear", "disconnected"), sym={"reflection_plane": [1, 0, 0, 0]},
        rep={"type": "linear", "count": 5, "period": [0.27, 0.0, 0.0], "varying_scale": False},
        notes="five identical separated spheres on a line, period 0.27")

    ring = []
    for k in range(6):
        a = 2.0 * math.pi * k / 6.0
        ring.append(((0.36 * math.cos(a), 0.0, 0.36 * math.sin(a)), 0.115))
    fparts = [prim_value_fn("sphere", (*c, r)) for c, r in ring]
    val = fparts[0]
    for f in fparts[1:]:
        val = _compose_value("union", val, f)
    smp = _make_refined_sampler(
        [_surface_sampler_primitive("sphere", (*c, r)) for c, r in ring], val, DOMAIN_MIN, DOMAIN_MAX)
    add("rotational_ring6", "repetition_symmetry", val, smp, ("sphere",),
        ("repetition", "circular", "disconnected"),
        sym={"rotation_axis": [0, 1, 0], "rotation_order": 6, "reflection_plane": [0, 1, 0, 0]},
        rep={"type": "circular", "count": 6, "axis": [0, 1, 0], "radius": 0.36, "varying_scale": False},
        notes="six identical spheres on a radius-0.36 ring about Y")

    spokes = []
    for k in range(6):
        a = 2.0 * math.pi * k / 6.0
        radial = np.array([math.cos(a), 0.0, math.sin(a)])
        c = radial * 0.33
        # orient capsule local Y along radial direction
        # quaternion from Y to radial
        y = np.array([0.0, 1.0, 0.0])
        axis = np.cross(y, radial)
        s = np.linalg.norm(axis)
        ang = math.atan2(s, float(np.dot(y, radial)))
        qc = sg.quat_from_axis_angle(axis, ang) if s > 1e-9 else (1.0, 0.0, 0.0, 0.0)
        params = (*c, *qc, 0.155, 0.052)
        spokes.append((params, c))
    fparts = [prim_value_fn("capsule", prm) for prm, _ in spokes]
    val = fparts[0]
    for f in fparts[1:]:
        val = _compose_value("union", val, f)
    smp = _make_refined_sampler(
        [_surface_sampler_primitive("capsule", prm) for prm, _ in spokes], val, DOMAIN_MIN, DOMAIN_MAX)
    add("radial_spokes6", "repetition_symmetry", val, smp, ("capsule",),
        ("repetition", "radial", "disconnected"),
        sym={"rotation_axis": [0, 1, 0], "rotation_order": 6},
        rep={"type": "radial", "count": 6, "axis": [0, 1, 0], "radius": 0.33, "varying_scale": False},
        notes="six separated radial capsule spokes around Y")

    # bilateral symmetric generic assembly
    qb = sg.quat_from_axis_angle((1, 0, 0), 0.10)
    body = prim_value_fn("ellipsoid", (0.0, -0.05, 0.0, *qb, 0.24, 0.34, 0.20))
    head = prim_value_fn("sphere", (0.0, 0.33, 0.04, 0.145))
    earL = prim_value_fn("capsule", (0.15, 0.39, -0.01, 1, 0, 0, 0, 0.055, 0.045))
    earR = prim_value_fn("capsule", (-0.15, 0.39, -0.01, 1, 0, 0, 0, 0.055, 0.045))
    val = _compose_value("smooth_union", _compose_value("smooth_union", body, head, 0.045),
                         _compose_value("union", earL, earR), 0.025)
    parts = [
        _surface_sampler_primitive("ellipsoid", (0.0, -0.05, 0.0, *qb, 0.24, 0.34, 0.20)),
        _surface_sampler_primitive("sphere", (0.0, 0.33, 0.04, 0.145)),
        _surface_sampler_primitive("capsule", (0.15, 0.39, -0.01, 1, 0, 0, 0, 0.055, 0.045)),
        _surface_sampler_primitive("capsule", (-0.15, 0.39, -0.01, 1, 0, 0, 0, 0.055, 0.045)),
    ]
    smp = _make_refined_sampler(parts, val, DOMAIN_MIN, DOMAIN_MAX)
    add("bilateral_symmetric", "repetition_symmetry", val, smp, ("ellipsoid", "sphere", "capsule"),
        ("symmetry", "bilateral", "multi_part"), sym={"reflection_plane": [1, 0, 0, 0]},
        notes="bilateral symmetric body/head/mirrored ear capsules, plane x=0")

    # cross of three orthogonal capsules: multiple symmetry planes and 4-fold rotations
    caps = [
        (0.0, 0.0, 0.0, 1, 0, 0, 0, 0.36, 0.085),  # along local Y -> world Y
        (0.0, 0.0, 0.0, *sg.quat_from_axis_angle((0, 0, 1), math.pi / 2), 0.36, 0.085),
        (0.0, 0.0, 0.0, *sg.quat_from_axis_angle((1, 0, 0), math.pi / 2), 0.36, 0.085),
    ]
    fs = [prim_value_fn("capsule", prm) for prm in caps]
    val = _compose_value("smooth_union", _compose_value("smooth_union", fs[0], fs[1], 0.03), fs[2], 0.03)
    smp = _make_refined_sampler([_surface_sampler_primitive("capsule", prm) for prm in caps], val, DOMAIN_MIN, DOMAIN_MAX)
    add("multiple_symmetry_planes", "repetition_symmetry", val, smp, ("capsule",),
        ("symmetry", "bilateral", "multiple_planes", "rotational"),
        sym={"reflection_planes": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
             "rotation_axes": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "rotation_order": 4},
        notes="three orthogonal smooth-unioned capsules, three mirror planes and 4-fold axes")

    grid_centers = [(x, y, 0.0) for y in (-0.17, 0.17) for x in (-0.30, 0.0, 0.30)]
    fparts = [prim_value_fn("sphere", (*c, 0.095)) for c in grid_centers]
    val = fparts[0]
    for f in fparts[1:]:
        val = _compose_value("union", val, f)
    smp = _make_refined_sampler(
        [_surface_sampler_primitive("sphere", (*c, 0.095)) for c in grid_centers], val, DOMAIN_MIN, DOMAIN_MAX)
    add("grid_2x3_spheres", "repetition_symmetry", val, smp, ("sphere",),
        ("repetition", "grid", "nested", "disconnected"),
        sym={"reflection_planes": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]},
        rep={"type": "grid", "count": 6, "rows": 2, "cols": 3, "periods": [[0.30, 0, 0], [0, 0.34, 0]], "varying_scale": False},
        notes="2x3 grid of identical spheres, nested linear factors 2 and 3")

    vary = [((-0.48, 0.0, 0.0), 0.14), ((-0.16, 0.0, 0.0), 0.105),
            ((0.16, 0.0, 0.0), 0.075), ((0.48, 0.0, 0.0), 0.052)]
    fparts = [prim_value_fn("sphere", (*c, r)) for c, r in vary]
    val = fparts[0]
    for f in fparts[1:]:
        val = _compose_value("union", val, f)
    smp = _make_refined_sampler(
        [_surface_sampler_primitive("sphere", (*c, r)) for c, r in vary], val, DOMAIN_MIN, DOMAIN_MAX)
    add("linear_varying_spheres", "repetition_symmetry", val, smp, ("sphere",),
        ("repetition", "linear", "varying_scale", "disconnected"),
        sym={"reflection_plane": [0, 1, 0, 0]},
        rep={"type": "linear", "count": 4, "period": [0.32, 0.0, 0.0], "varying_scale": True},
        notes="four separated spheres with radii 0.14/0.105/0.075/0.052 sharing a sphere template")

    # 21-25 adversarial geometry + 26 deformed repeated
    body_bump = val if False else None
    # near-symmetric with one genuinely asymmetric bump added to bilateral_symmetric
    base_val = val  # overwritten? val currently from varying spheres! rebuild reference bilateral
    # rebuild the bilateral components explicitly
    qb2 = sg.quat_from_axis_angle((1, 0, 0), 0.10)
    b_body = prim_value_fn("ellipsoid", (0.0, -0.05, 0.0, *qb2, 0.24, 0.34, 0.20))
    b_head = prim_value_fn("sphere", (0.0, 0.33, 0.04, 0.145))
    b_eL = prim_value_fn("capsule", (0.15, 0.39, -0.01, 1, 0, 0, 0, 0.055, 0.045))
    b_eR = prim_value_fn("capsule", (-0.15, 0.39, -0.01, 1, 0, 0, 0, 0.055, 0.045))
    bil_val = _compose_value("smooth_union", _compose_value("smooth_union", b_body, b_head, 0.045),
                             _compose_value("union", b_eL, b_eR), 0.025)
    bump = prim_value_fn("sphere", (0.29, 0.16, 0.11, 0.072))
    val = _compose_value("union", bil_val, bump)
    parts = [
        _surface_sampler_primitive("ellipsoid", (0.0, -0.05, 0.0, *qb2, 0.24, 0.34, 0.20)),
        _surface_sampler_primitive("sphere", (0.0, 0.33, 0.04, 0.145)),
        _surface_sampler_primitive("capsule", (0.15, 0.39, -0.01, 1, 0, 0, 0, 0.055, 0.045)),
        _surface_sampler_primitive("capsule", (-0.15, 0.39, -0.01, 1, 0, 0, 0, 0.055, 0.045)),
        _surface_sampler_primitive("sphere", (0.29, 0.16, 0.11, 0.072)),
    ]
    smp = _make_refined_sampler(parts, val, DOMAIN_MIN, DOMAIN_MAX,
                                part_weights=[8.0, 4.0, 1.0, 1.0, 1.0])
    add("near_symmetric_asymmetric", "adversarial", val, smp,
        ("ellipsoid", "sphere", "capsule"), ("symmetry", "approximate", "asymmetric_feature"),
        sym={"reflection_plane": [1, 0, 0, 0], "approximate": True}, irregular=True,
        notes="bilateral base plus one small sphere on only one side; residual must preserve the bump")

    s1 = prim_value_fn("sphere", (-0.30, 0.0, 0.0, 0.28))
    s2 = prim_value_fn("sphere", (0.30, 0.0, 0.0, 0.28))
    val = _compose_value("union", s1, s2)
    smp = _make_refined_sampler([
        _surface_sampler_primitive("sphere", (-0.30, 0.0, 0.0, 0.28)),
        _surface_sampler_primitive("sphere", (0.30, 0.0, 0.0, 0.28)),
    ], val, DOMAIN_MIN, DOMAIN_MAX)
    add("near_touching_pair", "adversarial", val, smp, ("sphere",), ("topology", "near_touching", "disconnected"),
        notes="two spheres r=0.28 separated by a 0.04 gap")

    s1 = prim_value_fn("sphere", (-0.34, 0.0, 0.0, 0.20))
    s2 = prim_value_fn("sphere", (0.34, 0.0, 0.0, 0.20))
    cap = prim_value_fn("capsule", (0.0, 0.0, 0.0, 1, 0, 0, 0, 0.34, 0.045))
    val = _compose_value("union", _compose_value("union", s1, s2), cap)
    smp = _make_refined_sampler([
        _surface_sampler_primitive("sphere", (-0.34, 0.0, 0.0, 0.20)),
        _surface_sampler_primitive("sphere", (0.34, 0.0, 0.0, 0.20)),
        _surface_sampler_primitive("capsule", (0.0, 0.0, 0.0, 1, 0, 0, 0, 0.34, 0.045)),
    ], val, DOMAIN_MIN, DOMAIN_MAX)
    add("thin_bridge_pair", "adversarial", val, smp, ("sphere", "capsule"), ("topology", "thin_bridge"),
        notes="two spheres r=0.20 connected by a thin capsule radius 0.045")

    big = prim_value_fn("sphere", (-0.22, 0.0, 0.0, 0.32))
    tiny = prim_value_fn("sphere", (0.48, 0.12, 0.0, 0.058))
    val = _compose_value("union", big, tiny)
    smp = _make_refined_sampler([
        _surface_sampler_primitive("sphere", (-0.22, 0.0, 0.0, 0.32)),
        _surface_sampler_primitive("sphere", (0.48, 0.12, 0.0, 0.058)),
    ], val, DOMAIN_MIN, DOMAIN_MAX)
    add("small_isolated", "adversarial", val, smp, ("sphere",), ("topology", "small_feature", "disconnected"),
        notes="large sphere plus tiny isolated sphere r=0.058")

    def curved_val(P):
        r = np.sqrt(np.sum(P * P, axis=-1))
        amp = 0.43 + 0.040 * np.sin(9.0 * P[:, 0]) * np.sin(9.0 * P[:, 1]) * np.sin(9.0 * P[:, 2])
        return r - amp

    def curved_sampler(rng, n):
        dirs = rng.normal(size=(n, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        lo = np.full(n, 0.25); hi = np.full(n, 0.55)
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            q = dirs * mid[:, None]
            inside = curved_val(q) < 0
            lo = np.where(inside, mid, lo); hi = np.where(inside, hi, mid)
        return 0.5 * (lo + hi)[:, None] * dirs
    add("high_curvature_ripple", "adversarial", curved_val, curved_sampler, ("sphere",),
        ("high_curvature", "irregular"), irregular=True,
        kind="analytic implicit radial field with high-frequency ripple (zero set exact; not exact distance)",
        notes="radial sphere-like field with smooth 3D sinusoidal high-frequency ripple")

    # 26 repeated with local deformation
    base_centers = [(-0.48, 0.0, 0.0), (-0.16, 0.0, 0.0), (0.16, 0.0, 0.0), (0.48, 0.0, 0.0)]
    fparts = [prim_value_fn("sphere", (*c, 0.115)) for c in base_centers]
    # local deformation on one instance: bulge ellipsoid near instance 3
    bulge = prim_value_fn("ellipsoid", (0.16, 0.085, 0.03, 1, 0, 0, 0, 0.085, 0.045, 0.070))
    val = fparts[0]
    for f in fparts[1:]:
        val = _compose_value("union", val, f)
    val = _compose_value("union", val, bulge)
    smp_parts = [_surface_sampler_primitive("sphere", (*c, 0.115)) for c in base_centers]
    smp_parts.append(_surface_sampler_primitive("ellipsoid", (0.16, 0.085, 0.03, 1, 0, 0, 0, 0.085, 0.045, 0.070)))
    smp = _make_refined_sampler(smp_parts, val, DOMAIN_MIN, DOMAIN_MAX)
    add("deformed_repeated", "adversarial", val, smp, ("sphere", "ellipsoid"),
        ("repetition", "local_deformation", "approximate"), irregular=True,
        rep={"type": "linear", "count": 4, "period": [0.32, 0.0, 0.0], "varying_scale": False,
             "approximate": True, "deformation_note": "one instance has a local oval bulge"},
        notes="four repeated spheres with a local bulge on one instance")
    return shapes


# ---------------------------------------------------------------------------
# Rabbit reference (reuses committed dense grid + RSFC samples)
# ---------------------------------------------------------------------------

def load_rabbit_reference():
    basis_dir = ROOT / "tools" / "report_prototypes" / "basis"
    if str(basis_dir) not in sys.path:
        sys.path.insert(0, str(basis_dir))
    from common import RabbitField  # type: ignore
    return RabbitField()


# ---------------------------------------------------------------------------
# Dataset splits
# ---------------------------------------------------------------------------

def _seed_for(name: str) -> int:
    return SEED + (zlib.crc32(name.encode()) & 0xFFFF)


def build_shape_data(shape: ReferenceShape, n_detect: int = 512,
                     n_train: int = 384, n_val: int = 384,
                     n_test: int = 384,
                     n_field_u: int = 192, n_field_near: int = 192) -> Dict[str, Any]:
    rng = np.random.default_rng(_seed_for(shape.name))
    detect = shape.sample(rng, n_detect)
    train = shape.sample(rng, n_train)
    val = shape.sample(rng, n_val)
    test = shape.sample(rng, n_test)
    n_detect = len(detect); n_train = len(train); n_val = len(val); n_test = len(test)
    n_detect_n = shape.surface_normals(detect)
    n_train_n = shape.surface_normals(train)
    n_val_n = shape.surface_normals(val)
    n_test_n = shape.surface_normals(test)

    def field_points(rng2, n):
        u = rng2.uniform(shape.bounds_min, shape.bounds_max, size=(n, 3))
        # near-surface points from train/val set + normal offset
        idx = rng2.integers(0, len(val), size=n)
        nearsurf = val[idx] + n_val_n[idx] * rng2.uniform(-0.16, 0.16, size=(n, 1))
        nearsurf = np.clip(nearsurf, shape.bounds_min[None, :], shape.bounds_max[None, :])
        return u, nearsurf
    rng_f = np.random.default_rng(_seed_for(shape.name) + 17)
    u_tr, near_tr = field_points(rng_f, n_field_u + n_field_near)
    rng_f2 = np.random.default_rng(_seed_for(shape.name) + 29)
    u_va, near_va = field_points(rng_f2, n_field_u + n_field_near)
    field_tr_P = np.concatenate([u_tr, near_tr], axis=0)
    field_va_P = np.concatenate([u_va, near_va], axis=0)
    field_tr_V = shape.value(field_tr_P)
    field_va_V = shape.value(field_va_P)
    rng_te = np.random.default_rng(_seed_for(shape.name) + 41)
    u_te, near_te = field_points(rng_te, n_field_u + n_field_near)
    field_te_P = np.concatenate([u_te, near_te], axis=0)
    field_te_V = shape.value(field_te_P)
    return {
        "shape": shape,
        "name": shape.name,
        "category": shape.category,
        "surface_detect": detect, "normals_detect": n_detect_n,
        "surface_train": train, "normals_train": n_train_n,
        "surface_val": val, "normals_val": n_val_n,
        "surface_test": test, "normals_test": n_test_n,
        "field_train_P": field_tr_P, "field_train_V": field_tr_V,
        "field_val_P": field_va_P, "field_val_V": field_va_V,
        "field_val_uniform_P": u_va, "field_val_near_P": near_va,
        "field_test_P": field_te_P, "field_test_V": field_te_V,
    }


def build_rabbit_data() -> Dict[str, Any]:
    rabbit = load_rabbit_reference()
    surf = rabbit.surface_pos
    nrm = rabbit.surface_normal
    rng = np.random.default_rng(SEED + 991)
    perm = rng.permutation(len(surf))
    # Use disjoint fixed subsets for detection/training/validation.
    idx_detect = perm[:1024]
    idx_train = perm[1024:2048]
    idx_val = perm[2048:3072]
    idx_test = perm[3072:4096] if len(perm) >= 4096 else perm[2048:3072]
    gmin = np.asarray(rabbit.gmin, dtype=np.float64)
    gmax = np.asarray(rabbit.gmax, dtype=np.float64)
    data = {
        "shape": ReferenceShape(
            name="rabbit", category="organic", value=rabbit.value,
            sampler=lambda rng2, n: surf[rng2.choice(len(surf), size=n, replace=False)],
            bounds_min=gmin, bounds_max=gmax,
            reference_kind="committed 128^3 trilinear FP32 grid + RSFC 12,000 surface samples/normals",
            expected_primitives=(), expected_tags=("organic", "irregular"),
            notes="Stanford bunny reference from assets/algorithms/none.sdfc grid + RSFC surface samples",
        ),
        "name": "rabbit", "category": "organic",
        "surface_detect": surf[idx_detect], "normals_detect": nrm[idx_detect],
        "surface_train": surf[idx_train], "normals_train": nrm[idx_train],
        "surface_val": surf[idx_val], "normals_val": nrm[idx_val],
        "surface_test": surf[idx_test], "normals_test": nrm[idx_test],
        "rabbit": rabbit,
    }

    def field_split(rng2, n_uniform=256, n_near=384):
        u = rng2.uniform(gmin, gmax, size=(n_uniform, 3))
        idx = rng2.integers(0, len(surf), size=n_near)
        near = surf[idx] + nrm[idx] * rng2.uniform(-0.15, 0.15, size=(n_near, 1))
        near = np.clip(near, gmin[None, :], gmax[None, :])
        P = np.concatenate([u, near], axis=0)
        V = rabbit.value(P)
        return P, V, u, near
    P_tr, V_tr, _, _ = field_split(np.random.default_rng(SEED + 992))
    P_va, V_va, u_va, near_va = field_split(np.random.default_rng(SEED + 993))
    P_te, V_te, u_te, near_te = field_split(np.random.default_rng(SEED + 994))
    data.update({
        "field_train_P": P_tr, "field_train_V": V_tr,
        "field_val_P": P_va, "field_val_V": V_va,
        "field_val_uniform_P": u_va, "field_val_near_P": near_va,
        "field_test_P": P_te, "field_test_V": V_te,
    })
    return data


def build_full_dataset(include_rabbit: bool = True) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for sh in build_dataset():
        out[sh.name] = build_shape_data(sh)
    if include_rabbit:
        out["rabbit"] = build_rabbit_data()
    return out


# ---------------------------------------------------------------------------
# Geometric features, curvature, PCA and connected components
# ---------------------------------------------------------------------------

def estimate_curvature(P: np.ndarray, N: np.ndarray, k: int = 10) -> np.ndarray:
    """Local PCA quadratic height-fit mean/Gaussian curvature proxy.

    Returns an (n,2) array [signed mean curvature proxy, |Gaussian proxy|].
    This is a point-cloud estimator, not a certified differential-geometry
    measurement.
    """
    n = P.shape[0]
    k = min(max(4, k), n - 1)
    out = np.zeros((n, 2), dtype=np.float64)
    # chunked brute-force neighbor search
    chunk = 128
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        d2 = np.sum((P[s:e, None, :] - P[None, :, :]) ** 2, axis=2)
        # exclude self
        rows = np.arange(e - s)
        d2[rows, np.arange(s, e)] = np.inf
        idx = np.argpartition(d2, kth=k, axis=1)[:, :k]
        for r in range(e - s):
            i = s + r
            nb = P[idx[r]]
            X = nb - nb.mean(axis=0)
            C = X.T @ X / max(len(nb), 1)
            vals, vecs = np.linalg.eigh(C)
            normal = vecs[:, 0]
            if np.dot(normal, N[i]) < 0:
                normal = -normal
            t1 = vecs[:, 2]; t2 = np.cross(normal, t1)
            u = X @ t1; v = X @ t2; w = X @ normal
            A = np.stack([np.ones(k), u, v, 0.5 * u * u, u * v, 0.5 * v * v], axis=1)
            try:
                coef, *_ = np.linalg.lstsq(A, w, rcond=None)
            except Exception:
                continue
            a, b, c = coef[3], coef[4], coef[5]
            mean_H = 0.5 * (a + c)
            K = a * c - b * b
            out[i, 0] = -mean_H
            out[i, 1] = K
    return out


def pca_features(P: np.ndarray) -> Dict[str, Any]:
    c = P.mean(axis=0)
    X = P - c
    C = X.T @ X / max(len(P), 1)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals = vals[order]; vecs = vecs[:, order]
    return {
        "centroid": c.tolist(),
        "covariance": C.tolist(),
        "eigenvalues": vals.tolist(),
        "axes": vecs.tolist(),
        "anisotropy": float((vals[0] - vals[2]) / max(vals[0], 1e-12)),
        "linearity": float((vals[0] - vals[1]) / max(vals[0], 1e-12)),
        "planarity": float((vals[1] - vals[2]) / max(vals[0], 1e-12)),
        "sphericity": float(vals[2] / max(vals[0], 1e-12)),
        "rms_radius": float(np.sqrt(np.mean(np.sum(X * X, axis=1)))),
    }


def normal_distribution_features(N: np.ndarray) -> Dict[str, Any]:
    # normalized orientation spread / entropy of 3D normal histogram (8x8x8 bins)
    nrm = np.linalg.norm(N, axis=1, keepdims=True)
    U = N / np.maximum(nrm, 1e-12)
    mean = U.mean(axis=0)
    axis_len = float(np.linalg.norm(mean))
    bins = np.clip(((U + 1.0) * 0.5 * 8).astype(int), 0, 7)
    codes = bins[:, 0] * 64 + bins[:, 1] * 8 + bins[:, 2]
    hist = np.bincount(codes, minlength=512).astype(np.float64)
    p = hist[hist > 0] / max(len(U), 1)
    entropy = float(-np.sum(p * np.log(p)))
    # covariance eigen ratio of normals
    vals = np.linalg.eigvalsh(U.T @ U / max(len(U), 1))
    return {
        "mean_normal": mean.tolist(),
        "orientation_coherence": axis_len,
        "normal_entropy": entropy,
        "normal_entropy_max": float(math.log(512.0)),
        "normal_cov_eigenvalues": vals.tolist(),
    }


def extract_features(data: Dict[str, Any], with_curvature: bool = True) -> Dict[str, Any]:
    P = data["surface_detect"]
    N = data["normals_detect"]
    curv = estimate_curvature(P, N, k=10) if with_curvature else np.zeros((len(P), 2))
    pca = pca_features(P)
    nd = normal_distribution_features(N)
    return {
        "pca": pca,
        "normals": nd,
        "curvature_mean_abs": float(np.mean(np.abs(curv[:, 0]))),
        "curvature_mean_abs_p90": float(np.percentile(np.abs(curv[:, 0]), 90)),
        "curvature_signed_mean": float(np.mean(curv[:, 0])),
        "curvature_gaussian_abs_mean": float(np.mean(np.abs(curv[:, 1]))),
        "concave_fraction": float(np.mean(curv[:, 0] < -1e-3)),
        "convex_fraction": float(np.mean(curv[:, 0] > 1e-3)),
        "curvature_per_point": curv,
    }


def grid_coords(bmin: np.ndarray, bmax: np.ndarray, R: int):
    xs = np.linspace(bmin[0], bmax[0], R)
    ys = np.linspace(bmin[1], bmax[1], R)
    zs = np.linspace(bmin[2], bmax[2], R)
    GX, GY, GZ = np.meshgrid(xs, ys, zs, indexing="ij")
    P = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=1)
    return P, (R, R, R), (xs, ys, zs)


def label_components_negative(shape: ReferenceShape, R: int = 36) -> Dict[str, Any]:
    P, dims, axes = grid_coords(shape.bounds_min, shape.bounds_max, R)
    vals = shape.value(P).reshape(dims)
    occ = vals < 0.0
    labels = np.zeros(dims, dtype=np.int32)
    current = 0
    component_sizes = [0]
    # BFS 6-connectivity
    from collections import deque
    visited = np.zeros(dims, dtype=bool)
    for ix in range(R):
        for iy in range(R):
            for iz in range(R):
                if occ[ix, iy, iz] and not visited[ix, iy, iz]:
                    current += 1
                    q = deque([(ix, iy, iz)])
                    visited[ix, iy, iz] = True
                    size = 0
                    while q:
                        x, y, z = q.popleft()
                        labels[x, y, z] = current
                        size += 1
                        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                            nx, ny, nz = x + dx, y + dy, z + dz
                            if 0 <= nx < R and 0 <= ny < R and 0 <= nz < R and occ[nx, ny, nz] and not visited[nx, ny, nz]:
                                visited[nx, ny, nz] = True
                                q.append((nx, ny, nz))
                    component_sizes.append(size)
    # dilate labels by one voxel to help assign surface points
    dil = labels.copy()
    for _ in range(2):
        d2 = dil.copy()
        d2[1:, :, :] = np.maximum(d2[1:, :, :], dil[:-1, :, :])
        d2[:-1, :, :] = np.maximum(d2[:-1, :, :], dil[1:, :, :])
        d2[:, 1:, :] = np.maximum(d2[:, 1:, :], dil[:, :-1, :])
        d2[:, :-1, :] = np.maximum(d2[:, :-1, :], dil[:, 1:, :])
        d2[:, :, 1:] = np.maximum(d2[:, :, 1:], dil[:, :, :-1])
        d2[:, :, :-1] = np.maximum(d2[:, :, :-1], dil[:, :, 1:])
        dil = d2
    return {"labels": labels, "dilated": dil, "axes": axes, "dims": dims, "occupancy": occ,
            "component_sizes_voxels": component_sizes, "count": current,
            "voxel_spacing": (shape.bounds_max - shape.bounds_min) / (R - 1)}


def assign_surface_components(data: Dict[str, Any], comp: Dict[str, Any]) -> np.ndarray:
    P = data["surface_detect"]
    N = data["normals_detect"]
    axes = comp["axes"]; dims = comp["dims"]; dil = comp["dilated"]
    out = np.zeros(len(P), dtype=np.int32)
    bmin = data["shape"].bounds_min; bmax = data["shape"].bounds_max
    for eps in (0.012, 0.024, 0.004, 0.0):
        Q = np.clip(P - N * eps, bmin[None, :], bmax[None, :])
        idx = []
        for a in range(3):
            ax = axes[a]
            pos = np.searchsorted(ax, Q[:, a])
            pos = np.clip(pos, 1, len(ax) - 1)
            left = ax[pos - 1]; right = ax[pos]
            pick = np.where(np.abs(Q[:, a] - left) <= np.abs(right - Q[:, a]), pos - 1, pos)
            idx.append(pick)
        labels = dil[idx[0], idx[1], idx[2]]
        out = np.where((out == 0) & (labels > 0), labels, out)
    # map unused removed labels to nearest component centroid
    used = [i for i in range(1, comp["count"] + 1) if np.sum(out == i) >= 8]
    out = np.where(np.isin(out, used), out, 0)
    for i in np.nonzero(out == 0)[0]:
        # nearest occupied voxel label among small neighborhood search is skipped
        # for large grids; assign to nearest centroid below.
        pass
    cents = {}
    for lab in used:
        pts = P[out == lab]
        cents[lab] = pts.mean(axis=0) if len(pts) else None
    valid_cents = [(lab, c) for lab, c in cents.items() if c is not None]
    for i in np.nonzero(out == 0)[0]:
        best_lab = 1; best_d = 1e9
        for lab, c in valid_cents:
            d = float(np.sum((P[i] - c) ** 2))
            if d < best_d:
                best_d = d; best_lab = lab
        out[i] = best_lab
    return out


def component_summaries(data: Dict[str, Any], comp: Dict[str, Any]) -> List[Dict[str, Any]]:
    labels = assign_surface_components(data, comp)
    P = data["surface_detect"]; N = data["normals_detect"]
    out = []
    unique = sorted(set(int(x) for x in labels if int(x) > 0))
    for lab in unique:
        pts = P[labels == lab]; nr = N[labels == lab]
        if len(pts) < 8:
            continue
        pca = pca_features(pts)
        out.append({
            "id": lab, "points": int(len(pts)),
            "centroid": pca["centroid"], "rms_radius": pca["rms_radius"],
            "eigenvalues": pca["eigenvalues"], "axes": pca["axes"],
            "normal_mean": np.mean(nr, axis=0).tolist(),
            "points_array": pts,
        })
    return out


def grid_occupancy_iou_and_thin(pred_fn: Callable, ref_shape: ReferenceShape,
                                R: int = 40, thin_threshold: float = 0.04) -> Dict[str, Any]:
    """Empirical sign IoU, sign mismatch, component count and thin recall on a fixed grid."""
    P, dims, _ = grid_coords(ref_shape.bounds_min, ref_shape.bounds_max, R)
    ref_v = ref_shape.value(P)
    pred_v = pred_fn(P)
    ref_in = ref_v < 0
    pred_in = pred_v < 0
    inter = int(np.sum(ref_in & pred_in)); union = int(np.sum(ref_in | pred_in))
    iou = float(inter / max(union, 1))
    mismatch = float(np.mean((ref_in != pred_in)))
    thin_mask = np.abs(ref_v) < thin_threshold
    thin_pred = np.abs(pred_v) < thin_threshold
    thin_recall = float(np.sum(thin_mask & thin_pred) / max(int(np.sum(thin_mask)), 1))
    # connected components of predicted occupancy (6-connectivity) and reference
    def count_comp(occ):
        labels = np.zeros(dims, dtype=np.int32); cur = 0
        from collections import deque
        visited = np.zeros(dims, dtype=bool)
        for ix in range(R):
            for iy in range(R):
                for iz in range(R):
                    if occ[ix, iy, iz] and not visited[ix, iy, iz]:
                        cur += 1
                        q = deque([(ix, iy, iz)]); visited[ix, iy, iz] = True
                        while q:
                            x, y, z = q.popleft()
                            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                                nx, ny, nz = x + dx, y + dy, z + dz
                                if 0 <= nx < R and 0 <= ny < R and 0 <= nz < R and occ[nx, ny, nz] and not visited[nx, ny, nz]:
                                    visited[nx, ny, nz] = True; q.append((nx, ny, nz))
        return cur
    return {
        "iou": iou, "sign_mismatch_rate": mismatch, "thin_recall_at_threshold": thin_recall,
        "thin_threshold": thin_threshold,
        "reference_components": count_comp(ref_in), "predicted_components": count_comp(pred_in),
        "grid_resolution": R,
    }


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    ds = build_dataset()
    print("synthetic shapes", len(ds))
    for sh in ds[:3]:
        d = build_shape_data(sh)
        print(sh.name, len(d["surface_train"]), float(np.mean(np.abs(sh.value(d["surface_val"])))))
    rb = build_rabbit_data()
    print("rabbit", len(rb["surface_val"]), rb["shape"].reference_kind)
    print("built in", time.perf_counter() - t0)
