#!/usr/bin/env python3
"""Front-ends: build USIR modules from analytical/CSG, MESP/GLDCL/structural
programs, and approximate mathematical representation families.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(HERE), str(ROOT / "tools" / "report_prototypes" / "multiresolution"),
          str(ROOT / "tools" / "report_prototypes" / "evolution"),
          str(ROOT / "tools" / "report_prototypes" / "basis"),
          str(ROOT / "tools" / "report_prototypes" / "structure"),
          str(ROOT / "tools" / "report_prototypes" / "mesp"),
          str(ROOT / "tools" / "report_prototypes" / "gldcl")):
    if p not in sys.path:
        sys.path.insert(0, p)

import universal_ir as uir
import universal_eval as ue

import field_primitives as fp
import geometry_analysis as ga

DOMAIN_MIN = (-0.62, -0.62, -0.62)
DOMAIN_MAX = (0.62, 0.62, 0.62)
DOMAIN_HALF = 0.62


# ---------------------------------------------------------------------------
# Reference geometry definitions
# ---------------------------------------------------------------------------
def _part_to_fn(part: Dict[str, Any], P: np.ndarray) -> np.ndarray:
    typ = part["type"]
    if typ == "sphere":
        return fp.sphere(P, part["center"], part["radius"])
    if typ == "ellipsoid":
        return fp.ellipsoid(P, part["center"], part["radii"], part.get("quat"))
    if typ in ("box", "rounded_box"):
        return fp.box(P, part["center"], part["half"], part.get("quat"), part.get("rounding", 0.0))
    if typ == "cylinder":
        return fp.cylinder(P, part["center"], part["radius"], part["half_height"], part.get("quat"))
    if typ == "cone":
        return fp.cone(P, part["center"], part["radius_bottom"], part["radius_top"],
                       part["half_height"], part.get("quat"))
    if typ == "torus":
        return fp.torus(P, part["center"], part["major"], part["minor"], part.get("quat"))
    if typ == "plane":
        return fp.plane(P, part["normal"], part["offset"])
    if typ == "capsule":
        return fp.capsule(P, part["a"], part["b"], part["radius"])
    raise ValueError(f"unknown part {typ}")


def evaluate_parts_reference(parts: Sequence[Dict[str, Any]], P: np.ndarray) -> np.ndarray:
    """Reference field matching field_primitives.evaluate_parts exactly."""
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    f = np.full(P.shape[0], 10.0, dtype=np.float64)
    for i, part in enumerate(parts):
        g = _part_to_fn(part, P)
        op = part.get("op", "union")
        k = float(part.get("k", 0.0))
        if i == 0:
            f = g
        elif op == "union":
            f = fp.smin(f, g, k) if k > 0 else np.minimum(f, g)
        elif op == "subtract":
            f = fp.smax(f, -g, k) if k > 0 else np.maximum(f, -g)
        elif op == "intersect":
            f = fp.smax(f, g, k) if k > 0 else np.maximum(f, g)
        else:
            raise ValueError(op)
    return f


def _q_euler(rx=0.0, ry=0.0, rz=0.0):
    return fp.quat_from_euler_deg(rx, ry, rz)


def aircraft_parts() -> List[Dict[str, Any]]:
    """Deterministic twin-engine swept-wing aircraft CSG assembly (analytic reference)."""
    q_wing_r = _q_euler(0, 0, 18.0)
    q_wing_l = _q_euler(0, 0, -18.0)
    q_tail_r = _q_euler(0, 0, 12.0)
    q_tail_l = _q_euler(0, 0, -12.0)
    q_eng = _q_euler(0, 90.0, 0)  # local z -> roughly x for nacelles
    parts = [
        {"type": "capsule", "a": (-0.44, 0.0, 0.0), "b": (0.30, 0.0, 0.0), "radius": 0.095, "op": "union"},
        {"type": "ellipsoid", "center": (0.42, 0.0, 0.0), "radii": (0.16, 0.080, 0.078), "op": "union", "k": 0.045},
        {"type": "ellipsoid", "center": (0.20, 0.0, 0.085), "radii": (0.125, 0.060, 0.048), "op": "union", "k": 0.025},
        {"type": "rounded_box", "center": (0.0, 0.27, -0.010), "half": (0.155, 0.245, 0.017),
         "quat": q_wing_r, "rounding": 0.012, "op": "union", "k": 0.030},
        {"type": "rounded_box", "center": (0.0, -0.27, -0.010), "half": (0.155, 0.245, 0.017),
         "quat": q_wing_l, "rounding": 0.012, "op": "union", "k": 0.030},
        {"type": "rounded_box", "center": (-0.43, 0.10, 0.0), "half": (0.090, 0.105, 0.011),
         "quat": q_tail_r, "rounding": 0.008, "op": "union", "k": 0.018},
        {"type": "rounded_box", "center": (-0.43, -0.10, 0.0), "half": (0.090, 0.105, 0.011),
         "quat": q_tail_l, "rounding": 0.008, "op": "union", "k": 0.018},
        {"type": "rounded_box", "center": (-0.44, 0.0, 0.095), "half": (0.090, 0.012, 0.105),
         "quat": _q_euler(-8.0, 0, 0), "rounding": 0.008, "op": "union", "k": 0.018},
        {"type": "cylinder", "center": (0.12, 0.25, -0.095), "radius": 0.052, "half_height": 0.125,
         "quat": q_eng, "op": "union", "k": 0.020},
        {"type": "cylinder", "center": (0.12, -0.25, -0.095), "radius": 0.052, "half_height": 0.125,
         "quat": q_eng, "op": "union", "k": 0.020},
        {"type": "torus", "center": (0.245, 0.25, -0.095), "major": 0.050, "minor": 0.012,
         "quat": q_eng, "op": "union", "k": 0.010},
        {"type": "torus", "center": (0.245, -0.25, -0.095), "major": 0.050, "minor": 0.012,
         "quat": q_eng, "op": "union", "k": 0.010},
        {"type": "rounded_box", "center": (0.075, 0.535, 0.020), "half": (0.060, 0.008, 0.055),
         "quat": _q_euler(0, 0, -12.0), "rounding": 0.006, "op": "union", "k": 0.010},
        {"type": "rounded_box", "center": (0.075, -0.535, 0.020), "half": (0.060, 0.008, 0.055),
         "quat": _q_euler(0, 0, 12.0), "rounding": 0.006, "op": "union", "k": 0.010},
        {"type": "capsule", "a": (0.57, 0.0, 0.0), "b": (0.66, 0.0, 0.0), "radius": 0.007,
         "op": "union", "k": 0.006},
        {"type": "sphere", "center": (-0.07, 0.58, 0.06), "radius": 0.028, "op": "union", "k": 0.010},
        {"type": "rounded_box", "center": (0.27, 0.0, 0.095), "half": (0.035, 0.060, 0.012),
         "quat": _q_euler(0, 0, 25.0), "rounding": 0.005, "op": "subtract", "k": 0.012},
    ]
    return parts


def architecture_parts() -> List[Dict[str, Any]]:
    parts = [
        {"type": "rounded_box", "center": (0.0, 0.0, -0.44), "half": (0.54, 0.52, 0.045),
         "rounding": 0.015, "op": "union"},
        {"type": "rounded_box", "center": (0.0, 0.0, 0.30), "half": (0.54, 0.52, 0.040),
         "rounding": 0.012, "op": "union"},
    ]
    for sx in (-0.36, 0.0, 0.36):
        for sy in (-0.34, 0.0, 0.34):
            parts.append({"type": "box", "center": (sx, sy, -0.07), "half": (0.050, 0.050, 0.32),
                          "op": "union"})
    # repeated roof rafters and arched openings
    for sx in (-0.30, 0.0, 0.30):
        parts.append({"type": "box", "center": (sx, 0.0, 0.355), "half": (0.028, 0.46, 0.035),
                      "op": "union"})
    for sy in (-0.50, 0.50):
        for sx in (-0.30, 0.0, 0.30):
            parts.append({"type": "box", "center": (sx, sy, 0.22), "half": (0.065, 0.055, 0.10),
                          "op": "subtract"})
    return parts


def thin_concavity_parts() -> List[Dict[str, Any]]:
    return [
        {"type": "rounded_box", "center": (0.0, 0.0, 0.0), "half": (0.56, 0.40, 0.048),
         "rounding": 0.016, "op": "union"},
        {"type": "cylinder", "center": (0.0, 0.0, 0.0), "radius": 0.165, "half_height": 0.30,
         "op": "subtract"},
        {"type": "box", "center": (0.33, 0.0, 0.0), "half": (0.14, 0.055, 0.24),
         "op": "subtract"},
        {"type": "box", "center": (-0.28, 0.0, 0.0), "half": (0.12, 0.050, 0.24),
         "op": "subtract"},
        {"type": "rounded_box", "center": (0.0, 0.30, 0.0), "half": (0.32, 0.030, 0.060),
         "rounding": 0.010, "op": "union", "k": 0.015},
        {"type": "sphere", "center": (-0.42, -0.30, 0.0), "radius": 0.040, "op": "union", "k": 0.010},
        {"type": "torus", "center": (0.42, -0.30, 0.0), "major": 0.070, "minor": 0.020,
         "op": "union", "k": 0.010},
    ]


def mechanical_parts() -> List[Dict[str, Any]]:
    parts = [{"type": "rounded_box", "center": (0.0, 0.0, -0.075),
              "half": (0.45, 0.31, 0.065), "rounding": 0.025, "op": "union"}]
    for sx in (-0.30, 0.30):
        for sy in (-0.20, 0.20):
            parts.append({"type": "cylinder", "center": (sx, sy, 0.025), "radius": 0.075,
                          "half_height": 0.095, "op": "union", "k": 0.012})
    parts.append({"type": "cylinder", "center": (0.0, 0.0, -0.01), "radius": 0.14,
                  "half_height": 0.10, "op": "union", "k": 0.020})
    parts.append({"type": "cylinder", "center": (0.0, 0.0, 0.0), "radius": 0.052,
                  "half_height": 0.40, "op": "subtract", "k": 0.0})
    return parts


def _shape_reference_definitions():
    import evolution_dataset as ed
    import importlib.util
    bc_path = ROOT / "tools" / "report_prototypes" / "basis" / "common.py"
    spec = importlib.util.spec_from_file_location("basis_common_usir", bc_path)
    bc = importlib.util.module_from_spec(spec)
    sys.modules["basis_common_usir"] = bc
    spec.loader.exec_module(bc)
    RabbitField = bc.RabbitField

    def rabbit_fn(P):
        # use the committed reference field through basis RabbitField
        if not hasattr(rabbit_fn, "_rf"):
            rabbit_fn._rf = RabbitField()
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        return rabbit_fn._rf.value(P)

    curriculum = {s.name: s for s in ga.build_dataset(include_aircraft=True, include_rabbit=True)}
    curved = curriculum["curved_ripple"]
    return {
        "sphere": {
            "kind": "analytic", "family": "analytical",
            "parts": [{"type": "sphere", "center": (0, 0, 0), "radius": 0.46, "op": "union"}],
            "fn": lambda P: fp.sphere(P, (0, 0, 0), 0.46),
            "description": "exact analytic sphere r=0.46",
            "sampler_kind": "sphere",
        },
        "torus": {
            "kind": "analytic", "family": "analytical",
            "parts": [{"type": "torus", "center": (0, 0, 0), "major": 0.33, "minor": 0.14, "op": "union"}],
            "fn": lambda P: fp.torus(P, (0, 0, 0), 0.33, 0.14),
            "description": "exact analytic torus major=0.33 minor=0.14",
            "sampler_kind": "torus",
        },
        "mechanical_assembly": {
            "kind": "analytic", "family": "analytical_csg",
            "parts": mechanical_parts(),
            "fn": lambda P: evaluate_parts_reference(mechanical_parts(), P),
            "description": "rounded bracket plate, four repeated cylindrical bosses, hub and through-bore",
            "sampler_kind": "mechanical",
        },
        "aircraft_assembly": {
            "kind": "analytic", "family": "analytical_csg",
            "parts": aircraft_parts(),
            "fn": lambda P: evaluate_parts_reference(aircraft_parts(), P),
            "description": "swept-wing twin-engine aircraft CSG assembly with canopy, fins, nacelles, winglets and sensor pod",
            "sampler_kind": "aircraft",
        },
        "repeated_architecture": {
            "kind": "analytic", "family": "analytical_csg",
            "parts": architecture_parts(),
            "fn": lambda P: evaluate_parts_reference(architecture_parts(), P),
            "description": "repeated pavilion: slab/roof, 3x3 pillars, 3 rafters and repeated openings",
            "sampler_kind": "architecture",
        },
        "thin_concavity": {
            "kind": "analytic", "family": "analytical_csg",
            "parts": thin_concavity_parts(),
            "fn": lambda P: evaluate_parts_reference(thin_concavity_parts(), P),
            "description": "thin rounded plate with deep bores/slots, rib and small torus/sphere details",
            "sampler_kind": "thin",
        },
        "curved_ripple": {
            "kind": "reference", "family": "reference_grid",
            "fn": lambda P: curved.value(np.asarray(P, dtype=np.float64)),
            "description": "reference curved radial ripple field",
            "sampler_kind": "curved",
            "ga_shape": curved,
        },
        "rabbit": {
            "kind": "reference", "family": "reference_grid",
            "fn": rabbit_fn,
            "description": "committed Stanford bunny 128^3 trilinear reference field",
            "sampler_kind": "rabbit",
        },
    }


REFERENCE_DEFS: Dict[str, Dict[str, Any]] = _shape_reference_definitions()


def ref_fn(name: str) -> Callable[[np.ndarray], np.ndarray]:
    return REFERENCE_DEFS[name]["fn"]


# ---------------------------------------------------------------------------
# Deterministic validation/split generation
# ---------------------------------------------------------------------------
def _seed_for(name: str) -> int:
    h = 2166136261
    for ch in name:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return int(h & 0x7FFFFFFF)


def _sample_surface_grid(parts, name: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic object surface samples via rejection/near-surface search on a lattice."""
    # candidate points generated near expected object features by sampling domain plus refinement
    # Use reference field gradient to project random points toward zero; deterministic.
    fn = ref_fn(name)
    cand = rng.uniform(-0.56, 0.56, size=(max(n * 14, 1500), 3))
    vals = fn(cand)
    # keep closest to zero and refine by Newton steps
    idx = np.argsort(np.abs(vals))[: max(n * 3, 300)]
    P = cand[idx].copy()
    for _ in range(4):
        f = fn(P)
        g = fp.fd_gradient(fn, P, eps=2e-4)
        gn2 = np.maximum(np.sum(g * g, axis=1), 1e-8)
        step = np.clip(f / gn2, -0.18, 0.18)
        P = np.clip(P - step[:, None] * g, -0.60, 0.60)
    ok = np.abs(fn(P)) < 0.015
    P = P[ok]
    if len(P) < n:
        cand2 = rng.uniform(-0.56, 0.56, size=(n * 40, 3))
        v2 = fn(cand2)
        idx2 = np.argsort(np.abs(v2))[: max(n * 2, 300)]
        P2 = cand2[idx2]
        for _ in range(4):
            f = fn(P2)
            g = fp.fd_gradient(fn, P2, eps=2e-4)
            gn2 = np.maximum(np.sum(g * g, axis=1), 1e-8)
            step = np.clip(f / gn2, -0.18, 0.18)
            P2 = np.clip(P2 - step[:, None] * g, -0.60, 0.60)
        P = np.concatenate([P, P2[np.abs(fn(P2)) < 0.02]], axis=0)
    if len(P) < n:
        raise RuntimeError(f"could not find {n} surface points for {name} (got {len(P)})")
    # deterministic evenly spaced subset
    sel = np.linspace(0, len(P) - 1, n).astype(int)
    return P[sel]


def make_eval_split(name: str, n_field: int = 500, n_surface: int = 140) -> Dict[str, np.ndarray]:
    key = (name, n_field, n_surface)
    if key in make_eval_split._cache:
        return make_eval_split._cache[key]
    rng = np.random.default_rng(_seed_for(name) + 17)
    fn = ref_fn(name)
    P_field = rng.uniform(-DOMAIN_HALF, DOMAIN_HALF, size=(n_field, 3))
    V_field = fn(P_field)
    # add points near surface for sign/thin feature sensitivity
    S = _sample_surface_grid(REFERENCE_DEFS[name].get("parts"), name, n_surface, np.random.default_rng(_seed_for(name) + 31))
    N = fp.fd_gradient(fn, S, eps=1e-4)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    P_near = np.clip(S + rng.uniform(-0.07, 0.07, size=(len(S), 1)) * N, -DOMAIN_HALF, DOMAIN_HALF)
    P = np.concatenate([P_field, P_near], axis=0)
    V = fn(P)
    out = {
        "field_P": P, "field_V": V,
        "field_near_P": P_near, "field_near_V": fn(P_near),
        "surface_P": S, "surface_value": fn(S),
        "surface_normal": N,
    }
    make_eval_split._cache[key] = out
    return out
make_eval_split._cache = {}


def make_training_points(name: str, n: int = 900) -> np.ndarray:
    rng = np.random.default_rng(_seed_for(name) + 101)
    # mix uniform + near-surface training points
    U = rng.uniform(-DOMAIN_HALF, DOMAIN_HALF, size=(int(n * 0.65), 3))
    S = _sample_surface_grid(REFERENCE_DEFS[name].get("parts"), name,
                             int(n * 0.25), np.random.default_rng(_seed_for(name) + 102))
    N = fp.fd_gradient(ref_fn(name), S, eps=1e-4)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    Pn = np.clip(S + rng.uniform(-0.05, 0.05, size=(len(S), 1)) * N, -DOMAIN_HALF, DOMAIN_HALF)
    return np.concatenate([U, S, Pn], axis=0)[:n]


# ---------------------------------------------------------------------------
# Expression/CSG source module builders
# ---------------------------------------------------------------------------
def _build_local_coord(m: uir.Module, cid: int, center, quat=None, redundant=False) -> int:
    cur = cid
    if center is not None and any(abs(float(v)) > 0 for v in center):
        cur = m.add("translate", (cur,), tuple(float(v) for v in center))
    if quat is not None and any(abs(float(v) - (1.0 if i == 3 else 0.0)) > 1e-12 for i, v in enumerate(quat)):
        cur = m.add("rotate", (cur,), tuple(float(v) for v in quat))
    if redundant:
        # identity double-translate chain that canonicalization/composition removes
        d = (0.0125, -0.0075, 0.0035)
        cur = m.add("translate", (cur,), d)
        cur = m.add("translate", (cur,), (-d[0], -d[1], -d[2]))
    return cur


def _part_ir_node(m: uir.Module, cid: int, part: Dict[str, Any], redundant: bool = False) -> int:
    typ = part["type"]
    if typ == "capsule":
        # use local segment support: convert to midpoint frame where capsule runs along local x?
        # We implement capsule in IR along local z; for reference matches fp.capsule directly.
        a = np.asarray(part["a"], dtype=np.float64); b = np.asarray(part["b"], dtype=np.float64)
        mid = 0.5 * (a + b); d = b - a; half = 0.5 * float(np.linalg.norm(d))
        # quaternion mapping local z axis (0,0,1) to direction d
        if half < 1e-12:
            q = (0.0, 0.0, 0.0, 1.0)
        else:
            u = d / (2 * half)
            # rotation taking +z to u: q = normalize(cross(z,u), 1+dot(z,u))
            cx, cy, cz = u[1], -u[0], 0.0
            w = 1.0 + u[2]
            q = _norm4((cx, cy, cz, w))
        local = _build_local_coord(m, cid, mid, q, redundant=redundant)
        return m.add("capsule", (local,), (half, float(part["radius"])))
    c = part.get("center")
    quat = part.get("quat")
    if typ == "plane":
        # local plane normal via IR plane params
        return m.add("plane", (cid,), (*part["normal"], float(part["offset"])))
    local = _build_local_coord(m, cid, c, quat, redundant=redundant)
    if typ == "sphere":
        return m.add("sphere", (local,), (float(part["radius"]),))
    if typ == "ellipsoid":
        return m.add("ellipsoid", (local,), tuple(float(v) for v in part["radii"]))
    if typ in ("box", "rounded_box"):
        h = tuple(float(v) for v in part["half"])
        r = float(part.get("rounding", 0.0))
        if r <= 0:
            return m.add("box", (local,), h)
        return m.add("rounded_box", (local,), (*h, min(r, 0.999 * min(h))))
    if typ == "cylinder":
        return m.add("cylinder", (local,), (float(part["radius"]), float(part["half_height"])))
    if typ == "cone":
        return m.add("cone", (local,), (float(part["radius_bottom"]), float(part["radius_top"]),
                                        float(part["half_height"])))
    if typ == "torus":
        return m.add("torus", (local,), (float(part["major"]), float(part["minor"])))
    raise ValueError(f"unsupported IR part {typ}")


def _norm4(q):
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-15:
        return (0.0, 0.0, 0.0, 1.0)
    x, y, z, w = x / n, y / n, z / n, w / n
    for cc in (x, y, z, w):
        if abs(cc) > 1e-12:
            if cc < 0:
                x, y, z, w = -x, -y, -z, -w
            break
    return (x, y, z, w)


def build_analytic_module(name: str, source_family: Optional[str] = None,
                          redundant: bool = True) -> uir.Module:
    defs = REFERENCE_DEFS[name]
    if "parts" not in defs:
        raise ValueError(f"{name} has no analytical source parts")
    parts = defs["parts"]
    fam = source_family or defs["family"]
    m = uir.Module(source_family=fam, name=name, domain_min=DOMAIN_MIN, domain_max=DOMAIN_MAX,
                   intern=not redundant)
    c = m.add("coord")
    exprs = [_part_ir_node(m, c, p, redundant=redundant and (i % 3 == 0)) for i, p in enumerate(parts)]
    f = exprs[0]
    for i, (part, g) in enumerate(zip(parts[1:], exprs[1:]), start=1):
        op = part.get("op", "union")
        k = float(part.get("k", 0.0))
        if op == "union":
            f = m.add("smooth_union" if k > 0 else "union", (f, g), (k,) if k > 0 else ())
        elif op == "subtract":
            f = m.add("smooth_subtract" if k > 0 else "subtract", (f, g), (k,) if k > 0 else ())
        elif op == "intersect":
            f = m.add("smooth_intersect" if k > 0 else "intersect", (f, g), (k,) if k > 0 else ())
        else:
            raise ValueError(op)
    if redundant:
        # algebraic simplification targets: constant folding + add-zero / mul-one wrappers
        z = m.add("sub", (m.add("const", (), (2.0,)), m.add("const", (), (2.0,))))
        f = m.add("add", (f, z))
        f = m.add("mul", (m.add("const", (), (1.0,)), f))
        # CSE target: two independently built identical auxiliary fields h1/h2
        # wrapped in add/sub that algebraically cancels (must not be simplified by
        # the algebraic rule set, only by CSE/DCE).
        h_parts = [{"type": "sphere", "center": (0.0, 0.0, 0.0), "radius": 0.21, "op": "union"}]
        h1 = _part_ir_node(m, c, h_parts[0], redundant=False)
        h2 = _part_ir_node(m, c, h_parts[0], redundant=False)
        f = m.add("sub", (m.add("add", (f, h1)), h2))
        # dead debug nodes (not reachable) used to measure DCE
        dbg = m.add("sphere", (c,), (0.07,))
        dbg2 = m.add("ellipsoid", (c,), (0.08, 0.05, 0.04))
        m.add("union", (dbg, dbg2))
    m.set_root("field", f)
    m.notes.update({"description": defs["description"], "source_family": fam,
                    "redundant_baseline": bool(redundant)})
    return m


def build_mesp_sphere_module() -> Tuple[uir.Module, Callable]:
    """Adapt a real MESP prototype DAG program into USIR."""
    import mesp_core as mc
    nodes = [
        mc.Node("point", (), ()),
        mc.Node("sphere", (0,), (0.40,)),
        mc.Node("torus", (0,), (0.22, 0.07)),
        mc.Node("smooth_union", (1, 2), (0.06,)),
    ]
    dag = mc.DAG(nodes, 3)
    m = uir.Module(source_family="mesp", name="mesp_sphere_torus", intern=True)
    c = m.add("coord")
    def conv(nid: int) -> int:
        n = dag.nodes[nid]
        if n.op == "point":
            return c
        if n.op == "sphere":
            return m.add("sphere", (conv(n.children[0]),), n.params)
        if n.op == "torus":
            return m.add("torus", (conv(n.children[0]),), n.params)
        if n.op in ("union", "intersect", "subtract", "smooth_union", "smooth_intersect", "smooth_subtract"):
            return m.add(n.op, (conv(n.children[0]), conv(n.children[1])), n.params)
        if n.op == "add":
            return m.add("add", (conv(n.children[0]), conv(n.children[1])), ())
        if n.op == "scale_bias":
            return m.add("scale_bias", (conv(n.children[0]),), n.params)
        raise ValueError(f"MESP op {n.op} not supported by adapter")
    m.set_root("field", conv(dag.root))
    import hashlib
    m.notes["source_dag_hash"] = hashlib.sha256(mc.serialize_dag(dag)).hexdigest()
    return m, (lambda P: mc.evaluate(dag, P))


def build_gldcl_twisted_module():
    """GLDCL-style bounded warp operator program: twisted rounded box."""
    m = uir.Module(source_family="gldcl", name="gldcl_twisted_box", intern=True)
    c = m.add("coord")
    w = m.add("warp_twist", (c,), (0.35, 0.15, 0.05, 0.0, 0.0))
    b = m.add("rounded_box", (w,), (0.22, 0.18, 0.30, 0.035))
    m.set_root("field", b)
    def ref(P):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        theta = 0.35 * z + 0.15 * z * z + 0.05 * z ** 3
        q = np.stack([np.cos(theta) * x + np.sin(theta) * y,
                      -np.sin(theta) * x + np.cos(theta) * y, z], axis=1)
        return fp.box(q, (0, 0, 0), (0.22, 0.18, 0.30), rounding=0.035)
    return m, ref


def from_sdf_grammar_program(program) -> uir.Module:
    """Convert an existing structure sdf_grammar.Program into USIR."""
    m = uir.Module(source_family="structure_grammar", name="structure_program", intern=True)
    c = m.add("coord")
    flat = program.flatten()
    memo: Dict[int, int] = {}
    def conv(idx: int, cur_coord: int = c) -> int:
        key = (idx, cur_coord)
        if key in memo:
            return memo[key]
        nd = flat.nodes[idx]
        if nd.kind == "primitive":
            op = nd.op; p = nd.params
            if op == "sphere":
                cx, cy, cz, r = p[:4]
                loc = _build_local_coord(m, cur_coord, (cx, cy, cz))
                out = m.add("sphere", (loc,), (r,))
            elif op in ("ellipsoid", "box", "rounded_box", "capsule", "cylinder", "cone", "torus"):
                cx, cy, cz = p[:3]; q = p[3:7]; tail = p[7:]
                loc = _build_local_coord(m, cur_coord, (cx, cy, cz), q)
                if op == "box":
                    out = m.add("box", (loc,), tuple(tail[:3]))
                elif op == "rounded_box":
                    out = m.add("rounded_box", (loc,), (tail[0], tail[1], tail[2], min(tail[3], 0.999 * min(tail[:3]))))
                elif op == "ellipsoid":
                    out = m.add("ellipsoid", (loc,), tuple(tail[:3]))
                elif op == "capsule":
                    out = m.add("capsule", (loc,), (tail[0], tail[1]))
                elif op == "cylinder":
                    out = m.add("cylinder", (loc,), (tail[1], tail[0]))
                elif op == "cone":
                    out = m.add("cone", (loc,), (tail[2], tail[1], tail[0]))
                else:
                    out = m.add("torus", (loc,), (tail[0], tail[1]))
            elif op == "plane":
                out = m.add("plane", (cur_coord,), (p[0], p[1], p[2], p[3]))
            else:
                raise ValueError(op)
        elif nd.kind == "const":
            out = m.add("const", (), (float(nd.params[0]),))
        elif nd.kind == "combine":
            a = conv(nd.children[0], cur_coord); b = conv(nd.children[1], cur_coord)
            k = float(nd.params[0]) if nd.params else 0.0
            if nd.op == "add":
                out = m.add("add", (a, b), ())
            elif nd.op in ("union", "intersect", "subtract"):
                out = m.add(nd.op, (a, b), ())
            elif nd.op.startswith("smooth_"):
                out = m.add(nd.op if k > 0 else nd.op.replace("smooth_", ""), (a, b), (k,) if k > 0 else ())
            else:
                raise ValueError(nd.op)
        elif nd.kind == "transform":
            # compose common transforms into coordinate argument for scalar child
            op = nd.op; p = nd.params
            cur = cur_coord
            if op == "mirror_x":
                cur = m.add("fold_x", (cur,), ())
            elif op == "translate":
                cur = m.add("translate", (cur,), tuple(-float(v) for v in p))
            elif op == "rotate":
                cur = m.add("rotate", (cur,), tuple(p))
            elif op == "scale_uniform":
                cur = m.add("scale_point", (cur,), (float(p[0]), float(p[0]), float(p[0])))
            elif op == "scale_anisotropic":
                cur = m.add("scale_point", (cur,), tuple(p[:3]))
            elif op == "reflect":
                n = tuple(p[:3]); off = float(p[3]) if len(p) > 3 else 0.0
                nrm = math.sqrt(sum(v * v for v in n))
                cur = m.add("mirror_point", (cur,), (*(v / nrm for v in n), off))
            else:
                raise ValueError(f"unsupported transform {op}")
            out = conv(nd.children[0], cur)
        elif nd.kind == "residual":
            a = conv(nd.children[0], cur_coord)
            p = nd.params
            # residual node params in sdf_grammar: center3,half3,blend,10 coeffs
            c0 = tuple(p[:3]); h = tuple(p[3:6]); blend = p[6]; co = p[7:17] if len(p) >= 17 else (0.0,) * 10
            # build local polynomial on translated/scaled coordinate:
            # u=(p-c0)/h; represent u by components via scale_point
            tr = m.add("translate", (cur_coord,), c0)
            sc = m.add("scale_point", (tr,), tuple(max(1.0 / max(v, 1e-4), 1e-4) for v in h)) if False else None
            # scale_point divides by s, so to compute (p-c)/h pass s=h directly
            sc = m.add("scale_point", (tr,), tuple(max(float(v), 1e-4) for v in h))
            terms = [(0, 0, 0, co[0]), (1, 0, 0, co[1]), (0, 1, 0, co[2]), (0, 0, 1, co[3]),
                     (2, 0, 0, co[4]), (1, 1, 0, co[5]), (1, 0, 1, co[6]),
                     (0, 2, 0, co[7]), (0, 1, 1, co[8]), (0, 0, 2, co[9])]
            poly = m.add("poly", (sc,), (tuple(terms),))
            # windowed blend ignored in this minimal adapter; residual adds windowed correction
            out = m.add("add", (a, poly), ())
        elif nd.kind == "call":
            # lower by inlining call body with parameter substitution unsupported here; not needed in tests
            raise ValueError("call inlining not implemented in adapter")
        else:
            raise ValueError(nd.kind)
        memo[key] = out
        return out
    root = conv(flat.root, c)
    m.set_root("field", root)
    m.notes["source_program_stats"] = program.stats()
    return m


# ---------------------------------------------------------------------------
# Local model fitting and approximation representations
# ---------------------------------------------------------------------------
_BASIS_COEFF_COUNT = {0: 1, 1: 4, 2: 10}


def _poly_design(U: np.ndarray, basis: int) -> np.ndarray:
    ux, uy, uz = U[:, 0], U[:, 1], U[:, 2]
    if basis == 0:
        return np.ones((len(U), 1), dtype=np.float64)
    if basis == 1:
        return np.stack([np.ones_like(ux), ux, uy, uz], axis=1)
    if basis == 2:
        return np.stack([np.ones_like(ux), ux, uy, uz,
                         ux * ux, ux * uy, ux * uz, uy * uy, uy * uz, uz * uz], axis=1)
    raise ValueError("basis must be 0/1/2")


def _fit_poly_node(target_fn: Callable[[np.ndarray], np.ndarray], center, half, basis: int = 2,
                   n_lattice: int = 4, global_points: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
    ax = np.linspace(-1.0, 1.0, n_lattice)
    gx, gy, gz = np.meshgrid(ax, ax, ax, indexing="ij")
    U = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    c = np.asarray(center, dtype=np.float64); h = np.asarray(half, dtype=np.float64)
    P_list = [c[None, :] + U * h[None, :]]
    if global_points is not None and len(global_points):
        GP = np.asarray(global_points, dtype=np.float64)
        Up = (GP - c[None, :]) / np.maximum(h[None, :], 1e-12)
        inside = np.all(np.abs(Up) <= 1.0, axis=1)
        if np.any(inside):
            # cap points per node to avoid huge least-squares build times
            idx = np.nonzero(inside)[0]
            if len(idx) > 160:
                idx = idx[np.linspace(0, len(idx) - 1, 160).astype(int)]
            P_list.append(GP[idx])
    P = np.concatenate(P_list, axis=0)
    Uall = (P - c[None, :]) / np.maximum(h[None, :], 1e-12)
    V = target_fn(P)
    A = _poly_design(Uall, basis)
    lam = 1e-8 * max(1.0, float(np.mean(A * A)))
    try:
        coef = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ V)
    except Exception:
        coef = np.linalg.lstsq(A, V, rcond=None)[0]
    coef_full = np.zeros(10, dtype=np.float64)
    coef_full[:len(coef)] = coef
    pred = A @ coef
    max_err = float(np.max(np.abs(pred - V)))
    return coef_full, max_err


def _quantize_coeffs(coeff: np.ndarray, bits: int) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Uniform symmetric per-node quantization. bits: 32 (float32), 16 (int16), 8 (int8).

    Returns (decoded_coeff, step, max_abs_err, conservative_bound_on_unit_box).
    """
    c = np.asarray(coeff, dtype=np.float64)
    if bits >= 32:
        dec = np.asarray(c, dtype=np.float32).astype(np.float64)
        err = float(np.max(np.abs(dec - c))) if c.size else 0.0
        bound = float(np.sum(np.abs(dec - c)))
        return dec, 0.0, err, bound
    maxabs = float(np.max(np.abs(c))) if c.size else 0.0
    if maxabs <= 0.0:
        return c.copy(), 0.0, 0.0, 0.0
    qmax = 32767.0 if bits == 16 else 127.0
    step = maxabs / qmax
    q = np.round(c / step)
    dec = q * step
    err = float(np.max(np.abs(dec - c)))
    bound = float(np.sum(np.abs(dec - c)))
    return dec, float(step), err, bound


def _grid_lipschitz_bound(grid: np.ndarray, gmin, gmax) -> float:
    g = np.asarray(grid, dtype=np.float64)
    gm = np.asarray(gmin, dtype=np.float64); gM = np.asarray(gmax, dtype=np.float64)
    dim = g.shape[0]
    sp = (gM - gm) / max(dim - 1, 1)
    dx = float(np.max(np.abs(np.diff(g, axis=0)))) / max(sp[0], 1e-12) if dim > 1 else 0.0
    dy = float(np.max(np.abs(np.diff(g, axis=1)))) / max(sp[1], 1e-12) if dim > 1 else 0.0
    dz = float(np.max(np.abs(np.diff(g, axis=2)))) / max(sp[2], 1e-12) if dim > 1 else 0.0
    return float(math.sqrt(dx * dx + dy * dy + dz * dz))


def _empirical_error_bound(module: uir.Module, root_name: str, fn: Callable, points: np.ndarray) -> float:
    vals = ue.evaluate(module, points, root=root_name)
    ref = fn(points)
    diff = np.abs(vals - ref)
    return float(np.max(diff)) if len(diff) else 0.0


def build_region_field_module(module_name: str, fn: Callable, budget: float,
                              max_depth: int = 3, min_depth: int = 0,
                              basis: int = 2, bits: int = 32,
                              adapt: bool = True, n_lattice: int = 4,
                              eval_points: Optional[np.ndarray] = None,
                              training_points: Optional[np.ndarray] = None) -> Tuple[uir.Module, Dict[str, Any]]:
    """Build an octree of local polynomial region models. If adapt=False uses uniform depth=max_depth."""
    t0 = time.perf_counter()
    # arrays dynamic lists of nodes
    centers: List[np.ndarray] = []
    halfs: List[np.ndarray] = []
    parents: List[int] = []
    children: List[List[int]] = []
    depths: List[int] = []
    bases: List[int] = []
    coeffs: List[np.ndarray] = []
    steps: List[float] = []
    bits_arr: List[int] = []
    coeff_ref: List[np.ndarray] = []
    node_max_err: List[float] = []
    leaf_nodes: List[int] = []

    def add_node(center, half, parent, depth) -> int:
        idx = len(centers)
        centers.append(np.asarray(center, dtype=np.float64))
        halfs.append(np.asarray(half, dtype=np.float64))
        parents.append(parent)
        children.append([-1] * 8)
        depths.append(depth)
        bases.append(basis)
        c, me = _fit_poly_node(fn, center, half, basis=basis, n_lattice=n_lattice,
                               global_points=training_points)
        dec, step, qerr, qbound = _quantize_coeffs(c, bits)
        coeffs.append(dec)
        steps.append(step)
        bits_arr.append(bits)
        coeff_ref.append(c.copy())
        node_max_err.append(me)
        return idx

    def build(idx: int):
        d = depths[idx]
        needs_split = False
        if d < max_depth:
            if not adapt:
                needs_split = d < max_depth
            else:
                # compare training fit error to per-node budget
                needs_split = (node_max_err[idx] > budget) and (d < max_depth)
        if d < min_depth:
            needs_split = True
        if needs_split:
            c = centers[idx]; h = halfs[idx]
            for code in range(8):
                sx = 1.0 if (code & 1) else -1.0
                sy = 1.0 if (code & 2) else -1.0
                sz = 1.0 if (code & 4) else -1.0
                cc = c + 0.5 * h * np.array([sx, sy, sz])
                ci = add_node(cc, 0.5 * h, idx, d + 1)
                children[idx][code] = ci
            for ci in children[idx]:
                build(ci)
        else:
            leaf_nodes.append(idx)

    root = add_node(np.zeros(3), np.full(3, DOMAIN_HALF), -1, 0)
    build(root)
    root = 0
    N = len(centers)
    center_arr = np.stack(centers, axis=0)
    half_arr = np.stack(halfs, axis=0)
    child_arr = np.asarray(children, dtype=np.int32)
    depth_arr = np.asarray(depths, dtype=np.int32)
    basis_arr = np.asarray(bases, dtype=np.int32)
    coeff_arr = np.stack(coeffs, axis=0)
    coeff_ref_arr = np.stack(coeff_ref, axis=0)
    step_arr = np.asarray(steps, dtype=np.float64)
    bits_arr_np = np.asarray(bits_arr, dtype=np.int32)
    # metadata
    leaf_max = max(node_max_err[i] for i in leaf_nodes) if leaf_nodes else 0.0
    quant_bound_total = 0.0
    for i in leaf_nodes:
        c = coeff_ref_arr[i]
        _, _, _, qb = _quantize_coeffs(c, bits)
        quant_bound_total = max(quant_bound_total, qb)
    # compute conservative lipschitz bound of fitted polynomial models on leaves
    lips = 0.0
    for i in leaf_nodes:
        c = coeff_arr[i]; h = np.maximum(half_arr[i], 1e-9)
        # derivative wrt u of quadratic basis -> world divide by h
        gx = abs(c[1]) + 2 * abs(c[4]) + abs(c[5]) + abs(c[6])
        gy = abs(c[2]) + abs(c[5]) + 2 * abs(c[7]) + abs(c[8])
        gz = abs(c[3]) + abs(c[6]) + abs(c[8]) + 2 * abs(c[9])
        # basis at |u|<=1, conservative derivative bound divided by component half extents
        lip = math.sqrt((gx / h[0]) ** 2 + (gy / h[1]) ** 2 + (gz / h[2]) ** 2)
        lips = max(lips, float(lip))
    # empirical error on eval_points if given
    data = {
        "center": center_arr.astype(np.float64),
        "half": half_arr.astype(np.float64),
        "parent": np.asarray(parents, dtype=np.int32),
        "children": child_arr,
        "depth": depth_arr,
        "basis": basis_arr,
        "coeff": coeff_arr.astype(np.float64),
        "coeff_ref": coeff_ref_arr.astype(np.float64),
        "step": step_arr,
        "bits": bits_arr_np,
        "node_error": np.asarray(node_max_err, dtype=np.float64),
    }
    m = uir.Module(source_family="region_polynomial", name=module_name,
                   domain_min=DOMAIN_MIN, domain_max=DOMAIN_MAX, intern=True)
    did = m.add_data(data, meta={
        "error_bound": float(leaf_max + quant_bound_total),
        "quant_bound": float(quant_bound_total),
        "error_class": "empirical",
        "lipschitz": float(max(lips, 1e-6)),
        "value_bound": 2.5,
        "lods": int(max(depths) + 1),
        "precision": ("mixed" if bits < 32 else "fp32"),
        "max_depth": int(max(depths)),
        "leaf_count": len(leaf_nodes),
        "node_count": N,
        "budget": float(budget),
    })
    node = m.add("region_field", (), (did,))
    m.set_root("field", node)
    # if eval_points provided compute empirical max error
    emp = None
    if eval_points is not None:
        vals = ue.evaluate(m, eval_points, root="field")
        emp = float(np.max(np.abs(vals - fn(eval_points))))
    info = {
        "nodes": N, "leaves": len(leaf_nodes), "max_depth": max(depths),
        "training_leaf_max_error": float(leaf_max), "quant_bound": float(quant_bound_total),
        "empirical_error": emp, "build_sec": time.perf_counter() - t0,
        "lipschitz_bound": float(lips), "bits": bits,
    }
    return m, info


def _sample_grid_zyx(fn: Callable, dim: int) -> np.ndarray:
    axes = np.linspace(-DOMAIN_HALF, DOMAIN_HALF, dim)
    gx, gy, gz = np.meshgrid(axes, axes, axes, indexing="ij")
    P = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    V = fn(P).reshape(dim, dim, dim)  # [ix, iy, iz]
    # USIR grid layout is [iz, iy, ix] (z slow, x fast) to match trilinear indexing
    return V.transpose(2, 1, 0)


def build_sampled_grid_module(fn: Callable, dim: int = 16, bits: int = 32,
                              training_points: Optional[np.ndarray] = None) -> Tuple[uir.Module, Dict[str, Any]]:
    t0 = time.perf_counter()
    V = _sample_grid_zyx(fn, dim)
    if bits == 32:
        grid = V.astype(np.float32).astype(np.float64)
        qbound = float(np.max(np.abs(grid - V)))
    elif bits == 16:
        grid = V.astype(np.float16).astype(np.float64)
        qbound = float(np.max(np.abs(grid - V)))
    else:
        # int8 with per-field scale
        maxabs = float(np.max(np.abs(V)))
        step = maxabs / 127.0 if maxabs > 0 else 1.0
        grid = np.round(V / step) * step
        qbound = float(np.max(np.abs(grid - V)))
    gmin = np.array([-DOMAIN_HALF] * 3); gmax = np.array([DOMAIN_HALF] * 3)
    lips = _grid_lipschitz_bound(grid, gmin, gmax)
    m = uir.Module(source_family="sampled_grid", name="sampled_grid",
                   domain_min=DOMAIN_MIN, domain_max=DOMAIN_MAX, intern=True)
    # estimate empirical error on training points (if provided) using a temporary module
    data = {"grid": grid.astype(np.float64), "gmin": gmin, "gmax": gmax}
    # create module first without error bound? build metadata approximate from lattice dip?
    # create a temporary module to evaluate
    tmp = uir.Module("tmp", intern=True)
    dtmp = tmp.add_data(data, meta={"lipschitz": lips, "value_bound": 2.5, "precision": "fp32",
                                    "error_bound": max(qbound, 0.0), "error_class": "empirical"})
    ntmp = tmp.add("grid_sampled", (), (dtmp,)); tmp.set_root("field", ntmp)
    if training_points is None:
        training_points = make_training_points("sampled", 400)
    pred = ue.evaluate(tmp, training_points)
    emp = float(np.max(np.abs(pred - fn(training_points))))
    did = m.add_data(data, meta={
        "error_bound": float(emp + qbound), "quant_bound": qbound,
        "error_class": "empirical", "lipschitz": lips, "value_bound": float(np.max(np.abs(grid))),
        "lods": 1, "precision": ("fp32" if bits == 32 else f"int{bits}" if bits == 8 else "fp16"),
        "dim": dim, "bits": bits,
    })
    node = m.add("grid_sampled", (), (did,)); m.set_root("field", node)
    return m, {"dim": dim, "bits": bits, "empirical_error": emp, "quant_bound": qbound,
               "lipschitz_bound": lips, "bytes_grid": float(dim ** 3 * bits / 8.0),
               "build_sec": time.perf_counter() - t0}


def _empirical_on_training(m: uir.Module, fn: Callable, pts: np.ndarray) -> float:
    return float(np.max(np.abs(ue.evaluate(m, pts) - fn(pts))))


def build_wavelet_field_module(fn: Callable, dim: int = 16, keep_fraction: float = 0.25,
                               bits: int = 16, training_points: Optional[np.ndarray] = None) -> Tuple[uir.Module, Dict[str, Any]]:
    t0 = time.perf_counter()
    V = _sample_grid_zyx(fn, dim)
    C = ue.wht3(V)
    flat = C.ravel()
    n = len(flat)
    k = max(1, int(round(n * max(0.01, min(1.0, keep_fraction)))))
    order = np.argsort(np.abs(flat))[::-1]
    keep = np.sort(order[:k])
    co = flat[keep].copy()
    if bits == 16:
        # quantize coefficients with fp16 or int16 scale? use symmetric int16 scale per field
        maxabs = float(np.max(np.abs(co))) if len(co) else 0.0
        step = maxabs / 32767.0 if maxabs > 0 else 1.0
        co_q = np.round(co / step) * step
        qbound = float(np.max(np.abs(co_q - co))) if len(co) else 0.0
        quant_note = "int16"
    elif bits == 8:
        maxabs = float(np.max(np.abs(co))) if len(co) else 0.0
        step = maxabs / 127.0 if maxabs > 0 else 1.0
        co_q = np.round(co / step) * step
        qbound = float(np.max(np.abs(co_q - co))) if len(co) else 0.0
        quant_note = "int8"
    else:
        co_q = co.astype(np.float32).astype(np.float64)
        qbound = float(np.max(np.abs(co_q - co))) if len(co) else 0.0
        quant_note = "fp32"
    coeff_arr = co_q.astype(np.float64); idx_arr = keep.astype(np.int64)
    gmin = np.array([-DOMAIN_HALF] * 3); gmax = np.array([DOMAIN_HALF] * 3)
    data = {"coeffs": coeff_arr, "indices": idx_arr, "gmin": gmin, "gmax": gmax}
    tmp = uir.Module("tmp", intern=True)
    dtmp = tmp.add_data(data, meta={"shape": [dim, dim, dim], "lipschitz": 2.0, "value_bound": 2.5,
                                    "error_bound": 0.0, "error_class": "empirical"})
    ntmp = tmp.add("wavelet_field", (), (dtmp,)); tmp.set_root("field", ntmp)
    # reconstruct grid for lipschitz bound
    full = np.zeros(n); full[idx_arr] = coeff_arr
    grid = ue.wht3(full.reshape(dim, dim, dim))
    lips = _grid_lipschitz_bound(grid, gmin, gmax)
    if training_points is None:
        training_points = make_training_points("wavelet", 400)
    emp = float(np.max(np.abs(ue.evaluate(tmp, training_points) - fn(training_points))))
    m = uir.Module(source_family="wavelet_spectral", name="wavelet_field",
                   domain_min=DOMAIN_MIN, domain_max=DOMAIN_MAX, intern=True)
    did = m.add_data(data, meta={
        "shape": [dim, dim, dim], "error_bound": float(emp + qbound), "quant_bound": qbound,
        "error_class": "empirical", "lipschitz": lips, "value_bound": float(np.max(np.abs(grid))),
        "lods": 1, "precision": quant_note, "dim": dim, "keep_fraction": keep_fraction,
        "kept_coefficients": int(k), "total_coefficients": int(n),
    })
    node = m.add("wavelet_field", (), (did,)); m.set_root("field", node)
    return m, {"dim": dim, "kept": int(k), "total": int(n), "keep_fraction": keep_fraction,
               "empirical_error": emp, "quant_bound": qbound, "lipschitz_bound": lips,
               "bytes_coeffs": float(k * bits / 8.0 + k * 4), "build_sec": time.perf_counter() - t0}


def _tt_svd(T: np.ndarray, ranks: Sequence[int]) -> Tuple[List[np.ndarray], float]:
    """TT-SVD for order-3 tensor T with ranks [1,r1,r2,1]."""
    r1, r2 = int(ranks[0]), int(ranks[1])
    n1, n2, n3 = T.shape
    M1 = T.reshape(n1, n2 * n3)
    U, S, Vt = np.linalg.svd(M1, full_matrices=False)
    r1e = min(r1, len(S), n1)
    U1 = U[:, :r1e]; S1 = S[:r1e]; Vt1 = Vt[:r1e, :]
    core0 = U1.reshape(1, n1, r1e).copy()
    rem = (np.diag(S1) @ Vt1).reshape(r1e * n2, n3)
    U2, S2, Vt2 = np.linalg.svd(rem, full_matrices=False)
    r2e = min(r2, len(S2), r1e * n2, n3)
    U2 = U2[:, :r2e]; S2 = S2[:r2e]; Vt2 = Vt2[:r2e, :]
    core1 = U2.reshape(r1e, n2, r2e).copy()
    core2 = (np.diag(S2) @ Vt2).reshape(r2e, n3, 1).copy()
    # truncation error bound from discarded singular values of both steps
    err1 = float(np.sum(S[r1e:])) if len(S) > r1e else 0.0
    err2 = float(np.sum(S2[r2e:])) if len(S2) > r2e else 0.0
    return [core0, core1, core2], err1 + err2


def build_tensor_field_module(fn: Callable, dim: int = 8, rank1: int = 4, rank2: int = 6,
                              training_points: Optional[np.ndarray] = None) -> Tuple[uir.Module, Dict[str, Any]]:
    t0 = time.perf_counter()
    V = _sample_grid_zyx(fn, dim)
    cores, trunc_bound = _tt_svd(V, (rank1, rank2))
    ranks = [1, cores[0].shape[2], cores[1].shape[2], 1]
    offsets = [0]
    for c in cores:
        offsets.append(offsets[-1] + c.size)
    cores_flat = np.concatenate([c.ravel() for c in cores]).astype(np.float64)
    grid = ue._tt_reconstruct({"cores": cores_flat}, {"shape": [dim, dim, dim], "ranks": ranks, "core_offsets": offsets})
    recon_max = float(np.max(np.abs(grid - V)))
    gmin = np.array([-DOMAIN_HALF] * 3); gmax = np.array([DOMAIN_HALF] * 3)
    lips = _grid_lipschitz_bound(grid, gmin, gmax)
    data = {"cores": cores_flat, "gmin": gmin, "gmax": gmax}
    meta = {"shape": [dim, dim, dim], "ranks": ranks, "core_offsets": offsets,
            "lipschitz": lips, "value_bound": float(np.max(np.abs(grid))),
            "error_bound": float(trunc_bound + recon_max), "quant_bound": 0.0,
            "error_class": "empirical", "lods": 1, "precision": "fp64",
            "dim": dim, "tt_ranks": ranks, "truncation_bound": trunc_bound}
    if training_points is None:
        training_points = make_training_points("tensor", 400)
    tmp = uir.Module("tmp", intern=True)
    dtmp = tmp.add_data(data, meta=meta)
    ntmp = tmp.add("tensor_field", (), (dtmp,)); tmp.set_root("field", ntmp)
    emp = float(np.max(np.abs(ue.evaluate(tmp, training_points) - fn(training_points))))
    m = uir.Module(source_family="tensor_train", name="tensor_field",
                   domain_min=DOMAIN_MIN, domain_max=DOMAIN_MAX, intern=True)
    meta["error_bound"] = float(emp + trunc_bound)
    did = m.add_data(data, meta=meta)
    node = m.add("tensor_field", (), (did,)); m.set_root("field", node)
    return m, {"dim": dim, "ranks": ranks, "tt_core_floats": int(cores_flat.size),
               "empirical_error": emp, "truncation_bound": trunc_bound,
               "lipschitz_bound": lips, "bytes_cores": float(cores_flat.size * 8),
               "build_sec": time.perf_counter() - t0}


def build_symbol_field_module(fn: Callable, dim: int = 16, block_dim: int = 4,
                              n_symbols: int = 16, bits: int = 16, seed: int = 1234,
                              training_points: Optional[np.ndarray] = None) -> Tuple[uir.Module, Dict[str, Any]]:
    t0 = time.perf_counter()
    if dim % block_dim:
        raise ValueError("dim must be divisible by block_dim")
    V = _sample_grid_zyx(fn, dim)
    nb = dim // block_dim
    blocks = []
    for bx in range(nb):
        for by in range(nb):
            for bz in range(nb):
                blocks.append(V[bx * block_dim:(bx + 1) * block_dim,
                                by * block_dim:(by + 1) * block_dim,
                                bz * block_dim:(bz + 1) * block_dim].reshape(-1))
    B = np.stack(blocks, axis=0)  # (nb^3, bdim^3)
    K = max(1, min(int(n_symbols), len(B)))
    rng = np.random.default_rng(seed)
    # deterministic k-means++ initialization
    centers = [B[int(rng.integers(0, len(B)))]]
    for _ in range(1, K):
        d2 = np.min(np.stack([np.sum((B - c) ** 2, axis=1) for c in centers], axis=1), axis=1)
        if float(np.sum(d2)) <= 1e-30:
            centers.append(B[int(rng.integers(0, len(B)))])
        else:
            probs = d2 / np.sum(d2)
            centers.append(B[int(rng.choice(len(B), p=probs))])
    C = np.stack(centers, axis=0)
    for _ in range(12):
        dist = np.sum((B[:, None, :] - C[None, :, :]) ** 2, axis=2)
        assign = np.argmin(dist, axis=1)
        newC = C.copy()
        for k in range(K):
            msk = assign == k
            if np.any(msk):
                newC[k] = B[msk].mean(axis=0)
        if np.max(np.abs(newC - C)) < 1e-12:
            C = newC; break
        C = newC
    dist = np.sum((B[:, None, :] - C[None, :, :]) ** 2, axis=2)
    assign = np.argmin(dist, axis=1).astype(np.int64)
    # quantize dictionary entries
    if bits == 32:
        Dq = C.astype(np.float32).astype(np.float64); qbound = float(np.max(np.abs(Dq - C)))
    elif bits == 16:
        Dq = C.astype(np.float16).astype(np.float64); qbound = float(np.max(np.abs(Dq - C)))
    elif bits == 8:
        maxabs = float(np.max(np.abs(C))); step = maxabs / 127.0 if maxabs > 0 else 1.0
        Dq = np.round(C / step) * step
        qbound = float(np.max(np.abs(Dq - C)))
    else:
        raise ValueError("bits must be 32/16/8")
    block_ids = assign.reshape(nb, nb, nb)
    gmin = np.array([-DOMAIN_HALF] * 3); gmax = np.array([DOMAIN_HALF] * 3)
    data = {"dictionary": Dq.astype(np.float64), "block_ids": block_ids.astype(np.int32),
            "gmin": gmin, "gmax": gmax}
    tmp = uir.Module("tmp", intern=True)
    dtmp = tmp.add_data(data, meta={"lipschitz": 2.0, "value_bound": 2.5, "error_bound": 0.0,
                                    "error_class": "empirical"})
    ntmp = tmp.add("symbol_field", (), (dtmp,)); tmp.set_root("field", ntmp)
    grid = ue._symbol_reconstruct(data, {})
    lips = _grid_lipschitz_bound(grid, gmin, gmax)
    if training_points is None:
        training_points = make_training_points("symbol", 400)
    emp = float(np.max(np.abs(ue.evaluate(tmp, training_points) - fn(training_points))))
    m = uir.Module(source_family="symbol_dictionary", name="symbol_field",
                   domain_min=DOMAIN_MIN, domain_max=DOMAIN_MAX, intern=True)
    did = m.add_data(data, meta={
        "error_bound": float(emp + qbound), "quant_bound": qbound, "error_class": "empirical",
        "lipschitz": lips, "value_bound": float(np.max(np.abs(grid))), "lods": 1,
        "precision": ("int8" if bits == 8 else "fp16" if bits == 16 else "fp32"),
        "dim": dim, "block_dim": block_dim, "n_symbols": K,
        "dictionary_blocks": int(K), "blocks": int(nb ** 3),
    })
    node = m.add("symbol_field", (), (did,)); m.set_root("field", node)
    dict_bytes = K * (block_dim ** 3) * bits / 8.0
    id_bits = max(1, math.ceil(math.log2(max(K, 2))))
    ids_bytes = nb ** 3 * id_bits / 8.0
    return m, {"dim": dim, "block_dim": block_dim, "n_symbols": K,
               "blocks": int(nb ** 3), "empirical_error": emp, "quant_bound": qbound,
               "lipschitz_bound": lips, "bytes_dict": float(dict_bytes + ids_bytes),
               "build_sec": time.perf_counter() - t0}


def build_rbf_field_module(fn: Callable, n_centers: int = 48, epsilon: float = 1.25,
                           training_points: Optional[np.ndarray] = None,
                           centers_mode: str = "farthest", seed: int = 77,
                           bits: int = 32) -> Tuple[uir.Module, Dict[str, Any]]:
    t0 = time.perf_counter()
    if training_points is None:
        training_points = make_training_points("rbf", 700)
    P = training_points
    Y = fn(P)
    rng = np.random.default_rng(seed)
    # choose centers deterministically from training points via farthest-point or stratified
    if centers_mode == "farthest":
        # start near surface center; use surface samples subset
        idx0 = int(np.argmin(np.abs(Y)))
        chosen = [idx0]
        d2 = np.sum((P - P[idx0]) ** 2, axis=1)
        for _ in range(1, n_centers):
            j = int(np.argmax(d2))
            chosen.append(j)
            d2 = np.minimum(d2, np.sum((P - P[j]) ** 2, axis=1))
        centers = P[np.asarray(chosen)]
    elif centers_mode == "grid":
        n = int(round(n_centers ** (1.0 / 3.0)))
        ax = np.linspace(-0.55, 0.55, n)
        cx, cy, cz = np.meshgrid(ax, ax, ax, indexing="ij")
        centers = np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=1)[:n_centers]
    else:
        centers = rng.uniform(-0.55, 0.55, size=(n_centers, 3))
    # fit weights to target directly
    diff = P[:, None, :] - centers[None, :, :]
    Phi = np.exp(-(epsilon * epsilon) * np.sum(diff * diff, axis=2))
    lam = 1e-5 * max(1.0, float(np.mean(Phi * Phi)))
    try:
        w = np.linalg.solve(Phi.T @ Phi + lam * np.eye(len(centers)), Phi.T @ Y)
    except Exception:
        w = np.linalg.lstsq(Phi, Y, rcond=None)[0]
    if bits == 16:
        wq = w.astype(np.float16).astype(np.float64)
        qbound = float(np.max(np.abs(wq - w))) if len(w) else 0.0
    elif bits == 32:
        wq = w.astype(np.float32).astype(np.float64)
        qbound = float(np.max(np.abs(wq - w))) if len(w) else 0.0
    else:
        raise ValueError("RBF bits must be 32/16")
    # empirical max error on training points plus additional check points
    data = {"centers": centers.astype(np.float64), "weights": wq.astype(np.float64)}
    tmp = uir.Module("tmp", intern=True)
    dtmp = tmp.add_data(data, meta={"epsilon": epsilon, "lipschitz": 2.0, "value_bound": 2.5,
                                    "error_bound": 0.0, "error_class": "empirical"})
    ntmp = tmp.add("rbf_field", (), (dtmp,)); tmp.set_root("field", ntmp)
    emp = float(np.max(np.abs(ue.evaluate(tmp, P) - Y)))
    # conservative Gaussian derivative Lipschitz bound * sqrt(3) in 3D
    lip = sqrt(3.0) * (sqrt(2.0) * epsilon * math.exp(-0.5)) * float(np.sum(np.abs(wq)))
    val_bound = float(np.sum(np.abs(wq)))
    m = uir.Module(source_family="rbf", name="rbf_field",
                   domain_min=DOMAIN_MIN, domain_max=DOMAIN_MAX, intern=True)
    did = m.add_data(data, meta={
        "epsilon": float(epsilon), "error_bound": float(emp + qbound),
        "quant_bound": qbound, "error_class": "empirical", "lipschitz": float(max(lip, 1e-6)),
        "value_bound": float(max(val_bound, 1.0)), "lods": 1,
        "precision": ("fp16" if bits == 16 else "fp32"), "n_centers": len(centers),
    })
    node = m.add("rbf_field", (), (did,)); m.set_root("field", node)
    return m, {"n_centers": int(len(centers)), "epsilon": epsilon, "empirical_error": emp,
               "quant_bound": qbound, "lipschitz_bound": float(lip),
               "bytes": float(len(centers) * 7 * (2 if bits == 16 else 4) / 2), "build_sec": time.perf_counter() - t0}


import math as _math
sqrt = _math.sqrt


def build_neural_compiled_module(fn: Callable, hidden: int = 16, epochs: int = 550,
                                 n_samples: int = 400, seed: int = 2026,
                                 training_points: Optional[np.ndarray] = None) -> Tuple[uir.Module, Dict[str, Any]]:
    """Fit a tiny tanh MLP offline and emit its weights as an explicit USIR
    arithmetic/tanh expression (no runtime neural interpreter or neural weights)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    P = rng.uniform(-0.58, 0.58, size=(n_samples, 3)) if training_points is None else np.asarray(training_points, dtype=np.float64)[:n_samples]
    Y = fn(P).reshape(-1, 1)
    # normalize input to [-1,1]
    X = P / 0.62
    W1 = rng.normal(0, 0.45, size=(3, hidden))
    b1 = rng.normal(0, 0.12, size=(1, hidden))
    W2 = rng.normal(0, 0.22, size=(hidden, 1))
    b2 = np.array([[float(np.mean(Y))]])
    lr = 0.045
    mW1 = np.zeros_like(W1); vW1 = np.zeros_like(W1)
    mb1 = np.zeros_like(b1); vb1 = np.zeros_like(b1)
    mW2 = np.zeros_like(W2); vW2 = np.zeros_like(W2)
    mb2 = np.zeros_like(b2); vb2 = np.zeros_like(b2)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for step in range(1, epochs + 1):
        Z = np.tanh(X @ W1 + b1)
        pred = Z @ W2 + b2
        err = pred - Y
        gW2 = Z.T @ err / len(X) + 1e-5 * W2
        gb2 = np.mean(err, axis=0, keepdims=True)
        dZ = (err @ W2.T) * (1.0 - Z * Z)
        gW1 = X.T @ dZ / len(X) + 1e-5 * W1
        gb1 = np.mean(dZ, axis=0, keepdims=True)
        for param, grad, m, v in ((W1, gW1, mW1, vW1), (b1, gb1, mb1, vb1),
                                  (W2, gW2, mW2, vW2), (b2, gb2, mb2, vb2)):
            m[:] = beta1 * m + (1 - beta1) * grad
            v[:] = beta2 * v + (1 - beta2) * grad * grad
            mh = m / (1 - beta1 ** step); vh = v / (1 - beta2 ** step)
            param -= lr * mh / (np.sqrt(vh) + eps)
    # build explicit USIR expression
    m = uir.Module(source_family="neural_compiled", name="neural_compiled_mlp",
                   domain_min=DOMAIN_MIN, domain_max=DOMAIN_MAX, intern=True)
    c = m.add("coord")
    xs = m.add("scale_point", (c,), (0.62, 0.62, 0.62))
    x = m.add("vcomp", (xs,), (0,))
    y = m.add("vcomp", (xs,), (1,))
    z = m.add("vcomp", (xs,), (2,))
    # outputs sum_j W2[j,0] * tanh(x W1[0,j] + y W1[1,j] + z W1[2,j] + b1[0,j]) + b2
    out = None
    for j in range(hidden):
        lin = None
        for coord_node, w in ((x, W1[0, j]), (y, W1[1, j]), (z, W1[2, j])):
            term = m.add("scale_bias", (coord_node,), (float(w), 0.0)) if abs(w) > 0 else None
            if term is None:
                continue
            lin = term if lin is None else m.add("add", (lin, term))
        if lin is None:
            lin = m.add("const", (), (float(b1[0, j]),))
        elif abs(b1[0, j]) > 0:
            lin = m.add("add", (lin, m.add("const", (), (float(b1[0, j]),))))
        act = m.add("tanh", (lin,))
        term = m.add("scale_bias", (act,), (float(W2[j, 0]), 0.0))
        out = term if out is None else m.add("add", (out, term))
    if out is None:
        out = m.add("const", (), (float(b2[0, 0]),))
    elif abs(b2[0, 0]) > 0:
        out = m.add("scale_bias", (out,), (1.0, float(b2[0, 0])))
    m.set_root("field", out)
    vrng = np.random.default_rng(seed + 13)
    val_pts = vrng.uniform(-0.58, 0.58, size=(260, 3))
    emp = _empirical_on_training(m, fn, val_pts)
    # update metadata of root/all nodes with empirical error and conservative lipschitz bound
    # conservative product bound of MLP weights: compute via sampled gradient max * 2 factor, mark estimated
    grng = np.random.default_rng(seed + 17)
    pts = grng.uniform(-0.58, 0.58, size=(180, 3))
    v, g = ue.evaluate(m, pts, want_grad=True)
    gradmax = float(np.max(np.linalg.norm(g, axis=1))) if len(g) else 2.0
    # rewrite metadata for expression nodes by creating fresh module? update mutable meta in place
    for nd in m.nodes:
        if nd.meta["error_class"] == "exact" and nd.op not in ("coord", "const", "scale_point", "vcomp"):
            nd.meta["error_bound"] = float(emp); nd.meta["error_class"] = "empirical"
        if nd.op in ("tanh", "add", "scale_bias", "scale_point", "vcomp", "coord"):
            nd.meta["lipschitz"] = float(max(nd.meta.get("lipschitz", 1.0), gradmax * 2.0 if nd.op != "coord" else 1.0))
            nd.meta["lipschitz_class"] = "empirical"
            nd.meta["semantics"] = uir.SEM_APPROXIMATE_FIELD
            nd.meta["distance"] = "approximate"
            nd.meta["zero_set"] = "empirical"
    m.nodes[m.roots["field"]].meta.update(error_bound=float(emp), error_class="empirical",
                                          lipschitz=float(gradmax * 2.0), lipschitz_class="empirical",
                                          value_bound=float(np.max(np.abs(ue.evaluate(m, val_pts))) + 0.1))
    return m, {"hidden": hidden, "epochs": epochs, "train_samples": len(P),
               "nodes": len(m.nodes), "empirical_error": emp,
               "gradient_max_sample": gradmax, "lipschitz_bound": float(gradmax * 2.0),
               "build_sec": time.perf_counter() - t0}


def build_hybrid_region_module(fn: Callable, budget: float, base_depth: int = 1,
                               max_depth: int = 3, basis: int = 2, bits: int = 32,
                               eval_points: Optional[np.ndarray] = None,
                               training_points: Optional[np.ndarray] = None) -> Tuple[uir.Module, Dict[str, Any]]:
    """Base coarse region_field (uniform base_depth octree) + residual region_field."""
    t0 = time.perf_counter()
    base_m, base_info = build_region_field_module("hybrid_base", fn, budget=budget,
                                                  max_depth=base_depth, adapt=False,
                                                  basis=basis, bits=bits, eval_points=None,
                                                  training_points=training_points)
    def base_fn(P):
        return ue.evaluate(base_m, P)
    def residual_fn(P):
        return fn(P) - base_fn(P)
    # residual tree adaptive with same budget on remaining error
    res_m, res_info = build_region_field_module("hybrid_residual", residual_fn, budget=budget * 0.5,
                                                max_depth=max_depth, basis=basis, bits=bits,
                                                adapt=True, eval_points=None,
                                                training_points=training_points)
    # combine: add(base_node, residual_node) in a new module
    m = uir.Module(source_family="hybrid", name="hybrid_region",
                   domain_min=DOMAIN_MIN, domain_max=DOMAIN_MAX, intern=True)
    # copy nodes from base and residual via their canonical arrays; easier: create new nodes with their data
    # We can reuse Module.add_data and add region_field nodes
    base_did = base_m.nodes[base_m.roots["field"]].params[0]
    res_did = res_m.nodes[res_m.roots["field"]].params[0]
    # copy data into new module with updated error bounds/chained meta
    bmeta = dict(base_m.data[base_did].meta)
    rmeta = dict(res_m.data[res_did].meta)
    bmeta["error_bound"] = float(base_info["training_leaf_max_error"] + base_info["quant_bound"])
    rmeta["error_bound"] = float(res_info["training_leaf_max_error"] + res_info["quant_bound"])
    did_b = m.add_data(base_m.data[base_did].arrays, meta=bmeta)
    did_r = m.add_data(res_m.data[res_did].arrays, meta=rmeta)
    nb = m.add("region_field", (), (did_b,))
    nr = m.add("region_field", (), (did_r,))
    root = m.add("add", (nb, nr), ())
    m.set_root("field", root)
    if eval_points is not None:
        emp = float(np.max(np.abs(ue.evaluate(m, eval_points) - fn(eval_points))))
    else:
        emp = float(bmeta["error_bound"] + rmeta["error_bound"])
    info = {"base": base_info, "residual": res_info, "empirical_error": emp,
            "nodes_total": base_info["nodes"] + res_info["nodes"],
            "build_sec": time.perf_counter() - t0}
    return m, info


# ---------------------------------------------------------------------------
# Wrapper: gather available source candidates for an object
# ---------------------------------------------------------------------------
def build_family_showcase() -> Dict[str, Any]:
    """Build one source module per required representation family for validation."""
    out = {}
    prod = {}
    # analytical primitive
    out["analytical_primitive"] = build_analytic_module("sphere", source_family="analytical", redundant=False)
    # CSG assembly (structural hierarchy)
    out["analytical_csg"] = build_analytic_module("mechanical_assembly", source_family="analytical_csg", redundant=False)
    # MESP adapter
    m_mesp, fn_mesp = build_mesp_sphere_module()
    out["mesp"] = m_mesp
    # GLDCL adapter
    m_gldcl, fn_gldcl = build_gldcl_twisted_module()
    out["gldcl"] = m_gldcl
    # structure grammar adapter
    import sdf_grammar as sg
    b = sg.ProgramBuilder()
    c0 = b.primitive("sphere", (0.0, 0.0, 0.0, 0.40))
    c1 = b.primitive("rounded_box", (0.18, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.20, 0.12, 0.10, 0.03))
    defs = []
    root = b.combine("smooth_union", c0, c1, 0.03)
    prog = b.build(root)
    out["structural_grammar"] = from_sdf_grammar_program(prog)
    # approximate families on curved_ripple (validated against its reference)
    ref = ref_fn("curved_ripple")
    tr = make_training_points("curved_ripple", 400)
    m_reg, _ = build_region_field_module("region_demo", ref, budget=0.08, max_depth=2, basis=2,
                                         bits=32, adapt=True, eval_points=tr)
    out["polynomial_region"] = m_reg
    m_grid, _ = build_sampled_grid_module(ref, dim=12, bits=32, training_points=tr)
    out["sampled_grid"] = m_grid
    m_wav, _ = build_wavelet_field_module(ref, dim=16, keep_fraction=0.22, bits=16, training_points=tr)
    out["spectral_wavelet"] = m_wav
    m_sym, _ = build_symbol_field_module(ref, dim=12, block_dim=4, n_symbols=12, bits=16,
                                         training_points=tr)
    out["symbol_dictionary"] = m_sym
    m_ten, _ = build_tensor_field_module(ref, dim=8, rank1=3, rank2=4, training_points=tr)
    out["tensor_train"] = m_ten
    m_rbf, _ = build_rbf_field_module(ref, n_centers=36, epsilon=1.35, training_points=tr)
    out["rbf"] = m_rbf
    m_neu, _ = build_neural_compiled_module(lambda P: fp.sphere(P, (0, 0, 0), 0.42), hidden=8,
                                            epochs=220, n_samples=200, seed=9)
    out["neural_compiled"] = m_neu
    m_hyb, _ = build_hybrid_region_module(ref, budget=0.09, base_depth=1, max_depth=2,
                                          bits=32, eval_points=tr)
    out["hybrid"] = m_hyb
    return out


if __name__ == "__main__":
    shapes = ["sphere", "torus", "mechanical_assembly", "aircraft_assembly",
              "repeated_architecture", "thin_concavity", "curved_ripple", "rabbit"]
    for nm in shapes:
        t = time.perf_counter()
        sp = make_eval_split(nm, n_field=40, n_surface=12)
        print(nm, "split", len(sp["field_P"]), len(sp["surface_P"]), "sec", round(time.perf_counter() - t, 2))
    t = time.perf_counter()
    m = build_analytic_module("mechanical_assembly", redundant=False)
    print("mech module", len(m.nodes), "sec", round(time.perf_counter() - t, 2), "valid", m.validate()["valid"])
    P = make_eval_split("mechanical_assembly", 20, 8)["field_P"]
    d = np.max(np.abs(ue.evaluate(m, P) - ref_fn("mechanical_assembly")(P)))
    print("mech ref diff", d)
