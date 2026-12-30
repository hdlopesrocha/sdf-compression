#!/usr/bin/env python3
"""Unified benchmark dataset for Prompt 15 procedural geometry discovery.

Combines selected reference shapes from the Prompt 06 structural benchmark and
the Prompt 13/14 closed-form dataset, plus three custom procedural/organic/
adversarial shapes (procedural_tree, humanoid_figure, adversarial_rock).
All shapes share a common split schema compatible with the repository's
existing adapters/metrics: train/val/test with P,V,surface_P,surface_normal,
surface_fit, reference_topology, _fn.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STRUCT = ROOT / "tools" / "report_prototypes" / "structure"
UGR = ROOT / "tools" / "report_prototypes" / "universal_geometry"
UGC = ROOT / "tools" / "report_prototypes" / "universal_compiler"
COMP = ROOT / "tools" / "report_prototypes" / "compiler"
MULTI = ROOT / "tools" / "report_prototypes" / "multiresolution"
for p in (str(HERE), str(STRUCT), str(UGR), str(UGC), str(COMP), str(MULTI)):
    if p not in sys.path:
        sys.path.append(p)

import sdf_grammar as sg
import geometry_features as gf
import metrics as ugr_metrics
import universal_metrics as um
import universal_backends as ub

# Prompt 13/14 base dataset loaded under a private module name.
_spec = importlib.util.spec_from_file_location("_pd_prompt13_dataset", UGC / "dataset.py")
_p13 = importlib.util.module_from_spec(_spec)
sys.modules["_pd_prompt13_dataset"] = _p13
_spec.loader.exec_module(_p13)

DATASET_SCHEMA = "pd-procedural-discovery-dataset-v1"
DOMAIN_HALF = 0.62
TOPOLOGY_N = 14
TARGET_RMS = 0.025
TARGET_MAX = 0.09

STRUCT_NAMES = [
    "rounded_box", "capsule", "cone", "composite_smooth_union", "nested_shell",
    "linear_repeated_spheres", "rotational_ring6", "radial_spokes6",
    "grid_2x3_spheres", "bilateral_symmetric", "near_symmetric_asymmetric",
    "deformed_repeated", "high_curvature_ripple",
]
BASE13_NAMES = [
    "sphere", "torus", "aircraft_assembly", "mechanical_assembly",
    "repeated_architecture", "terrain", "rabbit", "hollow_shell",
    "mixed_smooth_sharp",
]
CUSTOM_NAMES = ["procedural_tree", "humanoid_figure", "adversarial_rock"]
ALL_NAMES = BASE13_NAMES + STRUCT_NAMES + CUSTOM_NAMES


def _fd_grad(fn, P, eps=1e-4):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    G = np.zeros_like(P)
    for a in range(3):
        d = np.zeros(3); d[a] = eps
        G[:, a] = (fn(P + d) - fn(P - d)) / (2.0 * eps)
    return G


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _generic_sampler(fn, half: float = 0.56, seed_cache: Optional[Dict[str, Any]] = None):
    cache: Dict[str, Any] = seed_cache if seed_cache is not None else {}
    def sampler(rng: np.random.Generator, n: int):
        key = f"pts_{n}"
        # Rejection + Newton projection around the zero set.
        trials = max(n * 12, 600)
        cand = rng.uniform(-half, half, size=(trials, 3))
        vals = np.asarray(fn(cand), dtype=np.float64)
        idx = np.argsort(np.abs(vals))[:max(n * 3, 180)]
        P = cand[idx].copy()
        for _ in range(5):
            f = np.asarray(fn(P), dtype=np.float64)
            g = _fd_grad(fn, P, eps=2e-4)
            gn2 = np.maximum(np.sum(g * g, axis=1), 1e-8)
            step = np.clip(f / gn2, -0.12, 0.12)
            P = np.clip(P - step[:, None] * g, -half, half)
        ok = np.abs(np.asarray(fn(P), dtype=np.float64)) < 0.02
        P = P[ok]
        if len(P) < n:
            cand2 = rng.uniform(-half, half, size=(max(n * 30, 1400), 3))
            v2 = np.asarray(fn(cand2), dtype=np.float64)
            idx2 = np.argsort(np.abs(v2))[:max(n * 3, 240)]
            P2 = cand2[idx2].copy()
            for _ in range(5):
                f = np.asarray(fn(P2), dtype=np.float64)
                g = _fd_grad(fn, P2, eps=2e-4)
                gn2 = np.maximum(np.sum(g * g, axis=1), 1e-8)
                P2 = np.clip(P2 - np.clip(f / gn2, -0.12, 0.12)[:, None] * g, -half, half)
            P = np.concatenate([P, P2[np.abs(np.asarray(fn(P2), dtype=np.float64)) < 0.03]], axis=0)
        if len(P) == 0:
            P = cand[:n]
        if len(P) < n:
            reps = int(math.ceil(n / len(P)))
            P = np.tile(P, (reps, 1))
        sel = np.linspace(0, len(P) - 1, n).astype(int)
        return np.asarray(P[sel], dtype=np.float64)
    return sampler


def _topology(fn, n: int = TOPOLOGY_N, half: float = DOMAIN_HALF):
    ax = np.linspace(-half, half, n)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    V = np.asarray(fn(P), dtype=np.float64).reshape(n, n, n)
    V = np.nan_to_num(V, nan=1.0, posinf=1.0, neginf=-1.0)
    occ = V < 0.0
    comps = int(um._components(occ))
    cavs = int(um._cavities(occ))
    thin = np.abs(V) < 0.05
    return {"P": P, "V": V.reshape(-1), "occ": occ, "thin_mask": thin,
            "components": comps, "cavities": cavs, "grid_n": int(n)}


def _split_from_fn(name: str, fn, sampler, seed: int, half: float = DOMAIN_HALF,
                   n_train=192, n_val=192, n_test=192, n_field=160) -> Dict[str, Any]:
    def points(rng, n_surf):
        S = np.asarray(sampler(rng, n_surf), dtype=np.float64)
        N = _unit(_fd_grad(fn, S, eps=1.5e-4))
        U = rng.uniform(-half, half, size=(n_field, 3))
        off = rng.uniform(-0.10, 0.10, size=(n_field, 1))
        idx = rng.integers(0, len(S), size=n_field)
        near = np.clip(S[idx] + N[idx] * off, -half, half)
        P = np.concatenate([U, near, S], axis=0)
        V = np.asarray(fn(P), dtype=np.float64)
        return {"P": P, "V": V, "surface_P": S, "surface_normal": N,
                "uniform_P": U, "near_P": near}
    tr = points(np.random.default_rng(seed + 1), n_train)
    va = points(np.random.default_rng(seed + 2), n_val)
    te = points(np.random.default_rng(seed + 3), n_test)
    Sf = np.asarray(sampler(np.random.default_rng(seed + 7), 384), dtype=np.float64)
    Sf = np.clip(Sf, -half, half)
    Vf = np.asarray(fn(Sf), dtype=np.float64)
    Nf = _unit(_fd_grad(fn, Sf, eps=1.5e-4))
    return {"name": name, "train": tr, "val": va, "test": te,
            "surface_fit": {"P": Sf, "V": Vf, "N": Nf},
            "reference_topology": _topology(fn),
            "surface_curvature": {"val": ugr_metrics.curvature_proxy(fn, va["surface_P"]),
                                  "test": ugr_metrics.curvature_proxy(fn, te["surface_P"])},
            "_fn": fn}


def _capsule_sdf(P: np.ndarray, a, b, r: float) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    pa = P - a[None, :]; ba = b - a
    h = np.clip((pa @ ba) / max(float(ba @ ba), 1e-12), 0.0, 1.0)
    return np.linalg.norm(pa - h[:, None] * ba[None, :], axis=1) - float(r)


def _tree_segments():
    segs: List[Tuple[np.ndarray, np.ndarray, float]] = []
    def grow(base, direction, length, radius, depth, side):
        d = _unit(direction)
        tip = base + d * length
        segs.append((base.copy(), tip.copy(), float(radius)))
        if depth <= 0:
            return
        # two symmetric children plus a shorter central continuation
        perp = np.cross(d, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(perp) < 1e-6:
            perp = np.array([1.0, 0.0, 0.0])
        perp = _unit(perp)
        up = _unit(np.cross(perp, d))
        for sgn in (-1.0, 1.0):
            if side == 0 and sgn > 0:
                pass
            nd = _unit(d * 0.62 + perp * (0.62 * sgn) + up * 0.22 * side)
            grow(tip, nd, length * 0.68, radius * 0.68, depth - 1, side + 1)
        if depth >= 1:
            nd = _unit(d * 0.8 + up * 0.25)
            grow(tip, nd, length * 0.72, radius * 0.72, depth - 1, side)
    grow(np.array([0.0, -0.52, 0.0]), np.array([0.0, 1.0, 0.0]), 0.30, 0.050, 3, 0)
    return segs


_TREE_SEGS = _tree_segments()


def _procedural_tree_fn(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    f = None
    for a, b, r in _TREE_SEGS:
        d = _capsule_sdf(P, a, b, r)
        f = d if f is None else np.minimum(f, d)
    return f


def _quat_y_to(direction):
    d = _unit(np.asarray(direction, dtype=np.float64))
    y = np.array([0.0, 1.0, 0.0])
    c = float(np.dot(y, d))
    if c > 1.0 - 1e-10:
        return (1.0, 0.0, 0.0, 0.0)
    if c < -1.0 + 1e-10:
        return (0.0, 0.0, 0.0, 1.0)
    axis = np.cross(y, d); axis = axis / max(np.linalg.norm(axis), 1e-12)
    q = sg.quat_from_axis_angle(axis, math.acos(max(-1.0, min(1.0, c))))
    return tuple(float(x) for x in q)


def _capsule_params(a, b, radius):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    center = 0.5 * (a + b); d = b - a
    half = 0.5 * float(np.linalg.norm(d)); q = _quat_y_to(d)
    return [float(center[0]), float(center[1]), float(center[2]), *q, float(half), float(radius)]


def _humanoid_parts():
    parts = [
        ("sphere", [0.0, 0.40, 0.0, 0.10]),
        ("capsule", _capsule_params([0.0, -0.06, 0.0], [0.0, 0.18, 0.0], 0.115)),
        ("capsule", _capsule_params([-0.14, 0.20, 0.0], [-0.27, 0.0, 0.0], 0.045)),
        ("capsule", _capsule_params([0.14, 0.20, 0.0], [0.27, 0.0, 0.0], 0.045)),
        ("capsule", _capsule_params([-0.07, -0.07, 0.0], [-0.10, -0.44, 0.0], 0.055)),
        ("capsule", _capsule_params([0.07, -0.07, 0.0], [0.10, -0.44, 0.0], 0.055)),
        ("capsule", _capsule_params([-0.10, -0.44, 0.0], [-0.10, -0.47, 0.08], 0.045)),
        ("capsule", _capsule_params([0.10, -0.44, 0.0], [0.10, -0.47, 0.08], 0.045)),
    ]
    return parts


_HUMANOID = _humanoid_parts()


def _humanoid_fn(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    f = None
    for op, params in _HUMANOID:
        v = sg.primitive_value_grad(op, tuple(params), P)[0]
        f = v if f is None else np.minimum(f, v)
    return f


def _adversarial_rock_fn(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    r = np.sqrt(x * x + y * y + z * z)
    th = np.arctan2(y, x)
    ph = np.arccos(np.clip(z / np.maximum(r, 1e-9), -1, 1))
    rad = 0.29 + 0.050 * np.sin(5 * th) * np.sin(3 * ph) + 0.032 * np.cos(7 * ph) + 0.022 * np.sin(9 * x + 6 * y) + 0.012 * np.cos(13 * z)
    notch = np.maximum(-(np.sqrt((x - 0.15) ** 2 + (y - 0.05) ** 2 + (z - 0.18) ** 2) - 0.09), 0.0)
    lumps = np.minimum(
        np.minimum(_capsule_sdf(P, [-0.24, -0.05, 0.02], [-0.37, -0.12, 0.10], 0.10),
                   _capsule_sdf(P, [0.20, -0.10, -0.05], [0.33, -0.16, -0.14], 0.085)),
        _capsule_sdf(P, [0.04, 0.18, 0.15], [0.10, 0.30, 0.22], 0.075))
    return np.minimum(r - rad - 0.35 * notch, lumps)


CUSTOM_DEFS = {
    "procedural_tree": {
        "fn": _procedural_tree_fn, "category": "organic_procedural_tree",
        "tags": ["tree", "plant", "organic", "procedural", "recursive", "symmetry", "capsule"],
        "description": "Recursive symmetric branching tree built from capsule segments (depth 3).",
        "expected_primitives": ("capsule",),
        "expected_symmetry": {"reflection_planes": [[1, 0, 0, 0]], "approximate": True},
        "expected_repetition": {"type": "recursive", "count": len(_TREE_SEGS)},
        "has_irregular": False,
    },
    "humanoid_figure": {
        "fn": _humanoid_fn, "category": "organic_humanoid",
        "tags": ["human", "anatomical", "organic", "multi_part", "symmetry", "sphere", "capsule"],
        "description": "Simplified bilateral humanoid figure from spheres and capsules.",
        "expected_primitives": ("sphere", "capsule"),
        "expected_symmetry": {"reflection_planes": [[1, 0, 0, 0]], "approximate": False},
        "expected_repetition": {"type": "semantic_bilateral", "count": 3},
        "has_irregular": False,
    },
    "adversarial_rock": {
        "fn": _adversarial_rock_fn, "category": "adversarial_irregular",
        "tags": ["terrain", "rock", "organic", "irregular", "adversarial", "high_curvature", "scanned_like"],
        "description": "Irregular rippled rock with lumps and notch; adversarial for small primitive grammars.",
        "expected_primitives": (), "expected_symmetry": {}, "expected_repetition": {},
        "has_irregular": True,
    },
}


def build_dataset(use_cache: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()
    base13 = _p13.build_dataset()
    struct_shapes = {s.name: s for s in gf.build_dataset()}
    shapes: Dict[str, Any] = {}
    metadata: Dict[str, Any] = {}
    overall = hashlib.sha256(); overall.update(DATASET_SCHEMA.encode())

    # Prompt13 shapes (already have train/val/test/surface_fit/reference_topology)
    for name in BASE13_NAMES:
        sp = dict(base13["shapes"][name])
        fn = sp["_fn"]
        # keep compatible schema and add explicit train/val/test splits already present
        sp["name"] = name
        sp["value"] = fn
        # structure/symmetry discovery detection cloud only from train/val surfaces
        sp["surface_detect"] = np.concatenate([sp["train"]["surface_P"], sp["val"]["surface_P"]], axis=0)
        sp["normals_detect"] = np.concatenate([sp["train"]["surface_normal"], sp["val"]["surface_normal"]], axis=0)
        shapes[name] = sp
        m = dict(base13["metadata"][name])
        m["source"] = "Prompt 13 closed-form reference dataset"
        m["expected_symmetry"] = {"reflection_planes": [[1, 0, 0, 0]]} if name in ("sphere", "torus") else {}
        m["expected_repetition"] = {}
        m["expected_primitives"] = ("sphere",) if name == "sphere" else (("torus",) if name == "torus" else ())
        m["has_irregular"] = name in ("rabbit", "terrain", "curved_ripple", "mixed_smooth_sharp")
        metadata[name] = m
        overall.update(name.encode()); overall.update(str(m.get("split_hash", "")).encode())

    # Prompt 06 structure shapes converted to unified split schema.
    for name in STRUCT_NAMES:
        sh = struct_shapes[name]
        data = gf.build_shape_data(sh, n_detect=256, n_train=160, n_val=160, n_test=160,
                                   n_field_u=120, n_field_near=120)
        fn = sh.value
        tr = {"P": data["field_train_P"], "V": data["field_train_V"],
              "surface_P": data["surface_train"], "surface_normal": data["normals_train"]}
        va = {"P": data["field_val_P"], "V": data["field_val_V"],
              "surface_P": data["surface_val"], "surface_normal": data["normals_val"]}
        te = {"P": data["field_test_P"], "V": data["field_test_V"],
              "surface_P": data["surface_test"], "surface_normal": data["normals_test"]}
        Sf = np.concatenate([data["surface_train"], data["surface_val"]], axis=0)
        Nf = np.concatenate([data["normals_train"], data["normals_val"]], axis=0)
        sp = {"name": name, "train": tr, "val": va, "test": te,
              "surface_fit": {"P": Sf, "V": np.asarray(fn(Sf), dtype=np.float64), "N": Nf},
              "reference_topology": _topology(fn),
              "surface_curvature": {"val": ugr_metrics.curvature_proxy(fn, va["surface_P"]),
                                     "test": ugr_metrics.curvature_proxy(fn, te["surface_P"])},
              "surface_detect": data["surface_detect"], "normals_detect": data["normals_detect"],
              "value": fn, "_fn": fn}
        shapes[name] = sp
        metadata[name] = {
            "name": name, "category": sh.category, "tags": list(sh.expected_tags),
            "description": sh.notes or f"Prompt 06 structural reference shape {name}",
            "source": "Prompt 06 structure geometry_features",
            "expected_primitives": list(sh.expected_primitives),
            "expected_symmetry": dict(sh.expected_symmetry),
            "expected_repetition": dict(sh.expected_repetition),
            "has_irregular": bool(sh.has_irregular),
            "reference_topology": {"components": sp["reference_topology"]["components"],
                                    "cavities": sp["reference_topology"]["cavities"]},
        }
        overall.update(name.encode())

    # Custom procedural / organic / adversarial shapes.
    for name in CUSTOM_NAMES:
        d = CUSTOM_DEFS[name]
        fn = d["fn"]
        sampler = _generic_sampler(fn)
        seed = 20261230 + int(hashlib.sha256(name.encode()).hexdigest()[:6], 16)
        sp = _split_from_fn(name, fn, sampler, seed)
        sp["value"] = fn
        sp["surface_detect"] = np.concatenate([sp["train"]["surface_P"], sp["val"]["surface_P"]], axis=0)
        sp["normals_detect"] = np.concatenate([sp["train"]["surface_normal"], sp["val"]["surface_normal"]], axis=0)
        shapes[name] = sp
        metadata[name] = {
            "name": name, "category": d["category"], "tags": d["tags"],
            "description": d["description"], "source": "Prompt 15 custom procedural reference",
            "expected_primitives": list(d["expected_primitives"]),
            "expected_symmetry": dict(d["expected_symmetry"]),
            "expected_repetition": dict(d["expected_repetition"]),
            "has_irregular": bool(d["has_irregular"]),
            "reference_topology": {"components": sp["reference_topology"]["components"],
                                    "cavities": sp["reference_topology"]["cavities"]},
        }
        overall.update(name.encode())

    built = {
        "schema": DATASET_SCHEMA, "dataset_hash": overall.hexdigest(),
        "shape_count": len(ALL_NAMES), "shape_names": list(ALL_NAMES),
        "shapes": shapes, "metadata": metadata,
        "category_counts": {c: sum(1 for m in metadata.values() if m["category"] == c)
                            for c in sorted({m["category"] for m in metadata.values()})},
        "all_tags": sorted({t for m in metadata.values() for t in m["tags"]}),
        "build_sec": round(time.perf_counter() - t0, 3),
    }
    return built


def dataset_summary(d: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema": d["schema"], "dataset_hash": d["dataset_hash"],
        "shape_count": d["shape_count"], "shape_names": d["shape_names"],
        "category_counts": d["category_counts"], "all_tags": d["all_tags"],
        "build_sec": d["build_sec"],
        "shapes": {n: {
            "category": m["category"], "tags": m["tags"], "description": m["description"],
            "source": m["source"], "expected_primitives": m.get("expected_primitives", []),
            "expected_symmetry": m.get("expected_symmetry", {}),
            "expected_repetition": m.get("expected_repetition", {}),
            "has_irregular": m.get("has_irregular", False),
            "reference_topology": m.get("reference_topology"),
            "split_counts": {
                "train_surface": int(len(d["shapes"][n]["train"]["surface_P"])),
                "val_surface": int(len(d["shapes"][n]["val"]["surface_P"])),
                "test_surface": int(len(d["shapes"][n]["test"]["surface_P"])),
                "test_field": int(len(d["shapes"][n]["test"]["P"])),
            },
        } for n, m in d["metadata"].items()},
    }


if __name__ == "__main__":
    d = build_dataset()
    print(d["shape_count"], d["dataset_hash"][:16], d["build_sec"], "s")
    for n in d["shape_names"]:
        print(n, d["metadata"][n]["category"], d["metadata"][n].get("expected_primitives"),
              d["metadata"][n]["reference_topology"] if "reference_topology" in d["metadata"][n] else "")
