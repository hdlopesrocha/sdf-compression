#!/usr/bin/env python3
"""Controlled geometric benchmark dataset for Prompt 12.

Fourteen deterministic shapes cover the required representation stress classes:
organic scanned geometry, mechanical/aircraft/vehicle CSG, repeated
architecture and repeated structures, terrain, smooth analytical primitives,
sharp-edged geometry, thin/high-curvature features, hollow/disconnected
complex topology and mixed smooth/detail objects.  The reference fields and
surface samplers are reused from the repository''s existing analytical
geometry definitions where available; new vehicle/repeated-structure/sharp-box
definitions are added without modifying any production codec or shader.

Each shape provides train/validation/test field and surface splits plus a
separate larger surface-fit sample set used only for fitting parametric,
structural and local representations.  The 14^3 reference topology grid is
shared for topological validation.
"""
from __future__ import annotations

import hashlib
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (
    ROOT / "tools" / "report_prototypes" / "compiler",
    ROOT / "tools" / "report_prototypes" / "multiresolution",
    ROOT / "tools" / "report_prototypes" / "runtime_scheduler",
    ROOT / "tools" / "report_prototypes" / "basis",
    ROOT / "tools" / "report_prototypes" / "evolution",
    ROOT / "tools" / "report_prototypes" / "structure",
    ROOT / "tools" / "report_prototypes" / "autonomous_research",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import field_primitives as fp
import universal_frontends as uf
import geometry_analysis as ga
import universal_metrics as um
import importlib.util
_asri_path = ROOT / "tools" / "report_prototypes" / "autonomous_research" / "dataset.py"
_spec = importlib.util.spec_from_file_location("asri_dataset_base", _asri_path)
asri_ds = importlib.util.module_from_spec(_spec)
sys.modules["asri_dataset_base"] = asri_ds
_spec.loader.exec_module(asri_ds)

DATASET_SCHEMA = "ugr-benchmark-dataset-v1"
SEED = 20261231
DOMAIN_HALF = 0.62
UNIFORM_HALF = 0.56
TOPOLOGY_N = 14

SHAPES: List[Dict[str, Any]] = [
    {"name": "sphere", "category": "analytical_smooth", "tags": ["smooth", "analytical", "primitive", "convex"],
     "description": "Analytic sphere radius 0.46"},
    {"name": "torus", "category": "analytical_curved", "tags": ["smooth", "analytical", "curved", "genus1"],
     "description": "Analytic torus major 0.33 minor 0.14"},
    {"name": "mechanical_assembly", "category": "mechanical_csg", "tags": ["mechanical", "sharp", "repeated", "cavity", "csg"],
     "description": "Rounded bracket plate, bosses, hub and through-bore"},
    {"name": "aircraft_assembly", "category": "aircraft_csg", "tags": ["aircraft", "multiscale", "thin", "structural", "csg"],
     "description": "Swept-wing twin-engine aircraft CSG assembly"},
    {"name": "vehicle", "category": "vehicle_csg", "tags": ["vehicle", "smooth", "detail", "repeated", "csg"],
     "description": "Procedural car body, cabin, four wheels and headlights"},
    {"name": "repeated_architecture", "category": "architecture_csg", "tags": ["architecture", "repeated", "structural", "thin", "csg"],
     "description": "Repeated pavilion slabs, pillars, rafters and openings"},
    {"name": "terrain", "category": "terrain", "tags": ["terrain", "multiscale", "rough", "large_distant"],
     "description": "Procedural tiled terrain heightfield slabs and rocks"},
    {"name": "sharp_box", "category": "sharp_mechanical", "tags": ["sharp", "mechanical", "bore", "csg"],
     "description": "Sharp-edged box with cylindrical bore and rectangular slot"},
    {"name": "repeated_structures", "category": "repetition", "tags": ["repeated", "symmetry", "smooth", "structural"],
     "description": "Six repeated smoothed spheres along a line"},
    {"name": "thin_concavity", "category": "thin_deep_concavity", "tags": ["thin", "deep_concavity", "high_curvature", "csg"],
     "description": "Thin rounded plate with bores, slots and small details"},
    {"name": "hollow_shell", "category": "complex_topology", "tags": ["topology", "cavity", "complex_topology"],
     "description": "Hollow spherical shell with inner cavity"},
    {"name": "disconnected_parts", "category": "complex_topology", "tags": ["topology", "disconnected", "complex_topology"],
     "description": "Two disconnected spheres with different radii"},
    {"name": "curved_ripple", "category": "high_curvature_frequency", "tags": ["high_curvature", "high_frequency", "curved", "adversarial"],
     "description": "Radially rippled high-frequency sphere field"},
    {"name": "rabbit", "category": "organic_scanned", "tags": ["organic", "scanned", "irregular", "high_detail"],
     "description": "Committed Stanford bunny 128^3 trilinear reference field"},
]

FEATURE_NAMES = list(asri_ds.FEATURE_NAMES)


def _seed_for(name: str, salt: int = 0) -> int:
    return (SEED + zlib.crc32(name.encode()) + salt * 7919) & 0x7FFFFFFF


def _vehicle_parts() -> List[Dict[str, Any]]:
    q_wheel = fp.quat_from_euler_deg(90.0, 0.0, 0.0)
    q_head = fp.quat_from_euler_deg(0.0, 90.0, 0.0)
    parts: List[Dict[str, Any]] = [
        {"type": "rounded_box", "center": (0.0, 0.0, 0.0), "half": (0.38, 0.16, 0.14),
         "rounding": 0.055, "op": "union"},
        {"type": "rounded_box", "center": (-0.04, 0.0, 0.17), "half": (0.21, 0.13, 0.10),
         "rounding": 0.045, "op": "union", "k": 0.025},
        {"type": "rounded_box", "center": (0.25, 0.0, 0.09), "half": (0.12, 0.14, 0.04),
         "rounding": 0.025, "op": "union", "k": 0.02},
    ]
    for x in (-0.24, 0.25):
        for y in (-0.20, 0.20):
            parts.append({"type": "cylinder", "center": (x, y, -0.045), "radius": 0.075,
                          "half_height": 0.042, "quat": q_wheel, "op": "union", "k": 0.012})
    for y in (-0.14, 0.14):
        parts.append({"type": "sphere", "center": (0.37, y, 0.075), "radius": 0.035,
                      "op": "union", "k": 0.01})
    return parts


def _repeated_structures_fn(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    f = None
    for i in range(6):
        x = -0.35 + 0.14 * i
        y = 0.07 * (1 if i % 2 == 0 else -1)
        z = 0.03 * math.sin(i * 1.3)
        r = 0.105 - 0.008 * (i % 3)
        g = fp.sphere(P, (x, y, z), r)
        if f is None:
            f = g
        else:
            f = fp.smin(f, g, 0.022)
    return f


def _sharp_box_fn(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    base = fp.box(P, (0.0, 0.0, 0.0), (0.34, 0.26, 0.20), rounding=0.0)
    bore = fp.cylinder(P, (0.06, 0.0, 0.0), 0.085, 0.35)
    slot = fp.box(P, (-0.20, 0.0, 0.0), (0.10, 0.065, 0.35), rounding=0.0)
    f = np.maximum(base, -bore)
    f = np.maximum(f, -slot)
    return f


def build_shape_definitions() -> Dict[str, Dict[str, Any]]:
    base_defs = asri_ds.build_shape_definitions()
    ga_shapes = {s.name: s for s in ga.build_dataset(include_aircraft=False, include_rabbit=False)}
    defs: Dict[str, Dict[str, Any]] = {}
    for sp in SHAPES:
        name = sp["name"]
        if name in base_defs:
            d = base_defs[name]
            defs[name] = {**sp, "fn": d["fn"], "surf_sampler": d["surf_sampler"],
                           "analytic_csg": bool(d.get("analytic_csg", False)),
                           "source": d.get("source", "repository reference definition")}
        elif name == "sharp_box":
            fn = _sharp_box_fn
            defs[name] = {**sp, "fn": fn, "surf_sampler": asri_ds._generic_surface_sampler(fn),
                           "analytic_csg": False, "source": "universal_geometry sharp-box CSG"}
        elif name == "repeated_structures":
            fn = _repeated_structures_fn
            defs[name] = {**sp, "fn": fn, "surf_sampler": asri_ds._generic_surface_sampler(fn),
                           "analytic_csg": False, "source": "universal_geometry repeated smooth spheres"}
        elif name == "vehicle":
            parts = _vehicle_parts(); fn = lambda P, _p=parts: uf.evaluate_parts_reference(_p, P)
            defs[name] = {**sp, "fn": fn, "surf_sampler": asri_ds._generic_surface_sampler(fn),
                           "analytic_csg": False, "source": "universal_geometry vehicle CSG",
                           "parts": parts}
        else:
            raise KeyError(name)
    return defs


def _curvature_proxy_from_fn(fn: Callable[[np.ndarray], np.ndarray], P: np.ndarray, h: float = 1.5e-3) -> np.ndarray:
    """Finite-difference normal-gradient magnitude proxy ||grad n||_F."""
    def grad_at(Q):
        Q = np.asarray(Q, dtype=np.float64)
        g = np.zeros_like(Q)
        for a in range(3):
            d = np.zeros(3); d[a] = h
            g[:, a] = (fn(Q + d) - fn(Q - d)) / (2 * h)
        # scale by reference gradient norm? keep raw field curvature magnitude
        return g
    g = grad_at(P)
    gn = np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-8)
    n = g / gn
    J = np.zeros((len(P), 3, 3), dtype=np.float64)
    for a in range(3):
        d = np.zeros(3); d[a] = h * 2.0
        ga = grad_at(P + d); gb = grad_at(P - d)
        na = ga / np.maximum(np.linalg.norm(ga, axis=1, keepdims=True), 1e-8)
        nb = gb / np.maximum(np.linalg.norm(gb, axis=1, keepdims=True), 1e-8)
        J[:, :, a] = (na - nb) / (4 * h)
    return np.sqrt(np.sum(J * J, axis=(1, 2)))


def _split_for_shape(defn: Dict[str, Any]) -> Dict[str, Any]:
    name = defn["name"]; fn = defn["fn"]; sampler = defn["surf_sampler"]
    rng_tr = np.random.default_rng(_seed_for(name, 1))
    rng_va = np.random.default_rng(_seed_for(name, 2))
    rng_te = np.random.default_rng(_seed_for(name, 3))
    train = asri_ds._make_points(fn, sampler, rng_tr, n_surf=56, n_uniform=112, n_near=56)
    val = asri_ds._make_points(fn, sampler, rng_va, n_surf=44, n_uniform=76, n_near=40)
    test = asri_ds._make_points(fn, sampler, rng_te, n_surf=56, n_uniform=104, n_near=48)
    # Separate larger surface sample set for parametric/structural/local fitting.
    rng_fit = np.random.default_rng(_seed_for(name, 7))
    S_fit = np.asarray(sampler(rng_fit, 384), dtype=np.float64)
    S_fit = np.clip(S_fit, -DOMAIN_HALF, DOMAIN_HALF)
    V_fit = np.asarray(fn(S_fit), dtype=np.float64)
    N_fit = asri_ds._normalize(fp.fd_gradient(fn, S_fit, eps=1.5e-4))
    # curvature proxy on test surface for normal/curvature accuracy
    curv_test = _curvature_proxy_from_fn(fn, test["surface_P"])
    curv_val = _curvature_proxy_from_fn(fn, val["surface_P"])
    feats, ref = asri_ds._grid_features(fn)
    return {
        "name": name, "category": defn["category"], "tags": list(defn["tags"]),
        "description": defn["description"], "analytic_csg": bool(defn["analytic_csg"]),
        "source": defn.get("source", ""), "train": train, "val": val, "test": test,
        "surface_fit": {"P": S_fit, "V": V_fit, "N": N_fit},
        "surface_curvature": {"val": curv_val, "test": curv_test},
        "features": feats, "reference_topology": ref,
    }


def split_hash(split: Dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update((DATASET_SCHEMA + "|" + split["name"]).encode())
    for part in ("train", "val", "test"):
        for k in ("P", "V", "surface_P", "surface_normal"):
            arr = np.ascontiguousarray(split[part][k], dtype=np.float64)
            h.update(k.encode()); h.update(str(arr.shape).encode()); h.update(arr.tobytes())
    sf = split["surface_fit"]
    for k in ("P", "V", "N"):
        arr = np.ascontiguousarray(sf[k], dtype=np.float64)
        h.update(("fit_" + k).encode()); h.update(arr.tobytes())
    rt = split["reference_topology"]
    h.update(np.ascontiguousarray(rt["V"], dtype=np.float64).tobytes())
    return h.hexdigest()


_CACHE: Dict[str, Any] = {}


def build_dataset(use_cache: bool = True) -> Dict[str, Any]:
    if use_cache and "built" in _CACHE:
        return _CACHE["built"]
    t0 = time.perf_counter()
    defs = build_shape_definitions()
    splits: Dict[str, Dict[str, Any]] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    overall = hashlib.sha256(); overall.update(DATASET_SCHEMA.encode())
    for sp in SHAPES:
        name = sp["name"]
        split = _split_for_shape(defs[name])
        splits[name] = split
        sh = split_hash(split)
        overall.update(name.encode()); overall.update(sh.encode())
        rt = split["reference_topology"]
        meta[name] = {
            "name": name, "category": split["category"], "tags": split["tags"],
            "description": split["description"], "analytic_csg": split["analytic_csg"],
            "source": split["source"], "split_hash": sh,
            "sample_counts": {
                "train": {k: int(len(split["train"][k])) for k in ("P", "surface_P")},
                "val": {k: int(len(split["val"][k])) for k in ("P", "surface_P")},
                "test": {k: int(len(split["test"][k])) for k in ("P", "surface_P")},
                "surface_fit": int(len(split["surface_fit"]["P"])),
                "topology_grid": f"{TOPOLOGY_N}^3",
            },
            "features": {k: float(v) for k, v in split["features"].items()},
            "feature_vector": [float(x) for x in rt["feature_vector"]],
            "feature_names": FEATURE_NAMES,
            "reference_topology": {
                "components": int(rt["components"]), "cavities": int(rt["cavities"]),
                "thin_fraction": float(np.mean(rt["thin_mask"])),
                "occupied_cells": int(np.sum(rt["occ"])),
            },
        }
    dataset_hash = overall.hexdigest()
    built = {
        "schema": DATASET_SCHEMA, "dataset_hash": dataset_hash,
        "shape_names": [s["name"] for s in SHAPES],
        "shape_count": len(SHAPES), "topology_grid_n": TOPOLOGY_N,
        "feature_names": FEATURE_NAMES, "definitions": defs, "shapes": splits,
        "metadata": meta, "build_sec": round(time.perf_counter() - t0, 3),
    }
    if use_cache:
        _CACHE["built"] = built
    return built


def evaluate_shape_field(dataset: Dict[str, Any], name: str, P: np.ndarray) -> np.ndarray:
    return np.asarray(dataset["definitions"][name]["fn"](np.asarray(P, dtype=np.float64).reshape(-1, 3)), dtype=np.float64)


if __name__ == "__main__":
    d = build_dataset()
    print("dataset", d["shape_count"], d["dataset_hash"][:16], d["build_sec"], "s")
    for name in d["shape_names"]:
        m = d["metadata"][name]
        print(name, len(d["shapes"][name]["surface_fit"]["P"]), m["reference_topology"])
