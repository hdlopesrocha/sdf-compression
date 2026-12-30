#!/usr/bin/env python3
"""Controlled geometry benchmark dataset for the Prompt 11 autonomous
research framework.

Twelve deterministic shapes cover the required geometry classes:
analytical primitives, CSG assemblies (mechanical/aircraft/architecture),
thin features, deep concavities, hollow/complex topology, disconnected
adversarial topology, high-frequency curved adversarials, terrain, repeated
structures and the committed scanned Stanford bunny reference field.

All shapes share the accepted domain and deterministic train/validation/test
splits.  The held-out split (thin_slab, disconnected_parts, curved_ripple,
rabbit) is never used for candidate search; it is evaluated only by the
cross-geometry transfer and final verification experiments.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (
    ROOT / "tools" / "report_prototypes" / "compiler",
    ROOT / "tools" / "report_prototypes" / "multiresolution",
    ROOT / "tools" / "report_prototypes" / "runtime_scheduler",
    ROOT / "tools" / "report_prototypes" / "basis",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import universal_frontends as uf
import universal_metrics as um
import field_primitives as fp
import geometry_analysis as ga
import scene_library as sl

DATASET_SCHEMA = "asri-benchmark-dataset-v1"
SEED = 20261230
DOMAIN_HALF = 0.62
UNIFORM_HALF = 0.56
TOPOLOGY_N = 14

SHAPE_SPECS: List[Dict[str, Any]] = [
    {"name": "sphere", "category": "analytical_primitive", "split": "train",
     "tags": ["analytical", "primitive", "smooth", "convex", "simple"],
     "description": "Analytic sphere radius 0.46"},
    {"name": "torus", "category": "analytical_curved", "split": "train",
     "tags": ["analytical", "curved", "genus1", "primitive"],
     "description": "Analytic torus major 0.33 minor 0.14"},
    {"name": "mechanical_assembly", "category": "mechanical_csg", "split": "train",
     "tags": ["mechanical", "repeated", "cavity", "csg", "sharp"],
     "description": "Mechanical bracket plate, bosses, hub and through-bore CSG"},
    {"name": "aircraft_assembly", "category": "aircraft_csg", "split": "train",
     "tags": ["aircraft", "multiscale", "structural", "thin", "csg"],
     "description": "Swept-wing twin-engine aircraft CSG assembly"},
    {"name": "repeated_architecture", "category": "architecture_csg", "split": "train",
     "tags": ["architecture", "repeated", "structural", "csg", "thin"],
     "description": "Repeated pavilion slabs, pillars, rafters and openings"},
    {"name": "thin_concavity", "category": "adversarial_deep_concavity", "split": "train",
     "tags": ["adversarial", "thin", "deep_concavity", "high_curvature", "csg"],
     "description": "Thin rounded plate with deep bores, slots and tiny details"},
    {"name": "hollow_shell", "category": "adversarial_topology", "split": "train",
     "tags": ["adversarial", "topology", "cavity", "complex_topology"],
     "description": "Hollow spherical shell with inner cavity"},
    {"name": "terrain", "category": "terrain", "split": "train",
     "tags": ["terrain", "multiscale", "rough", "repeated", "large_distant"],
     "description": "Procedural tiled terrain heightfield slabs and scattered rocks"},
    {"name": "thin_slab", "category": "adversarial_thin", "split": "heldout",
     "tags": ["adversarial", "thin", "high_frequency", "sharp"],
     "description": "Thin rounded slab adversarial geometry"},
    {"name": "disconnected_parts", "category": "adversarial_topology", "split": "heldout",
     "tags": ["adversarial", "topology", "disconnected", "complex_topology"],
     "description": "Two disconnected spheres adversarial topology"},
    {"name": "curved_ripple", "category": "adversarial_high_frequency", "split": "heldout",
     "tags": ["adversarial", "high_frequency", "curved", "organic_like"],
     "description": "Radially rippled sphere high-frequency adversarial field"},
    {"name": "rabbit", "category": "organic_scanned", "split": "heldout",
     "tags": ["organic", "scanned", "irregular", "high_detail", "complex"],
     "description": "Committed Stanford bunny 128^3 trilinear reference field"},
]

FEATURE_NAMES = [
    "negative_fraction", "near_zero_fraction", "field_std", "field_mean_abs",
    "grad_mean", "grad_p95", "curvature_mean", "curvature_p95",
    "high_freq_energy_fraction", "zero_crossing_edge_fraction",
    "components", "cavities", "directional_anisotropy", "repeat_autocorr",
]


def _seed_for(name: str, salt: int = 0) -> int:
    return (SEED + zlib.crc32(name.encode()) + salt * 7919) & 0x7FFFFFFF


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _generic_surface_sampler(fn: Callable[[np.ndarray], np.ndarray]):
    cache: Dict[str, Any] = {}

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        # Deterministic batch rejection + Newton projection; cached per call set.
        trials = max(n * 10, 400)
        cand = rng.uniform(-0.56, 0.56, size=(trials, 3))
        vals = fn(cand)
        idx = np.argsort(np.abs(vals))[: max(n * 3, 150)]
        P = cand[idx].copy()
        for _ in range(4):
            f = fn(P)
            g = fp.fd_gradient(fn, P, eps=2e-4)
            gn2 = np.maximum(np.sum(g * g, axis=1), 1e-8)
            step = np.clip(f / gn2, -0.14, 0.14)
            P = np.clip(P - step[:, None] * g, -0.59, 0.59)
        ok = np.abs(fn(P)) < 0.012
        P = P[ok]
        if len(P) < n:
            cand2 = rng.uniform(-0.56, 0.56, size=(max(n * 30, 1200), 3))
            v2 = fn(cand2)
            idx2 = np.argsort(np.abs(v2))[: max(n * 2, 200)]
            P2 = cand2[idx2].copy()
            for _ in range(4):
                f = fn(P2)
                g = fp.fd_gradient(fn, P2, eps=2e-4)
                gn2 = np.maximum(np.sum(g * g, axis=1), 1e-8)
                step = np.clip(f / gn2, -0.14, 0.14)
                P2 = np.clip(P2 - step[:, None] * g, -0.59, 0.59)
            P = np.concatenate([P, P2[np.abs(fn(P2)) < 0.02]], axis=0)
        if len(P) < n:
            # deterministic nearest fallback; mark count in metadata
            if len(P) == 0:
                P = cand2[np.argsort(np.abs(v2))[:n]]
            else:
                reps = int(math.ceil(n / len(P)))
                P = np.tile(P, (reps, 1))
        sel = np.linspace(0, len(P) - 1, n).astype(int)
        return P[sel]

    return sampler


def build_shape_definitions() -> Dict[str, Dict[str, Any]]:
    ga_shapes = {s.name: s for s in ga.build_dataset(include_aircraft=False, include_rabbit=True)}
    terrain_prims = sl.scene_definitions()["terrain"]["prims"]

    def terrain_fn(P: np.ndarray) -> np.ndarray:
        return sl.eval_scene_np(terrain_prims, np.asarray(P, dtype=np.float64).reshape(-1, 3))

    defs: Dict[str, Dict[str, Any]] = {}
    universal_analytic = {"sphere", "torus", "mechanical_assembly", "aircraft_assembly",
                          "repeated_architecture", "thin_concavity"}
    for sp in SHAPE_SPECS:
        name = sp["name"]
        if name in universal_analytic:
            fn = uf.ref_fn(name)
            parts = uf.REFERENCE_DEFS[name].get("parts")

            def sampler(rng, n, _name=name, _parts=parts):
                return uf._sample_surface_grid(_parts, _name, n, rng)
            source = "universal_frontends.REFERENCE_DEFS"
            analytic = True
        elif name in ("thin_slab", "hollow_shell", "disconnected_parts"):
            sh = ga_shapes[name]
            fn = sh.value
            sampler = sh.surf_sampler
            source = "multiresolution.geometry_analysis.build_dataset"
            analytic = False
        elif name == "rabbit":
            sh = ga_shapes["rabbit"]
            fn = sh.value
            sampler = sh.surf_sampler
            source = "multiresolution.geometry_analysis rabbit (committed 128^3 reference)"
            analytic = False
        elif name == "terrain":
            fn = terrain_fn
            sampler = _generic_surface_sampler(fn)
            source = "runtime_scheduler.scene_library terrain primitives"
            analytic = False
        elif name == "curved_ripple":
            fn = uf.ref_fn(name)
            sampler = _generic_surface_sampler(fn)
            source = "universal_frontends.REFERENCE_DEFS curved_ripple"
            analytic = False
        else:
            raise KeyError(name)
        defs[name] = {
            **sp, "fn": fn, "surf_sampler": sampler,
            "analytic_csg": bool(analytic), "source": source,
            "required_dataset_size_limit": 3000,
        }
    return defs


def _make_points(fn, sampler, rng, n_surf: int, n_uniform: int, n_near: int):
    S = sampler(rng, n_surf).astype(np.float64)
    N = _normalize(fp.fd_gradient(fn, S, eps=1.5e-4))
    U = rng.uniform(-UNIFORM_HALF, UNIFORM_HALF, size=(n_uniform, 3))
    off = rng.uniform(-0.08, 0.08, size=(n_near, 1))
    idx = rng.integers(0, len(S), size=n_near)
    near = np.clip(S[idx] + N[idx] * off, -0.60, 0.60)
    P = np.concatenate([U, near, S], axis=0)
    V = fn(P).astype(np.float64)
    return {"P": P, "V": V, "surface_P": S, "surface_normal": N,
            "uniform_P": U, "near_P": near}


def _grid_features(fn) -> Tuple[Dict[str, float], Dict[str, Any]]:
    n = TOPOLOGY_N
    ax = np.linspace(-0.58, 0.58, n)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    V = np.asarray(fn(P), dtype=np.float64).reshape(n, n, n)
    if not np.all(np.isfinite(V)):
        V = np.nan_to_num(V, nan=0.0, posinf=1.0, neginf=-1.0)
    sp = (0.58 - (-0.58)) / max(n - 1, 1)
    gx, gy, gz = np.gradient(V, sp)
    gnorm = np.sqrt(gx * gx + gy * gy + gz * gz)
    lap = (np.gradient(gx, sp, axis=0) + np.gradient(gy, sp, axis=1) + np.gradient(gz, sp, axis=2))
    abslap = np.abs(lap)
    F = np.fft.fftn(V)
    Pw = np.abs(F) ** 2
    kx, ky, kz = np.meshgrid(*[np.fft.fftfreq(n) * n for _ in range(3)], indexing="ij")
    kr = np.sqrt(kx * kx + ky * ky + kz * kz)
    total_pw = float(np.sum(Pw))
    high_pw = float(np.sum(Pw[kr > n / 4.0]))
    # zero-crossing edges: occupancy transitions along each axis
    occ = V < 0.0
    edges = 0
    total_edges = 0
    for axis in range(3):
        diff = np.diff(occ.astype(np.int8), axis=axis) != 0
        edges += int(np.sum(diff))
        total_edges += diff.size
    # directional anisotropy: ratio max directional gradient energy / total
    ex, ey, ez = [float(np.mean(c * c)) for c in (gx, gy, gz)]
    e_tot = ex + ey + ez
    anisot = max(ex, ey, ez) / e_tot if e_tot > 1e-12 else 0.0
    # repetition: max normalized autocorrelation for small nonzero shifts
    Vc = V - V.mean()
    denom = float(np.sum(Vc * Vc))
    best_corr = 0.0
    for sh in (1, 2, 3, 4):
        if sh >= n:
            continue
        for axis in range(3):
            a = np.take(Vc, range(0, n - sh), axis=axis)
            b = np.take(Vc, range(sh, n), axis=axis)
            c = float(np.sum(a * b) / denom) if denom > 1e-12 else 0.0
            best_corr = max(best_corr, c)
    comps = um._components(occ)
    cavs = um._cavities(occ)
    feats = {
        "negative_fraction": float(np.mean(V < 0.0)),
        "near_zero_fraction": float(np.mean(np.abs(V) < 0.05)),
        "field_std": float(np.std(V)),
        "field_mean_abs": float(np.mean(np.abs(V))),
        "grad_mean": float(np.mean(gnorm)),
        "grad_p95": float(np.percentile(gnorm, 95)),
        "curvature_mean": float(np.mean(abslap)),
        "curvature_p95": float(np.percentile(abslap, 95)),
        "high_freq_energy_fraction": float(high_pw / max(total_pw, 1e-18)),
        "zero_crossing_edge_fraction": float(edges / max(total_edges, 1)),
        "components": float(comps),
        "cavities": float(cavs),
        "directional_anisotropy": float(anisot),
        "repeat_autocorr": float(best_corr),
    }
    ref = {
        "P": P, "V": V.ravel(), "occ": occ,
        "components": int(comps), "cavities": int(cavs),
        "thin_mask": np.abs(V) < 0.05,
        "feature_vector": np.array([feats[k] for k in FEATURE_NAMES], dtype=np.float64),
    }
    return feats, ref


def build_split_for_shape(defn: Dict[str, Any]) -> Dict[str, Any]:
    name = defn["name"]
    fn = defn["fn"]
    sampler = defn["surf_sampler"]
    rng_tr = np.random.default_rng(_seed_for(name, 1))
    rng_va = np.random.default_rng(_seed_for(name, 2))
    rng_te = np.random.default_rng(_seed_for(name, 3))
    train = _make_points(fn, sampler, rng_tr, n_surf=56, n_uniform=112, n_near=56)
    val = _make_points(fn, sampler, rng_va, n_surf=44, n_uniform=76, n_near=40)
    test = _make_points(fn, sampler, rng_te, n_surf=56, n_uniform=104, n_near=48)
    feats, ref = _grid_features(fn)
    return {
        "name": name, "category": defn["category"], "split": defn["split"],
        "tags": list(defn["tags"]), "description": defn["description"],
        "analytic_csg": bool(defn["analytic_csg"]), "source": defn["source"],
        "train": train, "val": val, "test": test,
        "features": feats, "feature_vector": ref["feature_vector"],
        "feature_names": list(FEATURE_NAMES),
        "reference_topology": {
            "P": ref["P"], "V": ref["V"], "occ": ref["occ"],
            "components": ref["components"], "cavities": ref["cavities"],
            "thin_mask": ref["thin_mask"], "grid_n": TOPOLOGY_N,
        },
    }


def split_hash(split: Dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update((DATASET_SCHEMA + "|" + split["name"] + "|" + split["split"]).encode())
    for part in ("train", "val", "test"):
        for k in ("P", "V", "surface_P", "surface_normal"):
            arr = np.ascontiguousarray(split[part][k], dtype=np.float64)
            h.update(k.encode()); h.update(str(arr.shape).encode()); h.update(arr.tobytes())
    rt = split["reference_topology"]
    h.update(np.ascontiguousarray(rt["V"], dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(split["feature_vector"], dtype=np.float64).tobytes())
    return h.hexdigest()


# Module-level cache for repeated calls in the same benchmark run
_CACHE: Dict[str, Any] = {}


def build_dataset(use_cache: bool = True) -> Dict[str, Any]:
    if use_cache and "built" in _CACHE:
        return _CACHE["built"]
    t0 = time.perf_counter()
    defs = build_shape_definitions()
    splits: Dict[str, Dict[str, Any]] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    overall_hash = hashlib.sha256()
    overall_hash.update(DATASET_SCHEMA.encode())
    for sp in SHAPE_SPECS:
        name = sp["name"]
        split = build_split_for_shape(defs[name])
        splits[name] = split
        sh = split_hash(split)
        overall_hash.update(name.encode()); overall_hash.update(sh.encode())
        meta[name] = {
            "name": name, "category": split["category"], "split": split["split"],
            "tags": split["tags"], "description": split["description"],
            "analytic_csg": split["analytic_csg"], "source": split["source"],
            "sample_counts": {
                "train": {k: int(len(split["train"][k])) for k in ("P", "surface_P")},
                "val": {k: int(len(split["val"][k])) for k in ("P", "surface_P")},
                "test": {k: int(len(split["test"][k])) for k in ("P", "surface_P")},
                "topology_grid": f"{TOPOLOGY_N}^3",
            },
            "features": {k: float(v) for k, v in split["features"].items()},
            "feature_vector": [float(x) for x in split["feature_vector"]],
            "feature_names": split["feature_names"],
            "reference_topology": {
                "components": split["reference_topology"]["components"],
                "cavities": split["reference_topology"]["cavities"],
                "thin_fraction": float(np.mean(split["reference_topology"]["thin_mask"])),
            },
            "reference_field_range": [float(np.min(split["test"]["V"])), float(np.max(split["test"]["V"]))],
            "split_hash": sh,
        }
    built = {
        "schema": DATASET_SCHEMA,
        "version": 1,
        "domain_half": DOMAIN_HALF,
        "topology_grid_n": TOPOLOGY_N,
        "seed": SEED,
        "shapes": splits,
        "metadata": meta,
        "shape_names": [s["name"] for s in SHAPE_SPECS],
        "train_shapes": [s["name"] for s in SHAPE_SPECS if s["split"] == "train"],
        "heldout_shapes": [s["name"] for s in SHAPE_SPECS if s["split"] == "heldout"],
        "feature_names": list(FEATURE_NAMES),
        "dataset_hash": overall_hash.hexdigest(),
        "build_sec": time.perf_counter() - t0,
    }
    if use_cache:
        _CACHE["built"] = built
    return built


def verification_smoke() -> Dict[str, Any]:
    d = build_dataset()
    return {
        "shapes": len(d["shape_names"]), "train": len(d["train_shapes"]),
        "heldout": len(d["heldout_shapes"]), "hash": d["dataset_hash"],
        "build_sec": d["build_sec"],
    }


if __name__ == "__main__":
    print(json.dumps(verification_smoke(), indent=2))
