#!/usr/bin/env python3
"""Deterministic 14-shape geometry benchmark for information-theoretic
compression analysis.

Reuses the controlled Prompt 13 interoperability dataset (same closed-form
fields, splits, topology grids and tags; hash ea132138d3ad20e2...) and adds
precomputed geometric descriptors needed for lower-bound and entropy analysis
(surface area, curvature statistics, feature sizes, topological descriptors).
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UGR = ROOT / "tools" / "report_prototypes" / "universal_geometry"
UGC = ROOT / "tools" / "report_prototypes" / "universal_compiler"
MULTI = ROOT / "tools" / "report_prototypes" / "multiresolution"
for p in (str(HERE), str(UGR), str(UGC), str(MULTI)):
    if str(p) not in sys.path:
        sys.path.append(str(p))

# Load Prompt 13 dataset under a private module name to avoid shadowing.
_spec = importlib.util.spec_from_file_location("_it_prompt13_dataset", UGC / "dataset.py")
_ugc_ds = importlib.util.module_from_spec(_spec)
sys.modules["_it_prompt13_dataset"] = _ugc_ds
_spec.loader.exec_module(_ugc_ds)

import aircraft_generator as ag  # multiresolution helper (marching tetrahedra)
import metrics as ugr_metrics  # Prompt 12 read-only metric helpers

DATASET_SCHEMA = "it-geometry-compression-dataset-v1"
DOMAIN_HALF = 0.62
TARGET_RMS = 0.025
TARGET_MAX = 0.09


def _surface_area(fn, n: int = 20, half: float = 0.64) -> Dict[str, Any]:
    """Reference zero-set area via marching tetrahedra on a deterministic grid."""
    t0 = time.perf_counter()
    pts, dims = ag._grid_coords(n, n, n, extent=half)
    vals = np.asarray(fn(pts), dtype=np.float64).reshape(dims)
    vals = np.where(np.isfinite(vals), vals, 1.0)
    verts, faces = ag.marching_tetrahedra(vals, pts, value_fn=fn)
    if len(faces):
        v0 = verts[faces[:, 0]]; v1 = verts[faces[:, 1]]; v2 = verts[faces[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        area = float(np.sum(areas))
    else:
        area = 0.0
    return {"surface_area": area, "mesh_grid_n": int(n), "mesh_vertices": int(len(verts)),
            "mesh_triangles": int(len(faces)), "area_est_sec": round(time.perf_counter() - t0, 4)}


def build_dataset(use_cache: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()
    base = _ugc_ds.build_dataset()
    shapes: Dict[str, Any] = {}
    meta: Dict[str, Any] = {}
    overall = hashlib.sha256(); overall.update(DATASET_SCHEMA.encode())
    for name in base["shape_names"]:
        sp = dict(base["shapes"][name])
        fn = sp["_fn"]
        test = sp["test"]
        surfP = np.asarray(test["surface_P"], dtype=np.float64)
        curv = ugr_metrics.curvature_proxy(fn, surfP)
        area_info = _surface_area(fn)
        rt = sp["reference_topology"]
        # Geometric/statistical descriptors used by estimators.
        sp = dict(sp)
        sp["descriptors"] = {
            **area_info,
            "curvature_mean": float(np.mean(curv)),
            "curvature_p95": float(np.percentile(curv, 95)),
            "curvature_max": float(np.max(curv)),
            "curvature_median": float(np.median(curv)),
            "surface_points_test": int(len(surfP)),
            "thin_cell_fraction": float(np.mean(rt["thin_mask"])),
            "topology_components": int(rt["components"]),
            "topology_cavities": int(rt["cavities"]),
            "occupied_cells": int(np.sum(rt["occ"])),
            "topology_grid_n": int(rt["occ"].shape[0]),
        }
        shapes[name] = sp
        m = dict(base["metadata"][name])
        m["descriptors"] = dict(sp["descriptors"])
        meta[name] = m
        overall.update(name.encode())
        overall.update(str(base["shapes"][name].get("split_hash", "")).encode())
        # include area/curvature descriptors in object hash for analysis identity
        overall.update(f"{area_info['surface_area']:.9g}:{np.mean(curv):.9g}".encode())
    built = {
        "schema": DATASET_SCHEMA,
        "base_schema": base["schema"],
        "base_dataset_hash": base["dataset_hash"],
        "dataset_hash": overall.hexdigest(),
        "shape_count": len(base["shape_names"]),
        "shape_names": list(base["shape_names"]),
        "topology_grid_n": int(base["topology_grid_n"]),
        "definitions": base["definitions"],
        "shapes": shapes,
        "metadata": meta,
        "category_counts": {c: sum(1 for m in meta.values() if m.get("category") == c)
                            for c in sorted({m.get("category") for m in meta.values()})},
        "all_tags": sorted({t for m in meta.values() for t in m.get("tags", [])}),
        "build_sec": round(time.perf_counter() - t0, 3),
    }
    if built["build_sec"] > 1:
        built["build_sec"] = round(time.perf_counter() - t0, 3)
    return built


def dataset_summary(d: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema": d["schema"], "base_schema": d["base_schema"],
        "base_dataset_hash": d["base_dataset_hash"], "dataset_hash": d["dataset_hash"],
        "shape_count": d["shape_count"], "shape_names": d["shape_names"],
        "topology_grid_n": d["topology_grid_n"], "category_counts": d["category_counts"],
        "all_tags": d["all_tags"],
        "shapes": {name: {
            "category": m["category"], "tags": m["tags"], "description": m["description"],
            "source": m["source"], "analytic_csg": m["analytic_csg"],
            "descriptors": m["descriptors"],
            "reference_topology": m["reference_topology"],
            "sample_counts": m["sample_counts"],
        } for name, m in d["metadata"].items()},
        "build_sec": d["build_sec"],
    }
