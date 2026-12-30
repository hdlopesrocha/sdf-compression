#!/usr/bin/env python3
"""Controlled benchmark dataset for Prompt 13 (universal geometry compiler &
representation interoperability).

Reuses the deterministic Prompt 12 reference definitions/splits for twelve
stable shapes and adds two interoperability-focused shapes: a smooth radial
parametric wave surface and a mixed smooth/sharp multi-part assembly.  No
production assets or codecs are touched.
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
for p in (str(UGR), ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "structure",
          ROOT / "tools" / "report_prototypes" / "multiresolution",
          ROOT / "tools" / "report_prototypes" / "autonomous_research"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

_spec = importlib.util.spec_from_file_location("ugr12_dataset", UGR / "dataset.py")
ug_ds = importlib.util.module_from_spec(_spec)
sys.modules["ugr12_dataset"] = ug_ds
_spec.loader.exec_module(ug_ds)

SCHEMA = "ugc-interoperability-dataset-v1"
SEED = 20261231
DOMAIN_HALF = 0.62

SELECTED = [
    "sphere", "torus", "mechanical_assembly", "aircraft_assembly",
    "repeated_architecture", "terrain", "sharp_box", "repeated_structures",
    "thin_concavity", "hollow_shell", "curved_ripple", "rabbit",
]
CUSTOM_NAMES = ["parametric_wave", "mixed_smooth_sharp"]
SHAPE_NAMES = SELECTED + CUSTOM_NAMES


def _parametric_wave_fn(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    r = np.linalg.norm(P, axis=1)
    theta = np.arctan2(P[:, 1], P[:, 0])
    z = np.clip(P[:, 2] / np.maximum(r, 1e-9), -1.0, 1.0)
    phi = np.arccos(z)
    radius = 0.34 + 0.048 * np.sin(4.0 * theta) * np.sin(3.0 * phi) + 0.014 * np.cos(5.0 * phi)
    return r - radius


def _mixed_smooth_sharp_fn(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    fp = ug_ds.fp
    body = fp.sphere(P, (-0.20, 0.0, 0.0), 0.21)
    box = fp.box(P, (0.17, 0.0, 0.0), (0.20, 0.14, 0.14), rounding=0.012)
    smooth_join = fp.smin(body, box, 0.035)
    # A thin sharp fin deliberately creates mixed smooth/sharp regions.
    fin = fp.box(P, (0.03, 0.0, 0.235), (0.17, 0.018, 0.095), rounding=0.0)
    return np.minimum(smooth_join, fin)


def build_dataset(use_cache: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()
    base = ug_ds.build_dataset()
    defs: Dict[str, Dict[str, Any]] = {}
    splits: Dict[str, Dict[str, Any]] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    overall = hashlib.sha256(); overall.update(SCHEMA.encode())

    def add_shape(defn: Dict[str, Any], split: Dict[str, Any], source_hint: str = ""):
        name = defn["name"]
        split = dict(split)
        split["name"] = name
        split["_fn"] = defn["fn"]
        defs[name] = defn
        splits[name] = split
        sh = ug_ds.split_hash(split)
        overall.update(name.encode()); overall.update(sh.encode())
        rt = split["reference_topology"]
        meta[name] = {
            "name": name, "category": defn["category"], "tags": list(defn["tags"]),
            "description": defn["description"], "analytic_csg": bool(defn.get("analytic_csg", False)),
            "source": defn.get("source", source_hint), "split_hash": sh,
            "sample_counts": {
                "train": {"P": int(len(split["train"]["P"])), "surface_P": int(len(split["train"]["surface_P"]))},
                "val": {"P": int(len(split["val"]["P"])), "surface_P": int(len(split["val"]["surface_P"]))},
                "test": {"P": int(len(split["test"]["P"])), "surface_P": int(len(split["test"]["surface_P"]))},
                "surface_fit": int(len(split["surface_fit"]["P"])),
                "topology_grid": str(split["reference_topology"]["V"].shape),
            },
            "features": {k: float(v) for k, v in split["features"].items()},
            "reference_topology": {
                "components": int(rt["components"]), "cavities": int(rt["cavities"]),
                "thin_fraction": float(np.mean(rt["thin_mask"])),
                "occupied_cells": int(np.sum(rt["occ"])),
            },
        }

    for name in SELECTED:
        d = base["definitions"][name]
        add_shape(d, base["shapes"][name], source_hint=d.get("source", "Prompt 12 closed-form reference"))
    # Custom shapes use Prompt 12 deterministic split/sampling utilities only.
    for name, fn, category, tags, desc in [
        ("parametric_wave", _parametric_wave_fn, "smooth_parametric_surface",
         ["smooth", "parametric", "curved", "high_frequency_mild", "surface"],
         "Smooth radial rippled parametric surface field (natural Bezier/NURBS patch target)"),
        ("mixed_smooth_sharp", _mixed_smooth_sharp_fn, "mixed_smooth_sharp",
         ["mixed", "smooth", "sharp", "thin", "repeated", "csg", "interoperability"],
         "Smooth-union sphere/box body plus thin sharp fin (deliberate boundary/interoperability challenge)"),
    ]:
        defn = {
            "name": name, "category": category, "tags": tags, "description": desc,
            "fn": fn, "surf_sampler": ug_ds.asri_ds._generic_surface_sampler(fn),
            "analytic_csg": False, "source": "universal_compiler custom interoperable benchmark shape",
        }
        split = ug_ds._split_for_shape(defn)
        add_shape(defn, split, source_hint=defn["source"])
    all_tags = set()
    for m in meta.values():
        all_tags.update(m["tags"])
    built = {
        "schema": SCHEMA, "dataset_hash": overall.hexdigest(),
        "shape_names": list(SHAPE_NAMES), "shape_count": len(SHAPE_NAMES),
        "topology_grid_n": int(ug_ds.TOPOLOGY_N),
        "feature_names": list(ug_ds.FEATURE_NAMES),
        "definitions": defs, "shapes": splits, "metadata": meta,
        "all_tags": sorted(all_tags), "build_sec": round(time.perf_counter() - t0, 3),
        "notes": "Controlled 14-shape object set for interoperability; no production rabbit codec benchmark changed.",
    }
    return built


def dataset_summary(d: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema": d["schema"], "dataset_hash": d["dataset_hash"],
        "shape_count": d["shape_count"], "shape_names": d["shape_names"],
        "all_tags": d["all_tags"], "topology_grid_n": d["topology_grid_n"],
        "shapes": d["metadata"],
    }


if __name__ == "__main__":
    d = build_dataset()
    print(d["shape_count"], d["dataset_hash"][:16], d["build_sec"], "s")
    for s in d["shape_names"]:
        m = d["metadata"][s]
        print(s, m["category"], m["sample_counts"]["test"], m["reference_topology"])
