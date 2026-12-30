#!/usr/bin/env python3
"""Benchmark dataset wrapper and geometry-domain taxonomy for Prompt 16.

Reuses the deterministic 25-shape Prompt 15 closed-form dataset (same split
protocol, fields, reference topology and test points) and defines disjoint
geometry domains plus balanced evolution/held-out shape partitions.
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PD = ROOT / "tools" / "report_prototypes" / "procedural_discovery"
for p in (str(HERE), str(PD)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pd_dataset

DATASET_SCHEMA = "ge-geometry-evolution-dataset-v1"

DOMAIN_MEMBERS = {
    "primitives": ["sphere", "torus", "rounded_box", "capsule", "cone",
                   "composite_smooth_union", "nested_shell"],
    "organic_scanned_vegetation": ["rabbit", "procedural_tree", "humanoid_figure"],
    "mechanical_aircraft": ["aircraft_assembly", "mechanical_assembly", "mixed_smooth_sharp", "hollow_shell"],
    "architecture_terrain": ["repeated_architecture", "terrain"],
    "repeated_symmetric": ["linear_repeated_spheres", "rotational_ring6", "radial_spokes6",
                           "grid_2x3_spheres", "bilateral_symmetric"],
    "adversarial_high_frequency": ["near_symmetric_asymmetric", "deformed_repeated",
                                   "high_curvature_ripple", "adversarial_rock"],
}

# Balanced evolution/search versus held-out test shapes across domains.
TRAIN_SHAPES = [
    "sphere", "torus", "composite_smooth_union",
    "rabbit", "procedural_tree",
    "aircraft_assembly", "mechanical_assembly",
    "repeated_architecture", "adversarial_rock",
    "rotational_ring6", "grid_2x3_spheres", "high_curvature_ripple",
]
HELDOUT_SHAPES = [
    "rounded_box", "capsule", "cone", "nested_shell",
    "humanoid_figure", "mixed_smooth_sharp", "hollow_shell", "terrain",
    "linear_repeated_spheres", "radial_spokes6", "bilateral_symmetric",
    "near_symmetric_asymmetric", "deformed_repeated",
]

REQUIRED_CLASS_TAGS = [
    "primitive", "organic", "aircraft", "mechanical", "architecture", "vegetation",
    "terrain", "scanned", "thin", "high_frequency", "adversarial", "repeated",
    "topology", "irregular",
]


def _shape_domain(name: str, tags: List[str]) -> str:
    for dom, members in DOMAIN_MEMBERS.items():
        if name in members:
            return dom
    return "unassigned"


def build_dataset() -> Dict[str, Any]:
    t0 = time.perf_counter()
    base = pd_dataset.build_dataset()
    names = list(base["shape_names"])
    assert len(names) == 25
    shapes = {}
    metadata = {}
    h = hashlib.sha256(); h.update(DATASET_SCHEMA.encode()); h.update(base["dataset_hash"].encode())
    for name in names:
        sp = base["shapes"][name]
        mbase = base["metadata"][name]
        domain = _shape_domain(name, mbase.get("tags", []))
        split = "evolution_train" if name in TRAIN_SHAPES else ("heldout_test" if name in HELDOUT_SHAPES else "unassigned")
        # Attach convenient cached numpy references (same deterministic splits).
        sp = dict(sp)
        sp["domain"] = domain
        sp["partition"] = split
        shapes[name] = sp
        metadata[name] = {
            "name": name,
            "domain": domain,
            "partition": split,
            "category": mbase.get("category"),
            "tags": list(mbase.get("tags", [])),
            "description": mbase.get("description", ""),
            "expected_primitives": list(mbase.get("expected_primitives", []) or []),
            "reference_topology": dict(sp.get("reference_topology", {})),
            "source": mbase.get("source", "Prompt 15 shared dataset"),
        }
        for k in ("domain", "partition"):
            h.update(str(metadata[name][k]).encode())
    all_tags = sorted({t for m in metadata.values() for t in m["tags"]})
    built = {
        "schema": DATASET_SCHEMA,
        "base_schema": base["schema"],
        "base_dataset_hash": base["dataset_hash"],
        "dataset_hash": h.hexdigest(),
        "shape_count": len(names),
        "shape_names": names,
        "train_shapes": [n for n in names if n in TRAIN_SHAPES],
        "heldout_shapes": [n for n in names if n in HELDOUT_SHAPES],
        "domains": {d: [n for n in members if n in names] for d, members in DOMAIN_MEMBERS.items()},
        "shapes": shapes,
        "metadata": metadata,
        "all_tags": all_tags,
        "build_sec": round(time.perf_counter() - t0, 3),
    }
    return built


def dataset_summary(d: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema": d["schema"],
        "base_dataset_hash": d["base_dataset_hash"],
        "dataset_hash": d["dataset_hash"],
        "shape_count": d["shape_count"],
        "shape_names": d["shape_names"],
        "train_shapes": d["train_shapes"],
        "heldout_shapes": d["heldout_shapes"],
        "domains": d["domains"],
        "domain_counts": {k: len(v) for k, v in d["domains"].items()},
        "all_tags": d["all_tags"],
        "shapes": {n: {
            "domain": d["metadata"][n]["domain"],
            "partition": d["metadata"][n]["partition"],
            "category": d["metadata"][n]["category"],
            "tags": d["metadata"][n]["tags"],
            "reference_topology": {k: d["metadata"][n]["reference_topology"].get(k)
                                   for k in ("components", "cavities")},
            "split_counts": {part: {
                "surface": int(len(d["shapes"][n][part]["surface_P"])),
                "field": int(len(d["shapes"][n][part]["P"])),
            } for part in ("train", "val", "test")},
        } for n in d["shape_names"]},
        "build_sec": d["build_sec"],
    }


if __name__ == "__main__":
    d = build_dataset()
    print(d["shape_count"], d["dataset_hash"], d["build_sec"], len(d["train_shapes"]), len(d["heldout_shapes"]))
    for k, v in d["domains"].items():
        print(k, len(v), v)
