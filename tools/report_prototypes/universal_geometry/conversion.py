#!/usr/bin/env python3
"""Representation conversion audits: implicit field -> triangle mesh -> closest
surface distance / field, plus lossy conversion diagnostics assembled from
fitted representation metrics by the benchmark runner.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(HERE), ROOT / "tools" / "report_prototypes" / "multiresolution",
          ROOT / "tools" / "report_prototypes" / "basis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from base import fd_gradient
from aircraft_generator import _grid_coords, marching_tetrahedra, mesh_watertight_stats
from mesh_bvh import TriangleBVH


def mesh_sdf_roundtrip_audit(fn, linspace_half: float = 0.66, n: int = 22,
                             n_query: int = 120, seed: int = 20261231) -> Dict[str, Any]:
    t0 = time.perf_counter()
    points, dims = _grid_coords(n, n, n, extent=linspace_half)
    vals = np.asarray(fn(points), dtype=np.float64).reshape(dims)
    verts, faces = marching_tetrahedra(vals, points, value_fn=fn)
    stats = mesh_watertight_stats(verts, faces)
    vres = np.abs(np.asarray(fn(verts), dtype=np.float64)) if len(verts) else np.array([])
    # mesh -> implicit conversion error: compare closest triangle distance to
    # reference field magnitude on held-out uniform points.
    rng = np.random.default_rng(seed)
    Q = rng.uniform(-0.52, 0.52, size=(n_query, 3))
    ref_abs = np.abs(np.asarray(fn(Q), dtype=np.float64))
    mesh_dist = None
    mesh_err = None
    if len(faces):
        tris = np.stack([verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]], axis=1)
        # cap triangle count for bounded audit runtime if needed
        bvh = TriangleBVH(tris)
        mesh_dist = bvh.closest_distance(Q)
        mesh_err = np.abs(mesh_dist - ref_abs)
    return {
        "grid_n": int(n), "grid_extent": float(linspace_half),
        "grid_values": int(vals.size), "seconds": round(time.perf_counter() - t0, 3),
        "mesh": stats,
        "vertex_reference_field_abs_rms": float(np.sqrt(np.mean(vres ** 2))) if len(vres) else None,
        "vertex_reference_field_abs_max": float(np.max(vres)) if len(vres) else None,
        "mesh_to_implicit_query_points": int(len(Q)),
        "closest_triangle_distance_mean": float(np.mean(mesh_dist)) if mesh_dist is not None else None,
        "field_abs_mean": float(np.mean(ref_abs)),
        "distance_vs_field_abs_diff_mean": float(np.mean(mesh_err)) if mesh_err is not None else None,
        "distance_vs_field_abs_diff_max": float(np.max(mesh_err)) if mesh_err is not None else None,
        "conversion_note": "zero-set mesh extraction is approximate and sampled on the grid; converting the mesh back to an implicit field requires an additional nearest-surface/ reconstruction step and does not preserve exact distance",
    }


CONVERSION_TAXONOMY: List[Dict[str, Any]] = [
    {"source": "analytic CSG / reference field", "target": "triangle mesh (marching tetrahedra)",
     "class": "approximate sampled zero-set", "exact": False,
     "notes": "Vertex positions lie on linear grid-edge zero crossings; watertightness depends on consistent tetrahedral diagonals and sampled topology; curved/thin features and topology can be lost at coarse grids."},
    {"source": "triangle mesh", "target": "SDF / implicit field (grid or fitted)",
     "class": "approximate, lossy, resolution dependent", "exact": False,
     "notes": "Requires sampling/projection and reconstruction; signed distance is not exact for non-watertight meshes and fine details vanish at coarse grid resolution; computed closest-triangle distance is not a certified SDF."},
    {"source": "reference SDF field", "target": "polynomial / rational / RBF / spectral implicit",
     "class": "approximate; zero set and field both change", "exact": False,
     "notes": "Zero-set preservation must be validated independently from field value error; polynomial/rational/RBF/spectral zeros can add spurious components or lose topology; none is an exact distance field."},
    {"source": "reference field / mesh surface", "target": "Bezier patch surface",
     "class": "approximate surface-only; not a global field", "exact": False,
     "notes": "Requires automatic chart decomposition and parameterization; seams are not watertight or C1 unless explicitly constrained; no global signed-distance query is exposed."},
    {"source": "reference field", "target": "local Hermite/Taylor or sparse octree field",
     "class": "approximate piecewise implicit/volume", "exact": False,
     "notes": "Cell/trilinear interpolation is local; cell-face continuity and occupancy classification are empirical; sparse outside leaves store sign constants rather than distances."},
    {"source": "reference field", "target": "structural CSG primitive program",
     "class": "approximate primitive synthesis", "exact": False,
     "notes": "Fitted primitives preserve exact semantics of the fitted CSG program, not of the source geometry; boolean assembly may create creases/overlaps or miss thin parts."},
    {"source": "hybrid representation", "target": "executable GPU kernel / USIR",
     "class": "executable research kernel; not exact .sdfc lowering", "exact": False,
     "notes": "Hybrid and alternative-family prototypes are executable as research Vulkan compute kernels; conversion to the production .sdfc/FLDD format would require a new codec/format contract and is intentionally not performed here."},
    {"source": "existing production SDF (.sdfc)", "target": "alternative representation",
     "class": "not implemented in production; isolated prototype only", "exact": False,
     "notes": "Production .sdfc/FLDD assets and runtime are untouched; production integration would require validated adapter/format work and explicit review."},
]


def conversion_audit_summary(dataset: Dict[str, Any], shape_names: List[str], n: int = 20) -> Dict[str, Any]:
    out = {}
    for name in shape_names:
        fn = dataset["definitions"][name]["fn"]
        out[name] = mesh_sdf_roundtrip_audit(fn, n=n, n_query=100)
    return {"taxonomy": CONVERSION_TAXONOMY, "mesh_sdf_roundtrip": out,
            "protocol": {"mesh_sdf_roundtrip": f"deterministic marching tetrahedra on a {n}^3 grid over [-0.66,0.66]^3; field magnitude and closest-triangle distance evaluated on 100 held-out uniform points; no production conversion",
                         "fitted_model_mesh_export": None}}


def model_mesh_export_audit(reference_fn, model, shape_name: str, family: str, tag: str,
                            n: int = 16, half: float = 0.66) -> Dict[str, Any]:
    """Zero-set conversion of a fitted implicit/poly/RBF/structural/hybrid
    model to a triangle mesh on a deterministic grid, measured against the
    reference field at mesh vertices."""
    t0 = time.perf_counter()
    points, dims = _grid_coords(n, n, n, extent=half)
    f = lambda P: np.asarray(model.field(P), dtype=np.float64).reshape(-1)
    vals = f(points).reshape(dims)
    finite_vals = np.isfinite(vals)
    clean = np.where(finite_vals, vals, 1.0)
    verts, faces = marching_tetrahedra(clean, points, value_fn=f)
    stats = mesh_watertight_stats(verts, faces)
    ref_vals = np.abs(np.asarray(reference_fn(verts), dtype=np.float64)) if len(verts) else np.array([])
    # compare exported mesh bbox/area to reference? include bbox extent
    bbox = None
    if len(verts):
        bbox = {"min": np.min(verts, axis=0).tolist(), "max": np.max(verts, axis=0).tolist()}
    return {
        "shape": shape_name, "family": family, "tag": tag,
        "grid_n": int(n), "grid_extent": float(half),
        "model_field_nonfinite_grid_nodes": int(np.sum(~finite_vals)),
        "mesh": stats,
        "vertices": int(len(verts)), "triangles": int(len(faces)),
        "vertices_reference_abs_field_rms": float(np.sqrt(np.mean(ref_vals ** 2))) if len(ref_vals) else None,
        "vertices_reference_abs_field_max": float(np.max(ref_vals)) if len(ref_vals) else None,
        "bbox": bbox,
        "seconds": round(time.perf_counter() - t0, 3),
        "conversion_class": "approximate sampled zero-set mesh extraction; topology changes/spurious components possible; not a certified surface reconstruction",
    }
