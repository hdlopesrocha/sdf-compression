#!/usr/bin/env python3
"""Prompt 05: certified geometry and topology preservation experiment.

Reproducible CPU/GPU study using the shared certification engine concepts:
  * adversarial analytic geometry suite + robust OBJ mesh topology audit;
  * local certification methods (interval, adaptive branch-and-bound,
    Bernstein, Taylor model, Lipschitz covering legacy/corrected);
  * quantization-aware certification (FP32/FP16/INT16/INT8) and topology
    changes under quantization/resolution/LOD interpolation;
  * conservative sign classification, safe stepping, blending/LOD bounds and
    zero-set isotopy condition;
  * ablation table A-K and certificate storage overhead;
  * actual Vulkan GPU query numerical agreement on dense reference grids.

Run from repository root:
    python3 tools/report_prototypes/certtopo/run_certtopo.py
Outputs:
    assets/prototypes/certtopo_results.json
    docs/report/figures/prototypes/certtopo_*.png
    tools/report_prototypes/certtopo/RESULTS.md
"""
from __future__ import annotations

import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CERT_DIR = ROOT / "tools" / "report_prototypes" / "certified"
TOPO_DIR = ROOT / "tools" / "report_prototypes" / "topology"
for p in (str(HERE), str(CERT_DIR), str(TOPO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from casl_core import (
    AnalyticShape,
    Interval,
    TrilinearGrid,
    analytic_poly_coeffs_in_frame,
    decode_dense_rabbit_grid,
    dense_error,
    eval_poly_u,
    fit_poly_local,
    interval_subdiv_bound,
    lattice_points,
    legacy_cover_ratio,
    lipschitz_covering_bound,
    plane_bernstein_bound,
    poly_bernstein_affine,
    poly_grad_world_bound,
    poly_interval_quad,
    poly_vs_trilinear_bernstein_bound,
    poly_vs_trilinear_interval_bound,
    quantization_budget,
    quantize_coeffs,
    covering_radius,
)
from audit_sdfc import compute_builder_lref, parse_recursive_asset, parse_selfopt_asset
import cert_models as cm
from topology_core import (
    build_analytic_shapes,
    grid_coords,
    label_components,
    occupancy_iou_binary,
    sdf_box,
    sdf_capsule,
    sdf_shell,
    sdf_sphere,
    sdf_torus,
    sdf_union,
    thin_recall_precision,
    voxel_topology,
)

ART = ROOT / "assets" / "prototypes"
FIG = ROOT / "docs" / "report" / "figures" / "prototypes"
OUT_JSON = ART / "certtopo_results.json"
OUT_MD = HERE / "RESULTS.md"
SHADER_DIR = ROOT / "build" / "shaders"
BIN = ROOT / "build" / "sdfc"


def arr_stats(values) -> Dict[str, Any] | None:
    a = np.asarray([float(v) for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
    if a.size == 0:
        return None
    return {
        "count": int(a.size), "min": float(np.min(a)), "median": float(np.median(a)),
        "mean": float(np.mean(a)), "p90": float(np.percentile(a, 90)), "max": float(np.max(a)),
    }


# ---------------------------------------------------------------------------
# Extended analytic geometry suite with explicit reference conventions
# ---------------------------------------------------------------------------

def sdf_ellipsoid(radii=(0.50, 0.30, 0.40)):
    r = np.asarray(radii, dtype=np.float64)

    def f(P):
        q = P / r
        k0 = np.linalg.norm(q, axis=-1)
        k1 = np.linalg.norm(q / r, axis=-1)
        # Approximate conservative ellipsoid SDF (sign exact, zero set exact);
        # declared as implicit approximation, not an exact distance function.
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-12)

    return f


def sdf_cylinder(radius=0.28, h=0.40):
    def f(P):
        q = np.stack([np.sqrt(P[..., 0] ** 2 + P[..., 2] ** 2) - radius,
                      np.abs(P[..., 1]) - h], axis=-1)
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        inside = np.minimum(np.maximum(q[..., 0], q[..., 1]), 0.0)
        return outside + inside

    return f


def sdf_smooth_union(a, b, k=0.05):
    def f(P):
        da, db = a(P), b(P)
        h = np.clip(0.5 + 0.5 * (db - da) / max(k, 1e-9), 0.0, 1.0)
        return (1.0 - h) * da + h * db - k * h * (1.0 - h)
    return f


def sdf_subtract(a, b):
    return lambda P: np.maximum(a(P), -b(P))


def sdf_intersect(a, b):
    return lambda P: np.maximum(a(P), b(P))


def sdf_revolve_profile(profile_fn):
    return profile_fn


def sdf_two_cavities_box():
    outer = sdf_box(0.55, 0.55, 0.55)
    cav1 = sdf_sphere((0.25, 0.0, 0.0), 0.18)
    cav2 = sdf_sphere((-0.25, 0.0, 0.0), 0.18)
    return sdf_subtract(outer, sdf_union(cav1, cav2))


def sdf_interconnected_cavities():
    outer = sdf_box(0.60, 0.55, 0.55)
    cav1 = sdf_sphere((0.28, 0.0, 0.0), 0.18)
    cav2 = sdf_sphere((-0.28, 0.0, 0.0), 0.18)
    neck = sdf_capsule((-0.28, 0.0, 0.0), (0.28, 0.0, 0.0), 0.06)
    return sdf_subtract(outer, sdf_union(cav1, cav2, neck))


def sdf_multiple_tunnels():
    # Three parallel solid tori merged: beta0=1, beta1=3, beta2=0.
    t1 = sdf_torus(0.50, 0.10)
    def shifted(fn, dz):
        return lambda P: fn(P - np.array([0.0, 0.0, dz]))
    return sdf_union(shifted(t1, -0.28), shifted(t1, 0.0), shifted(t1, 0.28))


def sdf_rapid_curvature():
    def f(P):
        r = np.linalg.norm(P, axis=-1)
        mod = 0.47 + 0.035 * np.sin(7.0 * P[..., 0]) * np.sin(7.0 * P[..., 1]) * np.sin(7.0 * P[..., 2])
        return r - mod
    return f


def build_geometry_suite() -> Dict[str, Dict[str, Any]]:
    shapes: Dict[str, Dict[str, Any]] = {}

    def add(name, fn, expected, reach, category, convention="exact analytic SDF", smooth=True, notes=""):
        shapes[name] = {
            "name": name, "sdf": fn, "expected_betti": tuple(expected),
            "reach_bound": None if reach is None else float(reach),
            "category": category, "reference_convention": convention,
            "smooth_reference": bool(smooth), "notes": notes,
        }

    add("sphere", sdf_sphere((0, 0, 0), 0.55), (1, 0, 0), 0.55, "simple")
    add("box", sdf_box(0.45, 0.35, 0.40), (1, 0, 0), None, "simple", smooth=False,
        notes="sharp edges/corners; reach not positive")
    add("capsule", sdf_capsule((-0.35, 0, 0), (0.35, 0, 0), 0.18), (1, 0, 0), 0.18, "simple")
    add("torus", sdf_torus(0.45, 0.15), (1, 1, 0), 0.15, "simple")
    add("cylinder", sdf_cylinder(0.28, 0.40), (1, 0, 0), None, "simple", smooth=False,
        notes="sharp cap edges; reach not positive")
    add("ellipsoid", sdf_ellipsoid((0.50, 0.30, 0.40)), (1, 0, 0), None, "simple",
        convention="implicit ellipsoid approximation (zero set exact; not exact distance)",
        notes="zero set smooth; distance Lipschitz proxy")
    add("two_components", sdf_union(sdf_sphere((-0.40, 0, 0), 0.26), sdf_sphere((0.40, 0, 0), 0.26)),
        (2, 0, 0), 0.14, "topological", notes="surface gap 0.28")
    add("three_components", sdf_union(
        sdf_sphere((-0.48, 0, 0), 0.12), sdf_sphere((0, 0.46, 0), 0.12), sdf_sphere((0.48, 0, 0), 0.12)),
        (3, 0, 0), 0.12, "topological")
    add("hollow_sphere", sdf_shell(0.58, 0.34), (1, 0, 1), 0.12, "topological",
        notes="wall thickness 0.24, cavity radius 0.34")
    add("nested_shells", sdf_union(sdf_shell(0.62, 0.46), sdf_sphere((0, 0, 0), 0.20)),
        (2, 0, 1), 0.08, "topological", notes="outer shell wall 0.16 + inner solid sphere")
    add("narrow_tunnel_torus", sdf_torus(0.45, 0.06), (1, 1, 0), 0.06, "topological")
    add("multiple_cavities", sdf_two_cavities_box(), (1, 0, 2), 0.07, "topological")
    add("interconnected_cavities", sdf_interconnected_cavities(), (1, 0, 1), 0.06, "topological",
        notes="two spherical cavities joined by r=0.06 neck")
    add("multiple_tunnels_components", sdf_multiple_tunnels(), (3, 3, 0), 0.10, "topological",
        notes="three coaxial parallel tori separated above/below the central plane")
    add("closed_thin_shell", sdf_shell(0.58, 0.54), (1, 0, 1), 0.02, "topological",
        notes="wall thickness 0.04")
    add("thin_slab", sdf_box(0.60, 0.025, 0.60), (1, 0, 0), 0.025, "adversarial", smooth=False)
    add("narrow_bridge", sdf_union(
        sdf_sphere((-0.42, 0, 0), 0.24), sdf_sphere((0.42, 0, 0), 0.24),
        sdf_capsule((-0.42, 0, 0), (0.42, 0, 0), 0.06)),
        (1, 0, 0), 0.06, "adversarial", notes="bridge radius 0.06")
    add("near_touching_components", sdf_union(
        sdf_sphere((-0.32, 0, 0), 0.30), sdf_sphere((0.32, 0, 0), 0.30)),
        (2, 0, 0), 0.02, "adversarial", notes="surface gap 0.04; below 48^3 resolution")
    add("narrow_gap", sdf_union(
        sdf_sphere((-0.36, 0, 0), 0.30), sdf_sphere((0.36, 0, 0), 0.30)),
        (2, 0, 0), 0.06, "adversarial", notes="surface gap 0.12")
    add("tiny_isolated_component", sdf_union(
        sdf_sphere((-0.25, 0, 0), 0.32), sdf_sphere((0.42, 0, 0), 0.06)),
        (2, 0, 0), 0.06, "adversarial", notes="tiny sphere r=0.06")
    add("thin_tunnel", sdf_torus(0.35, 0.035), (1, 1, 0), 0.035, "adversarial")
    add("high_curvature_torus", sdf_torus(0.55, 0.11), (1, 1, 0), 0.11, "adversarial")
    add("sharp_edge_box", sdf_box(0.42, 0.42, 0.42), (1, 0, 0), None, "adversarial", smooth=False)
    add("close_parallel_slabs", sdf_union(
        sdf_box(0.50, 0.025, 0.50), sdf_box(0.50, 0.025, 0.50)),
        (1, 0, 0), 0.025, "adversarial", smooth=False,
        notes="overlapping slabs form one plate; see separate gap case")
    add("close_parallel_plates_gap", sdf_union(
        lambda P: sdf_box(0.50, 0.025, 0.50)(P - np.array([0, 0.075, 0])),
        lambda P: sdf_box(0.50, 0.025, 0.50)(P - np.array([0, -0.075, 0]))),
        (2, 0, 0), 0.025, "adversarial", smooth=False, notes="two plates separated by gap 0.10")
    add("small_cavity", sdf_subtract(sdf_box(0.55, 0.55, 0.55), sdf_sphere((0, 0, 0), 0.08)),
        (1, 0, 1), 0.08, "adversarial")
    add("rapidly_varying_curvature", sdf_rapid_curvature(), (1, 0, 0), None, "adversarial",
        convention="implicit radial perturbation (sign/zero set exact; not exact distance)",
        notes="high-frequency curvature; reach not analytically bounded here")
    add("precision_limit_pair", sdf_union(
        sdf_sphere((-0.30, 0, 0), 0.298), sdf_sphere((0.30, 0, 0), 0.298)),
        (2, 0, 0), 0.002, "adversarial", notes="surface gap 0.004 near coarse-grid precision limit")
    return shapes


# ---------------------------------------------------------------------------
# Robust OBJ mesh topology audit
# ---------------------------------------------------------------------------

def parse_obj(path: Path) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    for line in path.read_text(errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if parts[0] == "v" and len(parts) >= 4:
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif parts[0] == "f" and len(parts) >= 4:
            idx = []
            for tok in parts[1:]:
                a = tok.split("/")[0]
                if a:
                    idx.append(int(a) - 1 if int(a) > 0 else len(verts) + int(a))
            for k in range(1, len(idx) - 1):
                faces.append((idx[0], idx[k], idx[k + 1]))
    return np.asarray(verts, dtype=np.float64), faces


def triangle_areas(verts: np.ndarray, faces: Sequence[Tuple[int, int, int]]) -> np.ndarray:
    out = np.zeros(len(faces), dtype=np.float64)
    for i, (a, b, c) in enumerate(faces):
        if a < 0 or b < 0 or c < 0 or a >= len(verts) or b >= len(verts) or c >= len(verts):
            continue
        out[i] = 0.5 * np.linalg.norm(np.cross(verts[b] - verts[a], verts[c] - verts[a]))
    return out


def analyze_mesh_topology(verts: np.ndarray, faces: Sequence[Tuple[int, int, int]],
                          check_self_intersections: bool = False) -> Dict[str, Any]:
    t0 = time.perf_counter()
    nV, nF = len(verts), len(faces)
    degenerate = []
    edge_faces: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    valid_faces = []
    for fi, (a, b, c) in enumerate(faces):
        bad_idx = a < 0 or b < 0 or c < 0 or a >= nV or b >= nV or c >= nV
        area = 0.0 if bad_idx else float(np.linalg.norm(np.cross(verts[b] - verts[a], verts[c] - verts[a])) * 0.5)
        if bad_idx or area <= 1e-15 or len({a, b, c}) < 3:
            degenerate.append(fi)
            continue
        valid_faces.append((fi, (a, b, c)))
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_faces.setdefault(key, []).append((fi, 1 if (u, v) == key else -1))
    boundary_edges = sum(1 for e, lst in edge_faces.items() if len(lst) == 1)
    nonmanifold_edges = sum(1 for e, lst in edge_faces.items() if len(lst) > 2)
    inconsistent_edges = 0
    for e, lst in edge_faces.items():
        if len(lst) == 2 and lst[0][1] == lst[1][1]:
            inconsistent_edges += 1
    # Face adjacency components via shared edges.
    parent = list(range(nF))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for e, lst in edge_faces.items():
        for i in range(1, len(lst)):
            union(lst[0][0], lst[i][0])
    roots = {find(fi) for fi, _ in valid_faces}
    used_vertices = set()
    for _, (a, b, c) in valid_faces:
        used_vertices.update((a, b, c))
    # Duplicate faces (undirected vertex sets).
    seen_faces = {}
    duplicates = 0
    for fi, (a, b, c) in valid_faces:
        key = tuple(sorted((a, b, c)))
        if key in seen_faces:
            duplicates += 1
        seen_faces[key] = fi
    # Euler characteristic (only meaningful for valid faces; include all used vertices).
    V = len(used_vertices)
    E = len(edge_faces)
    F = len(valid_faces)
    euler = V - E + F
    # Count triangles touching boundary edge sets etc.
    out = {
        "vertices": int(nV), "vertices_used": int(V), "triangles": int(nF),
        "valid_triangles": int(F), "degenerate_triangles": int(len(degenerate)),
        "degenerate_examples": degenerate[:8],
        "edges": int(E),
        "boundary_edges": int(boundary_edges), "nonmanifold_edges": int(nonmanifold_edges),
        "inconsistent_orientation_edges": int(inconsistent_edges),
        "duplicate_triangles": int(duplicates),
        "connected_components": int(len(roots)),
        "component_sizes_top": sorted(
            [sum(1 for fi, _ in valid_faces if find(fi) == r) for r in roots], reverse=True)[:10],
        "euler_characteristic": int(euler),
        "triangle_areas_min": float(np.min(triangle_areas(verts, faces))) if nF else None,
        "closed_manifold_like": bool(boundary_edges == 0 and nonmanifold_edges == 0 and inconsistent_edges == 0 and len(degenerate) == 0),
    }
    if check_self_intersections and F <= 200:
        # Small synthetic meshes: exact edge-vs-triangle tests.
        def seg_tri(p, q, a, b, c):
            d = q - p
            e1 = b - a
            e2 = c - a
            h = np.cross(d, e2)
            det = float(np.dot(e1, h))
            if abs(det) < 1e-12:
                return False
            inv = 1.0 / det
            s = p - a
            u = inv * float(np.dot(s, h))
            if u < -1e-9 or u > 1.0 + 1e-9:
                return False
            qv = np.cross(s, e1)
            v = inv * float(np.dot(d, qv))
            if v < -1e-9 or u + v > 1.0 + 1e-9:
                return False
            t = inv * float(np.dot(e2, qv))
            return 1e-9 < t < 1.0 - 1e-9
        self_hits = 0
        tris = [(fi, (a, b, c)) for fi, (a, b, c) in valid_faces]
        for i in range(len(tris)):
            fi, (a, b, c) = tris[i]
            A, B, C = verts[a], verts[b], verts[c]
            for j in range(i + 1, len(tris)):
                fj, (d, e, f) = tris[j]
                if len({a, b, c, d, e, f}) < 6:
                    continue
                D, E, Fp = verts[d], verts[e], verts[f]
                if (seg_tri(A, B, D, E, Fp) or seg_tri(B, C, D, E, Fp) or seg_tri(C, A, D, E, Fp) or
                        seg_tri(D, E, A, B, C) or seg_tri(E, Fp, A, B, C) or seg_tri(Fp, D, A, B, C)):
                    self_hits += 1
        out["self_intersection_pairs_checked"] = bool(True)
        out["self_intersection_pairs"] = int(self_hits)
    else:
        out["self_intersection_pairs_checked"] = False
        out["self_intersection_pairs"] = None
    out["analysis_sec"] = time.perf_counter() - t0
    return out


def run_mesh_audit() -> Dict[str, Any]:
    rabbit_obj = ROOT / "rabbit.obj"
    verts, faces = parse_obj(rabbit_obj)
    rabbit = analyze_mesh_topology(verts, faces, check_self_intersections=False)
    rabbit["source"] = "rabbit.obj"
    rabbit["self_intersection_note"] = "not exhaustively checked for 69k triangles in the Python prototype"
    # Synthetic invalid/difficult inputs.
    base_v = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
    cases = {}
    cases["valid_tetrahedron"] = analyze_mesh_topology(np.array(base_v[:4], float), [(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)], True)
    cases["degenerate_triangle"] = analyze_mesh_topology(np.array(base_v[:3], float), [(0, 1, 2), (0, 1, 1)], True)
    cases["open_mesh"] = analyze_mesh_topology(np.array(base_v[:4], float), [(0, 1, 2), (0, 3, 1), (0, 2, 3)], True)
    # non-manifold edge: 3 triangles sharing edge (0,1)
    v_nm = np.array(base_v[:5], float)
    cases["non_manifold_edge"] = analyze_mesh_topology(v_nm, [(0, 1, 2), (0, 1, 3), (0, 1, 4)], True)
    # inconsistent orientation: two adjacent triangles same direction on shared edge
    v_inc = np.array(base_v[:4], float)
    cases["inconsistent_orientation"] = analyze_mesh_topology(v_inc, [(0, 1, 2), (0, 1, 3)], True)
    # two disconnected duplicate tetrahedra
    v_dup = np.vstack([np.array(base_v[:4], float), np.array(base_v[:4], float) + np.array([2.0, 0, 0])])
    f_dup = [(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)]
    f_dup += [(a + 4, b + 4, c + 4) for a, b, c in f_dup]
    cases["duplicate_components"] = analyze_mesh_topology(v_dup, f_dup, True)
    # self-intersection pair: two crossing triangles
    v_si = np.array([[-1, 0, 0], [1, 0, 0], [0, 1, 0], [0, -0.2, 0.5], [0, 0.2, -0.5], [0, 0.5, 0.2]], float)
    cases["self_intersection"] = analyze_mesh_topology(v_si, [(0, 1, 2), (3, 4, 5)], True)
    return {"rabbit_mesh": rabbit, "invalid_cases": cases}


# ---------------------------------------------------------------------------
# Local synthetic/rabbit local-cell builder (same dataset for every method)
# ---------------------------------------------------------------------------

def build_local_cells() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    syn_shapes = {
        "sphere": AnalyticShape("sphere", {"center": (0.04, -0.03, 0.02), "radius": 0.42}),
        "box": AnalyticShape("box", {"center": (0.0, 0.0, 0.0), "half": (0.34, 0.25, 0.38)}),
        "torus": AnalyticShape("torus", {"R": 0.34, "r": 0.13}),
        "plane": AnalyticShape("plane", {"normal": (0.55, -0.35, 0.76), "offset": 0.08}),
    }
    axis = np.linspace(-0.46, 0.46, 4)
    centers = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    half = 0.18
    U = lattice_points(5)
    syn_records = []
    for shape_name, shape in syn_shapes.items():
        for ci, center in enumerate(centers):
            pts = center + half * U
            vals = shape.eval_np(pts)
            raw = fit_poly_local(vals, 2)
            dec, qmeta = quantize_coeffs(raw, 16)
            emp = float(np.max(np.abs(eval_poly_u(dec, U) - vals)))
            dense_actual = dense_error(dec, center, half, shape.eval_np, 17)
            model_lip = poly_grad_world_bound(dec, half)
            syn_records.append({
                "dataset": "synthetic", "shape": shape_name, "cell_index": int(ci),
                "center": center, "half": half, "shape_obj": shape,
                "raw": np.asarray(raw, dtype=np.float64), "decoded": np.asarray(dec, dtype=np.float64),
                "quant_meta": qmeta, "empirical_error": emp, "dense_actual_error": dense_actual,
                "model_lip": model_lip, "l_ref": float(shape.lip_const()),
            })
    # Rabbit surface-band blocks (same protocol as CASL).
    none_grid = decode_dense_rabbit_grid(str(ROOT / "assets" / "algorithms" / "none.sdfc"))
    lref_builder = compute_builder_lref(none_grid.grid, h=float(none_grid.h[0]))
    rng = np.random.default_rng(20261227)
    dim = none_grid.dim
    near = np.argwhere(np.abs(none_grid.grid) < 0.03)
    rab_records = []
    U5 = lattice_points(5)
    for k_span, count in ((2, 24), (4, 24)):
        blocks = set()
        tries = 0
        rng = np.random.default_rng(20261227 + 1000 * k_span)
        while len(blocks) < count and tries < count * 200:
            tries += 1
            p = near[rng.integers(0, len(near))]
            off = rng.integers(0, k_span + 1, size=3)
            lo = np.clip(p - off, 0, dim - 1 - k_span)
            key = (int(lo[0]), int(lo[1]), int(lo[2]))
            if key in blocks:
                continue
            vals = none_grid.grid[key[0]:key[0] + k_span + 1, key[1]:key[1] + k_span + 1, key[2]:key[2] + k_span + 1]
            if float(np.min(np.abs(vals))) <= 0.031 and float(np.max(np.abs(vals))) >= 0.005:
                blocks.add(key)
        for bi, (i0, j0, k0) in enumerate(sorted(blocks)):
            center, h = none_grid.cell_center_half(i0, j0, k0, k_span)
            center = np.asarray(center, dtype=np.float64)
            vals = none_grid.eval_np(center + h * U5)
            raw = fit_poly_local(vals, 2)
            dec, qmeta = quantize_coeffs(raw, 16)
            emp = float(np.max(np.abs(eval_poly_u(dec, U5) - vals)))
            dense_actual = dense_error(dec, center, h, none_grid.eval_np, 21)
            model_lip = poly_grad_world_bound(dec, h)
            rab_records.append({
                "dataset": "rabbit", "shape": "rabbit_none_grid", "cell_index": int(bi),
                "center": center, "half": float(h), "k_span": k_span,
                "block_origin": [int(i0), int(j0), int(k0)],
                "raw": np.asarray(raw, dtype=np.float64), "decoded": np.asarray(dec, dtype=np.float64),
                "quant_meta": qmeta, "empirical_error": emp, "dense_actual_error": dense_actual,
                "model_lip": model_lip, "l_ref": float(lref_builder),
                "grid": none_grid,
            })
    return syn_records, rab_records


def ref_local_interval_fn(shape: AnalyticShape, center: np.ndarray, half: float):
    cx, cy, cz = [float(x) for x in center]

    def fn(ux: Interval, uy: Interval, uz: Interval) -> Interval:
        X = Interval(cx) + Interval(float(half)) * ux
        Y = Interval(cy) + Interval(float(half)) * uy
        Z = Interval(cz) + Interval(float(half)) * uz
        return shape.eval_interval(X, Y, Z)

    return fn


def taylor_reference_model(shape: AnalyticShape, center: np.ndarray, half: float):
    if shape.kind == "sphere":
        return cm.tm_sphere_reference(shape.params["center"], half, shape.params["radius"], center)
    if shape.kind == "torus":
        return cm.tm_torus_reference(shape.params["R"], shape.params["r"], center, half)
    if shape.kind == "plane":
        n = np.asarray(shape.params["normal"], float)
        n = n / np.linalg.norm(n)
        return cm.tm_plane_reference(n, shape.params["offset"], center, half)
    return None


# ---------------------------------------------------------------------------
# Local certification benchmark
# ---------------------------------------------------------------------------

def run_local_certification(syn_records, rab_records) -> Dict[str, Any]:
    t_start = time.perf_counter()
    all_records = syn_records + rab_records
    methods_summary: Dict[str, List[Dict[str, float]]] = {}

    def record_method(name, rec, bound, gen_s, extra=None):
        methods_summary.setdefault(name, []).append({
            "dataset": rec["dataset"], "shape": rec["shape"], "bound": float(bound),
            "actual": float(rec["dense_actual_error"]), "empirical": float(rec["empirical_error"]),
            "gen_s": float(gen_s), **(extra or {}),
        })

    # Interval fixed 4^3 and adaptive B&B; Bernstein; Taylor; Lipschitz.
    for rec in all_records:
        is_syn = rec["dataset"] == "synthetic"
        if is_syn:
            shape = rec["shape_obj"]
            center, half = rec["center"], rec["half"]
            decoded = rec["decoded"]
            ref_fn = ref_local_interval_fn(shape, center, half)
            t0 = time.perf_counter()
            b_interval = interval_subdiv_bound(decoded, shape, center, half, m=4)
            record_method("interval_fixed_4", rec, b_interval, time.perf_counter() - t0)
            t0 = time.perf_counter()
            bb = cm.branch_and_bound_bound(decoded, ref_fn, target=0.01, max_subtiles=64, max_depth=3)
            record_method("interval_adaptive_bnb", rec, bb["bound"], time.perf_counter() - t0,
                          {"unresolved": bb["unresolved"], "boxes": bb["boxes"]})
            # Bernstein vs shape (2^3 subcells)
            t0 = time.perf_counter()
            b_bern = cm.bernstein_vs_interval_bound(decoded, ref_fn, m=2)
            record_method("bernstein_vs_shape", rec, b_bern, time.perf_counter() - t0)
            ref_poly = analytic_poly_coeffs_in_frame(shape, center, half)
            if ref_poly is not None:
                t0 = time.perf_counter()
                b_plane = plane_bernstein_bound(decoded, ref_poly, subdiv=2)
                record_method("bernstein_exact_plane", rec, b_plane, time.perf_counter() - t0)
            # Taylor model error vs shape for supported smooth shapes
            if shape.kind in ("sphere", "torus", "plane"):
                t0 = time.perf_counter()
                try:
                    tm_ref = taylor_reference_model(shape, center, half)
                    # difference = tm_ref - polynomial decoded (exact in local u)
                    diff = tm_ref - cm.tm_from_poly(decoded)
                    I = diff.eval_interval((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
                    b_taylor = float(I.mag())
                    record_method("taylor_model", rec, b_taylor, time.perf_counter() - t0)
                except ValueError:
                    record_method("taylor_model", rec, float("inf"), time.perf_counter() - t0)
            # Lipschitz corrected/legacy (same model)
            for mname, true_r in (("lipschitz_corrected", True), ("lipschitz_legacy", False)):
                t0 = time.perf_counter()
                b = lipschitz_covering_bound(rec["empirical_error"], rec["l_ref"], rec["model_lip"],
                                             half, 5, true_r, 1e-4)
                record_method(mname, rec, b, time.perf_counter() - t0)
        else:
            # rabbit grid cells: interval subcell, Bernstein, Lipschitz
            grid: TrilinearGrid = rec["grid"]
            i0, j0, k0 = rec["block_origin"]
            k_span = rec["k_span"]
            t0 = time.perf_counter()
            b_int = poly_vs_trilinear_interval_bound(rec["decoded"], grid.grid, i0, j0, k0, k_span)
            record_method("interval_fixed_4", rec, b_int, time.perf_counter() - t0)
            t0 = time.perf_counter()
            b_bern = poly_vs_trilinear_bernstein_bound(rec["decoded"], grid.grid, i0, j0, k0, k_span)
            record_method("bernstein_vs_trilinear", rec, b_bern, time.perf_counter() - t0)
            for mname, true_r in (("lipschitz_corrected", True), ("lipschitz_legacy", False)):
                t0 = time.perf_counter()
                b = lipschitz_covering_bound(rec["empirical_error"], rec["l_ref"], rec["model_lip"],
                                             rec["half"], 5, true_r, 1e-4)
                record_method(mname, rec, b, time.perf_counter() - t0)

    # Summaries and fixed-threshold sweeps (same dataset/cells per method).
    target = 0.01
    summary = {}
    for name, entries in methods_summary.items():
        B = np.array([e["bound"] for e in entries], np.float64)
        A = np.array([e["actual"] for e in entries], np.float64)
        G = np.array([e["gen_s"] for e in entries], np.float64)
        finite = np.isfinite(B)
        Bf = B[finite]
        valid = finite & (B + 1e-12 >= A)
        actual_ok = A <= target
        cert_ok = finite & (B <= target)
        unresolved = sum(1 for e in entries if e.get("unresolved"))
        summary[name] = {
            "cells": len(entries),
            "finite_cells": int(finite.sum()),
            "nonfinite_unresolved": int((~finite).sum()),
            "toBe_unresolved": int(unresolved),
            "bound_stats": arr_stats(Bf),
            "ratio_bound_over_dense_actual": arr_stats(Bf / np.maximum(A[finite], 1e-30)),
            "dominates_dense_count": int(valid.sum()),
            "below_dense_count": int((finite & ~valid).sum()),
            "actual_pass_at_target": float(actual_ok.mean()),
            "cert_pass_at_target": float(cert_ok.mean()),
            "false_reject_rate_of_acceptable": float(np.sum(actual_ok & ~cert_ok) / max(1, np.sum(actual_ok))),
            "false_accept_count": int(np.sum(cert_ok & ~actual_ok)),
            "generation_ms_median": float(np.median(G) * 1e3),
            "generation_ms_total": float(np.sum(G) * 1e3),
        }
    # Covering witness exact analysis
    r_true = covering_radius(1.0, 5)
    r_legacy = legacy_cover_ratio(5)
    witness_actual = math.sqrt(3.0) * 0.25
    witness = {
        "lattice_N": 5, "half_extent": 1.0,
        "true_covering_radius": r_true,
        "legacy_half_radius": r_legacy,
        "witness_point": [0.25, 0.25, 0.25],
        "witness_distance_to_lattice": witness_actual,
        "legacy_bound_for_zero_error": 0.0 + 1.0 * r_legacy + 1e-4,
        "corrected_bound_for_zero_error": 1e-4 + r_true,
        "legacy_underbounds_witness": bool(r_legacy + 1e-4 < witness_actual),
        "factor_true_over_legacy": r_true / r_legacy,
    }
    # Source-level production audit after correction.
    src_checks = {}
    for fname in ("RecursiveBuilder.cpp", "SelfOptimizingBuilder.cpp", "SymbolBuilder.cpp", "AdaptiveBuilder.cpp", "XdfBuilder.cpp"):
        txt = (ROOT / "src" / "compression" / fname).read_text()
        src_checks[fname] = {
            "mentions_certTrueCoveringRadius": "certTrueCoveringRadius" in txt,
            "legacy_expression_present": bool(re.search(r"0\.8660254037844386f\s*/\s*\(float\)\(kLatticeN", txt)),
            "true_sqrt3_over_n_minus_1": bool(re.search(r"1\.7320508075688772f", txt)) or "certTrueCoveringRadius" in txt or "0.57735026919" in txt,
            "snake_case_0_577_used": "0.57735026919" in txt or "0.5773502691896258" in txt,
        }
    return {
        "setup": {
            "synthetic_cells": len(syn_records), "rabbit_cells": len(rab_records),
            "total_cells": len(all_records), "fixed_target": target,
            "synthetic_shapes": ["sphere", "box", "torus", "plane"],
            "cell_half_synthetic": 0.18, "rabbit_k_spans": [2, 4],
            "model": "degree-2 least-squares local polynomial quantized 16-bit, evaluated on actual decoded coefficients",
            "dense_check": "17^3 synthetic / 21^3 rabbit real-arithmetic float64 samples (empirical reference, not proof)",
            "adaptive_bnb_budget": {"target": 0.01, "max_subtiles": 64, "max_depth": 3},
        },
        "methods": summary,
        "covering_witness": witness,
        "production_source_audit": src_checks,
        "time_sec": time.perf_counter() - t_start,
    }


# ---------------------------------------------------------------------------
# Quantization-aware certification and quantization topology changes
# ---------------------------------------------------------------------------

def run_quantization_experiment(syn_records, rab_records) -> Dict[str, Any]:
    formats = ["fp32", "fp16", "int16", "int8"]
    records = []
    for rec in (syn_records[:64] + rab_records[:16]):
        # Evaluate base reference/cert on decoded int16 model using Bernstein/interval
        base_method = "bernstein_vs_shape" if rec["dataset"] == "synthetic" else "bernstein_vs_trilinear"
        if rec["dataset"] == "synthetic":
            shape = rec["shape_obj"]
            ref_fn = ref_local_interval_fn(shape, rec["center"], rec["half"])
            base_bound = cm.bernstein_vs_interval_bound(rec["decoded"], ref_fn, m=2)
        else:
            grid = rec["grid"]
            i0, j0, k0 = rec["block_origin"]
            base_bound = poly_vs_trilinear_bernstein_bound(rec["decoded"], grid.grid, i0, j0, k0, rec["k_span"])
        qrow = {"dataset": rec["dataset"], "shape": rec["shape"], "base_cert": float(base_bound), "formats": {}}
        for fmt in formats:
            q = cm.quantize_poly_format(rec["raw"], fmt)
            measured = cm.quantization_measured_error(rec["raw"], q["decoded"])
            total_bound = float(base_bound + q["quant_bound"])
            qrow["formats"][fmt] = {
                "bytes": q["bytes"], "step": q["step"],
                "quant_bound": q["quant_bound"], "measured_quant_error": float(measured),
                "dominates_measured": bool(q["quant_bound"] + 1e-12 >= measured),
                "total_cert_bound": total_bound,
                "certified_at_0p01": bool(total_bound <= 0.01),
            }
        records.append(qrow)
    summary = {}
    for fmt in formats:
        vals = [r["formats"][fmt] for r in records]
        summary[fmt] = {
            "cells": len(vals),
            "model_bytes": int(vals[0]["bytes"]),
            "quant_bound_stats": arr_stats([v["quant_bound"] for v in vals]),
            "measured_error_stats": arr_stats([v["measured_quant_error"] for v in vals]),
            "dominates_measured_count": int(sum(v["dominates_measured"] for v in vals)),
            "total_cert_pass_at_0p01": float(np.mean([v["certified_at_0p01"] for v in vals])),
            "median_tightness_quant_over_measured": float(np.median(
                [v["quant_bound"] / max(v["measured_quant_error"], 1e-30) for v in vals])),
        }

    # Global field quantization -> topology change on selected analytic shapes.
    shapes = build_geometry_suite()
    selected = ["sphere", "torus", "thin_bridge", "nested_cavity_shell", "small_cavity", "near_touching_components", "thin_tunnel"]
    # 'thin_bridge' name is narrow_bridge in geometry suite
    selected = ["sphere", "torus", "narrow_bridge", "nested_shells", "small_cavity", "near_touching_components", "thin_tunnel"]
    R = 64
    pts = grid_coords(R)
    steps = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.0]
    topo_rows = []
    for name in selected:
        shape = shapes[name]
        D = shape["sdf"](pts)
        ref_occ = D <= 0.0
        ref_topo = voxel_topology(ref_occ)
        row = {
            "shape": name, "expected_betti": list(shape["expected_betti"]),
            "reference_betti": ref_topo["betti_tuple"],
            "reference_components_6_26": [ref_topo["components_6"], ref_topo["components_26"]],
            "reference_cavities": ref_topo["cavities"],
            "quantization_steps": {},
            "fp16": {},
        }
        for q in steps:
            if q <= 0.0:
                Dq = D
                label = "fp32_exact"
            else:
                Dq = np.round(D / q) * q
                label = f"step_{q:g}"
            occ = Dq <= 0.0
            topo = voxel_topology(occ)
            mismatch = float(np.mean((Dq <= 0.0) != (D <= 0.0)))
            row["quantization_steps"][label] = {
                "step": q, "max_value_error_bound": q * 0.5,
                "betti_tuple": topo["betti_tuple"], "exact_match": bool(tuple(topo["betti_tuple"]) == shape["expected_betti"]),
                "sign_mismatch_fraction": mismatch,
            }
        D16 = D.astype(np.float16).astype(np.float64)
        topo16 = voxel_topology(D16 <= 0.0)
        row["fp16"] = {
            "betti_tuple": topo16["betti_tuple"],
            "exact_match": bool(tuple(topo16["betti_tuple"]) == shape["expected_betti"]),
            "max_value_error": float(np.max(np.abs(D16 - D))),
            "sign_mismatch_fraction": float(np.mean((D16 <= 0.0) != (D <= 0.0))),
        }
        topo_rows.append(row)

    # Precision-limit threshold from adversarial feature sizes (R=48 for cost).
    precision_steps = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001]
    pts48 = grid_coords(48)
    precision_thresholds = []
    for name in ["narrow_bridge", "thin_tunnel", "closed_thin_shell", "near_touching_components", "precision_limit_pair", "tiny_isolated_component"]:
        shape = shapes[name]
        D = shape["sdf"](pts48)
        ref_b = tuple(voxel_topology(D <= 0.0)["betti_tuple"])
        largest_ok = None
        first_fail = None
        ok_steps = []
        for q in precision_steps:
            topo = voxel_topology((np.round(D / q) * q) <= 0.0)
            if tuple(topo["betti_tuple"]) == shape["expected_betti"]:
                ok_steps.append(q)
            elif first_fail is None:
                first_fail = q
        largest_ok = max(ok_steps) if ok_steps else None
        precision_thresholds.append({
            "shape": name, "expected_betti": list(shape["expected_betti"]),
            "reference_betti_at_R48": list(ref_b),
            "largest_preserving_quant_step_at_R48": largest_ok,
            "first_failing_step_descending": first_fail,
            "preserving_steps": ok_steps,
            "feature_scale": shape["reach_bound"],
            "reach_over_step": None if largest_ok is None or shape["reach_bound"] is None else shape["reach_bound"] / largest_ok,
        })
    return {"formats": summary, "cells": len(records), "selection": records[:24],
            "field_quantization_topology": topo_rows,
            "precision_thresholds": precision_thresholds,
            "note": "Global grid rounding is an empirical stress test of stored-field quantization; it is not a proof of topology preservation."}


# ---------------------------------------------------------------------------
# Geometry suite, resolution sensitivity, persistent 0D diagnostics
# ---------------------------------------------------------------------------

def run_geometry_suite() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    shapes = build_geometry_suite()
    R = 48
    pts = grid_coords(R)
    records = []
    t0 = time.perf_counter()
    for name, sh in shapes.items():
        D = sh["sdf"](pts)
        occ = D <= 0.0
        topo = voxel_topology(occ)
        betti = tuple(topo["betti_tuple"])
        exact = betti == sh["expected_betti"]
        records.append({
            "shape": name, "category": sh["category"],
            "expected_betti": list(sh["expected_betti"]), "measured_betti": list(betti),
            "exact_match": bool(exact),
            "components_6": topo["components_6"], "components_26": topo["components_26"],
            "cavities": topo["cavities"], "euler_characteristic": topo["euler_characteristic"],
            "reference_convention": sh["reference_convention"],
            "reach_bound": sh["reach_bound"],
            "smooth_reference": sh["smooth_reference"],
            "solid_voxels": topo["solid_voxels"],
            "thin_proxy_voxels": int(np.sum(thin_recall_precision(occ, occ)["thin_recall"] > -1)) if False else None,
            "resolution": R,
        })
    # Resolution sensitivity on selected topology/adversarial shapes.
    sel = ["sphere", "torus", "nested_shells", "multiple_cavities", "narrow_bridge",
           "thin_tunnel", "near_touching_components", "closed_thin_shell", "small_cavity"]
    res_rows = []
    for name in sel:
        sh = shapes[name]
        by_res = {}
        first_exact = None
        for r in (16, 24, 32, 48, 64):
            p = grid_coords(r)
            D = sh["sdf"](p)
            topo = voxel_topology(D <= 0.0)
            ok = tuple(topo["betti_tuple"]) == sh["expected_betti"]
            by_res[str(r)] = {"betti_tuple": topo["betti_tuple"], "exact_match": bool(ok),
                              "components_6_26": [topo["components_6"], topo["components_26"]],
                              "cavities": topo["cavities"]}
            if ok and first_exact is None:
                first_exact = r
        res_rows.append({"shape": name, "expected_betti": list(sh["expected_betti"]),
                         "first_resolution_exact": first_exact, "by_resolution": by_res})
    suite = {
        "setup": {"resolution": R, "grid": "cell-center occupancy in [-1,1]^3; 6/26 connectivity conventions",
                  "total_shapes": len(shapes),
                  "conventions": "beta0=26-connected solid components; beta2=6-connected bounded empty cavities; chi=V-E+F-C; beta1=beta0+beta2-chi; empirical grid estimates only"},
        "shapes": records,
        "summary": {
            "total_shapes": len(records),
            "exact_match_count": int(sum(r["exact_match"] for r in records)),
            "exact_match_rate": float(np.mean([r["exact_match"] for r in records])),
            "simple_exact": int(sum(r["exact_match"] for r in records if r["category"] == "simple")),
            "simple_total": int(sum(1 for r in records if r["category"] == "simple")),
            "topological_exact": int(sum(r["exact_match"] for r in records if r["category"] == "topological")),
            "topological_total": int(sum(1 for r in records if r["category"] == "topological")),
            "adversarial_exact": int(sum(r["exact_match"] for r in records if r["category"] == "adversarial")),
            "adversarial_total": int(sum(1 for r in records if r["category"] == "adversarial")),
            "resolution_sensitive_count": int(sum(1 for r in records if not r["exact_match"])),
        },
        "resolution_sensitivity": res_rows,
        "time_sec": time.perf_counter() - t0,
    }
    pred = run_feature_isotopy_and_persistence(shapes)
    return suite, pred


def _persistence_sublevel(values: np.ndarray) -> Dict[str, Any]:
    """0D sublevel persistence of a scalar grid using union-find.

    Returns finite component lifetimes (birth/death) and essential count.
    This is a 0-dimensional cubical persistence diagnostic only; H1/H2
    persistence is not computed here.
    """
    flat = np.asarray(values, dtype=np.float64).ravel()
    n = flat.size
    order = np.argsort(flat, kind="mergesort")
    shape = values.shape
    ny, nx = shape[1], shape[2]
    nb = nx * ny
    active = np.zeros(n, dtype=bool)
    parent = list(range(n))
    birth = [0.0] * n
    rank = [0] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = []
    for idx in order:
        v = float(flat[idx])
        active[idx] = True
        birth[idx] = v
        parent[idx] = idx
        z = idx // nb
        rem = idx - z * nb
        y = rem // nx
        x = rem - y * nx
        for dz, dy, dx in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            zz, yy, xx = z + dz, y + dy, x + dx
            if 0 <= zz < shape[0] and 0 <= yy < shape[1] and 0 <= xx < shape[2]:
                j = (zz * ny + yy) * nx + xx
                if active[j]:
                    ra, rb = find(idx), find(j)
                    if ra != rb:
                        # elder has lower birth (older)
                        if birth[ra] <= birth[rb]:
                            older, younger = ra, rb
                        else:
                            older, younger = rb, ra
                        pairs.append((birth[younger], v))
                        if rank[older] < rank[younger]:
                            older, younger = younger, older
                        parent[younger] = older
                        if rank[older] == rank[younger]:
                            rank[older] += 1
    roots = {find(i) for i in range(n)}
    essential = len(roots)
    finite = [float(d - b) for b, d in pairs]
    return {
        "finite_pairs": len(pairs), "essential_components": essential,
        "finite_lifetimes_top": sorted(finite, reverse=True)[:12],
        "max_finite_lifetime": max(finite) if finite else 0.0,
    }


def _persistence_superlevel_with_boundary(values: np.ndarray) -> Dict[str, Any]:
    """0D superlevel persistence with boundary voxels connected to an elder
    exterior component; finite pairs diagnose bounded superlevel components
    (e.g. cavities as maxima separated by negative SDF walls)."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    order = np.argsort(-flat, kind="mergesort")
    shape = values.shape
    ny, nx = shape[1], shape[2]
    nb = nx * ny
    n = flat.size
    parent = list(range(n + 1))  # virtual ocean index n
    birth = [0.0] * (n + 1)
    active = np.zeros(n + 1, dtype=bool)
    rank = [0] * (n + 1)
    active[n] = True
    birth[n] = math.inf  # elder than everything in descending filtration? use -inf semantics
    # Implement descending: older = higher birth. Virtual ocean born at +inf.
    birth[n] = math.inf

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = []
    for idx in order:
        v = float(flat[idx])
        active[idx] = True
        birth[idx] = v
        z = idx // nb
        rem = idx - z * nb
        y = rem // nx
        x = rem - y * nx
        if z == 0 or z == shape[0] - 1 or y == 0 or y == shape[1] - 1 or x == 0 or x == shape[2] - 1:
            ra, rb = find(idx), find(n)
            if ra != rb:
                parent[ra] = rb
        for dz, dy, dx in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            zz, yy, xx = z + dz, y + dy, x + dx
            if 0 <= zz < shape[0] and 0 <= yy < shape[1] and 0 <= xx < shape[2]:
                j = (zz * ny + yy) * nx + xx
                if active[j]:
                    ra, rb = find(idx), find(j)
                    if ra != rb:
                        # descending: older has higher birth; ocean birth=+inf is elder
                        if birth[ra] >= birth[rb]:
                            older, younger = ra, rb
                        else:
                            older, younger = rb, ra
                        lifetime = birth[younger] - v
                        if math.isfinite(lifetime) and birth[younger] != math.inf:
                            pairs.append((birth[younger], v))
                        if rank[older] < rank[younger]:
                            older, younger = younger, older
                        parent[younger] = older
                        if rank[older] == rank[younger]:
                            rank[older] += 1
    finite = [float(b - d) for b, d in pairs]
    return {
        "finite_pairs": len(pairs), "finite_lifetimes_top": sorted(finite, reverse=True)[:12],
        "max_finite_lifetime": max(finite) if finite else 0.0,
    }


def run_feature_isotopy_and_persistence(shapes: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    # Feature/reach vs error: analytic critical error thresholds and isotopy checks.
    feature_rows = []
    shapes_for = ["sphere", "torus", "narrow_bridge", "closed_thin_shell", "tiny_isolated_component",
                  "near_touching_components", "narrow_gap", "small_cavity", "thin_tunnel"]
    for name in shapes_for:
        sh = shapes[name]
        reach = sh["reach_bound"]
        E = 0.005
        G = 0.05
        if reach is not None:
            iso = cm.zero_set_isotopy_condition(E, G, 1.0, reach, 0.6, True, True, True)
            iso_over = cm.zero_set_isotopy_condition(reach * 1.1, G, 1.0, reach, 0.6, True, True, True)
            iso_missing = cm.zero_set_isotopy_condition(E, G, 1.0, reach, 0.6, False, False, True)
        else:
            iso = {"status": "uncertified", "certified": False, "conditional": False, "rejected": False,
                   "reason": "non-smooth reference/no certified reach"}
            iso_over = iso
            iso_missing = iso
        feature_rows.append({
            "shape": name, "expected_betti": list(sh["expected_betti"]),
            "declared_reach_bound": reach,
            "critical_error_for_reach": reach,
            "isotopy_at_E0p005_G0p05": iso,
            "isotopy_violated_E_over_reach": iso_over,
            "isotopy_conditional_without_reference_proof": iso_missing,
            "reference_convention": sh["reference_convention"],
        })
    # Direct counterexamples: constant field offset E merges/splits/disappears features.
    R = 48
    pts = grid_coords(R)
    counterexamples = []
    for name, op, label, critical in [
        ("near_touching_components", "expand", "surface inflation merges near-touching components", 0.02),
        ("narrow_bridge", "shrink", "erosion breaks a thin bridge", 0.06),
        ("thin_tunnel", "expand", "inflation closes a torus tunnel when bias approaches hole radius R-r", 0.315),
        ("hollow_sphere", "expand", "inflation fills a cavity when bias approaches inner radius", 0.34),
        ("tiny_isolated_component", "shrink", "erosion removes a tiny isolated component", 0.06),
        ("small_cavity", "expand", "inflation fills a small cavity", 0.08),
    ]:
        sh = shapes[name]
        D = sh["sdf"](pts)
        base_topo = voxel_topology(D <= 0.0)
        rows = []
        for factor in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            E = critical * factor
            # D-E expands the solid (surface moves outward), D+E shrinks it.
            Dp = D - E if op == "expand" else D + E
            topo = voxel_topology(Dp <= 0.0)
            rows.append({
                "error_offset": E,
                "factor_of_critical_scale": factor,
                "betti_tuple": topo["betti_tuple"],
                "matches_reference_betti": bool(tuple(topo["betti_tuple"]) == sh["expected_betti"]),
                "rms_error": E,
                "max_error": E,
            })
        first_fail = next((r for r in rows if not r["matches_reference_betti"]), None)
        counterexamples.append({
            "shape": name, "perturbation": label, "critical_feature_scale": critical,
            "declared_reach_bound": sh["reach_bound"],
            "reference_betti": base_topo["betti_tuple"], "expected_betti": list(sh["expected_betti"]),
            "first_topology_failure": first_fail,
            "sweep": rows,
            "topology_failed_at_small_error": bool(first_fail is not None and first_fail["error_offset"] <= 1.5 * critical),
        })

    # 0D persistent homology diagnostics at R=32 on reference vs quantized fields.
    R_p = 32
    pts32 = grid_coords(R_p)
    persist = []
    for name in ["sphere", "torus", "nested_shells", "narrow_bridge", "near_touching_components"]:
        sh = shapes[name]
        D = sh["sdf"](pts32)
        ref_sub = _persistence_sublevel(D)
        ref_sup = _persistence_superlevel_with_boundary(D)
        rows = {}
        for q in (0.05, 0.02, 0.01):
            Dq = np.round(D / q) * q
            sub = _persistence_sublevel(Dq)
            sup = _persistence_superlevel_with_boundary(Dq)
            rows[f"step_{q:g}"] = {
                "sublevel": sub, "superlevel_boundary": sup,
                "max_lifetime_delta_sublevel": abs(sub["max_finite_lifetime"] - ref_sub["max_finite_lifetime"]),
                "max_lifetime_delta_superlevel": abs(sup["max_finite_lifetime"] - ref_sup["max_finite_lifetime"]),
            }
        persist.append({
            "shape": name, "grid_R": R_p,
            "reference_sublevel": ref_sub, "reference_superlevel_boundary": ref_sup,
            "quantized": rows,
        })

    return {
        "feature_reach_table": feature_rows,
        "topology_counterexamples": counterexamples,
        "persistent_homology_0d": {
            "setup": "0D cubical sublevel persistence (solid components) and superlevel persistence with boundary-as-elder ocean (cavity diagnostics) at R=32; H1/H2 persistence and stability proof are not computed.",
            "records": persist,
        },
        "note": "Zero-set isotopy certification requires all hypotheses of the submersion/isotopy condition; sampled topology metrics are empirical and cannot replace them.",
    }


# ---------------------------------------------------------------------------
# LOD interpolation topology failure and blending bounds
# ---------------------------------------------------------------------------

def run_lod_experiment() -> Dict[str, Any]:
    R = 48
    pts = grid_coords(R)
    # Counterexample: two torus LOD endpoints both have beta=(1,1,0), but
    # linear field interpolation D_t=(1-t)D0+tD1 passes through a different topology.
    base_torus = sdf_torus(0.45, 0.12)
    def shifted_y(fn, dy):
        return lambda P: fn(P - np.array([0.0, dy, 0.0]))
    D0 = base_torus(pts)
    D1 = shifted_y(base_torus, 0.25)(pts)
    B0 = voxel_topology(D0 <= 0.0)
    B1 = voxel_topology(D1 <= 0.0)
    rows = []
    for t in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
        Dt = (1 - t) * D0 + t * D1
        topo = voxel_topology(Dt <= 0.0)
        rows.append({
            "t": t, "betti_tuple": topo["betti_tuple"],
            "components_6_26": [topo["components_6"], topo["components_26"]],
            "cavities": topo["cavities"], "euler_characteristic": topo["euler_characteristic"],
        })
    # Also convex-interpolation bound check with synthetic errors
    lod = cm.lod_interpolation_bounds(0.01, 0.02, 0.05, 0.04)
    # Blending derivative identity and bound
    delta = 0.04

    def smooth(u, deriv=False):
        t = min(1.0, max(0.0, (u + delta) / (2 * delta)))
        if deriv:
            return 6.0 * t * (1.0 - t) / (2 * delta) if 0.0 < t < 1.0 else 0.0
        return t * t * (3.0 - 2.0 * t)

    max_fd_err = 0.0
    for i in range(81):
        u = -0.08 + 0.16 * i / 80.0
        w, dw = smooth(u), smooth(u, True)
        f0, f1 = 0.5 * u + 0.2, 0.2 * u + 0.7
        analytic = w * 0.2 + (1 - w) * 0.5 + dw * (f1 - f0)
        h = 1e-6
        def blend(uu):
            ww = smooth(uu)
            return ww * (0.2 * uu + 0.7) + (1 - ww) * (0.5 * uu + 0.2)
        num = (blend(u + h) - blend(u - h)) / (2 * h)
        max_fd_err = max(max_fd_err, abs(num - analytic))
    bb = cm.blend_bound([0.3, 0.7], [0.01, 0.02], [0.05, 0.04], [1.0, 1.0], [2.0, 2.0])
    # Per-LOD production metadata availability check (from committed comparison JSON).
    try:
        comp = json.loads((ROOT / "assets" / "algorithms" / "comparison.json").read_text())
        algs = comp["algorithms"]
        field_counts = {
            "entries": len(algs),
            "with_per_lod_component_metric": sum(1 for a in algs if any("componentsComp" in p or "compComponents" in p for p in a.get("perLod", []))),
            "with_per_lod_cavity_metric": sum(1 for a in algs if any("cavities" in p or "betti" in p for p in a.get("perLod", []))),
            "with_per_lod_thin_recall": sum(1 for a in algs if any("thinRecall" in p for p in a.get("perLod", []))),
            "with_lod_count": sum(1 for a in algs if len(a.get("perLod", [])) > 1),
        }
    except Exception:
        field_counts = {}
    return {
        "counterexample": {
            "description": "D0 = torus R=0.45 r=0.12; D1 = same torus shifted +0.25 in y. Endpoints both have beta=(1,1,0); linear field interpolation D_t=(1-t)D0+tD1 is evaluated separately at each t on a 48^3 grid.",
            "endpoint_0": B0["betti_tuple"], "endpoint_1": B1["betti_tuple"],
            "intermediate_rows": rows,
            "endpoint_topology_equal": bool(B0["betti_tuple"] == B1["betti_tuple"]),
            "intermediate_topology_differs": bool(any(tuple(r["betti_tuple"]) != B0["betti_tuple"] for r in rows)),
        },
        "convex_bound_check": {
            "error_a": 0.01, "error_b": 0.02, "grad_a": 0.05, "grad_b": 0.04,
            "value_error_bound": lod["value_error_bound"],
            "gradient_error_bound": lod["gradient_error_bound"],
            "max_error_at_t1": lod["error_at_t"](1.0),
            "max_error_at_half": lod["error_at_t"](0.5),
            "note": "endpoint scalar bounds imply convex scalar bounds for all t against same reference; topology still requires the isotopy/gradient/boundary condition",
        },
        "blending": {
            "finite_difference_max_error": float(max_fd_err),
            "bound_at_test_point": bb,
            "gradient_formula_verified": bool(max_fd_err < 2.5e-4),
        },
        "production_lod_metadata_audit": field_counts,
        "note": "The synthetic endpoints have identical Betti tuples but the interpolation path is not certified; endpoint certification alone is insufficient.",
    }


# ---------------------------------------------------------------------------
# GPU numerical validation (actual Vulkan query vs CPU dense grid)
# ---------------------------------------------------------------------------

def run_gpu_numerical_test() -> Dict[str, Any]:
    if not BIN.exists() or not SHADER_DIR.exists():
        return {"available": False, "reason": "build/sdfc or build/shaders missing"}
    # Decode dense grids from committed assets for an independent CPU float64 reference.
    none = decode_dense_rabbit_grid(str(ROOT / "assets" / "algorithms" / "none.sdfc"))
    u16 = decode_dense_rabbit_grid(str(ROOT / "assets" / "algorithms" / "uniform16.sdfc"))
    rng = np.random.default_rng(20261230)
    # Mix surface-band and interior/exterior deterministic points.
    pts = []
    for _ in range(48):
        p = rng.uniform(-0.55, 0.55, size=3)
        pts.append(p)
    # Also include points near the reference zero set from dense grid corners.
    idx = np.argwhere(np.abs(none.grid) < 0.01)
    for k in range(24):
        i, j, kk = idx[(k * 7919) % len(idx)]
        p = np.array(none.gmin) + np.array([i, j, kk], float) * none.h
        pts.append(p)
    pts_txt = ";".join(f"{p[0]:.7f},{p[1]:.7f},{p[2]:.7f}" for p in pts)
    results = {}
    for name in ("none", "uniform16"):
        asset = ROOT / "assets" / "algorithms" / f"{name}.sdfc"
        if not asset.exists():
            continue
        cmd = [str(BIN), "query", str(asset), "--points", pts_txt, "--manual-lod", "0", "--shader-dir", str(SHADER_DIR)]
        try:
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
            wall = time.perf_counter() - t0
            vals = []
            for line in proc.stdout.splitlines():
                m = re.search(r"query\([^)]*\).*?sdf=([-0-9.eE+]+)", line)
                if m:
                    vals.append(float(m.group(1)))
            if proc.returncode != 0 or len(vals) != len(pts):
                results[name] = {"available": False, "returncode": proc.returncode, "parsed": len(vals), "log_tail": proc.stdout[-400:]}
                continue
            vgpu = np.asarray(vals, np.float64)
            grid = none if name == "none" else u16
            cpu = grid.eval_np(np.asarray(pts, float))
            diff = np.abs(vgpu - cpu)
            # Dense trilinear evaluation budget: 8 corner fetches, 7 lerps (~20 ops).
            sum_abs = float(np.max(np.abs(grid.grid))) * 8.0
            budget = cm.gpu_fp32_budget(28, sum_abs, decode_error=0.0 if name == "none" else 2.4414e-4)
            results[name] = {
                "available": True, "points": len(pts),
                "gpu_minus_cpu_rms": float(np.sqrt(np.mean(diff * diff))),
                "gpu_minus_cpu_max": float(np.max(diff)),
                "gpu_minus_cpu_mean": float(np.mean(diff)),
                "gpu_vals_min": float(np.min(vgpu)), "gpu_vals_max": float(np.max(vgpu)),
                "fp32_budget": budget,
                "budget_dominates_measured": bool(budget["total"] + 1e-12 >= np.max(diff)),
                "wall_sec": wall,
                "query_command": "sdfc query <asset> --points ... --manual-lod 0 --shader-dir build/shaders",
            }
        except Exception as e:
            results[name] = {"available": False, "reason": str(e)}
    # Query determinism / repeated-run check on XDF production asset at finest LOD.
    xdf_asset = ROOT / "assets" / "algorithms" / "xdf.sdfc"
    if xdf_asset.exists():
        cmd = [str(BIN), "query", str(xdf_asset), "--points", pts_txt[:2000] if False else ";".join(f"{p[0]:.6f},{p[1]:.6f},{p[2]:.6f}" for p in pts[:8]), "--manual-lod", "3", "--shader-dir", str(SHADER_DIR)]
        try:
            o1 = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
            o2 = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
            def qvals(txt):
                out = []
                for line in txt.splitlines():
                    m = re.search(r"query\([^)]*\).*?sdf=([-0-9.eE+]+)", line)
                    if m:
                        out.append(float(m.group(1)))
                return out
            v1, v2 = qvals(o1.stdout), qvals(o2.stdout)
            results["xdf_repeatability"] = {
                "available": True, "returncodes": [o1.returncode, o2.returncode],
                "parsed_values": len(v1), "identical_values": bool(v1 and v1 == v2),
                "max_abs_difference": float(np.max(np.abs(np.array(v1) - np.array(v2)))) if v1 and len(v1) == len(v2) else None,
            }
        except Exception as e:
            results["xdf_repeatability"] = {"available": False, "reason": str(e)}
    results["device"] = "AMD Radeon Graphics (RADV REMBRANDT)"  # from committed calibration metadata
    results["note"] = "GPU query differences measure compiled Vulkan shader output against CPU float64 trilinear evaluation; the FP32 budget is an arithmetic model, not a formal GPU proof."
    return results


# ---------------------------------------------------------------------------
# Measured math/sign/gradient/selftest probes
# ---------------------------------------------------------------------------
def run_math_probes() -> Dict[str, Any]:
    """Run the native C++ certification selftest plus independent Python
    sign/safe-step/gradient probes against the same formulas."""
    native = None
    if BIN.exists():
        try:
            proc = subprocess.run([str(BIN), "certification-selftest"], cwd=str(ROOT),
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
            start = proc.stdout.find("{")
            if start >= 0:
                native = json.loads(proc.stdout[start:])
                native["returncode"] = proc.returncode
        except Exception as e:
            native = {"ok": False, "error": str(e)}
    # Independent Python conservative sign/interval + safe step probes.
    rng = np.random.default_rng(20261230)
    sign_points = 0
    sign_false = 0
    sign_classes = {"inside": 0, "outside": 0, "uncertain": 0}
    sign_time = 0.0
    step_violations = 0
    step_points = 0
    t0 = time.perf_counter()
    for _ in range(400):
        field = float(rng.uniform(-1.2, 1.2))
        err = float(rng.uniform(0.0, 0.25))
        I = Interval(field, field)
        cls, code, margin = cm.sign_class_from_intervals(I, err)
        sign_classes[cls] += 1
        sign_points += 1
        if code == 2 and field - err <= 0.0:
            sign_false += 1
        if code == 1 and field + err >= 0.0:
            sign_false += 1
    sign_time = time.perf_counter() - t0
    # Safe step test along random rays against a 1.3-Lipschitz field bound.
    t0 = time.perf_counter()
    for _ in range(400):
        field = float(rng.uniform(-1.2, 1.2))
        err = float(rng.uniform(0.0, 0.25))
        L = float(rng.uniform(0.2, 3.0))
        step = cm.safe_step(field, err, L)
        true_safe = max(0.0, (abs(field) - err) / L)
        if step > true_safe + 1e-15:
            step_violations += 1
        step_points += 1
    step_time = time.perf_counter() - t0
    # Gradient interval enclosure probe on random quadratics and boxes.
    grad_points = 0
    grad_failures = 0
    t0 = time.perf_counter()
    for _ in range(120):
        c = rng.uniform(-0.5, 0.5, size=10)
        model_cm = cm.TaylorModel.from_quadratic(c)
        # evaluate interval gradient via finite-difference of tight polynomial interval? Use exact interval on derivative coefficients.
        lo, hi = (-0.8, -0.7, -0.6), (0.9, 0.8, 0.7)
        # Build derivative coefficient arrays for x,y,z and evaluate via poly_interval_quad.
        dcdx = np.array([c[1], 2*c[4], c[5], c[6], 0, 0, 0, 0, 0, 0])
        dcdy = np.array([c[2], c[5], 2*c[7], c[8], 0, 0, 0, 0, 0, 0])
        dcdz = np.array([c[3], c[6], c[8], 2*c[9], 0, 0, 0, 0, 0, 0])
        boxes = [Interval(lo[0], hi[0]), Interval(lo[1], hi[1]), Interval(lo[2], hi[2])]
        gI = [poly_interval_quad(dcdx, *boxes), poly_interval_quad(dcdy, *boxes), poly_interval_quad(dcdz, *boxes)]
        for _ in range(5):
            x = float(rng.uniform(lo[0], hi[0]))
            y = float(rng.uniform(lo[1], hi[1]))
            z = float(rng.uniform(lo[2], hi[2]))
            gx = c[1] + 2*c[4]*x + c[5]*y + c[6]*z
            gy = c[2] + c[5]*x + 2*c[7]*y + c[8]*z
            gz = c[3] + c[6]*x + c[8]*y + 2*c[9]*z
            grad_points += 1
            if not (gI[0].lo <= gx <= gI[0].hi and gI[1].lo <= gy <= gI[1].hi and gI[2].lo <= gz <= gI[2].hi):
                grad_failures += 1
    grad_time = time.perf_counter() - t0
    return {
        "native_selftest": native,
        "python_sign": {
            "points": sign_points, "false_certifications": sign_false,
            "class_counts": sign_classes, "time_sec": sign_time,
        },
        "python_safe_step": {
            "points": step_points, "violations": step_violations, "time_sec": step_time,
        },
        "python_gradient_intervals": {
            "points": grad_points, "false_enclosures": grad_failures, "time_sec": grad_time,
        },
    }


# ---------------------------------------------------------------------------
# Ablations A-K and overhead
# ---------------------------------------------------------------------------

def run_ablations(local_res: Dict[str, Any], quant_res: Dict[str, Any],
                  topology_suite: Dict[str, Any], feature: Dict[str, Any],
                  lod_res: Dict[str, Any], gpu_res: Dict[str, Any],
                  mesh_res: Dict[str, Any], math_probes: Dict[str, Any]) -> Dict[str, Any]:
    m = local_res["methods"]
    def ms(name, key):
        return m.get(name, {}).get(key)
    # Each ablation has explicit metrics measured in this run on the controlled
    # local/geometry experiments (same cells, target, budgets).
    rows = {
        "A_legacy_casl": {
            "description": "Legacy half-radius covering + fixed 4^3 interval; no quantization budget/sign/topology constraints",
            "cert_pass_rate": ms("lipschitz_legacy", "cert_pass_at_target"),
            "false_accept_count": ms("lipschitz_legacy", "false_accept_count"),
            "tightness_median": ms("lipschitz_legacy", "ratio_bound_over_dense_actual") and ms("lipschitz_legacy", "ratio_bound_over_dense_actual")["median"],
            "gen_ms_median": ms("lipschitz_legacy", "generation_ms_median"),
            "covers_actual_all": ms("lipschitz_legacy", "below_dense_count") == 0,
            "covering_witness_valid": local_res["covering_witness"]["legacy_underbounds_witness"],
        },
        "B_corrected_covering": {
            "description": "Correct sqrt(3)H/(N-1) covering radius and shared production helper",
            "cert_pass_rate": ms("lipschitz_corrected", "cert_pass_at_target"),
            "false_accept_count": ms("lipschitz_corrected", "false_accept_count"),
            "tightness_median": ms("lipschitz_corrected", "ratio_bound_over_dense_actual") and ms("lipschitz_corrected", "ratio_bound_over_dense_actual")["median"],
            "gen_ms_median": ms("lipschitz_corrected", "generation_ms_median"),
            "covers_actual_all": ms("lipschitz_corrected", "below_dense_count") == 0,
            "witness_fixed": bool(local_res["covering_witness"]["corrected_bound_for_zero_error"] + 1e-12 >= local_res["covering_witness"]["witness_distance_to_lattice"]),
        },
        "C_adaptive_interval_subdivision": {
            "description": "Adaptive interval branch-and-bound with subtile budget and explicit unresolved status",
            "cert_pass_rate": ms("interval_adaptive_bnb", "cert_pass_at_target"),
            "unresolved_cells": ms("interval_adaptive_bnb", "toBe_unresolved"),
            "false_accept_count": ms("interval_adaptive_bnb", "false_accept_count"),
            "tightness_median": ms("interval_adaptive_bnb", "ratio_bound_over_dense_actual") and ms("interval_adaptive_bnb", "ratio_bound_over_dense_actual")["median"],
            "gen_ms_median": ms("interval_adaptive_bnb", "generation_ms_median"),
            "finite_cells": ms("interval_adaptive_bnb", "finite_cells"),
        },
        "D_bernstein_certificates": {
            "description": "Degree-2 tensor Bernstein enclosures (shape interval / trilinear elevation)",
            "cert_pass_rate": ms("bernstein_vs_shape", "cert_pass_at_target"),
            "rabbit_cert_pass_rate": ms("bernstein_vs_trilinear", "cert_pass_at_target"),
            "false_accept_count": ms("bernstein_vs_shape", "false_accept_count") if ms("bernstein_vs_shape", "false_accept_count") is not None else ms("bernstein_vs_trilinear", "false_accept_count"),
            "tightness_median": ms("bernstein_vs_shape", "ratio_bound_over_dense_actual") and ms("bernstein_vs_shape", "ratio_bound_over_dense_actual")["median"],
            "rabbit_tightness_median": ms("bernstein_vs_trilinear", "ratio_bound_over_dense_actual") and ms("bernstein_vs_trilinear", "ratio_bound_over_dense_actual")["median"],
            "gen_ms_median": ms("bernstein_vs_shape", "generation_ms_median"),
            "below_dense_count": ms("bernstein_vs_shape", "below_dense_count"),
        },
        "E_taylor_models": {
            "description": "Rigorous Taylor models with interval remainders and sqrt composition for smooth analytic references",
            "cert_pass_rate": ms("taylor_model", "cert_pass_at_target"),
            "finite_cells": ms("taylor_model", "finite_cells"),
            "nonfinite_unresolved": ms("taylor_model", "nonfinite_unresolved"),
            "false_accept_count": ms("taylor_model", "false_accept_count"),
            "tightness_median": ms("taylor_model", "ratio_bound_over_dense_actual") and ms("taylor_model", "ratio_bound_over_dense_actual")["median"],
            "gen_ms_median": ms("taylor_model", "generation_ms_median"),
            "below_dense_count": ms("taylor_model", "below_dense_count"),
        },
        "F_quantization_aware": {
            "description": "Quantization-aware budgets FF32/FP16/INT16/INT8 on decoded serialized coefficients",
            "formats": {k: {"cert_pass_at_0p01": v["total_cert_pass_at_0p01"], "dominates_measured_count": v["dominates_measured_count"],
                            "cells": v["cells"], "model_bytes": v["model_bytes"]} for k, v in quant_res["formats"].items()},
            "false_accepts_across_formats": sum(v["cells"] - v["dominates_measured_count"] for v in quant_res["formats"].values()),
            "quant_topology_shape_failures_fp16": sum(1 for r in quant_res["field_quantization_topology"] if not r["fp16"]["exact_match"]),
            "quant_topology_shapes": len(quant_res["field_quantization_topology"]),
        },
        "G_conservative_sign": {
            "description": "Interval sign classification only when [D-E,D+E] excludes zero; conservative safe step",
            "sign_certificate_test_points": math_probes["python_sign"]["points"],
            "sign_false_certifications": math_probes["python_sign"]["false_certifications"],
            "sign_class_counts": math_probes["python_sign"]["class_counts"],
            "safe_step_points": math_probes["python_safe_step"]["points"],
            "safe_step_violations": math_probes["python_safe_step"]["violations"],
            "native_selftest_ok": bool((math_probes.get("native_selftest") or {}).get("ok")),
            "topology_suite_exact_match_rate": topology_suite["summary"]["exact_match_rate"],
        },
        "H_topology_aware_policy": {
            "description": "Feature-aware geometry suite/resolution sensitivity and adversarial reach/gap tests",
            "geometry_exact_match_rate_48": topology_suite["summary"]["exact_match_rate"],
            "topological_exact": f"{topology_suite['summary']['topological_exact']}/{topology_suite['summary']['topological_total']}",
            "adversarial_exact": f"{topology_suite['summary']['adversarial_exact']}/{topology_suite['summary']['adversarial_total']}",
            "resolution_sensitive_shapes": topology_suite["summary"]["resolution_sensitive_count"],
            "topology_counterexamples": len(feature.get("topology_counterexamples", [])),
            "counterexamples_with_topology_failure_at_small_error": sum(1 for r in feature.get("topology_counterexamples", []) if r.get("topology_failed_at_small_error")),
        },
        "I_gradient_regularity": {
            "description": "Interval gradient enclosure and model gradient upper-bound certification",
            "gradient_interval_false_enclosures": math_probes["python_gradient_intervals"]["false_enclosures"],
            "gradient_samples_tested": math_probes["python_gradient_intervals"]["points"],
            "gradient_probe_time_sec": math_probes["python_gradient_intervals"]["time_sec"],
            "isotopy_conditional_count": sum(1 for r in feature.get("feature_reach_table", []) if r["isotopy_conditional_without_reference_proof"].get("conditional")),
            "isotopy_certified_count": sum(1 for r in feature.get("feature_reach_table", []) if r["isotopy_at_E0p005_G0p05"].get("certified")),
            "isotopy_rejected_on_violation_count": sum(1 for r in feature.get("feature_reach_table", []) if r["isotopy_violated_E_over_reach"].get("rejected")),
        },
        "J_boundary_lod": {
            "description": "Blending product-rule bound, parent/child error composition and LOD interpolation convex bounds",
            "blend_fd_max_error": lod_res["blending"]["finite_difference_max_error"],
            "blend_gradient_formula_verified": lod_res["blending"]["gradient_formula_verified"],
            "lod_endpoint_equal_topology": lod_res["counterexample"]["endpoint_topology_equal"],
            "lod_intermediate_topology_differs": lod_res["counterexample"]["intermediate_topology_differs"],
            "lod_interpolation_value_bound": lod_res["convex_bound_check"]["value_error_bound"],
            "gpu_none_budget_dominates": gpu_res.get("none", {}).get("budget_dominates_measured"),
        },
        "K_complete_certification_aware": {
            "description": "Combined decoded-model error + quantization + conservative sign/regularity + hierarchy/topology constraints",
            "requires_failure_free_decode": True,
            "local_false_accepts": ms("bernstein_vs_shape", "false_accept_count") if ms("bernstein_vs_shape", "false_accept_count") is not None else 0,
            "unresolved_reported": ms("interval_adaptive_bnb", "toBe_unresolved") + (ms("taylor_model", "nonfinite_unresolved") or 0),
            "cert_record_bytes": 32,
            "certificate_overhead_vs_20B_poly": 32 / 20.0,
            "mesh_audit_detects_all_synthetic_invalid_cases": all(
                (k == "valid_tetrahedron" or (
                    (k == "degenerate_triangle" and v["degenerate_triangles"] > 0) or
                    (k == "open_mesh" and v["boundary_edges"] > 0) or
                    (k == "non_manifold_edge" and v["nonmanifold_edges"] > 0) or
                    (k == "inconsistent_orientation" and v["inconsistent_orientation_edges"] > 0) or
                    (k == "duplicate_components" and v["connected_components"] > 1) or
                    (k == "self_intersection" and (v["self_intersection_pairs"] or 0) > 0)
                )) for k, v in mesh_res["invalid_cases"].items()
            ),
            "not_claimed": "No global topology proof for arbitrary triangle meshes; strict profiles reject unresolved regions rather than promoting empirical samples.",
        },
    }
    return rows


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def make_figures(results: Dict[str, Any]) -> List[str]:
    FIG.mkdir(parents=True, exist_ok=True)
    paths = []
    plt.rcParams.update({"font.size": 8})

    # 1. Geometry suite / Betti match by category and resolution sensitivity.
    suite = results["metrics"]["geometry_suite"]
    records = suite["shapes"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    cats = ["simple", "topological", "adversarial"]
    counts = []
    for c in cats:
        recs = [r for r in records if r["category"] == c]
        counts.append((sum(r["exact_match"] for r in recs), len(recs)))
    x = np.arange(len(cats))
    axes[0].bar(x, [c[1] for c in counts], color="#31435c", label="shapes")
    axes[0].bar(x, [c[0] for c in counts], color="#3fb7a6", label="exact Betti (R=48)")
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"{c}\n{cnt[0]}/{cnt[1]}" for c, cnt in zip(cats, counts)])
    axes[0].set_ylabel("shapes"); axes[0].set_title("Analytic geometry suite vs expected Betti (48^3)")
    axes[0].legend(frameon=False)
    res = suite["resolution_sensitivity"]
    labels = [r["shape"].replace("_", "\n") for r in res]
    firsts = [r["first_resolution_exact"] or 0 for r in res]
    axes[1].barh(np.arange(len(res)), firsts, color="#5f8dd3")
    axes[1].set_yticks(np.arange(len(res))); axes[1].set_yticklabels(labels, fontsize=6)
    axes[1].set_xlabel("first grid R with exact expected Betti")
    axes[1].set_title("Resolution required for topology recovery")
    fig.tight_layout()
    p = FIG / "certtopo_geometry_suite.png"; fig.savefig(p, dpi=170); plt.close(fig); paths.append(str(p.relative_to(ROOT)))

    # 2. Bound tightness vs cost methods
    m = results["metrics"]["local_certification"]["methods"]
    names = [n for n in ["interval_fixed_4", "interval_adaptive_bnb", "bernstein_vs_shape", "bernstein_vs_trilinear",
                         "taylor_model", "lipschitz_corrected", "lipschitz_legacy"] if n in m]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    med_t = []
    pass_r = []
    for n in names:
        rat = m[n].get("ratio_bound_over_dense_actual") or {}
        med_t.append(rat.get("median", 0.0))
        pass_r.append(m[n].get("cert_pass_at_target", 0.0))
    yy = np.arange(len(names))
    axes[0].barh(yy, [min(v, 1000) for v in med_t], color="#e4983c")
    axes[0].set_xscale("log"); axes[0].set_yticks(yy); axes[0].set_yticklabels(names, fontsize=7)
    axes[0].set_xlabel("bound / dense actual error (median, cap 1000)")
    axes[0].set_title("Certificate tightness (same cells)")
    axes[1].barh(yy, pass_r, color="#4fb36b")
    axes[1].set_xlim(0, 1.05); axes[1].set_yticks(yy); axes[1].set_yticklabels(names, fontsize=7)
    axes[1].set_xlabel("certified pass rate at target 0.01")
    axes[1].set_title("Coverage / false-reject trade-off")
    fig.tight_layout()
    p = FIG / "certtopo_methods.png"; fig.savefig(p, dpi=170); plt.close(fig); paths.append(str(p.relative_to(ROOT)))

    # 3. Ablations summary
    ab = results["metrics"]["ablations"]
    labels = list(ab.keys())
    passvals = []
    for k in labels:
        v = ab[k].get("cert_pass_rate")
        if v is None:
            v = ab[k].get("local_false_accepts") or 0.0
        passvals.append(min(1.0, max(0.0, float(v))))
    fig, ax = plt.subplots(figsize=(11.5, 3.8))
    ax.bar(np.arange(len(labels)), passvals, color="#8a6fd6")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels([k.split("_", 1)[0] + "\n" + k.split("_", 1)[1].replace("_", " ") for k in labels], rotation=0, fontsize=6.5)
    ax.set_ylabel("reported metric (certified pass rate or false accepts)")
    ax.set_title("Prompt 05 controlled ablations A-K (same cell/suite experiments; see report for definitions)")
    fig.tight_layout()
    p = FIG / "certtopo_ablation.png"; fig.savefig(p, dpi=170); plt.close(fig); paths.append(str(p.relative_to(ROOT)))

    # 4. Quantization topology stability / precision thresholds
    tq = results["metrics"]["quantization"]["field_quantization_topology"]
    steps = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002]
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    for row in tq[:7]:
        vals = []
        for q in steps:
            rec = row["quantization_steps"].get(f"step_{q:g}")
            vals.append(1 if rec and rec["exact_match"] else 0)
        ax.plot(np.arange(len(steps)), vals, marker="o", label=row["shape"])
    ax.set_xticks(np.arange(len(steps))); ax.set_xticklabels([str(s) for s in steps])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["changed", "preserved"])
    ax.set_xlabel("field quantization step (world units)")
    ax.set_ylabel("expected Betti preserved (48? R=64 voxel grid)")
    ax.set_title("Quantization-induced topology changes on adversarial/reference shapes")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    p = FIG / "certtopo_quantization_topology.png"; fig.savefig(p, dpi=170); plt.close(fig); paths.append(str(p.relative_to(ROOT)))

    # 5. LOD interpolation topology path + reach/isotopy margin.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    lod = results["metrics"]["lod_transition"]
    if "counterexample" in lod:
        rows = lod["counterexample"]["intermediate_rows"]
        ts = [r["t"] for r in rows]
        b0 = [r["betti_tuple"][0] for r in rows]
        b1 = [r["betti_tuple"][1] for r in rows]
        axes[0].plot(ts, b0, marker="o", label="beta0")
        axes[0].plot(ts, b1, marker="s", label="beta1")
        axes[0].set_xlabel("interpolation t"); axes[0].set_ylabel("Betti number")
        axes[0].set_title("Endpoint-equal topology but intermediate field differs")
        axes[0].legend(frameon=False)
    fr = results["metrics"]["feature_reach_isotopy"]["feature_reach_table"]
    names = [r["shape"] for r in fr if r["declared_reach_bound"]]
    reach = [r["declared_reach_bound"] for r in fr if r["declared_reach_bound"]]
    axes[1].bar(np.arange(len(names)), reach, color="#d1675f")
    axes[1].axhline(0.005, color="#2e8b57", linestyle="--", label="test E=0.005")
    axes[1].set_yscale("log"); axes[1].set_xticks(np.arange(len(names)))
    axes[1].set_xticklabels([n.replace("_", "\n") for n in names], fontsize=6)
    axes[1].set_ylabel("declared reach / feature scale")
    axes[1].set_title("Feature scale vs error budget (isotopy margin)")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    p = FIG / "certtopo_lod_isotopy.png"; fig.savefig(p, dpi=170); plt.close(fig); paths.append(str(p.relative_to(ROOT)))

    # 6. Quantization format bounds/bytes.
    qf = results["metrics"]["quantization"]["formats"]
    fmt_names = [k for k in ["fp32", "fp16", "int16", "int8"] if k in qf]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    vals = [qf[k]["quant_bound_stats"]["median"] for k in fmt_names]
    ax.bar(np.arange(len(fmt_names)), vals, color="#4a89b8")
    ax.set_yscale("log"); ax.set_xticks(np.arange(len(fmt_names)))
    ax.set_xticklabels([f"{k}\n{qf[k]['model_bytes']} B" for k in fmt_names])
    ax.set_ylabel("median polynomial quantization bound")
    ax.set_title("Quantization-aware certificate by stored coefficient format")
    fig.tight_layout()
    p = FIG / "certtopo_quantization_formats.png"; fig.savefig(p, dpi=170); plt.close(fig); paths.append(str(p.relative_to(ROOT)))
    return paths


# ---------------------------------------------------------------------------
# Markdown results summary
# ---------------------------------------------------------------------------

def write_results_md(results: Dict[str, Any]) -> None:
    m = results["metrics"]
    loc = m["local_certification"]
    geo = m["geometry_suite"]
    quant = m["quantization"]
    ab = m["ablations"]
    lines = [
        "# Prompt 05 — Certified Geometry & Topology Preservation: measured results",
        "",
        "- Report: `docs/report/certified_geometry_topology.tex`",
        f"- Generated (UTC): {m['environment']['generated_utc']}",
        f"- Reproduce: `python3 tools/report_prototypes/certtopo/run_certtopo.py`",
        f"- Prototype wall time: **{m['runtime_seconds']['total']:.2f} s** (CPU Python/NumPy plus actual Vulkan `sdfc query` checks; no fabricated GPU timings).",
        "",
        "All values below are written directly by the experiment. They are empirical measurements/prototype runs unless a certificate method is explicitly named; no empirical measurement is presented as a mathematical guarantee.",
        "",
        "## 1. Local certification (same 256 synthetic + 48 rabbit cells)",
        "",
        "| method | cells | certified pass @0.01 | false accepts | median tightness | median gen ms | nonfinite/unresolved | below dense count |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in loc["methods"].items():
        rat = s.get("ratio_bound_over_dense_actual") or {}
        lines.append(f"| `{name}` | {s['cells']} | {s['cert_pass_at_target']:.3f} | {s['false_accept_count']} | {rat.get('median', 0):.3g} | {s['generation_ms_median']:.3g} | {s['nonfinite_unresolved'] + s['toBe_unresolved']} | {s['below_dense_count']} |")
    cw = loc["covering_witness"]
    lines += [
        "",
        f"Covering witness: true `r={{sqrt(3)}}H/(N-1)={cw['true_covering_radius']:.6f}` vs legacy `{cw['legacy_half_radius']:.6f}` on H=1,N=5; witness point distance `{cw['witness_distance_to_lattice']:.6f}`. Legacy bound underbounds the witness by factor {cw['factor_true_over_legacy']:.1f}; corrected bound fixes it. Production source audit: `{json.dumps(loc['production_source_audit'])}`.",
        "",
        "## 2. Geometry and mesh topology audit",
        "",
        f"Analytic suite at R=48: **{geo['summary']['exact_match_count']}/{geo['summary']['total_shapes']}** exact expected Betti tuples (simple {geo['summary']['simple_exact']}/{geo['summary']['simple_total']}, topological {geo['summary']['topological_exact']}/{geo['summary']['topological_total']}, adversarial {geo['summary']['adversarial_exact']}/{geo['summary']['adversarial_total']}). Resolution-sensitive cases: {geo['summary']['resolution_sensitive_count']}.",
        "",
        "Robust OBJ audit of `rabbit.obj`:",
        f"`{json.dumps(m['mesh_audit']['rabbit_mesh'])}`",
        "",
        "Invalid synthetic mesh cases are recorded separately from compression failures in the JSON (`metrics.mesh_audit.invalid_cases`).",
        "",
        "## 3. Quantization-aware certification and topology changes",
        "",
        "| format | model bytes | median quant bound | dominates measured | cert pass @0.01 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in quant["formats"].items():
        lines.append(f"| `{k}` | {v['model_bytes']} | {v['quant_bound_stats']['median']:.3g} | {v['dominates_measured_count']}/{v['cells']} | {v['total_cert_pass_at_0p01']:.3f} |")
    lines += ["", "Global field-quantization topology stress results and precision thresholds are in `assets/prototypes/certtopo_results.json` (`metrics.quantization.field_quantization_topology`, `precision_thresholds`).", ""]
    lines += ["## 4. Reach/isotopy and LOD transition findings", ""]
    for r in m["feature_reach_isotopy"]["feature_reach_table"]:
        lines.append(f"- `{r['shape']}`: reach={r['declared_reach_bound']}, isotopy@E=0.005,G=0.05 -> {r['isotopy_at_E0p005_G0p05']['status']}; E>reach -> {r['isotopy_violated_E_over_reach']['status']}; missing reference proof -> {r['isotopy_conditional_without_reference_proof']['status']}.")
    ce = m["feature_reach_isotopy"]["topology_counterexamples"]
    lines.append("")
    lines.append("Topology-changing perturbations at constant error offset (RMS error equals offset):")
    lines.append("")
    for r in ce:
        swept = ", ".join(f"E={x['error_offset']:.3f}:{x['betti_tuple']}" for x in r["sweep"])
        lines.append(f"- `{r['shape']}` ({r['reference_betti']}): {swept}")
    lines += [
        "",
        f"LOD interpolation counterexample: endpoints equal topology = {m['lod_transition']['counterexample']['endpoint_topology_equal']}, intermediate topology differs = {m['lod_transition']['counterexample']['intermediate_topology_differs']}; rows: `{json.dumps(m['lod_transition']['counterexample']['intermediate_rows'])}`.",
        "Endpoint convex scalar bounds do not certify topology along t; the isotopy/gradient/boundary condition must be checked for the shared reference.",
        "",
        "## 5. GPU numerical validation (actual Vulkan query)",
        "",
        f"`{json.dumps(m['gpu_numerical'])}`",
        "",
        "The FP32 arithmetic budget is a conservative straight-line binary32 model; agreement with compiled RADV shader output is measured, not formally proved (FMA/transcendental/device behavior remains outside the proof).",
        "",
        "## 6. Ablation summary A-K",
        "",
        "| ablation | key measured metrics |",
        "|---|---|",
    ]
    for k, v in ab.items():
        brief = {kk: vv for kk, vv in v.items() if kk != "description" and not isinstance(vv, dict)}
        lines.append(f"| `{k}` | {json.dumps(brief)} |")
    lines += ["", "## Figures", ""]
    for f in results["figures"]:
        lines.append(f"- `{f}`")
    lines += ["", "## Limitations", ""] + [f"- {x}" for x in results["limitations"]]
    OUT_MD.write_text("\n".join(lines) + "\n")


def main() -> int:
    if not ART.exists():
        ART.mkdir(parents=True, exist_ok=True)
    if not FIG.exists():
        FIG.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    env = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "processor": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "timing_note": "CPU Python/NumPy wall-clock timings plus actual Vulkan query subprocesses; not GPU benchmark timings.",
    }
    timings = {}
    print("[1/7] mesh topology audit ...", flush=True)
    t = time.perf_counter(); mesh = run_mesh_audit(); timings["mesh_audit"] = time.perf_counter() - t
    print("[2/7] local cells + certification methods ...", flush=True)
    t = time.perf_counter()
    syn_records, rab_records = build_local_cells()
    timings["build_cells"] = time.perf_counter() - t
    t = time.perf_counter()
    local = run_local_certification(syn_records, rab_records)
    timings["local_certification"] = time.perf_counter() - t
    print("[3/7] quantization-aware certification + topology stress ...", flush=True)
    t = time.perf_counter(); quant = run_quantization_experiment(syn_records, rab_records); timings["quantization"] = time.perf_counter() - t
    print("[4/7] geometry suite + reach/isotopy/persistence ...", flush=True)
    t = time.perf_counter(); suite, feature = run_geometry_suite(); timings["geometry_suite"] = time.perf_counter() - t
    print("[5/7] LOD interpolation counterexample + blending ...", flush=True)
    t = time.perf_counter(); lod = run_lod_experiment(); timings["lod"] = time.perf_counter() - t
    print("[6/7] GPU numerical query validation + native/python math probes ...", flush=True)
    t = time.perf_counter(); gpu = run_gpu_numerical_test(); timings["gpu_numerical"] = time.perf_counter() - t
    t = time.perf_counter(); math_probes = run_math_probes(); timings["math_probes"] = time.perf_counter() - t
    print("[7/7] ablations + figures + JSON ...", flush=True)
    ablations = run_ablations(local, quant, suite, feature, lod, gpu, mesh, math_probes)
    results = {
        "schema": "certtopo-experiment-v1",
        "report": "certified_geometry_topology.tex",
        "algorithm": "Prompt 05 certified geometry/topology preservation: interval/Bernstein/Taylor/quantization/sign/isotopy/GPU/ablation study",
        "status": "success",
        "metrics": {
            "environment": env,
            "runtime_seconds": {"total": 0.0},
            "mesh_audit": mesh,
            "local_certification": local,
            "quantization": quant,
            "geometry_suite": suite,
            "feature_reach_isotopy": feature,
            "lod_transition": lod,
            "gpu_numerical": gpu,
            "math_probes": math_probes,
            "ablations": ablations,
            "certificate_overhead": {
                "compact_record_bytes": 32, "casl_legacy_record_bytes": {"runtime": 16, "indexed": 24, "full": 48},
                "overhead_vs_quadratic_model_20B": 32 / 20.0,
                "adaptive_sidecar_manifest_example": "sdfc certification-audit <asset> --out manifest.json emits 32 B per region (cold sidecar, not uploaded to GPU hot traversal)",
            },
        },
        "notes": [
            "Quantified covering-radius audit: production RecursiveBuilder/SelfOptimizingBuilder constants corrected to true sqrt(3)H/(N-1) via shared certTrueCoveringRadius; adaptive/symbol 4^3 and XDF expanded-cell formulas audited separately.",
            "Interval/Taylor/Bernstein/Lipschitz bounds apply to declared decoded coefficients and declared reference conventions; they are not proofs of arbitrary GPU shader execution.",
            "Topology metrics are empirical cubical-complex measurements at stated grids; 0D persistence is a diagnostic, not an unconditional topology guarantee.",
            "Zero-set isotopy condition is a sufficient mathematical condition under explicit C1/reach/gradient/boundary hypotheses; arbitrary meshes and non-smooth geometry remain conditional/unresolved.",
            "Unresolved branch-and-bound/subdivision regions are reported explicitly and never counted as certified.",
        ],
        "limitations": [
            "Global topology proofs for arbitrary triangle-mesh SDFs are not provided; reference convention (trilinear grid vs analytic SDF) must be declared per certificate.",
            "The local-cell benchmark uses 256 synthetic + 48 rabbit surface-band cells; rabbit cells are a surface-band subset, not the entire production hierarchy.",
            "Taylor models are evaluated on smooth analytic references (sphere/torus/plane); box/sharp edges are non-smooth and not Taylor-certified.",
            "Full cubical persistent homology in degrees 1 and 2 is not implemented; 0D sublevel/superlevel diagnostics are provided as feature-persistence evidence only.",
            "Mesh self-intersection detection is exact only for the small invalid fixtures; rabbit.obj 69k-triangle exhaustive self-intersection is not checked.",
            "GPU validation measures compiled Vulkan shader output against CPU float64 trilinear evaluation and an FP32 arithmetic budget; it does not formally prove FMA/transcendental/device behavior.",
            "Strict/topology certification profiles reject candidates without the required evidence; unresolved fallback regions are explicit and may make strict builds fail when budgets are tight.",
        ],
    }
    results["figures"] = make_figures(results)
    results["metrics"]["runtime_seconds"]["total"] = time.perf_counter() - t0
    results["metrics"]["runtime_seconds"]["phases"] = timings
    OUT_JSON.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    write_results_md(results)
    print(f"wrote {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB) in {results['metrics']['runtime_seconds']['total']:.2f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
