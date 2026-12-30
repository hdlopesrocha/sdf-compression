#!/usr/bin/env python3
"""Full deterministic Mathematical Basis Benchmark Laboratory experiment.

Run from repository root:
    python3 tools/report_prototypes/basis/run_basis.py
    python3 tools/report_prototypes/basis/run_basis.py --quick
"""
from __future__ import annotations

import json
import math
import os
import platform
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common import (
    ASSETS, DOMAIN_HALF, DOMAIN_MAX, DOMAIN_MIN, FIG_DIR, PROTO_RESULTS, ROOT,
    SEED, U_GRID5, QUANT_MODES, build_geometries, build_partition,
    compute_geometry_metrics, json_safe, occupancy_grid, sample_heldout,
    zlib_size,
)
from models import (
    METHOD_ORDER, METHOD_ID_NUM, METHOD_NUM_ID, MODEL_CLASSES, LocalModel,
    method_family,
)
from serialization import (
    Asset, SerializedAssetStats, build_flat_asset, build_hierarchical_asset,
    export_asset, import_asset,
)
from mesh_bvh import TriangleBVH, load_obj_triangles

PRIMARY_MODE = "int16"
FULL_MODES = ("fp32", "int16")
QUANT_SUMMARY_MODES = ("fp16", "int8", "sparse_int16", "sparse_int8")
ROLE_FLAT_METHODS = [m for m in METHOD_ORDER if m != "parent_quadratic"]
ROLE_HIER_METHODS = list(METHOD_ORDER)
TARGET_DEFAULT = 0.0015
SPARSE_REL = 0.01


def _fit_asset(part, field, method: str, role: str, target: float):
    t0 = time.perf_counter()
    if role == "hierarchical":
        a = build_hierarchical_asset(part, field, method, target=target)
    else:
        a = build_flat_asset(part, field, method, target=target)
    return a, time.perf_counter() - t0


def _export_import(a: Asset, mode: str):
    t0 = time.perf_counter()
    blob, stats, qbounds = export_asset(a, mode, sparse_rel=SPARSE_REL)
    te = time.perf_counter() - t0
    t1 = time.perf_counter()
    imp = import_asset(blob)
    ti = time.perf_counter() - t1
    return blob, imp, stats, qbounds, te, ti


def _path_nodes(asset: Asset, leaf_id: int) -> List[int]:
    if asset.role == "flat":
        return [leaf_id]
    path = []
    cur = leaf_id
    while cur >= 0:
        path.append(cur)
        cur = int(asset.parent[cur])
    return list(reversed(path))


def _path_quant_bounds(asset: Asset, qbounds: Dict[int, Tuple[float, float]]):
    vals = []
    grads = []
    for leaf in np.where(asset.is_leaf)[0]:
        v = 0.0
        g = 0.0
        if asset.role == "flat":
            v, g = qbounds.get(int(leaf), (0.0, 0.0))
        else:
            for nid in _path_nodes(asset, int(leaf)):
                qv, qg = qbounds.get(int(nid), (0.0, 0.0))
                v += qv
                g += qg
        vals.append(v)
        grads.append(g)
    if not vals:
        return {"value_bound_max": 0.0, "value_bound_median": 0.0,
                "gradient_bound_world_max": 0.0, "gradient_bound_world_median": 0.0}
    return {
        "value_bound_max": float(np.max(vals)),
        "value_bound_median": float(np.median(vals)),
        "gradient_bound_world_max": float(np.max(grads)),
        "gradient_bound_world_median": float(np.median(grads)),
    }


def _safety_metrics(asset: Asset, partition, field, geometry_metrics: Dict,
                    qbounds: Dict[int, Tuple[float, float]]) -> Dict:
    r_cov_factor = math.sqrt(3.0) * 0.25  # 5^3 lattice nearest-sample radius in local units
    Lref = float(field.lipschitz)
    leaf_bounds = []
    leaf_empirical = []
    leaf_lip = []
    for leaf_id in np.where(asset.is_leaf)[0]:
        leaf = int(leaf_id)
        node = asset.nodes_list[leaf]
        world = node.center[None, :] + node.half * U_GRID5
        # evaluate path models directly so boundary sample points are not re-assigned
        path = _path_nodes(asset, leaf)
        pred = np.zeros(world.shape[0], dtype=np.float64)
        lip_world = 0.0
        for nid in path:
            m = asset.models.get(nid)
            if m is None:
                continue
            nd = asset.nodes_list[nid]
            u = (world - nd.center[None, :]) / max(nd.half, 1e-30)
            if asset.role == "hierarchical":
                pred += m.value(u)
            else:
                pred = m.value(u)
            lip_world += float(m.gradient_bound_world(float(nd.half)))
        ref = field.value(world)
        e_fit = float(np.max(np.abs(pred - ref)))
        r_cov = r_cov_factor * float(node.half)
        bound = e_fit + (Lref + lip_world) * r_cov
        leaf_bounds.append(bound)
        leaf_empirical.append(e_fit)
        leaf_lip.append(lip_world)
    lb = np.asarray(leaf_bounds, dtype=np.float64)
    le = np.asarray(leaf_empirical, dtype=np.float64)
    qagg = _path_quant_bounds(asset, qbounds)
    return {
        "empirical_fit_sample_error_max": float(np.max(le)),
        "empirical_fit_sample_error_median": float(np.median(le)),
        "heldout_sdf_max": float(geometry_metrics.get("sdf_max", float("nan"))),
        "conservative_approx_bound_max": float(np.max(lb)),
        "conservative_approx_bound_median": float(np.median(lb)),
        "conservative_bound_over_heldout_max": float(np.max(lb) / max(geometry_metrics.get("sdf_max", 1e-30), 1e-30)),
        "model_lipschitz_world_max": float(np.max(leaf_lip)),
        "model_lipschitz_world_median": float(np.median(leaf_lip)),
        "reference_lipschitz_bound": Lref,
        "covering_radius_formula": "sqrt(3)/4 * cell_half on the shared 5^3 fit lattice",
        "conservative_scope": "reference field under stated Lipschitz bound; real arithmetic; decoded storage model",
        **qagg,
    }


def _boundary_metrics(asset: Asset, eps_local: float = 1e-4) -> Dict:
    if not np.any(asset.is_leaf):
        return {"pairs": 0}
    pa = []
    pb = []
    normals = []
    tang = [(-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5), (0.5, 0.5), (0.0, 0.0)]
    for leaf_id in np.where(asset.is_leaf)[0]:
        leaf = int(leaf_id)
        node = asset.nodes_list[leaf]
        for axis in range(3):
            a1 = (axis + 1) % 3
            a2 = (axis + 2) % 3
            for sign in (-1.0, 1.0):
                for t1, t2 in tang:
                    u = np.zeros(3, dtype=np.float64)
                    u[axis] = sign
                    u[a1] = t1
                    u[a2] = t2
                    face = node.center + node.half * u
                    n = np.zeros(3, dtype=np.float64)
                    n[axis] = sign
                    p_in = face - n * eps_local * node.half
                    p_out = face + n * eps_local * node.half
                    if np.any(p_out < DOMAIN_MIN - 1e-9) or np.any(p_out > DOMAIN_MAX + 1e-9):
                        continue
                    pa.append(p_in)
                    pb.append(p_out)
                    normals.append(n)
    if not pa:
        return {"pairs": 0}
    pa = np.asarray(pa, dtype=np.float64)
    pb = np.asarray(pb, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    pts = np.concatenate([pa, pb], axis=0)
    vals = asset.evaluate(pts, need_gradient=False, return_leaf=True)
    val_arr, grad_arr, leaf_arr = vals
    n = pa.shape[0]
    leaf_a = leaf_arr[:n]
    leaf_b = leaf_arr[n:]
    mask = leaf_a != leaf_b
    if not np.any(mask):
        return {"pairs": 0}
    idx_a = np.where(mask)[0]
    idx_b = idx_a + n
    _, grads = asset.evaluate(pts, need_gradient=True)
    g_a = grads[idx_a]
    g_b = grads[idx_b]
    vjump = np.abs(val_arr[idx_b] - val_arr[idx_a])
    na = np.linalg.norm(g_a, axis=1)
    nb = np.linalg.norm(g_b, axis=1)
    goodg = (na > 1e-9) & (nb > 1e-9)
    angles = np.full(idx_a.size, 0.0, dtype=np.float64)
    if np.any(goodg):
        c = np.sum(g_a[goodg] * g_b[goodg], axis=1) / (na[goodg] * nb[goodg])
        angles[goodg] = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
    return {
        "adjacent_face_pairs": int(idx_a.size),
        "value_jump_rms": float(np.sqrt(np.mean(vjump * vjump))),
        "value_jump_max": float(np.max(vjump)),
        "value_jump_median": float(np.median(vjump)),
        "normal_jump_mean_deg": float(np.mean(angles)),
        "normal_jump_max_deg": float(np.max(angles)),
        "normal_jump_rms_deg": float(np.sqrt(np.mean(angles * angles))),
    }


def _op_metrics(asset: Asset, held: Dict[str, np.ndarray]) -> Dict:
    pts = held["points"]
    _, _, leaf_ids = asset.evaluate(pts, return_leaf=True)
    N = len(pts)
    # count points per leaf
    counts = np.bincount(leaf_ids[leaf_ids >= 0], minlength=asset.n)
    total_v = total_g = total_vl = total_gl = 0.0
    degree_like = []
    rank_like = []
    radius_like = []
    active_center_sum = 0.0
    active_center_weight = 0
    for leaf_id in np.where(asset.is_leaf)[0]:
        cnt = int(counts[int(leaf_id)])
        if cnt == 0:
            continue
        path = _path_nodes(asset, int(leaf_id))
        for nid in path:
            m = asset.models.get(nid)
            if m is None:
                continue
            oc = m.operation_counts()
            total_v += cnt * float(oc.get("value_ops", 0))
            total_g += cnt * float(oc.get("gradient_ops", 0))
            total_vl += cnt * float(oc.get("value_loads", 0))
            total_gl += cnt * float(oc.get("gradient_loads", 0))
            if hasattr(m, "degree"):
                degree_like.append(int(m.degree))
            if hasattr(m, "r1"):
                rank_like.append(int(max(m.r1, m.r2)))
            if hasattr(m, "rho"):
                radius_like.append(float(m.rho))
    mean = {
        "value_ops_per_query": total_v / max(N, 1),
        "gradient_ops_per_query": total_g / max(N, 1),
        "value_loads_per_query": total_vl / max(N, 1),
        "gradient_loads_per_query": total_gl / max(N, 1),
        "degree_mean": float(np.mean(degree_like)) if degree_like else None,
        "degree_max": int(np.max(degree_like)) if degree_like else None,
        "rank_mean": float(np.mean(rank_like)) if rank_like else None,
        "rank_max": int(np.max(rank_like)) if rank_like else None,
        "rbf_support_radius_mean": float(np.mean(radius_like)) if radius_like else None,
    }
    return mean


def _rbf_active_metrics(asset: Asset, held: Dict[str, np.ndarray]) -> Optional[Dict]:
    if asset.method != "wendland_rbf":
        return None
    pts = held["points"]
    _, _, leaf_ids = asset.evaluate(pts, return_leaf=True)
    totals = []
    for nid in np.unique(leaf_ids):
        if nid < 0:
            continue
        m = asset.models.get(int(nid))
        if m is None:
            continue
        nd = asset.nodes_list[int(nid)]
        sel = pts[leaf_ids == nid]
        u = (sel - nd.center[None, :]) / max(nd.half, 1e-30)
        st = m.active_count_stats(u)
        totals.append((st["mean"], len(sel), st["min"], st["max"]))
    if not totals:
        return None
    n = sum(t[1] for t in totals)
    mean = sum(t[0] * t[1] for t in totals) / max(n, 1)
    return {"mean_active_centres": float(mean),
            "min_active_centres": int(min(t[2] for t in totals)),
            "max_active_centres": int(max(t[3] for t in totals)),
            "template_centres": 9}


def _timing_metrics(asset: Asset, held: Dict[str, np.ndarray], repeats: int = 3,
                    quick: bool = False) -> Dict:
    pts = held["points"][: (500 if quick else 2000)]
    tv = []
    tg = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        asset.evaluate(pts, need_gradient=False)
        tv.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        asset.evaluate(pts, need_gradient=True)
        tg.append(time.perf_counter() - t0)
    mv = float(np.median(tv))
    mg = float(np.median(tg))
    return {
        "timing_points": int(pts.shape[0]),
        "cpu_value_ms": mv * 1e3,
        "cpu_value_us_per_query": mv / pts.shape[0] * 1e6,
        "cpu_gradient_ms": mg * 1e3,
        "cpu_gradient_us_per_query": mg / pts.shape[0] * 1e6,
        "timing_note": "CPU Python/NumPy prototype wall-clock; not GPU timing",
    }


def _progressive_lod_metrics(asset: Asset, field, held: Dict[str, np.ndarray]) -> List[Dict]:
    if asset.role != "hierarchical":
        return []
    pts = held["points"]
    ref = field.value(pts)
    maxd = int(np.max(asset.depth))
    out = []
    for cutoff in range(maxd + 1):
        pred = asset.evaluate(pts, cutoff_depth=cutoff, need_gradient=False)
        err = pred - ref
        active_models = [nid for nid in asset.models if asset.depth[nid] <= cutoff]
        coeff_count = sum(asset.models[n].stored_param_count for n in active_models)
        out.append({
            "cutoff_depth": cutoff,
            "active_model_count": int(len(active_models)),
            "active_coefficient_count": int(coeff_count),
            "sdf_rms": float(np.sqrt(np.mean(err * err))),
            "sdf_max": float(np.max(np.abs(err))),
        })
    return out


def _progressive_coefficient_activation(part, field, method: str, target: float,
                                        held: Dict[str, np.ndarray], quant_mode: str = "int16") -> List[Dict]:
    """Prefix/top-magnitude coefficient activation on a flat rabbit asset."""
    raw = build_flat_asset(part, field, method, target=target)
    pts = held["points"]
    ref = field.value(pts)
    fractions = [0.25, 0.5, 0.75, 1.0]
    out = []
    # baseline full bytes for mode (sparse export is used for active masks)
    for frac in fractions:
        models = {}
        active_total = 0
        for leaf_id, model in raw.models.items():
            p = model.param_arrays()
            flat = np.concatenate([np.asarray(a).reshape(-1) for a in p])
            mags = np.abs(flat)
            order = np.argsort(-mags, kind="mergesort")
            k = max(1, int(math.ceil(frac * flat.size)))
            keep = np.zeros(flat.size, dtype=bool)
            keep[order[:k]] = True
            flat_new = flat.copy()
            flat_new[~keep] = 0.0
            mnew = MODEL_CLASSES[method].from_meta(model.meta_bytes())
            arrays = []
            off = 0
            for sh in mnew.param_shapes():
                cnt = int(np.prod(sh))
                arrays.append(flat_new[off:off + cnt].reshape(sh))
                off += cnt
            mnew.set_param_arrays(arrays)
            models[int(leaf_id)] = mnew
            active_total += int(np.sum(keep & (mags > 0.0)))
        # use sparse_int16 export with near-zero threshold so zeros are omitted by mask
        a = Asset(part.nodes, models, method, "flat", quant_mode="fp64")
        blob, stats, qbounds = export_asset(a, "sparse_int16", sparse_rel=1e-12)
        imp = import_asset(blob)
        pred = imp.evaluate(pts, need_gradient=False)
        err = pred - ref
        out.append({
            "fraction": frac,
            "active_nonzero_coefficients": int(active_total),
            "serialized_bytes": int(stats.total_bytes),
            "nonzero_stored": int(stats.nonzero_count),
            "sdf_rms": float(np.sqrt(np.mean(err * err))),
            "sdf_max": float(np.max(np.abs(err))),
        })
    return out


def _rabbit_exact_reference(field, held: Dict[str, np.ndarray], quick: bool):
    data = field.data
    center = data["orig_center"]
    scale = data["norm_scale"]
    tris = load_obj_triangles(ROOT / "rabbit.obj")
    tris = (tris - center[None, None, :]) * scale
    bvh = TriangleBVH(tris)
    nvol = 128 if quick else 512
    nsurf = 128 if quick else 512
    rng = np.random.default_rng(SEED + 777)
    vol_idx = rng.choice(held["volume_points"].shape[0], size=min(nvol, held["volume_points"].shape[0]), replace=False)
    vol_pts = held["volume_points"][vol_idx]
    surf_idx = np.linspace(0, len(held["surface_pos"]) - 1, num=min(nsurf, len(held["surface_pos"])), dtype=int)
    surf_pts = held["surface_pos"][surf_idx]
    t0 = time.perf_counter()
    d_vol = bvh.closest_distance(vol_pts)
    d_surf = bvh.closest_distance(surf_pts)
    tq = time.perf_counter() - t0
    ref_grid_sign = np.sign(field.value(vol_pts))
    ref_grid_sign[ref_grid_sign == 0.0] = 1.0
    signed_exact = ref_grid_sign * d_vol
    return {
        "bvh_build_and_query_sec": tq,
        "volume_points": vol_pts,
        "surface_points": surf_pts,
        "exact_unsigned_volume": d_vol,
        "signed_exact_volume": signed_exact,
        "exact_unsigned_surface": d_surf,
        "surface_exact_distance_mean": float(np.mean(d_surf)),
        "surface_exact_distance_max": float(np.max(d_surf)),
        "surface_exact_distance_median": float(np.median(d_surf)),
        "volume_reference_grid_error_vs_exact": {
            "rms": float(np.sqrt(np.mean((field.value(vol_pts) - signed_exact) ** 2))),
            "max": float(np.max(np.abs(field.value(vol_pts) - signed_exact))),
        },
        "sign_source": "reference trilinear grid sign; exact magnitude from rabbit.obj BVH closest-triangle distance",
    }


def _plane_error_map(asset: Asset, field, n: int = 64) -> np.ndarray:
    x = np.linspace(DOMAIN_MIN[0], DOMAIN_MAX[0], n)
    y = np.linspace(DOMAIN_MIN[1], DOMAIN_MAX[1], n)
    X, Y = np.meshgrid(x, y, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=-1)
    err = asset.evaluate(P, need_gradient=False) - field.value(P)
    return err.reshape(n, n)


def _fmt_num(v, digits=5):
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, float):
        if not math.isfinite(v):
            return str(v)
        return f"{v:.{digits}g}"
    return str(v)


def run_experiment(quick: bool = False, write_outputs: bool = True,
                   geometry_subset: Optional[List[str]] = None,
                   method_subset: Optional[List[str]] = None) -> Dict:
    t_start = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PROTO_RESULTS.mkdir(parents=True, exist_ok=True)

    geoms_all = build_geometries()
    geom_names = geometry_subset or list(geoms_all.keys())
    flat_methods = [m for m in (method_subset or ROLE_FLAT_METHODS) if m in ROLE_FLAT_METHODS]
    hier_methods = [m for m in (method_subset or ROLE_HIER_METHODS) if m in ROLE_HIER_METHODS]

    leaf_budget = 32 if quick else 128
    max_depth = 3 if quick else 4
    n_vol = 200 if quick else 2000
    n_near = 200 if quick else 2000
    occ_n = 12 if quick else 24
    target = TARGET_DEFAULT

    results: Dict[str, Any] = {
        "report": "docs/report/mathematical_basis_benchmark.tex",
        "algorithm": "Mathematical Basis Benchmark Laboratory: constant/linear/quadratic/parent-quadratic baselines versus Hermite shared/tricubic, Chebyshev, Legendre, Bernstein, compact Wendland RBF and local tensor-train representations",
        "status": "measured_prototype_complete" if not quick else "quick_prototype",
        "description": "Independent CPU/offline mathematical-basis laboratory comparing local SDF approximations under identical geometry, partition, training, held-out validation, quantization, serialization and hierarchical residual protocols; no production codec/shader/format change.",
        "code": "tools/report_prototypes/basis/",
        "results_md": "tools/report_prototypes/basis/RESULTS.md",
        "seed": SEED,
        "quick_mode": bool(quick),
        "protocol": {
            "domain_min": DOMAIN_MIN.tolist(), "domain_max": DOMAIN_MAX.tolist(),
            "leaf_budget": leaf_budget, "max_depth": max_depth,
            "partition_criterion": "model-independent 3^3-probe trilinear interpolation error, priority-queue error-driven subdivision",
            "training_lattice": "shared 5^3 uniform local lattice [-1,1]^3 (125 samples/cell)",
            "heldout_volume_points": n_vol, "heldout_near_points": n_near,
            "occupancy_points": int(occ_n ** 3),
            "fit_target": target,
            "quantization_modes": list(QUANT_MODES),
            "sparse_relative_threshold": SPARSE_REL,
            "primary_quantization_mode": PRIMARY_MODE,
            "timing_scope": "CPU Python/NumPy offline prototype; never a GPU timing claim",
            "exact_mesh_rabbit_subset_points": 128 if quick else 512,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "machine": platform.machine(),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "methods": {
            m: {"family": method_family(m), "description": ""} for m in METHOD_ORDER
        },
        "method_metadata": {
            "constant": {"coefficients": 1, "gradient": "exact zero"},
            "linear": {"coefficients": 4, "gradient": "analytic constant"},
            "quadratic": {"coefficients": 10, "basis": "production monomial total-degree-2"},
            "parent_quadratic": {"coefficients": 10, "basis": "existing parent-predicted additive monomial quadratic residual", "role": "hierarchical"},
            "hermite_shared": {"shared_vertex_data": 4, "per_cell_derived_terms": 64, "basis": "tricubic Hermite reconstructed from shared corner values and gradients"},
            "hermite_tricubic": {"coefficients": 64, "basis": "full tensor-product cubic Hermite least-squares"},
            "chebyshev": {"basis": "total-degree Chebyshev T_i, adaptive degree 1-4, sparse masks", "gradient": "analytic derivative recurrence"},
            "legendre": {"basis": "total-degree Legendre P_i, adaptive degree 1-4, sparse masks", "gradient": "analytic derivative recurrence"},
            "bernstein": {"basis": "tensor-product Bernstein, adaptive degree 1-3", "gradient": "analytic derivative control net"},
            "wendland_rbf": {"basis": "compact Wendland phi_3,1, 9 shared centres + linear polynomial, adaptive support radius", "gradient": "analytic radial gradient"},
            "tensor_train": {"basis": "5^3 local tensor-train SVD, adaptive rank 1-3", "gradient": "analytic factored multilinear derivative"},
        },
        "geometries": {},
        "figures": [],
        "notes": [
            "All timings are CPU Python/NumPy prototype wall-clock measurements; no GPU performance is claimed.",
            "All methods use the same geometry, adaptive partition, 5^3 local training lattice, held-out sets, quantization modes and serialization accounting.",
            "Conservative local bounds use the decoded stored model, the shared 5^3 covering radius and the declared reference-field Lipschitz bound under real-arithmetic assumptions; they are not GPU float32 proofs.",
            "Hierarchical residual fitting on the same polynomial degree adds no expressiveness per leaf for closed quadratic spaces; the measured coefficient/storage comparison reports this directly.",
        ],
        "limitations": [
            "Offline Python/NumPy prototypes only; no production codec, shader or .sdfc format change.",
            "Rabbit main metrics use the committed 128^3 trilinear reference grid and 12,000 RSFC samples; exact triangle-mesh distance is evaluated only on a deterministic held-out BVH subset and uses reference-grid sign.",
            "The synthetic geometries are exact analytic SDFs but axis-aligned/simple parametric shapes; results may differ on complex scanned geometry.",
            "Local fitting uses 125 samples per cell and no production smoothing/quantization-aware refinement or GPU traversal; GPU cost ordering requires later Vulkan implementation and measurement.",
            "The shared partition is error-driven using trilinear interpolation error independent of model family, but is fixed at 127 leaves; cell-budget and resolution trade-offs are not exhaustively swept.",
            "Sparse serialization uses a fixed 1% relative magnitude mask; better entropy coding/dictionaries are not explored.",
            "RBF fitting uses a fixed 9-centre template with adaptive support radius from four candidates rather than freely optimised centres; TT/CP/HT variants are limited to local TT-SVD rank 1-3 on 5^3 samples.",
        ],
    }
    rabbit_exact = None
    rabbit_plane_maps = {}

    for gname in geom_names:
        field = geoms_all[gname]
        tg0 = time.perf_counter()
        part = build_partition(gname, field, leaf_budget=leaf_budget, max_depth=max_depth)
        held = sample_heldout(field, gname, n_volume=n_vol, n_near=n_near)
        if quick:
            # keep surface sample evaluation bounded in quick mode
            maxs = 200
            if len(held["surface_pos"]) > maxs:
                held["surface_pos"] = held["surface_pos"][:maxs]
                held["surface_normal"] = held["surface_normal"][:maxs]
        occ = occupancy_grid(occ_n)
        if gname == "rabbit":
            rabbit_exact = _rabbit_exact_reference(field, held, quick)
        gdata: Dict[str, Any] = {
            "kind": field.kind,
            "reference_lipschitz_bound": float(field.lipschitz),
            "surface_samples": int(len(held["surface_pos"])),
            "heldout_points": int(len(held["points"])),
            "partition": {
                "nodes": len(part.nodes),
                "leaves": len(part.leaves()),
                "depths": sorted(set(int(n.depth) for n in part.nodes)),
                "leaf_depth_counts": {
                    str(d): sum(1 for nid in part.leaves() if part.nodes[nid].depth == d)
                    for d in sorted(set(part.nodes[nid].depth for nid in part.leaves()))
                },
            },
            "flat": {},
            "hierarchical": {},
            "build_seconds": {},
        }
        print(f"[basis] geometry {gname}: {len(part.nodes)} nodes, {len(part.leaves())} leaves", flush=True)

        # ---------------- Flat assets ----------------
        for method in flat_methods:
            raw, fit_s = _fit_asset(part, field, method, "flat", target)
            gdata["build_seconds"].setdefault(method, {})["flat"] = fit_s
            mres: Dict[str, Any] = {}
            mode_assets = {}
            mode_stats = {}
            mode_qbounds = {}
            raw_vals_held = raw.evaluate(held["points"], need_gradient=False)
            for mode in QUANT_MODES:
                blob, imp, stats, qb, te, ti = _export_import(raw, mode)
                mode_assets[mode] = imp
                mode_stats[mode] = stats
                mode_qbounds[mode] = qb
                # quant error vs raw fitted model
                imp_vals = imp.evaluate(held["points"], need_gradient=False)
                q_err = imp_vals - raw_vals_held
                is_full = mode in FULL_MODES
                gm = compute_geometry_metrics(imp, field, held, occ,
                                              include_surface=is_full, include_occ=is_full)
                # always also record heldout-only surface-independent metrics
                entry: Dict[str, Any] = {
                    "geometry": gm,
                    "storage": {
                        "total_bytes": int(stats.total_bytes),
                        "zlib_bytes": int(zlib_size(blob)),
                        "metadata_bytes": int(stats.metadata_bytes),
                        "coefficient_payload_bytes": int(stats.coefficient_payload_bytes),
                        "shared_dictionary_bytes": int(stats.shared_dictionary_bytes),
                        "node_count": int(stats.node_count),
                        "model_count": int(stats.model_count),
                        "coefficient_count": int(stats.coefficient_count),
                        "nonzero_count": int(stats.nonzero_count),
                        "dictionary_scalar_count": int(stats.dictionary_scalar_count),
                        "compression_vs_dense_grid": float(8388608.0 / max(stats.total_bytes, 1)),
                        "raw_fp32_coefficient_bytes": int(4 * stats.coefficient_count),
                        "total_over_raw_fp32_coefficients": float(stats.total_bytes / max(4 * stats.coefficient_count, 1)),
                    },
                    "quantization": {
                        "mode": mode,
                        "value_error_vs_raw_fit_max": float(np.max(np.abs(q_err))),
                        "value_error_vs_raw_fit_rms": float(np.sqrt(np.mean(q_err * q_err))),
                        "conservative_value_error_bound_max": float(
                            _path_quant_bounds(imp, qb)["value_bound_max"]),
                        "conservative_gradient_error_bound_world_max": float(
                            _path_quant_bounds(imp, qb)["gradient_bound_world_max"]),
                    },
                    "export_import_seconds": {"export": te, "import": ti},
                }
                mres[mode] = entry
            # primary mode full safety/boundary/ops/timing
            primary_imp = mode_assets[PRIMARY_MODE]
            primary_stats = mode_stats[PRIMARY_MODE]
            primary_gm = mres[PRIMARY_MODE]["geometry"]
            mres["primary"] = {
                "mode": PRIMARY_MODE,
                "safety": _safety_metrics(primary_imp, part, field, primary_gm, mode_qbounds[PRIMARY_MODE]),
                "boundary": _boundary_metrics(primary_imp),
                "operations": _op_metrics(primary_imp, held),
                "rbf_active": _rbf_active_metrics(primary_imp, held),
                "timing": _timing_metrics(primary_imp, held, quick=quick),
                "storage": mres[PRIMARY_MODE]["storage"],
                "geometry": primary_gm,
                "full_model_details": None,
            }
            # homogeneous model metadata summary (degree/rank distribution)
            from collections import Counter
            degs = Counter()
            ranks = Counter()
            radii = Counter()
            for nid, mod in raw.models.items():
                if hasattr(mod, "degree"):
                    degs[int(mod.degree)] += 1
                if hasattr(mod, "r1"):
                    ranks[(int(mod.r1), int(mod.r2))] += 1
                if hasattr(mod, "radius_index"):
                    radii[int(mod.radius_index)] += 1
            mres["model_distribution"] = {
                "degree_counts": {str(k): v for k, v in sorted(degs.items())},
                "rank_counts": {f"{a}x{b}": v for (a, b), v in sorted(ranks.items())},
                "radius_index_counts": {str(k): v for k, v in sorted(radii.items())},
            }
            # exact rabbit mesh validation on primary + fp32
            if gname == "rabbit" and rabbit_exact is not None:
                ex = {}
                for mode in ("fp32", "int16"):
                    imp = mode_assets[mode]
                    pv = imp.evaluate(rabbit_exact["volume_points"], need_gradient=False)
                    ev = pv - rabbit_exact["signed_exact_volume"]
                    ps = imp.evaluate(rabbit_exact["surface_points"], need_gradient=False)
                    ex[mode] = {
                        "exact_mesh_volume_rms_vs_signed_exact": float(np.sqrt(np.mean(ev * ev))),
                        "exact_mesh_volume_max_vs_signed_exact": float(np.max(np.abs(ev))),
                        "surface_sample_abs_model_value_rms": float(np.sqrt(np.mean(ps * ps))),
                        "surface_sample_abs_model_value_max": float(np.max(np.abs(ps))),
                    }
                mres["rabbit_exact_mesh_validation"] = ex
            # spatial plane errors for selected methods
            if gname == "rabbit" and method in ("quadratic", "chebyshev", "bernstein", "hermite_tricubic", "wendland_rbf", "tensor_train"):
                rabbit_plane_maps[method] = _plane_error_map(primary_imp, field, n=48 if quick else 64)
            gdata["flat"][method] = mres
            print(f"[basis]   flat {method:16s} rms={primary_gm['sdf_rms']:.5g} "
                  f"surf={primary_gm.get('surface_rms', float('nan')):.5g} "
                  f"bytes={primary_stats.total_bytes}", flush=True)

        # ---------------- Hierarchical assets ----------------
        for method in hier_methods:
            raw, fit_s = _fit_asset(part, field, method, "hierarchical", target)
            gdata["build_seconds"].setdefault(method, {})["hierarchical"] = fit_s
            hres: Dict[str, Any] = {}
            # main modes fp32 and int16; plus sparse_int16 summary for storage quantization sensitivity
            hier_modes = ["fp32", "int16", "sparse_int16"]
            for mode in hier_modes:
                blob, imp, stats, qb, te, ti = _export_import(raw, mode)
                gm = compute_geometry_metrics(imp, field, held, occ,
                                              include_surface=True,
                                              include_occ=(mode == PRIMARY_MODE))
                entry = {
                    "geometry": gm,
                    "storage": {
                        "total_bytes": int(stats.total_bytes),
                        "zlib_bytes": int(zlib_size(blob)),
                        "metadata_bytes": int(stats.metadata_bytes),
                        "coefficient_payload_bytes": int(stats.coefficient_payload_bytes),
                        "node_count": int(stats.node_count),
                        "model_count": int(stats.model_count),
                        "coefficient_count": int(stats.coefficient_count),
                        "nonzero_count": int(stats.nonzero_count),
                        "compression_vs_dense_grid": float(8388608.0 / max(stats.total_bytes, 1)),
                    },
                    "quantization": {
                        "conservative_value_error_bound_max": float(_path_quant_bounds(imp, qb)["value_bound_max"]),
                        "conservative_gradient_error_bound_world_max": float(_path_quant_bounds(imp, qb)["gradient_bound_world_max"]),
                    },
                    "export_import_seconds": {"export": te, "import": ti},
                }
                hres[mode] = entry
                if mode == PRIMARY_MODE:
                    hres["primary"] = {
                        "mode": mode,
                        "safety": _safety_metrics(imp, part, field, gm, qb),
                        "boundary": _boundary_metrics(imp),
                        "operations": _op_metrics(imp, held),
                        "rbf_active": _rbf_active_metrics(imp, held),
                        "timing": _timing_metrics(imp, held, quick=quick),
                        "progressive_lod": _progressive_lod_metrics(imp, field, held),
                        "storage": entry["storage"],
                        "geometry": gm,
                    }
                    if gname == "rabbit" and rabbit_exact is not None:
                        pv = imp.evaluate(rabbit_exact["volume_points"], need_gradient=False)
                        ev = pv - rabbit_exact["signed_exact_volume"]
                        hres["primary"]["rabbit_exact_mesh_validation"] = {
                            "exact_mesh_volume_rms_vs_signed_exact": float(np.sqrt(np.mean(ev * ev))),
                            "exact_mesh_volume_max_vs_signed_exact": float(np.max(np.abs(ev))),
                        }
            gdata["hierarchical"][method] = hres
            print(f"[basis]   hier {method:16s} rms={hres['primary']['geometry']['sdf_rms']:.5g} "
                  f"surf={hres['primary']['geometry']['surface_rms']:.5g} "
                  f"bytes={hres['primary']['storage']['total_bytes']}", flush=True)

        # ---------------- Progressive coefficient activation (rabbit) ----------------
        if gname == "rabbit":
            prog = {}
            for method in ("chebyshev", "bernstein", "tensor_train"):
                if method in flat_methods:
                    prog[method] = _progressive_coefficient_activation(part, field, method, target, held, PRIMARY_MODE)
            gdata["progressive_coefficient_activation"] = prog
            gdata["exact_mesh_reference"] = {
                "surface_exact_distance_mean": rabbit_exact["surface_exact_distance_mean"],
                "surface_exact_distance_max": rabbit_exact["surface_exact_distance_max"],
                "surface_exact_distance_median": rabbit_exact["surface_exact_distance_median"],
                "volume_reference_grid_error_vs_exact": rabbit_exact["volume_reference_grid_error_vs_exact"],
                "sign_source": rabbit_exact["sign_source"],
                "bvh_build_and_query_sec": rabbit_exact["bvh_build_and_query_sec"],
            }
        gdata["total_seconds"] = time.perf_counter() - tg0
        results["geometries"][gname] = gdata

    # ---------------- Figures ----------------
    results["runtime_seconds"] = time.perf_counter() - t_start
    if write_outputs:
        figures = _generate_figures(results, rabbit_plane_maps)
        results["figures"] = figures
        _build_summary(results)
        out = PROTO_RESULTS / "basis_results.json"
        out.write_text(json.dumps(json_safe(results), indent=2) + "\n")
        print(f"[basis] wrote {out} ({out.stat().st_size} bytes) in {results['runtime_seconds']:.1f}s", flush=True)
    else:
        _build_summary(results)
    return results


def _build_summary(results: Dict) -> None:
    """Aggregate rankings and headline metrics from measured results."""
    geoms = list(results["geometries"].keys())
    flat_methods = list(results["geometries"][geoms[0]]["flat"].keys()) if geoms else []
    summary: Dict[str, Any] = {"aggregate_flat": {}, "aggregate_hierarchical": {}}
    metrics_geom = ["sdf_rms", "sdf_max", "surface_rms", "surface_max",
                    "normal_mean_deg", "normal_max_deg", "sign_mismatch_rate", "iou"]
    metrics_safe = ["conservative_approx_bound_max", "empirical_fit_sample_error_max",
                    "value_error_vs_raw_fit_max", "conservative_value_error_bound_max"]
    for method in flat_methods:
        agg: Dict[str, Any] = {}
        for key in metrics_geom:
            vals = []
            for g in geoms:
                v = results["geometries"][g]["flat"][method][PRIMARY_MODE]["geometry"].get(key)
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    vals.append(float(v))
            if vals:
                agg[key] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)),
                            "max": float(np.max(vals))}
        # storage / ops / timing from primary mode
        stor = [results["geometries"][g]["flat"][method]["primary"]["storage"] for g in geoms]
        ops = [results["geometries"][g]["flat"][method]["primary"]["operations"] for g in geoms]
        tim = [results["geometries"][g]["flat"][method]["primary"]["timing"] for g in geoms]
        if stor:
            agg["storage"] = {
                "total_bytes_mean": float(np.mean([s["total_bytes"] for s in stor])),
                "total_bytes_sum": int(np.sum([s["total_bytes"] for s in stor])),
                "coefficient_count_mean": float(np.mean([s["coefficient_count"] for s in stor])),
                "nonzero_count_mean": float(np.mean([s["nonzero_count"] for s in stor])),
                "compression_vs_dense_mean": float(np.mean([s["compression_vs_dense_grid"] for s in stor])),
            }
        if ops:
            agg["operations"] = {
                "value_ops_per_query_mean": float(np.mean([o["value_ops_per_query"] for o in ops])),
                "gradient_ops_per_query_mean": float(np.mean([o["gradient_ops_per_query"] for o in ops])),
                "value_loads_per_query_mean": float(np.mean([o["value_loads_per_query"] for o in ops])),
            }
        if tim:
            agg["timing"] = {
                "cpu_value_us_per_query_mean": float(np.mean([t["cpu_value_us_per_query"] for t in tim])),
                "cpu_gradient_us_per_query_mean": float(np.mean([t["cpu_gradient_us_per_query"] for t in tim])),
            }
        # safety aggregate primary
        safe_vals = []
        for g in geoms:
            sv = results["geometries"][g]["flat"][method]["primary"]["safety"].get("conservative_approx_bound_max")
            if isinstance(sv, (int, float)):
                safe_vals.append(float(sv))
        if safe_vals:
            agg["conservative_approx_bound_max_mean"] = float(np.mean(safe_vals))
        summary["aggregate_flat"][method] = agg
    hier_methods = list(results["geometries"][geoms[0]]["hierarchical"].keys()) if geoms else []
    for method in hier_methods:
        agg = {}
        for key in metrics_geom:
            vals = []
            for g in geoms:
                v = results["geometries"][g]["hierarchical"][method][PRIMARY_MODE]["geometry"].get(key)
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    vals.append(float(v))
            if vals:
                agg[key] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
        stor = [results["geometries"][g]["hierarchical"][method]["primary"]["storage"] for g in geoms]
        if stor:
            agg["storage"] = {
                "total_bytes_mean": float(np.mean([s["total_bytes"] for s in stor])),
                "total_bytes_sum": int(np.sum([s["total_bytes"] for s in stor])),
                "coefficient_count_mean": float(np.mean([s["coefficient_count"] for s in stor])),
                "compression_vs_dense_mean": float(np.mean([s["compression_vs_dense_grid"] for s in stor])),
            }
        summary["aggregate_hierarchical"][method] = agg
    # Safety/boundary/quantization/certification aggregates for flat and hierarchical
    for method in flat_methods:
        safe_rows = [results["geometries"][g]["flat"][method]["primary"]["safety"] for g in geoms]
        bound_rows = [results["geometries"][g]["flat"][method]["primary"]["boundary"] for g in geoms]
        ratio_vals = [r["conservative_bound_over_heldout_max"] for r in safe_rows if isinstance(r.get("conservative_bound_over_heldout_max"), (int, float))]
        summary["aggregate_flat"][method]["boundary"] = {
            "value_jump_rms_mean": float(np.mean([r.get("value_jump_rms", 0.0) for r in bound_rows])),
            "normal_jump_mean_deg_mean": float(np.mean([r.get("normal_jump_mean_deg", 0.0) for r in bound_rows])),
        }
        summary["aggregate_flat"][method]["safety"] = {
            "conservative_bound_over_heldout_max_mean": float(np.mean(ratio_vals)) if ratio_vals else None,
            "conservative_approx_bound_mean": float(np.mean([r["conservative_approx_bound_max"] for r in safe_rows])),
            "quantization_value_bound_mean": float(np.mean([r["value_bound_max"] for r in safe_rows])),
        }
    for method in hier_methods:
        safe_rows = [results["geometries"][g]["hierarchical"][method]["primary"]["safety"] for g in geoms]
        summary["aggregate_hierarchical"][method]["safety"] = {
            "conservative_approx_bound_mean": float(np.mean([r["conservative_approx_bound_max"] for r in safe_rows])),
        }
    # rankings (lower is better for error; higher compression vs dense is better)
    def rank_by(metrics_key, source="aggregate_flat", lower=True):
        rows = []
        for m, agg in summary[source].items():
            if metrics_key in agg and isinstance(agg[metrics_key], dict) and "mean" in agg[metrics_key]:
                rows.append((m, agg[metrics_key]["mean"]))
        rows.sort(key=lambda x: x[1], reverse=not lower)
        return rows
    summary["rankings"] = {
        "best_geometric_accuracy_sdf_rms_mean": rank_by("sdf_rms"),
        "best_surface_rms_mean": rank_by("surface_rms"),
        "best_normal_mean_deg_mean": rank_by("normal_mean_deg"),
        "best_compression_vs_dense_mean": [
            (m, agg["storage"]["compression_vs_dense_mean"])
            for m, agg in sorted(summary["aggregate_flat"].items(),
                                 key=lambda kv: kv[1].get("storage", {}).get("compression_vs_dense_mean", -1),
                                 reverse=True)
            if "storage" in agg
        ],
        "best_evaluation_value_ops_mean": [
            (m, agg["operations"]["value_ops_per_query_mean"])
            for m, agg in sorted(summary["aggregate_flat"].items(),
                                 key=lambda kv: kv[1].get("operations", {}).get("value_ops_per_query_mean", 1e30))
            if "operations" in agg
        ],
        "best_cpu_value_time_mean": [
            (m, agg["timing"]["cpu_value_us_per_query_mean"])
            for m, agg in sorted(summary["aggregate_flat"].items(),
                                 key=lambda kv: kv[1].get("timing", {}).get("cpu_value_us_per_query_mean", 1e30))
            if "timing" in agg
        ],
        "best_bound_tightness_ratio": [
            (m, agg["safety"]["conservative_bound_over_heldout_max_mean"])
            for m, agg in sorted(summary["aggregate_flat"].items(),
                                 key=lambda kv: kv[1].get("safety", {}).get("conservative_bound_over_heldout_max_mean", 1e30) or 1e30)
            if "safety" in agg and agg["safety"].get("conservative_bound_over_heldout_max_mean") is not None
        ],
        "best_boundary_value_jump": [
            (m, agg["boundary"]["value_jump_rms_mean"])
            for m, agg in sorted(summary["aggregate_flat"].items(),
                                 key=lambda kv: kv[1].get("boundary", {}).get("value_jump_rms_mean", 1e30))
            if "boundary" in agg
        ],
        "best_hierarchical_sdf_rms": rank_by("sdf_rms", source="aggregate_hierarchical"),
    }
    # Verify conservative and quantization bounds on the primary flat records.
    bviol = 0
    qviol = 0
    for g in geoms:
        for m in flat_methods:
            md = results["geometries"][g]["flat"][m]
            saf = md["primary"]["safety"]
            if saf["conservative_approx_bound_max"] + 1e-9 < saf["heldout_sdf_max"]:
                bviol += 1
            for mode in QUANT_MODES:
                q = md[mode]["quantization"]
                if q["conservative_value_error_bound_max"] + 1e-9 < q["value_error_vs_raw_fit_max"]:
                    qviol += 1
    summary["bound_checks"] = {"conservative_bound_violations_flat": int(bviol),
                               "quantization_bound_violations_flat": int(qviol)}
    results["summary"] = summary
    # Compact headline metrics used by the prototype web index and reports.
    def best_flat(key, lower=True):
        rows = []
        for m, agg in summary["aggregate_flat"].items():
            v = agg.get(key, {}).get("mean")
            if isinstance(v, (int, float)):
                rows.append((m, float(v)))
        rows.sort(key=lambda kv: kv[1], reverse=not lower)
        return rows[0] if rows else (None, None)
    b_sdf = best_flat("sdf_rms")
    b_surf = best_flat("surface_rms")
    b_norm = best_flat("normal_mean_deg")
    # rabbit headline values for key methods
    rab = results["geometries"].get("rabbit", {})
    q_rab = rab.get("flat", {}).get("quadratic", {}).get(PRIMARY_MODE, {})
    c_rab = rab.get("flat", {}).get("chebyshev", {}).get(PRIMARY_MODE, {})
    h_rab = rab.get("hierarchical", {}).get("parent_quadratic", {}).get(PRIMARY_MODE, {})
    metrics = {
        "Geometries evaluated": len(geoms),
        "Representations per geometry": len(flat_methods),
        "Shared partition leaves": int(np.mean([results["geometries"][g]["partition"]["leaves"] for g in geoms])) if geoms else 0,
        "Held-out points per geometry": int(np.mean([results["geometries"][g]["heldout_points"] for g in geoms])) if geoms else 0,
        "Best mean SDF RMS": f"{b_sdf[0]} ({b_sdf[1]:.5g})" if b_sdf[0] else None,
        "Best mean surface RMS": f"{b_surf[0]} ({b_surf[1]:.5g})" if b_surf[0] else None,
        "Best mean normal error (deg)": f"{b_norm[0]} ({b_norm[1]:.3f})" if b_norm[0] else None,
        "Rabbit quadratic SDF RMS / bytes": f"{q_rab.get('geometry',{}).get('sdf_rms',0):.5g} / {q_rab.get('storage',{}).get('total_bytes',0)}" if q_rab else None,
        "Rabbit Chebyshev SDF RMS / bytes": f"{c_rab.get('geometry',{}).get('sdf_rms',0):.5g} / {c_rab.get('storage',{}).get('total_bytes',0)}" if c_rab else None,
        "Rabbit parent-quadratic hierarchical SDF RMS / bytes": f"{h_rab.get('geometry',{}).get('sdf_rms',0):.5g} / {h_rab.get('storage',{}).get('total_bytes',0)}" if h_rab else None,
        "Conservative bound violations (flat)": int(bviol),
        "Quantization bound violations (flat)": int(qviol),
        "Prototype runtime (s)": results.get("runtime_seconds", 0.0),
    }
    results["metrics"] = metrics


def _generate_figures(results: Dict, plane_maps: Dict) -> List[Dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    geoms = list(results["geometries"].keys())
    flat_methods = list(results["geometries"][geoms[0]]["flat"].keys())
    short = {
        "constant": "const", "linear": "linear", "quadratic": "quad",
        "hermite_shared": "hermite32", "hermite_tricubic": "hermite64",
        "chebyshev": "cheb", "legendre": "leg", "bernstein": "bern",
        "wendland_rbf": "wendland", "tensor_train": "TT",
    }
    labels = [short.get(m, m) for m in flat_methods]
    colors = plt.cm.tab20(np.linspace(0, 1, len(flat_methods)))
    figs = []

    def save(fig, name, title, caption):
        path = FIG_DIR / f"basis_{name}.png"
        if name == "spatial_error_maps":
            fig.subplots_adjust(left=0.04, right=0.94, bottom=0.18, top=0.84, wspace=0.28)
        else:
            fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        figs.append({"path": path.relative_to(ROOT).as_posix(), "caption": caption})

    # 1. SDF RMS per geometry (log scale)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(geoms))
    width = 0.8 / max(len(flat_methods), 1)
    for j, m in enumerate(flat_methods):
        vals = [max(results["geometries"][g]["flat"][m][PRIMARY_MODE]["geometry"]["sdf_rms"], 1e-8) for g in geoms]
        ax.bar(x + (j - len(flat_methods) / 2) * width + width / 2, vals, width=width, label=labels[j], color=colors[j])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(geoms, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("held-out SDF RMS (int16, log)")
    ax.set_title("Reconstruction error comparison across geometries")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7, ncol=5)
    save(fig, "error_comparison", "", "Held-out SDF RMS (int16 primary storage) for every representation and geometry.")

    # 2. Surface RMS and normal error (mean across geometries; rabbit separately marked)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, ylabel in [(axes[0], "surface_rms", "surface RMS"), (axes[1], "normal_mean_deg", "mean normal error (deg)")]:
        vals = []
        for m in flat_methods:
            vv = [results["geometries"][g]["flat"][m][PRIMARY_MODE]["geometry"].get(key) for g in geoms]
            vv = [float(v) for v in vv if isinstance(v, (int, float))]
            vals.append(float(np.mean(vv)) if vv else 0.0)
        ypos = np.arange(len(flat_methods))
        ax.barh(ypos, vals, color=colors[:len(flat_methods)])
        ax.set_yticks(ypos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(ylabel + " (mean across geometries)")
        ax.grid(axis="x", alpha=0.25)
        ax.set_title(ylabel)
    save(fig, "surface_normal", "", "Surface RMS and mean normal angular error (int16 primary storage), averaged across geometries.")

    # 3. Storage vs error Pareto (rabbit held-out SDF RMS vs serialized bytes)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, g, title in [(axes[0], "rabbit", "Rabbit Pareto"), (axes[1], geoms[0], f"{geoms[0]} Pareto")] if len(geoms) > 1 else [(axes[0], geoms[0], f"{geoms[0]} Pareto")]:
        if ax is None:
            continue
        for j, m in enumerate(flat_methods):
            st = results["geometries"][g]["flat"][m][PRIMARY_MODE]["storage"]["total_bytes"]
            er = results["geometries"][g]["flat"][m][PRIMARY_MODE]["geometry"]["sdf_rms"]
            ax.scatter(st / 1024.0, er, s=55, color=colors[j])
            ax.annotate(labels[j], (st / 1024.0, er), textcoords="offset points", xytext=(3, 3), fontsize=7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("serialized size (KiB, int16)")
        ax.set_ylabel("held-out SDF RMS")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    save(fig, "memory_accuracy_pareto", "", "Serialized size versus held-out SDF RMS (int16): memory/accuracy Pareto comparison.")

    # 4. Coefficient sparsity and metadata breakdown (mean across geometries)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ypos = np.arange(len(flat_methods))
    coeff_counts = []
    nz_counts = []
    bytes_vals = []
    for m in flat_methods:
        stor = [results["geometries"][g]["flat"][m][PRIMARY_MODE]["storage"] for g in geoms]
        coeff_counts.append(float(np.mean([s["coefficient_count"] for s in stor])))
        nz_counts.append(float(np.mean([s["nonzero_count"] for s in stor])))
        bytes_vals.append(float(np.mean([s["total_bytes"] for s in stor])))
    axes[0].barh(ypos - 0.18, coeff_counts, height=0.36, label="stored coefficients", color="#5b8fd6")
    axes[0].barh(ypos + 0.18, nz_counts, height=0.36, label="non-zero decoded", color="#f08b4a")
    axes[0].set_yticks(ypos); axes[0].set_yticklabels(labels, fontsize=8); axes[0].invert_yaxis()
    axes[0].set_xscale("log")
    axes[0].set_xlabel("mean coefficient count per geometry (log)")
    axes[0].legend(fontsize=7)
    axes[0].set_title("Coefficient count and sparsity")
    axes[1].barh(ypos, np.array(bytes_vals) / 1024.0, color="#58b892")
    axes[1].set_yticks(ypos); axes[1].set_yticklabels(labels, fontsize=8); axes[1].invert_yaxis()
    axes[1].set_xlabel("mean serialized size (KiB, int16)")
    axes[1].set_title("Actual serialized storage")
    save(fig, "sparsity_storage", "", "Coefficient counts, non-zero decoded counts and actual serialized bytes (int16).")

    # 5. Quantization sensitivity (rabbit and mean across geometries)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    modes = list(QUANT_MODES)
    for ax, g, title in [(axes[0], "rabbit", "Rabbit quantization sensitivity"), (axes[1], "MEAN", "Mean across geometries")]:
        for j, m in enumerate(flat_methods):
            vals = []
            for mode in modes:
                if g == "MEAN":
                    arr = [results["geometries"][gg]["flat"][m][mode]["geometry"]["sdf_rms"] for gg in geoms]
                    vv = float(np.mean(arr))
                else:
                    vv = results["geometries"][g]["flat"][m][mode]["geometry"]["sdf_rms"]
                vals.append(max(vv, 1e-8))
            ax.plot(range(len(modes)), vals, marker="o", ms=3, label=labels[j], color=colors[j])
        ax.set_yscale("log")
        ax.set_xticks(range(len(modes)))
        ax.set_xticklabels(modes, rotation=25, ha="right", fontsize=7)
        ax.set_ylabel("held-out SDF RMS (log)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=6, ncol=2)
    save(fig, "quantization_sensitivity", "", "Quantization sensitivity across fp32, fp16, int16, int8 and sparse int16/int8 storage modes.")

    # 6. Hierarchical residual effectiveness
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    common_methods = [m for m in flat_methods if m in results["geometries"][geoms[0]]["hierarchical"]]
    x = np.arange(len(common_methods))
    flat_bytes = [np.mean([results["geometries"][g]["flat"][m][PRIMARY_MODE]["storage"]["total_bytes"] for g in geoms]) / 1024.0 for m in common_methods]
    hier_bytes = [np.mean([results["geometries"][g]["hierarchical"][m][PRIMARY_MODE]["storage"]["total_bytes"] for g in geoms]) / 1024.0 for m in common_methods]
    flat_err = [np.mean([results["geometries"][g]["flat"][m][PRIMARY_MODE]["geometry"]["sdf_rms"] for g in geoms]) for m in common_methods]
    hier_err = [np.mean([results["geometries"][g]["hierarchical"][m][PRIMARY_MODE]["geometry"]["sdf_rms"] for g in geoms]) for m in common_methods]
    w = 0.38
    axes[0].bar(x - w / 2, flat_bytes, w, label="flat leaves", color="#7aa6d8")
    axes[0].bar(x + w / 2, hier_bytes, w, label="hierarchical residual", color="#e37a5f")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x); axes[0].set_xticklabels([short.get(m, m) for m in common_methods], rotation=25, ha="right", fontsize=7)
    axes[0].set_ylabel("mean serialized KiB (log)")
    axes[0].legend(fontsize=7)
    axes[0].set_title("Storage: flat vs hierarchical")
    axes[1].bar(x - w / 2, flat_err, w, label="flat leaves", color="#7aa6d8")
    axes[1].bar(x + w / 2, hier_err, w, label="hierarchical residual", color="#e37a5f")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x); axes[1].set_xticklabels([short.get(m, m) for m in common_methods], rotation=25, ha="right", fontsize=7)
    axes[1].set_ylabel("mean held-out SDF RMS (log)")
    axes[1].set_title("Accuracy: flat vs hierarchical")
    save(fig, "hierarchical_residual", "", "Flat leaf-only versus additive parent-predicted hierarchical residual representations (int16).")

    # 7. Evaluation complexity and CPU timing
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, field, title, log in [
        (axes[0], "value_ops_per_query", "theoretical value ops/query", True),
        (axes[1], "value_loads_per_query", "theoretical coefficient loads/query", True),
        (axes[2], "cpu_value_us_per_query", "CPU value eval us/query", True),
    ]:
        vals = []
        for m in flat_methods:
            if field.startswith("cpu"):
                vv = [results["geometries"][g]["flat"][m]["primary"]["timing"][field] for g in geoms]
            else:
                vv = [results["geometries"][g]["flat"][m]["primary"]["operations"][field] for g in geoms]
            vals.append(float(np.mean(vv)))
        ax.barh(np.arange(len(flat_methods)), vals, color=colors[:len(flat_methods)])
        if log:
            ax.set_xscale("log")
        ax.set_yticks(np.arange(len(flat_methods))); ax.set_yticklabels(labels, fontsize=7); ax.invert_yaxis()
        ax.set_xlabel(title); ax.set_title(title); ax.grid(axis="x", alpha=0.25)
    save(fig, "evaluation_complexity", "", "Theoretical arithmetic operations, coefficient loads and CPU evaluation time (not GPU timing).")

    # 8. Boundary continuity and safety bound comparison maybe combined
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ypos = np.arange(len(flat_methods))
    jump = [np.mean([results["geometries"][g]["flat"][m]["primary"]["boundary"].get("value_jump_rms", 0.0) for g in geoms]) for m in flat_methods]
    bound = [np.mean([results["geometries"][g]["flat"][m]["primary"]["safety"]["conservative_approx_bound_max"] for g in geoms]) for m in flat_methods]
    emp = [np.mean([results["geometries"][g]["flat"][m]["primary"]["safety"]["heldout_sdf_max"] for g in geoms]) for m in flat_methods]
    axes[0].barh(ypos, np.maximum(jump, 1e-12), color="#b07ad8")
    axes[0].set_xscale("log"); axes[0].set_yticks(ypos); axes[0].set_yticklabels(labels, fontsize=7); axes[0].invert_yaxis()
    axes[0].set_xlabel("boundary value-jump RMS (log)"); axes[0].set_title("Adjacent-cell boundary mismatch")
    axes[1].barh(ypos - 0.18, np.maximum(bound, 1e-12), height=0.36, label="conservative local bound", color="#4e9f7a")
    axes[1].barh(ypos + 0.18, np.maximum(emp, 1e-12), height=0.36, label="held-out empirical max", color="#d88a4e")
    axes[1].set_xscale("log"); axes[1].set_yticks(ypos); axes[1].set_yticklabels(labels, fontsize=7); axes[1].invert_yaxis()
    axes[1].set_xlabel("error (log)"); axes[1].set_title("Empirical max vs conservative bound")
    axes[1].legend(fontsize=7)
    save(fig, "safety_boundary", "", "Adjacent-cell value jumps and held-out empirical maxima versus conservative local bounds.")

    # 9. Error distribution across spatial regions (rabbit plane maps)
    if plane_maps:
        methods_show = [m for m in ("quadratic", "chebyshev", "bernstein", "hermite_tricubic", "wendland_rbf", "tensor_train") if m in plane_maps]
        nshow = min(len(methods_show), 6)
        fig, axes = plt.subplots(1, nshow, figsize=(3.2 * nshow, 3.2))
        if nshow == 1:
            axes = [axes]
        vmax = max(float(np.max(np.abs(plane_maps[m]))) for m in methods_show[:nshow])
        for ax, m in zip(axes, methods_show[:nshow]):
            im = ax.imshow(plane_maps[m].T, origin="lower", extent=[DOMAIN_MIN[0], DOMAIN_MAX[0], DOMAIN_MIN[1], DOMAIN_MAX[1]],
                           cmap="coolwarm", vmin=-vmax, vmax=vmax)
            ax.set_title(short.get(m, m), fontsize=8)
            ax.set_xlabel("x"); ax.set_ylabel("y")
            ax.set_aspect("equal")
        fig.colorbar(im, ax=axes, shrink=0.8, label="signed field error on z=0 slice")
        save(fig, "spatial_error_maps", "", "Spatial error distribution on the rabbit z=0 slice across representative representations (int16).")

    # 10. Progressive coefficient activation / LOD figure
    if "rabbit" in results["geometries"] and results["geometries"]["rabbit"].get("progressive_coefficient_activation"):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for m, entries in results["geometries"]["rabbit"]["progressive_coefficient_activation"].items():
            fr = [e["fraction"] for e in entries]
            er = [max(e["sdf_rms"], 1e-10) for e in entries]
            ax.plot(fr, er, marker="o", label=short.get(m, m))
        ax.set_yscale("log")
        ax.set_xlabel("active coefficient/rank fraction (sorted by magnitude)")
        ax.set_ylabel("rabbit held-out SDF RMS (log)")
        ax.set_title("Progressive coefficient activation")
        ax.grid(alpha=0.25)
        ax.legend()
        save(fig, "progressive_activation", "", "Progressive coefficient/rank activation error versus active fraction on the rabbit.")

    return figs


if __name__ == "__main__":
    run_experiment()
