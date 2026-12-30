#!/usr/bin/env python3
"""Validation metrics, topology probes, statistics, LOD progression and
serialization checks for multi-resolution SDF prototype models.
"""
from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import geometry_analysis as ga
import multiresolution_optimizer as mo
import anisotropic_cells as ac
import multiscale_basis as mb

TOPO_R = 18
THIN_THRESHOLD = 0.05
_REF_TOPO_CACHE: Dict[str, Dict[str, Any]] = {}


def eval_model(model, P, gradient: bool = False, max_depth: Optional[int] = None,
               stats: bool = False):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    if isinstance(model, ac.TreeModel):
        if gradient:
            return model.eval(P, gradient=True, max_depth=max_depth, stats=stats)
        return model.eval(P, gradient=False, max_depth=max_depth, stats=stats)
    return model.eval(P, gradient=gradient, stats=stats, max_depth=max_depth)


def field_value(model, P) -> np.ndarray:
    out = eval_model(model, P, gradient=False)
    if isinstance(out, tuple):
        return out[0]
    return out


def field_grad(model, P) -> np.ndarray:
    if getattr(model, "analytic_gradient", True):
        out = eval_model(model, P, gradient=True)
        if isinstance(out, tuple):
            return out[1]
        return out
    eps = 2e-3
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    g = np.zeros_like(P)
    for j in range(3):
        d = np.zeros(3); d[j] = eps
        g[:, j] = (field_value(model, P + d[None, :]) - field_value(model, P - d[None, :])) / (2 * eps)
    return g


def _components(occ: np.ndarray, connectivity: int = 6) -> Tuple[int, List[int], np.ndarray]:
    dims = occ.shape
    labels = np.full(dims, -1, dtype=np.int32)
    comps = 0
    sizes = []
    nbrs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                if occ[i, j, k] and labels[i, j, k] < 0:
                    q = deque([(i, j, k)])
                    labels[i, j, k] = comps
                    size = 0
                    while q:
                        x, y, z = q.popleft(); size += 1
                        for dx, dy, dz in nbrs:
                            nx, ny, nz = x + dx, y + dy, z + dz
                            if 0 <= nx < dims[0] and 0 <= ny < dims[1] and 0 <= nz < dims[2]:
                                if occ[nx, ny, nz] and labels[nx, ny, nz] < 0:
                                    labels[nx, ny, nz] = comps
                                    q.append((nx, ny, nz))
                    sizes.append(size)
                    comps += 1
    return comps, sizes, labels


def _cavities(outside_occ: np.ndarray, labels: np.ndarray, ncomps: int) -> int:
    dims = outside_occ.shape
    touches = [False] * ncomps
    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                if outside_occ[i, j, k]:
                    lab = int(labels[i, j, k])
                    if i in (0, dims[0] - 1) or j in (0, dims[1] - 1) or k in (0, dims[2] - 1):
                        if lab >= 0 and lab < ncomps:
                            touches[lab] = True
    return int(sum(1 for t in touches if not t))


def _ref_topology(shape: ga.Shape) -> Dict[str, Any]:
    if shape.name in _REF_TOPO_CACHE:
        return _REF_TOPO_CACHE[shape.name]
    R = TOPO_R
    axes = np.linspace(-ga.MODEL_HALF, ga.MODEL_HALF, R)
    X, Y, Z = np.meshgrid(axes, axes, axes, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    V = shape.value(P).reshape(R, R, R)
    occ = V < 0.0
    ncomp, sizes, labels = _components(occ)
    out = ~occ
    nout, outsizes, outlabels = _components(out)
    cav = _cavities(out, outlabels, nout)
    cache = {"P": P, "shape": (R, R, R), "V": V, "occ": occ, "components": int(ncomp),
             "cavities": int(cav), "thin_mask": np.abs(V) < THIN_THRESHOLD}
    _REF_TOPO_CACHE[shape.name] = cache
    return cache


def topology_metrics(model, shape: ga.Shape) -> Dict[str, Any]:
    ref = _ref_topology(shape)
    pred_v = field_value(model, ref["P"]).reshape(ref["shape"])
    if not np.all(np.isfinite(pred_v)):
        return {"valid": False, "occupancy_iou": 0.0, "sign_mismatch_rate_grid": 1.0,
                "reference_components": ref["components"], "predicted_components": -1,
                "topology_components_exact": False, "cavities_reference": ref["cavities"],
                "cavities_predicted": -1, "thin_feature_recall": 0.0}
    pred_occ = pred_v < 0.0
    ref_occ = ref["occ"]
    inter = int(np.sum(ref_occ & pred_occ)); union = int(np.sum(ref_occ | pred_occ))
    iou = float(inter / max(union, 1))
    mismatch = float(np.mean(ref_occ != pred_occ))
    ncomp, sizes, labels = _components(pred_occ)
    out = ~pred_occ
    nout, outsizes, outlabels = _components(out)
    cav = _cavities(out, outlabels, nout)
    thin = ref["thin_mask"]
    thin_recall = float(np.mean((pred_occ == ref_occ)[thin])) if np.any(thin) else 1.0
    return {
        "valid": True,
        "grid_resolution": TOPO_R,
        "occupancy_iou": iou,
        "sign_mismatch_rate_grid": mismatch,
        "reference_components": int(ref["components"]),
        "predicted_components": int(ncomp),
        "topology_components_exact": bool(int(ncomp) == int(ref["components"])),
        "cavities_reference": int(ref["cavities"]),
        "cavities_predicted": int(cav),
        "thin_feature_recall": thin_recall,
        "thin_threshold": THIN_THRESHOLD,
    }


def model_byte_breakdown(model, bytes_total: int) -> Dict[str, Any]:
    if isinstance(model, ac.TreeModel):
        base_section = 2 + len(ac.pack_base_primitives(model.base_primitives)) if model.base_primitives else 0
        dict_bytes = sum(1 + 2 * len(a) for a in model.dictionary)
        node_desc = 0
        coeff_bytes = 0
        for nd in model.nodes:
            node_desc += ac.NODE_RECORD_SIZE + (48 if nd.rotation is not None else 0)
            if nd.coeffs is not None:
                if nd.is_leaf and nd.dict_id >= 0:
                    coeff_bytes += 2
                elif nd.mask:
                    coeff_bytes += 4 + nd.stored_nonzero * (1 if nd.quant == "int8" else 2)
                else:
                    coeff_bytes += len(nd.coeffs) * (1 if nd.quant == "int8" else 2)
        meta = max(0, bytes_total - base_section - dict_bytes - node_desc - coeff_bytes)
        counts = model.node_counts()
        return {
            "bytes_total": int(bytes_total),
            "bytes_base_representation": int(base_section),
            "bytes_structural_definition": int(dict_bytes + node_desc),
            "bytes_residual_coefficients": int(coeff_bytes),
            "bytes_dictionary": int(dict_bytes),
            "bytes_metadata": int(meta),
            "coefficients": int(counts["coefficients"]),
            "nonzero_coefficients": int(counts["nonzero_coefficients"]),
            "dictionary_entries": int(counts["dictionary_entries"]),
            "nodes": int(counts["nodes"]),
            "leaves": int(counts["leaves"]),
            "max_depth": int(counts["max_depth"]),
        }
    coeffs = int(getattr(model, "coeff_count", 0))
    nonzero = int(getattr(model, "nonzero_count", coeffs))
    meta = 32 if hasattr(model, "bytes") else 0
    coeff_bytes = max(0, int(bytes_total) - meta)
    return {
        "bytes_total": int(bytes_total),
        "bytes_base_representation": int(bytes_total),
        "bytes_structural_definition": int(meta),
        "bytes_residual_coefficients": int(coeff_bytes),
        "bytes_dictionary": 0,
        "bytes_metadata": int(meta),
        "coefficients": coeffs,
        "nonzero_coefficients": nonzero,
        "dictionary_entries": 0,
        "nodes": 1,
        "leaves": 1,
        "max_depth": 0,
    }


def _stats(model, P):
    try:
        if isinstance(model, ac.TreeModel):
            _, st = model.eval(P, gradient=False, stats=True)
        else:
            out = model.eval(P, stats=True)
            st = out[1] if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict) else {}
    except Exception:
        st = {}
    return {
        "nodes_visited": float(st.get("nodes_visited", 1.0)),
        "traversal_depth": float(st.get("traversal_depth", 1.0)),
        "residual_evals": float(st.get("residual_evals", 1.0)),
        "coeff_accesses": float(st.get("coeff_accesses", 0.0)),
        "page_touches": float(st.get("page_touches", 1.0)),
        "fallback_frequency": float(st.get("fallbacks", 0.0)),
    }


def evaluate_model(model, data: Dict[str, Any], shape: ga.Shape, bytes_override: Optional[int] = None,
                   include_topology: bool = True, timing_repeats: int = 2,
                   include_stats: bool = True, label: str = "") -> Dict[str, Any]:
    P = data["field_test_P"]; V = data["field_test_V"]
    S = data["surface_test"]; SN = data["normals_test"]
    t0 = time.perf_counter()
    pred = field_value(model, P)
    if not np.all(np.isfinite(pred)):
        return {"valid": False, "label": label}
    err = pred - V
    field_rmse = float(np.sqrt(np.mean(err ** 2)))
    field_max = float(np.max(np.abs(err)))
    sign_mismatch = float(np.mean((pred < 0.0) != (V < 0.0)))
    surf = field_value(model, S)
    surf_rmse = float(np.sqrt(np.mean(surf ** 2)))
    surf_max = float(np.max(np.abs(surf)))
    # normals via analytic or finite-difference gradient
    g = field_grad(model, S)
    gn = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    cos = np.clip(np.sum(gn * SN, axis=1), -1.0, 1.0)
    normal_err = np.degrees(np.arccos(cos))
    # CPU timing
    Q = P[:192]
    times = []
    for _ in range(timing_repeats):
        t = time.perf_counter(); field_value(model, Q); times.append(time.perf_counter() - t)
    eval_us = float(np.median(times) * 1e6 / max(len(Q), 1))
    G = S[:96]
    times_g = []
    for _ in range(timing_repeats):
        t = time.perf_counter(); field_grad(model, G); times_g.append(time.perf_counter() - t)
    grad_us = float(np.median(times_g) * 1e6 / max(len(G), 1))
    bytes_total = int(bytes_override) if bytes_override is not None else int(getattr(model, "bytes", 0))
    br = model_byte_breakdown(model, bytes_total)
    topo = topology_metrics(model, shape) if include_topology else {}
    st = _stats(model, P[:128]) if include_stats else {}
    grid_bytes = 128 ** 3 * 4
    out = {
        "valid": True,
        "label": label,
        "field_rmse": field_rmse,
        "field_max": field_max,
        "surface_rmse": surf_rmse,
        "surface_max": surf_max,
        "normal_mean_deg": float(np.mean(normal_err)),
        "normal_max_deg": float(np.max(normal_err)),
        "field_sign_mismatch_rate": sign_mismatch,
        "bytes_total": bytes_total,
        "compression_ratio_vs_128cube_fp32": float(grid_bytes / max(bytes_total, 1)),
        **br,
        "eval_cpu_us_per_point": eval_us,
        "gradient_cpu_us_per_point": grad_us,
        "field_eval_time_sec_measured": float(len(P) * eval_us * 1e-6),
        "gpu_bytes_estimate": bytes_total,
        "gpu_timestamp_ms": None,
        "runtime_dense_scratch_bytes": int(8 ** 3 * 4) if label == "D_wavelet_hierarchy" else 0,
        **st,
        "evaluation_wall_sec": time.perf_counter() - t0,
    }
    if include_topology:
        out.update(topo)
    if isinstance(model, ac.TreeModel):
        out["certified_quant_leaves"] = int(sum(1 for n in model.nodes if n.is_leaf and getattr(n, "cert_bound", 0.0) <= 2e-4))
        out["total_leaves"] = int(sum(1 for n in model.nodes if n.is_leaf))
        out["unresolved_reference_approximation"] = True
    return out


# ---------------------------------------------------------------------------
# Progressive LOD activation and interpolation
# ---------------------------------------------------------------------------

def build_truncated_tree(tree: ac.TreeModel, max_depth: int,
                         include_base: bool = True) -> ac.TreeModel:
    new = ac.TreeModel(tree.domain_min, tree.domain_max, predictive=False,
                       partition=tree.partition,
                       base_primitives=tree.base_primitives if include_base else [])
    def rec(idx: int, level: int) -> int:
        nd = tree.nodes[idx]
        if nd.level >= max_depth or nd.is_leaf:
            basis = nd.basis
            c = nd.effective
            if c is None:
                c = nd.lod_effective if nd.lod_effective is not None else nd.coeffs
            if c is None:
                c = np.zeros(mb.basis_dim(basis))
            cq = mb.quantize_fp16(np.asarray(c, dtype=np.float64))
            node = ac.TreeNode(nd.center.copy(), nd.half.copy(), level, True, basis,
                               cq, cq.copy(), rotation=nd.rotation, half_rot=nd.half_rot)
            ni = len(new.nodes); new.nodes.append(node)
            return ni
        node = ac.TreeNode(nd.center.copy(), nd.half.copy(), level, False, nd.basis,
                           None, None, rotation=nd.rotation, half_rot=nd.half_rot,
                           split_axis=nd.split_axis, split_value=nd.split_value)
        ni = len(new.nodes); new.nodes.append(node)
        kids = []
        for ci in nd.children:
            kids.append(rec(ci, level + 1))
        node.children = kids
        return ni
    rec(0, 0)
    new.recompute_effective()
    return new


def serialized_base_bytes(prims: List[dict]) -> int:
    return ac.HEADER_SIZE + 6 + 4 + len(ac.pack_base_primitives(prims)) + ac.PAGE_DIR_ENTRY


def evaluate_progressive_lod(model: ac.TreeModel, data: Dict[str, Any], shape: ga.Shape,
                             include_topology: bool = True) -> Dict[str, Any]:
    P = data["field_test_P"]; V = data["field_test_V"]
    S = data["surface_test"]
    max_depth = max(n.level for n in model.nodes)
    has_base = bool(model.base_primitives)
    states: List[Dict[str, Any]] = []
    models: List[Any] = []
    fields: List[np.ndarray] = []
    # state 0: structural/global base only when present, else root polynomial
    if has_base:
        bp = mo.BasePrimitiveModel(model.base_primitives, serialized_base_bytes(model.base_primitives))
        m = bp
        label = "base_only"
        depth = -1
    else:
        m = build_truncated_tree(model, 0, include_base=False)
        label = "depth_0"
        depth = 0
    models.append(m); fields.append(field_value(m, P))
    pack_bytes = serialized_base_bytes(model.base_primitives) if has_base else len(ac.pack_tree(m))
    states.append({"label": label, "max_depth": depth, "bytes": int(pack_bytes),
                   "nodes": 0 if has_base else len(m.nodes),
                   "leaves": 0 if has_base else sum(1 for n in m.nodes if n.is_leaf)})
    for d in range(1 if has_base else 1, max_depth + 1):
        tm = build_truncated_tree(model, d, include_base=True)
        models.append(tm); fields.append(field_value(tm, P))
        states.append({"label": f"depth_{d}", "max_depth": int(d), "bytes": len(ac.pack_tree(tm)),
                       "nodes": len(tm.nodes),
                       "leaves": sum(1 for n in tm.nodes if n.is_leaf)})
    # metrics per state
    for st, m, f in zip(states, models, fields):
        err = f - V
        surf = field_value(m, S)
        st.update({
            "field_rmse": float(np.sqrt(np.mean(err ** 2))),
            "field_max": float(np.max(np.abs(err))),
            "surface_rmse": float(np.sqrt(np.mean(surf ** 2))),
            "surface_max": float(np.max(np.abs(surf))),
            "sign_mismatch_rate": float(np.mean((f < 0.0) != (V < 0.0))),
            "finite": bool(np.all(np.isfinite(f))),
        })
        if include_topology:
            st.update(topology_metrics(m, shape))
    # interpolation between adjacent states
    alphas = (0.25, 0.5, 0.75)
    pairs = []
    all_finite = True
    for j in range(len(fields) - 1):
        f0 = fields[j]; f1 = fields[j + 1]
        pair = {"from": states[j]["label"], "to": states[j + 1]["label"], "alphas": []}
        for a in alphas:
            fm = (1.0 - a) * f0 + a * f1
            finite = bool(np.all(np.isfinite(fm)))
            all_finite = all_finite and finite
            rm = float(np.sqrt(np.mean((fm - V) ** 2)))
            sm = float(np.mean((fm < 0.0) != (V < 0.0)))
            endpoint_sign_disagree = float(np.mean((f0 < 0.0) != (f1 < 0.0)))
            pair["alphas"].append({"alpha": a, "finite": finite, "field_rmse": rm,
                                   "sign_mismatch_rate": sm,
                                   "endpoint_sign_disagreement_fraction": endpoint_sign_disagree})
        pair["midpoint_field_rmse"] = max(x["field_rmse"] for x in pair["alphas"])
        pair["max_sign_mismatch"] = max(x["sign_mismatch_rate"] for x in pair["alphas"])
        pair["endpoint_sign_disagreement_fraction"] = pair["alphas"][0]["endpoint_sign_disagreement_fraction"]
        pairs.append(pair)
    monotone = all(states[i + 1]["field_rmse"] <= states[i]["field_rmse"] + 1e-9 for i in range(len(states) - 1))
    return {
        "states": states,
        "interpolation_pairs": pairs,
        "all_interpolations_finite": bool(all_finite),
        "error_monotone_non_increasing": bool(monotone),
        "state_count": len(states),
        "note": ("Progressive states are independently packed truncated trees with FP16 "
                 "coarse coefficients; interpolation validation is empirical on test points, "
                 "not a topology certificate."),
    }



def boundary_continuity_probe(model, eps: float = 1e-4, max_leaves: int = 24) -> Dict[str, Any]:
    """Measure field jump across spatial leaf faces at face centres."""
    if not isinstance(model, ac.TreeModel):
        return {"applicable": False}
    leaves = [n for n in model.nodes if n.is_leaf]
    if not leaves:
        return {"applicable": False}
    sel = leaves[:max_leaves]
    Q_in = []; Q_out = []
    for nd in sel:
        for axis in range(3):
            for sign in (-1.0, 1.0):
                c = nd.center.copy()
                c[axis] = nd.center[axis] + sign * nd.half[axis]
                # perturb in/out along axis around the face
                qin = c.copy(); qout = c.copy()
                qin[axis] -= sign * eps
                qout[axis] += sign * eps
                # a point near a leaf face; clamp other coords inside face
                Q_in.append(qin); Q_out.append(qout)
    if not Q_in:
        return {"applicable": False}
    A = np.asarray(Q_in); B = np.asarray(Q_out)
    va = field_value(model, A); vb = field_value(model, B)
    jumps = np.abs(va - vb)
    return {
        "applicable": True,
        "samples": int(len(jumps)),
        "eps": float(eps),
        "max_jump": float(np.max(jumps)),
        "median_jump": float(np.median(jumps)),
        "note": "Smooth overlapping leaf-support partition of unity (blend_margin=%.2f); finite-epsilon face probes." % getattr(model, "blend_margin", 0.0),
    }

# ---------------------------------------------------------------------------
# Serialization and evaluation checks
# ---------------------------------------------------------------------------

def check_tree_serialization(tree: ac.TreeModel, P: np.ndarray) -> Dict[str, Any]:
    payload = ac.pack_tree(tree)
    t2 = ac.unpack_tree(payload)
    v1, g1 = tree.eval(P, gradient=True)
    v2, g2 = t2.eval(P, gradient=True)
    max_diff = float(np.max(np.abs(v1 - v2)))
    max_gdiff = float(np.max(np.abs(g1 - g2)))
    crc_ok = True
    bad = bytearray(payload); bad[-1] ^= 0xFF
    try:
        ac.unpack_tree(bytes(bad)); crc_ok = False
    except Exception:
        crc_ok = True
    trunc_ok = True
    try:
        ac.unpack_tree(payload[:-5]); trunc_ok = False
    except Exception:
        trunc_ok = True
    return {
        "payload_bytes": len(payload),
        "field_roundtrip_max_abs_diff": max_diff,
        "gradient_roundtrip_max_abs_diff": max_gdiff,
        "crc_rejects_corruption": bool(crc_ok),
        "rejects_truncated_payload": bool(trunc_ok),
    }


if __name__ == "__main__":
    shapes = {s.name: s for s in ga.build_dataset(True, True)}
    sh = shapes["sphere"]
    d = ga.make_splits(sh)
    r = mo.fit_method_B(sh, d)
    m = mo.evaluate_model(r["model"], d, sh, label="B")
    print({k: m[k] for k in ["field_rmse", "surface_rmse", "normal_mean_deg", "bytes_total", "occupancy_iou"]})
