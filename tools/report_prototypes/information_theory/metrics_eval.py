#!/usr/bin/env python3
"""Common geometry, distortion and execution metrics for Prompt 14.

All codecs expose a vectorized scalar field callable.  Distortion functions
combine surface deviation, maximum error, sign correctness, topology,
thin-feature recall, normals, curvature and runtime cost.  Metrics use the
same test splits, reference topology grids and formulas as the repository
representation benchmark, with reference quantities cached per shape.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

import metrics as ugr_metrics

TARGET_RMS = 0.025
TARGET_MAX = 0.09
_CACHE: Dict[str, Dict[str, Any]] = {}


def _fd_gradient(fn, P: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    G = np.zeros_like(P)
    for a in range(3):
        d = np.zeros(3); d[a] = eps
        G[:, a] = (np.asarray(fn(P + d), dtype=np.float64) - np.asarray(fn(P - d), dtype=np.float64)) / (2.0 * eps)
    return G


def reference_cache(split: Dict[str, Any]) -> Dict[str, Any]:
    name = split.get("name", "shape")
    if name in _CACHE:
        return _CACHE[name]
    fn = split["_fn"]
    P = np.asarray(split["test"]["surface_P"], dtype=np.float64)
    Nref = np.asarray(split["test"]["surface_normal"], dtype=np.float64)
    curv = ugr_metrics.curvature_proxy(fn, P)
    Puni = np.asarray(split["test"]["P"], dtype=np.float64)
    Vref = np.asarray(split["test"]["V"], dtype=np.float64)
    rt = split["reference_topology"]
    cache = {
        "fn": fn, "P_surface": P, "N_ref": Nref, "curv_ref": curv,
        "P_uniform": Puni, "V_ref": Vref,
        "topo_P": np.asarray(rt["P"], dtype=np.float64),
        "topo_V_ref": np.asarray(rt["V"], dtype=np.float64),
        "topo_occ_ref": np.asarray(rt["occ"], dtype=bool),
        "topo_thin_mask": np.asarray(rt["thin_mask"], dtype=bool),
        "topo_components_ref": int(rt["components"]),
        "topo_cavities_ref": int(rt["cavities"]),
    }
    _CACHE[name] = cache
    return cache


def evaluate_field_fn(field_fn, split: Dict[str, Any], *, part: str = "test",
                      full: bool = True, timing: bool = True, repeats: int = 3) -> Dict[str, Any]:
    """Evaluate a scalar-field codec on the shared test protocol."""
    cache = reference_cache(split)
    # test data for validation also supported via building on the fly (small)
    if part == "test":
        P_s = cache["P_surface"]; N_ref = cache["N_ref"]; curv_ref = cache["curv_ref"]
        P_u = cache["P_uniform"]; V_ref = cache["V_ref"]
        topo_P = cache["topo_P"]; occ_ref = cache["topo_occ_ref"]
        thin = cache["topo_thin_mask"]; comp_ref = cache["topo_components_ref"]; cav_ref = cache["topo_cavities_ref"]
    else:
        P_s = np.asarray(split[part]["surface_P"], dtype=np.float64)
        N_ref = np.asarray(split[part]["surface_normal"], dtype=np.float64)
        curv_ref = ugr_metrics.curvature_proxy(cache["fn"], P_s)
        P_u = np.asarray(split[part]["P"], dtype=np.float64)
        V_ref = np.asarray(split[part]["V"], dtype=np.float64)
        rt = split["reference_topology"]; topo_P = cache["topo_P"]; occ_ref = cache["topo_occ_ref"]
        thin = cache["topo_thin_mask"]; comp_ref = cache["topo_components_ref"]; cav_ref = cache["topo_cavities_ref"]

    V_s = np.asarray(field_fn(P_s), dtype=np.float64).reshape(-1)
    finite = np.isfinite(V_s)
    V_sc = np.where(finite, V_s, 1e3)
    G = _fd_gradient(field_fn, P_s)
    G = np.nan_to_num(G, nan=0.0, posinf=0.0, neginf=-1e3)
    gn = np.linalg.norm(G, axis=1)
    res = np.abs(V_sc) / np.maximum(gn, 0.05)
    norm_pred = ugr_metrics.normalize_rows(G, eps=1e-9)
    valid_n = finite & (gn > 1e-5)
    cos = np.clip(np.sum(norm_pred * N_ref, axis=1), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos))[valid_n]
    V_u = np.asarray(field_fn(P_u), dtype=np.float64).reshape(-1)
    V_uc = np.where(np.isfinite(V_u), V_u, 1e3)
    field_diff = V_uc - V_ref
    confident = np.abs(V_ref) >= 0.02
    pred_in = V_uc < 0.0; ref_in = V_ref < 0.0
    sign_err = float(np.mean(pred_in[confident] != ref_in[confident])) if np.any(confident) else 0.0
    sign_err_all = float(np.mean(pred_in != ref_in))
    curv_pred = ugr_metrics.curvature_proxy(field_fn, P_s)
    curv_err = np.abs(curv_pred - curv_ref)
    out = {
        "surface_rms": float(np.sqrt(np.mean(res ** 2))),
        "surface_max": float(np.max(res)),
        "surface_mean": float(np.mean(res)),
        "surface_p95": float(np.percentile(res, 95)),
        "coverage_fraction": float(np.mean(res <= TARGET_RMS)),
        "normal_mean_deg": float(np.mean(ang)) if len(ang) else None,
        "normal_p95_deg": float(np.percentile(ang, 95)) if len(ang) else None,
        "normal_max_deg": float(np.max(ang)) if len(ang) else None,
        "curvature_proxy_mean_abs_error": float(np.nanmean(curv_err)),
        "curvature_proxy_ref_mean": float(np.mean(curv_ref)),
        "field_rmse": float(np.sqrt(np.mean(field_diff ** 2))),
        "field_max": float(np.max(np.abs(field_diff))),
        "field_mae": float(np.mean(np.abs(field_diff))),
        "sign_mismatch_fraction": sign_err,
        "sign_mismatch_all": sign_err_all,
        "nonfinite_surface_points": int(np.sum(~finite)),
        "field_query_available": True,
    }
    if full:
        V_t = np.asarray(field_fn(topo_P), dtype=np.float64).reshape(-1)
        V_t = np.where(np.isfinite(V_t), V_t, 1e3)
        occ = (V_t < 0.0).reshape(occ_ref.shape)
        inter = int(np.sum(occ & occ_ref)); union = int(np.sum(occ | occ_ref))
        iou = float(inter / union) if union else 1.0
        comps = int(ugr_metrics.um._components(occ))
        cavs = int(ugr_metrics.um._cavities(occ))
        thin_recall = float(np.mean(occ[thin] == occ_ref[thin])) if np.any(thin) else None
        out.update({
            "occupancy_iou": iou,
            "components": comps, "components_ref": comp_ref, "components_match": bool(comps == comp_ref),
            "cavities": cavs, "cavities_ref": cav_ref, "cavities_match": bool(cavs == cav_ref),
            "topology_exact": bool(comps == comp_ref and cavs == cav_ref),
            "thin_feature_recall": thin_recall,
            "topology_grid_n": int(occ_ref.shape[0]),
        })
    else:
        out.update({"occupancy_iou": None, "topology_exact": None, "thin_feature_recall": None})
    if timing:
        P = cache["P_uniform"]
        field_fn(P[:min(4, len(P))])
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter(); field_fn(P); ts.append((time.perf_counter() - t0) * 1e6 / max(len(P), 1))
        out["cpu_eval_us_per_point"] = float(np.median(ts))
    else:
        out["cpu_eval_us_per_point"] = None
    out["target_rms"] = TARGET_RMS; out["target_max"] = TARGET_MAX
    out["target_passed"] = bool(out["surface_rms"] <= TARGET_RMS and out["surface_max"] <= TARGET_MAX)
    out["passed_rms"] = bool(out["surface_rms"] <= TARGET_RMS)
    out["passed_max"] = bool(out["surface_max"] <= TARGET_MAX)
    return out


def distortion_vector(m: Dict[str, Any]) -> Dict[str, Any]:
    """Multiple geometric distortion functions on the same evaluation record."""
    # Normalize angles/curvature to comparable dimensionless scales only for
    # explicit composite scores; raw components are always preserved.
    topo = m.get("topology_exact")
    topo_pen = 0.0 if topo in (True, None) else 1.0
    thin_pen = 1.0 - float(m.get("thin_feature_recall") if m.get("thin_feature_recall") is not None else 1.0)
    normal_rad = math.radians(float(m.get("normal_mean_deg") or 0.0))
    curv = float(m.get("curvature_proxy_mean_abs_error") or 0.0)
    return {
        "D_L2_surface_rms": float(m["surface_rms"]),
        "D_Linf_surface_max": float(m["surface_max"]),
        "D_sign": float(m["sign_mismatch_fraction"]),
        "D_normal_rad": normal_rad,
        "D_curvature_abs": curv,
        "D_topology": topo_pen,
        "D_thin": thin_pen,
        "D_thin_aware": float(m["surface_rms"]) + 0.05 * thin_pen + 0.02 * topo_pen,
        "D_balanced": float(m["surface_rms"]) + 0.002 * normal_rad + 0.0005 * curv + 0.002 * float(m["sign_mismatch_fraction"]) + 0.001 * thin_pen + 0.0005 * topo_pen,
    }


def distortion_summary(m: Dict[str, Any]) -> Dict[str, Any]:
    return {"distortions": distortion_vector(m)}
