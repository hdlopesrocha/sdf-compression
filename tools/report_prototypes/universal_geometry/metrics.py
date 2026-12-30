#!/usr/bin/env python3
"""Common mathematical, geometric, resource and stability evaluation for all
representation families.  Unsupported capabilities are reported as null/N/A
rather than fabricated.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(HERE), ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "multiresolution"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from base import BaseModel, DOMAIN_HALF, TARGET_SURFACE_MAX, TARGET_SURFACE_RMS, fd_gradient, normalize_rows
import universal_metrics as um

_CURV_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}


def curvature_proxy(field_fn, P: np.ndarray, eps: float = 2.0e-3) -> np.ndarray:
    """Invariant scalar curvature proxy |Laplacian f| / |grad f| via finite differences."""
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    f0 = np.asarray(field_fn(P), dtype=np.float64)
    lap = np.zeros(len(P), dtype=np.float64)
    g = np.zeros_like(P)
    for a in range(3):
        d = np.zeros(3); d[a] = eps
        fp = np.asarray(field_fn(P + d), dtype=np.float64)
        fm = np.asarray(field_fn(P - d), dtype=np.float64)
        g[:, a] = (fp - fm) / (2.0 * eps)
        lap += (fp - 2.0 * f0 + fm) / (eps * eps)
    gn = np.maximum(np.linalg.norm(g, axis=1), 1e-4)
    return np.abs(lap) / gn


def _reference_curvature(split: Dict[str, Any], part: str) -> np.ndarray:
    key = f"{split['name']}:{part}"
    if key in _CURV_CACHE:
        return _CURV_CACHE[key][0]
    P = split[part]["surface_P"]
    fn = split.get("_fn")
    if fn is None:
        curv = np.zeros(len(P), dtype=np.float64)
    else:
        curv = curvature_proxy(fn, P)
    _CURV_CACHE[key] = (curv, P)
    return curv


def _finite_stats(x: np.ndarray) -> Dict[str, Optional[float]]:
    x = np.asarray(x, dtype=np.float64).ravel()
    finite = np.isfinite(x)
    if not np.any(finite):
        return {"mean": None, "rmse": None, "max": None, "p95": None, "median": None}
    y = x[finite]
    return {"mean": float(np.mean(y)), "rmse": float(np.sqrt(np.mean(y ** 2))),
            "max": float(np.max(y)), "p95": float(np.percentile(y, 95)),
            "median": float(np.median(y))}


def _normal_metrics(pred_n: np.ndarray, ref_n: np.ndarray, valid: Optional[np.ndarray] = None) -> Dict[str, Optional[float]]:
    pred_n = np.asarray(pred_n, dtype=np.float64); ref_n = np.asarray(ref_n, dtype=np.float64)
    if valid is not None:
        pred_n = pred_n[valid]; ref_n = ref_n[valid]
    if len(pred_n) == 0:
        return {"mean_deg": None, "p95_deg": None, "max_deg": None}
    pn = normalize_rows(pred_n); rn = normalize_rows(ref_n)
    cos = np.clip(np.sum(pn * rn, axis=1), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos))
    return {"mean_deg": float(np.mean(ang)), "p95_deg": float(np.percentile(ang, 95)),
            "max_deg": float(np.max(ang))}


def _field_curvature(model, P: np.ndarray) -> np.ndarray:
    return curvature_proxy(model.field, P)


def _surface_field_metrics(model, split: Dict[str, Any], part: str = "test") -> Dict[str, Any]:
    P = split[part]["surface_P"]; Nref = split[part]["surface_normal"]
    curv_ref = _reference_curvature(split, part)
    V = np.asarray(model.field(P), dtype=np.float64).reshape(-1)
    finite = np.isfinite(V)
    if not np.all(finite):
        V = np.nan_to_num(V, nan=1e3, posinf=1e3, neginf=-1e3)
    G = np.asarray(model.gradient(P), dtype=np.float64).reshape(-1, 3)
    G = np.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)
    gn = np.linalg.norm(G, axis=1)
    res = np.abs(V) / np.maximum(gn, 0.05)
    normals = normalize_rows(G, eps=1e-9)
    # if gradient is near zero, normal undefined
    norm_valid = finite & (gn > 1e-5)
    st = _finite_stats(res)
    nrm = _normal_metrics(normals, Nref, norm_valid)
    curv_pred = curvature_proxy(model.field, P)
    cdiff = np.abs(curv_pred - curv_ref)
    return {
        "rms": st["rmse"], "max": st["max"], "mean": st["mean"], "p95": st["p95"],
        "raw_field_rms": float(np.sqrt(np.mean(V ** 2))),
        "raw_field_max": float(np.max(np.abs(V))),
        "coverage_fraction": float(np.mean(res <= TARGET_SURFACE_RMS)),
        "normal": nrm,
        "curvature_proxy_mean_abs_error": float(np.nanmean(cdiff)) if np.any(np.isfinite(cdiff)) else None,
        "curvature_proxy_ref_mean": float(np.mean(curv_ref)),
        "curvature_proxy_pred_mean": float(np.mean(curv_pred)),
        "nonfinite": int(np.sum(~finite)),
    }


def _surface_model_metrics(model, split: Dict[str, Any], part: str = "test") -> Dict[str, Any]:
    P = split[part]["surface_P"]; Nref = split[part]["surface_normal"]
    curv_ref = _reference_curvature(split, part)
    if hasattr(model, "project_surface"):
        out = model.project_surface(P)
        res = np.asarray(out["distance"], dtype=np.float64)
        normals = np.asarray(out["normal"], dtype=np.float64)
        curv_pred = np.asarray(out["curvature_proxy"], dtype=np.float64)
    else:
        out = model.query_surface(P)
        res = np.asarray(out["distance"], dtype=np.float64)
        normals = np.asarray(out["normal"], dtype=np.float64)
        curv_pred = np.asarray(out["curvature_proxy"], dtype=np.float64)
    st = _finite_stats(res)
    nrm = _normal_metrics(normals, Nref)
    curv_err = np.abs(curv_pred - curv_ref)
    return {
        "rms": st["rmse"], "max": st["max"], "mean": st["mean"], "p95": st["p95"],
        "raw_field_rms": None, "raw_field_max": None,
        "coverage_fraction": float(np.mean(res <= TARGET_SURFACE_RMS)) if np.all(np.isfinite(res)) else None,
        "normal": nrm,
        "curvature_proxy_mean_abs_error": float(np.nanmean(curv_err)) if np.any(np.isfinite(curv_err)) else None,
        "curvature_proxy_ref_mean": float(np.mean(curv_ref)),
        "curvature_proxy_pred_mean": float(np.mean(curv_pred)),
        "nonfinite": int(np.sum(~np.isfinite(res))),
    }


def _field_metrics(model, split: Dict[str, Any], part: str = "test") -> Dict[str, Any]:
    P = split[part]["P"]; ref = split[part]["V"]
    V = np.asarray(model.field(P), dtype=np.float64).reshape(-1)
    finite = np.isfinite(V)
    nonfinite = int(np.sum(~finite))
    Vc = np.where(finite, V, 0.0)
    signed = Vc - ref
    confident = np.abs(ref) >= 0.02
    spred = Vc < 0.0; sref = ref < 0.0
    sign_err = float(np.mean(spred[confident] != sref[confident])) if np.any(confident) else None
    sign_all = float(np.mean(spred != sref))
    # gradient magnitude stability sampled
    g = np.asarray(model.gradient(P[:min(len(P), 64)]), dtype=np.float64).reshape(-1, 3)
    gn = np.linalg.norm(g, axis=1)
    return {
        "rmse": float(np.sqrt(np.mean(signed ** 2))), "max": float(np.max(np.abs(signed))),
        "mae": float(np.mean(np.abs(signed))),
        "sign_error": sign_err, "sign_error_all": sign_all,
        "nonfinite": nonfinite, "min_gradient_norm": float(np.min(gn)) if len(gn) else None,
        "median_abs_gradient_norm": float(np.median(gn)) if len(gn) else None,
        "max_abs_field": float(np.max(np.abs(Vc))),
    }


def _topology_metrics(model, split: Dict[str, Any]) -> Dict[str, Any]:
    rt = split["reference_topology"]
    P = rt["P"]; ref = rt["V"]; ref_occ = np.asarray(rt["occ"], dtype=bool)
    V = np.asarray(model.field(P), dtype=np.float64).reshape(-1)
    V = np.nan_to_num(V, nan=1e3, posinf=1e3, neginf=-1e3)
    occ = (V < 0.0).reshape(ref_occ.shape)
    inter = int(np.sum(occ & ref_occ)); union = int(np.sum(occ | ref_occ))
    iou = float(inter / union) if union else 1.0
    comps = int(um._components(occ)); cavs = int(um._cavities(occ))
    thin = np.asarray(rt["thin_mask"], dtype=bool)
    thin_recall = float(np.mean(occ[thin] == ref_occ[thin])) if np.any(thin) else None
    return {
        "components": comps, "components_ref": int(rt["components"]),
        "components_match": comps == int(rt["components"]),
        "cavities": cavs, "cavities_ref": int(rt["cavities"]),
        "cavities_match": cavs == int(rt["cavities"]),
        "occupancy_iou": iou, "thin_feature_recall": thin_recall,
        "topology_exact": bool(comps == int(rt["components"]) and cavs == int(rt["cavities"])),
    }


def _continuity_field(model, split: Dict[str, Any]) -> Dict[str, Any]:
    rng = np.random.default_rng(4242)
    P = rng.uniform(-0.50, 0.50, size=(64, 3))
    eps = 1.0e-3
    dirs = normalize_rows(rng.normal(size=(64, 3)))
    V0 = model.field(P); V1 = model.field(P + dirs * eps)
    jump = np.abs(V1 - V0) / eps
    return {"continuity_kind": "scalar field Lipschitz jump estimate",
            "field_jump_p95_per_unit": float(np.percentile(jump, 95)),
            "field_jump_max_per_unit": float(np.max(jump)),
            "c0_discontinuity_sampled": bool(np.max(np.abs(V1 - V0)) > 0.2 and np.max(jump) > 200.0)}


def _continuity_surface(model) -> Dict[str, Any]:
    if hasattr(model, "seam_metrics"):
        return {"continuity_kind": "patch boundary nearest-sample seam measurement (not a watertight proof)",
                **model.seam_metrics()}
    return {"continuity_kind": "region boundary surface residual (not a watertight proof)",
            "seam_gap_rms": None, "seam_gap_max": None,
            "seam_normal_deg_mean": None, "seam_normal_deg_max": None}


def _cpu_timing(model, split: Dict[str, Any], repeats: int = 3) -> Dict[str, Any]:
    if model.capabilities.get("field_query", False):
        P = split["test"]["P"]
        fn = model.field
    else:
        P = split["test"]["surface_P"]
        fn = lambda Q: model.project_surface(Q) if hasattr(model, "project_surface") else model.query_surface(Q)
    # warmup
    fn(P[:min(8, len(P))])
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(P)
        times.append((time.perf_counter() - t0) * 1e6 / max(len(P), 1))
    t = np.asarray(times)
    med = float(np.median(t))
    cv = float(np.std(t) / max(np.mean(t), 1e-12)) if len(t) else None
    return {"eval_us_per_point": med, "timing_cv": cv, "repeats": repeats,
            "eval_points": int(len(P)), "timing_note": "single-process Python/NumPy CPU wall timing"}


def evaluate_model(model: Any, split: Dict[str, Any], *, full: bool = True,
                   timing: bool = True, target_rms: float = TARGET_SURFACE_RMS,
                   target_max: float = TARGET_SURFACE_MAX) -> Dict[str, Any]:
    caps = dict(getattr(model, "capabilities", {}))
    if caps.get("field_query", False):
        surface = _surface_field_metrics(model, split, "test")
        field = _field_metrics(model, split, "test")
        topology = _topology_metrics(model, split) if full else None
        continuity = _continuity_field(model, split)
    else:
        surface = _surface_model_metrics(model, split, "test")
        field = None
        topology = None
        continuity = _continuity_surface(model)
    ser = model.serialize()
    storage = {"raw_bytes": int(ser["raw_bytes"]), "zlib_bytes": int(ser["zlib_bytes"]),
               "header_bytes": int(ser.get("header_bytes", 0)),
               "parameter_count": int(ser.get("parameter_count", 0)),
               "precision": ser.get("precision"), "sha256": ser.get("sha256")}
    cpu = _cpu_timing(model, split) if timing else {"eval_us_per_point": None, "timing_cv": None}
    cpu["fit_time_sec"] = float(getattr(model, "fit_time_sec", 0.0))
    cpu["ops"] = model.ops_estimate() if hasattr(model, "ops_estimate") else {}
    passed_rms = surface["rms"] is not None and surface["rms"] <= target_rms
    passed_max = surface["max"] is not None and surface["max"] <= target_max
    flags = []
    if surface["rms"] is None or not math.isfinite(surface["rms"]):
        flags.append("nonfinite_surface_metric")
    if field is not None and field.get("nonfinite", 0) > 0:
        flags.append("nonfinite_field_points")
    if field is not None and field.get("sign_error") is not None and field["sign_error"] > 0.05:
        flags.append("sign_mismatch")
    elif field is not None and field.get("sign_error") is None and field.get("sign_error_all", 0.0) > 0.05:
        flags.append("sign_mismatch")
    if topology is not None:
        if not topology["components_match"]:
            flags.append("component_count_mismatch")
        if not topology["cavities_match"]:
            flags.append("cavity_count_mismatch")
        if topology["occupancy_iou"] < 0.85:
            flags.append("low_occupancy_iou")
    if model.family == "rational_implicit":
        try:
            ds = model.denominator_stats(split["test"]["P"])
            storage["rational_denominator_stats"] = ds
            if ds["min_abs_q"] < 0.05 or ds["zero_cross_fraction"] > 0.02:
                flags.append("rational_denominator_instability")
        except Exception:
            pass
    if isinstance(continuity.get("c0_discontinuity_sampled"), bool) and continuity["c0_discontinuity_sampled"]:
        flags.append("field_discontinuity_sampled")
    return {
        "shape": split["name"], "family": model.family, "variant": model.variant,
        "config": dict(model.config), "precision": getattr(model, "precision", "fp32"),
        "capabilities": caps, "surface": surface, "field": field, "topology": topology,
        "continuity": continuity, "storage": storage, "cpu": cpu,
        "target": {"surface_rms": target_rms, "surface_max": target_max,
                   "passed_rms": bool(passed_rms), "passed_max": bool(passed_max),
                   "passed": bool(passed_rms and passed_max)},
        "flags": sorted(set(flags)),
    }


def compact_metrics_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten key values for tables without losing complete raw metrics."""
    out = {
        "family": rec["family"], "variant": rec["variant"], "shape": rec["shape"],
        "config": rec["config"], "precision": rec["precision"],
        "surface_rms": rec["surface"]["rms"], "surface_max": rec["surface"]["max"],
        "surface_mean": rec["surface"]["mean"],
        "normal_mean_deg": rec["surface"]["normal"]["mean_deg"],
        "curvature_error": rec["surface"]["curvature_proxy_mean_abs_error"],
        "coverage_fraction": rec["surface"]["coverage_fraction"],
        "raw_bytes": rec["storage"]["raw_bytes"], "zlib_bytes": rec["storage"]["zlib_bytes"],
        "parameter_count": rec["storage"]["parameter_count"],
        "cpu_eval_us_per_point": rec["cpu"]["eval_us_per_point"],
        "fit_time_sec": rec["cpu"]["fit_time_sec"],
        "passed_target": rec["target"]["passed"],
        "flags": rec["flags"],
    }
    if rec.get("field"):
        out.update({"field_rmse": rec["field"]["rmse"], "field_max": rec["field"]["max"],
                    "sign_error": rec["field"]["sign_error"],
                    "sign_error_all": rec["field"]["sign_error_all"]})
    if rec.get("topology"):
        out.update({"components_match": rec["topology"]["components_match"],
                    "cavities_match": rec["topology"]["cavities_match"],
                    "occupancy_iou": rec["topology"]["occupancy_iou"],
                    "thin_feature_recall": rec["topology"]["thin_feature_recall"],
                    "topology_exact": rec["topology"]["topology_exact"]})
    return out


def evaluate_light(model: Any, split: Dict[str, Any], part: str = "val",
                   timing: bool = True, target_rms: float = TARGET_SURFACE_RMS,
                   target_max: float = TARGET_SURFACE_MAX) -> Dict[str, Any]:
    """Fast validation/selection evaluation: surface error, normals, storage,
    CPU surface query timing.  Full field/topology/curvature metrics are
    computed by evaluate_model for selected representatives."""
    P = split[part]["surface_P"]; Nref = split[part]["surface_normal"]
    caps = dict(getattr(model, "capabilities", {}))
    if caps.get("field_query", False):
        V = np.asarray(model.field(P), dtype=np.float64).reshape(-1)
        finite = np.isfinite(V)
        Vc = np.where(finite, V, 1e3)
        G = np.asarray(model.gradient(P), dtype=np.float64).reshape(-1, 3)
        G = np.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)
        gn = np.linalg.norm(G, axis=1)
        res = np.abs(Vc) / np.maximum(gn, 0.05)
        normals = normalize_rows(G, eps=1e-9)
        nrm = _normal_metrics(normals, Nref, finite & (gn > 1e-5))
    else:
        if hasattr(model, "project_surface"):
            out = model.project_surface(P)
        else:
            out = model.query_surface(P)
        res = np.asarray(out["distance"], dtype=np.float64)
        finite = np.isfinite(res)
        nrm = _normal_metrics(out["normal"], Nref)
    st = _finite_stats(res)
    ser = model.serialize()
    rms = st["rmse"]; mx = st["max"]
    cpu_us = None
    if timing and len(P):
        fn = model.field if caps.get("field_query", False) else (
            (lambda Q: model.project_surface(Q)) if hasattr(model, "project_surface") else (lambda Q: model.query_surface(Q)))
        fn(P[:min(4, len(P))])
        t0 = time.perf_counter(); fn(P); dt = (time.perf_counter() - t0) * 1e6 / max(len(P), 1)
        cpu_us = float(dt)
    return {
        "shape": split["name"], "family": model.family, "variant": model.variant,
        "config": dict(model.config), "precision": getattr(model, "precision", "fp32"),
        "part": part, "surface_rms": rms, "surface_max": mx, "surface_mean": st["mean"],
        "surface_p95": st["p95"], "coverage_fraction": float(np.mean(res <= target_rms)) if len(res) else None,
        "normal_mean_deg": nrm["mean_deg"], "normal_p95_deg": nrm["p95_deg"],
        "raw_bytes": int(ser["raw_bytes"]), "zlib_bytes": int(ser["zlib_bytes"]),
        "parameter_count": int(ser.get("parameter_count", 0)),
        "cpu_eval_us_per_point": cpu_us,
        "fit_time_sec": float(getattr(model, "fit_time_sec", 0.0)),
        "passed_rms": bool(rms is not None and rms <= target_rms),
        "passed_max": bool(mx is not None and mx <= target_max),
        "passed": bool(rms is not None and mx is not None and rms <= target_rms and mx <= target_max),
        "nonfinite": int(np.sum(~finite)),
    }
