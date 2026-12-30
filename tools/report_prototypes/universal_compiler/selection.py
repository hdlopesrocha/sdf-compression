#!/usr/bin/env python3
"""Automatic spatial region decomposition, representation candidate fitting,
Pareto archive maintenance and validation-constrained region selection."""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import representations as rp
from representations import (
    AnalyticPrimitive, LocalTaylorField, ImplicitModelAdapter, UniversalRepresentation,
    normalize, fd_gradient,
)
from contracts import CapabilityError, GUARANTEE_APPROXIMATE
from hybrid_scene import UniversalObject, SpatialRegion
import implicit_models as ugim

DOMAIN_HALF = 0.62
TARGET_RMS = 0.025
TARGET_MAX = 0.09


def _cell_bounds(lo: List[float], hi: List[float], grid: Tuple[int, int, int], ix: int, iy: int, iz: int):
    nx, ny, nz = grid
    lo = np.asarray(lo, dtype=np.float64); hi = np.asarray(hi, dtype=np.float64)
    span = (hi - lo) / np.array([nx, ny, nz], dtype=np.float64)
    c0 = lo + np.array([ix, iy, iz], dtype=np.float64) * span
    c1 = c0 + span
    return c0, c1


def _fit_local_rbf_adapter(fn, name: str, bbox, seed: int = 20261231, n_centers: int = 24) -> ImplicitModelAdapter:
    lo, hi = np.asarray(bbox[0], dtype=np.float64), np.asarray(bbox[1], dtype=np.float64)
    rng = np.random.default_rng(seed)
    # stratified lattice + random probes for training/validation
    ts = np.linspace(0.08, 0.92, 5)
    gx, gy, gz = np.meshgrid(ts, ts, ts, indexing="ij")
    U = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    Ptr = lo[None, :] + U * (hi - lo)[None, :]
    Ptr = np.concatenate([Ptr, rng.uniform(lo, hi, size=(72, 3))], axis=0)
    Vtr = np.asarray(fn(Ptr), dtype=np.float64).reshape(-1)
    Pva = rng.uniform(lo, hi, size=(40, 3)); Vva = np.asarray(fn(Pva), dtype=np.float64)
    Pte = rng.uniform(lo, hi, size=(24, 3)); Vte = np.asarray(fn(Pte), dtype=np.float64)
    split = {"name": name, "train": {"P": Ptr, "V": Vtr}, "val": {"P": Pva, "V": Vva},
             "test": {"P": Pte, "V": Vte},
             "surface_fit": {"P": rng.uniform(lo, hi, size=(24, 3)), "N": np.tile([0.0, 0.0, 1.0], (24, 1)),
                             "V": fn(rng.uniform(lo, hi, size=(24, 3)))},
             "_fn": fn}
    span = float(np.max(hi - lo))
    m = ugim.CompactRBFModel.fit(name, split, n_centers=int(n_centers), support=min(0.55, 0.55 * span))
    return ImplicitModelAdapter(m, name)


def _fit_sphere_candidate(surface_P: np.ndarray) -> Optional[AnalyticPrimitive]:
    P = np.asarray(surface_P, dtype=np.float64).reshape(-1, 3)
    if len(P) < 8:
        return None
    # algebraic least squares sphere fit
    A = np.concatenate([2.0 * P, np.ones((len(P), 1))], axis=1)
    b = np.sum(P * P, axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:3]
    r2 = float(sol[3] + np.dot(c, c))
    if not math.isfinite(r2) or r2 <= 1e-6:
        return None
    r = math.sqrt(r2)
    if not (0.02 <= r <= 1.5) or not np.all(np.isfinite(c)) or np.max(np.abs(c)) > 1.5:
        return None
    return AnalyticPrimitive("sphere", {"center": c.tolist(), "radius": float(r)}, "region_sphere_fit")


def _candidate_metrics_multi(model_or_obj, split: Dict[str, Any], bbox, part: str = "val",
                             max_surface: int = 80, max_uniform: int = 64) -> Dict[str, Any]:
    """Validation-only metric for candidate region model on reference split inside bbox."""
    lo, hi = np.asarray(bbox[0], dtype=np.float64), np.asarray(bbox[1], dtype=np.float64)
    P_s_all = np.asarray(split[part]["surface_P"], dtype=np.float64)
    inside_s = np.all((P_s_all >= lo[None, :] - 0.02) & (P_s_all <= hi[None, :] + 0.02), axis=1)
    P_s = P_s_all[inside_s][:max_surface]
    P_u_all = np.asarray(split[part]["P"], dtype=np.float64)
    inside_u = np.all((P_u_all >= lo[None, :] - 0.015) & (P_u_all <= hi[None, :] + 0.015), axis=1)
    P_u = P_u_all[inside_u]
    if len(P_u) < 16:
        rng = np.random.default_rng(20261231)
        P_u = rng.uniform(lo, hi, size=(max_uniform, 3))
    P_u = P_u[:max_uniform]
    fn = split["_fn"]
    V_u_ref = np.asarray(fn(P_u), dtype=np.float64)
    # evaluate representation field; if surface-only, only track projection residual (not candidates here)
    try:
        Vu = np.asarray(model_or_obj.evaluate_implicit(P_u).values, dtype=np.float64)
        field_rmse = float(np.sqrt(np.mean((Vu - V_u_ref) ** 2)))
        sign_mismatch = float(np.mean((Vu < 0) != (V_u_ref < 0)))
    except Exception:
        Vu = None; field_rmse = None; sign_mismatch = None
    surface_rms = None; surface_max = None; normal_mean = None
    if len(P_s) >= 2:
        try:
            Vs = np.asarray(model_or_obj.evaluate_implicit(P_s).values, dtype=np.float64)
            G = np.asarray(model_or_obj.gradient(P_s), dtype=np.float64)
            gn = np.linalg.norm(G, axis=1)
            res = np.abs(Vs) / np.maximum(gn, 0.05)
            surface_rms = float(np.sqrt(np.mean(res ** 2)))
            surface_max = float(np.max(res))
            refN = normalize(fd_gradient(fn, P_s, eps=1e-4))
            pn = normalize(G)
            nm = np.clip(np.sum(pn * refN, axis=1), -1, 1)
            normal_mean = float(np.mean(np.degrees(np.arccos(nm))))
        except Exception:
            pass
    # validation score: prioritise surface/zero-set, sign and field accuracy when no surface exists
    score_parts = []
    if surface_rms is not None:
        score_parts.append(surface_rms)
    if field_rmse is not None:
        score_parts.append(0.18 * field_rmse)
    if sign_mismatch is not None:
        score_parts.append(0.35 * sign_mismatch)
    score = float(sum(score_parts)) if score_parts else 1e6
    raw = model_or_obj.serialize()
    feasible = True
    if surface_rms is not None:
        feasible = bool(surface_rms <= TARGET_RMS and surface_max <= TARGET_MAX)
    elif sign_mismatch is not None:
        feasible = bool(sign_mismatch <= 0.05 and (field_rmse is not None and field_rmse <= 0.15))
    return {
        "surface_rms": surface_rms, "surface_max": surface_max, "normal_mean_deg": normal_mean,
        "field_rmse": field_rmse, "sign_mismatch_fraction": sign_mismatch,
        "val_surface_points": int(len(P_s)), "val_uniform_points": int(len(P_u)),
        "val_score": score, "feasible": feasible,
        "raw_bytes": int(raw["raw_bytes"]), "zlib_bytes": int(raw["zlib_bytes"]),
        "parameter_count": int(raw["parameter_count"]),
        "ops_estimate": model_or_obj.ops_estimate(),
    }


def _pareto_front(candidates: Dict[str, Dict[str, Any]], keys: Sequence[Tuple[str, str]] = (("val_score", "min"), ("raw_bytes", "min"))) -> List[str]:
    """Non-dominated candidates over requested (metric, direction) keys."""
    names = list(candidates.keys())
    front = []
    for a in names:
        dominated = False
        for b in names:
            if a == b:
                continue
            ca = candidates[a]; cb = candidates[b]
            le_all = True; lt_any = False
            for key, direction in keys:
                va = ca.get(key); vb = cb.get(key)
                if va is None or vb is None:
                    continue
                if direction == "min":
                    if vb > va + 1e-12:
                        le_all = False; break
                    if vb < va - 1e-12:
                        lt_any = True
                else:
                    if vb < va - 1e-12:
                        le_all = False; break
                    if vb > va + 1e-12:
                        lt_any = True
            if le_all and lt_any:
                dominated = True; break
        if not dominated:
            front.append(a)
    return sorted(front)


def fit_region_candidates(split: Dict[str, Any], region_id: str, bbox,
                          candidate_families: Optional[Sequence[str]] = None,
                          part: str = "val") -> Dict[str, Any]:
    fn = split["_fn"]
    lo, hi = np.asarray(bbox[0], dtype=np.float64), np.asarray(bbox[1], dtype=np.float64)
    candidates: Dict[str, Dict[str, Any]] = {}
    models: Dict[str, UniversalRepresentation] = {}
    archive = []
    families = list(candidate_families or ["analytic_sphere", "local_taylor", "local_taylor_fine", "compact_rbf"])
    # surface points for analytic candidate and validation
    Sfit = np.asarray(split["surface_fit"]["P"], dtype=np.float64)
    inside = np.all((Sfit >= lo[None, :] - 0.02) & (Sfit <= hi[None, :] + 0.02), axis=1)
    S_reg = Sfit[inside]

    def register(name: str, rep: UniversalRepresentation, compile_sec: float):
        met = _candidate_metrics_multi(rep, split, bbox, part=part)
        predicted_cost = float(met["ops_estimate"].get("estimated_flops_per_eval") or 0.0)
        met.update({"family": rep.family, "variant": rep.variant,
                    "region_id": region_id, "compile_sec": float(compile_sec),
                    "predicted_exec_cost": predicted_cost, "boundary_risk": "unknown"})
        candidates[name] = met; models[name] = rep
        archive.append({"candidate": name, **met})

    if "analytic_sphere" in families:
        rep = _fit_sphere_candidate(S_reg)
        if rep is not None:
            register("analytic_sphere", rep, 0.001)
    if "local_taylor" in families:
        t0 = time.perf_counter()
        try:
            rep = LocalTaylorField.fit(fn, region_id, (lo, hi), cells=(2, 2, 2), degree=3)
            register("local_taylor", rep, time.perf_counter() - t0)
        except Exception as exc:
            archive.append({"candidate": "local_taylor", "error": f"{type(exc).__name__}: {exc}"})
    if "local_taylor_fine" in families:
        t0 = time.perf_counter()
        try:
            rep = LocalTaylorField.fit(fn, region_id, (lo, hi), cells=(3, 3, 3), degree=3)
            register("local_taylor_fine", rep, time.perf_counter() - t0)
        except Exception as exc:
            archive.append({"candidate": "local_taylor_fine", "error": f"{type(exc).__name__}: {exc}"})
    if "compact_rbf" in families:
        t0 = time.perf_counter()
        try:
            rep = _fit_local_rbf_adapter(fn, region_id, (lo, hi))
            register("compact_rbf", rep, time.perf_counter() - t0)
        except Exception as exc:
            archive.append({"candidate": "compact_rbf", "error": f"{type(exc).__name__}: {exc}"})
    # validation-constrained selection: feasible candidates -> min bytes then val_score; else min val_score
    feasible = [k for k, v in candidates.items() if v["feasible"]]
    if feasible:
        chosen = min(feasible, key=lambda k: (candidates[k]["zlib_bytes"], candidates[k]["val_score"], k))
        rule = "validation_feasible_min_complete_bytes"
    elif candidates:
        chosen = min(candidates, key=lambda k: (candidates[k]["val_score"], candidates[k]["zlib_bytes"], k))
        rule = "no_validation_feasible_min_val_score"
    else:
        chosen = None; rule = "no_candidate_fitted"
    front = _pareto_front(candidates) if candidates else []
    return {"region_id": region_id, "bbox_min": lo.tolist(), "bbox_max": hi.tolist(),
            "candidates": candidates, "candidate_archive": archive,
            "pareto_front": front, "chosen": chosen, "selection_rule": rule,
            "chosen_measurement": candidates[chosen] if chosen else None,
            "chosen_candidate": chosen, "models": models}


def _partition_links(regions_meta: List[Dict[str, Any]], grid: Tuple[int, int, int]) -> List[Dict[str, Any]]:
    nx, ny, nz = grid
    by_idx = {}
    for r in regions_meta:
        ix, iy, iz = r["grid_index"]; by_idx[(ix, iy, iz)] = r["region_id"]
    links = []
    for (ix, iy, iz), rid in by_idx.items():
        for axis, (dx, dy, dz) in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
            j = (ix + dx, iy + dy, iz + dz)
            if j in by_idx:
                links.append({"a": rid, "b": by_idx[j], "kind": "volume_volume_partition", "axis": axis,
                              "contract": {"positional_tolerance": 0.025, "normal_deg_tolerance": 18.0,
                                           "sign_consistency": True, "value_tolerance": 0.03, "watertight": False}})
    return links


def build_auto_partition_object(split: Dict[str, Any], shape_name: str, grid: Tuple[int, int, int] = (2, 1, 2),
                                bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
                                candidate_families: Optional[Sequence[str]] = None,
                                part: str = "val") -> Dict[str, Any]:
    t0 = time.perf_counter()
    lo = list(bounds[0]) if bounds else [-DOMAIN_HALF] * 3
    hi = list(bounds[1]) if bounds else [DOMAIN_HALF] * 3
    nx, ny, nz = grid
    regions = []; region_records = []; selection_counts: Dict[str, int] = {}
    total_candidates = 0; total_front = 0; total_candidate_seconds = 0.0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                c0, c1 = _cell_bounds(lo, hi, grid, ix, iy, iz)
                rid = f"r_{ix}_{iy}_{iz}"
                sel = fit_region_candidates(split, rid, (c0, c1), candidate_families=candidate_families, part=part)
                total_candidate_seconds += sum(float(v.get("compile_sec", 0.0) or 0.0) for v in sel["candidates"].values())
                total_candidates += len(sel["candidates"])
                total_front += len(sel["pareto_front"])
                if sel["chosen"] is None:
                    continue
                rep = sel["models"][sel["chosen"]]
                reg = SpatialRegion(
                    region_id=rid, representation=rep, bbox_min=c0, bbox_max=c1, role="volume",
                    priority=0, label=sel["chosen"],
                    boundary_contract={"positional_tolerance": 0.025, "normal_deg_tolerance": 18.0,
                                       "sign_consistency": True, "value_tolerance": 0.03, "watertight": False},
                    metadata={"region_index": len(regions), "selection_rule": sel["selection_rule"],
                              "selected_candidate": sel["chosen"],
                              "selected_family": rep.family, "candidate_families": list(sel["candidates"].keys()),
                              "pareto_front": sel["pareto_front"],
                              "selected_val_score": sel["chosen_measurement"]["val_score"],
                              "selected_val_bytes": sel["chosen_measurement"]["zlib_bytes"],
                              "window_compile_sec": sel["chosen_measurement"]["compile_sec"]})
                regions.append(reg)
                region_records.append(sel)
                selection_counts[rep.family] = selection_counts.get(rep.family, 0) + 1
    # only links between existing regions
    existing_ids = {r.region_id for r in regions}
    links = []
    cells_meta = [{"region_id": r.region_id, "grid_index": r.metadata.get("grid_index")} for r in regions]
    # recompute grid_index via region id
    idx_map = {}
    for r in regions:
        parts = r.region_id.split("_")
        if len(parts) == 4:
            idx_map[(int(parts[1]), int(parts[2]), int(parts[3]))] = r
    for (ix, iy, iz), ra in idx_map.items():
        for axis, delta in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
            j = (ix + delta[0], iy + delta[1], iz + delta[2])
            if j in idx_map:
                rb = idx_map[j]
                links.append({"a": ra.region_id, "b": rb.region_id, "kind": "volume_volume_partition",
                              "axis": axis,
                              "contract": {"positional_tolerance": 0.025, "normal_deg_tolerance": 18.0,
                                           "sign_consistency": True, "value_tolerance": 0.03, "watertight": False}})
    obj = UniversalObject(shape_name + "_auto_partition", regions, links=links, composition="partition",
                          bounds=(lo, hi), metadata={
                              "pipeline": "auto_region_selection", "grid": list(grid),
                              "selection_rule": "validation_feasible_min_complete_bytes",
                              "candidate_families": list(candidate_families or ["analytic_sphere", "local_taylor", "local_taylor_fine", "compact_rbf"]),
                              "selection_counts": selection_counts,
                              "candidate_count": total_candidates,
                              "pareto_records": total_front,
                          })
    return {"object": obj, "regions": region_records, "selection_counts": selection_counts,
            "candidate_count": total_candidates, "pareto_records": total_front,
            "fit_wall_sec": time.perf_counter() - t0, "candidate_fit_sec": total_candidate_seconds,
            "grid": list(grid)}


def optimize_region_vs_global(candidates: Dict[str, Any], global_best: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compare region-level selection against global single-representation alternatives."""
    region_errors = [c.get("chosen_measurement", {}).get("val_score") for c in candidates.get("regions", []) if c.get("chosen")]
    return {
        "regions": len(candidates.get("regions", [])),
        "selection_counts": candidates.get("selection_counts", {}),
        "mean_region_val_score": float(np.mean(region_errors)) if region_errors else None,
        "candidate_count": candidates.get("candidate_count"),
        "pareto_records": candidates.get("pareto_records"),
        "global_best": global_best,
    }
