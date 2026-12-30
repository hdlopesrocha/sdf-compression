#!/usr/bin/env python3
"""Structure-aware LOD, interpolation validation and region-policy helpers."""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import sdf_grammar as sg
from residual_analysis import ResidualHierarchy, ResidualNode, _quad_basis


def copy_hierarchy(h: ResidualHierarchy) -> ResidualHierarchy:
    out = ResidualHierarchy(h.root.center.copy(), h.root.half, blend=h.blend,
                            max_depth=h.max_depth, quant_bits=h.quant_bits)
    out.node_count = h.node_count

    def cp(src: ResidualNode, depth: int) -> ResidualNode:
        nd = ResidualNode(src.center.copy(), src.half, src.depth, src.octant)
        nd.coef = src.coef.copy(); nd.points = src.points; nd.rms = src.rms
        for o, c in src.children.items():
            if c.depth <= depth:
                nd.children[o] = cp(c, depth)
        return nd
    out.root = cp(h.root, h.max_depth)
    out.fit_rms = h.fit_rms
    return out


def truncate_hierarchy(h: ResidualHierarchy, max_depth: int) -> ResidualHierarchy:
    cp = copy_hierarchy(h)

    def prune(nd: ResidualNode):
        if nd.depth >= max_depth:
            nd.children = {}
        for c in list(nd.children.values()):
            prune(c)
    prune(cp.root)
    return cp


def build_program_prefix(primitive_result: Dict[str, Any], n_terms: int) -> Optional[sg.Program]:
    items = primitive_result.get("items", [])
    if not items or n_terms <= 0:
        return None
    pb = sg.ProgramBuilder()
    root = None
    for it in items[:n_terms]:
        node = pb.primitive(it["op"], it["params"])
        if root is None:
            root = node
        else:
            bop = it.get("bool_op", "union")
            if bop in sg.COMBINE_K_PARAM:
                root = pb.combine(bop, root, node, max(float(it.get("k", 0.03)), 1e-4))
            else:
                root = pb.combine(bop, root, node)
    return pb.build(root)


def lod_field_metrics(base_eval: Callable, hier: Optional[ResidualHierarchy],
                      P: np.ndarray, V: np.ndarray, S: np.ndarray) -> Dict[str, Any]:
    pred = base_eval(P) + (hier.eval(P) if hier is not None else 0.0)
    surf = base_eval(S) + (hier.eval(S) if hier is not None else 0.0)
    err = pred - V
    return {
        "field_rmse": float(np.sqrt(np.mean(err ** 2))),
        "field_max": float(np.max(np.abs(err))),
        "surface_rmse": float(np.sqrt(np.mean(surf ** 2))),
        "surface_max": float(np.max(np.abs(surf))),
        "bytes_residual": int(hier.to_bytes()) if hier is not None else 0,
        "residual_nodes": int(hier.node_breakdown()["nodes"]) if hier is not None else 0,
        "residual_max_depth": int(hier.node_breakdown()["max_depth"]) if hier is not None else 0,
    }


def validate_lod_interpolation(level_evals: Sequence[Callable[[np.ndarray], np.ndarray]],
                               P: np.ndarray, V: np.ndarray,
                               grid_points: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Evaluate continuous linear interpolation between every adjacent LOD pair."""
    rows = []
    nonfinite = 0
    for li in range(len(level_evals) - 1):
        fa = level_evals[li](P); fb = level_evals[li + 1](P)
        pair = []
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            f = (1.0 - t) * fa + t * fb
            nonfinite += int(np.sum(~np.isfinite(f)))
            err = f - V
            pair.append({"t": t, "field_rmse": float(np.sqrt(np.mean(err ** 2))),
                         "field_max": float(np.max(np.abs(err)))})
        entry = {"pair": [li, li + 1], "samples": pair,
                 "midpoint_field_rmse": pair[2]["field_rmse"],
                 "midpoint_field_max": pair[2]["field_max"]}
        if grid_points is not None:
            ga = level_evals[li](grid_points); gb = level_evals[li + 1](grid_points)
            gm = 0.5 * (ga + gb)
            entry["midpoint_negative_fraction"] = float(np.mean(gm < 0.0))
            entry["midpoint_abs_mean"] = float(np.mean(np.abs(gm)))
            entry["nan_inf_count"] = int(np.sum(~np.isfinite(ga)) + np.sum(~np.isfinite(gb)) + np.sum(~np.isfinite(gm)))
        rows.append(entry)
    return {"pairs": rows, "nonfinite_count": nonfinite,
            "all_pairs_finite": bool(nonfinite == 0),
            "max_midpoint_field_rmse": float(max([r["midpoint_field_rmse"] for r in rows], default=0.0))}


def build_lod_levels(primitive_result: Dict[str, Any], base_program: sg.Program,
                     hierarchy: Optional[ResidualHierarchy],
                     data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Construct progressive structural LOD levels and evaluate them."""
    levels: List[Dict[str, Any]] = []
    Pval = data["field_val_P"]; Vval = data["field_val_V"]; S = data["surface_val"]
    # Coarse structural simplification: single highest-coverage primitive if the
    # primitive program has multiple terms.
    items = primitive_result.get("items", [])
    if len(items) >= 2:
        coarse = build_program_prefix(primitive_result, 1)
        if coarse is not None:
            m = lod_field_metrics(coarse.eval, None, Pval, Vval, S)
            levels.append({"name": "L0_coarse_structure", "program": coarse, "hierarchy": None,
                           "base_bytes": len(sg.serialize_program(coarse)), **m})
    m_base = lod_field_metrics(base_program.eval, None, Pval, Vval, S)
    levels.append({"name": "L_structure_only", "program": base_program, "hierarchy": None,
                   "base_bytes": len(sg.serialize_program(base_program)), **m_base})
    if hierarchy is not None:
        max_d = hierarchy.node_breakdown()["max_depth"]
        for d in range(0, max_d + 1):
            hd = truncate_hierarchy(hierarchy, d)
            m = lod_field_metrics(base_program.eval, hd, Pval, Vval, S)
            levels.append({"name": f"L_residual_depth{d}", "program": base_program,
                           "hierarchy": hd, "base_bytes": len(sg.serialize_program(base_program)), **m})
    # sort by total bytes (progressive storage order) while keeping structure-only first
    for lv in levels:
        lv["total_bytes"] = lv["base_bytes"] + lv["bytes_residual"]
    return levels


def region_policy_summary(shape: Any, data: Dict[str, Any], base_program: sg.Program,
                          segmentation: Dict[str, Any],
                          repetition: Optional[Dict[str, Any]] = None,
                          symmetry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compare per-region options: recurrence/reuse/symmetry/local residual/split."""
    decisions = []
    Ptr = data["field_train_P"]; Vtr = data["field_train_V"]
    base_pred = base_program.eval(Ptr)
    base_err = Vtr - base_pred
    n_rep_groups = sum(1 for g in (repetition.get("groups", []) if repetition else []) if g.get("count", 0) >= 2)
    has_sym = bool(symmetry and (symmetry.get("reflections") or symmetry.get("rotations")))
    for leaf in segmentation["leaves"]:
        pts = leaf["points"]
        # region bounds expanded slightly
        lo = pts.min(axis=0) - 0.05; hi = pts.max(axis=0) + 0.05
        mask = np.all((Ptr >= lo[None, :]) & (Ptr <= hi[None, :]), axis=1)
        count = int(np.sum(mask))
        action = "inherit_structure"
        err_before = float(np.sqrt(np.mean(base_err[mask] ** 2))) if count else 0.0
        err_after = err_before
        if count >= 12:
            P = Ptr[mask]
            center = 0.5 * (P.min(axis=0) + P.max(axis=0))
            half = np.maximum(0.5 * (P.max(axis=0) - P.min(axis=0)), 0.05)
            u = (P - center[None, :]) / half[None, :]
            A = _quad_basis(u)
            target = base_err[mask]
            try:
                coef, *_ = np.linalg.lstsq(A, target, rcond=None)
                pred = A @ coef
                err_after = float(np.sqrt(np.mean((target - pred) ** 2)))
            except Exception:
                err_after = err_before
            if err_before > 0.003 and err_after < 0.80 * err_before:
                action = "local_quadratic_residual"
            elif n_rep_groups >= 1:
                action = "reuse_repeated_definition"
            elif has_sym:
                action = "reuse_symmetry_or_inherit"
            elif err_before > 0.02 and leaf["stats"]["points"] > 40:
                action = "subdivide"
        else:
            if n_rep_groups >= 1:
                action = "reuse_repeated_definition"
            elif has_sym:
                action = "reuse_symmetry_or_inherit"
        decisions.append({
            "leaf_id": leaf["id"], "points_inside": count,
            "base_field_rmse": err_before, "local_quad_rmse": err_after,
            "action": action,
            "local_quad_bytes": 28 if action == "local_quadratic_residual" else 0,
        })
    counts: Dict[str, int] = {}
    for d in decisions:
        counts[d["action"]] = counts.get(d["action"], 0) + 1
    return {"decisions": decisions, "action_counts": counts,
            "leaf_count": len(decisions)}
