#!/usr/bin/env python3
"""Residual-guided structural discovery and local residual hierarchies.

Implements:
  * residual spatial analysis and missing-primitive proposals (union/subtract/
    intersect validation on independent field samples);
  * a bonded octree additive residual hierarchy with C1 smoothstep octant
    activation weights and per-node quadratic polynomial residuals, quantized
    storage accounting and decoded evaluation;
  * comparison of residual-only vs structure+residual at fixed budgets.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import sdf_grammar as sg
import primitive_discovery as pd
import structural_segmentation as ss


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _quad_basis(u: np.ndarray) -> np.ndarray:
    return np.stack([
        np.ones(len(u)), u[:, 0], u[:, 1], u[:, 2],
        u[:, 0] ** 2, u[:, 0] * u[:, 1], u[:, 0] * u[:, 2],
        u[:, 1] ** 2, u[:, 1] * u[:, 2], u[:, 2] ** 2,
    ], axis=1)


def _quad_deriv(u: np.ndarray, coef: np.ndarray) -> np.ndarray:
    # derivative wrt local coordinate u (not world p)
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    c0, c1, c2, c3, c4, c5, c6, c7, c8, c9 = coef
    return np.stack([
        c1 + 2 * c4 * x + c5 * y + c6 * z,
        c2 + c5 * x + 2 * c7 * y + c8 * z,
        c3 + c6 * x + c8 * y + 2 * c9 * z,
    ], axis=1)


class ResidualNode:
    __slots__ = ("center", "half", "coef", "children", "depth", "octant", "points", "rms")

    def __init__(self, center: np.ndarray, half: float, depth: int = 0, octant: int = 0):
        self.center = np.asarray(center, dtype=np.float64)
        self.half = float(half)
        self.coef = np.zeros(10, dtype=np.float64)
        self.children: Dict[int, "ResidualNode"] = {}
        self.depth = depth
        self.octant = octant
        self.points = 0
        self.rms = 0.0


class ResidualHierarchy:
    def __init__(self, root_center: np.ndarray, root_half: float,
                 blend: float = 0.10, max_depth: int = 3, quant_bits: int = 16):
        self.root = ResidualNode(root_center, root_half, 0, 0)
        self.blend = float(blend)
        self.max_depth = int(max_depth)
        self.quant_bits = int(quant_bits)
        self.node_count = 1
        self.fit_rms = float("inf")

    def eval(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        out = np.zeros(len(P), dtype=np.float64)
        w0 = np.ones(len(P), dtype=np.float64)

        def rec(node: ResidualNode, Q: np.ndarray, weights: np.ndarray):
            if len(Q) == 0:
                return
            u = (Q - node.center[None, :]) / node.half
            poly = _quad_basis(u) @ node.coef
            out_slice = weights * poly
            # accumulate into global out; Q subset indices tracking required.
            # We instead use an index array attached via closure; see below.
        # index-aware recursion
        idx_all = np.arange(len(P))

        def rec_idx(node: ResidualNode, idx: np.ndarray, weights: np.ndarray):
            if len(idx) == 0:
                return
            Q = P[idx]
            u = (Q - node.center[None, :]) / node.half
            poly = _quad_basis(u) @ node.coef
            out[idx] += weights * poly
            if not node.children:
                return
            # smoothstep partition around parent cell midplanes
            t = _smoothstep((u + self.blend) / (2.0 * self.blend))
            # octant bits: x=bit0 (0 negative,1 positive), y=bit1, z=bit2
            for octant, child in node.children.items():
                sx = 1.0 if (octant & 1) else -1.0
                sy = 1.0 if (octant & 2) else -1.0
                sz = 1.0 if (octant & 4) else -1.0
                wx = t[:, 0] if sx > 0 else (1.0 - t[:, 0])
                wy = t[:, 1] if sy > 0 else (1.0 - t[:, 1])
                wz = t[:, 2] if sz > 0 else (1.0 - t[:, 2])
                wc = weights * wx * wy * wz
                mask = wc > 1e-7
                if np.any(mask):
                    rec_idx(child, idx[mask], wc[mask])

        rec_idx(self.root, idx_all, w0)
        return out

    def eval_with_grad(self, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # The local residual hierarchy is additive; analytic/numeric gradient
        # is provided through central differences of the decoded hierarchy
        # (used only for prototype normal metrics and tests).
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        v = self.eval(P)
        h = 1e-5
        g = np.zeros_like(P)
        for j in range(3):
            d = np.zeros(3); d[j] = h
            g[:, j] = (self.eval(P + d) - self.eval(P - d)) / (2 * h)
        return v, g

    def to_bytes(self, quant_bits: Optional[int] = None) -> int:
        qb = self.quant_bits if quant_bits is None else quant_bits
        n = 0

        def count(nd: ResidualNode):
            nonlocal n
            n += 1
            for c in nd.children.values():
                count(c)
        count(self.root)
        coeff_bytes = 2 if qb <= 16 else 4
        return 24 + 16 + n * (8 + 10 * coeff_bytes)

    def node_breakdown(self) -> Dict[str, Any]:
        n_nodes = 0; n_leaves = 0; depths = []

        def walk(nd):
            nonlocal n_nodes, n_leaves
            n_nodes += 1; depths.append(nd.depth)
            if not nd.children:
                n_leaves += 1
            for c in nd.children.values():
                walk(c)
        walk(self.root)
        return {"nodes": n_nodes, "leaves": n_leaves, "max_depth": max(depths) if depths else 0,
                "bytes": self.to_bytes(), "quant_bits": self.quant_bits,
                "root_half": self.root.half, "blend": self.blend}


def _fit_node_coeffs(P: np.ndarray, target: np.ndarray, weights: np.ndarray,
                     center: np.ndarray, half: float, blend_weight_fn=None) -> np.ndarray:
    u = (P - center[None, :]) / half
    B = _quad_basis(u)
    w = weights if blend_weight_fn is None else weights * blend_weight_fn(u)
    A = B * w[:, None]
    # mild ridge for stability when a child has few points
    AtA = A.T @ A + 1e-8 * np.eye(10)
    Atr = A.T @ target
    try:
        coef = np.linalg.solve(AtA, Atr)
    except Exception:
        coef = np.linalg.lstsq(A, target, rcond=None)[0]
    return np.asarray(coef, dtype=np.float64)


def fit_local_residual_hierarchy(base_fn, reference_fn, bounds_min: np.ndarray,
                                 bounds_max: np.ndarray, training_points: np.ndarray,
                                 max_depth: int = 3, max_nodes: int = 31,
                                 target_rms: float = 0.006,
                                 quant_bits: int = 16, blend: float = 0.10,
                                 min_points: int = 20) -> ResidualHierarchy:
    """Fit a bounded octree residual hierarchy to ref - base on training points."""
    P = np.asarray(training_points, dtype=np.float64)
    ref_v = np.asarray(reference_fn(P), dtype=np.float64)
    base_v = np.asarray(base_fn(P), dtype=np.float64)
    residual = ref_v - base_v
    center = 0.5 * (bounds_min + bounds_max)
    half = float(np.max(0.5 * (bounds_max - bounds_min)))
    h = ResidualHierarchy(center, half, blend=blend, max_depth=max_depth, quant_bits=quant_bits)
    root = h.root
    root.coef = _fit_node_coeffs(P, residual, np.ones(len(P)), center, half)
    root.points = len(P)
    fit = h.eval(P)
    root.rms = float(np.sqrt(np.mean(fit ** 2)))
    h.fit_rms = root.rms
    # BFS/priority splitting by residual energy
    active_nodes = [root]
    current_pred = fit.copy()
    while h.node_count + 8 <= max_nodes and active_nodes:
        # compute per-node error contributions / choose worst node
        best = None; best_err = -1.0
        for nd in active_nodes:
            if nd.depth >= max_depth or nd.points < min_points:
                continue
            # evaluate weighted residual within this node cell using current hierarchy
            # restrict to training points whose dominant octant is this node
            u = (P - nd.center[None, :]) / nd.half
            inside = np.all(np.abs(u) <= 1.0 + 1e-9, axis=1)
            # use points near the node interior (roughly assigned)
            cnt = int(np.sum(inside))
            if cnt < min_points:
                continue
            # err sample from existing node rms; choose highest weighted energy
            err = nd.rms * math.sqrt(float(nd.points))
            if err > best_err:
                best_err = err; best = nd
        if best is None or best.rms <= target_rms or h.node_count + 8 > max_nodes:
            break
        # split best node into octants
        parent = best
        children = {}
        # weights for fitting child residual given parent contribution already in
        # current_pred: target = full residual minus existing contributions
        # compute predicted contribution from current hierarchy at training points
        pred = h.eval(P)
        target_rem = residual - pred
        split_ok = True
        total_energy_reduction = 0.0
        old_rms_sq = 0.0
        new_rms_sq = 0.0
        # For each octant, fit child on points with activation weight > threshold
        u_parent = (P - parent.center[None, :]) / parent.half
        t = _smoothstep((u_parent + h.blend) / (2.0 * h.blend))
        new_nodes = {}
        for octant in range(8):
            sx = 1.0 if (octant & 1) else -1.0
            sy = 1.0 if (octant & 2) else -1.0
            sz = 1.0 if (octant & 4) else -1.0
            child_center = parent.center + 0.5 * parent.half * np.array([sx, sy, sz])
            child_half = 0.5 * parent.half
            wx = t[:, 0] if sx > 0 else (1.0 - t[:, 0])
            wy = t[:, 1] if sy > 0 else (1.0 - t[:, 1])
            wz = t[:, 2] if sz > 0 else (1.0 - t[:, 2])
            w_oct = wx * wy * wz
            # into child cell? activation is nonzero mostly in octant; restrict
            in_cell = np.all(np.abs((P - child_center[None, :]) / child_half) <= 1.05, axis=1)
            active = (w_oct > 0.02) & in_cell
            if int(np.sum(active)) < min_points:
                continue
            nav = int(np.sum(active))
            # Fit coefficients on active points with design weighted by w_oct
            u_c = (P[active] - child_center[None, :]) / child_half
            Bc = _quad_basis(u_c)
            # target residual not removed by parent + previous existing tree
            # Use current target_rem plus contribution of parent? h.eval includes
            # parent already, so target_rem is residual after all current nodes.
            # Child adds new contribution w_oct * poly; fit to target_rem.
            A = Bc * w_oct[active, None]
            try:
                coef = np.linalg.solve(A.T @ A + 1e-8 * np.eye(10), A.T @ target_rem[active])
            except Exception:
                split_ok = False; break
            child = ResidualNode(child_center, child_half, parent.depth + 1, octant)
            child.coef = coef
            child.points = nav
            new_nodes[octant] = child
        if not split_ok or not new_nodes:
            break
        parent.children = new_nodes
        h.node_count += len(new_nodes)
        # evaluate new hierarchy and compare global fit improvement
        new_fit = h.eval(P)
        new_rms = float(np.sqrt(np.mean((residual - new_fit) ** 2)))
        if new_rms >= h.fit_rms - 1e-5:
            parent.children = {}
            h.node_count -= len(new_nodes)
            break
        # update per-node rms for children and activate them
        for octant, child in new_nodes.items():
            child.rms = float(np.sqrt(np.mean((residual[np.all(np.abs((P - child.center[None, :]) / child.half) <= 1.0, axis=1)] - new_fit[np.all(np.abs((P - child.center[None, :]) / child.half) <= 1.0, axis=1)]) ** 2))) if np.any(np.all(np.abs((P - child.center[None, :]) / child.half) <= 1.0, axis=1)) else 0.0
        active_nodes.remove(parent)
        active_nodes.extend(new_nodes.values())
        h.fit_rms = new_rms
        if new_rms <= target_rms:
            break
    # Quantize coefficients to declared storage precision and keep decoded values
    if quant_bits == 16:
        def quant_node(nd):
            nd.coef = np.asarray(nd.coef, dtype=np.float16).astype(np.float64)
            for c in nd.children.values():
                quant_node(c)
    elif quant_bits == 8:
        def quant_node(nd):
            scale = max(float(np.max(np.abs(nd.coef))), 1e-6) / 127.0
            nd.coef = np.round(nd.coef / scale).astype(np.float64) * scale
            for c in nd.children.values():
                quant_node(c)
    quant_node(root)
    h.fit_rms = float(np.sqrt(np.mean((residual - h.eval(P)) ** 2)))
    return h


def propose_missing_primitive(shape: Any, base_program: sg.Program,
                              data: Dict[str, Any], threshold: float = 0.04,
                              refine: bool = True) -> Dict[str, Any]:
    """Analyse residual distribution and propose a primitive structural correction."""
    P = data["field_train_P"]; ref_v = data["field_train_V"]
    base_v = base_program.eval(P)
    res = ref_v - base_v
    absr = np.abs(res)
    high = absr > max(threshold, float(np.percentile(absr, 75)))
    if int(np.sum(high)) < 8:
        high = absr > float(np.percentile(absr, 85))
    P_hi = P[high]
    V_hi = ref_v[high]
    # cluster high-residual points deterministically into up to 2 spatial clusters
    rng = np.random.default_rng(4401)
    from geometry_features import estimate_curvature
    surf_P = data["surface_train"]; surf_N = data["normals_train"]
    # focus on surface points near high-residual region (or sign mismatches)
    base_surf = base_program.eval(surf_P)
    ref_surf = shape.value(surf_P)
    # high residual surface points indicate missing geometry at the surface;
    # also use residual-field sign errors (reference and base disagree)
    sign_err = (base_surf * ref_surf) < 0.0
    surf_resid = np.abs(ref_surf - base_surf)
    focus_mask = sign_err | (surf_resid > threshold)
    if int(np.sum(focus_mask)) < 8:
        focus_mask = surf_resid >= float(np.percentile(surf_resid, 80))
    P_focus = surf_P[focus_mask]; N_focus = surf_N[focus_mask]
    # split focus into 2 clusters by position via kmeans on P/scale
    if len(P_focus) >= 16:
        X = P_focus / max(float(np.std(surf_P)), 1e-6)
        # deterministic two-center kmeans from extremes
        i0 = int(np.argmax(np.sum((X - X.mean(axis=0)) ** 2, axis=1)))
        d2 = np.sum((X - X[i0]) ** 2, axis=1)
        i1 = int(np.argmax(d2))
        c0, c1 = X[i0].copy(), X[i1].copy()
        lab = np.zeros(len(X), dtype=np.int32)
        for _ in range(10):
            dist0 = np.sum((X - c0) ** 2, axis=1); dist1 = np.sum((X - c1) ** 2, axis=1)
            lab = (dist1 < dist0).astype(np.int32)
            if np.any(lab == 0): c0 = X[lab == 0].mean(axis=0)
            if np.any(lab == 1): c1 = X[lab == 1].mean(axis=0)
        clusters = []
        for j in range(2):
            m = lab == j
            if int(np.sum(m)) >= 8:
                clusters.append({"points": P_focus[m], "normals": N_focus[m],
                                 "center": P_focus[m].mean(axis=0).tolist(),
                                 "count": int(np.sum(m)),
                                 "mean_residual": float(np.mean(np.abs(ref_surf[focus_mask][m] - base_surf[focus_mask][m])))})
    else:
        clusters = [{"points": P_focus, "normals": N_focus, "center": P_focus.mean(axis=0).tolist(),
                     "count": int(len(P_focus)),
                     "mean_residual": float(np.mean(np.abs(ref_surf[focus_mask] - base_surf[focus_mask])))}]
    proposals = []
    field_val_P = data["field_val_P"]; field_val_V = data["field_val_V"]
    for ci, cl in enumerate(clusters[:2]):
        match = pd.discover_primitive_match(shape, cl["points"], cl["normals"],
                                            families=pd.PRIMITIVE_FAMILIES, refine=refine,
                                            top_refine=1)
        if match is None:
            continue
        for bop in ("union", "subtract", "intersect"):
            pb = sg.ProgramBuilder(definitions=list(base_program.definitions))
            memo = {}
            def rebuild(nid):
                if nid in memo: return memo[nid]
                nd = base_program.nodes[nid]
                if nd.kind == "const": out = pb.const(nd.params[0])
                elif nd.kind == "primitive": out = pb.primitive(nd.op, nd.params)
                elif nd.kind == "combine":
                    out = pb.combine(nd.op, rebuild(nd.children[0]), rebuild(nd.children[1]),
                                     float(nd.params[0]) if nd.params else None)
                elif nd.kind == "transform": out = pb.transform(nd.op, rebuild(nd.children[0]), nd.params)
                elif nd.kind == "residual":
                    p = nd.params; out = pb.residual(rebuild(nd.children[0]), p[0:3], p[3:6], p[6], p[7:17])
                elif nd.kind == "call": out = pb.call(int(nd.def_id), nd.args, nd.xform)
                else: raise ValueError(nd.kind)
                memo[nid] = out; return out
            root = rebuild(base_program.root)
            prim = pb.primitive(match["op"], match["params"])
            root = pb.combine(bop, root, prim)
            cand = sg.Program(pb.nodes, root, list(base_program.definitions))
            val_pred = cand.eval(field_val_P)
            val_rmse = float(np.sqrt(np.mean((val_pred - field_val_V) ** 2)))
            val_surf = cand.eval(data["surface_val"])
            surf_rmse = float(np.sqrt(np.mean(val_surf ** 2)))
            proposals.append({
                "cluster_id": ci, "bool_op": bop, "primitive": match["op"],
                "params": list(match["params"]), "surface_fit_rmse": match["surface_rmse"],
                "validation_field_rmse": val_rmse,
                "validation_surface_rmse": surf_rmse,
                "bytes": len(sg.serialize_program(cand)),
                "program": cand,
            })
    proposals.sort(key=lambda x: (x["validation_field_rmse"] + 0.5 * x["validation_surface_rmse"]))
    return {
        "residual_high_fraction": float(np.mean(high)),
        "residual_abs_mean": float(np.mean(absr)),
        "sign_error_fraction_surface": float(np.mean(sign_err)),
        "clusters": [{k: v for k, v in c.items() if k not in ("points", "normals")} for c in clusters],
        "proposals": [{k: v for k, v in p.items() if k != "program"} for p in proposals[:6]],
        "best_proposal": proposals[0] if proposals else None,
    }


def fit_residual_only_and_structure(base_program: sg.Program, shape: Any,
                                    data: Dict[str, Any],
                                    max_depth: int = 3, max_nodes: int = 31,
                                    target_rms: float = 0.006,
                                    quant_bits: int = 16) -> Dict[str, Any]:
    """Compare residual-only and structure+residual hierarchies on the same task."""
    bounds_min = np.asarray(shape.bounds_min, dtype=np.float64)
    bounds_max = np.asarray(shape.bounds_max, dtype=np.float64)
    P_tr = data["field_train_P"]
    P_va = data["field_val_P"]; V_va = data["field_val_V"]
    zero_prog = sg.ProgramBuilder(); zero_prog = zero_prog.build(zero_prog.const(0.0))

    t0 = time.perf_counter()
    res_only = fit_local_residual_hierarchy(
        lambda P: np.zeros(len(P)), shape.value, bounds_min, bounds_max, P_tr,
        max_depth=max_depth, max_nodes=max_nodes, target_rms=target_rms,
        quant_bits=quant_bits,
    )
    t_res = time.perf_counter() - t0

    t0 = time.perf_counter()
    struct_res = fit_local_residual_hierarchy(
        base_program.eval, shape.value, bounds_min, bounds_max, P_tr,
        max_depth=max_depth, max_nodes=max_nodes, target_rms=target_rms,
        quant_bits=quant_bits,
    )
    t_struct = time.perf_counter() - t0

    def metrics(base_eval, hier: ResidualHierarchy):
        pred_va = base_eval(P_va) + hier.eval(P_va)
        err = pred_va - V_va
        surf_pred = base_eval(data["surface_val"]) + hier.eval(data["surface_val"])
        return {
            "validation_field_rmse": float(np.sqrt(np.mean(err ** 2))),
            "validation_field_max": float(np.max(np.abs(err))),
            "validation_surface_rmse": float(np.sqrt(np.mean(surf_pred ** 2))),
            "validation_surface_max": float(np.max(np.abs(surf_pred))),
            "hierarchy": hier.node_breakdown(),
        }
    m_res = metrics(lambda P: np.zeros(len(P)), res_only)
    m_struct = metrics(base_program.eval, struct_res)
    return {
        "residual_only": {**m_res, "fit_rms_train": res_only.fit_rms, "fit_sec": t_res},
        "structure_plus_residual": {**m_struct, "fit_rms_train": struct_res.fit_rms, "fit_sec": t_struct},
        "base_program_bytes": len(sg.serialize_program(base_program)),
        "same_training_points": int(len(P_tr)),
        "quant_bits": int(quant_bits),
    }
