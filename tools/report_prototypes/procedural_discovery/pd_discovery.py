#!/usr/bin/env python3
"""Procedural geometry discovery algorithms for Prompt 15.

Implements genuine offline discovery over the deterministic 25-shape benchmark:
  * automatic primitive/rule discovery with PCA/analytic fits, multi-scale
    k-means segmentation, bounded coordinate refinement and greedy CSG
    union/subtract/intersect/smooth-union assembly;
  * symmetry discovery (read-only Prompt 06 detector adapted to reference
    fields) with symmetry-plane folding into a symmetry_fold program node;
  * repetition discovery and folding of repeated primitives into
    repeat_translate / repeat_radial nodes;
  * symbolic regression (sparse polynomial, Fourier, compact RBF, radial
    spline) via OMP/ridge least-squares with held-out validation selection;
  * recursive kd-tree decomposition synthesizing a primitive per leaf;
  * hybrid procedural+residual correction with compact-support local
    polynomial residual nodes;
  * deterministic optimization (DAG CSE/identity folding + e-graph rewrite).
"""
from __future__ import annotations

import copy
import hashlib
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(HERE), str(ROOT / "tools" / "report_prototypes" / "structure"),
           str(ROOT / "tools" / "report_prototypes" / "information_theory"),
           str(ROOT / "tools" / "report_prototypes" / "universal_geometry"),
           str(ROOT / "tools" / "report_prototypes" / "universal_compiler"),
           str(ROOT / "tools" / "report_prototypes" / "compiler"),
           str(ROOT / "tools" / "report_prototypes" / "multiresolution")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pd_dataset as pdd
import pd_grammar as pg
import pd_egraph as pe
import sdf_grammar as sg
import primitive_discovery as prior_pd
import symmetry_discovery as prior_sym
import metrics_eval as me
import metrics as ugr_metrics  # read-only curvature helper from universal_geometry

PRIMITIVE_OPS = list(sg.PRIMITIVES)
ORIENTED_OPS = ("ellipsoid", "box", "rounded_box", "capsule", "cylinder", "cone", "torus")
TARGET_RMS = 0.025
TARGET_MAX = 0.09


# ---------------------------------------------------------------------------
# Dataset / field helpers
# ---------------------------------------------------------------------------
class ShapeAdapter:
    """Minimal ReferenceShape-compatible adapter for read-only helpers."""
    def __init__(self, name: str, split: Dict[str, Any]):
        self.name = name
        self.value = split["_fn"]
        self.bounds_min = np.full(3, -pdd.DOMAIN_HALF, dtype=np.float64)
        self.bounds_max = np.full(3, pdd.DOMAIN_HALF, dtype=np.float64)
        self.surface_normals = lambda P: _unit_fd(self.value, P)
        self._split = split

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        S = self._split["surface_fit"]["P"]
        idx = rng.integers(0, len(S), size=int(n))
        return np.asarray(S[idx], dtype=np.float64) + rng.normal(scale=2e-4, size=(int(n), 3))


def _unit_fd(fn, P, eps=1.5e-4):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    G = np.zeros_like(P)
    for a in range(3):
        d = np.zeros(3); d[a] = eps
        G[:, a] = (fn(P + d) - fn(P - d)) / (2.0 * eps)
    return G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)


def discovery_cloud(split: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Discovery points: separate fitting cloud + training surface only.
    Never uses validation or test splits."""
    P = np.concatenate([split["surface_fit"]["P"], split["train"]["surface_P"]], axis=0)
    N = np.concatenate([split["surface_fit"]["N"], split["train"]["surface_normal"]], axis=0)
    rng = np.random.default_rng(1501 + len(P))
    if len(P) > 420:
        idx = rng.choice(len(P), size=420, replace=False)
        P, N = P[idx], N[idx]
    return P, N


def _eval_points(split: Dict[str, Any], part: str = "train") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sp = split[part]
    P = np.concatenate([np.asarray(sp["P"], dtype=np.float64),
                        np.asarray(sp["surface_P"], dtype=np.float64)], axis=0)
    V = np.concatenate([np.asarray(sp["V"], dtype=np.float64),
                        np.zeros(len(sp["surface_P"]), dtype=np.float64)], axis=0)
    n_field = len(sp["P"])
    w_field = 0.55 + 2.3 * np.exp(-(np.asarray(sp["V"], dtype=np.float64) / 0.085) ** 2)
    w_surf = np.full(len(sp["surface_P"]), 2.2, dtype=np.float64)
    W = np.concatenate([w_field, w_surf], axis=0)
    return P, V, W


def _safe_eval(prog: pg.ProcProgram, P: np.ndarray) -> np.ndarray:
    try:
        f = prog.evaluate(P)
        if not np.all(np.isfinite(f)):
            return np.full(len(P), 1e3)
        return np.clip(f, -2.0, 2.0)
    except Exception:
        return np.full(len(P), 1e3)


def fast_field_metrics(fn: Callable[[np.ndarray], np.ndarray], split: Dict[str, Any],
                       part: str = "val", with_surface: bool = True) -> Dict[str, Any]:
    sp = split[part]
    P_s = np.asarray(sp["surface_P"], dtype=np.float64)
    P_f = np.asarray(sp["P"], dtype=np.float64)
    V_ref = np.asarray(sp["V"], dtype=np.float64)
    fs_raw = np.asarray(fn(P_s), dtype=np.float64).reshape(-1)
    fs = np.where(np.isfinite(fs_raw), fs_raw, 1e3)
    ff_raw = np.asarray(fn(P_f), dtype=np.float64).reshape(-1)
    ff = np.where(np.isfinite(ff_raw), ff_raw, 1e3)
    out: Dict[str, Any] = {"field_rmse": float(np.sqrt(np.mean((ff - V_ref) ** 2))),
                           "field_mae": float(np.mean(np.abs(ff - V_ref))),
                           "nonfinite": int(np.sum(~np.isfinite(ff_raw)) + np.sum(~np.isfinite(fs_raw)))}
    confident = np.abs(V_ref) >= 0.02
    if np.any(confident):
        out["sign_mismatch"] = float(np.mean((ff[confident] < 0) != (V_ref[confident] < 0)))
    else:
        out["sign_mismatch"] = 0.0
    if with_surface:
        G = np.zeros_like(P_s)
        eps = 1.5e-4
        for a in range(3):
            d = np.zeros(3); d[a] = eps
            G[:, a] = (np.asarray(fn(P_s + d), dtype=np.float64).reshape(-1) -
                       np.asarray(fn(P_s - d), dtype=np.float64).reshape(-1)) / (2.0 * eps)
        G = np.nan_to_num(G, nan=0.0, posinf=0.0, neginf=-1e3)
        gn = np.maximum(np.linalg.norm(G, axis=1), 0.05)
        res = np.abs(fs) / gn
        out["surface_rms"] = float(np.sqrt(np.mean(res ** 2)))
        out["surface_max"] = float(np.max(res))
        out["surface_mean"] = float(np.mean(res))
        out["surface_p95"] = float(np.percentile(res, 95))
    else:
        out["surface_rms"] = float(np.sqrt(np.mean(fs ** 2)))
        out["surface_max"] = float(np.max(np.abs(fs)))
        out["surface_mean"] = float(np.mean(np.abs(fs)))
        out["surface_p95"] = float(np.percentile(np.abs(fs), 95))
    return out


def full_metrics(prog_or_fn, split: Dict[str, Any], part: str = "test",
                 full: bool = True, timing: bool = True) -> Dict[str, Any]:
    fn = prog_or_fn.value_fn() if isinstance(prog_or_fn, pg.ProcProgram) else prog_or_fn
    return me.evaluate_field_fn(fn, split, part=part, full=full, timing=timing)


def program_record(prog: pg.ProcProgram, split: Dict[str, Any], small_asset: bool = True) -> Dict[str, Any]:
    st = prog.stats()
    asset = pg.serialize_asset(prog, prog.metadata or {"name": split.get("name", "shape")})
    import zlib
    return {
        "stats": st,
        "asset_raw_bytes": len(asset),
        "asset_zlib_bytes": len(zlib.compress(asset, 6)),
        "program_sha256": hashlib.sha256(pg.serialize_program(prog)).hexdigest(),
        "asset_sha256": hashlib.sha256(asset).hexdigest(),
        "guarantee_class": prog.guarantee_class(),
        "ops": prog.ops_counts(),
    }


# ---------------------------------------------------------------------------
# Primitive fitting / automatic rule discovery
# ---------------------------------------------------------------------------
def _cluster_surface(P: np.ndarray, N: np.ndarray, k: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    if k <= 1:
        return [(P, N)]
    # use read-only Prompt 06 deterministic k-means on position+normal features
    rng = np.random.default_rng(9001 + seed * 97 + k)
    try:
        curv = None
        labels = prior_pd.kmeans_segment_features(P, N, curv, k, rng)
    except Exception:
        labels = np.arange(len(P)) % k
    out = []
    for j in range(k):
        m = labels == j
        if int(np.sum(m)) >= 8:
            out.append((P[m], N[m]))
    return out


def _cluster_surface_components(P: np.ndarray, N: np.ndarray, radius: float = 0.075,
                                min_points: int = 10) -> List[Tuple[np.ndarray, np.ndarray]]:
    P = np.asarray(P, dtype=np.float64)
    n = len(P)
    if n == 0:
        return []
    # pairwise distances via chunked computation to keep memory bounded
    adj = np.zeros((n, n), dtype=bool)
    for i in range(0, n, 128):
        A = P[i:i + 128]
        d2 = ((A[:, None, :] - P[None, :, :]) ** 2).sum(axis=2)
        adj[i:i + 128] = d2 <= radius * radius
    seen = np.zeros(n, dtype=bool)
    comps = []
    for i in range(n):
        if seen[i]:
            continue
        stack = [i]; seen[i] = True; members = []
        while stack:
            u = stack.pop(); members.append(u)
            for v in np.where(adj[u] & ~seen)[0]:
                seen[v] = True; stack.append(int(v))
        if len(members) >= min_points:
            idx = np.asarray(members, dtype=int)
            comps.append((P[idx], N[idx]))
    return comps


def _cluster_surface_spatial(P: np.ndarray, k: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    if k <= 1:
        return []
    rng = np.random.default_rng(31001 + seed * 53 + k)
    try:
        labels = prior_pd.kmeans_segment_features(P, np.zeros_like(P), None, k, rng)
    except Exception:
        return []
    out = []
    for j in range(k):
        m = labels == j
        if int(np.sum(m)) >= 8:
            out.append((P[m], np.zeros_like(P[m])))
    return out


def _fit_cluster_candidates(shape: ShapeAdapter, Pc: np.ndarray, Nc: np.ndarray,
                            ops: Sequence[str], max_refine: int = 2,
                            refine_budget: int = 50, seed: int = 0) -> List[Dict[str, Any]]:
    if len(Pc) < 8:
        return []
    obj = prior_pd.make_fit_objective(shape, Pc, Nc, max_surf=84, max_probe=40)
    initials = []
    for op in ops:
        try:
            p0 = prior_pd.initial_fit(op, Pc, Nc)
        except Exception:
            p0 = None
        if p0 is None:
            continue
        try:
            loss = float(obj(op, p0))
        except Exception:
            continue
        if math.isfinite(loss):
            initials.append((loss, op, p0))
    if not initials:
        return []
    initials.sort(key=lambda x: x[0])
    out = []
    for rank, (loss0, op, p0) in enumerate(initials[:max_refine]):
        try:
            p1, l1 = prior_pd.refine_primitive(obj, op, p0, passes=2, max_evals=refine_budget)
        except Exception:
            p1, l1 = p0, loss0
        try:
            f, g = sg.primitive_value_grad(op, p1, Pc)
            surv = float(np.sqrt(np.mean(f * f)))
            gn = np.linalg.norm(g, axis=1, keepdims=True)
            cos = np.sum((g / np.maximum(gn, 1e-12)) * Nc, axis=1)
            nerr = float(np.degrees(np.mean(np.arccos(np.clip(cos, -1, 1)))))
        except Exception:
            continue
        out.append({"op": op, "params": tuple(float(x) for x in p1), "loss": float(l1),
                    "cluster_surface_rms": surv, "cluster_normal_deg": nerr,
                    "cluster_points": int(len(Pc))})
    return out


def generate_primitive_candidates(split: Dict[str, Any], seed: int = 0,
                                  allowed_ops: Optional[Sequence[str]] = None,
                                  max_candidates: int = 120,
                                  neural_priority: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    name = split.get("name", "shape")
    shape = ShapeAdapter(name, split)
    ops = list(allowed_ops) if allowed_ops else list(PRIMITIVE_OPS)
    P, N = discovery_cloud(split)
    # deterministic subset for clustering
    rng = np.random.default_rng(3101 + seed * 131)
    if len(P) > 320:
        idx = rng.choice(len(P), size=320, replace=False)
        Pk, Nk = P[idx], N[idx]
    else:
        Pk, Nk = P, N
    candidates: List[Dict[str, Any]] = []
    seen = set()
    raw_candidates = 0
    eval_count = 0
    # Build a deterministic schedule of spatial and feature clustering views.
    cluster_views: List[Tuple[str, int, List[Tuple[np.ndarray, np.ndarray]]]] = []
    cluster_views.append(("global", 1, [(Pk, Nk)]))
    try:
        comp = _cluster_surface_components(Pk, Nk)
    except Exception:
        comp = []
    if len(comp) >= 2:
        cluster_views.append(("components", len(comp), comp))
    for k in (2, 3, 4, 5, 6, 8):
        try:
            cl = _cluster_surface_spatial(Pk, k, seed)
        except Exception:
            cl = []
        if cl:
            cluster_views.append(("spatial", k, cl))
    for k in (2, 3, 4):
        try:
            cl = _cluster_surface(Pk, Nk, k, seed)
        except Exception:
            cl = []
        if cl:
            cluster_views.append(("feature", k, cl))
    for view_idx, (view, k, clusters) in enumerate(cluster_views):
        for ci, (Pc, Nc) in enumerate(clusters):
            if view == "spatial":
                # recover normals for the cluster points from the original cloud
                # by matching coordinates (cheap nearest via dictionary rounding)
                Pc_full = Pc
                # find corresponding normals through nearest point lookup
                d2 = ((Pk[None, :, :] - Pc_full[:, None, :]) ** 2).sum(axis=2)
                nn = np.argmin(d2, axis=1)
                Nc_full = Nk[nn]
            else:
                Pc_full, Nc_full = Pc, Nc
            cand_list = _fit_cluster_candidates(shape, Pc_full, Nc_full, ops, max_refine=2,
                                                refine_budget=40, seed=seed + ci + 37 * view_idx)
            raw_candidates += len(cand_list)
            eval_count += len(ops) + 2 * 40
            for c in cand_list:
                key = (c["op"], tuple(round(x, 4) for x in c["params"]))
                if key in seen:
                    continue
                seen.add(key)
                c["cluster_k"] = k
                c["cluster_view"] = view
                c["cluster_id"] = ci
                if neural_priority:
                    c["neural_prior"] = neural_priority.get(c["op"], 0.0)
                candidates.append(c)
        # early exit after the global view if an exact single primitive was found
        if view_idx == 0 and candidates:
            P_tmp, V_tmp, W_tmp = _eval_points(split, "train")
            best_mse = 1e9
            for c in candidates:
                try:
                    f = sg.primitive_value_grad(c["op"], c["params"], P_tmp)[0].reshape(-1)
                    if np.all(np.isfinite(f)):
                        best_mse = min(best_mse, float(np.mean(W_tmp * (f - V_tmp) ** 2)))
                except Exception:
                    pass
            if best_mse < 2e-5:
                break
    # score candidates on training field points and rank/trim
    P_tr, V_tr, W_tr = _eval_points(split, "train")
    scored = []
    for c in candidates:
        try:
            f = sg.primitive_value_grad(c["op"], c["params"], P_tr)[0].reshape(-1)
            if not np.all(np.isfinite(f)):
                continue
            diff = f - V_tr
            mse = float(np.mean(W_tr * diff * diff))
            c["train_weighted_mse"] = mse
            c["field_values_train"] = f
            scored.append(c)
        except Exception:
            continue
    scored.sort(key=lambda c: c["train_weighted_mse"])
    if len(scored) > max_candidates:
        kept: List[Dict[str, Any]] = []
        kept_ids = set()
        # 1) retain high-quality local fits (exact parts are essential for
        #    multi-part construction even when their global single-field MSE is high)
        local = sorted(scored, key=lambda c: (c.get("cluster_surface_rms", 1e9),
                                              c.get("loss", 1e9)))
        for c in local:
            if len(kept) >= max_candidates // 2:
                break
            if id(c) not in kept_ids:
                kept.append(c); kept_ids.add(id(c))
        # 2) retain top global single-field candidates and per-op diversity
        per_op: Dict[str, int] = {}
        for c in scored:
            if len(kept) >= max_candidates:
                break
            if id(c) in kept_ids:
                continue
            if per_op.get(c["op"], 0) < 6:
                kept.append(c); kept_ids.add(id(c)); per_op[c["op"]] = per_op.get(c["op"], 0) + 1
        for c in scored:
            if len(kept) >= max_candidates:
                break
            if id(c) not in kept_ids:
                kept.append(c); kept_ids.add(id(c))
        scored = kept
    return {"name": name, "candidates": scored, "candidate_count_raw": raw_candidates,
            "candidate_count_kept": len(scored), "op": ops,
            "fit_time_sec": time.perf_counter() - t0, "approx_refine_evals": eval_count,
            "seed": seed}


def _combine_field_op(cur: np.ndarray, cand: np.ndarray, bop: str, k: float = 0.0) -> np.ndarray:
    if bop == "union":
        return np.minimum(cur, cand)
    if bop == "intersect":
        return np.maximum(cur, cand)
    if bop == "subtract":
        return np.maximum(cur, -cand)
    if bop == "smooth_union":
        kk = max(float(k), 1e-9)
        h = np.clip(0.5 + 0.5 * (cand - cur) / kk, 0.0, 1.0)
        return cand + h * (cur - cand) - kk * h * (1.0 - h)
    raise ValueError(bop)


def _field_score(cur: np.ndarray, V: np.ndarray, W: np.ndarray) -> float:
    diff = cur - V
    mse = float(np.mean(W * diff * diff))
    # sign mismatch on confident field points is captured by smooth MSE too;
    # add a small explicit sign term using unweighted target entries
    return mse


def build_program_from_items(items: Sequence[Dict[str, Any]], name: str,
                             strategy: str = "primitive_discovery",
                             metadata_extra: Optional[Dict[str, Any]] = None) -> pg.ProcProgram:
    if not items:
        b = pg.ProgramBuilder()
        root = b.const(1e3)
        return b.build(root, {"name": name, "strategy": strategy})
    b = pg.ProgramBuilder()
    root = None
    for it in items:
        node = b.primitive(it["op"], tuple(float(x) for x in it["params"]))
        if root is None:
            root = node
        else:
            bop = it.get("bool_op", "union")
            if bop == "smooth_union":
                root = b.combine("smooth_union", root, node, (float(it.get("k", 0.03)),))
            else:
                root = b.combine(bop, root, node)
    meta = {"name": name, "strategy": strategy}
    if metadata_extra:
        meta.update(metadata_extra)
    return b.build(root, meta)


def items_field(items: Sequence[Dict[str, Any]], P: np.ndarray) -> np.ndarray:
    if not items:
        return np.full(len(P), 1e3)
    cur = None
    for it in items:
        f = sg.primitive_value_grad(it["op"], tuple(float(x) for x in it["params"]), P)[0].reshape(-1)
        if cur is None:
            cur = f
        else:
            cur = _combine_field_op(cur, f, it.get("bool_op", "union"), float(it.get("k", 0.0)))
    return cur


def greedy_assemble(split: Dict[str, Any], candidates: Sequence[Dict[str, Any]],
                    max_primitives: int = 16, seed: int = 0,
                    smooth_options: Sequence[float] = (0.02, 0.05, 0.10),
                    max_starts: int = 8) -> Dict[str, Any]:
    t0 = time.perf_counter()
    name = split.get("name", "shape")
    P_tr, V_tr, W_tr = _eval_points(split, "train")
    P_va, V_va, W_va = _eval_points(split, "val")
    cands = list(candidates)
    if not cands:
        prog0 = build_program_from_items([], name)
        return {"name": name, "program": prog0, "items": [], "prefixes": [],
                "chosen_primitive_count": 0, "val_proxy": {}, "val_objective": 1e9,
                "program_raw_bytes": len(pg.serialize_program(prog0)),
                "time_sec": time.perf_counter() - t0}
    n_all = len(cands)
    C_tr_all = np.stack([sg.primitive_value_grad(c["op"], c["params"], P_tr)[0].reshape(-1) for c in cands], axis=0)
    C_va_all = np.stack([sg.primitive_value_grad(c["op"], c["params"], P_va)[0].reshape(-1) for c in cands], axis=0)

    def eval_items(items: Sequence[Dict[str, Any]]) -> Tuple[float, float]:
        try:
            vtr = _field_score(items_field(items, P_tr), V_tr, W_tr)
            vva = _field_score(items_field(items, P_va), V_va, W_va)
            return vtr, vva
        except Exception:
            return 1e9, 1e9

    def prune_items(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        cur_items = list(items)
        cur_train, cur_val = eval_items(cur_items)
        for _ in range(32):
            if len(cur_items) <= 1:
                break
            best_rem = None
            for ri in range(len(cur_items)):
                trial = cur_items[:ri] + cur_items[ri + 1:]
                vtr, vva = eval_items(trial)
                gain = cur_val - vva
                tr_gain = cur_train - vtr
                if gain > 1e-7 or (gain > -1e-6 and tr_gain > 1e-7):
                    imp = gain + 0.1 * tr_gain
                    if best_rem is None or imp > best_rem[0]:
                        best_rem = (imp, ri, vtr, vva)
            if best_rem is None:
                break
            _, ri, cur_train, cur_val = best_rem
            cur_items.pop(ri)
        return cur_items

    def run_pool(pool: Sequence[int], pool_name: str):
        if not pool:
            return None
        n = len(pool)
        C_tr = C_tr_all[list(pool)]
        C_va = C_va_all[list(pool)]
        p_cands = [cands[i] for i in pool]
        single = np.array([_field_score(C_tr[i], V_tr, W_tr) for i in range(n)])

        def run_start(start_i: int):
            cur_tr = C_tr[start_i].copy()
            cur_va = C_va[start_i].copy()
            cur_score = float(single[start_i])
            items = [{"op": p_cands[start_i]["op"], "params": p_cands[start_i]["params"],
                      "bool_op": "union"}]
            used = {start_i}
            seq = [(list(items), cur_score, _field_score(cur_va, V_va, W_va), "union", None)]
            for _step in range(max(0, int(max_primitives) - 1)):
                best = None
                for i in range(n):
                    if i in used:
                        continue
                    for bop in ("union", "subtract", "intersect"):
                        if bop == "union":
                            new_tr = np.minimum(cur_tr, C_tr[i])
                        elif bop == "subtract":
                            new_tr = np.maximum(cur_tr, -C_tr[i])
                        else:
                            new_tr = np.maximum(cur_tr, C_tr[i])
                        sc = _field_score(new_tr, V_tr, W_tr)
                        if best is None or sc < best[0]:
                            best = (sc, i, bop, 0.0)
                    for kk in smooth_options:
                        new_tr = _combine_field_op(cur_tr, C_tr[i], "smooth_union", kk)
                        sc = _field_score(new_tr, V_tr, W_tr)
                        if best is None or sc < best[0]:
                            best = (sc, i, "smooth_union", float(kk))
                if best is None:
                    break
                sc, i, bop, kk = best
                if cur_score - sc <= max(2e-6, 0.0012 * max(cur_score, 1e-9)):
                    break
                used.add(i); cur_score = float(sc)
                if bop == "union":
                    cur_tr = np.minimum(cur_tr, C_tr[i]); cur_va = np.minimum(cur_va, C_va[i])
                elif bop == "subtract":
                    cur_tr = np.maximum(cur_tr, -C_tr[i]); cur_va = np.maximum(cur_va, -C_va[i])
                elif bop == "intersect":
                    cur_tr = np.maximum(cur_tr, C_tr[i]); cur_va = np.maximum(cur_va, C_va[i])
                else:
                    cur_tr = _combine_field_op(cur_tr, C_tr[i], "smooth_union", kk)
                    cur_va = _combine_field_op(cur_va, C_va[i], "smooth_union", kk)
                it = {"op": p_cands[i]["op"], "params": p_cands[i]["params"], "bool_op": bop}
                if bop == "smooth_union":
                    it["k"] = kk
                items.append(it)
                seq.append((list(items), cur_score, _field_score(cur_va, V_va, W_va), bop, kk))
            return seq

        starts: List[int] = [int(np.argmin(single))]
        local_order = sorted(range(n), key=lambda i: (p_cands[i].get("cluster_surface_rms", 1e9),
                                                       p_cands[i].get("loss", 1e9)))
        for i in local_order:
            if len(starts) >= max_starts:
                break
            if i in starts:
                continue
            c = p_cands[i]
            if c.get("cluster_surface_rms", 1e9) > 0.035:
                continue
            ci = np.asarray(c["params"][:3], dtype=float)
            if all(np.linalg.norm(ci - np.asarray(p_cands[j]["params"][:3], dtype=float)) >= 0.12 for j in starts):
                starts.append(i)
        for i in np.argsort(single).tolist():
            if len(starts) >= max_starts:
                break
            if i in starts:
                continue
            ci = np.asarray(p_cands[i]["params"][:3], dtype=float)
            if all(np.linalg.norm(ci - np.asarray(p_cands[j]["params"][:3], dtype=float)) >= 0.12 for j in starts):
                starts.append(int(i))
        best_choice = None
        for st in starts:
            seq = run_start(st)
            local_best = None
            for items_s, train_sc, val_sc, bop, kk in seq:
                est_bytes = 60 + 34 * len(items_s)
                val_obj_est = math.sqrt(max(0.0, val_sc)) * 0.9 + 0.18 * val_sc + 1.5e-5 * est_bytes
                if local_best is None or val_obj_est < local_best[0]:
                    local_best = (val_obj_est, items_s)
            if local_best is None:
                continue
            items_pruned = prune_items(local_best[1])
            pr = build_program_from_items(items_pruned, name, "primitive_discovery")
            vm = fast_field_metrics(pr.value_fn(), split, "val")
            raw = len(pg.serialize_program(pr))
            val_obj = (vm["surface_rms"] + 0.25 * vm["field_rmse"] +
                       0.02 * vm["sign_mismatch"] + 1.8e-5 * raw)
            if best_choice is None or val_obj < best_choice[0]:
                best_choice = (val_obj, seq, st, items_pruned, pr, vm, raw)
        if best_choice is None:
            return None
        val_obj, seq, st, items, prog, vm, raw = best_choice
        return {"val_obj": float(val_obj), "seq": seq, "start": st, "items": items,
                "program": prog, "vm": vm, "raw": raw, "pool_name": pool_name,
                "starts_tried": len(starts)}

    local_indices = [i for i, c in enumerate(cands)
                     if c.get("cluster_view") not in (None, "global")
                     and int(c.get("cluster_k", 1)) >= 2
                     and c.get("cluster_surface_rms", 1e9) <= 0.022]
    if len(local_indices) < 2:
        local_indices = []
    pools = [("all", list(range(n_all)))]
    if local_indices and len(local_indices) < n_all:
        pools.append(("local", local_indices))
    best_overall = None
    for pool_name, idxs in pools:
        res = run_pool(idxs, pool_name)
        if res is None:
            continue
        if best_overall is None or res["val_obj"] < best_overall["val_obj"]:
            best_overall = res
    if best_overall is None:
        st = 0
        items = [{"op": cands[0]["op"], "params": cands[0]["params"], "bool_op": "union"}]
        prog = build_program_from_items(items, name, "primitive_discovery")
        vm = fast_field_metrics(prog.value_fn(), split, "val")
        raw = len(pg.serialize_program(prog))
        val_obj = vm["surface_rms"] + 0.25 * vm["field_rmse"] + 0.02 * vm["sign_mismatch"] + 1.8e-5 * raw
        best_overall = {"val_obj": val_obj, "seq": [(items, 1, 1, "union", None)],
                        "start": 0, "items": items, "program": prog, "vm": vm, "raw": raw,
                        "pool_name": "all", "starts_tried": 1}
    val_obj = best_overall["val_obj"]
    prog = best_overall["program"]; items = best_overall["items"]; vm = best_overall["vm"]
    raw = best_overall["raw"]; seq = best_overall["seq"]
    winning_start = best_overall["start"]
    prefix_records = []
    for items_s, train_sc, val_sc, bop, kk in seq:
        pr_p = build_program_from_items(items_s, name, "primitive_discovery")
        vmp = fast_field_metrics(pr_p.value_fn(), split, "val")
        rawp = len(pg.serialize_program(pr_p))
        objp = (vmp["surface_rms"] + 0.25 * vmp["field_rmse"] +
                0.02 * vmp["sign_mismatch"] + 1.8e-5 * rawp)
        prefix_records.append({
            "primitive_count": len(items_s), "program_raw_bytes": rawp,
            "val_surface_rms": vmp["surface_rms"], "val_surface_max": vmp["surface_max"],
            "val_field_rmse": vmp["field_rmse"], "val_sign_mismatch": vmp["sign_mismatch"],
            "val_objective": objp, "added_op": bop, "k": kk})
    prefix_records.append({
        "primitive_count": len(items), "program_raw_bytes": raw,
        "val_surface_rms": vm["surface_rms"], "val_surface_max": vm["surface_max"],
        "val_field_rmse": vm["field_rmse"], "val_sign_mismatch": vm["sign_mismatch"],
        "val_objective": float(val_obj), "added_op": "pruned", "k": None})
    return {"name": name, "program": prog, "items": list(items),
            "all_items": items, "prefixes": prefix_records,
            "chosen_primitive_count": len(items), "val_proxy": vm,
            "val_objective": float(val_obj), "program_raw_bytes": int(raw),
            "starts_tried": int(best_overall["starts_tried"]),
            "chosen_start": int(winning_start),
            "pool_name": best_overall["pool_name"],
            "time_sec": time.perf_counter() - t0}


def discover_primitives_strategy(split: Dict[str, Any], seed: int = 0,
                                 include_symmetry: bool = True,
                                 include_repetition: bool = True,
                                 symmetry_info: Optional[Dict[str, Any]] = None,
                                 allowed_ops: Optional[Sequence[str]] = None,
                                 max_primitives: int = 16,
                                 max_candidates: int = 120,
                                 neural_priority: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cand = generate_primitive_candidates(split, seed=seed, allowed_ops=allowed_ops,
                                         max_candidates=max_candidates,
                                         neural_priority=neural_priority)
    ga = greedy_assemble(split, cand["candidates"], max_primitives=max_primitives, seed=seed)
    prog = ga["program"]
    info: Dict[str, Any] = {
        "strategy": "primitive_discovery",
        "candidate_count_raw": cand["candidate_count_raw"],
        "candidate_count_kept": cand["candidate_count_kept"],
        "fit_time_sec": cand["fit_time_sec"],
        "assemble_time_sec": ga["time_sec"],
        "prefixes": ga["prefixes"],
        "chosen_primitive_count": ga["chosen_primitive_count"],
        "items": ga["items"],
        "val_proxy": ga["val_proxy"],
        "pool_name": ga.get("pool_name"),
        "starts_tried": ga.get("starts_tried"),
        "discovery_time_sec": time.perf_counter() - t0,
    }
    # symmetry detection and folding
    if include_symmetry:
        sym = symmetry_info if symmetry_info is not None else detect_symmetry(split)
        info["symmetry"] = summarize_symmetry(sym)
        folded = fold_symmetry_program(prog, ga["items"], split, sym)
        if folded.get("accepted"):
            prog = folded["program"]
            info["symmetry_folding"] = {k: v for k, v in folded.items() if k != "program"}
        else:
            info["symmetry_folding"] = {k: v for k, v in folded.items() if k != "program"}
    # repetition folding
    if include_repetition:
        rep = fold_repetition_program(prog, ga["items"], split)
        info["repetition_folding"] = {k: v for k, v in rep.items() if k != "program"}
        if rep.get("accepted"):
            prog = rep["program"]
    info["discovery_time_sec"] = time.perf_counter() - t0
    return {"program": prog, "info": info}


# ---------------------------------------------------------------------------
# Symmetry detection / folding
# ---------------------------------------------------------------------------
def detect_symmetry(split: Dict[str, Any], max_points: int = 64) -> Dict[str, Any]:
    name = split.get("name", "shape")
    shape = ShapeAdapter(name, split)
    P, N = discovery_cloud(split)
    t0 = time.perf_counter()
    try:
        res = prior_sym.discover_symmetry(shape, P, N, max_points=max_points)
    except Exception as exc:
        return {"name": name, "error": str(exc), "reflections": [], "rotations": [],
                "runtime_sec": time.perf_counter() - t0}
    res["name"] = name
    res["runtime_sec"] = time.perf_counter() - t0
    return res


def summarize_symmetry(sym: Dict[str, Any]) -> Dict[str, Any]:
    refl = sym.get("reflections", []) or []
    rots = sym.get("rotations", []) or []
    best_r = None
    for r in refl:
        if r.get("inlier_fraction", 0) >= 0.85 and r.get("rmse", 1e9) <= 0.006:
            if best_r is None or r.get("rmse", 1e9) < best_r.get("rmse", 1e9):
                best_r = r
    best_rot = None
    for r in rots:
        inf = r.get("inlier_fraction", 1.0 if r.get("accepted", True) else 0.0)
        if float(r.get("rmse", 1e9)) > 0.006 or float(inf) < 0.8:
            continue
        # prefer discrete non-continuous rotations with an order for reporting
        cur_key = (0 if not r.get("continuous", False) else 1,
                   0 if r.get("order") is not None else 1,
                   float(r.get("rmse", 1e9)))
        if best_rot is None or cur_key < best_rot[0]:
            best_rot = (cur_key, r)
    if best_rot is not None:
        best_rot = best_rot[1]
    return {
        "reflection_count": len(refl), "rotation_count": len(rots),
        "best_reflection": None if best_r is None else {
            "normal": np.asarray(best_r["normal"], dtype=float).tolist(),
            "offset": float(best_r["offset"]), "rmse": float(best_r.get("rmse", 0)),
            "inlier_fraction": float(best_r.get("inlier_fraction", 0)),
            "approximate": bool(best_r.get("approximate", False))},
        "best_rotation": None if best_rot is None else {
            "axis": np.asarray(best_rot["axis"], dtype=float).tolist(),
            "order": best_rot.get("order"), "rmse": float(best_rot.get("rmse", 0)),
            "angle_rad": best_rot.get("angle_rad"),
            "continuous": bool(best_rot.get("continuous", False)),
            "inlier_fraction": float(best_rot.get("inlier_fraction", 1.0))},
        "accepted_reflections": int(sum(1 for r in refl if r.get("accepted"))),
        "runtime_sec": sym.get("runtime_sec"),
    }


def _primitive_center(op: str, params: Sequence[float]) -> Optional[np.ndarray]:
    if op in ("sphere",) or op in ORIENTED_OPS:
        return np.asarray(params[:3], dtype=float)
    return None


def fold_symmetry_program(prog: pg.ProcProgram, items: Sequence[Dict[str, Any]],
                          split: Dict[str, Any], sym: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    summary = summarize_symmetry(sym)
    rb = summary.get("best_reflection")
    out: Dict[str, Any] = {"attempted": False, "accepted": False,
                           "reason": "", "runtime_sec": 0.0,
                           "before_bytes": prog.stats()["program_bytes"]}
    if not rb or rb["rmse"] > 0.004 or rb["inlier_fraction"] < 0.88:
        out["reason"] = "no reliable reflection plane"
        out["runtime_sec"] = time.perf_counter() - t0
        return out
    if not items or any(it.get("bool_op", "union") not in ("union", "smooth_union") for it in items):
        out["reason"] = "non-union program not folded"
        out["runtime_sec"] = time.perf_counter() - t0
        return out
    centers = []
    for it in items:
        c = _primitive_center(it["op"], it["params"])
        if c is None:
            out["reason"] = "unsupported primitive for folding"
            out["runtime_sec"] = time.perf_counter() - t0
            return out
        centers.append(c)
    n = np.asarray(rb["normal"], dtype=float); n = n / max(np.linalg.norm(n), 1e-12)
    off = float(rb["offset"])
    side = np.array([float(c @ n - off) for c in centers])
    if not (np.any(side > 0.015) and np.any(side < -0.015)):
        out["reason"] = "primitives not distributed across plane"
        out["runtime_sec"] = time.perf_counter() - t0
        return out
    keep = [it for it, s in zip(items, side) if s >= -0.02]
    if not keep:
        out["reason"] = "empty positive half"
        out["runtime_sec"] = time.perf_counter() - t0
        return out
    # Build folded candidate
    b = pg.ProgramBuilder()
    root = None
    for it in keep:
        node = b.primitive(it["op"], tuple(float(x) for x in it["params"]))
        if root is None:
            root = node
        else:
            bop = it.get("bool_op", "union")
            if bop == "smooth_union":
                root = b.combine("smooth_union", root, node, (float(it.get("k", 0.03)),))
            else:
                root = b.combine(bop, root, node)
    root = b.transform("symmetry_fold", root, (*n.tolist(), off))
    meta = dict(prog.metadata or {})
    cand_prog = b.build(root, meta)
    # verify on discovery + validation points
    P, _, _ = _eval_points(split, "val")
    f0 = _safe_eval(prog, P[:192])
    f1 = _safe_eval(cand_prog, P[:192])
    rms_diff = float(np.sqrt(np.mean((f0 - f1) ** 2)))
    vm0 = fast_field_metrics(prog.value_fn(), split, "val")
    vm1 = fast_field_metrics(cand_prog.value_fn(), split, "val")
    raw0 = len(pg.serialize_program(prog)); raw1 = len(pg.serialize_program(cand_prog))
    asset0 = pg.serialize_asset(prog, prog.metadata or {"name": split.get("name", "shape")})
    asset1 = pg.serialize_asset(cand_prog, cand_prog.metadata or {"name": split.get("name", "shape")})
    accepted = bool(rms_diff < 0.035 and vm1["surface_rms"] <= vm0["surface_rms"] * 1.02 + 0.0005
                    and raw1 < raw0 and len(asset1) < len(asset0))
    out.update({
        "attempted": True, "accepted": accepted,
        "plane_normal": n.tolist(), "plane_offset": off,
        "primitives_before": len(items), "primitives_after": len(keep),
        "field_rms_diff": rms_diff,
        "val_surface_rms_before": vm0["surface_rms"], "val_surface_rms_after": vm1["surface_rms"],
        "bytes_before": raw0, "bytes_after": raw1, "bytes_saved": raw0 - raw1,
        "asset_bytes_before": len(asset0), "asset_bytes_after": len(asset1),
        "asset_bytes_saved": len(asset0) - len(asset1),
        "reason": "accepted" if accepted else "verification/bytes criterion failed",
        "runtime_sec": time.perf_counter() - t0,
    })
    out["program"] = cand_prog if accepted else prog
    return out


# ---------------------------------------------------------------------------
# Repetition detection / folding
# ---------------------------------------------------------------------------
def _shape_tail_key(op: str, params: Sequence[float], tol: int = 3) -> Tuple[Any, ...]:
    p = list(params)
    if op == "sphere":
        return (op, round(float(p[3]), tol))
    if op in ORIENTED_OPS:
        return (op, tuple(round(float(x), tol) for x in p[7:]))
    return (op, tuple(round(float(x), tol) for x in p))


def _tail_vector(op: str, params: Sequence[float]) -> np.ndarray:
    if op == "sphere":
        return np.asarray([params[3]], dtype=float)
    if op in ORIENTED_OPS:
        return np.asarray(params[7:], dtype=float)
    return np.asarray(params, dtype=float)


def _with_tail(op: str, params: Sequence[float], tail: np.ndarray) -> List[float]:
    p = [float(x) for x in params]
    if op == "sphere":
        p[3] = float(tail[0])
    elif op in ORIENTED_OPS:
        p[7:] = [float(x) for x in tail]
    else:
        p = [float(x) for x in tail]
    return p


def _rotation_y_quat(angle: float) -> Tuple[float, float, float, float]:
    return sg.quat_from_axis_angle((0.0, 1.0, 0.0), float(angle))


def _rotate_y_vec(v: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]], dtype=np.float64)


def _detect_centers_pattern(centers: np.ndarray) -> Optional[Dict[str, Any]]:
    n = len(centers)
    if n < 2:
        return None
    # radial ring around Y axis
    xz = centers[:, [0, 2]]
    radius = np.linalg.norm(xz, axis=1)
    rad_mean = float(np.mean(radius))
    y_std = float(np.std(centers[:, 1]))
    rad_std = float(np.std(radius))
    if rad_mean > 0.08 and rad_std / max(rad_mean, 1e-9) < 0.08 and y_std < 0.04:
        ang = np.sort(np.arctan2(centers[:, 2], centers[:, 0]))
        gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * math.pi]]))
        if np.allclose(gaps, 2 * math.pi / n, atol=0.14):
            return {"type": "circular", "count": n, "axis": [0, 1, 0],
                    "radius": rad_mean, "y": float(np.mean(centers[:, 1])),
                    "phase": float(ang[0])}
    # axis-aligned translation lattice
    counts = []
    periods = [1.0, 1.0, 1.0]
    ok = True
    for a in range(3):
        vals = np.round(centers[:, a], 3)
        uniq = np.unique(vals)
        if len(uniq) == 1:
            counts.append(1); periods[a] = 1.0
            continue
        diffs = np.diff(uniq)
        per = float(np.median(diffs))
        if per <= 1e-3 or np.max(np.abs(diffs - per)) > 0.03:
            ok = False; break
        rel = (centers[:, a] - uniq[0]) / per
        if np.max(np.abs(rel - np.round(rel))) > 0.1:
            ok = False; break
        counts.append(len(uniq)); periods[a] = per
    if ok and int(np.prod(counts)) == n and n >= 2:
        return {"type": "linear" if sum(1 for c in counts if c > 1) == 1 else "grid",
                "count": n, "counts": counts, "periods": periods}
    return None


def _build_group_radial(base_item: Dict[str, Any], members: Sequence[Dict[str, Any]],
                        centers: np.ndarray, pat: Dict[str, Any],
                        P_probe: np.ndarray) -> Optional[pg.ProcProgram]:
    n = int(pat["count"])
    phi0 = float(pat["phase"])
    ang = np.arctan2(centers[:, 2], centers[:, 0])
    idx0 = int(np.argmin(np.abs(((ang - phi0 + math.pi) % (2 * math.pi)) - math.pi)))
    c_w = centers[idx0].copy()
    c_local = _rotate_y_vec(c_w, -phi0)
    params = list(base_item["params"])
    target = items_field(list(members), P_probe)
    if base_item["op"] == "sphere":
        local_params = [*c_local.tolist(), params[3]]
        b = pg.ProgramBuilder(); node = b.primitive("sphere", local_params)
        node = b.transform("repeat_radial", node, (float(n), phi0))
        cand = b.build(node, {"name": "repeat_radial"})
        err = float(np.sqrt(np.mean((_safe_eval(cand, P_probe) - target) ** 2)))
        return cand if err < 0.04 else None
    q_w = params[3:7]
    q_ry = _rotation_y_quat(phi0)
    q_ry_inv = _rotation_y_quat(-phi0)
    q_candidates = [sg.quat_mul(q_w, q_ry_inv), sg.quat_mul(q_w, q_ry),
                    sg.quat_mul(q_ry_inv, q_w), sg.quat_mul(q_ry, q_w), tuple(q_w)]
    best = None
    for q_local in q_candidates:
        p_local = [*c_local.tolist(), *q_local, *params[7:]]
        try:
            b = pg.ProgramBuilder(); node = b.primitive(base_item["op"], p_local)
            node = b.transform("repeat_radial", node, (float(n), phi0))
            cand = b.build(node, {"name": "repeat_radial"})
            err = float(np.sqrt(np.mean((_safe_eval(cand, P_probe) - target) ** 2)))
            if best is None or err < best[0]:
                best = (err, cand)
        except Exception:
            continue
    if best is None or best[0] > 0.04:
        return None
    return best[1]


def _build_group_translate(base_item: Dict[str, Any], centers: np.ndarray,
                           pat: Dict[str, Any]) -> Optional[pg.ProcProgram]:
    counts = pat["counts"]; periods = pat["periods"]
    if int(np.prod(counts)) > 64:
        return None
    c0 = centers.mean(axis=0)
    p_base = list(base_item["params"])
    p_base[0:3] = c0.tolist()
    try:
        b = pg.ProgramBuilder()
        node = b.primitive(base_item["op"], tuple(p_base))
        node = b.transform("repeat_translate", node,
                           (*periods, float(counts[0]), float(counts[1]), float(counts[2])))
        return b.build(node, {"name": "repeat_translate"})
    except Exception:
        return None


def _detect_groups_and_folds(items: Sequence[Dict[str, Any]], split: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Detect repeated primitive groups and build verified folded programs."""
    detections: List[Dict[str, Any]] = []
    groups_accepted: List[Dict[str, Any]] = []
    if not items:
        return groups_accepted, detections
    P_v, _ = discovery_cloud(split)
    P_v = P_v[:96]
    # group by op; within op use exact tail key first then a coarse tail clustering
    by_op: Dict[str, List[int]] = {}
    for i, it in enumerate(items):
        if it.get("bool_op", "union") not in ("union", "smooth_union"):
            continue
        if _primitive_center(it["op"], it["params"]) is None:
            continue
        by_op.setdefault(it["op"], []).append(i)
    for op, idxs in by_op.items():
        if len(idxs) < 2:
            continue
        buckets: Dict[Any, List[int]] = {}
        for i in idxs:
            key = _shape_tail_key(op, items[i]["params"])
            buckets.setdefault(key, []).append(i)
        working = list(buckets.values())
        # coarse tail fallback: cluster same-op primitives by relative tail distance
        if all(len(g) < 2 for g in working) and len(idxs) >= 3:
            tails = np.stack([_tail_vector(op, items[i]["params"]) for i in idxs])
            rel_span = np.max(np.abs(tails - tails.mean(axis=0)[None, :]) /
                              np.maximum(np.abs(tails.mean(axis=0)), 0.02))
            if rel_span < 0.45:
                working = [idxs]
        for member_idxs in working:
            if len(member_idxs) < 2:
                continue
            members = [items[i] for i in member_idxs]
            centers = np.stack([_primitive_center(m["op"], m["params"]) for m in members], axis=0)
            pat = _detect_centers_pattern(centers)
            if pat is None:
                continue
            # averaged tail for stable grouped base
            tails = np.stack([_tail_vector(m["op"], m["params"]) for m in members])
            avg_tail = tails.mean(axis=0)
            base_item = {"op": members[0]["op"],
                         "params": _with_tail(members[0]["op"], members[0]["params"], avg_tail)}
            if pat["type"] == "circular":
                rep = _build_group_radial(base_item, members, centers, pat, P_v)
                kind = "repeat_radial"
            else:
                rep = _build_group_translate(base_item, centers, pat)
                kind = "repeat_translate"
            if rep is None:
                detections.append({**pat, "kind": kind, "group_size": len(members),
                                   "accepted": False, "reason": "construction failed"})
                continue
            f_orig = items_field(members, P_v)
            f_rep = _safe_eval(rep, P_v)
            rms = float(np.sqrt(np.mean((f_orig - f_rep) ** 2)))
            maxd = float(np.max(np.abs(f_orig - f_rep)))
            accepted = bool(rms < 0.025 and maxd < 0.15)
            det = {**pat, "kind": kind, "group_size": len(members),
                   "rms_diff": rms, "max_diff": maxd, "accepted": accepted}
            detections.append(det)
            if accepted:
                groups_accepted.append({"indices": list(member_idxs), "program": rep,
                                        "kind": kind, "pattern": pat})
    # Drop overlapping accepted groups (indices disjoint by op/buckets mostly)
    return groups_accepted, detections


def _compose_entries(entries: Sequence[Dict[str, Any]], name: str, metadata: Optional[Dict[str, Any]] = None) -> pg.ProcProgram:
    b = pg.ProgramBuilder()
    root = None
    for e in entries:
        if "program" in e:
            di = b.add_definition(e["program"])
            node = b.instance(di, translate=(0, 0, 0), quat=(1, 0, 0, 0), scale=1.0)
        else:
            it = e["item"]
            node = b.primitive(it["op"], tuple(float(x) for x in it["params"]))
        if root is None:
            root = node
        else:
            bop = e.get("item", {}).get("bool_op", "union")
            if bop == "smooth_union":
                root = b.combine("smooth_union", root, node, (float(e["item"].get("k", 0.03)),))
            else:
                root = b.combine(bop, root, node)
    meta = {"name": name, "strategy": "repetition_folded"}
    if metadata:
        meta.update(metadata)
    return b.build(root, meta)


def fold_repetition_program(prog: pg.ProcProgram, items: Sequence[Dict[str, Any]],
                            split: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out: Dict[str, Any] = {"attempted": False, "accepted": False,
                           "detections": [], "reason": "", "runtime_sec": 0.0,
                           "bytes_before": len(pg.serialize_program(prog))}
    if not items:
        out["reason"] = "empty program not folded"
        out["runtime_sec"] = time.perf_counter() - t0
        return out
    groups_accepted, detections = _detect_groups_and_folds(items, split)
    out["attempted"] = True
    out["detections"] = detections
    if not groups_accepted:
        out["reason"] = "no verified repeated primitive group" if not detections else "verification failed"
        out["runtime_sec"] = time.perf_counter() - t0
        return out
    replaced: Dict[int, Dict[str, Any]] = {}
    for g in groups_accepted:
        if any(i in replaced for i in g["indices"]):
            continue
        first = min(g["indices"])
        for i in g["indices"]:
            replaced[i] = {"program": g["program"], "insert_at": first, "kind": g["kind"]}
    entries: List[Dict[str, Any]] = []
    inserted = set()
    for i, it in enumerate(items):
        info = replaced.get(i)
        if info is not None:
            if i == info["insert_at"]:
                entries.append({"program": info["program"], "bool_op": it.get("bool_op", "union"),
                                "k": it.get("k"), "kind": info["kind"]})
                inserted.add(i)
            continue
        entries.append({"item": it})
    try:
        # compose preserving original bool-op order; inline each folded repeat
        # program node directly (definitions/instances add avoidable overhead
        # when each folded group is used once).
        b = pg.ProgramBuilder()
        root = None
        def inline_program(sub: pg.ProcProgram) -> int:
            memo = {}
            def walk(i: int) -> int:
                if i in memo:
                    return memo[i]
                nd = sub.nodes[i]
                ch = [walk(c) for c in nd.children]
                idx = b.add_node(nd.kind, nd.op, ch, nd.params)
                memo[i] = idx
                return idx
            return walk(sub.root)
        for e in entries:
            if "program" in e:
                node = inline_program(e["program"])
                bop = e.get("bool_op", "union")
                kk = e.get("k")
            else:
                it = e["item"]
                node = b.primitive(it["op"], tuple(float(x) for x in it["params"]))
                bop = it.get("bool_op", "union")
                kk = it.get("k")
            if root is None:
                root = node
            else:
                if bop == "smooth_union":
                    root = b.combine("smooth_union", root, node, (float(kk if kk is not None else 0.03),))
                else:
                    root = b.combine(bop, root, node)
        meta = {"name": split.get("name", "shape"), "strategy": "repetition_folded"}
        cand = b.build(root, meta)
    except Exception as exc:
        out["reason"] = f"composition failed: {exc}"
        out["runtime_sec"] = time.perf_counter() - t0
        return out
    vm0 = fast_field_metrics(prog.value_fn(), split, "val")
    vm1 = fast_field_metrics(cand.value_fn(), split, "val")
    P_va, _, _ = _eval_points(split, "val")
    f0 = _safe_eval(prog, P_va[:192]); f1 = _safe_eval(cand, P_va[:192])
    rms_diff = float(np.sqrt(np.mean((f0 - f1) ** 2)))
    raw0 = len(pg.serialize_program(prog)); raw1 = len(pg.serialize_program(cand))
    asset0 = len(pg.serialize_asset(prog, {"name": split.get("name", "shape")}))
    asset1 = len(pg.serialize_asset(cand, {"name": split.get("name", "shape")}))
    accepted = bool(vm1["surface_rms"] <= vm0["surface_rms"] * 1.08 + 0.003 and
                    asset1 < asset0 and rms_diff < 0.035)
    out.update({
        "accepted": accepted, "groups_folded": sum(1 for g in groups_accepted),
        "primitives_before": len(items), "primitives_after": len(entries),
        "field_rms_diff": rms_diff,
        "val_surface_rms_before": vm0["surface_rms"], "val_surface_rms_after": vm1["surface_rms"],
        "bytes_before": raw0, "bytes_after": raw1,
        "asset_bytes_before": asset0, "asset_bytes_after": asset1,
        "asset_bytes_saved": asset0 - asset1,
        "reason": "accepted" if accepted else "verification/bytes criterion failed",
        "runtime_sec": time.perf_counter() - t0,
    })
    out["program"] = cand if accepted else prog
    return out


# ---------------------------------------------------------------------------
# Symbolic regression
# ---------------------------------------------------------------------------
def _monomials(degree: int) -> List[Tuple[int, int, int]]:
    exps = []
    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            for c in range(degree + 1 - a - b):
                if a == b == c == 0:
                    continue
                exps.append((a, b, c))
    return exps


def _poly_features(P: np.ndarray, exps: Sequence[Tuple[int, int, int]]) -> np.ndarray:
    cols = []
    for ex, ey, ez in exps:
        cols.append((P[:, 0] ** ex) * (P[:, 1] ** ey) * (P[:, 2] ** ez))
    return np.stack(cols, axis=1) if cols else np.zeros((len(P), 0))


def _omp_ridge(X: np.ndarray, y: np.ndarray, max_terms: int, ridge: float = 1e-5,
               weights: Optional[np.ndarray] = None) -> Tuple[List[int], np.ndarray, np.ndarray]:
    n, m = X.shape
    if weights is not None:
        sw = np.sqrt(weights)[:, None]
        Xw = X * sw; yw = y * np.sqrt(weights)
    else:
        Xw, yw = X, y
    selected: List[int] = []
    coef = np.zeros(m)
    residual = yw.copy()
    for _ in range(min(max_terms, m)):
        # correlation with residual
        norms = np.maximum(np.linalg.norm(Xw, axis=0), 1e-12)
        corr = np.abs(Xw.T @ residual) / norms
        if selected:
            corr[selected] = -1.0
        j = int(np.argmax(corr))
        if corr[j] < 1e-12:
            break
        selected.append(j)
        Xs = Xw[:, selected]
        A = Xs.T @ Xs + ridge * np.eye(len(selected))
        try:
            cs = np.linalg.solve(A, Xs.T @ yw)
        except np.linalg.LinAlgError:
            cs = np.linalg.lstsq(A, Xs.T @ yw, rcond=None)[0]
        residual = yw - Xs @ cs
        if float(np.sqrt(np.mean(residual ** 2))) < 1e-6:
            break
    coef_sel = np.zeros(m)
    if selected:
        Xs = Xw[:, selected]
        A = Xs.T @ Xs + ridge * np.eye(len(selected))
        try:
            cs = np.linalg.solve(A, Xs.T @ yw)
        except np.linalg.LinAlgError:
            cs = np.linalg.lstsq(A, Xs.T @ yw, rcond=None)[0]
        coef_sel[selected] = cs
    return selected, coef_sel, residual


def _fit_poly_program(split: Dict[str, Any], max_terms: int, degree: int = 4) -> Optional[Dict[str, Any]]:
    P_tr, V_tr, W_tr = _eval_points(split, "train")
    exps = _monomials(degree)
    X = _poly_features(P_tr, exps)
    sel, coefs, _ = _omp_ridge(X, V_tr, max_terms=max_terms, ridge=1e-5, weights=W_tr)
    if not sel:
        return None
    # build params: [n, ex,ey,ez,coef ...]
    terms = [(exps[j], float(coefs[j])) for j in sel]
    # drop near-zero coefficients
    terms = [(e, c) for e, c in terms if abs(c) > 1e-8]
    if not terms:
        return None
    params = [float(len(terms))]
    for (ex, ey, ez), c in terms:
        params.extend([float(ex), float(ey), float(ez), float(c)])
    b = pg.ProgramBuilder(); root = b.math("poly", (), tuple(params))
    prog = b.build(root, {"name": split.get("name"), "strategy": "symbolic_poly"})
    return {"program": prog, "family": "poly", "degree": degree,
            "terms": len(terms), "exponents": [list(e) for e, _ in terms]}


def _fit_fourier_program(split: Dict[str, Any], max_terms: int, max_freq: int = 2) -> Optional[Dict[str, Any]]:
    P_tr, V_tr, W_tr = _eval_points(split, "train")
    P_va, V_va, W_va = _eval_points(split, "val")
    freqs = []
    for kx in range(-max_freq, max_freq + 1):
        for ky in range(-max_freq, max_freq + 1):
            for kz in range(-max_freq, max_freq + 1):
                if kx == ky == kz == 0:
                    continue
                if abs(kx) + abs(ky) + abs(kz) > max_freq + 1:
                    continue
                # half-space canonical to avoid duplicate opposite frequencies
                if (kx, ky, kz) < (0, 0, 0) or (kx == 0 and ky < 0) or (kx == 0 and ky == 0 and kz < 0):
                    continue
                freqs.append((kx, ky, kz))
    feats = []
    meta = []
    for kx, ky, kz in freqs:
        arg = math.pi * (kx * P_tr[:, 0] + ky * P_tr[:, 1] + kz * P_tr[:, 2])
        feats.append(np.cos(arg)); meta.append((kx, ky, kz, 0.0))
        feats.append(np.sin(arg)); meta.append((kx, ky, kz, math.pi / 2))
    if not feats:
        return None
    X = np.stack(feats, axis=1)
    sel, coefs, _ = _omp_ridge(X, V_tr, max_terms=max_terms, ridge=1e-4, weights=W_tr)
    terms = [(meta[j], float(coefs[j])) for j in sel if abs(coefs[j]) > 1e-7]
    if not terms:
        return None
    bias = float(np.average(V_tr, weights=W_tr))
    params = [float(len(terms)), bias]
    for (kx, ky, kz, ph), amp in terms:
        params.extend([float(amp), float(kx), float(ky), float(kz), float(ph)])
    b = pg.ProgramBuilder(); root = b.math("fourier", (), tuple(params))
    prog = b.build(root, {"name": split.get("name"), "strategy": "symbolic_fourier"})
    return {"program": prog, "family": "fourier", "terms": len(terms),
            "max_freq": max_freq, "max_feature_count": len(meta)}


def _fit_rbf_program(split: Dict[str, Any], n_centers: int, support: float = 0.9) -> Optional[Dict[str, Any]]:
    P_tr, V_tr, W_tr = _eval_points(split, "train")
    # choose centers by farthest-point sampling from surface_fit / train points
    P_surface = split["surface_fit"]["P"]
    rng = np.random.default_rng(4411)
    pool = np.concatenate([P_surface, P_tr[::max(1, len(P_tr) // 128)]], axis=0)
    if len(pool) > 240:
        idx = rng.choice(len(pool), size=240, replace=False); pool = pool[idx]
    centers = [pool[0]]
    d2 = np.sum((pool - centers[0]) ** 2, axis=1)
    for _ in range(1, min(n_centers, len(pool))):
        j = int(np.argmax(d2))
        centers.append(pool[j])
        d2 = np.minimum(d2, np.sum((pool - pool[j]) ** 2, axis=1))
    C = np.asarray(centers)
    def kernel(P):
        d = np.linalg.norm(P[:, None, :] - C[None, :, :], axis=2) / support
        q = np.maximum(1.0 - d, 0.0)
        return (q ** 4) * (4.0 * np.minimum(d, 1.0) + 1.0)
    Phi = kernel(P_tr)
    # fit bias + weights with ridge
    A = np.column_stack([np.ones(len(P_tr)), Phi])
    W = np.sqrt(W_tr)[:, None]
    Aw = A * W; yw = V_tr * np.sqrt(W_tr)
    G = Aw.T @ Aw + 1e-4 * np.eye(A.shape[1])
    try:
        sol = np.linalg.solve(G, Aw.T @ yw)
    except Exception:
        sol = np.linalg.lstsq(Aw, yw, rcond=None)[0]
    bias = float(sol[0]); weights = sol[1:]
    params = [float(len(C)), bias]
    for c, w in zip(C, weights):
        params.extend([float(c[0]), float(c[1]), float(c[2]), float(w), float(support)])
    b = pg.ProgramBuilder(); root = b.math("rbf", (), tuple(params))
    prog = b.build(root, {"name": split.get("name"), "strategy": "symbolic_rbf"})
    return {"program": prog, "family": "rbf", "terms": len(C), "support": support}


def _fit_radial_spline_program(split: Dict[str, Any], n_knots: int = 16) -> Optional[Dict[str, Any]]:
    P_tr, V_tr, W_tr = _eval_points(split, "train")
    rr = np.linalg.norm(P_tr, axis=1)
    rmax = 0.95
    rs = np.linspace(0.0, rmax, n_knots)
    vs = []
    # weighted average of V near each knot / linear interpolation binning
    for r in rs:
        w = W_tr * np.exp(-((rr - r) / 0.04) ** 2)
        if np.sum(w) > 1e-9:
            vs.append(float(np.sum(w * V_tr) / np.sum(w)))
        else:
            vs.append(0.0)
    # enforce monotonic-ish and finite
    params = [float(len(rs))]
    for r, v in zip(rs, vs):
        params.extend([float(r), float(v)])
    b = pg.ProgramBuilder(); root = b.math("spline", (), tuple(params))
    prog = b.build(root, {"name": split.get("name"), "strategy": "symbolic_spline"})
    return {"program": prog, "family": "spline", "knots": len(rs)}


def symbolic_regression(split: Dict[str, Any], seed: int = 0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    name = split.get("name", "shape")
    families: Dict[str, Any] = {"poly": [], "fourier": [], "rbf": [], "spline": []}
    # poly degrees 2,3,4 and terms sweep
    for degree in (2, 3, 4):
        max_feasible = len(_monomials(degree))
        for terms in (4, 8, 12, 20, 30):
            t_use = min(terms, max_feasible)
            res = _fit_poly_program(split, t_use, degree=degree)
            if res is not None:
                families["poly"].append(res)
    for terms in (6, 12, 20, 30):
        r = _fit_fourier_program(split, terms, max_freq=2)
        if r is not None:
            families["fourier"].append(r)
    for n_c in (8, 16, 32, 48):
        r = _fit_rbf_program(split, n_c, support=0.9)
        if r is not None:
            families["rbf"].append(r)
    for n_k in (8, 16, 24):
        r = _fit_radial_spline_program(split, n_k)
        if r is not None:
            families["spline"].append(r)
    records = []
    best = None
    for fam, items in families.items():
        for it in items:
            prog = it["program"]
            vm = fast_field_metrics(prog.value_fn(), split, "val")
            raw = len(pg.serialize_program(prog))
            zbytes = len(pg.serialize_asset(prog, {"name": name, "strategy": f"symbolic_{fam}"}))
            val_obj = vm["surface_rms"] + 0.25 * vm["field_rmse"] + 0.02 * vm["sign_mismatch"] + 1.5e-5 * raw
            rec = {"family": fam, "terms": it.get("terms", it.get("knots", 0)),
                   "degree": it.get("degree"), "max_freq": it.get("max_freq"),
                   "support": it.get("support"),
                   "program_raw_bytes": raw, "asset_raw_bytes": zbytes,
                   "val_surface_rms": vm["surface_rms"], "val_surface_max": vm["surface_max"],
                   "val_field_rmse": vm["field_rmse"], "val_sign_mismatch": vm["sign_mismatch"],
                   "val_objective": float(val_obj)}
            records.append(rec)
            if best is None or val_obj < best[0]:
                best = (val_obj, prog, rec, vm)
    # MDL/pareto summary per family (best validation objective)
    family_best = {}
    for rec in records:
        fam = rec["family"]
        if fam not in family_best or rec["val_objective"] < family_best[fam]["val_objective"]:
            family_best[fam] = rec
    if best is None:
        b = pg.ProgramBuilder(); prog = b.build(b.const(1e3), {"name": name, "strategy": "symbolic_none"})
        return {"program": prog, "info": {"family": "none", "candidates": records,
                                          "discovery_time_sec": time.perf_counter() - t0}}
    val_obj, prog, rec, vm = best
    return {"program": prog, "info": {
        "family": rec["family"], "selected_record": rec,
        "family_best": family_best, "candidates": records,
        "val_proxy": vm, "discovery_time_sec": time.perf_counter() - t0,
        "seed": seed}}


# ---------------------------------------------------------------------------
# Recursive kd-tree decomposition
# ---------------------------------------------------------------------------
def _leaf_primitive_fit(shape: ShapeAdapter, Pc: np.ndarray, Nc: np.ndarray,
                        ops: Sequence[str] = PRIMITIVE_OPS) -> Optional[Dict[str, Any]]:
    if len(Pc) < 6:
        return None
    initials = []
    for op in ops:
        try:
            p0 = prior_pd.initial_fit(op, Pc, Nc)
        except Exception:
            p0 = None
        if p0 is None:
            continue
        try:
            f, g = sg.primitive_value_grad(op, p0, Pc)
            rms = float(np.sqrt(np.mean(f * f)))
            gn = np.linalg.norm(g, axis=1, keepdims=True)
            cos = np.sum((g / np.maximum(gn, 1e-12)) * Nc, axis=1)
            nerr = float(np.mean(np.arccos(np.clip(cos, -1, 1))))
            score = rms + 0.002 * nerr
            initials.append((score, op, p0))
        except Exception:
            continue
    if not initials:
        return None
    initials.sort(key=lambda x: x[0])
    score, op, p0 = initials[0]
    try:
        obj = prior_pd.make_fit_objective(shape, Pc, Nc, max_surf=64, max_probe=24)
        p1, l1 = prior_pd.refine_primitive(obj, op, p0, passes=1, max_evals=35)
        if l1 <= score * score + 1e-6:
            return {"op": op, "params": tuple(float(x) for x in p1), "loss": float(l1)}
    except Exception:
        pass
    return {"op": op, "params": tuple(float(x) for x in p0), "loss": float(score)}


def _kd_decompose(P: np.ndarray, N: np.ndarray, depth: int, min_points: int = 18) -> List[Tuple[np.ndarray, np.ndarray]]:
    if depth <= 0 or len(P) < 2 * min_points:
        return [(P, N)]
    # split along axis with largest spread of surface points
    axis = int(np.argmax(np.ptp(P, axis=0)))
    order = np.argsort(P[:, axis])
    mid = len(P) // 2
    if mid < min_points or len(P) - mid < min_points:
        return [(P, N)]
    return (_kd_decompose(P[order[:mid]], N[order[:mid]], depth - 1, min_points) +
            _kd_decompose(P[order[mid:]], N[order[mid:]], depth - 1, min_points))


def recursive_decomposition(split: Dict[str, Any], max_depth: int = 3, seed: int = 0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    name = split.get("name", "shape")
    shape = ShapeAdapter(name, split)
    P, N = discovery_cloud(split)
    rng = np.random.default_rng(6101 + seed * 17)
    if len(P) > 260:
        idx = rng.choice(len(P), size=260, replace=False)
        P, N = P[idx], N[idx]
    records = []
    best = None
    for depth in range(0, max_depth + 1):
        leaves = _kd_decompose(P, N, depth, min_points=16)
        items = []
        for Pc, Nc in leaves:
            fit = _leaf_primitive_fit(shape, Pc, Nc)
            if fit is not None:
                items.append({"op": fit["op"], "params": fit["params"], "bool_op": "union"})
        if not items:
            continue
        prog = build_program_from_items(items, name, f"recursive_depth{depth}")
        vm = fast_field_metrics(prog.value_fn(), split, "val")
        raw = len(pg.serialize_program(prog))
        val_obj = vm["surface_rms"] + 0.25 * vm["field_rmse"] + 0.02 * vm["sign_mismatch"] + 1.8e-5 * raw
        rec = {"depth": depth, "leaf_count": len(leaves), "primitive_count": len(items),
               "program_raw_bytes": raw, "val_surface_rms": vm["surface_rms"],
               "val_surface_max": vm["surface_max"], "val_field_rmse": vm["field_rmse"],
               "val_objective": float(val_obj)}
        records.append(rec)
        if best is None or val_obj < best[0]:
            best = (val_obj, depth, prog, items, vm, rec)
    if best is None:
        b = pg.ProgramBuilder(); prog = b.build(b.const(1e3), {"name": name, "strategy": "recursive_none"})
        return {"program": prog, "info": {"records": records, "discovery_time_sec": time.perf_counter() - t0}}
    val_obj, depth, prog, items, vm, rec = best
    return {"program": prog, "info": {
        "selected_depth": depth, "selected_primitive_count": len(items),
        "records": records, "val_proxy": vm,
        "discovery_time_sec": time.perf_counter() - t0, "seed": seed}}


# ---------------------------------------------------------------------------
# Hybrid procedural + local residual
# ---------------------------------------------------------------------------
def fit_local_residuals(base_prog: pg.ProcProgram, split: Dict[str, Any],
                        n_patches: int, seed: int = 0,
                        half: float = 0.20, blend: float = 0.5) -> Dict[str, Any]:
    t0 = time.perf_counter()
    name = split.get("name", "shape")
    P_tr, V_tr, W_tr = _eval_points(split, "train")
    base_tr = _safe_eval(base_prog, P_tr)
    resid = V_tr - base_tr
    # candidate patch centers: worst weighted residual points + surface points
    focus_w = W_tr * (1.0 + np.abs(resid) / max(np.std(resid), 1e-4))
    order = np.argsort(-focus_w)
    centers = []
    for idx in order:
        p = P_tr[idx]
        if all(np.linalg.norm(p - c) >= 0.16 for c in centers):
            centers.append(p.copy())
        if len(centers) >= n_patches:
            break
    if len(centers) < n_patches:
        for idx in order:
            if len(centers) >= n_patches:
                break
            centers.append(P_tr[idx].copy())
    if not centers:
        return {"program": base_prog, "n_patches": 0, "added_bytes": 0,
                "fit_time_sec": time.perf_counter() - t0}
    H = np.full(3, half, dtype=np.float64)
    # design matrix: each patch -> 10 weighted polynomial features
    def features(P, center):
        U = (P - center[None, :]) / H[None, :]
        excess = np.maximum(np.abs(U) - 1.0, 0.0) / blend
        w = np.prod(np.clip(1.0 - excess, 0.0, 1.0) ** 2, axis=1)
        ux, uy, uz = U[:, 0], U[:, 1], U[:, 2]
        F = np.stack([np.ones_like(ux), ux, uy, uz, ux * ux, uy * uy, uz * uz,
                      ux * uy, ux * uz, uy * uz], axis=1) * w[:, None]
        return F
    X = np.concatenate([features(P_tr, c) for c in centers], axis=1)
    sw = np.sqrt(W_tr)[:, None]
    Xw = X * sw; yw = resid * np.sqrt(W_tr)
    ridge = 1e-4
    G = Xw.T @ Xw + ridge * np.eye(X.shape[1])
    try:
        coef = np.linalg.solve(G, Xw.T @ yw)
    except Exception:
        coef = np.linalg.lstsq(Xw, yw, rcond=None)[0]
    # build program chain: local_residual wraps previous program
    b = pg.ProgramBuilder()
    # copy base definitions first, then reachable nodes preserving params
    def build_sub(prog: pg.ProcProgram, builder: pg.ProgramBuilder) -> pg.ProcProgram:
        for d in prog.definitions:
            sub = build_sub(d, builder)
            builder.add_definition(sub)
        memo = {}
        def walk(i):
            if i in memo:
                return memo[i]
            nd = prog.nodes[i]
            ch = [walk(c) for c in nd.children]
            idx = builder.add_node(nd.kind, nd.op, ch, nd.params)
            memo[i] = idx
            return idx
        root_idx = walk(prog.root)
        return builder.build(root_idx, dict(prog.metadata or {}))
    root = None
    for d in base_prog.definitions:
        sub = build_sub(d, b)
        b.add_definition(sub)
    memo0: Dict[int, int] = {}
    def walk0(i: int) -> int:
        if i in memo0:
            return memo0[i]
        nd = base_prog.nodes[i]
        ch = [walk0(c) for c in nd.children]
        idx = b.add_node(nd.kind, nd.op, ch, nd.params)
        memo0[i] = idx
        return idx
    root = walk0(base_prog.root)
    for pi, center in enumerate(centers):
        c = coef[pi * 10:(pi + 1) * 10]
        if np.max(np.abs(c)) < 1e-6:
            continue
        params = [*center.tolist(), *H.tolist(), float(blend), *[float(x) for x in c]]
        root = b.add_node("structural", "local_residual", (root,), tuple(params))
    meta = dict(base_prog.metadata or {})
    meta["strategy"] = "hybrid_local_residual"
    meta["residual_patches"] = len(centers)
    prog = b.build(root, meta)
    return {"program": prog, "n_patches": len(centers), "centers": [c.tolist() for c in centers],
            "half": half, "blend": blend, "fit_time_sec": time.perf_counter() - t0}


def hybrid_residual_sweep(base_prog: pg.ProcProgram, split: Dict[str, Any],
                          patch_counts: Sequence[int] = (0, 1, 2, 4, 8),
                          seed: int = 0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    records = []
    best = None
    for npatch in patch_counts:
        if npatch == 0:
            prog = base_prog
            fit_time = 0.0
        else:
            fr = fit_local_residuals(base_prog, split, int(npatch), seed=seed)
            prog = fr["program"]; fit_time = fr["fit_time_sec"]
        # keep metadata minimal for byte accounting
        meta = dict(base_prog.metadata or {}); meta["residual_patches"] = int(npatch)
        prog.metadata = meta
        prog.validate()
        vm = fast_field_metrics(prog.value_fn(), split, "val")
        asset = pg.serialize_asset(prog, meta)
        import zlib
        raw = len(asset); z = len(zlib.compress(asset, 6))
        val_obj = vm["surface_rms"] + 0.25 * vm["field_rmse"] + 0.02 * vm["sign_mismatch"] + 1.5e-5 * raw
        rec = {"patches": int(npatch), "program_nodes": len(prog.nodes),
               "asset_raw_bytes": raw, "asset_zlib_bytes": z,
               "val_surface_rms": vm["surface_rms"], "val_surface_max": vm["surface_max"],
               "val_field_rmse": vm["field_rmse"], "val_sign_mismatch": vm["sign_mismatch"],
               "val_objective": float(val_obj), "fit_time_sec": fit_time}
        records.append(rec)
        if best is None or val_obj < best[0]:
            best = (val_obj, prog, rec, vm)
    val_obj, prog, rec, vm = best
    return {"program": prog, "selected": rec, "records": records,
            "val_proxy": vm, "sweep_time_sec": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# Optimization pipeline
# ---------------------------------------------------------------------------
def optimize_program_pipeline(prog: pg.ProcProgram, use_egraph: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()
    before = prog.stats()
    opt, st = pg.optimize_program(prog)
    eg_info = None
    chosen = opt
    if use_egraph:
        try:
            chosen, eg_info = pe.egraph_optimize(opt, max_iters=4)
        except Exception as exc:
            eg_info = {"error": str(exc)}
            chosen = opt
    # verify equivalence against original
    rng = np.random.default_rng(8801)
    P = rng.uniform(-pdd.DOMAIN_HALF, pdd.DOMAIN_HALF, size=(128, 3))
    f0 = _safe_eval(prog, P)
    f1 = _safe_eval(chosen, P)
    max_diff = float(np.max(np.abs(f0 - f1)))
    equivalent = bool(np.all(np.isfinite(f1)) and max_diff < 1e-3)
    if not equivalent:
        chosen = opt
        f1 = _safe_eval(chosen, P)
        max_diff = float(np.max(np.abs(f0 - f1)))
        equivalent = bool(np.all(np.isfinite(f1)) and max_diff < 1e-3)
    chosen.metadata = dict(prog.metadata or {})
    after = chosen.stats()
    return {"program": chosen, "equivalent": equivalent, "max_abs_diff": max_diff,
            "linear_optimizer": st, "egraph": eg_info,
            "before": before, "after": after,
            "runtime_sec": time.perf_counter() - t0,
            "bytes_saved_raw": before["asset_raw_bytes"] - after["asset_raw_bytes"],
            "bytes_saved_zlib": before["asset_zlib_bytes"] - after["asset_zlib_bytes"]}
