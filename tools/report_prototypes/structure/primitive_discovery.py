#!/usr/bin/env python3
"""Multi-scale primitive discovery and residual-guided primitive selection.

Implements PCA-oriented geometric fitting for all nine grammar primitives
(sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane),
bounded deterministic parameter refinement, normal/field-probe scoring and
greedy residual-guided primitive-set construction with union/subtract/intersect
operator selection.  This is an offline CPU prototype; no production codec is
modified.
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import sdf_grammar as sg

PRIMITIVE_FAMILIES = sg.PRIMITIVES


# ---------------------------------------------------------------------------
# PCA / orientation helpers
# ---------------------------------------------------------------------------

def pca_frame(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = P.mean(axis=0)
    X = P - c
    C = X.T @ X / max(len(P), 1)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    return c, vals, vecs


def matrix_to_quat(R: np.ndarray) -> Tuple[float, float, float, float]:
    R = np.asarray(R, dtype=np.float64)
    if np.linalg.det(R) < 0:
        R = R.copy(); R[:, 2] *= -1
    tr = float(np.trace(R))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2])) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1])) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return sg.normalize_quat((w, x, y, z))


def frame_from_y_axis(axis: np.ndarray) -> np.ndarray:
    """Rotation matrix whose local Y axis maps to `axis`."""
    y = np.asarray(axis, dtype=np.float64)
    y = y / max(np.linalg.norm(y), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(y[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
    x = np.cross(y, ref)
    if np.linalg.norm(x) < 1e-8:
        ref = np.array([0.0, 1.0, 0.0])
        x = np.cross(y, ref)
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    R = np.stack([x, y, z], axis=1)
    return R


# ---------------------------------------------------------------------------
# Initial analytic fits (arbitrary orientation)
# ---------------------------------------------------------------------------

def initial_fit(op: str, P: np.ndarray, N: Optional[np.ndarray] = None) -> Optional[Tuple[float, ...]]:
    P = np.asarray(P, dtype=np.float64)
    if len(P) < 8:
        return None
    c, vals, V = pca_frame(P)
    if op == "plane":
        n = V[:, 2]
        ln = np.linalg.norm(n)
        if ln < 1e-10:
            return None
        n = n / ln
        off = float(np.dot(n, c))
        try:
            return sg.canonical_primitive_params("plane", (n[0], n[1], n[2], off))
        except Exception:
            return None
    if op == "sphere":
        A = np.concatenate([2.0 * P, np.ones((len(P), 1))], axis=1)
        b = np.sum(P * P, axis=1)
        try:
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            cc = sol[:3]
            d = sol[3]
            r2 = d + float(np.dot(cc, cc))
            if r2 <= 1e-6:
                raise ValueError
            r = math.sqrt(r2)
        except Exception:
            cc = c
            r = float(np.mean(np.linalg.norm(P - c, axis=1)))
        try:
            return sg.canonical_primitive_params("sphere", (cc[0], cc[1], cc[2], r))
        except Exception:
            return None
    if op in ("ellipsoid", "box", "rounded_box"):
        R = V.copy()
        if np.linalg.det(R) < 0:
            R[:, 2] *= -1
        q = (P - c) @ R
        if op == "ellipsoid":
            # Radial unit directions have E[dir_i^2]=1/3, so moments give a
            # stable initial radius estimate; further least-squares moment
            # refinement alternates on the ellipsoid equation.
            r = np.sqrt(np.maximum(3.0 * np.mean(q * q, axis=0), 1e-8))
            for _ in range(4):
                w = q * q / np.maximum(r * r, 1e-8)
                scale = np.mean(np.sum(w, axis=1))
                if scale > 1e-8:
                    r = r * math.sqrt(scale)
            r = np.clip(r, 0.01, 5.0)
            params = (*c, *matrix_to_quat(R), *r)
        else:
            ext = np.percentile(np.abs(q), 99.8, axis=0)
            ext = np.clip(ext, 0.01, 5.0)
            if op == "rounded_box":
                rr = 0.08 * float(np.min(ext))
                params = (*c, *matrix_to_quat(R), *ext, rr)
            else:
                params = (*c, *matrix_to_quat(R), *ext)
        try:
            return sg.canonical_primitive_params(op, params)
        except Exception:
            return None
    if op in ("capsule", "cylinder", "cone", "torus"):
        # Choose axis: for torus the smallest-variance axis; for elongated
        # primitives the largest-variance axis or smallest normal-variance.
        axes = [V[:, 0], V[:, 1], V[:, 2]]
        if op == "torus":
            axes = [V[:, 2], V[:, 1], V[:, 0]]
        elif N is not None and len(N) >= 8:
            _, nv, NV = pca_frame(N)
            axes = [axes[0], NV[:, 2], NV[:, 1]]
        best = None
        best_score = float("inf")
        for axis in axes[:3]:
            try:
                R = frame_from_y_axis(axis)
                q = (P - c) @ R
                y = q[:, 1]
                rad = np.hypot(q[:, 0], q[:, 2])
                if op == "capsule":
                    r = float(np.median(rad[(np.abs(y) < 0.55 * max(np.max(np.abs(y)), 1e-4))])) if np.any(np.abs(y) < 0.55 * np.max(np.abs(y))) else float(np.median(rad))
                    r = max(r, 0.01)
                    h = max(0.0, float(np.percentile(np.abs(y), 99.5)) - r)
                    params = (*c, *matrix_to_quat(R), h, r)
                elif op == "cylinder":
                    h = max(float(np.percentile(np.abs(y), 99.5)), 0.01)
                    r = max(float(np.percentile(rad, 92)), 0.01)
                    params = (*c, *matrix_to_quat(R), h, r)
                elif op == "cone":
                    h = max(float(np.percentile(np.abs(y), 99.5)), 0.01)
                    lo = y < -0.45 * h
                    hi = y > 0.45 * h
                    r1 = float(np.percentile(rad[lo], 90)) if np.any(lo) else 0.02
                    r2 = float(np.percentile(rad[hi], 90)) if np.any(hi) else 0.02
                    r1 = max(r1, 0.005); r2 = max(r2, 0.005)
                    params = (*c, *matrix_to_quat(R), h, r1, r2)
                else:  # torus
                    p99 = float(np.percentile(rad, 99.5)); p1 = float(np.percentile(rad, 0.5))
                    Rmaj = max(0.5 * (p99 + p1), 0.02)
                    rtube = max(0.5 * (p99 - p1), 0.005)
                    params = (*c, *matrix_to_quat(R), Rmaj, rtube)
                cp = sg.canonical_primitive_params(op, params)
                # quick surface RMS as axis score
                f, _ = sg.primitive_value_grad(op, cp, P)
                score = float(np.sqrt(np.mean(f * f)))
                if score < best_score:
                    best_score = score; best = cp
            except Exception:
                continue
        return best
    return None


# ---------------------------------------------------------------------------
# Bounded deterministic coordinate refinement
# ---------------------------------------------------------------------------

def _param_scales(op: str) -> np.ndarray:
    n = sg.PARAM_COUNTS[op]
    s = np.full(n, 0.025, dtype=np.float64)
    if op == "plane":
        return np.array([0.04, 0.04, 0.04, 0.03])
    s[0:3] = 0.025  # center
    s[3:7] = 0.035  # quaternion components
    return s


def _perturb(op: str, params: Sequence[float], j: int, delta: float) -> Optional[Tuple[float, ...]]:
    p = [float(v) for v in params]
    if op == "plane":
        if j < 3:
            n = np.asarray(p[:3], dtype=np.float64)
            n[j] += delta
            ln = np.linalg.norm(n)
            if ln < 1e-6:
                return None
            n /= ln
            p[:3] = n.tolist()
        else:
            p[3] += delta
    else:
        if j < 3:
            p[j] += delta
        elif j < 7:
            q = np.asarray(p[3:7], dtype=np.float64)
            q[j - 3] += delta
            qn = np.linalg.norm(q)
            if qn < 1e-6:
                return None
            q /= qn
            if q[0] < 0:
                q = -q
            p[3:7] = q.tolist()
        else:
            idx = j
            # tail parameters are positive shape dimensions / blend radius
            v = p[idx] + delta
            if idx == 7 + 3 and op == "rounded_box":
                pass
            if v <= 1e-4:
                return None
            p[idx] = v
    if op == "rounded_box":
        # keep round strictly below minimum half extent
        p[10] = min(max(p[10], 0.0), 0.985 * min(p[7], p[8], p[9]))
    try:
        return sg.canonical_primitive_params(op, p)
    except Exception:
        return None


@dataclass
class FitObjective:
    shape: Any
    P_surf: np.ndarray
    N_surf: np.ndarray
    P_probe: np.ndarray
    V_probe: np.ndarray
    probe_weight: np.ndarray
    normal_weight: float = 0.015

    def __call__(self, op: str, params: Sequence[float]) -> float:
        try:
            f, g = sg.primitive_value_grad(op, params, self.P_surf)
            if not np.all(np.isfinite(f)):
                return 1e9
            loss = float(np.mean(f * f))
            if self.normal_weight > 0 and len(self.P_surf):
                gn = np.linalg.norm(g, axis=1, keepdims=True)
                cos = np.sum((g / np.maximum(gn, 1e-12)) * self.N_surf, axis=1)
                loss += self.normal_weight * float(np.mean((1.0 - cos) ** 2))
            if len(self.P_probe):
                fp, _ = sg.primitive_value_grad(op, params, self.P_probe)
                err = fp - self.V_probe
                # robust cap prevents one seam/irrelevant probe from dominating
                loss += float(np.sum(self.probe_weight * np.minimum(err * err, 0.5)) / max(np.sum(self.probe_weight), 1e-9)) * 0.5
            return loss
        except Exception:
            return 1e9


def make_fit_objective(shape: Any, P_seg: np.ndarray, N_seg: np.ndarray,
                       max_surf: int = 96, max_probe: int = 64) -> FitObjective:
    rng = np.random.default_rng(12345 + len(P_seg))
    P = np.asarray(P_seg, dtype=np.float64); N = np.asarray(N_seg, dtype=np.float64)
    if len(P) > max_surf:
        idx = rng.choice(len(P), size=max_surf, replace=False)
        P = P[idx]; N = N[idx]
    # probes along +/- normal offsets; cap to bounds
    if max_probe > 0:
        n_side = max(1, max_probe // 2)
        base = P[:min(len(P), n_side)]
        nr = N[:len(base)]
        offs = np.array([0.035, 0.09, -0.035, -0.09])[:max_probe]
        probes = []; vals = []; wts = []
        for k, off in enumerate(offs):
            Q = base + nr * off
            Q = np.clip(Q, shape.bounds_min[None, :], shape.bounds_max[None, :])
            probes.append(Q); vals.append(shape.value(Q)); wts.append(np.full(len(Q), 1.0 if abs(off) < 0.05 else 0.6))
        P_probe = np.concatenate(probes, axis=0)
        V_probe = np.concatenate(vals, axis=0)
        W_probe = np.concatenate(wts, axis=0)
    else:
        P_probe = np.zeros((0, 3)); V_probe = np.zeros(0); W_probe = np.zeros(0)
    return FitObjective(shape, P, N, P_probe, V_probe, W_probe)


def refine_primitive(obj: FitObjective, op: str, params: Tuple[float, ...],
                     passes: int = 3, max_evals: int = 160) -> Tuple[Tuple[float, ...], float]:
    best = tuple(params)
    best_loss = obj(op, best)
    step = _param_scales(op)
    evals = 0
    for p in range(passes):
        improved = False
        for j in range(len(best)):
            for sign in (1.0, -1.0):
                if evals >= max_evals:
                    return best, best_loss
                cand = _perturb(op, best, j, sign * step[j])
                if cand is None:
                    continue
                loss = obj(op, cand)
                evals += 1
                if loss < best_loss - 1e-12:
                    best = cand; best_loss = loss; improved = True
                    # try one extra step in successful direction
                    if evals < max_evals:
                        cand2 = _perturb(op, best, j, sign * step[j])
                        if cand2 is not None:
                            loss2 = obj(op, cand2); evals += 1
                            if loss2 < best_loss - 1e-12:
                                best = cand2; best_loss = loss2
                    break
        step *= 0.5
        if not improved and p >= 1:
            # still halve once more on failure but stop early after 3 passes
            pass
    return best, best_loss


def fit_primitive_segment(shape: Any, P_seg: np.ndarray, N_seg: np.ndarray,
                          op: str, refine: bool = True,
                          families_refine_top: int = 2) -> Optional[Dict[str, Any]]:
    p0 = initial_fit(op, P_seg, N_seg)
    if p0 is None:
        return None
    return {"op": op, "params": p0}


def discover_primitive_match(shape: Any, P_seg: np.ndarray, N_seg: np.ndarray,
                             families: Sequence[str] = PRIMITIVE_FAMILIES,
                             refine: bool = True, top_refine: int = 2) -> Optional[Dict[str, Any]]:
    P_seg = np.asarray(P_seg, dtype=np.float64); N_seg = np.asarray(N_seg, dtype=np.float64)
    if len(P_seg) < 8:
        return None
    obj = make_fit_objective(shape, P_seg, N_seg)
    initials = []
    for op in families:
        p0 = initial_fit(op, P_seg, N_seg)
        if p0 is None:
            continue
        loss = obj(op, p0)
        if not math.isfinite(loss):
            continue
        initials.append((loss, op, p0))
    if not initials:
        return None
    initials.sort(key=lambda x: x[0])
    if refine:
        # Cheap first-pass refinement of every family, then a deeper polish
        # of the most promising top_refine families. This avoids letting a
        # poor analytic initialization discard the true family.
        quick = []
        for loss0, op, p0 in initials:
            p1, l1 = refine_primitive(obj, op, p0, passes=2, max_evals=60)
            quick.append((l1, op, p1))
        quick.sort(key=lambda x: x[0])
        polished = []
        for rank, (l1, op, p1) in enumerate(quick):
            if rank < max(top_refine, 1):
                p2, l2 = refine_primitive(obj, op, p1, passes=4, max_evals=220)
                polished.append((l2, op, p2))
            else:
                polished.append((l1, op, p1))
        candidates_final = polished
    else:
        candidates_final = initials
    if refine and candidates_final:
        candidates_final.sort(key=lambda x: x[0])
        if candidates_final[0][0] > 1e-7:
            deeper = []
            for rank, (loss, op, params) in enumerate(candidates_final):
                if rank < 2:
                    p2, l2 = refine_primitive(obj, op, params, passes=6, max_evals=450)
                    deeper.append((l2, op, p2))
                else:
                    deeper.append((loss, op, params))
            candidates_final = deeper
    best = None
    best_rank = None
    min_params = min(len(p) for _, op, p in candidates_final)
    for rank, (loss, op, params) in enumerate(candidates_final):
        f, g = sg.primitive_value_grad(op, params, P_seg)
        surf_rmse = float(np.sqrt(np.mean(f * f)))
        gn = np.linalg.norm(g, axis=1, keepdims=True)
        cos = np.sum((g / np.maximum(gn, 1e-12)) * N_seg, axis=1)
        normal_err = float(np.mean(np.arccos(np.clip(cos, -1.0, 1.0))))
        res = {
            "op": op, "params": tuple(params), "objective": float(loss),
            "surface_rmse": surf_rmse, "normal_mean_deg": float(np.degrees(normal_err)),
        }
        # complexity tie-break: prefer simpler family unless materially better
        rank_score = float(loss) * (1.0 + 0.12 * (len(params) - min_params))
        if best is None or rank_score < best_rank:
            best = res; best_rank = rank_score
    return best


# ---------------------------------------------------------------------------
# Clustering / parameter program construction
# ---------------------------------------------------------------------------

def kmeans_segment_features(P: np.ndarray, N: np.ndarray, curv: Optional[np.ndarray],
                            k: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic k-means++ over position/normal/curvature features."""
    P = np.asarray(P, dtype=np.float64); N = np.asarray(N, dtype=np.float64)
    pos = P / max(np.std(P), 1e-6)
    feats = [pos * 0.45, N * 1.0]
    if curv is not None:
        c = np.asarray(curv, dtype=np.float64)
        c0 = c[:, :1] / max(np.std(c[:, 0]), 1e-6) if c.shape[1] >= 1 else np.zeros((len(P), 1))
        feats.append(np.clip(c0, -3, 3) * 0.25)
    X = np.concatenate(feats, axis=1)
    n = len(X)
    k = min(k, n)
    # k-means++ deterministic initial centers via rng
    centers = [X[rng.integers(0, n)]]
    d2 = np.sum((X - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        probs = d2 / max(np.sum(d2), 1e-12)
        idx = int(rng.choice(n, p=probs)) if np.sum(d2) > 1e-12 else int(rng.integers(0, n))
        centers.append(X[idx])
        d2 = np.minimum(d2, np.sum((X - centers[-1]) ** 2, axis=1))
    C = np.stack(centers, axis=0)
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(20):
        dist = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dist, axis=1)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for j in range(k):
            m = labels == j
            if np.any(m):
                C[j] = X[m].mean(axis=0)
    return labels


def program_from_primitives(items: Sequence[Dict[str, Any]], field_P: np.ndarray,
                            field_V: np.ndarray, surface_P: np.ndarray) -> Dict[str, Any]:
    """Build a union/subtract/intersect CSG program from primitive candidates.

    Each item has op, params, bool_op ('union'|'subtract'|'intersect').
    Returns program and validation metrics.
    """
    b = sg.ProgramBuilder()
    root = None
    for it in items:
        node = b.primitive(it["op"], it["params"])
        if root is None:
            root = node
        else:
            bop = it.get("bool_op", "union")
            root = b.combine(bop, root, node)
    if root is None:
        return {"valid": False, "error": "empty"}
    prog = b.build(root)
    f = prog.eval(field_P)
    fv = f - field_V
    fs = prog.eval(surface_P)
    return {
        "program": prog,
        "items": list(items),
        "field_rmse": float(np.sqrt(np.mean(fv * fv))),
        "field_max": float(np.max(np.abs(fv))),
        "surface_rmse": float(np.sqrt(np.mean(fs * fs))),
        "surface_max": float(np.max(np.abs(fs))),
    }


def _children_of_op(op: str) -> List[str]:
    if op == "union":
        return ["union", "add", "smooth_union"]
    if op == "subtract":
        return ["subtract", "smooth_subtract"]
    return ["intersect", "smooth_intersect"]


def greedy_primitives_for_segments(shape: Any, segments: List[Dict[str, Any]],
                                   data: Dict[str, Any], max_primitives: int = 6,
                                   target_surface_rmse: float = 0.02,
                                   families: Sequence[str] = PRIMITIVE_FAMILIES,
                                   refine: bool = True,
                                   top_refine: int = 2) -> Dict[str, Any]:
    """Fit a primitive per segment, then select a compact CSG collection.

    Candidate primitives are checked as union/subtract/intersect against the
    held-out field training samples; the smallest set meeting the target or the
    best MDL objective is retained.
    """
    field_P = data["field_train_P"]; field_V = data["field_train_V"]
    surf_P = data["surface_train"]
    candidates: List[Dict[str, Any]] = []
    for seg in segments:
        P_seg = seg["P"]; N_seg = seg["N"]
        curv = seg.get("curvature")
        match = discover_primitive_match(shape, P_seg, N_seg, families=families, refine=refine, top_refine=top_refine)
        if match is None:
            continue
        match["segment_id"] = seg.get("id", len(candidates))
        match["segment_points"] = int(len(P_seg))
        candidates.append(match)
    # de-duplicate near-identical candidates (same op and parameter proximity)
    unique = []
    for c in candidates:
        dup = False
        for u in unique:
            if u["op"] == c["op"] and len(u["params"]) == len(c["params"]):
                a = np.asarray(u["params"]); b = np.asarray(c["params"])
                if np.linalg.norm(a - b) < 1e-3 * max(1.0, np.linalg.norm(a)):
                    dup = True; break
        if not dup:
            unique.append(c)
    candidates = unique
    if not candidates:
        return {"valid": False, "items": [], "primitives": 0, "bytes": 0,
                "field_rmse": float("inf"), "surface_rmse": float("inf")}
    # cap candidate count deterministically by segment point coverage / objective
    candidates = candidates[:max_primitives]
    # greedy forward selection; try each possible first candidate and bool ops
    def score_items(items):
        res = program_from_primitives(items, field_P, field_V, surf_P)
        if not res.get("valid", True) and "program" not in res:
            return None
        prog = res["program"]
        try:
            raw = sg.serialize_program(prog)
            by = len(raw)
        except Exception:
            by = 10_000
        # MDL-style objective on training split (geometry error + byte penalty)
        mdl = res["surface_rmse"] + 0.55 * res["field_rmse"] + 2.0e-5 * by
        res["bytes"] = by
        res["mdl"] = mdl
        return res
    best_overall = None
    for start_i in range(min(len(candidates), max_primitives)):
        cur = [{"op": candidates[start_i]["op"], "params": candidates[start_i]["params"],
                "bool_op": "union", "segment_id": candidates[start_i]["segment_id"],
                "surface_rmse": candidates[start_i]["surface_rmse"]}]
        cur_res = score_items(cur)
        best_cur = cur_res
        used = {start_i}
        while len(cur) < max_primitives:
            if best_cur and best_cur["surface_rmse"] <= target_surface_rmse and len(cur) >= 1:
                break
            best_add = None
            for j, c in enumerate(candidates):
                if j in used:
                    continue
                for bop in ("union", "subtract", "intersect"):
                    trial = cur + [{"op": c["op"], "params": c["params"], "bool_op": bop,
                                    "segment_id": c["segment_id"], "surface_rmse": c["surface_rmse"]}]
                    res = score_items(trial)
                    if res is None:
                        continue
                    # require meaningful improvement or first addition
                    if res["mdl"] < best_cur["mdl"] - 1e-5:
                        if best_add is None or res["mdl"] < best_add[0]:
                            best_add = (res["mdl"], trial, res, j)
            if best_add is None:
                break
            _, cur, best_cur, j = best_add
            used.add(j)
        if best_cur is not None and (best_overall is None or best_cur["mdl"] < best_overall["mdl"]):
            best_overall = best_cur
    if best_overall is None:
        return {"valid": False, "items": [], "primitives": 0, "bytes": 0,
                "field_rmse": float("inf"), "surface_rmse": float("inf")}
    best_overall["primitives"] = len(best_overall["items"])
    best_overall["candidates_considered"] = len(candidates)
    best_overall["valid"] = True
    return best_overall


def discover_primitives(shape: Any, data: Dict[str, Any], max_primitives: int = 5,
                        target_surface_rmse: float = 0.025,
                        families: Sequence[str] = PRIMITIVE_FAMILIES,
                        refine: bool = True, segment_k: Optional[int] = None) -> Dict[str, Any]:
    """Primitive-only discovery baseline: k-means surface segmentation + fitting."""
    P = data["surface_detect"]; N = data["normals_detect"]
    rng = np.random.default_rng(7001)
    curv = None
    try:
        from geometry_features import estimate_curvature
        curv = estimate_curvature(P, N, k=8)
    except Exception:
        curv = None
    ks = [segment_k] if segment_k else list(range(1, min(max_primitives, 4) + 1))
    best = None
    for k in ks:
        labels = kmeans_segment_features(P, N, curv, k, rng)
        segments = []
        for j in range(k):
            m = labels == j
            if int(np.sum(m)) >= 12:
                segments.append({"id": j, "P": P[m], "N": N[m], "curvature": None if curv is None else curv[m]})
        res = greedy_primitives_for_segments(shape, segments, data, max_primitives=max_primitives,
                                             target_surface_rmse=target_surface_rmse,
                                             families=families, refine=refine, top_refine=1)
        if res.get("valid", False) and (best is None or res["mdl"] < best["mdl"]):
            res["segment_count"] = k
            best = res
    if best is None:
        return {"valid": False, "program": None, "items": [], "primitives": 0, "bytes": 0,
                "field_rmse": float("inf"), "surface_rmse": float("inf")}
    return best
