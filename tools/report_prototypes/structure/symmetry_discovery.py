#!/usr/bin/env python3
"""Automatic geometric symmetry discovery for arbitrary 3D shapes.

Discovers reflection planes and rotational axes without a fixed axis list:
candidate planes/axes come from point covariance, normal covariance and
farthest geometric features; candidates are refined by bounded deterministic
optimization of the reference-field residual of the transformed surface
samples.  Also reports approximate symmetry inliers/outliers/residuals and
valid spatial domain.  All detection is heuristic/empirical; confidence is not
a geometric certificate.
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
from geometry_features import ReferenceShape, pca_features

DEFAULT_TOL = 0.0045


def _subset(P: np.ndarray, max_n: int, seed: int = 123) -> np.ndarray:
    if len(P) <= max_n:
        return P
    rng = np.random.default_rng(seed)
    return P[rng.choice(len(P), size=max_n, replace=False)]


def reflect_points(P: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(np.linalg.norm(n), 1e-12)
    d = P @ n - offset
    return P - 2.0 * d[:, None] * n


def rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    x, y, z = a
    c = math.cos(angle); s = math.sin(angle); C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ], dtype=np.float64)


def rotate_points(P: np.ndarray, axis: np.ndarray, center: np.ndarray, angle: float) -> np.ndarray:
    R = rotation_matrix(axis, angle)
    return center[None, :] + (P - center[None, :]) @ R.T




def _directional_clusters(P: np.ndarray, c: np.ndarray, max_clusters: int = 8) -> List[np.ndarray]:
    """Greedy directional clustering of farthest surface points (antipodal merged)."""
    d = np.linalg.norm(P - c, axis=1)
    if len(P) < 12:
        return []
    thresh = float(np.percentile(d, 90))
    pts = P[d >= thresh]
    if len(pts) < 6:
        pts = P[np.argsort(d)[-max(6, len(P) // 10):]]
    dirs = pts - c[None, :]
    dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    clusters: List[np.ndarray] = []
    counts: List[int] = []
    for u in dirs:
        placed = False
        for j, v in enumerate(clusters):
            if abs(float(np.dot(u, v))) > 0.92:
                # align sign then running mean
                sgn = 1.0 if float(np.dot(u, v)) >= 0 else -1.0
                nv = v * counts[j] + sgn * u
                nv /= max(np.linalg.norm(nv), 1e-12)
                clusters[j] = nv; counts[j] += 1
                placed = True; break
        if not placed and len(clusters) < max_clusters:
            clusters.append(u.copy()); counts.append(1)
    # merge antipodal duplicates
    merged: List[np.ndarray] = []
    for v in clusters:
        if not any(abs(float(np.dot(v, m))) > 0.96 for m in merged):
            merged.append(v)
    return merged

def _plane_candidates(shape: ReferenceShape, P: np.ndarray, N: np.ndarray, max_candidates: int = 24) -> List[Tuple[np.ndarray, float]]:
    c = 0.5 * (P.min(axis=0) + P.max(axis=0))
    cands: List[Tuple[np.ndarray, float]] = []
    def add(n, off=None):
        n = np.asarray(n, dtype=np.float64)
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            return
        n = n / ln
        if off is None:
            off = float(np.dot(n, c))
        # canonical orientation
        for x in n:
            if abs(x) > 1e-9:
                if x < 0:
                    n = -n; off = -off
                break
        for m, o in cands:
            if abs(float(np.dot(n, m))) > 0.9999 and abs(float(off) - o) < 1e-4:
                return
        cands.append((n, float(off)))
    # point covariance eigenvectors
    X = P - c
    C = X.T @ X / max(len(P), 1)
    vals, vecs = np.linalg.eigh(C)
    for j in range(3):
        add(vecs[:, j])
    # normal covariance eigenvectors
    U = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    Cn = U.T @ U / max(len(P), 1)
    _, nvecs = np.linalg.eigh(Cn)
    for j in range(3):
        add(nvecs[:, j])
    # farthest feature directions from centroid (handles isotropic covariance)
    d = np.linalg.norm(P - c, axis=1)
    order = np.argsort(d)[::-1]
    picked = []
    for idx in order:
        v = P[idx] - c
        if np.linalg.norm(v) < 1e-8:
            continue
        vn = v / np.linalg.norm(v)
        if all(abs(float(np.dot(vn, p))) < 0.94 for p in picked):
            picked.append(vn)
            add(vn)
        if len(picked) >= 6 or len(cands) >= max_candidates:
            break
    # farthest directional clusters (handles isotropic/degenerate covariance)
    dcl = _directional_clusters(np.asarray(P), c, max_clusters=6)
    for v in dcl:
        add(v)
    for i in range(len(dcl)):
        for j in range(i + 1, len(dcl)):
            ssum = dcl[i] + dcl[j]; sdiff = dcl[i] - dcl[j]
            if np.linalg.norm(ssum) > 1e-6:
                add(ssum)
            if np.linalg.norm(sdiff) > 1e-6:
                add(sdiff)
            if len(cands) >= max_candidates:
                break
        if len(cands) >= max_candidates:
            break
    # normals as plane normals too (local flat regions)
    for j in range(min(6, len(P))):
        add(U[(j * 37) % len(U)])
        if len(cands) >= max_candidates:
            break
    return cands


def refine_reflection(shape: ReferenceShape, P: np.ndarray, n0: np.ndarray, off0: float,
                      passes: int = 12) -> Dict[str, Any]:
    """Trimmed Levenberg--Marquardt plane refinement on transformed residuals."""
    n = np.asarray(n0, dtype=np.float64)
    n = n / max(np.linalg.norm(n), 1e-12)
    P = np.asarray(P, dtype=np.float64)

    def residuals(nn, oo):
        T = reflect_points(P, nn, oo)
        return shape.value(T)
    # 1D offset scan along initial normal to avoid sample-skew offset traps
    proj = P @ n
    lo, hi = float(np.percentile(proj, 5)), float(np.percentile(proj, 95))
    grid = np.linspace(lo, hi, 17)
    best_off = float(off0); best_cost = float("inf")
    for o in grid:
        r = residuals(n, float(o))
        vals = np.sort(np.abs(r))
        cost = float(np.mean(vals[:max(8, int(0.85 * len(vals)))] ** 2))
        if cost < best_cost:
            best_cost = cost; best_off = float(o)
    off = best_off
    keep_frac = 0.85
    lam = 1e-2
    for it in range(passes):
        r0 = residuals(n, off)
        # active inlier mask (smallest |r|); recomputed each iteration
        order = np.argsort(np.abs(r0))
        nkeep = max(8, int(keep_frac * len(r0)))
        mask = order[:nkeep]
        cost0 = float(np.mean(r0[mask] ** 2))
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(n, ref); u /= max(np.linalg.norm(u), 1e-12)
        v = np.cross(n, u)
        eps = 1e-4
        def eval_delta(d):
            nn = n + d[0] * u + d[1] * v
            nn = nn / max(np.linalg.norm(nn), 1e-12)
            return residuals(nn, off + d[2]), nn
        J = np.zeros((len(mask), 3))
        for j in range(3):
            d = np.zeros(3); d[j] = eps
            rj, _ = eval_delta(d)
            J[:, j] = (rj[mask] - r0[mask]) / eps
        H = J.T @ J
        g = J.T @ r0[mask]
        accepted = False
        for _ in range(8):
            A = H + lam * (np.diag(np.maximum(np.diag(H), 1e-6)) + 1e-9 * np.eye(3))
            try:
                delta = -np.linalg.solve(A, g)
            except Exception:
                break
            # cap tangent/offset step
            if np.linalg.norm(delta[:2]) > 0.35:
                delta[:2] *= 0.35 / np.linalg.norm(delta[:2])
            delta[2] = float(np.clip(delta[2], -0.15, 0.15))
            r1, nn = eval_delta(delta)
            cost1 = float(np.mean(r1[mask] ** 2))
            if cost1 < cost0 - 1e-16:
                n = nn; off = off + float(delta[2]); lam = max(lam * 0.4, 1e-7); accepted = True
                break
            lam *= 5.0
        if not accepted:
            lam = min(lam * 3.0, 1e6)
        if accepted and cost1 < 1e-18:
            break
    T = reflect_points(P, n, off)
    resid = np.abs(shape.value(T))
    rmse_all = float(np.sqrt(np.mean(resid * resid)))
    inl = resid <= 0.012
    rmse_in = float(np.sqrt(np.mean(resid[inl] ** 2))) if np.any(inl) else float("inf")
    return {"normal": n, "offset": float(off), "rmse": rmse_in, "rmse_all": rmse_all,
            "inlier_fraction": float(np.mean(inl)), "max_abs": float(np.max(resid)),
            "residuals": resid}


def axis_candidates(P: np.ndarray, N: np.ndarray, max_axes: int = 16) -> List[np.ndarray]:
    c = 0.5 * (P.min(axis=0) + P.max(axis=0))
    X = P - c
    C = X.T @ X / max(len(P), 1)
    _, vecs = np.linalg.eigh(C)
    U = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    _, nvecs = np.linalg.eigh(U.T @ U / max(len(P), 1))
    cands: List[np.ndarray] = []
    def add(v):
        v = np.asarray(v, dtype=np.float64)
        if np.linalg.norm(v) < 1e-9:
            return
        v = v / np.linalg.norm(v)
        if any(abs(float(np.dot(v, u))) > 0.995 for u in cands):
            return
        cands.append(v)
    for j in range(3):
        add(vecs[:, j]); add(nvecs[:, j])
    for v in _directional_clusters(P, c, max_clusters=6):
        add(v)
        if len(cands) >= max_axes:
            break
    d = np.linalg.norm(P - c, axis=1)
    order = np.argsort(d)[::-1]
    for idx in order[:min(200, len(P))]:
        add(P[idx] - c)
        if len(cands) >= max_axes:
            break
    return cands[:max_axes]


def refine_rotation(shape: ReferenceShape, P: np.ndarray, axis: np.ndarray,
                    center: np.ndarray, theta0: float, passes: int = 12) -> Dict[str, Any]:
    """Trimmed Levenberg--Marquardt axis/center/angle refinement."""
    axis = np.asarray(axis, dtype=np.float64)
    axis /= max(np.linalg.norm(axis), 1e-12)
    center = np.asarray(center, dtype=np.float64).copy()
    theta = float(theta0)
    P = np.asarray(P, dtype=np.float64)
    theta_lo = theta0 - 0.12
    theta_hi = theta0 + 0.12

    def residuals(ax, ctr, th):
        T = rotate_points(P, ax, ctr, th)
        return shape.value(T)
    keep_frac = 0.90
    lam = 1e-2
    r0 = residuals(axis, center, theta)
    for it in range(passes):
        order = np.argsort(np.abs(r0))
        nkeep = max(8, int(keep_frac * len(r0)))
        mask = order[:nkeep]
        cost0 = float(np.mean(r0[mask] ** 2))
        ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(axis, ref); u /= max(np.linalg.norm(u), 1e-12)
        v = np.cross(axis, u)
        eps = 1e-4
        def eval_delta(d):
            ax = axis + d[0] * u + d[1] * v
            ax = ax / max(np.linalg.norm(ax), 1e-12)
            ctr = center + d[2:5]
            th = float(np.clip(theta + d[5], theta_lo, theta_hi))
            return residuals(ax, ctr, th), ax, ctr, th
        J = np.zeros((len(mask), 6))
        for j in range(6):
            d = np.zeros(6); d[j] = eps
            rj, _, _, _ = eval_delta(d)
            J[:, j] = (rj[mask] - r0[mask]) / eps
        H = J.T @ J
        g = J.T @ r0[mask]
        accepted = False
        for _ in range(8):
            A = H + lam * (np.diag(np.maximum(np.diag(H), 1e-6)) + 1e-9 * np.eye(6))
            try:
                delta = -np.linalg.solve(A, g)
            except Exception:
                break
            if np.linalg.norm(delta[:2]) > 0.30:
                delta[:2] *= 0.30 / np.linalg.norm(delta[:2])
            delta[2:5] = np.clip(delta[2:5], -0.12, 0.12)
            delta[5] = float(np.clip(delta[5], -0.10, 0.10))
            r1, ax1, ctr1, th1 = eval_delta(delta)
            cost1 = float(np.mean(r1[mask] ** 2))
            if cost1 < cost0 - 1e-16:
                axis, center, theta, r0 = ax1, ctr1, th1, r1
                lam = max(lam * 0.4, 1e-7); accepted = True
                break
            lam *= 5.0
        if not accepted:
            lam = min(lam * 3.0, 1e6)
        if accepted and cost1 < 1e-18:
            break
    theta = (theta + math.pi) % (2.0 * math.pi) - math.pi
    T = rotate_points(P, axis, center, theta)
    resid = np.abs(shape.value(T))
    rmse = float(np.sqrt(np.mean(resid * resid)))
    return {"axis": axis, "center": center, "angle": theta, "rmse": rmse,
            "max_abs": float(np.max(resid)), "residuals": resid}


def discover_symmetry(shape: ReferenceShape, P: np.ndarray, N: np.ndarray,
                      tol: float = DEFAULT_TOL, max_points: int = 128) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(4242 + len(P))
    Ps = _subset(np.asarray(P, dtype=np.float64), max_points)
    Ns = _subset(np.asarray(N, dtype=np.float64), max_points)
    P_full = np.asarray(P, dtype=np.float64)
    c = 0.5 * (P_full.min(axis=0) + P_full.max(axis=0))
    # --------------------------- reflections ---------------------------
    refl_results = []
    for n0, off0 in _plane_candidates(shape, np.asarray(P), np.asarray(N)):
        rr = refine_reflection(shape, _subset(Ps, 96), n0, off0, passes=12)
        # canonicalize plane orientation (first non-zero normal component positive)
        nn_c = rr["normal"].copy(); oo_c = float(rr["offset"])
        for x in nn_c:
            if abs(x) > 1e-9:
                if x < 0:
                    nn_c = -nn_c; oo_c = -oo_c
                break
        rr["normal"] = nn_c; rr["offset"] = oo_c
        if rr["rmse"] <= 0.0025 and rr["inlier_fraction"] >= 0.85:
            dup = False
            for prev in refl_results:
                nn = rr["normal"]
                if abs(float(np.dot(nn, prev["normal"]))) > 0.999 and abs(rr["offset"] - prev["offset"]) < 1e-3:
                    dup = True; break
            if not dup:
                refl_results.append(rr)
    refl_results.sort(key=lambda x: (x["rmse"], x["rmse_all"]))
    out_reflections = []
    for rr in refl_results[:16]:
        # evaluate residual on full detection cloud for approximate symmetry stats
        T_full = reflect_points(P, rr["normal"], rr["offset"])
        resid_full = np.abs(shape.value(T_full))
        inliers = resid_full <= 0.012
        inlier_frac = float(np.mean(inliers))
        valid_domain = None
        if np.any(inliers):
            valid_domain = {"min": P[inliers].min(axis=0).tolist(),
                            "max": P[inliers].max(axis=0).tolist()}
        outlier_domain = None
        if np.any(~inliers):
            outlier_domain = {"min": P[~inliers].min(axis=0).tolist(),
                              "max": P[~inliers].max(axis=0).tolist(),
                              "fraction": float(np.mean(~inliers)),
                              "max_residual": float(np.max(resid_full[~inliers]))}
        out_reflections.append({
            "type": "reflection",
            "normal": rr["normal"].tolist(),
            "offset": float(rr["offset"]),
            "plane_center": (rr["normal"] * rr["offset"]).tolist(),
            "rmse": float(np.sqrt(np.mean(resid_full[inliers] ** 2))) if np.any(inliers) else float("inf"),
            "rmse_all": float(np.sqrt(np.mean(resid_full * resid_full))),
            "max_abs": float(np.max(resid_full)),
            "confidence": float(1.0 / (1.0 + (float(np.sqrt(np.mean(resid_full[inliers] ** 2))) if np.any(inliers) else 1.0) / max(tol * 0.15, 1e-6))),
            "accepted": bool(np.mean(inliers) >= 0.85 and (float(np.sqrt(np.mean(resid_full[inliers] ** 2))) if np.any(inliers) else 1.0) <= 0.0025),
            "approximate": bool(inlier_frac < 0.995),
            "inlier_fraction": inlier_frac,
            "outlier_fraction": float(np.mean(~inliers)),
            "valid_domain": valid_domain,
            "asymmetric_residual_domain": outlier_domain,
            "residual_rms_inliers": float(np.sqrt(np.mean(resid_full[inliers] ** 2))) if np.any(inliers) else 0.0,
            "residual_rms_outliers": float(np.sqrt(np.mean(resid_full[~inliers] ** 2))) if np.any(~inliers) else 0.0,
        })
    # --------------------------- rotations ---------------------------
    rot_results = []
    # candidate optimizer subset is smaller; refined candidates are validated
    # on the detection cloud.
    Pr = _subset(np.asarray(P, dtype=np.float64), min(max_points, 96))
    rot_axes = axis_candidates(np.asarray(P), np.asarray(N), max_axes=10)
    for rr0 in out_reflections:
        v = np.asarray(rr0["normal"], dtype=np.float64)
        if not any(abs(float(np.dot(v, a))) > 0.997 for a in rot_axes):
            rot_axes.append(v)
        if len(rot_axes) >= 16:
            break
    angles_base = list(np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)[1:])
    for n in range(2, 13):
        a = 2.0 * math.pi / n
        if all(abs(a - b) > 0.04 for b in angles_base):
            angles_base.append(a)
    angles_base = np.asarray(sorted(angles_base), dtype=np.float64)
    P_arr = np.asarray(P, dtype=np.float64)
    P_coarse = _subset(P_arr, 64)
    center_cands = [c, P_arr.mean(axis=0), np.median(P_arr, axis=0)]
    for axis in rot_axes:
        best_center = None; best_errs = None; best_min = float("inf")
        for cc in center_cands:
            errs = []
            for th in angles_base:
                T = rotate_points(P_coarse, axis, cc, th)
                f = shape.value(T)
                errs.append(float(np.sqrt(np.mean(f * f))))
            errs = np.asarray(errs)
            if float(np.min(errs)) < best_min:
                best_min = float(np.min(errs)); best_center = cc; best_errs = errs
        errs = best_errs; c_use = best_center
        order = np.argsort(errs)
        chosen = []
        for idx in order:
            if all(min(abs(angles_base[idx] - angles_base[j]), 2 * math.pi - abs(angles_base[idx] - angles_base[j])) > 0.12 for j in chosen):
                chosen.append(int(idx))
            if len(chosen) >= 3:
                break
        best_axis = None
        for idx in chosen:
            rr = refine_rotation(shape, Pr, axis, c_use, float(angles_base[idx]), passes=12)
            if rr["rmse"] <= tol:
                if best_axis is None or rr["rmse"] < best_axis["rmse"]:
                    best_axis = rr
        if best_axis is None:
            continue
        ax = best_axis["axis"]; ctr = best_axis["center"]
        val_angles = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)[1:]
        cont_err = np.array([float(np.sqrt(np.mean(shape.value(rotate_points(Ps, ax, ctr, th)) ** 2))) for th in val_angles])
        cont_count = int(np.sum(cont_err <= max(tol * 1.5, 0.0015)))
        continuous = bool(cont_count >= 30)
        T_full = rotate_points(P_arr, ax, ctr, best_axis["angle"])
        resid_full = np.abs(shape.value(T_full))
        rmse_full = float(np.sqrt(np.mean(resid_full * resid_full)))
        if rmse_full > max(tol * 1.5, 0.006):
            continue
        wrapped = (best_axis["angle"] + math.pi) % (2.0 * math.pi) - math.pi
        if continuous:
            theta = math.pi / 2.0
            ordr = None
        else:
            if abs(wrapped) < 0.10:
                continue
            best_n = None
            for n in range(12, 1, -1):
                th_n = 2.0 * math.pi / n
                Tn = rotate_points(Pr, ax, ctr, th_n)
                fn = shape.value(Tn)
                rn = float(np.sqrt(np.mean(fn * fn)))
                if rn <= max(tol * 1.2, rmse_full * 2.0 + 1e-5):
                    best_n = n; break
            if best_n is None:
                period = abs(wrapped)
                cand_n = 2.0 * math.pi / period
                if abs(cand_n - round(cand_n)) < 0.12 and 2 <= round(cand_n) <= 12:
                    best_n = int(round(cand_n))
            if best_n is None:
                continue
            ordr = int(best_n)
            theta = 2.0 * math.pi / ordr
            Tf = rotate_points(P_arr, ax, ctr, theta)
            rf = np.abs(shape.value(Tf))
            if float(np.sqrt(np.mean(rf * rf))) > max(tol * 1.5, 0.006):
                continue
        if theta > math.pi:
            theta = 2.0 * math.pi - theta
        if theta < 0.10 and not continuous:
            continue
        rot = {
            "type": "rotation", "axis": ax.tolist(), "center": ctr.tolist(),
            "angle_rad": float(theta), "angle_deg": float(math.degrees(theta)),
            "order": ordr, "continuous": continuous,
            "coarse_angles_within_tol": cont_count, "rmse": rmse_full,
            "max_abs": float(np.max(resid_full)),
            "confidence": float(1.0 / (1.0 + rmse_full / max(tol * 0.15, 1e-6))),
            "accepted": True,
        }
        dup = False
        for prev in rot_results:
            if abs(float(np.dot(rot["axis"], prev["axis"]))) > 0.999:
                if prev.get("continuous") and rot.get("continuous"):
                    dup = True; break
                if prev.get("order") == rot.get("order") and prev.get("order") is not None:
                    dup = True; break
                if prev.get("order") is None and rot.get("order") is None and abs(rot["angle_rad"] - prev["angle_rad"]) < 0.08:
                    dup = True; break
        if not dup:
            rot_results.append(rot)
    rot_results.sort(key=lambda x: (0 if x["continuous"] else 1, -(x["order"] or 0), x["rmse"]))
    discrete = [r for r in rot_results if not r["continuous"]]
    continuous_rots = [r for r in rot_results if r["continuous"]]
    return {
        "reflections": out_reflections,
        "rotations": rot_results,
        "best_reflection": out_reflections[0] if out_reflections else None,
        "best_discrete_rotation": discrete[0] if discrete else None,
        "continuous_rotation": continuous_rots[0] if continuous_rots else None,
        "tolerance": tol,
        "reflection_count": len(out_reflections),
        "rotation_count": len(rot_results),
        "runtime_sec": time.perf_counter() - t0,
    }


def evaluate_symmetry_accuracy(dataset: Dict[str, Any], results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Check detected symmetry against explicit geometric design expectations."""
    checks = []
    for name, data in dataset.items():
        if name == "rabbit":
            continue
        exp = data["shape"].expected_symmetry
        if not exp:
            continue
        res = results.get(name)
        if res is None:
            continue
        ok = True
        detail = {}
        if exp.get("reflection_any"):
            found_any = len(res.get("reflections", [])) > 0
            detail["reflection_any"] = bool(found_any)
            ok = ok and found_any
        if exp.get("continuous_rot") or exp.get("continuous_rot_axis_local_y"):
            found_cont = res.get("continuous_rotation") is not None
            detail["continuous_rotation"] = bool(found_cont)
            ok = ok and found_cont
        if "reflection_plane" in exp:
            n = np.asarray(exp["reflection_plane"][:3], dtype=np.float64)
            n /= np.linalg.norm(n)
            off = float(exp["reflection_plane"][3])
            found = None
            for r in res["reflections"]:
                rn = np.asarray(r["normal"])
                if abs(float(np.dot(rn, n))) > 0.985 and abs(r["offset"] - off) < 0.02:
                    found = r; break
            detail["reflection"] = bool(found is not None)
            ok = ok and found is not None
        if "reflection_planes" in exp:
            ok_all = True
            for pl in exp["reflection_planes"]:
                n = np.asarray(pl[:3], dtype=np.float64); n /= np.linalg.norm(n)
                off = float(pl[3])
                found = any(abs(float(np.dot(r["normal"], n))) > 0.985 and abs(r["offset"] - off) < 0.02 for r in res["reflections"])
                if not found:
                    ok_all = False
            detail["reflection_planes_all"] = bool(ok_all)
            ok = ok and ok_all
        if "rotation_axis" in exp:
            ax = np.asarray(exp["rotation_axis"], dtype=np.float64); ax /= np.linalg.norm(ax)
            want_order = exp.get("rotation_order")
            found = False
            for r in res["rotations"]:
                ra = np.asarray(r["axis"]); ra /= np.linalg.norm(ra)
                if abs(float(np.dot(ra, ax))) > 0.98:
                    if want_order is None or (r.get("order") == want_order) or r.get("continuous") or want_order == 0:
                        found = True
            detail["rotation"] = bool(found)
            ok = ok and found
        if "rotation_axes" in exp:
            want_order = exp.get("rotation_order")
            ok_all = True
            for axv in exp["rotation_axes"]:
                ax = np.asarray(axv, dtype=np.float64); ax /= np.linalg.norm(ax)
                found = any(abs(float(np.dot(r["axis"], ax))) > 0.97 and (r.get("order") == want_order or r.get("continuous"))
                            for r in res["rotations"])
                if not found:
                    ok_all = False
            detail["rotation_axes_all"] = bool(ok_all)
            ok = ok and ok_all
        checks.append({"shape": name, "expected": exp, "correct": bool(ok), "detail": detail})
    return {"eligible": len(checks), "correct": sum(1 for c in checks if c["correct"]), "checks": checks}


if __name__ == "__main__":
    from geometry_features import build_dataset, build_shape_data
    shapes = build_dataset()
    ds = {s.name: build_shape_data(s, n_detect=256, n_train=64, n_val=64, n_field_u=8, n_field_near=8) for s in shapes}
    out = {}
    t = time.perf_counter()
    for name in ["ellipsoid", "rounded_box", "torus", "bilateral_symmetric", "multiple_symmetry_planes",
                 "rotational_ring6", "grid_2x3_spheres", "near_symmetric_asymmetric", "linear_varied"]:
        if name not in ds:
            continue
        d = ds[name]
        r = discover_symmetry(d["shape"], d["surface_detect"], d["normals_detect"])
        out[name] = r
        print(name, "refl", r["reflection_count"], "rot", r["rotation_count"],
              "bestRe", r["best_reflection"]["rmse"] if r["best_reflection"] else None,
              "bestRot", (r["best_discrete_rotation"]["order"], round(r["best_discrete_rotation"]["rmse"], 4)) if r["best_discrete_rotation"] else None,
              "cont", r["continuous_rotation"] is not None, f"{r['runtime_sec']:.2f}s")
    print("total", time.perf_counter() - t)
