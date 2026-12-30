#!/usr/bin/env python3
"""Parametric patch representation prototype: automatic octree surface
decomposition into local PCA charts and bicubic Bezier patch fitting.

The representation exposes surface queries only (closest patch point, normal,
curvature proxy, patch coverage/seams).  It deliberately does not pretend to
provide a global signed-distance field query; GPU execution uses a patch
evaluation kernel and a tessellated ray-triangle intersection kernel instead
of SDF ray marching.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from base import BaseModel, DOMAIN_HALF, normalize_rows, pack_payload, unpack_payload


def bernstein(t: np.ndarray, deg: int) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    return np.stack([math.comb(deg, i) * (t ** i) * ((1.0 - t) ** (deg - i))
                     for i in range(deg + 1)], axis=1)


def bezier_basis_uv(u: np.ndarray, v: np.ndarray, deg: int) -> np.ndarray:
    Bu = bernstein(u, deg); Bv = bernstein(v, deg)
    return np.einsum("ni,nj->nij", Bu, Bv).reshape(len(u), (deg + 1) ** 2)


def bezier_deriv_basis_uv(u: np.ndarray, v: np.ndarray, deg: int) -> Tuple[np.ndarray, np.ndarray]:
    # derivative wrt u and v
    u = np.asarray(u, dtype=np.float64); v = np.asarray(v, dtype=np.float64)
    Bu = bernstein(u, deg - 1); Bv = bernstein(v, deg - 1)
    if deg >= 1:
        dBu = deg * (np.concatenate([-Bu, np.zeros((len(u), 1))], axis=1)
                     + np.concatenate([np.zeros((len(u), 1)), Bu], axis=1))
        dBv = deg * (np.concatenate([-Bv, np.zeros((len(v), 1))], axis=1)
                     + np.concatenate([np.zeros((len(v), 1)), Bv], axis=1))
    else:
        dBu = np.zeros((len(u), deg + 1)); dBv = np.zeros((len(v), deg + 1))
    Bufull = bernstein(u, deg); Bvfull = bernstein(v, deg)
    du = np.einsum("ni,nj->nij", dBu, Bvfull).reshape(len(u), (deg + 1) ** 2)
    dv = np.einsum("ni,nj->nij", Bufull, dBv).reshape(len(v), (deg + 1) ** 2)
    return du, dv


def _surface_decompose(P: np.ndarray, N: np.ndarray, max_patches: int,
                       min_points: int = 24) -> List[np.ndarray]:
    """Deterministic spatial octree partition of surface sample indices."""
    groups = [np.arange(len(P))]
    while len(groups) < max_patches:
        # pick group with largest bbox diagonal * sqrt(count)
        best_i = -1; best_score = -1.0; best_axis = 0; best_mid = 0.0
        for i, idx in enumerate(groups):
            if len(idx) < 2 * min_points:
                continue
            pts = P[idx]
            lo = pts.min(axis=0); hi = pts.max(axis=0)
            diag = float(np.linalg.norm(hi - lo))
            score = diag * math.sqrt(len(idx))
            if score > best_score:
                axis = int(np.argmax(hi - lo))
                if hi[axis] - lo[axis] < 1e-5:
                    continue
                best_i = i; best_score = score; best_axis = axis
                best_mid = float(np.median(pts[:, axis]))
        if best_i < 0:
            break
        idx = groups.pop(best_i); pts = P[idx]
        left = idx[pts[:, best_axis] <= best_mid]; right = idx[pts[:, best_axis] > best_mid]
        if len(left) < min_points or len(right) < min_points:
            groups.append(idx); break
        groups.append(left); groups.append(right)
    # ensure deterministic order
    groups.sort(key=lambda a: tuple(np.round(P[a].mean(axis=0), 6)) + (len(a),))
    return groups


def fit_bezier_to_points(P: np.ndarray, deg: int = 3, ridge: float = 1e-7) -> Tuple[np.ndarray, Dict[str, Any]]:
    P = np.asarray(P, dtype=np.float64)
    c = P.mean(axis=0)
    X = P - c
    if len(P) >= 3:
        cov = X.T @ X / max(len(P), 1)
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        V = vecs[:, order]
    else:
        V = np.eye(3)
    # use two principal directions as chart plane; flip signs deterministic
    for a in range(3):
        j = int(np.argmax(np.abs(V[:, a])))
        if V[j, a] < 0:
            V[:, a] *= -1
    a_vals = X @ V[:, 0]; b_vals = X @ V[:, 1]
    span_a = float(np.percentile(a_vals, 99) - np.percentile(a_vals, 1)) if len(P) > 5 else float(np.ptp(a_vals))
    span_b = float(np.percentile(b_vals, 99) - np.percentile(b_vals, 1)) if len(P) > 5 else float(np.ptp(b_vals))
    span_a = max(span_a, 1e-4); span_b = max(span_b, 1e-4)
    u = np.clip((a_vals - np.percentile(a_vals, 1)) / span_a, 0.0, 1.0) if len(P) > 5 else np.clip((a_vals - a_vals.min()) / span_a, 0.0, 1.0)
    v = np.clip((b_vals - np.percentile(b_vals, 1)) / span_b, 0.0, 1.0) if len(P) > 5 else np.clip((b_vals - b_vals.min()) / span_b, 0.0, 1.0)
    A = bezier_basis_uv(u, v, deg)
    # damped least squares so degenerate charts stay bounded
    AtA = A.T @ A
    scale = float(np.mean(np.diag(AtA))) if AtA.size else 1.0
    rhs = A.T @ P
    try:
        ctrl = np.linalg.solve(AtA + ridge * max(scale, 1e-8) * np.eye(A.shape[1]), rhs)
    except np.linalg.LinAlgError:
        ctrl = np.linalg.lstsq(A, P, rcond=None)[0]
    fit_rmse = float(np.sqrt(np.mean(np.sum((A @ ctrl - P) ** 2, axis=1)))) if len(P) else 0.0
    # keep control lattice inside a bounded neighborhood of the chart points
    lo = P.min(axis=0) - 0.12; hi = P.max(axis=0) + 0.12
    ctrl = np.clip(ctrl, lo[None, :], hi[None, :])
    return ctrl, {"points": int(len(P)), "fit_rmse": fit_rmse, "center": c.tolist(),
                  "span": [span_a, span_b]}


class BezierPatchModel(BaseModel):
    family = "parametric_patches"
    variant = "auto_octree_bicubic_bezier"
    float_keys = ("controls",)
    capabilities = {
        "field_query": False, "surface_query": True, "gradient": False,
        "bounds": True, "exact_sdf": False, "topology": False,
        "semantics": "piecewise bicubic Bezier surface patches fitted from automatic surface decomposition; no global field/SDF query; seams not guaranteed watertight",
        "intersection": "patch evaluation + tessellated ray-triangle proxy (not SDF ray marching)",
    }

    @classmethod
    def fit(cls, shape_name: str, split: Dict[str, Any], max_patches: int = 24,
            degree: int = 3, grid: int = 7) -> "BezierPatchModel":
        t0 = time.perf_counter()
        m = cls(shape_name, {"max_patches": int(max_patches), "degree": int(degree), "grid": int(grid)})
        P = split["surface_fit"]["P"]; N = split["surface_fit"]["N"]
        min_pts = 24 if int(degree) >= 3 else 12
        groups = _surface_decompose(P, N, int(max_patches), min_points=min_pts)
        controls = []; flips = []; patch_stats = []
        for g in groups:
            if len(g) >= 6:
                ctrl, st = fit_bezier_to_points(P[g], deg=degree)
            elif len(g) > 0:
                ctrl, st = fit_bezier_to_points(P[g], deg=degree, ridge=1e-3)
            else:
                continue
            # orient normal at chart center using mean reference normal
            bu, bv = bezier_deriv_basis_uv(np.array([0.5]), np.array([0.5]), degree)
            du = (bu @ ctrl)[0]; dv = (bv @ ctrl)[0]
            n = np.cross(du, dv)
            mean_n = N[g].mean(axis=0) if len(g) else np.array([0.0, 0.0, 1.0])
            flip = 1 if float(np.dot(n, mean_n)) >= 0 else -1
            controls.append(ctrl.reshape((degree + 1) ** 2, 3))
            flips.append(flip)
            patch_stats.append(st)
        m.ar["controls"] = np.stack(controls)  # P,16,3
        m.ar["flips"] = np.asarray(flips, dtype=np.int32)
        m.meta = {"max_patches": int(max_patches), "patches": int(len(controls)),
                  "degree": int(degree), "grid": int(grid),
                  "surface_fit_points": int(len(P)),
                  "fit_rmse_mean": float(np.mean([s["fit_rmse"] for s in patch_stats])) if patch_stats else None,
                  "fit_rmse_max": float(np.max([s["fit_rmse"] for s in patch_stats])) if patch_stats else None,
                  "patch_points": [s["points"] for s in patch_stats],
                  "watertight_guarantee": False, "continuity": "G0/G1 measured, not guaranteed",
                  "surface_only": True}
        m._grid = None
        m._seam_stats = m._compute_seam_stats()
        m.fit_time_sec = time.perf_counter() - t0
        return m

    @property
    def _degree(self) -> int:
        return int(self.meta.get("degree", 3))

    def patch_eval(self, patch_idx: np.ndarray, u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        patch_idx = np.asarray(patch_idx, dtype=np.int64)
        u = np.asarray(u, dtype=np.float64); v = np.asarray(v, dtype=np.float64)
        deg = self._degree
        A = bezier_basis_uv(u, v, deg)
        duA, dvA = bezier_deriv_basis_uv(u, v, deg)
        C = self.ar["controls"][patch_idx]  # N,16,3
        pos = np.einsum("nt,ntc->nc", A, C)
        du = np.einsum("nt,ntc->nc", duA, C)
        dv = np.einsum("nt,ntc->nc", dvA, C)
        n = np.cross(du, dv)
        flips = self.ar["flips"][patch_idx].astype(np.float64)
        n = normalize_rows(n) * flips[:, None]
        return pos, n, (du, dv)

    def _grid_positions(self) -> np.ndarray:
        if self._grid is not None:
            return self._grid
        g = int(self.meta.get("grid", 7))
        ts = np.linspace(0.0, 1.0, g)
        U, V = np.meshgrid(ts, ts, indexing="ij")
        u = U.ravel(); v = V.ravel()
        P = int(self.meta.get("patches", 0))
        out = np.zeros((P, len(u), 3), dtype=np.float64)
        for pi in range(P):
            A = bezier_basis_uv(u, v, self._degree)
            out[pi] = A @ self.ar["controls"][pi]
        self._grid = out
        return out

    def _compute_seam_stats(self) -> Dict[str, Any]:
        P = int(self.meta.get("patches", 0))
        if P < 2:
            return {"seam_pairs": 0, "seam_gap_rms": 0.0, "seam_gap_max": 0.0,
                    "seam_normal_deg_mean": 0.0, "seam_normal_deg_max": 0.0}
        deg = self._degree
        nline = 13
        t = np.linspace(0.0, 1.0, nline)
        bpts = []; bn = []
        for pi in range(P):
            us = [t, t, np.zeros(nline), np.ones(nline)]
            vs = [np.zeros(nline), np.ones(nline), t, t]
            for u, v in zip(us, vs):
                pos, nor, _ = self.patch_eval(np.full(nline, pi), u, v)
                bpts.append(pos); bn.append(nor)
        allp = np.concatenate(bpts, axis=0); alln = np.concatenate(bn, axis=0)
        per_patch = 4 * nline
        gaps = []; angs = []
        for pi in range(P):
            idx_pi = slice(pi * per_patch, (pi + 1) * per_patch)
            qp = allp[idx_pi]; qn = alln[idx_pi]
            other = np.ones((P, per_patch), dtype=bool); other[pi] = False
            op = allp.reshape(P * per_patch, 3)[other.ravel()]
            on = alln.reshape(P * per_patch, 3)[other.ravel()]
            for k in range(per_patch):
                dd = np.linalg.norm(op - qp[k][None, :], axis=1)
                j = int(np.argmin(dd))
                gaps.append(float(dd[j]))
                c = np.clip(float(np.dot(qn[k], on[j])), -1.0, 1.0)
                angs.append(float(np.degrees(np.arccos(c))))
        gaps = np.asarray(gaps); angs = np.asarray(angs)
        return {"seam_pairs": int(len(gaps)), "seam_gap_rms": float(np.sqrt(np.mean(gaps ** 2))),
                "seam_gap_max": float(np.max(gaps)), "seam_gap_mean": float(np.mean(gaps)),
                "seam_normal_deg_mean": float(np.mean(angs)),
                "seam_normal_deg_max": float(np.max(angs))}

    def project_surface(self, Q: np.ndarray) -> Dict[str, np.ndarray]:
        Q = np.asarray(Q, dtype=np.float64).reshape(-1, 3)
        G = int(self.meta.get("grid", 7))
        Pn = int(self.meta.get("patches", 0))
        grid = self._grid_positions()  # Pn,G*G,3
        ts = np.linspace(0.0, 1.0, G)
        U, V = np.meshgrid(ts, ts, indexing="ij")
        uu = U.ravel(); vv = V.ravel()
        allpos = grid.reshape(-1, 3)
        # distance Q (m,3) to grid points (K,3)
        d2 = np.sum((Q[:, None, :] - allpos[None, :, :]) ** 2, axis=2)
        best = np.argmin(d2, axis=1)
        patch = best // (G * G)
        gidx = best % (G * G)
        u = uu[gidx].copy(); v = vv[gidx].copy()
        # per-patch Gauss-Newton refinement of nearest surface point
        for pi in np.unique(patch):
            sel = np.nonzero(patch == pi)[0]
            q = Q[sel]
            ui = u[sel].copy(); vi = v[sel].copy()
            for _ in range(4):
                A = bezier_basis_uv(ui, vi, self._degree)
                duA, dvA = bezier_deriv_basis_uv(ui, vi, self._degree)
                C = self.ar["controls"][pi]
                pos = A @ C; du = duA @ C; dv = dvA @ C
                r = pos - q
                # solve 2x2 J^T J delta = -J^T r
                a11 = np.sum(du * du, axis=1) + 1e-10
                a12 = np.sum(du * dv, axis=1)
                a22 = np.sum(dv * dv, axis=1) + 1e-10
                b1 = np.sum(du * r, axis=1); b2 = np.sum(dv * r, axis=1)
                det = a11 * a22 - a12 * a12
                det = np.where(np.abs(det) < 1e-12, 1e-12, det)
                du_step = -(a22 * b1 - a12 * b2) / det
                dv_step = -(-a12 * b1 + a11 * b2) / det
                ui = np.clip(ui + np.clip(du_step, -0.25, 0.25), 0.0, 1.0)
                vi = np.clip(vi + np.clip(dv_step, -0.25, 0.25), 0.0, 1.0)
            u[sel] = ui; v[sel] = vi
        Qp, Np, derivs = self.patch_eval(patch, u, v)
        dist = np.linalg.norm(Qp - Q, axis=1)
        # curvature magnitude proxy from finite difference of patch normal
        eps = 1.0e-3
        ctx_u = np.clip(u + eps, 0.0, 1.0); ctx_um = np.clip(u - eps, 0.0, 1.0)
        _, nu, _ = self.patch_eval(patch, ctx_u, v); _, num, _ = self.patch_eval(patch, ctx_um, v)
        _, nv, _ = self.patch_eval(patch, u, np.clip(v + eps, 0.0, 1.0))
        _, nvm, _ = self.patch_eval(patch, u, np.clip(v - eps, 0.0, 1.0))
        du_pos = np.maximum(np.linalg.norm(derivs[0], axis=1), 1e-6)
        dv_pos = np.maximum(np.linalg.norm(derivs[1], axis=1), 1e-6)
        dnu = np.linalg.norm(nu - num, axis=1) / max(2 * eps, 1e-12)
        dnv = np.linalg.norm(nv - nvm, axis=1) / max(2 * eps, 1e-12)
        curv = np.sqrt((dnu / du_pos) ** 2 + (dnv / dv_pos) ** 2)
        return {"distance": dist, "point": Qp, "normal": Np, "patch": patch, "u": u, "v": v,
                "curvature_proxy": curv}

    def tessellate(self, nseg: int = 4) -> np.ndarray:
        """Return triangle soup (n_tri,3,3) from patch tessellation."""
        Pn = int(self.meta.get("patches", 0))
        ts = np.linspace(0.0, 1.0, nseg + 1)
        U, V = np.meshgrid(ts, ts, indexing="ij")
        u = U.ravel(); v = V.ravel()
        tris = []
        for pi in range(Pn):
            A = bezier_basis_uv(u, v, self._degree)
            pos = (A @ self.ar["controls"][pi]).reshape(nseg + 1, nseg + 1, 3)
            for i in range(nseg):
                for j in range(nseg):
                    p00 = pos[i, j]; p10 = pos[i + 1, j]; p01 = pos[i, j + 1]; p11 = pos[i + 1, j + 1]
                    tris.append([p00, p10, p11]); tris.append([p00, p11, p01])
        return np.asarray(tris, dtype=np.float64)

    def seam_metrics(self) -> Dict[str, Any]:
        return dict(self._seam_stats)

    def ops_estimate(self) -> Dict[str, Any]:
        p = int(self.meta.get("patches", 0)); g = int(self.meta.get("grid", 7))
        deg = self._degree
        nctrl = (deg + 1) ** 2
        return {"formula": "patch grid coarse search + 4 Gauss-Newton refinements",
                "estimated_flops_per_eval": 3 * nctrl * 6 + p * g * g * 5,
                "patches": p, "degree": deg, "grid": g}

    def with_precision(self, mode: str = "fp32") -> "BezierPatchModel":
        m = super().with_precision(mode)
        m._grid = None
        m._seam_stats = m._compute_seam_stats()
        return m

    @classmethod
    def from_bytes(cls, raw: bytes) -> "BezierPatchModel":
        meta, arrays = unpack_payload(raw)
        if meta["family"] != cls.family:
            raise ValueError("not a parametric_patches payload")
        m = cls(meta["shape"], meta["config"]); m.meta = meta.get("meta", {})
        m.precision = meta.get("precision", "fp32"); m.quant_scales = meta.get("quant_scales", {})
        m.ar = {"controls": arrays["controls"].astype(np.float64),
                "flips": arrays["flips"].astype(np.int32)}
        if m.precision == "int16" and "controls" in m.quant_scales:
            m.ar["controls"] = m.ar["controls"] * m.quant_scales["controls"]
        m._grid = None; m._seam_stats = m._compute_seam_stats()
        return m
