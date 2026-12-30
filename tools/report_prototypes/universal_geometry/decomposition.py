#!/usr/bin/env python3
"""Automatic region decomposition and adaptive per-region representation
selection prototype.

Surface samples are segmented into deterministic normal/position regions.  For
each region four candidate mathematical representations are fitted and measured
on validation samples: an analytic CSG primitive, a bicubic/biquadratic Bezier
patch, a local polynomial implicit field and a local compact RBF implicit
field.  A planner selects the cheapest candidate meeting the shared error
target (falling back to lowest validation error) and assembles a region-hybrid
geometry with complete serialized byte accounting and explicit boundary/seam
measurements.
"""
from __future__ import annotations

import copy
import hashlib
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(HERE), ROOT / "tools" / "report_prototypes" / "structure",
          ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "multiresolution"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from base import BaseModel, DOMAIN_HALF, TARGET_SURFACE_RMS, fd_gradient, normalize_rows, pack_payload, unpack_payload, zlib_size
from implicit_models import evaluate_monomials, monomial_exponents, fit_least_squares, wendland_c2
from parametric import BezierPatchModel, fit_bezier_to_points
import sdf_grammar as sg
import primitive_discovery as pd


def _kmeans_segments(P: np.ndarray, N: np.ndarray, k: int, seed: int = 20261231) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64); N = np.asarray(N, dtype=np.float64)
    pos = P / max(float(np.std(P)), 1e-6)
    X = np.concatenate([pos * 0.55, N * 1.15], axis=1)
    n = len(X)
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)
    centers = [X[int(rng.integers(0, n))]]
    d2 = np.sum((X - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        s = float(np.sum(d2))
        idx = int(rng.choice(n, p=d2 / s)) if s > 1e-12 else int(rng.integers(0, n))
        centers.append(X[idx])
        d2 = np.minimum(d2, np.sum((X - X[idx]) ** 2, axis=1))
    C = np.stack(centers, axis=0)
    labels = np.zeros(n, dtype=np.int32)
    for it in range(25):
        dist = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
        new = np.argmin(dist, axis=1).astype(np.int32)
        if it > 0 and np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            m = labels == j
            if np.any(m):
                C[j] = X[m].mean(axis=0)
    return labels


def _nearest_labels(Q: np.ndarray, P_train: np.ndarray, labels_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Q = np.asarray(Q, dtype=np.float64).reshape(-1, 3)
    d2 = np.sum((Q[:, None, :] - P_train[None, :, :]) ** 2, axis=2)
    order = np.argsort(d2, axis=1)
    best = order[:, 0]; second = order[:, 1] if order.shape[1] > 1 else order[:, 0]
    return (labels_train[best].astype(np.int32), d2[np.arange(len(Q)), best],
            d2[np.arange(len(Q)), second])


def _monomial_frame_fit(fn, P_reg: np.ndarray, N_reg: np.ndarray, degree: int = 3) -> Dict[str, Any]:
    P_reg = np.asarray(P_reg, dtype=np.float64); N_reg = np.asarray(N_reg, dtype=np.float64)
    c = P_reg.mean(axis=0)
    X = P_reg - c
    vals, vecs = np.linalg.eigh(X.T @ X / max(len(P_reg), 1))
    V = vecs[:, np.argsort(vals)[::-1]]
    for a in range(3):
        j = int(np.argmax(np.abs(V[:, a])))
        if V[j, a] < 0:
            V[:, a] *= -1
    # local normalized coordinates axes; ensure length scales include probe offsets
    loc = (P_reg - c) @ V
    scales = np.maximum(np.percentile(np.abs(loc), 95, axis=0) * 1.25, 0.055)
    # probes along surface normals and small local uniform samples
    probes = [P_reg]
    for off in (-0.07, -0.035, 0.035, 0.07):
        probes.append(np.clip(P_reg + off * N_reg, -DOMAIN_HALF, DOMAIN_HALF))
    rng = np.random.default_rng(90210 + len(P_reg))
    loose = rng.uniform(-1.0, 1.0, size=(max(24, len(P_reg)), 3)) * scales[None, :]
    probes.append(np.clip(c[None, :] + loose @ V.T, -DOMAIN_HALF, DOMAIN_HALF))
    Pp = np.concatenate(probes, axis=0)
    Vp = np.asarray(fn(Pp), dtype=np.float64)
    # weight surface/probe points closer to region center more; keep simple equal weights
    exps = monomial_exponents(degree)
    U = ((Pp - c) @ V) / scales[None, :]
    A = evaluate_monomials(U, exps)
    coef = fit_least_squares(A, Vp, ridge=1e-7)
    return {"center": c, "axes": V, "scales": scales, "exponents": exps.astype(np.int32),
            "coeffs": coef, "degree": int(degree), "probe_points": int(len(Pp))}


def _local_poly_field(par: Dict[str, Any], P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    U = ((P - par["center"]) @ par["axes"]) / par["scales"][None, :]
    return evaluate_monomials(U, par["exponents"]) @ par["coeffs"]


def _local_rbf_fit(fn, P_reg: np.ndarray, N_reg: np.ndarray, n_centers: int = 8, support: float = 0.32) -> Dict[str, Any]:
    P_reg = np.asarray(P_reg, dtype=np.float64); N_reg = np.asarray(N_reg, dtype=np.float64)
    # centers from region points (farthest point)
    ffp = [0]
    # deterministic start at point closest to region centroid
    cc = P_reg.mean(axis=0)
    first = int(np.argmin(np.sum((P_reg - cc) ** 2, axis=1)))
    chosen = [first]; d2 = np.sum((P_reg - P_reg[first]) ** 2, axis=1)
    for _ in range(1, min(n_centers, len(P_reg))):
        j = int(np.argmax(d2)); chosen.append(j)
        d2 = np.minimum(d2, np.sum((P_reg - P_reg[j]) ** 2, axis=1))
    C = P_reg[chosen].copy()
    probes = [P_reg]
    for off in (-0.06, -0.03, 0.03, 0.06):
        probes.append(np.clip(P_reg + off * N_reg, -DOMAIN_HALF, DOMAIN_HALF))
    Pp = np.concatenate(probes, axis=0)
    Vp = np.asarray(fn(Pp), dtype=np.float64)
    R = np.linalg.norm(Pp[:, None, :] - C[None, :, :], axis=2)
    K = wendland_c2(R, support)
    # affine offset around region centroid
    Ud = (Pp - cc) / 0.12
    A = np.concatenate([K, np.ones((len(Pp), 1)), Ud], axis=1)
    coef = fit_least_squares(A, Vp, ridge=1e-4)
    return {"centers": C, "weights": coef[:len(C)], "affine": coef[len(C):],
            "support": float(support), "origin": cc, "scale": 0.12}


def _local_rbf_field(par: Dict[str, Any], P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    R = np.linalg.norm(P[:, None, :] - par["centers"][None, :, :], axis=2)
    K = wendland_c2(R, par["support"])
    Ud = (P - par["origin"]) / par["scale"]
    aff = par["affine"]
    return K @ par["weights"] + aff[0] + Ud @ aff[1:4]


def _zero_set_res(fn_model, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    V = fn_model(P)
    g = fd_gradient(fn_model, P, eps=1e-4)
    gn = np.linalg.norm(g, axis=1)
    res = np.abs(V) / np.maximum(gn, 0.05)
    return res, normalize_rows(g)


class _SinglePatch:
    def __init__(self, ctrl: np.ndarray, flip: int, degree: int):
        self.ctrl = ctrl
        self.flip = int(flip)
        self.degree = int(degree)
        self.model = BezierPatchModel("region", {"degree": degree, "patches": 1, "grid": 7})
        self.model.meta = {"patches": 1, "degree": int(degree), "grid": 7}
        self.model.ar = {"controls": ctrl.reshape(1, -1, 3), "flips": np.array([int(flip)], dtype=np.int32)}
        self.model._grid = None
        self.model._seam_stats = {}

    def project(self, Q: np.ndarray) -> Dict[str, np.ndarray]:
        return self.model.project_surface(Q)

    def serialize_size(self) -> int:
        raw = pack_payload({"family": "region_bezier_patch", "degree": self.degree,
                            "flip": self.flip},
                           {"controls": self.ctrl.astype(np.float32),
                            "flips": np.array([self.flip], dtype=np.int32)},
                           {"controls": "<f4", "flips": "<i4"})
        return len(zlib.compress(raw, 6))


class _PrimitiveRegion:
    def __init__(self, op: str, params: Tuple[float, ...]):
        self.op = op; self.params = tuple(float(v) for v in params)
    def field(self, P: np.ndarray) -> np.ndarray:
        f, _ = sg.primitive_value_grad(self.op, self.params, np.asarray(P, dtype=np.float64).reshape(-1, 3))
        return np.asarray(f, dtype=np.float64)
    def serialize_size(self) -> int:
        raw = pack_payload({"family": "region_primitive", "op": self.op,
                            "n_params": len(self.params)},
                           {"params": np.asarray(self.params, dtype=np.float32)}, {"params": "<f4"})
        return len(zlib.compress(raw, 6))


class RegionCandidate:
    def __init__(self, kind: str, val_rms: float, val_max: float, payload: Dict[str, Any],
                 bytes_zlib: int, raw_bytes: int, model_obj: Any, parameter_count: int):
        self.kind = kind; self.val_rms = val_rms; self.val_max = val_max
        self.payload = payload; self.bytes_zlib = int(bytes_zlib); self.raw_bytes = int(raw_bytes)
        self.model = model_obj; self.parameter_count = int(parameter_count)

    def surface_residual(self, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return distance-like residual, normal, curvature proxy for surface points Q."""
        Q = np.asarray(Q, dtype=np.float64).reshape(-1, 3)
        if self.kind == "bezier_patch":
            out = self.model.project(Q)
            return out["distance"], out["normal"], out["curvature_proxy"]
        if self.kind == "primitive":
            res, n = _zero_set_res(self.model.field, Q)
            # curvature proxy via normal gradient magnitude
            h = 2e-3
            J = np.zeros((len(Q), 3, 3))
            for a in range(3):
                d = np.zeros(3); d[a] = h
                _, na = _zero_set_res(self.model.field, Q + d)
                _, nb = _zero_set_res(self.model.field, Q - d)
                J[:, :, a] = (na - nb) / (2 * h)
            curv = np.sqrt(np.sum(J * J, axis=(1, 2)))
            return res, n, curv
        if self.kind == "local_implicit":
            fn = lambda P, _p=self.model: _local_poly_field(_p, P)
            res, n = _zero_set_res(fn, Q)
            h = 2e-3
            J = np.zeros((len(Q), 3, 3))
            for a in range(3):
                d = np.zeros(3); d[a] = h
                _, na = _zero_set_res(fn, Q + d); _, nb = _zero_set_res(fn, Q - d)
                J[:, :, a] = (na - nb) / (2 * h)
            curv = np.sqrt(np.sum(J * J, axis=(1, 2)))
            return res, n, curv
        if self.kind == "local_rbf":
            fn = lambda P, _p=self.model: _local_rbf_field(_p, P)
            res, n = _zero_set_res(fn, Q)
            h = 2e-3
            J = np.zeros((len(Q), 3, 3))
            for a in range(3):
                d = np.zeros(3); d[a] = h
                _, na = _zero_set_res(fn, Q + d); _, nb = _zero_set_res(fn, Q - d)
                J[:, :, a] = (na - nb) / (2 * h)
            curv = np.sqrt(np.sum(J * J, axis=(1, 2)))
            return res, n, curv
        raise ValueError(self.kind)

    def serialize_payload(self) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, str]]:
        meta = {"family": "adaptive_region_candidate", "kind": self.kind,
                "val_rms": self.val_rms, "bytes_zlib": self.bytes_zlib}
        if self.kind == "bezier_patch":
            return ({**meta, "degree": self.model.degree, "flip": self.model.flip},
                    {"controls": self.model.ctrl.astype(np.float32),
                     "flips": np.array([self.model.flip], dtype=np.int32)},
                    {"controls": "<f4", "flips": "<i4"})
        if self.kind == "primitive":
            return ({**meta, "op": self.model.op, "n_params": len(self.model.params)},
                    {"params": np.asarray(self.model.params, dtype=np.float32)}, {"params": "<f4"})
        if self.kind == "local_implicit":
            p = self.model
            return ({**meta, "degree": p["degree"], "probe_points": p["probe_points"]},
                    {"center": p["center"].astype(np.float32), "axes": p["axes"].astype(np.float32),
                     "scales": p["scales"].astype(np.float32), "exponents": p["exponents"].astype(np.int32),
                     "coeffs": p["coeffs"].astype(np.float32)},
                    {"center": "<f4", "axes": "<f4", "scales": "<f4", "exponents": "<i4", "coeffs": "<f4"})
        if self.kind == "local_rbf":
            p = self.model
            return ({**meta, "support": p["support"], "n_centers": int(len(p["centers"]))},
                    {"centers": p["centers"].astype(np.float32), "weights": p["weights"].astype(np.float32),
                     "affine": p["affine"].astype(np.float32), "origin": p["origin"].astype(np.float32)},
                    {"centers": "<f4", "weights": "<f4", "affine": "<f4", "origin": "<f4"})
        raise ValueError(self.kind)


def fit_region_candidates(fn, P_reg: np.ndarray, N_reg: np.ndarray,
                          val_fit: Optional[Tuple[Any, Any]] = None) -> Dict[str, RegionCandidate]:
    """Fit candidates on region points and measure them on supplied validation metric
    val_fit(kind, model_obj, payload) -> (rms, max)."""
    cands = {}
    # primitive candidate: best initial fit among primitive families
    try:
        best = None
        for op in sg.PRIMITIVES:
            p0 = pd.initial_fit(op, P_reg, N_reg)
            if p0 is None:
                continue
            f, g = sg.primitive_value_grad(op, p0, P_reg)
            if not np.all(np.isfinite(f)):
                continue
            loss = float(np.mean(f * f))
            gn = np.linalg.norm(g, axis=1, keepdims=True)
            cos = np.sum((g / np.maximum(gn, 1e-12)) * N_reg, axis=1)
            loss += 0.015 * float(np.mean((1.0 - np.clip(cos, -1, 1)) ** 2))
            if best is None or loss < best[0]:
                best = (loss, op, p0)
        if best is not None:
            _, op, params = best
            obj = _PrimitiveRegion(op, params)
            raw = pack_payload({"family": "region_primitive", "op": op, "n_params": len(params)},
                               {"params": np.asarray(params, dtype=np.float32)}, {"params": "<f4"})
            rms, mx = val_fit("primitive", obj, None)
            cands["primitive"] = RegionCandidate("primitive", rms, mx, {"op": op}, len(zlib.compress(raw, 6)),
                                                 len(raw), obj, len(params))
    except Exception:
        pass
    # parametric patch candidate
    try:
        deg = 3 if len(P_reg) >= 16 else 2
        ctrl, st = fit_bezier_to_points(P_reg, deg=deg)
        # orient with region mean normal
        from parametric import bezier_deriv_basis_uv
        bu, bv = bezier_deriv_basis_uv(np.array([0.5]), np.array([0.5]), deg)
        n = np.cross((bu @ ctrl)[0], (bv @ ctrl)[0])
        flip = 1 if float(np.dot(n, N_reg.mean(axis=0))) >= 0 else -1
        obj = _SinglePatch(ctrl, flip, deg)
        rms, mx = val_fit("bezier_patch", obj, {"degree": deg, "flip": flip})
        cands["bezier_patch"] = RegionCandidate("bezier_patch", rms, mx, {"degree": deg, "flip": flip},
                                               obj.serialize_size(), int((deg + 1) ** 2 * 3 * 4 + 16),
                                               obj, (deg + 1) ** 2 * 3)
    except Exception:
        pass
    # local implicit polynomial candidate
    try:
        par = _monomial_frame_fit(fn, P_reg, N_reg, degree=3)
        rms, mx = val_fit("local_implicit", par, None)
        raw = pack_payload({"family": "region_local_poly", "degree": 3},
                           {"center": par["center"].astype(np.float32), "axes": par["axes"].astype(np.float32),
                            "scales": par["scales"].astype(np.float32), "exponents": par["exponents"].astype(np.int32),
                            "coeffs": par["coeffs"].astype(np.float32)},
                           {"center": "<f4", "axes": "<f4", "scales": "<f4", "exponents": "<i4", "coeffs": "<f4"})
        cands["local_implicit"] = RegionCandidate("local_implicit", rms, mx,
                                                  {"degree": 3, "probe_points": par["probe_points"]},
                                                  len(zlib.compress(raw, 6)), len(raw), par,
                                                  int(par["coeffs"].size + par["center"].size + par["axes"].size + par["scales"].size))
    except Exception:
        pass
    # local compact RBF candidate
    try:
        par = _local_rbf_fit(fn, P_reg, N_reg, n_centers=min(8, max(4, len(P_reg) // 6)), support=0.32)
        rms, mx = val_fit("local_rbf", par, None)
        raw = pack_payload({"family": "region_local_rbf", "support": par["support"]},
                           {"centers": par["centers"].astype(np.float32),
                            "weights": par["weights"].astype(np.float32),
                            "affine": par["affine"].astype(np.float32),
                            "origin": par["origin"].astype(np.float32)},
                           {"centers": "<f4", "weights": "<f4", "affine": "<f4", "origin": "<f4"})
        cands["local_rbf"] = RegionCandidate("local_rbf", rms, mx,
                                             {"support": par["support"], "n_centers": len(par["centers"])},
                                             len(zlib.compress(raw, 6)), len(raw), par,
                                             int(len(par["centers"]) * 3 + len(par["weights"]) + 4 + 3))
    except Exception:
        pass
    return cands


class AdaptiveRegionModel:
    family = "adaptive_region_selection"
    variant = "validation_error_constrained_region_planner"
    capabilities = {
        "field_query": False, "surface_query": True, "gradient": False,
        "bounds": True, "exact_sdf": False, "topology": False,
        "semantics": "region-decomposed adaptive selection of analytic primitive, Bezier patch, local polynomial and local compact RBF models; not a global field query and seams not guaranteed watertight",
    }

    def __init__(self, shape_name: str, config: Dict[str, Any]):
        self.shape_name = shape_name; self.config = dict(config); self.meta = {}
        self.regions: List[Dict[str, Any]] = []
        self.fit_time_sec = 0.0

    def fit(self, split: Dict[str, Any], k_regions: int = 6, target_rms: float = TARGET_SURFACE_RMS,
            seed: int = 20261231) -> "AdaptiveRegionModel":
        t0 = time.perf_counter()
        fn = split["_fn"]
        P = split["surface_fit"]["P"]; N = split["surface_fit"]["N"]
        labels = _kmeans_segments(P, N, int(k_regions), seed=seed)
        # validation assignment by nearest training sample
        vP = split["val"]["surface_P"]; vN = split["val"]["surface_normal"]
        vlab, _, _ = _nearest_labels(vP, P, labels)
        regions = []
        for j in range(int(k_regions)):
            m = labels == j
            if int(np.sum(m)) < 8:
                continue
            P_reg = P[m]; N_reg = N[m]
            vmask = vlab == j
            # if a region has no validation points, use nearest few validation points
            if int(np.sum(vmask)) < 2:
                dd = np.sum((vP - P_reg.mean(axis=0)) ** 2, axis=1)
                vmask = np.zeros(len(vP), dtype=bool)
                vmask[np.argsort(dd)[:max(3, min(6, len(vP)))]] = True
            vP_reg = vP[vmask]; vN_reg = vN[vmask]

            def val_fit(kind, obj, payload, _P=P_reg, _N=N_reg, _vP=vP_reg, _vN=vN_reg):
                cand = RegionCandidate(kind, 0.0, 0.0, payload or {}, 0, 0, obj, 0)
                res, nor, _ = cand.surface_residual(_vP)
                return float(np.sqrt(np.mean(res ** 2))), float(np.max(res))

            cands = fit_region_candidates(fn, P_reg, N_reg, val_fit=val_fit)
            if not cands:
                continue
            # planner: min bytes among feasible candidates; else lowest val_rms
            feasible = [c for c in cands.values() if c.val_rms <= target_rms]
            if feasible:
                chosen = min(feasible, key=lambda c: (c.bytes_zlib, c.val_rms))
                target_met = True
            else:
                chosen = min(cands.values(), key=lambda c: (c.val_rms, c.bytes_zlib))
                target_met = False
            # oracle diagnostic only (uses validation, not test)
            oracle = min(cands.values(), key=lambda c: (c.val_rms, c.bytes_zlib))
            regions.append({
                "region_id": int(j), "points": int(np.sum(m)), "val_points": int(np.sum(vmask)),
                "bbox_min": P_reg.min(axis=0).tolist(), "bbox_max": P_reg.max(axis=0).tolist(),
                "centroid": P_reg.mean(axis=0).tolist(),
                "selected_kind": chosen.kind, "selected": chosen,
                "target_met": bool(target_met),
                "candidates": {k: {"val_rms": v.val_rms, "val_max": v.val_max,
                                   "bytes_zlib": v.bytes_zlib, "params": v.parameter_count}
                               for k, v in cands.items()},
                "oracle_kind_val": oracle.kind,
            })
        self.regions = regions
        self._P_train = P.astype(np.float64); self._labels = labels.astype(np.int32)
        self.meta = {"k_requested": int(k_regions), "regions": len(regions),
                     "target_rms": float(target_rms),
                     "selection_counts": {k: sum(1 for r in regions if r["selected_kind"] == k)
                                          for k in sorted({r["selected_kind"] for r in regions})},
                     "target_met_regions": int(sum(1 for r in regions if r["target_met"])),
                     "planner": "choose feasible candidate with minimum serialized zlib bytes; fallback minimum validation RMS",
                     "seams": "region boundaries independently fitted; not guaranteed watertight/C1"}
        self.fit_time_sec = time.perf_counter() - t0
        return self

    def _assign(self, Q: np.ndarray) -> np.ndarray:
        Q = np.asarray(Q, dtype=np.float64).reshape(-1, 3)
        lab, _, _ = _nearest_labels(Q, self._P_train, self._labels)
        return lab

    def query_surface(self, Q: np.ndarray) -> Dict[str, np.ndarray]:
        Q = np.asarray(Q, dtype=np.float64).reshape(-1, 3)
        lab = self._assign(Q)
        dist = np.full(len(Q), np.inf); nor = np.zeros_like(Q); curv = np.zeros(len(Q))
        for r in self.regions:
            m = lab == r["region_id"]
            if not np.any(m):
                continue
            rd, rn, rc = r["selected"].surface_residual(Q[m])
            dist[m] = rd; nor[m] = rn; curv[m] = rc
        ok = np.isfinite(dist)
        dist[~ok] = 0.5; nor[~ok] = np.array([0.0, 0.0, 1.0])
        return {"distance": dist, "normal": nor, "curvature_proxy": curv, "region": lab}

    def bounds(self):
        if not getattr(self, "_P_train", None) is not None or len(self._P_train) == 0:
            return None
        P = np.asarray(self._P_train, dtype=np.float64)
        return P.min(axis=0), P.max(axis=0)

    def serialize(self) -> Dict[str, Any]:
        # actual complete payload: global header + per-region routing + selected candidate payload
        meta = {"family": self.family, "shape": self.shape_name,
                "plan_meta": {k: v for k, v in self.meta.items() if k != "seams"},
                "regions": []}
        arrays: Dict[str, np.ndarray] = {}
        dtypes: Dict[str, str] = {}
        total_raw = 0; total_z = 0
        for i, r in enumerate(self.regions):
            cm, ca, cd = r["selected"].serialize_payload()
            meta["regions"].append({
                "region_id": r["region_id"], "kind": r["selected_kind"],
                "centroid": r["centroid"], "selected_bytes_zlib": r["selected"].bytes_zlib,
                "payload_meta": cm,
            })
            for k, v in ca.items():
                arrays[f"r{i}_{k}"] = v
                if k in cd:
                    dtypes[f"r{i}_{k}"] = cd[k]
            raw = pack_payload({"region": i, "meta": cm}, ca, cd)
            total_raw += len(raw); total_z += len(zlib.compress(raw, 6))
        raw_all = pack_payload(meta, arrays, dtypes)
        zlib_all = len(zlib.compress(raw_all, 6))
        return {"raw": raw_all, "zlib": zlib.compress(raw_all, 6),
                "raw_bytes": len(raw_all), "zlib_bytes": zlib_all,
                "sum_individual_raw_bytes": total_raw, "sum_individual_zlib_bytes": total_z,
                "header_bytes": len(raw_all) - sum(int(np.asarray(v).nbytes) for v in arrays.values()),
                "sha256": hashlib.sha256(raw_all).hexdigest(),
                "parameter_count": int(sum(r["selected"].parameter_count for r in self.regions)),
                "precision": "fp32-components"}

    def ops_estimate(self) -> Dict[str, Any]:
        return {"formula": "nearest-region assignment + selected per-region model evaluation",
                "estimated_flops_per_eval": 60 + 250 * max(1, len(self.regions)) // max(1, len(self.regions)),
                "regions": len(self.regions),
                "candidate_mix": self.meta.get("selection_counts", {})}


def analyze_segmentation(split: Dict[str, Any], k_values: Sequence[int] = (4, 6, 10, 14)) -> Dict[str, Any]:
    P = split["surface_fit"]["P"]; N = split["surface_fit"]["N"]
    out = {"shape": split["name"], "k_values": []}
    from dataset import _curvature_proxy_from_fn
    curv = _curvature_proxy_from_fn(split["_fn"], P[:128]) if len(P) else np.zeros(0)
    for k in k_values:
        labels = _kmeans_segments(P, N, int(k))
        cnts = [int(np.sum(labels == j)) for j in range(int(k))]
        nonempty = [c for c in cnts if c > 0]
        # normal coherence within segments: mean angular spread to segment mean normal
        coh = []
        for j in range(int(k)):
            m = labels == j
            if np.sum(m) < 3:
                continue
            mean_n = normalize_rows(N[m].mean(axis=0, keepdims=True))[0]
            c = np.clip(N[m] @ mean_n, -1, 1)
            coh.append(float(np.degrees(np.mean(np.arccos(c)))))
        out["k_values"].append({
            "k": int(k), "nonempty": len(nonempty), "min_points": int(min(nonempty)) if nonempty else 0,
            "max_points": int(max(nonempty)) if nonempty else 0,
            "mean_normal_spread_deg": float(np.mean(coh)) if coh else None,
            "point_balance_ratio": float(min(nonempty) / max(1, max(nonempty))) if nonempty else 0.0,
        })
    out["mean_curvature_proxy"] = float(np.mean(curv)) if len(curv) else None
    out["curvature_p95_proxy"] = float(np.percentile(curv, 95)) if len(curv) else None
    return out
