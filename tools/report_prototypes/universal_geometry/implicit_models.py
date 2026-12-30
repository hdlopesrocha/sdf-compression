#!/usr/bin/env python3
"""Implicit-function representation prototypes: existing USIR SDF baseline,
global polynomial, rational, Fourier spectral and compact Wendland RBF.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (
    str(HERE),
    ROOT / "tools" / "report_prototypes" / "compiler",
    ROOT / "tools" / "report_prototypes" / "multiresolution",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from base import BaseModel, DOMAIN_HALF, fd_gradient, normalize_rows, pack_payload, unpack_payload, zlib_size
import universal_frontends as uf
import universal_eval as ue
import universal_ir as uir


def combined_fit_data(split: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    P = np.concatenate([split["train"]["P"], split["surface_fit"]["P"]], axis=0).astype(np.float64)
    V = np.concatenate([split["train"]["V"], split["surface_fit"]["V"]], axis=0).astype(np.float64)
    return P, V


def monomial_exponents(degree: int) -> np.ndarray:
    exps = []
    for total in range(degree + 1):
        for i in range(total, -1, -1):
            for j in range(total - i, -1, -1):
                k = total - i - j
                exps.append((i, j, k))
    return np.asarray(exps, dtype=np.int32)


def evaluate_monomials(U: np.ndarray, exps: np.ndarray) -> np.ndarray:
    U = np.asarray(U, dtype=np.float64).reshape(-1, 3)
    max_deg = int(np.max(exps)) if len(exps) else 0
    # powers per axis
    px = np.stack([U[:, 0] ** d for d in range(max_deg + 1)], axis=1)
    py = np.stack([U[:, 1] ** d for d in range(max_deg + 1)], axis=1)
    pz = np.stack([U[:, 2] ** d for d in range(max_deg + 1)], axis=1)
    cols = [px[:, exps[t, 0]] * py[:, exps[t, 1]] * pz[:, exps[t, 2]] for t in range(len(exps))]
    return np.stack(cols, axis=1)


def fit_least_squares(A: np.ndarray, y: np.ndarray, ridge: float = 1e-8) -> np.ndarray:
    AtA = A.T @ A
    if ridge > 0:
        scale = float(np.mean(np.diag(AtA))) if AtA.size else 1.0
        AtA = AtA + (ridge * max(scale, 1e-12)) * np.eye(A.shape[1])
    Atb = A.T @ y
    try:
        return np.linalg.solve(AtA, Atb)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, y, rcond=None)[0]


class PolynomialImplicitModel(BaseModel):
    family = "polynomial_implicit"
    variant = "global_multivariate_monomial"
    capabilities = {
        "field_query": True, "surface_query": False, "gradient": True,
        "bounds": False, "exact_sdf": False, "topology": True,
        "semantics": "approximate scalar implicit function fitted to field values; zero set is approximate and not a distance field",
    }

    @classmethod
    def fit(cls, shape_name: str, split: Dict[str, Any], degree: int = 4) -> "PolynomialImplicitModel":
        t0 = time.perf_counter()
        m = cls(shape_name, {"degree": int(degree)})
        exps = monomial_exponents(degree)
        m.ar["exponents"] = exps
        P, V = combined_fit_data(split)
        U = P / DOMAIN_HALF
        A = evaluate_monomials(U, exps)
        m.ar["coeffs"] = fit_least_squares(A, V, ridge=1e-8)
        m.meta = {"degree": int(degree), "terms": int(len(exps)), "fit_points": int(len(P)),
                  "field_scale": DOMAIN_HALF}
        m.fit_time_sec = time.perf_counter() - t0
        return m

    def field(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        U = P / DOMAIN_HALF
        A = evaluate_monomials(U, self.ar["exponents"])
        return A @ self.ar["coeffs"]

    def ops_estimate(self) -> Dict[str, Any]:
        n = int(self.meta.get("terms", 0))
        return {"formula": "n_terms fused multiply-adds per point", "estimated_flops_per_eval": 2 * n,
                "terms": n, "degree": int(self.meta.get("degree", 0))}

    @classmethod
    def from_bytes(cls, raw: bytes) -> "PolynomialImplicitModel":
        meta, arrays = unpack_payload(raw)
        if meta["family"] != cls.family:
            raise ValueError("not a polynomial payload")
        m = cls(meta["shape"], meta["config"])
        m.meta = meta.get("meta", {})
        m.precision = meta.get("precision", "fp32")
        m.quant_scales = meta.get("quant_scales", {})
        m.ar = {"exponents": arrays["exponents"].astype(np.int32),
                "coeffs": arrays["coeffs"].astype(np.float64)}
        if m.precision == "int16":
            sc = m.quant_scales.get("coeffs", 1.0)
            m.ar["coeffs"] = arrays["coeffs"].astype(np.float64) * sc
        elif m.precision == "fp16":
            m.ar["coeffs"] = arrays["coeffs"].astype(np.float64)
        return m


class RationalImplicitModel(BaseModel):
    family = "rational_implicit"
    variant = "sanathanan_koerner_rational"
    capabilities = {
        "field_query": True, "surface_query": False, "gradient": True,
        "bounds": False, "exact_sdf": False, "topology": True,
        "semantics": "approximate rational field P(x)/Q(x); not a distance field and may contain poles outside fitted region",
    }

    @classmethod
    def fit(cls, shape_name: str, split: Dict[str, Any], p_degree: int = 4,
            q_degree: int = 2, iterations: int = 3) -> "RationalImplicitModel":
        t0 = time.perf_counter()
        m = cls(shape_name, {"p_degree": int(p_degree), "q_degree": int(q_degree)})
        ep = monomial_exponents(p_degree)
        eq = monomial_exponents(q_degree)
        P, V = combined_fit_data(split)
        U = P / DOMAIN_HALF
        Ap = evaluate_monomials(U, ep)
        Aq = evaluate_monomials(U, eq)
        # Q constant term is index 0 (0,0,0) => coefficient 1
        qcoef = np.zeros(len(eq)); qcoef[0] = 1.0
        lam = 1e-6
        for _ in range(max(1, iterations)):
            Qv = Aq @ qcoef
            denom = np.maximum(np.abs(Qv), 0.05)
            w = 1.0 / denom
            A = np.concatenate([Ap, -(V[:, None] * Aq[:, 1:])], axis=1) * w[:, None]
            b = V * w
            # solve with small Tikhonov regularization via augmented rows
            reg = math.sqrt(lam) * np.sqrt(max(np.mean(A * A), 1e-12)) * np.eye(A.shape[1])
            sol = np.linalg.lstsq(np.vstack([A, reg]), np.concatenate([b, np.zeros(A.shape[1])]), rcond=None)[0]
            pcoef = sol[:len(ep)]
            qcoef = np.concatenate([[1.0], sol[len(ep):]])
        m.ar["exponents_p"] = ep; m.ar["coeffs_p"] = pcoef
        m.ar["exponents_q"] = eq; m.ar["coeffs_q"] = qcoef
        m.meta = {"p_degree": int(p_degree), "q_degree": int(q_degree),
                  "p_terms": int(len(ep)), "q_terms": int(len(eq)),
                  "fit_points": int(len(P)), "field_scale": DOMAIN_HALF}
        m.fit_time_sec = time.perf_counter() - t0
        return m

    def _pq(self, P: np.ndarray):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        U = P / DOMAIN_HALF
        p = evaluate_monomials(U, self.ar["exponents_p"]) @ self.ar["coeffs_p"]
        q = evaluate_monomials(U, self.ar["exponents_q"]) @ self.ar["coeffs_q"]
        return p, q

    def field(self, P: np.ndarray) -> np.ndarray:
        p, q = self._pq(P)
        qs = np.where(np.abs(q) < 1e-4, np.sign(q) * 1e-4 + (q == 0) * 1e-4, q)
        return p / qs

    def denominator_stats(self, P: np.ndarray) -> Dict[str, float]:
        p, q = self._pq(P)
        return {"min_abs_q": float(np.min(np.abs(q))),
                "max_abs_q": float(np.max(np.abs(q))),
                "zero_cross_fraction": float(np.mean(np.abs(q) < 0.02))}

    def ops_estimate(self) -> Dict[str, Any]:
        n = int(self.meta.get("p_terms", 0) + self.meta.get("q_terms", 0))
        return {"formula": "P and Q monomials + one division", "estimated_flops_per_eval": 2 * n + 1,
                "terms": n}

    @classmethod
    def from_bytes(cls, raw: bytes) -> "RationalImplicitModel":
        meta, arrays = unpack_payload(raw)
        if meta["family"] != cls.family:
            raise ValueError("not a rational payload")
        m = cls(meta["shape"], meta["config"])
        m.meta = meta.get("meta", {}); m.precision = meta.get("precision", "fp32")
        m.quant_scales = meta.get("quant_scales", {})
        m.ar = {k: arrays[k].astype(np.float64 if "coeffs" in k else np.int32) for k in arrays}
        if m.precision == "int16":
            for k in ("coeffs_p", "coeffs_q"):
                if k in m.ar:
                    m.ar[k] = m.ar[k] * m.quant_scales.get(k, 1.0)
        return m


def _fourier_modes(K: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return integer frequency vectors and kind (0=cos,1=sin) for real Fourier series."""
    modes = []; kinds = []
    for kx in range(-K, K + 1):
        for ky in range(-K, K + 1):
            for kz in range(-K, K + 1):
                k = (kx, ky, kz)
                if k == (0, 0, 0):
                    modes.append(k); kinds.append(0); continue
                if k > (0, 0, 0):  # one representative per conjugate pair
                    modes.append(k); kinds.append(0)
                    modes.append(k); kinds.append(1)
    return np.asarray(modes, dtype=np.int32), np.asarray(kinds, dtype=np.uint8)


def _eval_fourier(U: np.ndarray, freqs: np.ndarray, kinds: np.ndarray) -> np.ndarray:
    # args = pi * U @ k^T
    args = math.pi * (U @ freqs.T.astype(np.float64))
    C = np.cos(args); S = np.sin(args)
    out = np.where(kinds[None, :] == 0, C, S)
    return out


class SpectralFourierModel(BaseModel):
    family = "fourier_spectral"
    variant = "real_fourier_series"
    capabilities = {
        "field_query": True, "surface_query": False, "gradient": True,
        "bounds": False, "exact_sdf": False, "topology": True,
        "semantics": "truncated global Fourier series approximating the scalar field; zero set is approximate",
    }

    @classmethod
    def fit(cls, shape_name: str, split: Dict[str, Any], max_freq: int = 2) -> "SpectralFourierModel":
        t0 = time.perf_counter()
        m = cls(shape_name, {"max_freq": int(max_freq)})
        freqs, kinds = _fourier_modes(max_freq)
        P, V = combined_fit_data(split)
        U = P / DOMAIN_HALF
        A = _eval_fourier(U, freqs, kinds)
        coef = fit_least_squares(A, V, ridge=1e-7)
        m.ar["freqs"] = freqs.astype(np.int16)
        m.ar["kinds"] = kinds.astype(np.uint8)
        m.ar["coeffs"] = coef
        m.meta = {"max_freq": int(max_freq), "terms": int(len(coef)),
                  "fit_points": int(len(P)), "field_scale": DOMAIN_HALF}
        m.fit_time_sec = time.perf_counter() - t0
        return m

    def field(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        U = P / DOMAIN_HALF
        A = _eval_fourier(U, self.ar["freqs"], self.ar["kinds"])
        return A @ self.ar["coeffs"]

    def ops_estimate(self) -> Dict[str, Any]:
        n = int(self.meta.get("terms", 0))
        return {"formula": "trigonometric basis evaluation + dot product", "estimated_flops_per_eval": 6 * n,
                "terms": n, "max_freq": int(self.meta.get("max_freq", 0))}

    @classmethod
    def from_bytes(cls, raw: bytes) -> "SpectralFourierModel":
        meta, arrays = unpack_payload(raw)
        if meta["family"] != cls.family:
            raise ValueError("not a spectral payload")
        m = cls(meta["shape"], meta["config"]); m.meta = meta.get("meta", {})
        m.precision = meta.get("precision", "fp32"); m.quant_scales = meta.get("quant_scales", {})
        m.ar = {"freqs": arrays["freqs"].astype(np.int32), "kinds": arrays["kinds"].astype(np.uint8),
                "coeffs": arrays["coeffs"].astype(np.float64)}
        if m.precision == "int16":
            m.ar["coeffs"] = m.ar["coeffs"] * m.quant_scales.get("coeffs", 1.0)
        return m


def wendland_c2(r: np.ndarray, h: float) -> np.ndarray:
    q = np.asarray(r, dtype=np.float64) / max(h, 1e-12)
    out = np.zeros_like(q, dtype=np.float64)
    m = q < 1.0
    out[m] = ((1.0 - q[m]) ** 4) * (4.0 * q[m] + 1.0)
    return out


class CompactRBFModel(BaseModel):
    family = "compact_rbf"
    variant = "wendland_c2_affine"
    capabilities = {
        "field_query": True, "surface_query": False, "gradient": True,
        "bounds": False, "exact_sdf": False, "topology": True,
        "semantics": "compact-support Wendland RBF with affine term fitted to field values; approximate implicit field",
    }

    @classmethod
    def farthest_centers(cls, P: np.ndarray, n: int) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        # start from point farthest from mean for deterministic spread
        c0 = np.mean(P, axis=0)
        first = int(np.argmax(np.sum((P - c0) ** 2, axis=1)))
        chosen = [first]
        d2 = np.sum((P - P[first]) ** 2, axis=1)
        for _ in range(1, min(n, len(P))):
            j = int(np.argmax(d2))
            chosen.append(j)
            d2 = np.minimum(d2, np.sum((P - P[j]) ** 2, axis=1))
        return P[np.asarray(chosen, dtype=np.int64)].copy()

    @classmethod
    def fit(cls, shape_name: str, split: Dict[str, Any], n_centers: int = 32,
            support: float = 0.55) -> "CompactRBFModel":
        t0 = time.perf_counter()
        m = cls(shape_name, {"n_centers": int(n_centers), "support": float(support)})
        P, V = combined_fit_data(split)
        C = cls.farthest_centers(P, int(n_centers))
        # kernel matrix + affine polynomial term
        R = np.linalg.norm(P[:, None, :] - C[None, :, :], axis=2)
        K = wendland_c2(R, support)
        U = P / DOMAIN_HALF
        A = np.concatenate([K, np.ones((len(P), 1)), U], axis=1)
        coef = fit_least_squares(A, V, ridge=1e-5)
        w = coef[:len(C)]
        affine = coef[len(C):]
        # drop negligible weights to encourage sparsity while refitting threshold? retain initially
        m.ar["centers"] = C.astype(np.float64)
        m.ar["weights"] = w.astype(np.float64)
        m.ar["affine"] = affine.astype(np.float64)
        m.ar["support"] = np.array([support], dtype=np.float64)
        m.meta = {"n_centers": int(len(C)), "support": float(support),
                  "fit_points": int(len(P)), "kernel": "wendland_c2",
                  "field_scale": DOMAIN_HALF}
        m.fit_time_sec = time.perf_counter() - t0
        return m

    def field(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        C = self.ar["centers"]; w = self.ar["weights"]; aff = self.ar["affine"]
        h = float(self.ar["support"][0])
        R = np.linalg.norm(P[:, None, :] - C[None, :, :], axis=2)
        K = wendland_c2(R, h)
        U = P / DOMAIN_HALF
        return K @ w + aff[0] + U @ aff[1:4]

    def ops_estimate(self) -> Dict[str, Any]:
        n = int(self.meta.get("n_centers", 0))
        return {"formula": "N_centers distances + Wendland kernels + affine term", "estimated_flops_per_eval": 18 * n + 12,
                "centers": n, "support": float(self.meta.get("support", 0))}

    @classmethod
    def from_bytes(cls, raw: bytes) -> "CompactRBFModel":
        meta, arrays = unpack_payload(raw)
        if meta["family"] != cls.family:
            raise ValueError("not a compact_rbf payload")
        m = cls(meta["shape"], meta["config"]); m.meta = meta.get("meta", {})
        m.precision = meta.get("precision", "fp32"); m.quant_scales = meta.get("quant_scales", {})
        m.ar = {k: arrays[k].astype(np.float64) for k in arrays}
        if m.precision == "int16":
            for k in ("centers", "weights", "affine", "support"):
                if k in m.ar:
                    m.ar[k] = m.ar[k] * m.quant_scales.get(k, 1.0)
        return m


class USIRSDFBaselineModel(BaseModel):
    family = "sdf_baseline"
    variant = "usir_existing_sdf"
    capabilities = {
        "field_query": True, "surface_query": False, "gradient": True,
        "bounds": True, "exact_sdf": None, "topology": True,
        "semantics": "existing repository USIR SDF representation (analytic/CSG, grid, wavelet or adaptive region)",
    }

    def __init__(self, shape_name: str, config: Dict[str, Any]):
        super().__init__(shape_name, config)
        self.module = None
        self.info: Dict[str, Any] = {}
        self._serialized: Optional[Dict[str, Any]] = None

    @classmethod
    def fit(cls, shape_name: str, split: Dict[str, Any], kind: str = "grid", dim: int = 16,
            bits: int = 16, keep_fraction: float = 0.25, budget: float = 0.04,
            max_depth: int = 2) -> "USIRSDFBaselineModel":
        t0 = time.perf_counter()
        cfg = {"kind": kind}
        if kind == "grid":
            cfg.update({"dim": int(dim), "bits": int(bits)})
        elif kind == "wavelet":
            cfg.update({"dim": int(dim), "bits": int(bits), "keep_fraction": float(keep_fraction)})
        elif kind == "region":
            cfg.update({"budget": float(budget), "max_depth": int(max_depth), "bits": int(bits)})
        elif kind == "analytic_csg":
            cfg.update({})
        m = cls(shape_name, cfg)
        fn = split["_fn"] if "_fn" in split else None
        # split does not store callable; table injected by benchmark runner via dataset helper
        if fn is None:
            raise ValueError("split requires _fn callable for USIR baseline fitting")
        train_P = split["train"]["P"]
        if kind == "analytic_csg":
            mod = uf.build_analytic_module(shape_name, redundant=False)
            info = {"kind": kind}
        elif kind == "grid":
            mod, info = uf.build_sampled_grid_module(fn, dim=int(dim), bits=int(bits), training_points=train_P)
        elif kind == "wavelet":
            mod, info = uf.build_wavelet_field_module(fn, dim=int(dim), keep_fraction=float(keep_fraction),
                                                      bits=int(bits), training_points=train_P)
        elif kind == "region":
            mod, info = uf.build_region_field_module(f"ugr_{shape_name}_{dim}_{max_depth}", fn,
                                                     budget=float(budget), max_depth=int(max_depth),
                                                     min_depth=0, basis=2, bits=int(bits), adapt=True,
                                                     training_points=train_P)
        else:
            raise ValueError(f"unknown USIR SDF baseline kind {kind}")
        m.module = mod; m.info = info
        build_meta = getattr(mod, "stats", {}) if isinstance(getattr(mod, "stats", {}), dict) else {}
        m.meta = {"kind": kind, "usir_nodes": len(mod.nodes),
                  "usir_data_arrays": len(mod.data), "build_info_keys": sorted(info.keys()),
                  "usir_metadata": {k: v for k, v in build_meta.items()
                                    if isinstance(v, (int, float, str, bool))}}
        m.capabilities = dict(cls.capabilities)
        if kind == "analytic_csg":
            m.capabilities["exact_sdf"] = True
        m.fit_time_sec = time.perf_counter() - t0
        return m

    def _attach_fn(self, fn):
        self._fn = fn

    def field(self, P: np.ndarray) -> np.ndarray:
        return np.asarray(ue.evaluate(self.module, np.asarray(P, dtype=np.float64).reshape(-1, 3)), dtype=np.float64)

    def gradient(self, P: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        return fd_gradient(self.field, P, eps=eps)

    def parameter_count(self) -> int:
        n = len(self.module.nodes)
        for db in self.module.data.values():
            for arr in db.arrays.values():
                n += int(np.asarray(arr).size)
        return int(n)

    def ops_estimate(self) -> Dict[str, Any]:
        k = self.meta.get("kind", "grid")
        if k == "grid":
            return {"formula": "trilinear grid lookups (8 weights)", "estimated_flops_per_eval": 40,
                    "grid_dim": int(self.config.get("dim", 0))}
        if k == "wavelet":
            return {"formula": "sparse WHT coefficient lookup/reconstruction", "estimated_flops_per_eval": 80,
                    "dim": int(self.config.get("dim", 0))}
        if k == "region":
            return {"formula": "active octree leaf search + quadratic polynomial", "estimated_flops_per_eval": 120,
                    "max_depth": int(self.config.get("max_depth", 0))}
        return {"formula": "analytic CSG evaluation", "estimated_flops_per_eval": 80}

    def serialize(self) -> Dict[str, Any]:
        if self._serialized is not None:
            return self._serialized
        raw = uir.serialize_module(self.module)
        zb = zlib_size(raw); zblob = __import__("zlib").compress(raw, 6)
        self._serialized = {
            "raw": raw, "zlib": zblob, "raw_bytes": len(raw), "zlib_bytes": zb,
            "header_bytes": 0, "sha256": __import__("hashlib").sha256(raw).hexdigest(),
            "parameter_count": self.parameter_count(), "precision": str(self.config.get("bits", "fp32")),
        }
        return self._serialized

    def with_precision(self, mode: str = "fp32") -> "USIRSDFBaselineModel":
        # USIR builders already choose bits/fp16; leave representation fixed.
        return self


def attach_reference_fns(dataset: Dict[str, Any]) -> Dict[str, Any]:
    """Inject callables (training oracle only) into split dicts for fitting."""
    for name, sp in dataset["shapes"].items():
        sp["_fn"] = dataset["definitions"][name]["fn"]
    return dataset
