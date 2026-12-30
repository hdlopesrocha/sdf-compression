#!/usr/bin/env python3
"""Local differential and sparse volumetric representation prototypes:
adaptive-grid free local Taylor/Hermite polynomial cells and a sparse adaptive
octree with trilinear surface leaves.
"""
from __future__ import annotations

import itertools
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from base import BaseModel, DOMAIN_HALF, fd_gradient
from implicit_models import evaluate_monomials, monomial_exponents


def _derivative_monomials(U: np.ndarray, exps: np.ndarray, axis: int) -> np.ndarray:
    """Evaluate d/dU_axis of monomial basis at U."""
    U = np.asarray(U, dtype=np.float64).reshape(-1, 3)
    cols = []
    for e in exps:
        e = [int(e[0]), int(e[1]), int(e[2])]
        if e[axis] == 0:
            cols.append(np.zeros(len(U)))
            continue
        e[axis] -= 1
        cols.append((U[:, 0] ** e[0]) * (U[:, 1] ** e[1]) * (U[:, 2] ** e[2]))
    return np.stack(cols, axis=1)


class LocalHermiteModel(BaseModel):
    family = "local_hermite"
    variant = "uniform_octree_local_taylor"
    float_keys = ("coeffs",)
    capabilities = {
        "field_query": True, "surface_query": False, "gradient": True,
        "bounds": True, "exact_sdf": False, "topology": True,
        "semantics": "piecewise local Taylor/Hermite polynomial fitted to values and gradients; C0/C1 not guaranteed across cell faces",
    }

    @classmethod
    def fit(cls, shape_name: str, split: Dict[str, Any], depth: int = 2, degree: int = 2,
            grad_weight: float = 0.55) -> "LocalHermiteModel":
        t0 = time.perf_counter()
        fn = split["_fn"]
        m = cls(shape_name, {"depth": int(depth), "degree": int(degree), "grad_weight": float(grad_weight)})
        nside = 2 ** int(depth)
        h = 2.0 * DOMAIN_HALF / nside
        half = np.array([h / 2.0] * 3)
        centers = np.stack(np.meshgrid(
            np.linspace(-DOMAIN_HALF + half[0], DOMAIN_HALF - half[0], nside),
            np.linspace(-DOMAIN_HALF + half[0], DOMAIN_HALF - half[0], nside),
            np.linspace(-DOMAIN_HALF + half[0], DOMAIN_HALF - half[0], nside),
            indexing="ij"), axis=-1).reshape(-1, 3)
        # local sample offsets in normalized cell coordinates [-1,1]
        if degree >= 3:
            axis = np.array([-0.8, 0.0, 0.8])
        else:
            axis = np.array([-0.75, 0.0, 0.75])
        gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
        u_ref = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        # keep corner/center determinism; S samples
        S = len(u_ref)
        exps = monomial_exponents(degree)
        T = len(exps)
        B = evaluate_monomials(u_ref, exps)  # S,T
        dB = [_derivative_monomials(u_ref, exps, a) for a in range(3)]
        # values + gradient rows normalized by cell half diagonal? use raw derivative wrt u; world grad = d/du / half
        design = np.vstack([B] + [grad_weight * dB[a] for a in range(3)])  # 4S,T
        # homogeneous ridge scaling
        col_scale = np.sqrt(np.mean(design * design, axis=0))
        col_scale[col_scale < 1e-9] = 1.0
        A_aug = design / col_scale[None, :]
        ridge = 1e-8
        AtA = A_aug.T @ A_aug + ridge * np.eye(T)
        pinv = np.linalg.solve(AtA, A_aug.T)  # T,4S
        # sample world positions in all cells (cells,S,3)
        P_all = centers[:, None, :] + u_ref[None, :, :] * half[None, None, :]
        flat = P_all.reshape(-1, 3)
        V = np.asarray(fn(flat), dtype=np.float64).reshape(len(centers), S)
        G = fd_gradient(fn, flat, eps=1.5e-4).reshape(len(centers), S, 3)
        # For gradient rows, target is d f / d u_axis = df/dx_axis * half
        targets = []
        targets.append(V)
        for a in range(3):
            targets.append((grad_weight * G[:, :, a] * half[a]))
        Y = np.concatenate(targets, axis=1)  # cells,4S
        coeff_scaled = (pinv @ Y.T).T  # cells,T in scaled basis
        coeffs = coeff_scaled / col_scale[None, :]
        m.ar["centers"] = centers.astype(np.float64)
        m.ar["half"] = half.astype(np.float64)
        m.ar["exponents"] = exps.astype(np.int32)
        m.ar["coeffs"] = coeffs.astype(np.float64)
        m.meta = {"depth": int(depth), "degree": int(degree), "cells": int(len(centers)),
                  "terms_per_cell": int(T), "grid_n": int(nside), "cell_size": float(h),
                  "samples_per_cell": int(S), "fit_kind": "value+gradient weighted least squares",
                  "continuity": "not enforced across cell boundaries"}
        m.fit_time_sec = time.perf_counter() - t0
        return m

    def _cell_index(self, P: np.ndarray) -> np.ndarray:
        n = int(self.meta["grid_n"])
        h = float(self.meta["cell_size"])
        # center indexing: centers start at -H + h/2
        idx = np.floor((P + DOMAIN_HALF) / h).astype(np.int64)
        idx = np.clip(idx, 0, n - 1)
        return (idx[:, 0] * n + idx[:, 1]) * n + idx[:, 2]

    def field(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        idx = self._cell_index(P)
        centers = self.ar["centers"][idx]
        half = self.ar["half"]
        U = (P - centers) / half
        exps = self.ar["exponents"]
        B = evaluate_monomials(U, exps)
        C = self.ar["coeffs"][idx]
        return np.sum(B * C, axis=1)

    def ops_estimate(self) -> Dict[str, Any]:
        t = int(self.meta.get("terms_per_cell", 0))
        return {"formula": "cell index + local monomial basis + dot product",
                "estimated_flops_per_eval": 3 * t + 12, "terms_per_cell": t,
                "cells": int(self.meta.get("cells", 0))}

    @classmethod
    def from_bytes(cls, raw: bytes) -> "LocalHermiteModel":
        from base import unpack_payload
        meta, arrays = unpack_payload(raw)
        if meta["family"] != cls.family:
            raise ValueError("not a local_hermite payload")
        m = cls(meta["shape"], meta["config"]); m.meta = meta.get("meta", {})
        m.precision = meta.get("precision", "fp32"); m.quant_scales = meta.get("quant_scales", {})
        m.ar = {"centers": arrays["centers"].astype(np.float64),
                "half": arrays["half"].astype(np.float64),
                "exponents": arrays["exponents"].astype(np.int32),
                "coeffs": arrays["coeffs"].astype(np.float64)}
        if m.precision == "int16" and "coeffs" in m.quant_scales:
            m.ar["coeffs"] = m.ar["coeffs"] * m.quant_scales["coeffs"]
        return m


class SparseOctreeModel(BaseModel):
    family = "sparse_volumetric"
    variant = "adaptive_octree_trilinear_surface_leaves"
    capabilities = {
        "field_query": True, "surface_query": False, "gradient": True,
        "bounds": True, "exact_sdf": False, "topology": True,
        "semantics": "sparse adaptive octree occupancy/trilinear zero-set field; far/inside leaves store sign constants, not true distance",
    }

    @classmethod
    def fit(cls, shape_name: str, split: Dict[str, Any], max_depth: int = 3,
            margin: float = 0.035) -> "SparseOctreeModel":
        t0 = time.perf_counter()
        fn = split["_fn"]
        m = cls(shape_name, {"max_depth": int(max_depth), "margin": float(margin)})
        # leaf lists
        leaf_lo: List[np.ndarray] = []
        leaf_hi: List[np.ndarray] = []
        leaf_status: List[int] = []  # 1 surface, 2 inside, 0 outside
        leaf_corners: List[np.ndarray] = []
        active = [(np.array([-DOMAIN_HALF] * 3), np.array([DOMAIN_HALF] * 3))]
        for depth in range(int(max_depth) + 1):
            if not active:
                break
            los = np.stack([a[0] for a in active]); his = np.stack([a[1] for a in active])
            # corner order: (i,j,k) with i for x etc
            offs = np.array([[ix, iy, iz] for ix in (0, 1) for iy in (0, 1) for iz in (0, 1)], dtype=np.float64)
            corners = los[:, None, :] + offs[None, :, :] * (his - los)[:, None, :]  # nc,8,3
            V = np.asarray(fn(corners.reshape(-1, 3)), dtype=np.float64).reshape(len(active), 8)
            centers = 0.5 * (los + his)
            Vc = np.asarray(fn(centers), dtype=np.float64)
            all_in = np.all(V < 0, axis=1) & (Vc < 0)
            all_out = np.all(V > 0, axis=1) & (Vc > 0)
            same = all_in | all_out
            # Conservative-ish empirical classification: require corner/center
            # values outside the cell half diagonal (reference is ~1-Lipschitz)
            # plus the configured margin; otherwise subdivide.
            cell_diag = np.linalg.norm(his - los, axis=1)
            threshold = np.maximum(float(margin), 0.85 * cell_diag)
            safe = np.minimum(np.abs(V), np.abs(Vc)[:, None]).min(axis=1) > threshold
            leafmask = same & safe
            next_active = []
            for i, (lo, hi) in enumerate(active):
                if leafmask[i]:
                    leaf_lo.append(lo.copy()); leaf_hi.append(hi.copy())
                    leaf_corners.append(np.zeros(8))
                    leaf_status.append(2 if all_in[i] else 0)
                elif depth == int(max_depth):
                    leaf_lo.append(lo.copy()); leaf_hi.append(hi.copy())
                    leaf_corners.append(V[i].copy()); leaf_status.append(1)
                else:
                    mid = 0.5 * (lo + hi)
                    for ix in (0, 1):
                        for iy in (0, 1):
                            for iz in (0, 1):
                                clo = np.array([lo[0] if ix == 0 else mid[0],
                                                lo[1] if iy == 0 else mid[1],
                                                lo[2] if iz == 0 else mid[2]])
                                chi = np.array([mid[0] if ix == 0 else hi[0],
                                                mid[1] if iy == 0 else hi[1],
                                                mid[2] if iz == 0 else hi[2]])
                                next_active.append((clo, chi))
            active = next_active
        m.ar["lo"] = np.stack(leaf_lo)
        m.ar["hi"] = np.stack(leaf_hi)
        m.ar["status"] = np.asarray(leaf_status, dtype=np.int32)
        m.ar["corners"] = np.stack(leaf_corners)
        surf_n = int(np.sum(m.ar["status"] == 1))
        m.meta = {"max_depth": int(max_depth), "margin": float(margin),
                  "leaves": int(len(leaf_lo)), "surface_leaves": surf_n,
                  "inside_leaves": int(np.sum(m.ar["status"] == 2)),
                  "outside_leaves": int(np.sum(m.ar["status"] == 0)),
                  "field_semantics": "occupancy + trilinear surface leaves (not SDF)",
                  "continuity": "trilinear across surface leaves; sign discontinuity at classified leaf boundaries possible"}
        m.fit_time_sec = time.perf_counter() - t0
        return m

    def field(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        out = np.full(len(P), float(self.meta.get("margin", 0.035)), dtype=np.float64)
        assigned = np.zeros(len(P), dtype=bool)
        los = self.ar["lo"]; his = self.ar["hi"]; st = self.ar["status"]; corners = self.ar["corners"]
        margin = float(self.meta.get("margin", 0.035))
        for i in range(len(los)):
            inside = np.all((P >= los[i]) & (P <= his[i]), axis=1) & (~assigned)
            if not np.any(inside):
                continue
            idx = np.nonzero(inside)[0]
            if st[i] == 1:
                U = (P[idx] - los[i]) / np.maximum(his[i] - los[i], 1e-12)
                u = U[:, 0]; v = U[:, 1]; w = U[:, 2]
                c = corners[i]
                c00 = c[0] * (1 - u) + c[1] * u  # corner order x outer, y, z inner
                c01 = c[2] * (1 - u) + c[3] * u
                c10 = c[4] * (1 - u) + c[5] * u
                c11 = c[6] * (1 - u) + c[7] * u
                val = (c00 * (1 - v) + c01 * v) * (1 - w) + (c10 * (1 - v) + c11 * v) * w
                out[idx] = val
            else:
                out[idx] = -margin if st[i] == 2 else margin
            assigned[idx] = True
        return out

    def ops_estimate(self) -> Dict[str, Any]:
        return {"formula": "leaf bounding-box scan + trilinear interpolation",
                "estimated_flops_per_eval": 12 * int(self.meta.get("leaves", 0)),
                "leaves": int(self.meta.get("leaves", 0)),
                "surface_leaves": int(self.meta.get("surface_leaves", 0))}

    @classmethod
    def from_bytes(cls, raw: bytes) -> "SparseOctreeModel":
        from base import unpack_payload
        meta, arrays = unpack_payload(raw)
        if meta["family"] != cls.family:
            raise ValueError("not a sparse_volumetric payload")
        m = cls(meta["shape"], meta["config"]); m.meta = meta.get("meta", {})
        m.precision = meta.get("precision", "fp32"); m.quant_scales = meta.get("quant_scales", {})
        m.ar = {"lo": arrays["lo"].astype(np.float64), "hi": arrays["hi"].astype(np.float64),
                "status": arrays["status"].astype(np.int32),
                "corners": arrays["corners"].astype(np.float64)}
        if m.precision == "int16":
            for k in ("lo", "hi", "corners"):
                if k in m.quant_scales:
                    m.ar[k] = m.ar[k] * m.quant_scales[k]
        return m
