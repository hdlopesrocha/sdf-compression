#!/usr/bin/env python3
"""Adaptive cross-scale representation selection and prototype builders.

Implements prototypes A--M under identical data splits, an equal budget-facing
protocol and deterministic optimization: global analytical/quadratic bases,
recursive parent-predicted octree residuals, sparse Haar wavelet hierarchy,
shared symbol dictionary, TT tensor, XDF-style predictive sparse paged
hierarchy, structural primitive base plus residuals, spatial polynomial
hierarchy, Hermite hierarchy, spectral Chebyshev hierarchy, anisotropic
kd-tree hierarchy and the complete adaptive cross-scale representation.
"""
from __future__ import annotations

import copy
import math
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import geometry_analysis as ga
import multiscale_basis as mb
import cross_scale_prediction as csp
import anisotropic_cells as ac
import field_primitives as fp

DEFAULT_BUDGET = 2048
HEADER_SMALL = 32


def _packed_small_bytes(n_coeff: int) -> int:
    return HEADER_SMALL + n_coeff * 2


def _ensure_gradients(data: Dict[str, Any]) -> None:
    if "_G_train" in data:
        return
    shape = data["shape"]
    data["_G_train"] = fp.fd_gradient(shape.value, data["field_train_P"], eps=1e-4)
    data["_G_val"] = fp.fd_gradient(shape.value, data["field_val_P"], eps=1e-4)


# ---------------------------------------------------------------------------
# Structural component discovery (medium-scale primitive base)
# ---------------------------------------------------------------------------

def _ellipsoid_from_points(P: np.ndarray) -> Optional[dict]:
    if len(P) < 8:
        return None
    center = np.mean(P, axis=0)
    X = P - center[None, :]
    cov = (X.T @ X) / max(len(P), 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    R = vecs[:, order]
    for j in range(3):
        k = int(np.argmax(np.abs(R[:, j])))
        if R[k, j] < 0:
            R[:, j] = -R[:, j]
    proj = X @ R
    radii = np.maximum(np.max(np.abs(proj), axis=0) * 0.92, 0.025)
    # quaternion from matrix R (columns local axes)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    q = None
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    else:
        i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
        if i == 0:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            q = (0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s)
        elif i == 1:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            q = ((R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s)
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            q = ((R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s)
    n = math.sqrt(sum(v * v for v in q))
    q = tuple(float(v / n) for v in q)
    return {"center": center.tolist(), "radii": radii.tolist(), "quat": q}


def _kmeans(P: np.ndarray, k: int, seed: int = 0, iters: int = 12):
    rng = np.random.default_rng(seed)
    # deterministic farthest-point initialisation
    centers = [P[int(np.argmin(np.linalg.norm(P - P.mean(axis=0), axis=1)) if k == 1 else 0)]]
    if k > 1:
        centers = [P[0]]
        d = np.linalg.norm(P - centers[0][None, :], axis=1)
        for _ in range(1, k):
            idx = int(np.argmax(d))
            centers.append(P[idx])
            d = np.minimum(d, np.linalg.norm(P - P[idx][None, :], axis=1))
    C = np.asarray(centers, dtype=np.float64)
    assign = np.zeros(len(P), dtype=int)
    for _ in range(iters):
        dist = np.sum((P[:, None, :] - C[None, :, :]) ** 2, axis=2)
        assign = np.argmin(dist, axis=1)
        for j in range(k):
            m = assign == j
            if np.any(m):
                C[j] = P[m].mean(axis=0)
    return C, assign


def discover_structural_primitives(shape: ga.Shape, data: Dict[str, Any], max_parts: int = 6,
                                   optimize: bool = True) -> Dict[str, Any]:
    """Deterministic geometry-only primitive decomposition of the input.

    Clusters surface training samples with deterministic farthest-point
    k-means (selecting k by validation improvement) and fits oriented
    ellipsoids by moment initialisation plus bounded pattern search on the
    shared field error.  No semantic labels are used.
    """
    t0 = time.perf_counter()
    St = data["surface_train"]
    Ptr = data["field_train_P"]
    Vtr = data["field_train_V"]
    # Fit optimization subset: deterministic spaced indices plus near-surface.
    fit_idx = np.linspace(0, len(Ptr) - 1, min(260, len(Ptr))).astype(int)
    Pf = Ptr[fit_idx]; Vf = Vtr[fit_idx]

    best = None
    prev_err = float("inf")
    for k in range(1, max_parts + 1):
        C, assign = _kmeans(St, k, seed=7000 + k)
        prims = []
        for j in range(k):
            pts = St[assign == j]
            pr = _ellipsoid_from_points(pts)
            if pr is None:
                continue
            prims.append(pr)
        if not prims:
            continue
        if optimize:
            steps = [0.055, 0.028]
            for step in steps:
                for j in range(len(prims)):
                    for pname in ("center", "radii"):
                        for dim in range(3):
                            base_val = ac.eval_base_primitives(Pf, prims)
                            err0 = float(np.mean((base_val - Vf) ** 2))
                            best_err = err0
                            best_cand = None
                            for sign in (-1.0, 1.0):
                                cand = [copy.deepcopy(p) for p in prims]
                                c_arr = np.asarray(cand[j][pname], dtype=np.float64).copy()
                                c_arr[dim] = max(0.02, c_arr[dim] + sign * step) if pname == "radii" else c_arr[dim] + sign * step
                                cand[j][pname] = c_arr.tolist()
                                val = ac.eval_base_primitives(Pf, cand)
                                err = float(np.mean((val - Vf) ** 2))
                                if err < best_err:
                                    best_err = err
                                    best_cand = cand
                            if best_cand is not None:
                                prims = [copy.deepcopy(p) for p in best_cand]
        vals = ac.eval_base_primitives(Ptr, prims)
        err = float(np.sqrt(np.mean((vals - Vtr) ** 2)))
        if best is None or err < prev_err * 0.93:
            prev_err = err
            best = (prims, err)
            best_k = k
        elif k > 1 and err > prev_err * 0.97:
            break
    if best is None:
        best = ([], 10.0)
        best_k = 0
    prims, train_rmse = best
    # validation error
    val_pred = ac.eval_base_primitives(data["field_val_P"], prims)
    val_rmse = float(np.sqrt(np.mean((val_pred - data["field_val_V"]) ** 2)))
    # dictionary/symmetry signal: reflection plane among coordinate planes with lowest field reflection error
    sym_planes = []
    for ax, name in enumerate(("x", "y", "z")):
        Q = data["field_train_P"].copy()
        Q[:, ax] = -Q[:, ax]
        refl = shape.value(Q)
        err = float(np.sqrt(np.mean((refl - data["field_train_V"]) ** 2)))
        sym_planes.append((err, name))
    sym_planes.sort()
    sym_err, sym_name = sym_planes[0]
    return {
        "primitives": prims,
        "parts": len(prims),
        "selected_k": int(best_k),
        "train_rmse": train_rmse,
        "val_rmse": val_rmse,
        "bytes": len(ac.pack_base_primitives(prims)) + HEADER_SMALL,
        "reflection_plane": sym_name if sym_err < 0.01 else None,
        "reflection_rmse": sym_err,
        "discovery_sec": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Small baseline models (A/B/D/E/F) and validation wrappers
# ---------------------------------------------------------------------------

class PolyModel:
    def __init__(self, basis: str, coeffs: np.ndarray, domain_half: float,
                 bytes_: int, name: str = "poly"):
        self.basis = basis
        self.coeffs = np.asarray(coeffs, dtype=np.float64)
        self.domain_half = float(domain_half)
        self.bytes = int(bytes_)
        self.name = name
        self.coeff_count = len(self.coeffs)
        self.nonzero_count = int(np.count_nonzero(self.coeffs))
        self.model_type = "function"
        self.analytic_gradient = True

    def eval(self, P, gradient: bool = False, stats: bool = False, max_depth: Optional[int] = None):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        U = P / self.domain_half
        v = mb.eval_basis(self.basis, U, self.coeffs)
        if gradient:
            gu = mb.eval_basis_grad_u(self.basis, U, self.coeffs) / self.domain_half
            if stats:
                return v, gu, {"nodes_visited": 1.0, "traversal_depth": 1.0, "residual_evals": 1.0,
                               "coeff_accesses": float(self.nonzero_count), "page_touches": 1.0,
                               "fallbacks": 0.0, "points": len(P)}
            return v, gu
        if stats:
            return v, {"nodes_visited": 1.0, "traversal_depth": 1.0, "residual_evals": 1.0,
                       "coeff_accesses": float(self.nonzero_count), "page_touches": 1.0,
                       "fallbacks": 0.0, "points": len(P)}
        return v


class EllipsoidAnalyticModel:
    def __init__(self, prim: dict, bytes_: int):
        self.prim = prim
        self.bytes = int(bytes_)
        self.coeff_count = 10
        self.nonzero_count = 10
        self.model_type = "function"
        self.analytic_gradient = True

    def eval(self, P, gradient: bool = False, stats: bool = False, max_depth: Optional[int] = None):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        v = ac.eval_base_primitives(P, [self.prim])
        if gradient:
            eps = 2e-4
            g = np.zeros_like(P)
            for j in range(3):
                d = np.zeros(3); d[j] = eps
                g[:, j] = (ac.eval_base_primitives(P + d[None, :], [self.prim]) -
                           ac.eval_base_primitives(P - d[None, :], [self.prim])) / (2 * eps)
            g = np.clip(g, -2.0, 2.0)
            if stats:
                return v, g, {"nodes_visited": 1.0, "traversal_depth": 1.0, "residual_evals": 1.0,
                              "coeff_accesses": 6.0, "page_touches": 1.0, "fallbacks": 0.0, "points": len(P)}
            return v, g
        if stats:
            return v, {"nodes_visited": 1.0, "traversal_depth": 1.0, "residual_evals": 1.0,
                       "coeff_accesses": 6.0, "page_touches": 1.0, "fallbacks": 0.0, "points": len(P)}
        return v


class TTModel:
    def __init__(self, G1, G2, G3, n_grid: int, domain_half: float, bytes_: int):
        self.G1 = np.asarray(G1, dtype=np.float64)
        self.G2 = np.asarray(G2, dtype=np.float64)
        self.G3 = np.asarray(G3, dtype=np.float64)
        self.n_grid = int(n_grid)
        self.domain_half = float(domain_half)
        self.bytes = int(bytes_)
        self.coeff_count = int(self.G1.size + self.G2.size + self.G3.size)
        self.nonzero_count = self.coeff_count
        self.model_type = "function"
        self.analytic_gradient = False
        self.rank = int(self.G1.shape[1])

    def eval(self, P, gradient: bool = False, stats: bool = False, max_depth: Optional[int] = None):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        U = P / self.domain_half
        n = self.n_grid
        g = np.clip((U + 1.0) * 0.5 * (n - 1), 0.0, n - 1.000001)
        i0 = np.floor(g).astype(int)
        fr = g - i0
        out = np.zeros(len(P))
        for di in (0, 1):
            wx = np.where(di == 1, fr[:, 0], 1.0 - fr[:, 0])
            ix = np.clip(i0[:, 0] + di, 0, n - 1)
            g1 = self.G1[ix]
            for dj in (0, 1):
                wy = np.where(dj == 1, fr[:, 1], 1.0 - fr[:, 1])
                iy = np.clip(i0[:, 1] + dj, 0, n - 1)
                g2 = np.transpose(self.G2[:, iy, :], (1, 0, 2))
                for dk in (0, 1):
                    wz = np.where(dk == 1, fr[:, 2], 1.0 - fr[:, 2])
                    iz = np.clip(i0[:, 2] + dk, 0, n - 1)
                    g3 = self.G3[:, iz].T
                    out += wx * wy * wz * np.einsum("na,nab,nb->n", g1, g2, g3)
        if gradient:
            eps = 2e-3
            gr = np.zeros_like(P)
            for j in range(3):
                d = np.zeros(3); d[j] = eps
                gr[:, j] = (self.eval(P + d[None, :]) - self.eval(P - d[None, :])) / (2 * eps)
            return (out, gr, stats) if stats else (out, gr)
        if stats:
            return out, {"nodes_visited": 1.0, "traversal_depth": 1.0, "residual_evals": 1.0,
                         "coeff_accesses": float(self.rank), "page_touches": 1.0,
                         "fallbacks": 0.0, "points": len(P)}
        return out


class SparseWaveletModel:
    """Fixed-grid 3D Haar sparse wavelet baseline (prototype reimplementation)."""
    def __init__(self, grid: np.ndarray, domain_half: float, bytes_: int,
                 coeff_count: int, nonzero_count: int, storage_note: str = ""):
        self.grid = np.asarray(grid, dtype=np.float64)
        self.n = self.grid.shape[0]
        self.domain_half = float(domain_half)
        self.bytes = int(bytes_)
        self.coeff_count = int(coeff_count)
        self.nonzero_count = int(nonzero_count)
        self.model_type = "function"
        self.analytic_gradient = False
        self.storage_note = storage_note

    def _trilinear(self, P):
        U = P / self.domain_half
        n = self.n
        g = np.clip((U + 1.0) * 0.5 * (n - 1), 0.0, n - 1.000001)
        i0 = np.floor(g).astype(int)
        fr = g - i0
        out = np.zeros(len(P))
        for dx in (0, 1):
            wx = np.where(dx == 1, fr[:, 0], 1.0 - fr[:, 0])
            ix = np.clip(i0[:, 0] + dx, 0, n - 1)
            for dy in (0, 1):
                wy = np.where(dy == 1, fr[:, 1], 1.0 - fr[:, 1])
                iy = np.clip(i0[:, 1] + dy, 0, n - 1)
                for dz in (0, 1):
                    wz = np.where(dz == 1, fr[:, 2], 1.0 - fr[:, 2])
                    iz = np.clip(i0[:, 2] + dz, 0, n - 1)
                    out += wx * wy * wz * self.grid[ix, iy, iz]
        return out

    def eval(self, P, gradient: bool = False, stats: bool = False, max_depth: Optional[int] = None):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        v = self._trilinear(P)
        if gradient:
            eps = 2e-3
            g = np.zeros_like(P)
            for j in range(3):
                d = np.zeros(3); d[j] = eps
                g[:, j] = (self._trilinear(P + d[None, :]) - self._trilinear(P - d[None, :])) / (2 * eps)
            return (v, g, stats) if stats else (v, g)
        if stats:
            return v, {"nodes_visited": 1.0, "traversal_depth": float(self.n), "residual_evals": 1.0,
                       "coeff_accesses": float(self.nonzero_count), "page_touches": 1.0,
                       "fallbacks": 0.0, "points": len(P)}
        return v


class SymbolDictionaryModel:
    """Local 3^3 patch symbol dictionary over a uniform 4^3 block partition."""
    def __init__(self, dictionary: np.ndarray, cell_ids: np.ndarray, offsets: np.ndarray,
                 domain_half: float, bytes_: int):
        self.dictionary = np.asarray(dictionary, dtype=np.float64)  # K x 3x3x3
        self.cell_ids = np.asarray(cell_ids, dtype=int)
        self.offsets = np.asarray(offsets, dtype=np.float64)
        self.domain_half = float(domain_half)
        self.bytes = int(bytes_)
        self.n_axis = 4
        self.coeff_count = int(self.dictionary.size + len(self.cell_ids) * 2)
        self.nonzero_count = self.coeff_count
        self.model_type = "function"
        self.analytic_gradient = False

    def _cell_id(self, P):
        bins = np.floor((P + self.domain_half) / (2 * self.domain_half) * self.n_axis).astype(int)
        bins = np.clip(bins, 0, self.n_axis - 1)
        return bins[:, 0] * 16 + bins[:, 1] * 4 + bins[:, 2], bins

    def eval(self, P, gradient: bool = False, stats: bool = False, max_depth: Optional[int] = None):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        ids, bins = self._cell_id(P)
        out = np.zeros(len(P))
        for ci in np.unique(ids):
            m = ids == ci
            k = self.cell_ids[int(ci)]
            # local coords within block
            edge = 2 * self.domain_half / self.n_axis
            c = -self.domain_half + (np.array([(int(ci) // 16), (int(ci) // 4) % 4, int(ci) % 4]) + 0.5) * edge
            U = (P[m] - c[None, :]) / (edge * 0.5)
            U = np.clip(U, -1.0, 1.0)
            g = np.clip((U + 1.0) * 0.5 * 2, 0.0, 1.999)
            i0 = np.floor(g).astype(int); fr = g - i0
            tmpl = self.dictionary[int(k)]
            val = np.zeros(np.sum(m))
            for dx in (0, 1):
                wx = fr[:, 0] if dx else 1.0 - fr[:, 0]
                ix = np.clip(i0[:, 0] + dx, 0, 2)
                for dy in (0, 1):
                    wy = fr[:, 1] if dy else 1.0 - fr[:, 1]
                    iy = np.clip(i0[:, 1] + dy, 0, 2)
                    for dz in (0, 1):
                        wz = fr[:, 2] if dz else 1.0 - fr[:, 2]
                        iz = np.clip(i0[:, 2] + dz, 0, 2)
                        val += wx * wy * wz * tmpl[ix, iy, iz]
            out[m] = val + self.offsets[int(ci)]
        if gradient:
            eps = 2e-3
            g = np.zeros_like(P)
            for j in range(3):
                d = np.zeros(3); d[j] = eps
                g[:, j] = (self.eval(P + d[None, :]) - self.eval(P - d[None, :])) / (2 * eps)
            return (out, g, stats) if stats else (out, g)
        if stats:
            return out, {"nodes_visited": 1.0, "traversal_depth": 2.0, "residual_evals": 1.0,
                         "coeff_accesses": 8.0, "page_touches": 1.0, "fallbacks": 0.0, "points": len(P)}
        return out


class BasePrimitiveModel:
    """Structural primitive base only (ablation base + medium components)."""
    def __init__(self, prims: List[dict], bytes_: int):
        self.prims = list(prims)
        self.bytes = int(bytes_)
        self.coeff_count = len(prims) * 10
        self.nonzero_count = self.coeff_count
        self.model_type = "function"
        self.analytic_gradient = False

    def eval(self, P, gradient: bool = False, stats: bool = False, max_depth: Optional[int] = None):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        v = ac.eval_base_primitives(P, self.prims)
        if gradient:
            eps = 2e-4
            g = np.zeros_like(P)
            for j in range(3):
                d = np.zeros(3); d[j] = eps
                g[:, j] = (ac.eval_base_primitives(P + d[None, :], self.prims) -
                           ac.eval_base_primitives(P - d[None, :], self.prims)) / (2 * eps)
            return (v, g, stats) if stats else (v, g)
        if stats:
            return v, {"nodes_visited": 1.0, "traversal_depth": 1.0, "residual_evals": 1.0,
                       "coeff_accesses": float(len(self.prims)), "page_touches": 1.0,
                       "fallbacks": 0.0, "points": len(P)}
        return v


# ---------------------------------------------------------------------------
# Tree builder
# ---------------------------------------------------------------------------

@dataclass
class TreeConfig:
    partition: str = "octree"            # 'octree' or 'kd'
    predictive: bool = False
    prediction_mode: str = "full"         # 'full' or 'value'
    root_basis: str = "quadratic"
    basis_mode: str = "fixed"             # 'fixed' or 'adaptive'
    basis_pool: Tuple[str, ...] = ("quadratic", "hermite", "chebyshev")
    fixed_basis: str = "quadratic"
    quant: str = "fp16"                   # 'fp16' or 'int16'
    sparse_rel: float = 0.0               # relative coefficient threshold
    sparse_select: bool = False           # greedy term-mask selection
    quant_accept_rel: float = 0.12
    quant_accept_abs: float = 5e-4
    sparse_accept_rel: float = 0.25
    sparse_accept_abs: float = 1e-3
    basis_byte_penalty: float = 8e-5
    oriented: bool = False
    dictionary: bool = False
    dictionary_tol: float = 0.12
    dictionary_max_entries: int = 8
    cert_aware: bool = False
    cert_tolerance: float = 1e-5
    budget_bytes: int = DEFAULT_BUDGET
    max_splits: int = 160
    max_depth: int = 7
    min_val_points: int = 2


def _node_contains(tree: ac.TreeModel, nd: ac.TreeNode, P: np.ndarray) -> np.ndarray:
    return np.all((P >= nd.center - nd.half - 1e-12) & (P <= nd.center + nd.half + 1e-12), axis=1)


def _probe_points(nd: ac.TreeNode, n_axis: int = 3):
    xs = np.linspace(-0.68, 0.68, n_axis)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    U = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    return U


def _basis_byte_cost(basis: str, sparse: bool = False) -> int:
    return ac.NODE_RECORD_SIZE + mb.basis_dim(basis) * 2 + (4 if sparse else 0)


def _choose_kd_axis(shape: ga.Shape, data: Dict[str, Any], nd: ac.TreeNode) -> int:
    P = data["field_train_P"]
    # use train points inside
    Pm = np.all((P >= nd.center - nd.half) & (P <= nd.center + nd.half), axis=1)
    Q = P[Pm]
    if len(Q) >= 8:
        spread = np.std(Q, axis=0)
        # prefer axes with both point spread and remaining cell extent
        score = spread * nd.half
        if np.max(score) > 1e-12:
            return int(np.argmax(score))
    ext = nd.half / np.maximum(nd.half.max(), 1e-12)
    axes = np.where(np.abs(ext - ext.max()) < 1e-9)[0]
    return int(axes[nd.level % len(axes)]) if len(axes) else int(np.argmax(ext))


def _local_grad(U, G_world, nd: ac.TreeNode):
    if nd.rotation is not None:
        return (G_world @ nd.rotation) * (nd.half_rot if nd.half_rot is not None else nd.half)[None, :]
    return G_world * nd.half[None, :]


def _fit_tree_node(tree: ac.TreeModel, idx: int, shape: ga.Shape, data: Dict[str, Any],
                   cfg: TreeConfig, parent_idx: Optional[int]) -> Dict[str, Any]:
    nd = tree.nodes[idx]
    Ptr_all = data["field_train_P"]
    Vtr_all = data["field_train_V"]
    Gtr_all = data.get("_G_train")
    m = np.all((Ptr_all >= nd.center - nd.half - 1e-10) & (Ptr_all <= nd.center + nd.half + 1e-10), axis=1)
    P = Ptr_all[m]; y = Vtr_all[m]
    G = Gtr_all[m] if (Gtr_all is not None and len(Gtr_all) == len(Ptr_all)) else None
    high_order = cfg.basis_mode == "adaptive" or cfg.fixed_basis in ("hermite", "chebyshev")
    need_probe = high_order or len(P) < 16
    if need_probe:
        n_axis = 3 if high_order or len(P) < 16 else 2
        U_probe = _probe_points(nd, n_axis=n_axis)
        P_probe = tree.node_to_world(nd, U_probe)
        P = np.concatenate([P, P_probe], axis=0)
        y = np.concatenate([y, shape.value(P_probe)], axis=0)
        if high_order:
            Gp = fp.fd_gradient(shape.value, P_probe, eps=1e-4)
            G = np.concatenate([G, Gp], axis=0) if G is not None else Gp
    # orientation frame from positions (deterministic PCA)
    if cfg.oriented:
        R, hr = ac.oriented_frame_from_points(P, nd.center, nd.half)
        if R is not None:
            nd.rotation = R
            nd.half_rot = hr
    U = tree.world_to_node(nd, P)
    base_fn = (lambda Q: ac.eval_base_primitives(Q, tree.base_primitives)) if tree.base_primitives else None
    base_vals = base_fn(P) if base_fn is not None else np.zeros(len(P))
    pred_coeffs = None
    pred_vals = np.zeros(len(P))
    pred_grad = np.zeros_like(P) if G is not None else None
    parent = tree.nodes[parent_idx] if (cfg.predictive and parent_idx is not None) else None
    if parent is not None:
        if cfg.prediction_mode == "value":
            cval = float(_eval_node_field(tree, parent, nd.center[None, :])[0])
            pred_coeffs = np.zeros(mb.basis_dim(nd.basis), dtype=np.float64)
            pred_coeffs[0] = cval
            pred_vals = np.full(len(P), cval)
            pred_grad = np.zeros_like(P) if G is not None else None
        else:
            # exact parent evaluation/gradient (independent of child basis)
            pred_vals, pred_grad_w = tree._eval_node_poly(parent, P, gradient=True)
            if G is None:
                pred_grad = None
            else:
                pred_grad = pred_grad_w
            pred_coeffs = ac.transport_node_coeffs(tree, parent_idx, idx, parent.effective, nd.basis)
    target_v = y - base_vals - pred_vals
    base_grad = None

    def get_base_grad(Q, n_points):
        nonlocal base_grad
        if base_fn is None:
            return np.zeros_like(Q)
        return fp.fd_gradient(base_fn, Q, eps=1e-4)

    candidates = [cfg.fixed_basis] if cfg.basis_mode == "fixed" else list(cfg.basis_pool)
    best = None
    Pv_all = data["field_val_P"]
    for basis in candidates:
        if cfg.predictive and parent is not None:
            if cfg.prediction_mode == "value":
                if basis != "quadratic":
                    continue
                cand_pred_coeff = np.zeros(mb.basis_dim(basis))
                cand_pred_coeff[0] = float(_eval_node_field(tree, parent, nd.center[None, :])[0])
                cand_pred_vals = np.full(len(P), cand_pred_coeff[0])
                cand_pred_grad = np.zeros_like(P) if G is not None else None
            else:
                cand_pred_coeff = ac.transport_node_coeffs(tree, parent_idx, idx, parent.effective, basis)
                cand_pred_vals = mb.eval_basis(basis, U, cand_pred_coeff)
                if G is not None:
                    gu = mb.eval_basis_grad_u(basis, U, cand_pred_coeff)
                    hr = nd.half_rot if (nd.rotation is not None and nd.half_rot is not None) else nd.half
                    cg = gu / hr[None, :]
                    if nd.rotation is not None:
                        cg = cg @ nd.rotation.T
                    cand_pred_grad = cg
                else:
                    cand_pred_grad = None
        else:
            cand_pred_coeff = None
            cand_pred_vals = np.zeros(len(P))
            cand_pred_grad = None
        cand_target = y - base_vals - cand_pred_vals
        if basis == "hermite":
            if G is None:
                continue
            bg = get_base_grad(P, len(P)) if base_fn is not None else 0.0
            pg = cand_pred_grad if cand_pred_grad is not None else 0.0
            G_res = G - bg - pg
            G_u = _local_grad(U, G_res, nd)
            coef = mb.fit_basis("hermite", U, cand_target, ridge=1e-4, G=G_u, grad_weight=0.15)
        elif basis == "quadratic":
            coef = mb.fit_basis("quadratic", U, cand_target, ridge=1e-6)
        elif basis == "chebyshev":
            coef = mb.fit_basis("chebyshev", U, cand_target, ridge=1e-4)
        elif basis == "linear":
            coef = mb.fit_basis("linear", U, cand_target, ridge=1e-6)
        else:
            coef = mb.fit_basis(basis, U, cand_target, ridge=1e-6)
        if not np.all(np.isfinite(coef)):
            continue
        # reference unquantized full field at training points and node validation points
        fit_pred_dense = mb.eval_basis(basis, U, coef) + base_vals + cand_pred_vals
        fit_rmse_dense = float(np.sqrt(np.mean((fit_pred_dense - y) ** 2)))
        mv = _node_contains(tree, nd, Pv_all)
        if int(np.sum(mv)) >= 8:
            Vv = data["field_val_V"][mv]
            basev_val = base_fn(Pv_all[mv]) if base_fn is not None else 0.0
            if cand_pred_coeff is not None:
                pv_val = mb.eval_basis(basis, tree.world_to_node(nd, Pv_all[mv]), cand_pred_coeff)
            else:
                pv_val = 0.0
            dense_val = float(np.sqrt(np.mean((mb.eval_basis(basis, tree.world_to_node(nd, Pv_all[mv]), coef) + basev_val + pv_val - Vv) ** 2)))
            use_val = True
        else:
            dense_val = fit_rmse_dense
            use_val = False
        # greedy term selection (keeps largest coefficients; mask only if >=3 terms dropped)
        sparse_thresh = 0.0
        dim = len(coef)
        if cfg.sparse_select and dim > 6 and basis in ("quadratic", "chebyshev", "hermite", "linear"):
            order_abs = np.sort(np.abs(coef))[::-1]
            min_keep = 4 if basis == "linear" else max(4, dim - 6)
            chosen_k = None
            for k in range(min_keep, dim - 2):
                # keep top k coefficients
                thresh_keep = order_abs[k - 1] * 0.999999
                pred_sparse = mb.eval_basis(basis, U, np.where(np.abs(coef) >= thresh_keep, coef, 0.0)) + base_vals + cand_pred_vals
                fit_rmse_s = float(np.sqrt(np.mean((pred_sparse - y) ** 2)))
                if use_val:
                    Pvv = Pv_all[mv]; Uv = tree.world_to_node(nd, Pvv)
                    predv_s = mb.eval_basis(basis, Uv, np.where(np.abs(coef) >= thresh_keep, coef, 0.0)) + basev_val + pv_val
                    val_rmse_s = float(np.sqrt(np.mean((predv_s - Vv) ** 2)))
                else:
                    val_rmse_s = fit_rmse_s
                if (fit_rmse_s <= fit_rmse_dense * (1.0 + cfg.sparse_accept_rel) + cfg.sparse_accept_abs and
                        val_rmse_s <= dense_val * (1.0 + cfg.sparse_accept_rel) + cfg.sparse_accept_abs):
                    chosen_k = k
                    break
            if chosen_k is not None and chosen_k <= dim - 3:
                kept = order_abs[chosen_k - 1]
                dropped = order_abs[chosen_k] if chosen_k < dim else 0.0
                sparse_thresh = 0.5 * (kept + dropped) if dropped > 0 else kept * 0.999999
        # quantization modes
        if cfg.quant == "adaptive":
            modes = ["int8", "int16", "fp16"]
        else:
            modes = [cfg.quant]
        candidate_results = []
        for mode in modes:
            rd = ac.TreeNode(nd.center, nd.half, nd.level, nd.is_leaf, basis, coef.copy(),
                             rotation=nd.rotation, half_rot=nd.half_rot)
            tree.quantize_node_obj(rd, mode=mode, sparse_threshold=sparse_thresh)
            if cand_pred_coeff is not None:
                rd.effective = cand_pred_coeff + rd.coeffs
            else:
                rd.effective = rd.coeffs.copy()
            if int(np.sum(mv)) >= 8:
                Pvv = Pv_all[mv]; Uv = tree.world_to_node(nd, Pvv)
                pv_val = (mb.eval_basis(basis, Uv, cand_pred_coeff) if cand_pred_coeff is not None else 0.0)
                predv_q = mb.eval_basis(basis, Uv, rd.effective) + (base_fn(Pvv) if base_fn is not None else 0.0)
                val_rmse_q = float(np.sqrt(np.mean((predv_q - Vv) ** 2)))
            else:
                pred_q = mb.eval_basis(basis, U, rd.effective) + base_vals
                val_rmse_q = float(np.sqrt(np.mean((pred_q - y) ** 2)))
            stor = (4 + rd.stored_nonzero * (1 if mode == "int8" else 2)) if rd.mask else len(rd.coeffs) * (1 if mode == "int8" else 2)
            candidate_results.append((val_rmse_q, stor, mode, rd))
        if cfg.quant == "adaptive" and cfg.cert_aware and sparse_thresh > 0.0:
            # also offer dense quantized variants so the certification-bound
            # tolerance can be met without sparse-term truncation error
            for mode in ("int16", "fp16"):
                rd_d = ac.TreeNode(nd.center, nd.half, nd.level, nd.is_leaf, basis, coef.copy(),
                                   rotation=nd.rotation, half_rot=nd.half_rot)
                tree.quantize_node_obj(rd_d, mode=mode, sparse_threshold=0.0)
                if cand_pred_coeff is not None:
                    rd_d.effective = cand_pred_coeff + rd_d.coeffs
                else:
                    rd_d.effective = rd_d.coeffs.copy()
                if int(np.sum(mv)) >= 8:
                    Uv = tree.world_to_node(nd, Pv_all[mv])
                    predv_d = mb.eval_basis(basis, Uv, rd_d.effective) + (base_fn(Pv_all[mv]) if base_fn is not None else 0.0)
                    val_rmse_d = float(np.sqrt(np.mean((predv_d - Vv) ** 2)))
                else:
                    pred_d = mb.eval_basis(basis, U, rd_d.effective) + base_vals
                    val_rmse_d = float(np.sqrt(np.mean((pred_d - y) ** 2)))
                stor_d = len(rd_d.coeffs) * (1 if mode == "int8" else 2)
                candidate_results.append((val_rmse_d, stor_d, mode, rd_d))
        if cfg.quant == "adaptive":
            # pick cheapest storage mode whose error stays near unquantized dense error
            feasible = [c for c in candidate_results
                        if c[0] <= dense_val * (1.0 + cfg.quant_accept_rel) + cfg.quant_accept_abs]
            if feasible:
                pool_c = feasible
            else:
                pool_c = list(candidate_results)
            if cfg.cert_aware:
                # Certification-aware precision policy: among modes satisfying
                # the quantization/truncation bound tolerance, choose the
                # cheapest; if none satisfies it, use the tightest bound.
                cert_ok = [c for c in pool_c if getattr(c[3], "cert_bound", 0.0) <= cfg.cert_tolerance]
                if cert_ok:
                    pick = min(cert_ok, key=lambda c: (c[1], c[0]))
                else:
                    pick = min(pool_c, key=lambda c: (getattr(c[3], "cert_bound", 1e9), c[1]))
            else:
                pick = min(pool_c, key=lambda c: (c[1], c[0]))
        else:
            pick = candidate_results[0]
        val_rmse, stor, mode, rd = pick
        # remove invalid mask metadata consistency
        coeff_bytes = stor
        score = val_rmse + (cfg.basis_byte_penalty * coeff_bytes if cfg.basis_mode == "adaptive" else 0.0)
        if best is None or score < best[0]:
            best = (score, basis, rd, val_rmse)
    if best is None:
        # fallback to linear constant fit
        coef = mb.fit_basis("linear", U, y - base_vals)
        rd = ac.TreeNode(nd.center, nd.half, nd.level, nd.is_leaf, "linear", coef.copy(),
                         rotation=nd.rotation, half_rot=nd.half_rot)
        rd.effective = rd.coeffs.copy()
        best = (1e9, "linear", rd, 1e9)
    _, basis, rd, val_rmse = best
    nd.basis = basis
    nd.coeffs = rd.coeffs
    nd.mask = rd.mask
    nd.stored_nonzero = rd.stored_nonzero
    nd.quant = rd.quant
    nd.scale = rd.scale
    nd.cert_bound = getattr(rd, "cert_bound", 0.0)
    nd.effective = rd.effective
    nd.lod_effective = rd.effective.copy() if rd.effective is not None else None
    return {"basis": basis, "val_rmse": val_rmse, "points": len(P),
            "uses_probe": need_probe, "probe_count": len(P) - int(np.sum(m))}


def _eval_node_field(tree: ac.TreeModel, nd: ac.TreeNode, P: np.ndarray) -> np.ndarray:
    return tree._eval_node_poly(nd, P, gradient=False)


def _eval_node_field_with(tree: ac.TreeModel, nd: ac.TreeNode, P: np.ndarray) -> np.ndarray:
    return tree._eval_node_poly(nd, P, gradient=False)


def _leaf_val_error(tree: ac.TreeModel, idx: int, shape: ga.Shape, data: Dict[str, Any]) -> Tuple[float, int]:
    nd = tree.nodes[idx]
    if nd.effective is None:
        return -1.0, 0
    Pv = data["field_val_P"]
    mv = _node_contains(tree, nd, Pv)
    n = int(np.sum(mv))
    if n < 1:
        # fallback to training points in leaf
        Pt = data["field_train_P"]
        mt = np.all((Pt >= nd.center - nd.half) & (Pt <= nd.center + nd.half), axis=1)
        if int(np.sum(mt)) < 1:
            return 0.0, 0
        pred = _eval_node_field(tree, nd, Pt[mt])
        if tree.base_primitives:
            pred = pred + ac.eval_base_primitives(Pt[mt], tree.base_primitives)
        err = pred - data["field_train_V"][mt]
        return float(np.sum(err ** 2)), int(np.sum(mt))
    pred = _eval_node_field(tree, nd, Pv[mv])
    if tree.base_primitives:
        pred = pred + ac.eval_base_primitives(Pv[mv], tree.base_primitives)
    err = pred - data["field_val_V"][mv]
    mse = float(np.sum(err ** 2))
    return mse, n


def build_adaptive_tree(shape: ga.Shape, data: Dict[str, Any], cfg: TreeConfig,
                        base_primitives: Optional[List[dict]] = None,
                        model_name: str = "tree") -> Tuple[ac.TreeModel, Dict[str, Any]]:
    _ensure_gradients(data)
    t0 = time.perf_counter()
    if base_primitives is None:
        base_primitives = []
    tree = ac.TreeModel(ga.MODEL_MIN, ga.MODEL_MAX, predictive=cfg.predictive,
                        partition=cfg.partition, base_primitives=base_primitives)
    tree.prediction_mode = cfg.prediction_mode
    tree.cert_aware_flag = cfg.cert_aware
    root_basis = cfg.root_basis if cfg.basis_mode == "fixed" else "quadratic"
    tree.add_root(root_basis, None)
    fit_info = _fit_tree_node(tree, 0, shape, data, cfg, None)
    tree.nodes[0].effective = tree.nodes[0].coeffs.copy() if tree.nodes[0].coeffs is not None else None
    tree.nodes[0].lod_effective = tree.nodes[0].effective.copy() if tree.nodes[0].effective is not None else None
    split_count = 0
    rejected_splits = 0
    basis_usage: Dict[str, int] = {}
    basis_usage[fit_info["basis"]] = basis_usage.get(fit_info["basis"], 0) + 1
    splits = 0
    max_depth_seen = 0
    while splits < cfg.max_splits:
        # pick leaf with largest error (cert-first if certification-aware)
        leaf_ids = [i for i, n in enumerate(tree.nodes) if n.is_leaf]
        best_idx = None; best_key = -1.0
        for i in leaf_ids:
            nd = tree.nodes[i]
            if nd.level >= cfg.max_depth:
                continue
            mse, nval = _leaf_val_error(tree, i, shape, data)
            if mse < 0:
                continue
            key = mse
            if key > best_key:
                best_key = key; best_idx = i
        if best_idx is None or best_key <= 1e-18:
            break
        parent = tree.nodes[best_idx]
        if not parent.is_leaf:
            break
        # snapshot parent for rollback
        old_len = len(tree.nodes)
        parent_snapshot = copy.deepcopy(parent)
        # split
        if cfg.partition == "octree":
            child_basis = cfg.fixed_basis if cfg.basis_mode == "fixed" else "quadratic"
            children = tree.split_octree(best_idx, child_basis=child_basis)
        else:
            axis = _choose_kd_axis(shape, data, parent)
            child_basis = cfg.fixed_basis if cfg.basis_mode == "fixed" else "quadratic"
            children = list(tree.split_kd(best_idx, axis, child_basis=(child_basis, child_basis)))
        if not cfg.predictive:
            # non-predictive trees store coefficients only on leaves; retain
            # the coarse snapshot for progressive LOD evaluation.
            if tree.nodes[best_idx].effective is not None:
                tree.nodes[best_idx].lod_effective = tree.nodes[best_idx].effective.copy()
            tree.nodes[best_idx].coeffs = None
            tree.nodes[best_idx].effective = None
            tree.nodes[best_idx].mask = 0
            tree.nodes[best_idx].stored_nonzero = 0
        for ci in children:
            fi = _fit_tree_node(tree, ci, shape, data, cfg, best_idx)
            basis_usage[fi["basis"]] = basis_usage.get(fi["basis"], 0) + 1
            max_depth_seen = max(max_depth_seen, tree.nodes[ci].level)
        cur_bytes = tree.stored_bytes()
        if cur_bytes > cfg.budget_bytes:
            # rollback split
            tree.nodes = tree.nodes[:old_len]
            tree.nodes[best_idx] = parent_snapshot
            rejected_splits += 1
            break
        splits += 1
    # optional leaf dictionary compression for complete M
    dict_stats = {"entries": 0, "replaced_leaves": 0, "original_coeff_bytes": 0, "new_coeff_bytes": 0}
    if cfg.dictionary:
        dict_stats = tree.apply_leaf_dictionary(max_entries=cfg.dictionary_max_entries,
                                                tol=cfg.dictionary_tol)
    # recompute effective coefficients from stored decoded values for consistency
    tree.recompute_effective()
    tree.assign_pages()
    pack = ac.pack_tree(tree)
    # verify stored_bytes matches pack closely (debug / measured)
    stats = {
        "model": model_name,
        "build_sec": time.perf_counter() - t0,
        "splits": splits,
        "rejected_splits": rejected_splits,
        "basis_usage": basis_usage,
        "dictionary": dict_stats,
        "pack_bytes_actual": len(pack),
        "stored_bytes_estimate": tree.stored_bytes(),
        "counts": tree.node_counts(),
        "pages": tree.page_count,
        "certified_leaves": sum(1 for n in tree.nodes if n.is_leaf and getattr(n, "cert_bound", 0.0) <= cfg.cert_tolerance),
        "leaf_count_cert_denominator": sum(1 for n in tree.nodes if n.is_leaf),
        "unresolved_quant_leaves": sum(1 for n in tree.nodes if n.is_leaf and getattr(n, "cert_bound", 0.0) > cfg.cert_tolerance),
        "max_depth": max(n.level for n in tree.nodes),
    }
    tree._last_pack = pack
    tree._build_stats = stats
    return tree, stats


# ---------------------------------------------------------------------------
# Wrapper for trees and methods A--M builders
# ---------------------------------------------------------------------------

def _model_from_tree(tree: ac.TreeModel, name: str, extra_stats: Dict[str, Any] = None) -> Dict[str, Any]:
    if not hasattr(tree, "_last_pack"):
        tree._last_pack = ac.pack_tree(tree)
    tree.assign_pages()
    pack = tree._last_pack
    stats = dict(getattr(tree, "_build_stats", {}))
    if extra_stats:
        stats.update(extra_stats)
    return {
        "name": name,
        "model": tree,
        "model_type": "tree",
        "bytes": len(pack),
        "pack_bytes": len(pack),
        "counts": tree.node_counts(),
        "pages": tree.page_count,
        "build_stats": stats,
        "analytic_gradient": True,
    }


def fit_method_A(shape, data) -> Dict[str, Any]:
    """Single-scale analytical SDF: fitted oriented ellipsoid."""
    t0 = time.perf_counter()
    S = data["surface_train"]
    pr = _ellipsoid_from_points(S)
    if pr is None:
        pr = {"center": [0, 0, 0], "radii": [0.4, 0.4, 0.4], "quat": (0, 0, 0, 1)}
    # bounded pattern search on center + radii
    P = data["field_train_P"][np.linspace(0, len(data["field_train_P"]) - 1, 240).astype(int)]
    V = shape.value(P)
    prims = [pr]
    for step in (0.08, 0.04):
        for pname in ("center", "radii"):
            for dim in range(3):
                base_val = ac.eval_base_primitives(P, prims)
                best_err = float(np.mean((base_val - V) ** 2))
                best_prim = copy.deepcopy(prims[0])
                for sign in (-1.0, 1.0):
                    cand = copy.deepcopy(prims[0])
                    arr = np.asarray(cand[pname], dtype=np.float64)
                    arr[dim] = max(0.02, arr[dim] + sign * step) if pname == "radii" else arr[dim] + sign * step
                    cand[pname] = arr.tolist()
                    val = ac.eval_base_primitives(P, [cand])
                    err = float(np.mean((val - V) ** 2))
                    if err < best_err:
                        best_err = err; best_prim = cand
                prims = [best_prim]
    pr = prims[0]
    payload = ac.pack_base_primitives(prims)
    bytes_ = HEADER_SMALL + len(payload)
    model = EllipsoidAnalyticModel(pr, bytes_)
    return {"name": "A_single_analytical", "model": model, "model_type": "function",
            "bytes": bytes_, "counts": {"coefficients": 10, "nonzero": 10},
            "build_stats": {"build_sec": time.perf_counter() - t0, "type": "ellipsoid"},
            "analytic_gradient": True}


def fit_method_B(shape, data, budget: int = DEFAULT_BUDGET) -> Dict[str, Any]:
    """Single-scale quadratic polynomial approximation (global)."""
    t0 = time.perf_counter()
    U = data["field_train_P"] / ga.MODEL_HALF
    coef = mb.fit_basis("quadratic", U, data["field_train_V"], ridge=1e-8)
    coef = mb.quantize_fp16(coef)
    bytes_ = HEADER_SMALL + len(coef) * 2
    model = PolyModel("quadratic", coef, ga.MODEL_HALF, bytes_, name="global_quadratic")
    return {"name": "B_single_quadratic", "model": model, "model_type": "function",
            "bytes": bytes_, "counts": {"coefficients": len(coef), "nonzero": int(np.count_nonzero(coef))},
            "build_stats": {"build_sec": time.perf_counter() - t0}, "analytic_gradient": True}


def fit_method_wavelet(shape, data, budget: int = DEFAULT_BUDGET) -> Dict[str, Any]:
    """D: existing sparse wavelet hierarchy baseline on a fixed 8^3 grid."""
    t0 = time.perf_counter()
    n = 8
    xs = np.linspace(-ga.MODEL_HALF, ga.MODEL_HALF, n)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    grid = shape.value(P).reshape(n, n, n)
    # Build 1D orthonormal Haar matrix of size 8 via recursive construction.
    def haar_matrix(m):
        if m == 1:
            return np.array([[1.0]])
        Hprev = haar_matrix(m // 2)
        H = np.zeros((m, m))
        half = m // 2
        H[0, :half] = Hprev[0, :] / math.sqrt(2.0)
        H[0, half:] = Hprev[0, :] / math.sqrt(2.0)
        H[1, :half] = Hprev[0, :] / math.sqrt(2.0)
        H[1, half:] = -Hprev[0, :] / math.sqrt(2.0)
        ndet = half - 1
        if ndet > 0:
            H[2:2 + ndet, :half] = Hprev[1:, :]
            H[2 + ndet:2 + 2 * ndet, half:] = Hprev[1:, :]
        return H
    H = haar_matrix(n)
    coeffs = np.einsum("ai,bj,ck,ijk->abc", H, H, H, grid)
    flat = coeffs.ravel()
    order = np.argsort(np.abs(flat))[::-1]
    # storage: 32B header, each kept coeff 2B value + 2B index (16-bit)
    max_k = max(1, (budget - HEADER_SMALL - 2) // 4)
    keep = min(len(flat), max_k)
    idx = order[:keep]
    sparse = np.zeros_like(flat); sparse[idx] = flat[idx]
    recon = np.einsum("ai,bj,ck,abc->ijk", H, H, H, sparse.reshape(n, n, n))
    bytes_ = HEADER_SMALL + 2 + keep * 4
    model = SparseWaveletModel(recon, ga.MODEL_HALF, bytes_, len(flat), keep,
                               "8^3 Haar coefficients with top-K sparse indices; grid inverse used for prototype baseline evaluation")
    return {"name": "D_wavelet_hierarchy", "model": model, "model_type": "function",
            "bytes": bytes_, "counts": {"coefficients": keep, "nonzero": keep, "grid": n ** 3},
            "build_stats": {"build_sec": time.perf_counter() - t0, "grid": n}, "analytic_gradient": False}


def fit_method_symbol(shape, data, budget: int = DEFAULT_BUDGET) -> Dict[str, Any]:
    """E: shared local patch symbol dictionary baseline."""
    t0 = time.perf_counter()
    n_axis = 4
    edge = 2 * ga.MODEL_HALF / n_axis
    grids = []
    offsets = []
    # sample 3^3 patch inside each of 4^3 cells
    local_pts = []
    xs = np.linspace(-1, 1, 3)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    U = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    cells = []
    for ix in range(n_axis):
        for iy in range(n_axis):
            for iz in range(n_axis):
                c = -ga.MODEL_HALF + (np.array([ix, iy, iz]) + 0.5) * edge
                cells.append(c)
                Pp = c[None, :] + U * (edge * 0.5)
                vals = shape.value(Pp).reshape(3, 3, 3)
                # center patch around coarse mean to improve dictionary sharing
                mean = float(vals.mean())
                grids.append(vals - mean)
                offsets.append(mean)
    patches = np.asarray([g.ravel() for g in grids])
    # dictionary size selected to fit budget: each symbol 27*2 + 1B = 55B; cells 6B
    fixed = HEADER_SMALL + 1 + len(cells) * 6 + 2
    max_k = max(1, min(24, (budget - fixed) // 55))
    K = int(max_k)
    centers = patches[np.linspace(0, len(patches) - 1, K).round().astype(int)].copy()
    for _ in range(18):
        dist = np.sum((patches[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        assign = np.argmin(dist, axis=1)
        for k in range(K):
            mk = assign == k
            if np.any(mk):
                centers[k] = patches[mk].mean(axis=0)
        # refine top-2 assignment with centroid update
    counts = np.bincount(assign, minlength=K)
    # prune unused entries and compact
    used = [k for k in range(K) if counts[k] > 0]
    remap = {k: j for j, k in enumerate(used)}
    dictionary = centers[used].reshape(len(used), 3, 3, 3)
    assign2 = np.array([remap[int(a)] for a in assign], dtype=int)
    offsets_arr = np.asarray(offsets, dtype=np.float64)
    bytes_ = HEADER_SMALL + 1 + len(used) * 55 + len(cells) * 6 + 2
    model = SymbolDictionaryModel(dictionary, assign2, offsets_arr, ga.MODEL_HALF, bytes_)
    return {"name": "E_symbol_dictionary", "model": model, "model_type": "function",
            "bytes": bytes_, "counts": {"coefficients": model.coeff_count,
                                        "nonzero": model.nonzero_count,
                                        "dictionary": len(used), "blocks": len(cells)},
            "build_stats": {"build_sec": time.perf_counter() - t0, "dictionary": len(used),
                            "used_symbols": len(used)}, "analytic_gradient": False}


def fit_method_TT(shape, data, budget: int = DEFAULT_BUDGET) -> Dict[str, Any]:
    """F: global tensor-train representation on an 8^3 sampled grid."""
    from residual_decomposition import _tt_decompose
    t0 = time.perf_counter()
    n = 8
    xs = np.linspace(-ga.MODEL_HALF, ga.MODEL_HALF, n)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    grid = shape.value(P).reshape(n, n, n)
    best = None
    for r in range(1, 17):
        G1, G2, G3, r1, r2 = _tt_decompose(grid, rank=r)
        ncoef = G1.size + G2.size + G3.size
        bytes_ = HEADER_SMALL + 2 + ncoef * 2
        if bytes_ <= budget and (best is None or r > best[0]):
            best = (r, G1, G2, G3, bytes_, ncoef)
    if best is None:
        r = 1
        G1, G2, G3, r1, r2 = _tt_decompose(grid, rank=r)
        ncoef = G1.size + G2.size + G3.size
        best = (r, G1, G2, G3, HEADER_SMALL + 2 + ncoef * 2, ncoef)
    r, G1, G2, G3, bytes_, ncoef = best
    model = TTModel(G1, G2, G3, n, ga.MODEL_HALF, bytes_)
    return {"name": "F_tensor_train", "model": model, "model_type": "function",
            "bytes": bytes_, "counts": {"coefficients": ncoef, "nonzero": ncoef, "rank": r},
            "build_stats": {"build_sec": time.perf_counter() - t0, "rank": r, "grid": n},
            "analytic_gradient": False}


def fit_method_tree(shape, data, method_name: str, cfg: TreeConfig,
                    base_primitives: Optional[List[dict]] = None,
                    base_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    tree, stats = build_adaptive_tree(shape, data, cfg, base_primitives=base_primitives, model_name=method_name)
    if base_info is not None:
        stats["structural_base"] = {k: v for k, v in base_info.items() if k != "primitives"}
        stats["structural_parts"] = base_info.get("parts", 0)
    res = _model_from_tree(tree, method_name, stats)
    if base_info is not None:
        res["structural_base"] = {k: v for k, v in base_info.items() if k != "primitives"}
    return res


def method_configs() -> Dict[str, TreeConfig]:
    """Canonical configurations for methods C, G--M (methods A/B/D/E/F built separately)."""
    return {
        "C_parent_predicted": TreeConfig(partition="octree", predictive=True, prediction_mode="value",
                                          fixed_basis="quadratic", quant="fp16", budget_bytes=DEFAULT_BUDGET),
        "G_xdf_multilevel": TreeConfig(partition="octree", predictive=True, prediction_mode="full",
                                        fixed_basis="quadratic", quant="adaptive", sparse_select=True,
                                        budget_bytes=DEFAULT_BUDGET),
        "H_structural_plus_residuals": TreeConfig(partition="octree", predictive=False,
                                                   fixed_basis="quadratic", quant="fp16",
                                                   budget_bytes=DEFAULT_BUDGET),
        "I_spatial_poly_hierarchy": TreeConfig(partition="octree", predictive=False,
                                                fixed_basis="quadratic", quant="fp16",
                                                budget_bytes=DEFAULT_BUDGET),
        "J_multires_hermite": TreeConfig(partition="octree", predictive=False,
                                          fixed_basis="hermite", quant="fp16",
                                          budget_bytes=DEFAULT_BUDGET),
        "K_spectral_multires": TreeConfig(partition="octree", predictive=False,
                                           fixed_basis="chebyshev", quant="fp16", sparse_rel=0.04,
                                           budget_bytes=DEFAULT_BUDGET),
        "L_anisotropic_multires": TreeConfig(partition="kd", predictive=False,
                                              fixed_basis="quadratic", quant="fp16",
                                              budget_bytes=DEFAULT_BUDGET),
        "M_complete_adaptive": TreeConfig(partition="kd", predictive=False,
                                           basis_mode="adaptive",
                                           basis_pool=("linear", "quadratic", "hermite", "chebyshev"),
                                           root_basis="quadratic",
                                           quant="adaptive", sparse_select=True,
                                           basis_byte_penalty=2e-4,
                                           dictionary=True, cert_aware=True, cert_tolerance=2e-4,
                                           budget_bytes=DEFAULT_BUDGET),
    }


def ablation_configs() -> Dict[str, TreeConfig]:
    """Controlled ablations 1--9 around the complete representation (10=complete M)."""
    base = method_configs()["M_complete_adaptive"]
    def clone(**kw):
        c = copy.deepcopy(base)
        for k, v in kw.items():
            setattr(c, k, v)
        return c
    # Ablation 1/2/3 are represented by global base / base+medium / base+fine built in benchmark.
    return {
        "4_cross_scale_prediction_off": clone(predictive=False),
        "5_adaptive_basis_off": clone(basis_mode="fixed", fixed_basis="quadratic"),
        "6_anisotropic_off": clone(partition="octree"),
        "7_dictionary_off": clone(dictionary=False),
        "9_certification_aware_off": clone(cert_aware=False),
    }


def fit_complete_config(shape, data, cfg: TreeConfig, base_primitives, base_info,
                        name: str = "M_complete_adaptive") -> Dict[str, Any]:
    return fit_method_tree(shape, data, name, cfg, base_primitives=base_primitives, base_info=base_info)


def _tree_candidate(shape, data, label: str, cfg: TreeConfig,
                    base_prims: Optional[List[dict]], base_info: Optional[dict]) -> Dict[str, Any]:
    res = fit_method_tree(shape, data, label, cfg, base_primitives=base_prims, base_info=base_info)
    res["candidate_label"] = label
    res["used_base"] = bool(base_prims)
    res["val_rmse"] = float(np.sqrt(np.mean((res["model"].eval(data["field_val_P"]) - data["field_val_V"]) ** 2)))
    res["val_surface_rmse"] = float(np.sqrt(np.mean(res["model"].eval(data["surface_val"]) ** 2)))
    return res


def fit_complete_portfolio(shape, data, base_info: Optional[Dict[str, Any]],
                           budget: int = DEFAULT_BUDGET) -> Dict[str, Any]:
    """Deterministic bounded adaptive representation selection for complete M.

    Candidate configurations share data splits, test protocol and byte budget;
    selection uses validation field error with a tiny byte tie-break.  This
    implements the representation-selection system of §12 without unbounded
    search: 4 candidates covering anisotropic vs octree partitions, recursive
    cross-scale prediction on/off and structural-base inheritance on/off.
    """
    t0 = time.perf_counter()
    base_prims = list(base_info["primitives"]) if base_info and base_info.get("primitives") else []
    pool = ("linear", "quadratic", "hermite", "chebyshev")
    common = dict(basis_mode="adaptive", basis_pool=pool, quant="adaptive", sparse_select=True,
                  basis_byte_penalty=2e-4, dictionary=True, dictionary_tol=0.12,
                  dictionary_max_entries=8, cert_aware=True, cert_tolerance=2e-4,
                  budget_bytes=budget)
    candidates = []
    # kd non-predictive, base inherited and independent
    c_kd_np = TreeConfig(partition="kd", predictive=False, **common)
    if base_prims:
        candidates.append(("kd_nonpred_base", c_kd_np, base_prims))
    candidates.append(("kd_nonpred_nobase", c_kd_np, []))
    # kd predictive (recursive cross-scale parent prediction)
    c_kd_p = TreeConfig(partition="kd", predictive=True, prediction_mode="full", **common)
    if base_prims:
        candidates.append(("kd_pred_base", c_kd_p, base_prims))
    else:
        candidates.append(("kd_pred_nobase", c_kd_p, []))
    # octree non-predictive (isotropic control inside the selection system)
    c_oct = TreeConfig(partition="octree", predictive=False, **common)
    if base_prims:
        candidates.append(("octree_nonpred_base", c_oct, base_prims))
    else:
        candidates.append(("octree_nonpred_nobase", c_oct, []))
    best = None
    summary = []
    for label, cfg, prims in candidates:
        info = base_info if prims else None
        res = _tree_candidate(shape, data, label, cfg, prims, info)
        obj = res["val_rmse"] + 5e-6 * res["bytes"]
        summary.append({
            "label": label,
            "bytes": res["bytes"],
            "val_rmse": res["val_rmse"],
            "val_surface_rmse": res["val_surface_rmse"],
            "objective": obj,
            "used_base": bool(prims),
            "leaves": res["counts"].get("leaves", 0),
            "basis_usage": res["build_stats"].get("basis_usage", {}),
            "dictionary": res["build_stats"].get("dictionary", {}),
        })
        if best is None or obj < best[0]:
            best = (obj, res, label, cfg, prims)
    obj, res, label, cfg, prims = best
    res["name"] = "M_complete_adaptive"
    res["selected_candidate"] = label
    res["portfolio_candidates"] = summary
    res["portfolio_selection_sec"] = time.perf_counter() - t0
    res["used_base"] = bool(prims)
    if base_info is not None:
        res["structural_base"] = {k: v for k, v in base_info.items() if k != "primitives"}
    res["selected_config"] = {
        "partition": cfg.partition, "predictive": cfg.predictive,
        "basis_mode": cfg.basis_mode, "basis_pool": list(cfg.basis_pool),
        "quant": cfg.quant, "sparse_select": cfg.sparse_select,
        "dictionary": cfg.dictionary, "cert_aware": cfg.cert_aware,
        "budget_bytes": cfg.budget_bytes,
    }
    return res


def fit_ablation_family(shape, data, base_info: Optional[Dict[str, Any]], use_base: bool,
                        budget: int = DEFAULT_BUDGET) -> Dict[str, Any]:
    """Controlled ablations around the canonical complete representation."""
    base_prims = list(base_info["primitives"]) if (use_base and base_info and base_info.get("primitives")) else []
    pool = ("linear", "quadratic", "hermite", "chebyshev")
    canonical = TreeConfig(partition="kd", predictive=False, basis_mode="adaptive", basis_pool=pool,
                           quant="adaptive", sparse_select=True, basis_byte_penalty=2e-4,
                           dictionary=True, dictionary_tol=0.12, dictionary_max_entries=8,
                           cert_aware=True, cert_tolerance=2e-4, budget_bytes=budget)
    out = {}
    # 2 structural base + medium components only
    if base_prims:
        bp = BasePrimitiveModel(base_prims, HEADER_SMALL + len(ac.pack_base_primitives(base_prims)))
        r = {"name": "2_base_plus_medium", "model": bp, "model_type": "function",
             "bytes": bp.bytes, "counts": {"coefficients": bp.coeff_count, "nonzero": bp.nonzero_count},
             "build_stats": {"parts": len(base_prims)}}
        out["2_base_plus_medium"] = r
    # 3 base + fine residuals (H octree quadratic relative base, structural base only if used)
    hcfg = method_configs()["H_structural_plus_residuals"]
    hcfg = copy.deepcopy(hcfg); hcfg.budget_bytes = budget
    out["3_base_plus_fine_residuals"] = fit_method_tree(shape, data, "3_base_plus_fine_residuals",
                                                         hcfg, base_primitives=base_prims,
                                                         base_info=base_info if base_prims else None)
    # 4..9 toggles around canonical
    configs = {
        "4_cross_scale_prediction": None,  # handled separately predictive on
        "5_adaptive_basis_off": copy.deepcopy(canonical),
        "6_anisotropic_off": copy.deepcopy(canonical),
        "7_dictionary_off": copy.deepcopy(canonical),
        "9_certification_aware_off": copy.deepcopy(canonical),
    }
    configs["5_adaptive_basis_off"].basis_mode = "fixed"
    configs["5_adaptive_basis_off"].fixed_basis = "quadratic"
    configs["6_anisotropic_off"].partition = "octree"
    configs["7_dictionary_off"].dictionary = False
    configs["9_certification_aware_off"].cert_aware = False
    for key, cfg in configs.items():
        if key == "4_cross_scale_prediction":
            c4 = copy.deepcopy(canonical)
            c4.predictive = True
            c4.prediction_mode = "full"
            out[key] = fit_method_tree(shape, data, key, c4, base_primitives=base_prims,
                                       base_info=base_info if base_prims else None)
        else:
            out[key] = fit_method_tree(shape, data, key, cfg, base_primitives=base_prims,
                                       base_info=base_info if base_prims else None)
    return out


if __name__ == "__main__":
    import time
    t = time.perf_counter()
    shapes = {s.name: s for s in ga.build_dataset(True, True)}
    sh = shapes["aircraft_high"]
    d = ga.make_splits(sh)
    base = discover_structural_primitives(sh, d, max_parts=6)
    print("structural base", base["parts"], base["train_rmse"], base["val_rmse"], base["bytes"], round(base["discovery_sec"], 2))
    print("elapsed", time.perf_counter() - t)
