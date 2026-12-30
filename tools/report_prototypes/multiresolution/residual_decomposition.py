#!/usr/bin/env python3
"""High-frequency local residual representation benchmark.

Fits a common set of local representations on identical 2x2x2 coarse cells
over high-frequency shapes and measures held-out field/surface errors,
normal error, storage bytes and CPU evaluation cost.  Representations cover
sparse polynomial residuals, Hermite value+gradient fits, Chebyshev and
Bernstein polynomials, compact Wendland RBFs, sparse Haar wavelets, local TT
tensors, a shared patch dictionary and finer adaptive cells.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np

import geometry_analysis as ga
import multiscale_basis as mb
import field_primitives as fp

N_CELL_AXIS = 2


def _cell_bounds(shape_half: float = ga.MODEL_HALF):
    edges = np.linspace(-shape_half, shape_half, N_CELL_AXIS + 1)
    cells = []
    for ix in range(N_CELL_AXIS):
        for iy in range(N_CELL_AXIS):
            for iz in range(N_CELL_AXIS):
                c = np.array([(edges[ix] + edges[ix + 1]) * 0.5,
                              (edges[iy] + edges[iy + 1]) * 0.5,
                              (edges[iz] + edges[iz + 1]) * 0.5])
                h = np.array([(edges[ix + 1] - edges[ix]) * 0.5,
                              (edges[iy + 1] - edges[iy]) * 0.5,
                              (edges[iz + 1] - edges[iz]) * 0.5])
                cells.append((c, h))
    return cells


def _cell_index(P: np.ndarray):
    # map points to cell ids in lexicographic (x,y,z) order matching _cell_bounds
    bins = np.floor((P + ga.MODEL_HALF) / (2 * ga.MODEL_HALF) * N_CELL_AXIS).astype(int)
    bins = np.clip(bins, 0, N_CELL_AXIS - 1)
    return (bins[:, 0] * N_CELL_AXIS * N_CELL_AXIS + bins[:, 1] * N_CELL_AXIS + bins[:, 2]).astype(int)


def _haar_matrix(n: int = 4) -> np.ndarray:
    # unnormalised orthonormal Haar matrix, rows = basis functions
    H = np.zeros((n, n))
    H[0, :] = 1.0 / math.sqrt(n)
    if n == 4:
        H[1, :] = np.array([1, 1, -1, -1]) / 2.0
        H[2, :] = np.array([1, -1, 0, 0]) / math.sqrt(2.0)
        H[3, :] = np.array([0, 0, 1, -1]) / math.sqrt(2.0)
    else:
        raise ValueError("Haar matrix implemented for n=4")
    return H


def _haar3d_values_to_coeffs(grid: np.ndarray, H: np.ndarray) -> np.ndarray:
    # coeffs[a,b,c] = sum_ijk H[a,i] H[b,j] H[c,k] grid[i,j,k]
    tmp = np.einsum("ai,bj,ck,ijk->abc", H, H, H, grid)
    return tmp


def _haar3d_coeffs_to_values(coeffs: np.ndarray, H: np.ndarray) -> np.ndarray:
    return np.einsum("ai,bj,ck,abc->ijk", H, H, H, coeffs)


def _trilinear_from_grid(grid: np.ndarray, U: np.ndarray) -> np.ndarray:
    # grid 4^3 nodes over [-1,1], U (N,3)
    n = grid.shape[0]
    g = (U + 1.0) * 0.5 * (n - 1)
    g = np.clip(g, 0.0, n - 1.000001)
    i0 = np.floor(g).astype(int)
    f = g - i0
    out = np.zeros(len(U))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ix = np.clip(i0[:, 0] + dx, 0, n - 1)
                iy = np.clip(i0[:, 1] + dy, 0, n - 1)
                iz = np.clip(i0[:, 2] + dz, 0, n - 1)
                w = ((f[:, 0] if dx else 1.0 - f[:, 0]) *
                     (f[:, 1] if dy else 1.0 - f[:, 1]) *
                     (f[:, 2] if dz else 1.0 - f[:, 2]))
                out += w * grid[ix, iy, iz]
    return out


def _tt_decompose(grid: np.ndarray, rank: int = 2):
    n = grid.shape[0]
    M = grid.reshape(n, n * n)
    U1, S1, Vt1 = np.linalg.svd(M, full_matrices=False)
    r1 = min(rank, len(S1))
    G1 = U1[:, :r1] * S1[None, :r1]
    rest = Vt1[:r1, :].reshape(r1 * n, n)
    U2, S2, Vt2 = np.linalg.svd(rest, full_matrices=False)
    r2 = min(rank, len(S2))
    G2 = U2[:, :r2].reshape(r1, n, r2) * S2[None, None, :r2]
    G3 = Vt2[:r2, :]
    return G1, G2, G3, r1, r2


def _tt_eval(G1, G2, G3, U: np.ndarray) -> np.ndarray:
    n = G1.shape[0]
    g = np.clip((U + 1.0) * 0.5 * (n - 1), 0.0, n - 1.000001)
    i0 = np.floor(g).astype(int)
    fr = g - i0
    out = np.zeros(len(U))
    for di in (0, 1):
        wx = np.where(di == 1, fr[:, 0], 1.0 - fr[:, 0])
        ix = np.clip(i0[:, 0] + di, 0, n - 1)
        g1 = G1[ix]  # N x r1
        for dj in (0, 1):
            wy = np.where(dj == 1, fr[:, 1], 1.0 - fr[:, 1])
            iy = np.clip(i0[:, 1] + dj, 0, n - 1)
            g2 = np.transpose(G2[:, iy, :], (1, 0, 2))  # N x r1 x r2
            for dk in (0, 1):
                wz = np.where(dk == 1, fr[:, 2], 1.0 - fr[:, 2])
                iz = np.clip(i0[:, 2] + dk, 0, n - 1)
                g3 = G3[:, iz].T  # N x r2
                v = np.einsum("na,nab,nb->n", g1, g2, g3)
                out += wx * wy * wz * v
    return out


class LocalBasisModel:
    def __init__(self, kind: str, cells: List[tuple], payload: Any, bytes_: int,
                 coeff_count: int, nonzero_count: int):
        self.kind = kind
        self.cells = cells
        self.payload = payload
        self.bytes = int(bytes_)
        self.coeff_count = int(coeff_count)
        self.nonzero_count = int(nonzero_count)

    def eval(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        ids = _cell_index(P)
        out = np.zeros(len(P))
        for ci in np.unique(ids):
            mask = ids == ci
            c, h = self.cells[int(ci)]
            U = (P[mask] - c[None, :]) / h[None, :]
            if self.kind in ("poly_quadratic", "sparse_poly_cubic", "hermite_cubic",
                             "chebyshev_cubic", "bernstein_deg2", "wendland_27"):
                basis = {"poly_quadratic": "quadratic", "sparse_poly_cubic": "cubic",
                         "hermite_cubic": "hermite", "chebyshev_cubic": "chebyshev",
                         "bernstein_deg2": "bernstein", "wendland_27": "wendland"}[self.kind]
                out[mask] = mb.eval_basis(basis, U, self.payload[int(ci)][0])
            elif self.kind == "sparse_haar_wavelet":
                grid = self.payload[int(ci)][0]
                out[mask] = _trilinear_from_grid(grid, U)
            elif self.kind == "local_tensor_tt":
                G1, G2, G3 = self.payload[int(ci)]
                out[mask] = _tt_eval(G1, G2, G3, U)
            elif self.kind == "shared_patch_dictionary":
                grid, offset = self.payload[int(ci)]
                out[mask] = _trilinear_from_grid(grid, U) + offset
            elif self.kind == "adaptive_fine_cells":
                sub, off = self.payload[int(ci)]
                bins = np.floor((U + 1.0) * 0.5 * 2).astype(int)
                bins = np.clip(bins, 0, 1)
                sid = bins[:, 0] * 4 + bins[:, 1] * 2 + bins[:, 2]
                vals = np.zeros(np.sum(mask))
                for s in np.unique(sid):
                    mm = sid == s
                    us = U[mm] * 2.0 - (np.array([(s >> 2) & 1, (s >> 1) & 1, s & 1], dtype=np.float64) * 2.0 - 1.0)
                    vals[mm] = mb.eval_basis("quadratic", us, sub[int(s)])
                out[mask] = vals
            else:
                raise ValueError(self.kind)
        return out


def fit_haar_model(data, cells, keep: int = 20):
    shape = data["shape"]
    H = _haar_matrix(4)
    payload = []
    coeff_total = 0; nonzero_total = 0; bytes_total = 32 + len(cells) * 8
    for c, h in cells:
        xs = np.linspace(-1, 1, 4)
        X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
        U = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
        P = c[None, :] + U * h[None, :]
        g = shape.value(P).reshape(4, 4, 4)
        coeffs = _haar3d_values_to_coeffs(g, H).ravel()
        idx = np.argsort(np.abs(coeffs))[::-1][:keep]
        sparse = np.zeros_like(coeffs)
        sparse[idx] = coeffs[idx]
        grid = _haar3d_coeffs_to_values(sparse.reshape(4, 4, 4), H)
        payload.append((grid,))
        coeff_total += len(coeffs)
        nonzero_total += keep
        bytes_total += keep * 3  # 1B index + 2B fp16 value
    return LocalBasisModel("sparse_haar_wavelet", cells, payload, bytes_total, coeff_total, nonzero_total)


def fit_tt_model(data, cells, rank: int = 2):
    shape = data["shape"]
    payload = []
    coeff_total = 0; nonzero_total = 0; bytes_total = 32 + len(cells) * 8
    for c, h in cells:
        xs = np.linspace(-1, 1, 4)
        X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
        U = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
        P = c[None, :] + U * h[None, :]
        g = shape.value(P).reshape(4, 4, 4)
        G1, G2, G3, r1, r2 = _tt_decompose(g, rank=rank)
        payload.append((G1.astype(np.float64), G2.astype(np.float64), G3.astype(np.float64)))
        ncoef = G1.size + G2.size + G3.size
        coeff_total += ncoef
        nonzero_total += ncoef
        bytes_total += ncoef * 2
    return LocalBasisModel("local_tensor_tt", cells, payload, bytes_total, coeff_total, nonzero_total)


def fit_dictionary_model(data, cells):
    shape = data["shape"]
    # sample each cell at 3^3; cluster patches (mean-centered) into 3 symbols
    patches = []
    grids = []
    for c, h in cells:
        xs = np.linspace(-1, 1, 4)
        X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
        U = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
        P = c[None, :] + U * h[None, :]
        g = shape.value(P).reshape(4, 4, 4)
        grids.append(g)
        patches.append(g.ravel() - g.mean())
    patches = np.asarray(patches)
    # deterministic k-means with K=3
    K = 3
    centers = patches[np.linspace(0, len(patches) - 1, K).round().astype(int)].copy()
    for _ in range(12):
        dist = np.sum((patches[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        assign = np.argmin(dist, axis=1)
        for k in range(K):
            m = assign == k
            if np.any(m):
                centers[k] = patches[m].mean(axis=0)
    payload = []
    bytes_total = 32 + K * (64 * 2 + 8) + len(cells) * 6
    for ci, g in enumerate(grids):
        k = int(assign[ci])
        tmpl = centers[k].reshape(4, 4, 4)
        mean = float(g.mean())
        payload.append((tmpl, mean))
    return LocalBasisModel("shared_patch_dictionary", cells, payload, bytes_total,
                           len(cells) * 64, len(cells) * 64)


def fit_adaptive_fine_cells(data, cells):
    shape = data["shape"]
    payload = []
    bytes_total = 32
    coeff_total = 0; nonzero_total = 0
    for c, h in cells:
        subs = []
        for s in range(8):
            off = np.array([(s >> 2) & 1, (s >> 1) & 1, s & 1], dtype=np.float64) * 2.0 - 1.0
            cc = c + off * 0.5 * h
            hh = 0.5 * h
            Ptr = data["field_train_P"]
            mask = np.all((Ptr >= cc - hh) & (Ptr <= cc + hh), axis=1)
            if np.sum(mask) >= 12:
                U = (Ptr[mask] - cc[None, :]) / hh[None, :]
                coef = mb.fit_basis("quadratic", U, data["field_train_V"][mask], ridge=1e-5)
            else:
                xs = np.linspace(-0.7, 0.7, 3)
                X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
                U = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
                Ploc = cc[None, :] + U * hh[None, :]
                coef = mb.fit_basis("quadratic", U, shape.value(Ploc), ridge=1e-5)
            subs.append(mb.quantize_fp16(coef))
            coeff_total += 10; nonzero_total += int(np.count_nonzero(coef))
        payload.append((subs, 0.0))
        bytes_total += 8 + 8 * 20
    return LocalBasisModel("adaptive_fine_cells", cells, payload, bytes_total, coeff_total, nonzero_total)


def fit_local_basis(data, cells, kind: str):
    shape = data["shape"]
    basis = {"poly_quadratic": "quadratic", "sparse_poly_cubic": "cubic",
             "hermite_cubic": "hermite", "chebyshev_cubic": "chebyshev",
             "bernstein_deg2": "bernstein", "wendland_27": "wendland"}[kind]
    Ptr = data["field_train_P"]; ytr = data["field_train_V"]
    Gtr = None
    if kind == "hermite_cubic":
        Gtr = ga.surface_normals_fd(shape, Ptr)  # unit normals; use magnitude 1 gradients
        # use actual finite-difference gradient not normalised
        Gtr = fp.fd_gradient(shape.value, Ptr, eps=1e-5)
    payload = []
    bytes_total = 32
    coeff_total = 0; nonzero_total = 0
    for c, h in cells:
        mask = np.all((Ptr >= c - h) & (Ptr <= c + h), axis=1)
        if np.sum(mask) < mb.basis_dim(basis) // 2 + 2:
            # fallback sample local probe lattice
            xs = np.linspace(-0.8, 0.8, 3)
            X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
            Uloc = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
            Ploc = c[None, :] + Uloc * h[None, :]
            yloc = shape.value(Ploc)
            coef = mb.fit_basis(basis, Uloc, yloc, ridge=1e-6,
                                G=(fp.fd_gradient(shape.value, Ploc, 1e-5) * h[None, :] if kind == "hermite_cubic" else None),
                                grad_weight=0.15)
        else:
            U = (Ptr[mask] - c[None, :]) / h[None, :]
            G = (Gtr[mask] * h[None, :]) if kind == "hermite_cubic" else None
            coef = mb.fit_basis(basis, U, ytr[mask], ridge=1e-6, G=G, grad_weight=0.15)
        if kind == "sparse_poly_cubic":
            keep = 10
            idx = np.argsort(np.abs(coef))[::-1][:keep]
            sparse = np.zeros_like(coef); sparse[idx] = coef[idx]
            coef = sparse
            nz = keep
            bytes_cell = 8 + keep * 2 + 4
        else:
            nz = int(np.count_nonzero(coef))
            bytes_cell = 8 + len(coef) * 2
        coef = mb.quantize_fp16(coef)
        payload.append((coef,))
        coeff_total += len(coef)
        nonzero_total += nz
        bytes_total += bytes_cell
    return LocalBasisModel(kind, cells, payload, bytes_total, coeff_total, nonzero_total)


def benchmark_basis(data: Dict[str, Any], n_surface_eval: int = 96) -> Dict[str, Any]:
    cells = _cell_bounds()
    Ptest = data["field_test_P"]; Vtest = data["field_test_V"]
    Stest = data["surface_test"][:n_surface_eval]
    SN = data["normals_test"][:n_surface_eval]
    models = {
        "poly_quadratic": fit_local_basis(data, cells, "poly_quadratic"),
        "sparse_poly_cubic": fit_local_basis(data, cells, "sparse_poly_cubic"),
        "hermite_cubic": fit_local_basis(data, cells, "hermite_cubic"),
        "chebyshev_cubic": fit_local_basis(data, cells, "chebyshev_cubic"),
        "bernstein_deg2": fit_local_basis(data, cells, "bernstein_deg2"),
        "wendland_27": fit_local_basis(data, cells, "wendland_27"),
        "sparse_haar_wavelet": fit_haar_model(data, cells, keep=20),
        "local_tensor_tt": fit_tt_model(data, cells, rank=2),
        "shared_patch_dictionary": fit_dictionary_model(data, cells),
        "adaptive_fine_cells": fit_adaptive_fine_cells(data, cells),
    }
    out = {"n_cells": len(cells), "kept_coarse_cells": "2x2x2 uniform partition over [-0.68,0.68]^3",
           "representations": {}}
    shape = data["shape"]
    for name, m in models.items():
        t0 = time.perf_counter()
        pred = m.eval(Ptest)
        eval_s = time.perf_counter() - t0
        err = pred - Vtest
        spred = m.eval(Stest)
        # normals by central differences on the model (uniform protocol)
        eps = 2e-3
        g = np.zeros((len(Stest), 3))
        for j in range(3):
            d = np.zeros(3); d[j] = eps
            g[:, j] = (m.eval(Stest + d[None, :]) - m.eval(Stest - d[None, :])) / (2 * eps)
        gn = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
        cos = np.clip(np.sum(gn * SN, axis=1), -1.0, 1.0)
        nerr = np.degrees(np.arccos(cos))
        out["representations"][name] = {
            "field_rmse": float(np.sqrt(np.mean(err ** 2))),
            "field_max": float(np.max(np.abs(err))),
            "surface_rmse": float(np.sqrt(np.mean(spred ** 2))),
            "surface_max": float(np.max(np.abs(spred))),
            "normal_mean_deg": float(np.mean(nerr)),
            "normal_max_deg": float(np.max(nerr)),
            "bytes": int(m.bytes),
            "coefficients": int(m.coeff_count),
            "nonzero_coefficients": int(m.nonzero_count),
            "eval_us_per_point": float(eval_s * 1e6 / len(Ptest)),
        }
    return out


if __name__ == "__main__":
    shapes = {s.name: s for s in ga.build_dataset(True, True)}
    for nm in ["curved_ripple", "aircraft_high"]:
        t = time.perf_counter()
        d = ga.make_splits(shapes[nm])
        r = benchmark_basis(d)
        print(nm, "elapsed", time.perf_counter() - t)
        for k, v in r["representations"].items():
            print(f"  {k:26s} field={v['field_rmse']:.4f} surf={v['surface_rmse']:.4f} bytes={v['bytes']} eval_us={v['eval_us_per_point']:.2f}")
