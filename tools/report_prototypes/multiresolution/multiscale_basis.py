#!/usr/bin/env python3
"""Local and global basis families with analytic gradients and fitting.

Supports quadratic monomials, cubic monomials / Hermite cubic fits,
Chebyshev (total degree <=3), Bernstein (degree 2 tensor), compact Wendland RBF
and shared-block evaluation used by the multi-resolution methods and the
high-frequency residual benchmark.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

LINEAR_TERMS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
QUAD_TERMS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
              (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
CUBIC_EXPONENTS = sorted(
    [(a, b, c) for a in range(4) for b in range(4) for c in range(4) if a + b + c <= 3],
    key=lambda e: (sum(e), -e[0], -e[1], -e[2]),
)
CHEB_INDICES = CUBIC_EXPONENTS

WENDLAND_CENTERS = np.array(
    [(0.75 * i, 0.75 * j, 0.75 * k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=np.float64,
)
WENDLAND_SUPPORT = 1.15


def _pow_nonzero(x: np.ndarray, p: int) -> np.ndarray:
    if p == 0:
        return np.ones_like(x)
    return np.power(x, p)


def monomial_features(U: np.ndarray, exponents: Sequence[Tuple[int, int, int]]) -> np.ndarray:
    U = np.asarray(U, dtype=np.float64).reshape(-1, 3)
    u, v, w = U[:, 0], U[:, 1], U[:, 2]
    out = np.empty((len(U), len(exponents)), dtype=np.float64)
    for j, (a, b, c) in enumerate(exponents):
        out[:, j] = _pow_nonzero(u, a) * _pow_nonzero(v, b) * _pow_nonzero(w, c)
    return out


def monomial_grad(U: np.ndarray, exponents: Sequence[Tuple[int, int, int]]) -> np.ndarray:
    U = np.asarray(U, dtype=np.float64).reshape(-1, 3)
    u, v, w = U[:, 0], U[:, 1], U[:, 2]
    g = np.zeros((len(U), 3, len(exponents)), dtype=np.float64)
    for j, (a, b, c) in enumerate(exponents):
        if a > 0:
            g[:, 0, j] = a * _pow_nonzero(u, a - 1) * _pow_nonzero(v, b) * _pow_nonzero(w, c)
        if b > 0:
            g[:, 1, j] = _pow_nonzero(u, a) * b * _pow_nonzero(v, b - 1) * _pow_nonzero(w, c)
        if c > 0:
            g[:, 2, j] = _pow_nonzero(u, a) * _pow_nonzero(v, b) * c * _pow_nonzero(w, c - 1)
    return g


def quadratic_features(U):
    return monomial_features(U, QUAD_TERMS)


def quadratic_grad(U):
    return monomial_grad(U, QUAD_TERMS)


def cubic_features(U):
    return monomial_features(U, CUBIC_EXPONENTS)


def cubic_grad(U):
    return monomial_grad(U, CUBIC_EXPONENTS)


def _cheb_t(x: np.ndarray, order: int):
    if order == 0:
        return np.ones_like(x), np.zeros_like(x)
    if order == 1:
        return x, np.ones_like(x)
    if order == 2:
        return 2.0 * x * x - 1.0, 4.0 * x
    if order == 3:
        return 4.0 * x ** 3 - 3.0 * x, 12.0 * x * x - 3.0
    raise ValueError("Chebyshev order must be <= 3")


def chebyshev_features(U):
    U = np.asarray(U, dtype=np.float64).reshape(-1, 3)
    Ts = [[_cheb_t(U[:, ax], o)[0] for o in range(4)] for ax in range(3)]
    out = np.empty((len(U), len(CHEB_INDICES)), dtype=np.float64)
    for j, (a, b, c) in enumerate(CHEB_INDICES):
        out[:, j] = Ts[0][a] * Ts[1][b] * Ts[2][c]
    return out


def chebyshev_grad(U):
    U = np.asarray(U, dtype=np.float64).reshape(-1, 3)
    T = []
    dT = []
    for ax in range(3):
        tv = [_cheb_t(U[:, ax], o)[0] for o in range(4)]
        dv = [_cheb_t(U[:, ax], o)[1] for o in range(4)]
        T.append(tv); dT.append(dv)
    out = np.zeros((len(U), 3, len(CHEB_INDICES)), dtype=np.float64)
    for j, (a, b, c) in enumerate(CHEB_INDICES):
        out[:, 0, j] = dT[0][a] * T[1][b] * T[2][c]
        out[:, 1, j] = T[0][a] * dT[1][b] * T[2][c]
        out[:, 2, j] = T[0][a] * T[1][b] * dT[2][c]
    return out


def _bernstein_1d(x: np.ndarray, degree: int):
    """Basis and derivative on x in [-1,1] mapped to [0,1]."""
    t = np.clip(0.5 * (x + 1.0), 0.0, 1.0)
    d = degree
    vals = []
    ders = []
    for i in range(d + 1):
        b = math.comb(d, i) * (t ** i) * ((1.0 - t) ** (d - i))
        vals.append(b)
        if i == 0:
            db = -d * ((1.0 - t) ** (d - 1)) if d >= 1 else np.zeros_like(t)
        elif i == d:
            db = d * (t ** (d - 1)) if d >= 1 else np.zeros_like(t)
        else:
            db = math.comb(d, i) * (
                i * (t ** (i - 1)) * ((1.0 - t) ** (d - i))
                - (d - i) * (t ** i) * ((1.0 - t) ** (d - i - 1))
            )
        ders.append(0.5 * db)  # derivative wrt u where t=(u+1)/2
    return vals, ders


def bernstein_features(U, degree: int = 2):
    U = np.asarray(U, dtype=np.float64).reshape(-1, 3)
    Bs = [_bernstein_1d(U[:, ax], degree)[0] for ax in range(3)]
    out = []
    for i in range(degree + 1):
        for j in range(degree + 1):
            for k in range(degree + 1):
                out.append(Bs[0][i] * Bs[1][j] * Bs[2][k])
    return np.stack(out, axis=1)


def bernstein_grad(U, degree: int = 2):
    U = np.asarray(U, dtype=np.float64).reshape(-1, 3)
    Bs = []
    dBs = []
    for ax in range(3):
        v, dv = _bernstein_1d(U[:, ax], degree)
        Bs.append(v); dBs.append(dv)
    out = []
    for i in range(degree + 1):
        for j in range(degree + 1):
            for k in range(degree + 1):
                out.append((dBs[0][i] * Bs[1][j] * Bs[2][k],
                            Bs[0][i] * dBs[1][j] * Bs[2][k],
                            Bs[0][i] * Bs[1][j] * dBs[2][k]))
    arr = np.asarray(out)  # (n_terms, 3, N)
    return np.transpose(arr, (2, 1, 0))


def _wendland_phi(r):
    s = np.maximum(1.0 - r, 0.0)
    return (s ** 4) * (4.0 * r + 1.0)


def wendland_features(U):
    U = np.asarray(U, dtype=np.float64).reshape(-1, 3)
    d = U[:, None, :] - WENDLAND_CENTERS[None, :, :]
    r = np.linalg.norm(d, axis=2) / WENDLAND_SUPPORT
    return _wendland_phi(r)


def wendland_grad(U):
    U = np.asarray(U, dtype=np.float64).reshape(-1, 3)
    diff = U[:, None, :] - WENDLAND_CENTERS[None, :, :]
    rn = np.linalg.norm(diff, axis=2)
    r = rn / WENDLAND_SUPPORT
    inside = r < 1.0
    s = np.maximum(1.0 - r, 0.0)
    # d/dr [(1-r)^4(4r+1)] = (1-r)^3 * (-4(4r+1) + 4(1-r)) = -20 r (1-r)^3
    dphi_dr = np.where(inside, -20.0 * r * (s ** 3), 0.0)
    dphi = dphi_dr / WENDLAND_SUPPORT
    unit = diff / np.maximum(rn[:, :, None], 1e-12)
    g = unit * dphi[:, :, None]  # N x centers x 3
    return np.transpose(g, (0, 2, 1))


def basis_dim(name: str) -> int:
    if name == "linear":
        return 4
    if name == "quadratic":
        return 10
    if name in ("cubic", "hermite", "chebyshev"):
        return 20
    if name == "bernstein":
        return 27
    if name == "wendland":
        return 27
    if name == "constant":
        return 1
    raise ValueError(f"unknown basis {name!r}")


def basis_features(name: str, U: np.ndarray) -> np.ndarray:
    if name == "constant":
        return np.ones((len(np.asarray(U).reshape(-1, 3)), 1))
    if name == "linear":
        return monomial_features(U, LINEAR_TERMS)
    if name == "quadratic":
        return quadratic_features(U)
    if name in ("cubic", "hermite"):
        return cubic_features(U)
    if name == "chebyshev":
        return chebyshev_features(U)
    if name == "bernstein":
        return bernstein_features(U, 2)
    if name == "wendland":
        return wendland_features(U)
    raise ValueError(f"unknown basis {name!r}")


def basis_grad(name: str, U: np.ndarray) -> np.ndarray:
    if name == "constant":
        return np.zeros((len(np.asarray(U).reshape(-1, 3)), 3, 1))
    if name == "linear":
        return monomial_grad(U, LINEAR_TERMS)
    if name == "quadratic":
        return quadratic_grad(U)
    if name in ("cubic", "hermite"):
        return cubic_grad(U)
    if name == "chebyshev":
        return chebyshev_grad(U)
    if name == "bernstein":
        return bernstein_grad(U, 2)
    if name == "wendland":
        return wendland_grad(U)
    raise ValueError(f"unknown basis {name!r}")


def fit_basis(name: str, U: np.ndarray, y: np.ndarray, ridge: float = 1e-8,
              G: Optional[np.ndarray] = None, grad_weight: float = 0.15) -> np.ndarray:
    """Deterministic ridge-regularised least squares in local normalised coords.

    If G (N,3) is supplied, gradient rows are appended (Hermite fit).
    """
    U = np.asarray(U, dtype=np.float64).reshape(-1, 3)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    A = basis_features(name, U)
    rows = [A]
    rhs = [y]
    if G is not None:
        # G is scalar field gradient wrt x; convert to derivative wrt local
        # normalised coordinates is caller's responsibility (pass G_u).
        Ag = basis_grad(name, U).reshape(-1, A.shape[1])
        rows.append(Ag * grad_weight)
        rhs.append(np.asarray(G, dtype=np.float64).reshape(-1) * grad_weight)
    M = np.concatenate(rows, axis=0)
    b = np.concatenate(rhs, axis=0)
    d = M.shape[1]
    lam = ridge * max(1.0, float(np.mean(np.sum(A * A, axis=0))) if len(A) else 1.0)
    if len(b) < d:
        return np.zeros(d, dtype=np.float64)
    try:
        MtM = M.T @ M + lam * np.eye(d)
        coef = np.linalg.solve(MtM, M.T @ b)
        if not np.all(np.isfinite(coef)):
            raise np.linalg.LinAlgError
    except Exception:
        coef = np.linalg.lstsq(M, b, rcond=None)[0]
    return coef


def eval_basis(name: str, U: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    return basis_features(name, U) @ np.asarray(coeffs, dtype=np.float64)


def eval_basis_grad_u(name: str, U: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    return np.einsum("ijk,k->ij", basis_grad(name, U), np.asarray(coeffs, dtype=np.float64))


def quantize_fp16(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float16).astype(np.float64)


def quantize_int8(x: np.ndarray) -> Tuple[np.ndarray, float]:
    x = np.asarray(x, dtype=np.float64)
    scale = float(np.max(np.abs(x))) if x.size else 0.0
    if scale < 1e-12:
        return np.zeros_like(x), 0.0
    q = np.round(x / scale * 127.0)
    q = np.clip(q, -128, 127)
    return q / 127.0 * scale, scale


def quantize_int16(x: np.ndarray) -> Tuple[np.ndarray, float]:
    x = np.asarray(x, dtype=np.float64)
    scale = float(np.max(np.abs(x))) if x.size else 0.0
    if scale < 1e-12:
        return np.zeros_like(x), 0.0
    q = np.round(x / scale * 32767.0)
    q = np.clip(q, -32768, 32767)
    return q / 32767.0 * scale, scale


def local_to_world(u: np.ndarray, center: np.ndarray, half: np.ndarray) -> np.ndarray:
    return center[None, :] + np.asarray(u).reshape(-1, 3) * half[None, :]


def world_to_local(P: np.ndarray, center: np.ndarray, half: np.ndarray) -> np.ndarray:
    return (np.asarray(P, dtype=np.float64).reshape(-1, 3) - center[None, :]) / half[None, :]


def gradient_world_from_u(g_u: np.ndarray, half: np.ndarray) -> np.ndarray:
    return g_u / half[None, :]


if __name__ == "__main__":
    rng = np.random.default_rng(703)
    U = rng.uniform(-1, 1, size=(20, 3))
    coefs = {n: rng.normal(size=basis_dim(n)) for n in ["quadratic", "cubic", "chebyshev", "bernstein", "wendland"]}
    for n, c in coefs.items():
        f = eval_basis(n, U, c)
        g = eval_basis_grad_u(n, U, c)
        eps = 1e-6
        gd = np.zeros_like(g)
        for ax in range(3):
            d = np.zeros(3); d[ax] = eps
            gd[:, ax] = (eval_basis(n, U + d, c) - eval_basis(n, U - d, c)) / (2 * eps)
        err = np.max(np.abs(g - gd))
        print(n, basis_dim(n), f"grad err {err:.2e}")
