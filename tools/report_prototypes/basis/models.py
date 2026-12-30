#!/usr/bin/env python3
"""Local mathematical SDF models for the Mathematical Basis Benchmark Laboratory.

All models share the same interface:
  * fit(u_samples, values, ...)
  * value(u) / gradient(u) using local normalized coordinates u in [-1,1]^3
  * analytic gradients (validated against finite differences in tests)
  * deterministic exportable parameter arrays + structural metadata
  * analytical operation-count estimates and conservative model bounds

Only NumPy and the Python standard library are used.  This is an offline CPU
research prototype; operation counts are theoretical and timings are CPU only.
"""
from __future__ import annotations

import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from common import U_GRID5, U_AXIS5, encode_quantized

# ---------------------------------------------------------------------------
# Small polynomial/basis utilities (exact float64 transforms)
# ---------------------------------------------------------------------------

def _poly_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = max(len(a), len(b))
    out = np.zeros(n, dtype=np.float64)
    out[:len(a)] += a
    out[:len(b)] += b
    return out


def _poly_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.convolve(a, b).astype(np.float64)


def _poly_t_to_u(poly_t: np.ndarray) -> np.ndarray:
    """Convert polynomial in t to polynomial in u where t=(u+1)/2."""
    out = np.zeros(len(poly_t), dtype=np.float64)
    for k, c in enumerate(poly_t):
        if c == 0.0:
            continue
        # (u+1)^k / 2^k
        for m in range(k + 1):
            out[m] += c * math.comb(k, m) * (0.5 ** k)
    return out


def _power_u_to_bernstein_matrix(p: int) -> np.ndarray:
    """Matrix (p+1, p+1): columns power-u coefficients, rows Bernstein degree p."""
    M = np.zeros((p + 1, p + 1), dtype=np.float64)
    for k in range(p + 1):
        # polynomial u^k expressed in t=(u+1)/2? Actually u=2t-1
        # u^k = sum_{m=0}^k C(k,m) (2t)^m (-1)^(k-m)
        a_t = np.zeros(p + 1, dtype=np.float64)
        for m in range(k + 1):
            a_t[m] = math.comb(k, m) * (2.0 ** m) * ((-1.0) ** (k - m))
        b = np.zeros(p + 1, dtype=np.float64)
        for i in range(p + 1):
            s = 0.0
            for m in range(min(i, p) + 1):
                s += (math.comb(i, m) / math.comb(p, m)) * a_t[m]
            b[i] = s
        M[:, k] = b
    return M


def basis_power_u_1d(kind: str, p: int) -> List[np.ndarray]:
    """Return list of power-in-u coefficient vectors for 1D basis functions.

    Ordering:
      monomial: u^0 ... u^p
      chebyshev: T_0 ... T_p
      legendre: P_0 ... P_p
      bernstein: B_0^p ... B_p^p in t=(u+1)/2
      hermite: [value(-1), value(+1), du(-1), du(+1)]
    """
    if kind == "monomial":
        out = []
        for n in range(p + 1):
            v = np.zeros(p + 1)
            v[n] = 1.0
            out.append(v)
        return out
    if kind in ("chebyshev", "legendre"):
        polys = [np.array([1.0]), np.array([0.0, 1.0])]
        for n in range(1, p):
            if kind == "chebyshev":
                # T_{n+1}=2x T_n - T_{n-1}
                a = np.zeros(len(polys[-1]) + 1)
                a[1:] += 2.0 * polys[-1]
                polys.append(_poly_add(a, -polys[-2]))
            else:
                # (n+1)P_{n+1}=(2n+1)xP_n - n P_{n-1}
                a = np.zeros(len(polys[-1]) + 1)
                a[1:] += ((2 * n + 1) / (n + 1)) * polys[-1]
                b = -(n / (n + 1)) * polys[-2]
                polys.append(_poly_add(a, b))
        out = []
        for n in range(p + 1):
            v = np.zeros(p + 1)
            q = polys[n]
            v[:len(q)] = q[:p + 1]
            out.append(v)
        return out
    if kind == "bernstein":
        out = []
        for i in range(p + 1):
            # B_i^p(t)=C(p,i)t^i(1-t)^(p-i), then t=(u+1)/2
            poly_t = np.array([float(math.comb(p, i))])
            for _ in range(i):
                poly_t = _poly_convolve(poly_t, np.array([0.0, 1.0]))
            for _ in range(p - i):
                poly_t = _poly_convolve(poly_t, np.array([1.0, -1.0]))
            poly_u = _poly_t_to_u(poly_t)
            v = np.zeros(p + 1)
            v[:min(len(poly_u), p + 1)] = poly_u[:p + 1]
            out.append(v)
        return out
    if kind == "hermite":
        # t=(u+1)/2; dt/du=1/2
        # value basis: H00(t), H01(t); derivative wrt u basis: 2 H10(t), 2 H11(t)
        def to_u_t(poly_t):
            return _poly_t_to_u(np.asarray(poly_t, dtype=np.float64))
        v_minus = to_u_t([1, 0, -3, 2])
        v_plus = to_u_t([0, 0, 3, -2])
        d_minus = 2.0 * to_u_t([0, 1, -2, 1])
        d_plus = 2.0 * to_u_t([0, 0, -1, 1])
        out = []
        for q in (v_minus, v_plus, d_minus, d_plus):
            v = np.zeros(4)
            v[:min(4, len(q))] = q[:4]
            out.append(v)
        return out
    raise ValueError(f"unknown basis kind {kind}")


def basis_to_bernstein_matrices(kind: str, p: int) -> np.ndarray:
    """Matrix (p+1, n_basis) mapping 1D basis coefficients to Bernstein degree p."""
    rows = basis_power_u_1d(kind, p)
    P2B = _power_u_to_bernstein_matrix(p)
    B = np.stack(rows, axis=1)  # columns are basis functions in power-u (p+1 x nbasis)
    return P2B @ B


_CHEB_P2B: Dict[int, np.ndarray] = {}
_LEG_P2B: Dict[int, np.ndarray] = {}
_BERN_P2B: Dict[int, np.ndarray] = {}
_HERM_P2B = basis_to_bernstein_matrices("hermite", 3)
_MONO_P2B = {p: _power_u_to_bernstein_matrix(p) for p in range(5)}


def total_degree_exponents(degree: int) -> List[Tuple[int, int, int]]:
    """Production-compatible ordering for total-degree basis terms."""
    out = []
    for s in range(degree + 1):
        for i in range(s, -1, -1):
            for j in range(s - i, -1, -1):
                k = s - i - j
                out.append((i, j, k))
    return out


def _as_u(u: np.ndarray) -> np.ndarray:
    a = np.asarray(u, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError("u must have shape (N,3)")
    if not np.all(np.isfinite(a)):
        raise ValueError("u contains non-finite values")
    return a


# ---------------------------------------------------------------------------
# Base model
# ---------------------------------------------------------------------------
class LocalModel:
    method_id: str = "base"

    def value(self, u: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def gradient(self, u: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def meta_bytes(self) -> bytes:
        return b""

    @classmethod
    def from_meta(cls, meta: bytes) -> "LocalModel":
        return cls()

    def param_shapes(self) -> List[Tuple[int, ...]]:
        raise NotImplementedError

    def param_arrays(self) -> List[np.ndarray]:
        raise NotImplementedError

    def set_param_arrays(self, arrays: List[np.ndarray]) -> None:
        raise NotImplementedError

    @property
    def stored_param_count(self) -> int:
        return int(sum(int(np.prod(s)) for s in self.param_shapes()))

    @property
    def stored_param_arrays(self) -> List[np.ndarray]:
        return self.param_arrays()

    def rebuild(self) -> None:
        pass

    def quantization_grad_value_bounds(self, err_arrays: List[np.ndarray], half: float) -> Tuple[float, float]:
        """Conservative value and world-gradient error bounds for parameter errors."""
        raise NotImplementedError

    def value_range_bound(self) -> Tuple[float, float]:
        raise NotImplementedError

    def gradient_bound_local(self) -> float:
        raise NotImplementedError

    def gradient_bound_world(self, half: float) -> float:
        return float(self.gradient_bound_local() / max(half, 1e-30))

    def operation_counts(self) -> Dict[str, Any]:
        raise NotImplementedError

    def details(self) -> Dict[str, Any]:
        return {}


# ---------------------------------------------------------------------------
# Baselines: constant, linear, quadratic monomial
# ---------------------------------------------------------------------------
class ConstantModel(LocalModel):
    method_id = "constant"

    def __init__(self, c0: float = 0.0):
        self.c = np.array([float(c0)], dtype=np.float64)

    @classmethod
    def fit(cls, u: np.ndarray, values: np.ndarray, **kwargs):
        vals = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError("non-finite values")
        return cls(float(np.mean(vals)))

    def value(self, u):
        u = _as_u(u)
        return np.full(u.shape[0], self.c[0], dtype=np.float64)

    def gradient(self, u):
        u = _as_u(u)
        return np.zeros((u.shape[0], 3), dtype=np.float64)

    def param_shapes(self):
        return [(1,)]

    def param_arrays(self):
        return [self.c.copy()]

    def set_param_arrays(self, arrays):
        a = np.asarray(arrays[0], dtype=np.float64).reshape(-1)
        if a.size != 1:
            raise ValueError("constant model expects one coefficient")
        self.c = a.copy()

    def quantization_grad_value_bounds(self, err_arrays, half):
        e = float(np.max(np.abs(err_arrays[0]))) if err_arrays else 0.0
        return e, 0.0

    def value_range_bound(self):
        return float(self.c[0]), float(self.c[0])

    def gradient_bound_local(self):
        return 0.0

    def operation_counts(self):
        return {"value_ops": 0, "gradient_ops": 0, "value_loads": 1,
                "gradient_loads": 0, "branches": "none", "register_class": "low"}


class LinearModel(LocalModel):
    method_id = "linear"

    def __init__(self, coeffs: Optional[np.ndarray] = None):
        self.coeffs = np.zeros(4, dtype=np.float64) if coeffs is None else np.asarray(coeffs, dtype=np.float64).reshape(4).copy()
        self._B = self._design_basis

    @staticmethod
    def _design_basis(u):
        u = _as_u(u)
        return np.stack([np.ones(u.shape[0]), u[:, 0], u[:, 1], u[:, 2]], axis=1)

    @classmethod
    def fit(cls, u, values, **kwargs):
        u = _as_u(u)
        vals = np.asarray(values, dtype=np.float64)
        A = cls._design_basis(u)
        coeffs, *_ = np.linalg.lstsq(A, vals, rcond=None)
        return cls(coeffs)

    def value(self, u):
        u = _as_u(u)
        return self.coeffs[0] + self.coeffs[1] * u[:, 0] + self.coeffs[2] * u[:, 1] + self.coeffs[3] * u[:, 2]

    def gradient(self, u):
        u = _as_u(u)
        g = np.empty((u.shape[0], 3), dtype=np.float64)
        g[:, 0] = self.coeffs[1]
        g[:, 1] = self.coeffs[2]
        g[:, 2] = self.coeffs[3]
        return g

    def param_shapes(self):
        return [(4,)]

    def param_arrays(self):
        return [self.coeffs.copy()]

    def set_param_arrays(self, arrays):
        a = np.asarray(arrays[0], dtype=np.float64).reshape(-1)
        if a.size != 4:
            raise ValueError("linear model expects 4 coefficients")
        self.coeffs = a.copy()

    def quantization_grad_value_bounds(self, err_arrays, half):
        e = np.abs(np.asarray(err_arrays[0], dtype=np.float64).reshape(4))
        val_b = float(np.sum(e))
        grad_b = float(np.linalg.norm(e[1:4]) / max(half, 1e-30))
        return val_b, grad_b

    def value_range_bound(self):
        lo = self.coeffs[0] - float(np.sum(np.abs(self.coeffs[1:4])))
        hi = self.coeffs[0] + float(np.sum(np.abs(self.coeffs[1:4])))
        return float(lo), float(hi)

    def gradient_bound_local(self):
        return float(np.linalg.norm(self.coeffs[1:4]))

    def operation_counts(self):
        return {"value_ops": 6, "gradient_ops": 3, "value_loads": 4,
                "gradient_loads": 3, "branches": "none", "register_class": "low"}


class QuadraticModel(LocalModel):
    method_id = "quadratic"
    EXPONENTS = total_degree_exponents(2)

    def __init__(self, coeffs: Optional[np.ndarray] = None):
        self.coeffs = np.zeros(10, dtype=np.float64) if coeffs is None else np.asarray(coeffs, dtype=np.float64).reshape(10).copy()
        self._M = None

    @staticmethod
    def _basis_matrix(u):
        u = _as_u(u)
        x, y, z = u[:, 0], u[:, 1], u[:, 2]
        return np.stack([np.ones_like(x), x, y, z, x * x, x * y, x * z, y * y, y * z, z * z], axis=1)

    @classmethod
    def fit(cls, u, values, **kwargs):
        u = _as_u(u)
        vals = np.asarray(values, dtype=np.float64)
        A = cls._basis_matrix(u)
        coeffs, *_ = np.linalg.lstsq(A, vals, rcond=None)
        return cls(coeffs)

    def value(self, u):
        u = _as_u(u)
        c = self.coeffs
        x, y, z = u[:, 0], u[:, 1], u[:, 2]
        return (c[0] + c[1] * x + c[2] * y + c[3] * z
                + c[4] * x * x + c[5] * x * y + c[6] * x * z
                + c[7] * y * y + c[8] * y * z + c[9] * z * z)

    def gradient(self, u):
        u = _as_u(u)
        c = self.coeffs
        x, y, z = u[:, 0], u[:, 1], u[:, 2]
        g = np.empty((u.shape[0], 3), dtype=np.float64)
        g[:, 0] = c[1] + 2 * c[4] * x + c[5] * y + c[6] * z
        g[:, 1] = c[2] + c[5] * x + 2 * c[7] * y + c[8] * z
        g[:, 2] = c[3] + c[6] * x + c[8] * y + 2 * c[9] * z
        return g

    def _bernstein_control(self):
        C = np.zeros((3, 3, 3), dtype=np.float64)
        for coeff, (i, j, k) in zip(self.coeffs, self.EXPONENTS):
            C[i, j, k] = coeff
        M = _MONO_P2B[2]
        return np.einsum("ia,jb,kc,abc->ijk", M, M, M, C)

    def quantization_grad_value_bounds(self, err_arrays, half):
        E = np.zeros((3, 3, 3), dtype=np.float64)
        e = np.abs(np.asarray(err_arrays[0], dtype=np.float64).reshape(10))
        for val, (i, j, k) in zip(e, self.EXPONENTS):
            E[i, j, k] = val
        Mabs = np.abs(_MONO_P2B[2])
        EB = np.einsum("ia,jb,kc,abc->ijk", Mabs, Mabs, Mabs, E)
        val_b = float(np.max(EB))
        p = 2
        dx = 0.5 * p * (EB[1:] + EB[:-1])
        dy = 0.5 * p * (EB[:, 1:] + EB[:, :-1])
        dz = 0.5 * p * (EB[:, :, 1:] + EB[:, :, :-1])
        grad_b = math.sqrt(float(np.max(dx) ** 2 + np.max(dy) ** 2 + np.max(dz) ** 2)) / max(half, 1e-30)
        return val_b, grad_b

    def value_range_bound(self):
        B = self._bernstein_control()
        return float(np.min(B)), float(np.max(B))

    def gradient_bound_local(self):
        B = self._bernstein_control()
        p = 2
        dx = 0.5 * p * (B[1:] - B[:-1])
        dy = 0.5 * p * (B[:, 1:] - B[:, :-1])
        dz = 0.5 * p * (B[:, :, 1:] - B[:, :, :-1])
        return float(math.sqrt(float(np.max(np.abs(dx))) ** 2
                              + float(np.max(np.abs(dy))) ** 2
                              + float(np.max(np.abs(dz))) ** 2))

    def param_shapes(self):
        return [(10,)]

    def param_arrays(self):
        return [self.coeffs.copy()]

    def set_param_arrays(self, arrays):
        a = np.asarray(arrays[0], dtype=np.float64).reshape(-1)
        if a.size != 10:
            raise ValueError("quadratic model expects 10 coefficients")
        self.coeffs = a.copy()

    def operation_counts(self):
        return {"value_ops": 25, "gradient_ops": 20, "value_loads": 10,
                "gradient_loads": 10, "branches": "none", "register_class": "low"}


# ---------------------------------------------------------------------------
# Chebyshev / Legendre sparse total-degree models
# ---------------------------------------------------------------------------
def _cheb_basis(u: np.ndarray, degree: int):
    u = np.asarray(u, dtype=np.float64)
    N = u.shape[0]
    T = np.empty((N, degree + 1), dtype=np.float64)
    dT = np.zeros((N, degree + 1), dtype=np.float64)
    T[:, 0] = 1.0
    if degree >= 1:
        T[:, 1] = u
        dT[:, 1] = 1.0
    for n in range(1, degree):
        T[:, n + 1] = 2.0 * u * T[:, n] - T[:, n - 1]
        dT[:, n + 1] = 2.0 * T[:, n] + 2.0 * u * dT[:, n] - dT[:, n - 1]
    return T, dT


def _leg_basis(u: np.ndarray, degree: int):
    u = np.asarray(u, dtype=np.float64)
    N = u.shape[0]
    P = np.empty((N, degree + 1), dtype=np.float64)
    dP = np.zeros((N, degree + 1), dtype=np.float64)
    P[:, 0] = 1.0
    if degree >= 1:
        P[:, 1] = u
        dP[:, 1] = 1.0
    for n in range(1, degree):
        P[:, n + 1] = ((2 * n + 1) * u * P[:, n] - n * P[:, n - 1]) / (n + 1)
        dP[:, n + 1] = ((2 * n + 1) * (P[:, n] + u * dP[:, n]) - n * dP[:, n - 1]) / (n + 1)
    return P, dP


class _TotalPolynomialModel(LocalModel):
    kind = "chebyshev"
    method_id = "chebyshev"
    MAX_DEGREE = 4

    def __init__(self, degree: int = 2, coeffs: Optional[np.ndarray] = None):
        self.degree = int(degree)
        self.exponents = total_degree_exponents(self.degree)
        n = len(self.exponents)
        self.coeffs = np.zeros(n, dtype=np.float64) if coeffs is None else np.asarray(coeffs, dtype=np.float64).reshape(n).copy()

    @staticmethod
    def _basis1d(u: np.ndarray, degree: int, kind: str):
        if kind == "chebyshev":
            return _cheb_basis(u, degree)
        return _leg_basis(u, degree)

    @classmethod
    def _design_matrix(cls, u: np.ndarray, degree: int, kind: str) -> np.ndarray:
        u = _as_u(u)
        exps = total_degree_exponents(degree)
        bx, _ = cls._basis1d(u[:, 0], degree, kind)
        by, _ = cls._basis1d(u[:, 1], degree, kind)
        bz, _ = cls._basis1d(u[:, 2], degree, kind)
        cols = [bx[:, i] * by[:, j] * bz[:, k] for i, j, k in exps]
        return np.stack(cols, axis=1)

    @classmethod
    def fit(cls, u, values, target: float = 0.0015, max_degree: Optional[int] = None, **kwargs):
        u = _as_u(u)
        vals = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError("non-finite values")
        md = cls.MAX_DEGREE if max_degree is None else int(max_degree)
        md = max(1, min(md, cls.MAX_DEGREE))
        best = None
        for d in range(1, md + 1):
            A = cls._design_matrix(u, d, cls.kind)
            coeffs, *_ = np.linalg.lstsq(A, vals, rcond=None)
            m = cls(d, coeffs)
            err = float(np.max(np.abs(m.value(u) - vals)))
            best = m
            if err <= target:
                return m
        return best

    def value(self, u):
        u = _as_u(u)
        bx, _ = self._basis1d(u[:, 0], self.degree, self.kind)
        by, _ = self._basis1d(u[:, 1], self.degree, self.kind)
        bz, _ = self._basis1d(u[:, 2], self.degree, self.kind)
        out = np.zeros(u.shape[0], dtype=np.float64)
        for c, (i, j, k) in zip(self.coeffs, self.exponents):
            if c != 0.0:
                out += c * bx[:, i] * by[:, j] * bz[:, k]
        return out

    def gradient(self, u):
        u = _as_u(u)
        bx, dbx = self._basis1d(u[:, 0], self.degree, self.kind)
        by, dby = self._basis1d(u[:, 1], self.degree, self.kind)
        bz, dbz = self._basis1d(u[:, 2], self.degree, self.kind)
        g = np.zeros((u.shape[0], 3), dtype=np.float64)
        for c, (i, j, k) in zip(self.coeffs, self.exponents):
            if c == 0.0:
                continue
            fi = bx[:, i]
            fj = by[:, j]
            fk = bz[:, k]
            g[:, 0] += c * dbx[:, i] * fj * fk
            g[:, 1] += c * fi * dby[:, j] * fk
            g[:, 2] += c * fi * fj * dbz[:, k]
        return g

    def _bernstein_control(self):
        p = self.degree
        C = np.zeros((p + 1, p + 1, p + 1), dtype=np.float64)
        for c, (i, j, k) in zip(self.coeffs, self.exponents):
            C[i, j, k] = c
        M = basis_to_bernstein_matrices(self.kind, p)
        return np.einsum("ia,jb,kc,abc->ijk", M, M, M, C)

    def quantization_grad_value_bounds(self, err_arrays, half):
        p = self.degree
        E = np.zeros((p + 1, p + 1, p + 1), dtype=np.float64)
        e = np.abs(np.asarray(err_arrays[0], dtype=np.float64).reshape(-1))
        for val, (i, j, k) in zip(e, self.exponents):
            E[i, j, k] = val
        Mabs = np.abs(basis_to_bernstein_matrices(self.kind, p))
        EB = np.einsum("ia,jb,kc,abc->ijk", Mabs, Mabs, Mabs, E)
        val_b = float(np.max(EB))
        dx = 0.5 * p * (EB[1:] + EB[:-1])
        dy = 0.5 * p * (EB[:, 1:] + EB[:, :-1])
        dz = 0.5 * p * (EB[:, :, 1:] + EB[:, :, :-1])
        grad_b = math.sqrt(float(np.max(dx) ** 2 + np.max(dy) ** 2 + np.max(dz) ** 2)) / max(half, 1e-30)
        return val_b, grad_b

    def value_range_bound(self):
        B = self._bernstein_control()
        return float(np.min(B)), float(np.max(B))

    def gradient_bound_local(self):
        B = self._bernstein_control()
        p = self.degree
        dx = 0.5 * p * (B[1:] - B[:-1])
        dy = 0.5 * p * (B[:, 1:] - B[:, :-1])
        dz = 0.5 * p * (B[:, :, 1:] - B[:, :, :-1])
        return float(math.sqrt(float(np.max(np.abs(dx))) ** 2
                              + float(np.max(np.abs(dy))) ** 2
                              + float(np.max(np.abs(dz))) ** 2))

    def meta_bytes(self):
        return struct.pack("<B", self.degree)

    @classmethod
    def from_meta(cls, meta):
        if len(meta) != 1:
            raise ValueError("invalid degree metadata")
        d = int(meta[0])
        if d < 1 or d > cls.MAX_DEGREE:
            raise ValueError("degree out of range")
        return cls(d)

    def param_shapes(self):
        return [(len(self.exponents),)]

    def param_arrays(self):
        return [self.coeffs.copy()]

    def set_param_arrays(self, arrays):
        a = np.asarray(arrays[0], dtype=np.float64).reshape(-1)
        if a.size != len(self.exponents):
            raise ValueError("coefficient count mismatch")
        self.coeffs = a.copy()

    def operation_counts(self):
        p = self.degree
        K = int(np.sum(self.coeffs != 0.0))
        base = 6 * max(p - 1, 0)
        value_ops = base + 4 * K
        grad_ops = 18 * max(p - 1, 0) + 12 * K
        return {"value_ops": int(value_ops), "gradient_ops": int(grad_ops),
                "value_loads": int(K), "gradient_loads": int(K),
                "branches": "active-term mask/degree", "register_class": "medium"}

    def details(self):
        return {"degree": self.degree, "terms": len(self.exponents),
                "nonzero": int(np.sum(self.coeffs != 0.0))}


class ChebyshevModel(_TotalPolynomialModel):
    kind = "chebyshev"
    method_id = "chebyshev"


class LegendreModel(_TotalPolynomialModel):
    kind = "legendre"
    method_id = "legendre"


# ---------------------------------------------------------------------------
# Bernstein tensor-product model
# ---------------------------------------------------------------------------
class BernsteinModel(LocalModel):
    method_id = "bernstein"
    MAX_DEGREE = 3

    def __init__(self, degree: int = 2, coeffs: Optional[np.ndarray] = None):
        self.degree = int(degree)
        n = (self.degree + 1) ** 3
        self.coeffs = np.zeros(n, dtype=np.float64) if coeffs is None else np.asarray(coeffs, dtype=np.float64).reshape(n).copy()
        self._control = self.coeffs.reshape((self.degree + 1,) * 3)

    @staticmethod
    def _bern1d(u: np.ndarray, degree: int):
        t = (u + 1.0) * 0.5
        N = u.shape[0]
        B = np.empty((N, degree + 1), dtype=np.float64)
        for i in range(degree + 1):
            B[:, i] = math.comb(degree, i) * (t ** i) * ((1.0 - t) ** (degree - i))
        return B

    @classmethod
    def _design_matrix(cls, u, degree):
        u = _as_u(u)
        bx = cls._bern1d(u[:, 0], degree)
        by = cls._bern1d(u[:, 1], degree)
        bz = cls._bern1d(u[:, 2], degree)
        return np.einsum("ni,nj,nk->nijk", bx, by, bz).reshape(u.shape[0], -1)

    @staticmethod
    def _eval_net(net: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Generic tensor-product de Casteljau on net shape (d0+1,d1+1,d2+1)."""
        arr = np.broadcast_to(net[None, :, :, :], (x.size,) + net.shape).copy()
        # contract z (axis 3)
        while arr.shape[3] > 1:
            arr = (1.0 - z)[:, None, None, None] * arr[:, :, :, :-1] + z[:, None, None, None] * arr[:, :, :, 1:]
        arr = arr[:, :, :, 0]
        while arr.shape[2] > 1:
            arr = (1.0 - y)[:, None, None] * arr[:, :, :-1] + y[:, None, None] * arr[:, :, 1:]
        arr = arr[:, :, 0]
        while arr.shape[1] > 1:
            arr = (1.0 - x)[:, None] * arr[:, :-1] + x[:, None] * arr[:, 1:]
        return arr[:, 0]

    def value(self, u):
        u = _as_u(u)
        tx = (u[:, 0] + 1.0) * 0.5
        ty = (u[:, 1] + 1.0) * 0.5
        tz = (u[:, 2] + 1.0) * 0.5
        return self._eval_net(self._control, tx, ty, tz)

    def gradient(self, u):
        u = _as_u(u)
        tx = (u[:, 0] + 1.0) * 0.5
        ty = (u[:, 1] + 1.0) * 0.5
        tz = (u[:, 2] + 1.0) * 0.5
        p = self.degree
        B = self._control
        g = np.empty((u.shape[0], 3), dtype=np.float64)
        if p >= 1:
            dx = 0.5 * p * (B[1:, :, :] - B[:-1, :, :])
            dy = 0.5 * p * (B[:, 1:, :] - B[:, :-1, :])
            dz = 0.5 * p * (B[:, :, 1:] - B[:, :, :-1])
            g[:, 0] = self._eval_net(dx, tx, ty, tz)
            g[:, 1] = self._eval_net(dy, tx, ty, tz)
            g[:, 2] = self._eval_net(dz, tx, ty, tz)
        else:
            g[:] = 0.0
        return g

    @classmethod
    def fit(cls, u, values, target: float = 0.0015, max_degree: Optional[int] = None, **kwargs):
        u = _as_u(u)
        vals = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError("non-finite values")
        md = cls.MAX_DEGREE if max_degree is None else int(max_degree)
        md = max(1, min(md, cls.MAX_DEGREE))
        best = None
        for d in range(1, md + 1):
            A = cls._design_matrix(u, d)
            coeffs, *_ = np.linalg.lstsq(A, vals, rcond=None)
            m = cls(d, coeffs)
            err = float(np.max(np.abs(m.value(u) - vals)))
            best = m
            if err <= target:
                return m
        return best

    def _control_tensor(self):
        return self.coeffs.reshape((self.degree + 1,) * 3)

    def quantization_grad_value_bounds(self, err_arrays, half):
        p = self.degree
        E = np.abs(np.asarray(err_arrays[0], dtype=np.float64).reshape((p + 1,) * 3))
        val_b = float(np.max(E))
        if p >= 1:
            dx = 0.5 * p * (E[1:] + E[:-1])
            dy = 0.5 * p * (E[:, 1:] + E[:, :-1])
            dz = 0.5 * p * (E[:, :, 1:] + E[:, :, :-1])
            grad_b = math.sqrt(float(np.max(dx)) ** 2 + float(np.max(dy)) ** 2 + float(np.max(dz)) ** 2) / max(half, 1e-30)
        else:
            grad_b = 0.0
        return val_b, grad_b

    def value_range_bound(self):
        B = self._control_tensor()
        return float(np.min(B)), float(np.max(B))

    def gradient_bound_local(self):
        p = self.degree
        if p < 1:
            return 0.0
        B = self._control_tensor()
        dx = 0.5 * p * (B[1:] - B[:-1])
        dy = 0.5 * p * (B[:, 1:] - B[:, :-1])
        dz = 0.5 * p * (B[:, :, 1:] - B[:, :, :-1])
        return float(math.sqrt(float(np.max(np.abs(dx))) ** 2
                              + float(np.max(np.abs(dy))) ** 2
                              + float(np.max(np.abs(dz))) ** 2))

    def meta_bytes(self):
        return struct.pack("<B", self.degree)

    @classmethod
    def from_meta(cls, meta):
        if len(meta) != 1:
            raise ValueError("invalid Bernstein meta")
        d = int(meta[0])
        if d < 0 or d > cls.MAX_DEGREE:
            raise ValueError("degree out of range")
        return cls(d)

    def param_shapes(self):
        return [((self.degree + 1) ** 3,)]

    def param_arrays(self):
        return [self.coeffs.copy()]

    def set_param_arrays(self, arrays):
        a = np.asarray(arrays[0], dtype=np.float64).reshape(-1)
        if a.size != (self.degree + 1) ** 3:
            raise ValueError("Bernstein coefficient count mismatch")
        self.coeffs = a.copy()
        self._control = self.coeffs.reshape((self.degree + 1,) * 3)

    def operation_counts(self):
        p = self.degree
        # value: de Casteljau lerps = (p+1)/2 * ((p+1)^3 - 1)
        lerps_val = (p + 1) * ((p + 1) ** 3 - 1) / 2.0
        # derivative nets: degrees (p-1,p,p), (p,p-1,p), (p,p,p-1)
        def lerps_shape(a, b, c):
            total = 0
            for deg, other in ((c, (a + 1) * (b + 1)), (b, (a + 1) * (c + 1)), (a, (b + 1) * (c + 1))):
                pass
            return total
        # exact sequential de Casteljau cost: contraction of axis z, then y, then x
        def cost(a, b, c):
            tot = 0
            # z
            for l in range(c):
                tot += (a + 1) * (b + 1) * (c - l)
            # y on shape (a,b)
            for l in range(b):
                tot += (a + 1) * (b - l)
            for l in range(a):
                tot += (a - l)
            return tot
        if p >= 1:
            lerps_g = cost(p - 1, p, p) + cost(p, p - 1, p) + cost(p, p, p - 1)
        else:
            lerps_g = 0
        K = (p + 1) ** 3
        return {"value_ops": int(3 * lerps_val), "gradient_ops": int(3 * lerps_g),
                "value_loads": int(K), "gradient_loads": int(K),
                "branches": "fixed de Casteljau loops", "register_class": "high" if p >= 3 else "medium",
                "decasteljau_lerps": int(lerps_val), "gradient_lerps": int(lerps_g)}

    def details(self):
        return {"degree": self.degree, "terms": (self.degree + 1) ** 3,
                "nonzero": int(np.sum(np.abs(self.coeffs) > 0))}


# ---------------------------------------------------------------------------
# Hermite models: shared-vertex 32-data derived tricubic and full 64-term fit
# ---------------------------------------------------------------------------
def _hermite_1d(u: np.ndarray):
    """Return value basis and derivative basis for 1D cubic Hermite order.

    Basis order: 0 value(-1), 1 value(+1), 2 du(-1), 3 du(+1).
    """
    t = (u + 1.0) * 0.5
    # values H00,H01,H10,H11
    H00 = 2 * t ** 3 - 3 * t ** 2 + 1
    H01 = -2 * t ** 3 + 3 * t ** 2
    H10 = t ** 3 - 2 * t ** 2 + t
    H11 = t ** 3 - t ** 2
    dH00 = (6 * t ** 2 - 6 * t) * 0.5
    dH01 = (-6 * t ** 2 + 6 * t) * 0.5
    dH10 = (3 * t ** 2 - 4 * t + 1) * 0.5
    dH11 = (3 * t ** 2 - 2 * t) * 0.5
    vals = np.stack([H00, H01, 2.0 * H10, 2.0 * H11], axis=-1)
    dvals = np.stack([dH00, dH01, 2.0 * dH10, 2.0 * dH11], axis=-1)
    return vals, dvals


def _hermite_design(u: np.ndarray) -> np.ndarray:
    u = _as_u(u)
    hx, _ = _hermite_1d(u[:, 0])
    hy, _ = _hermite_1d(u[:, 1])
    hz, _ = _hermite_1d(u[:, 2])
    return np.einsum("ni,nj,nk->nijk", hx, hy, hz).reshape(u.shape[0], 64)


def _lagrange_endpoint_weights(nodes: np.ndarray) -> Dict[int, np.ndarray]:
    n = len(nodes)
    out = {}
    V = np.vstack([nodes ** k for k in range(n)]).T  # V[j,k]=nodes_j^k
    for idx in (0, n - 1):
        x0 = nodes[idx]
        d = np.array([0.0 if k == 0 else k * (x0 ** (k - 1)) for k in range(n)])
        out[idx] = np.linalg.solve(V.T, d)
    return out


_DERIV_WEIGHTS = _lagrange_endpoint_weights(U_AXIS5)


def corner_data_from_5grid(values_flat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate 8 corner values and 8 corner local gradients from 5^3 samples."""
    vals = np.asarray(values_flat, dtype=np.float64).reshape(5, 5, 5)
    cvals = np.empty(8, dtype=np.float64)
    cgrads = np.empty((8, 3), dtype=np.float64)
    for ci, (sx, sy, sz) in enumerate([(-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1),
                                      (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1)]):
        ix = 4 if sx > 0 else 0
        iy = 4 if sy > 0 else 0
        iz = 4 if sz > 0 else 0
        cvals[ci] = vals[ix, iy, iz]
        wx = _DERIV_WEIGHTS[ix]
        wy = _DERIV_WEIGHTS[iy]
        wz = _DERIV_WEIGHTS[iz]
        cgrads[ci, 0] = np.sum(wx * vals[:, iy, iz])
        cgrads[ci, 1] = np.sum(wy * vals[ix, :, iz])
        cgrads[ci, 2] = np.sum(wz * vals[ix, iy, :])
    return cvals, cgrads


def corner32_from_values(values_flat: np.ndarray) -> np.ndarray:
    cv, cg = corner_data_from_5grid(values_flat)
    return np.concatenate([cv, cg.reshape(-1)])


def _corner_to_tensor64_linear(cv: np.ndarray, cg: np.ndarray) -> np.ndarray:
    """Derive the 64 nodal tensor-Hermite data from 8 values + 8 gradients.

    The mixed/third derivatives are deterministic finite differences of the corner
    gradients; corner values and first derivatives are reproduced exactly.
    """
    # sign index bits: index = (sx>0)*4 + (sy>0)*2 + (sz>0)
    vals = np.asarray(cv, dtype=np.float64).reshape(2, 2, 2)  # [ix, iy, iz]
    gx = np.asarray(cg, dtype=np.float64).reshape(8, 3)[:, 0].reshape(2, 2, 2)
    gy = np.asarray(cg, dtype=np.float64).reshape(8, 3)[:, 1].reshape(2, 2, 2)
    gz = np.asarray(cg, dtype=np.float64).reshape(8, 3)[:, 2].reshape(2, 2, 2)
    mxy = np.empty((2, 2, 2))
    mxz = np.empty((2, 2, 2))
    myz = np.empty((2, 2, 2))
    for ix in (0, 1):
        for iy in (0, 1):
            for iz in (0, 1):
                # derivative of gx wrt y / of gy wrt x
                dgx_dy = (gx[ix, 1, iz] - gx[ix, 0, iz]) / 2.0
                dgy_dx = (gy[1, iy, iz] - gy[0, iy, iz]) / 2.0
                mxy[ix, iy, iz] = 0.5 * (dgx_dy + dgy_dx)
                dgx_dz = (gx[ix, iy, 1] - gx[ix, iy, 0]) / 2.0
                dgz_dx = (gz[1, iy, iz] - gz[0, iy, iz]) / 2.0
                mxz[ix, iy, iz] = 0.5 * (dgx_dz + dgz_dx)
                dgy_dz = (gy[ix, iy, 1] - gy[ix, iy, 0]) / 2.0
                dgz_dy = (gz[ix, 1, iz] - gz[ix, 0, iz]) / 2.0
                myz[ix, iy, iz] = 0.5 * (dgy_dz + dgz_dy)
    mxyz = np.empty((2, 2, 2))
    # second finite difference of mixed terms
    for ix in (0, 1):
        for iy in (0, 1):
            for iz in (0, 1):
                d1 = (mxy[ix, iy, 1] - mxy[ix, iy, 0]) / 2.0
                d2 = (mxz[ix, 1, iz] - mxz[ix, 0, iz]) / 2.0
                d3 = (myz[1, iy, iz] - myz[0, iy, iz]) / 2.0
                mxyz[ix, iy, iz] = (d1 + d2 + d3) / 3.0
    coeff = np.zeros((4, 4, 4), dtype=np.float64)
    # 1D tensor index: value at - =>0, value at +=>1, du at -=>2, du at +=>3
    def idx(sign_bit, deriv_bit):
        if deriv_bit == 0:
            return 0 if sign_bit == 0 else 1
        return 2 if sign_bit == 0 else 3
    for ix in (0, 1):
        for iy in (0, 1):
            for iz in (0, 1):
                for ax in (0, 1):
                    for ay in (0, 1):
                        for az in (0, 1):
                            i0, j0, k0 = idx(ix, ax), idx(iy, ay), idx(iz, az)
                            deg = ax + ay + az
                            if deg == 0:
                                val = vals[ix, iy, iz]
                            elif deg == 1:
                                val = (gx if ax else (gy if ay else gz))[ix, iy, iz]
                            elif deg == 2:
                                if ax and ay:
                                    val = mxy[ix, iy, iz]
                                elif ax and az:
                                    val = mxz[ix, iy, iz]
                                else:
                                    val = myz[ix, iy, iz]
                            else:
                                val = mxyz[ix, iy, iz]
                            coeff[i0, j0, k0] = val
    return coeff


def _precompute_hermite32_map() -> np.ndarray:
    cols = []
    for i in range(32):
        cv = np.zeros(8)
        cg = np.zeros((8, 3))
        if i < 8:
            cv[i] = 1.0
        else:
            q = i - 8
            cg[q // 3, q % 3] = 1.0
        cols.append(_corner_to_tensor64_linear(cv, cg).reshape(64))
    return np.stack(cols, axis=1)


_HERMITE32_TO_64 = _precompute_hermite32_map()


def _precompute_hermite32_to_bern64() -> np.ndarray:
    out = np.empty((64, 32), dtype=np.float64)
    for j in range(32):
        C = _HERMITE32_TO_64[:, j].reshape(4, 4, 4)
        B = np.einsum("ia,jb,kc,abc->ijk", _HERM_P2B, _HERM_P2B, _HERM_P2B, C)
        out[:, j] = B.reshape(64)
    return out


_HERMITE32_TO_BERN64 = _precompute_hermite32_to_bern64()


class HermiteTricubicModel(LocalModel):
    method_id = "hermite_tricubic"

    def __init__(self, coeffs: Optional[np.ndarray] = None):
        self.coeffs = np.zeros(64, dtype=np.float64) if coeffs is None else np.asarray(coeffs, dtype=np.float64).reshape(64).copy()
        self._C = self.coeffs.reshape(4, 4, 4)

    @classmethod
    def fit(cls, u, values, **kwargs):
        u = _as_u(u)
        vals = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError("non-finite values")
        A = _hermite_design(u)
        # small ridge for ill-conditioned/degenerate sample sets
        try:
            coeffs, *_ = np.linalg.lstsq(A, vals, rcond=None)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Hermite fit failed") from exc
        if not np.all(np.isfinite(coeffs)):
            raise ValueError("Hermite fit produced non-finite coefficients")
        return cls(coeffs)

    def value(self, u):
        u = _as_u(u)
        hx, _ = _hermite_1d(u[:, 0])
        hy, _ = _hermite_1d(u[:, 1])
        hz, _ = _hermite_1d(u[:, 2])
        return np.einsum("ni,nj,nk,ijk->n", hx, hy, hz, self._C)

    def gradient(self, u):
        u = _as_u(u)
        hx, dx = _hermite_1d(u[:, 0])
        hy, dy = _hermite_1d(u[:, 1])
        hz, dz = _hermite_1d(u[:, 2])
        g = np.empty((u.shape[0], 3), dtype=np.float64)
        g[:, 0] = np.einsum("ni,nj,nk,ijk->n", dx, hy, hz, self._C)
        g[:, 1] = np.einsum("ni,nj,nk,ijk->n", hx, dy, hz, self._C)
        g[:, 2] = np.einsum("ni,nj,nk,ijk->n", hx, hy, dz, self._C)
        return g

    def quantization_grad_value_bounds(self, err_arrays, half):
        E = np.abs(np.asarray(err_arrays[0], dtype=np.float64).reshape(64)).reshape(4, 4, 4)
        Mabs = np.abs(_HERM_P2B)
        EB = np.einsum("ia,jb,kc,abc->ijk", Mabs, Mabs, Mabs, E)
        val_b = float(np.max(EB))
        p = 3
        dx = 0.5 * p * (EB[1:] + EB[:-1])
        dy = 0.5 * p * (EB[:, 1:] + EB[:, :-1])
        dz = 0.5 * p * (EB[:, :, 1:] + EB[:, :, :-1])
        grad_b = math.sqrt(float(np.max(dx)) ** 2 + float(np.max(dy)) ** 2 + float(np.max(dz)) ** 2) / max(half, 1e-30)
        return val_b, grad_b

    def value_range_bound(self):
        B = np.einsum("ia,jb,kc,abc->ijk", _HERM_P2B, _HERM_P2B, _HERM_P2B, self._C)
        return float(np.min(B)), float(np.max(B))

    def gradient_bound_local(self):
        B = np.einsum("ia,jb,kc,abc->ijk", _HERM_P2B, _HERM_P2B, _HERM_P2B, self._C)
        p = 3
        dx = 0.5 * p * (B[1:] - B[:-1])
        dy = 0.5 * p * (B[:, 1:] - B[:, :-1])
        dz = 0.5 * p * (B[:, :, 1:] - B[:, :, :-1])
        return float(math.sqrt(float(np.max(np.abs(dx))) ** 2
                              + float(np.max(np.abs(dy))) ** 2
                              + float(np.max(np.abs(dz))) ** 2))

    def param_shapes(self):
        return [(64,)]

    def param_arrays(self):
        return [self.coeffs.copy()]

    def set_param_arrays(self, arrays):
        a = np.asarray(arrays[0], dtype=np.float64).reshape(-1)
        if a.size != 64:
            raise ValueError("Hermite tricubic expects 64 coefficients")
        self.coeffs = a.copy()
        self._C = self.coeffs.reshape(4, 4, 4)

    def operation_counts(self):
        return {"value_ops": 126, "gradient_ops": 336, "value_loads": 64,
                "gradient_loads": 64, "branches": "fixed tensor contraction",
                "register_class": "high"}

    def details(self):
        return {"terms": 64, "nonzero": int(np.sum(self.coeffs != 0.0))}


class HermiteSharedModel(HermiteTricubicModel):
    method_id = "hermite_shared"
    STORED_COEFFS = 32

    def __init__(self, coeffs: Optional[np.ndarray] = None, corner_data: Optional[np.ndarray] = None):
        if corner_data is not None and coeffs is None:
            cd = np.asarray(corner_data, dtype=np.float64).reshape(32)
            coeffs = _HERMITE32_TO_64 @ cd
        if corner_data is None and coeffs is not None:
            # derive corner data from four corner value/derivative entries
            # (not required for evaluation; keep best-effort for model API)
            corner_data = _best_effort_corner32_from_64(np.asarray(coeffs, dtype=np.float64).reshape(64))
        self.corner_data = np.zeros(32, dtype=np.float64) if corner_data is None else np.asarray(corner_data, dtype=np.float64).reshape(32).copy()
        c64 = _HERMITE32_TO_64 @ self.corner_data if coeffs is None else np.asarray(coeffs, dtype=np.float64).reshape(64).copy()
        super().__init__(c64)

    @classmethod
    def fit(cls, u, values, **kwargs):
        # values must be the 5^3 lattice vector; fall back to LS tricubic if not
        u = _as_u(u)
        vals = np.asarray(values, dtype=np.float64)
        if vals.size != 125:
            # general scalar samples: fit a full tricubic and derive corner data
            tmp = HermiteTricubicModel.fit(u, vals)
            cd = _best_effort_corner32_from_64(tmp.coeffs)
            return cls(corner_data=cd)
        cd = corner32_from_values(vals)
        return cls(corner_data=cd)

    @classmethod
    def from_corner_data(cls, corner_data: np.ndarray):
        return cls(corner_data=np.asarray(corner_data, dtype=np.float64).reshape(32))

    def param_shapes(self):
        return [(32,)]

    def param_arrays(self):
        return [self.corner_data.copy()]

    def set_param_arrays(self, arrays):
        a = np.asarray(arrays[0], dtype=np.float64).reshape(-1)
        if a.size != 32:
            raise ValueError("Hermite shared corner data must have 32 scalars")
        self.corner_data = a.copy()
        self.coeffs = _HERMITE32_TO_64 @ self.corner_data
        self._C = self.coeffs.reshape(4, 4, 4)

    def quantization_grad_value_bounds(self, err_arrays, half):
        E32 = np.abs(np.asarray(err_arrays[0], dtype=np.float64).reshape(32))
        p = 3
        Ectrl = np.abs(_HERMITE32_TO_BERN64) @ E32
        val_b = float(np.max(Ectrl))
        Ecl = Ectrl.reshape(4, 4, 4)
        dx = 0.5 * p * (Ecl[1:] + Ecl[:-1])
        dy = 0.5 * p * (Ecl[:, 1:] + Ecl[:, :-1])
        dz = 0.5 * p * (Ecl[:, :, 1:] + Ecl[:, :, :-1])
        grad_b = math.sqrt(float(np.max(dx)) ** 2 + float(np.max(dy)) ** 2 + float(np.max(dz)) ** 2) / max(half, 1e-30)
        return val_b, grad_b

    def operation_counts(self):
        return {"value_ops": 180, "gradient_ops": 400, "value_loads": 32,
                "gradient_loads": 32, "branches": "shared vertex indices; fixed contraction",
                "register_class": "high"}

    def details(self):
        return {"terms": 32, "shared": True, "nonzero": int(np.sum(self.corner_data != 0.0))}


def _best_effort_corner32_from_64(coeffs64: np.ndarray) -> np.ndarray:
    """Extract corner values/first derivatives from a tensor Hermite coefficient tensor."""
    C = coeffs64.reshape(4, 4, 4)
    out = np.zeros(32, dtype=np.float64)
    idx = 0
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                ix = 1 if sx > 0 else 0
                iy = 1 if sy > 0 else 0
                iz = 1 if sz > 0 else 0
                out[idx] = C[ix, iy, iz]
                out[8 + 3 * idx + 0] = C[2 if sx < 0 else 3, iy, iz]
                out[8 + 3 * idx + 1] = C[ix, 2 if sy < 0 else 3, iz]
                out[8 + 3 * idx + 2] = C[ix, iy, 2 if sz < 0 else 3]
                idx += 1
    return out


# ---------------------------------------------------------------------------
# Compact Wendland RBF model
# ---------------------------------------------------------------------------
class WendlandRBFModel(LocalModel):
    method_id = "wendland_rbf"
    CENTERS = np.array(
        [[-0.55, -0.55, -0.55], [-0.55, -0.55, 0.55], [-0.55, 0.55, -0.55], [-0.55, 0.55, 0.55],
         [0.55, -0.55, -0.55], [0.55, -0.55, 0.55], [0.55, 0.55, -0.55], [0.55, 0.55, 0.55],
         [0.0, 0.0, 0.0]], dtype=np.float64)
    RADII = (1.35, 1.70, 2.05, 2.40)
    N_CENTERS = 9
    N_POLY = 4
    N_COEFF = 13

    def __init__(self, radius_index: int = 1, coeffs: Optional[np.ndarray] = None):
        self.centers = self.CENTERS
        self.radii = self.RADII
        self.radius_index = int(radius_index)
        if self.radius_index < 0 or self.radius_index >= len(self.radii):
            raise ValueError("radius_index out of range")
        self.rho = float(self.radii[self.radius_index])
        self.coeffs = np.zeros(self.N_COEFF, dtype=np.float64) if coeffs is None else np.asarray(coeffs, dtype=np.float64).reshape(self.N_COEFF).copy()

    @classmethod
    def _design_matrix(cls, u: np.ndarray, rho: float) -> np.ndarray:
        u = _as_u(u)
        cols = []
        for c in cls.CENTERS:
            r = np.linalg.norm(u - c[None, :], axis=1) / rho
            t = np.maximum(1.0 - r, 0.0)
            cols.append((t ** 4) * (4.0 * r + 1.0))
        # linear polynomial reproduction
        cols.extend([np.ones(u.shape[0]), u[:, 0], u[:, 1], u[:, 2]])
        return np.stack(cols, axis=1)

    @classmethod
    def fit(cls, u, values, **kwargs):
        u = _as_u(u)
        vals = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError("non-finite values")
        best = None
        best_err = float("inf")
        for ri, rho in enumerate(cls.RADII):
            A = cls._design_matrix(u, rho)
            try:
                coeffs, *_ = np.linalg.lstsq(A, vals, rcond=None)
            except np.linalg.LinAlgError:
                continue
            if not np.all(np.isfinite(coeffs)):
                continue
            m = cls(ri, coeffs)
            err = float(np.max(np.abs(m.value(u) - vals)))
            if err < best_err:
                best_err = err
                best = m
        if best is None:
            raise ValueError("RBF fit failed for all support radii")
        return best

    def _active_terms(self, u):
        diff = u[:, None, :] - self.centers[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        r = dist / self.rho
        active = r < 1.0
        return diff, dist, r, active

    def value(self, u):
        u = _as_u(u)
        diff, dist, r, active = self._active_terms(u)
        t = np.where(active, 1.0 - r, 0.0)
        phi = np.where(active, (t ** 4) * (4.0 * r + 1.0), 0.0)
        w = self.coeffs[:self.N_CENTERS]
        p = self.coeffs[self.N_CENTERS:]
        return phi @ w + p[0] + p[1] * u[:, 0] + p[2] * u[:, 1] + p[3] * u[:, 2]

    def gradient(self, u):
        u = _as_u(u)
        diff, dist, r, active = self._active_terms(u)
        t = np.where(active, 1.0 - r, 0.0)
        # grad_u phi = -20 (1-r)^3 (u-xi) / rho^2
        factor = np.where(active, -20.0 * (t ** 3) / (self.rho ** 2), 0.0)
        w = self.coeffs[:self.N_CENTERS]
        g = np.einsum("nj,njc,nj->nc", factor, diff, np.broadcast_to(w[None, :], factor.shape[:2]))
        p = self.coeffs[self.N_CENTERS:]
        g[:, 0] += p[1]
        g[:, 1] += p[2]
        g[:, 2] += p[3]
        return g

    def active_count_stats(self, u):
        _, _, r, active = self._active_terms(_as_u(u))
        counts = np.sum(active, axis=1)
        return {"mean": float(np.mean(counts)), "min": int(np.min(counts)), "max": int(np.max(counts))}

    def quantization_grad_value_bounds(self, err_arrays, half):
        e = np.abs(np.asarray(err_arrays[0], dtype=np.float64).reshape(self.N_COEFF))
        ew = e[:self.N_CENTERS]
        ep = e[self.N_CENTERS:]
        val_b = float(np.sum(ew) + np.sum(ep))
        grad_local = float(np.sum(ew) * 135.0 / (64.0 * self.rho) + np.linalg.norm(ep[1:4]))
        return val_b, grad_local / max(half, 1e-30)

    def value_range_bound(self):
        e = np.abs(self.coeffs)
        r = float(np.sum(e[:self.N_CENTERS]) + np.sum(e[self.N_CENTERS:]))
        return -r, r

    def gradient_bound_local(self):
        w = np.abs(self.coeffs[:self.N_CENTERS])
        p = self.coeffs[self.N_CENTERS:]
        return float(np.sum(w) * 135.0 / (64.0 * self.rho) + np.linalg.norm(p[1:4]))

    def meta_bytes(self):
        return struct.pack("<B", self.radius_index)

    @classmethod
    def from_meta(cls, meta):
        if len(meta) != 1:
            raise ValueError("invalid RBF metadata")
        return cls(int(meta[0]))

    def param_shapes(self):
        return [(self.N_COEFF,)]

    def param_arrays(self):
        return [self.coeffs.copy()]

    def set_param_arrays(self, arrays):
        a = np.asarray(arrays[0], dtype=np.float64).reshape(-1)
        if a.size != self.N_COEFF:
            raise ValueError("RBF expects 13 coefficients")
        self.coeffs = a.copy()

    def operation_counts(self):
        # measured average active centres is injected by experiment; default all 9
        return {"value_ops": 9 * 15 + 6, "gradient_ops": 9 * 15 + 9 * 8 + 6,
                "value_loads": self.N_COEFF, "gradient_loads": self.N_COEFF,
                "branches": "per-centre support mask (variable active count)",
                "register_class": "medium", "rho": self.rho, "centers": self.N_CENTERS}

    def details(self):
        return {"radius_index": self.radius_index, "radius": self.rho,
                "centers": self.N_CENTERS, "nonzero": int(np.sum(self.coeffs != 0.0))}


# ---------------------------------------------------------------------------
# Local tensor-train model (5^3 lattice sampled by the shared 5^3 training set)
# ---------------------------------------------------------------------------
def _tt_svd_rank(tensor: np.ndarray, r1: int, r2: int):
    T = np.asarray(tensor, dtype=np.float64)
    n = T.shape[0]
    X = T.reshape(n, n * n)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    r1 = int(min(r1, np.sum(S > 1e-13 * max(S[0], 1e-30)), n, n * n))
    r1 = max(1, r1)
    U1 = U[:, :r1]
    rem = (S[:r1, None] * Vt[:r1, :]).reshape(r1, n, n)
    X2 = rem.reshape(r1 * n, n)
    U2f, S2, Vt2 = np.linalg.svd(X2, full_matrices=False)
    r2 = int(min(r2, np.sum(S2 > 1e-13 * max(S2[0], 1e-30)), r1 * n, n))
    r2 = max(1, r2)
    U2 = U2f[:, :r2].reshape(r1, n, r2)
    U3 = (S2[:r2, None] * Vt2[:r2, :])  # (r2, n)
    return U1, U2, U3, r1, r2


def _tt_to_tensor(U1: np.ndarray, U2: np.ndarray, U3: np.ndarray) -> np.ndarray:
    return np.einsum("ia,ajb,bk->ijk", U1, U2, U3)


class TensorTrainModel(LocalModel):
    method_id = "tensor_train"
    GRID_AXIS = U_AXIS5
    MAX_RANK = 3

    def __init__(self, r1: int = 1, r2: int = 1, cores: Optional[List[np.ndarray]] = None):
        self.r1 = int(r1)
        self.r2 = int(r2)
        if self.r1 < 1 or self.r2 < 1 or self.r1 > 5 or self.r2 > 5:
            raise ValueError("invalid TT ranks")
        if cores is None:
            n = 5
            self.U1 = np.zeros((n, self.r1))
            self.U2 = np.zeros((self.r1, n, self.r2))
            self.U3 = np.zeros((self.r2, n))
        else:
            self.U1, self.U2, self.U3 = [np.asarray(c, dtype=np.float64).copy() for c in cores]
        self._validate_shapes()
        self._node_values = None

    def _validate_shapes(self):
        if self.U1.shape != (5, self.r1) or self.U2.shape != (self.r1, 5, self.r2) or self.U3.shape != (self.r2, 5):
            raise ValueError("TT core shape mismatch")

    @classmethod
    def fit(cls, u, values, target: float = 0.0015, max_rank: Optional[int] = None, **kwargs):
        u = _as_u(u)
        vals = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError("non-finite values")
        if vals.size != 125:
            raise ValueError("TT local model requires the shared 5^3 local lattice")
        T = vals.reshape(5, 5, 5)
        mr = cls.MAX_RANK if max_rank is None else int(max_rank)
        mr = max(1, min(mr, cls.MAX_RANK))
        best = None
        best_err = float("inf")
        for r in range(1, mr + 1):
            U1, U2, U3, r1, r2 = _tt_svd_rank(T, r, r)
            m = cls(r1, r2, [U1, U2, U3])
            rec = _tt_to_tensor(m.U1, m.U2, m.U3)
            err = float(np.max(np.abs(rec - T)))
            best, best_err = m, err
            if err <= target:
                return m
        return best

    @staticmethod
    def _interval_and_weights(u_vals: np.ndarray):
        # nodes at -1,-0.5,0,0.5,1 (spacing 0.5)
        n = 5
        N = u_vals.shape[0]
        W = np.zeros((N, n), dtype=np.float64)
        dW = np.zeros((N, n), dtype=np.float64)
        # clamp into last interval for u=1
        pos = (u_vals + 1.0) / 0.5
        i0 = np.clip(np.floor(pos).astype(np.int32), 0, n - 2)
        t = np.clip(pos - i0, 0.0, 1.0)
        rows = np.arange(N)
        W[rows, i0] = 1.0 - t
        W[rows, i0 + 1] = t
        dW[rows, i0] = -2.0
        dW[rows, i0 + 1] = 2.0
        return W, dW

    def value(self, u):
        u = _as_u(u)
        wx, _ = self._interval_and_weights(u[:, 0])
        wy, _ = self._interval_and_weights(u[:, 1])
        wz, _ = self._interval_and_weights(u[:, 2])
        A = wx @ self.U1  # N,r1
        B = np.einsum("nj,ajb->nab", wy, self.U2)
        Cm = wz @ self.U3.T  # N,r2
        return np.einsum("na,nab,nb->n", A, B, Cm)

    def gradient(self, u):
        u = _as_u(u)
        wx, dwx = self._interval_and_weights(u[:, 0])
        wy, dwy = self._interval_and_weights(u[:, 1])
        wz, dwz = self._interval_and_weights(u[:, 2])
        A = wx @ self.U1
        dA = dwx @ self.U1
        B = np.einsum("nj,ajb->nab", wy, self.U2)
        dB = np.einsum("nj,ajb->nab", dwy, self.U2)
        Cm = wz @ self.U3.T
        dCm = dwz @ self.U3.T
        g = np.empty((u.shape[0], 3), dtype=np.float64)
        g[:, 0] = np.einsum("na,nab,nb->n", dA, B, Cm)
        g[:, 1] = np.einsum("na,nab,nb->n", A, dB, Cm)
        g[:, 2] = np.einsum("na,nab,nb->n", A, B, dCm)
        return g

    def node_values(self):
        if self._node_values is None:
            self._node_values = _tt_to_tensor(self.U1, self.U2, self.U3)
        return self._node_values

    def quantization_grad_value_bounds(self, err_arrays, half):
        # err arrays flattened cores; propagate interval error upper bounds.
        e = np.abs(np.concatenate([np.asarray(a, dtype=np.float64).reshape(-1) for a in err_arrays]))
        ne1 = 5 * self.r1
        ne2 = self.r1 * 5 * self.r2
        e1 = e[:ne1].reshape(5, self.r1)
        e2 = e[ne1:ne1 + ne2].reshape(self.r1, 5, self.r2)
        e3 = e[ne1 + ne2:].reshape(self.r2, 5)
        # Bound |T_perturbed - T_decoded| at every node using an interval contraction.
        absU = np.abs(self.U1)
        absV = np.abs(self.U2)
        absW = np.abs(self.U3)
        # upper tensor = contraction of (abs+e) minus abs contraction per term
        # compute total upper product and base abs product
        Tbase = np.einsum("ia,ajb,bk->ijk", absU, absV, absW)
        Tup = np.einsum("ia,ajb,bk->ijk", absU + e1, absV + e2, absW + e3)
        node_err = np.maximum(Tup - Tbase, 0.0)
        E = float(np.max(node_err))
        # multilinear derivative sensitivity bound: node error -> local derivative <= 4E per axis
        grad_local_bound = math.sqrt(3.0) * (2.0 * E / 0.5)
        return float(E), float(grad_local_bound / max(half, 1e-30))

    def value_range_bound(self):
        nodes = self.node_values()
        return float(np.min(nodes)), float(np.max(nodes))

    def gradient_bound_local(self):
        nodes = self.node_values()
        # spacing 0.5; max adjacent difference along each axis
        dx = np.max(np.abs(np.diff(nodes, axis=0))) / 0.5
        dy = np.max(np.abs(np.diff(nodes, axis=1))) / 0.5
        dz = np.max(np.abs(np.diff(nodes, axis=2))) / 0.5
        return float(math.sqrt(float(dx) ** 2 + float(dy) ** 2 + float(dz) ** 2))

    def meta_bytes(self):
        return struct.pack("<BB", self.r1, self.r2)

    @classmethod
    def from_meta(cls, meta):
        if len(meta) != 2:
            raise ValueError("invalid TT meta")
        return cls(int(meta[0]), int(meta[1]))

    def param_shapes(self):
        return [(5 * self.r1,), (self.r1 * 5 * self.r2,), (self.r2 * 5,)]

    def param_arrays(self):
        return [self.U1.reshape(-1).copy(), self.U2.reshape(-1).copy(), self.U3.reshape(-1).copy()]

    def set_param_arrays(self, arrays):
        if len(arrays) != 3:
            raise ValueError("TT expects three cores")
        a, b, c = [np.asarray(x, dtype=np.float64).reshape(-1) for x in arrays]
        if a.size != 5 * self.r1 or b.size != self.r1 * 5 * self.r2 or c.size != self.r2 * 5:
            raise ValueError("TT core size mismatch")
        self.U1 = a.reshape(5, self.r1)
        self.U2 = b.reshape(self.r1, 5, self.r2)
        self.U3 = c.reshape(self.r2, 5)
        self._node_values = None

    def operation_counts(self):
        r1, r2 = self.r1, self.r2
        val_ops = int(round(3 * (r1 + 2 * r1 * r2 + r2)))
        grad_ops = int(round(3 * val_ops))
        loads = 2 * (r1 + r1 * r2 + r2)
        return {"value_ops": val_ops, "gradient_ops": grad_ops,
                "value_loads": int(loads), "gradient_loads": int(loads),
                "branches": "bounded rank loops (r1,r2); active-interval 2 nodes/axis",
                "register_class": "medium", "r1": r1, "r2": r2}

    def details(self):
        return {"r1": self.r1, "r2": self.r2,
                "params": int(5 * self.r1 + self.r1 * 5 * self.r2 + self.r2 * 5),
                "nonzero": int(np.sum(self.param_arrays()[0] != 0) +
                               np.sum(self.param_arrays()[1] != 0) +
                               np.sum(self.param_arrays()[2] != 0))}


# ---------------------------------------------------------------------------
# Registry / method dispatch
# ---------------------------------------------------------------------------
MODEL_CLASSES: Dict[str, type] = {
    "constant": ConstantModel,
    "linear": LinearModel,
    "quadratic": QuadraticModel,
    "parent_quadratic": QuadraticModel,  # role handled at asset level
    "chebyshev": ChebyshevModel,
    "legendre": LegendreModel,
    "bernstein": BernsteinModel,
    "hermite_shared": HermiteSharedModel,
    "hermite_tricubic": HermiteTricubicModel,
    "wendland_rbf": WendlandRBFModel,
    "tensor_train": TensorTrainModel,
}

METHOD_IDS = list(MODEL_CLASSES.keys())
METHOD_ORDER = [
    "constant", "linear", "quadratic", "parent_quadratic",
    "hermite_shared", "hermite_tricubic", "chebyshev", "legendre",
    "bernstein", "wendland_rbf", "tensor_train",
]
METHOD_ID_NUM = {m: i for i, m in enumerate(METHOD_ORDER)}
METHOD_NUM_ID = {i: m for i, m in enumerate(METHOD_ORDER)}


def make_empty_model(method: str, meta: bytes) -> LocalModel:
    cls = MODEL_CLASSES[method]
    return cls.from_meta(meta)


def fit_model(method: str, u: np.ndarray, values: np.ndarray, **kwargs) -> LocalModel:
    if method not in MODEL_CLASSES:
        raise ValueError(f"unknown model method {method}")
    cls = MODEL_CLASSES[method]
    if method == "hermite_shared":
        # shared model fitting is normally done at asset level; model-level
        # fallback supports the common interface on the 5^3 lattice.
        return cls.fit(u, values, **kwargs)
    return cls.fit(u, values, **kwargs)


def method_family(method: str) -> str:
    if method in ("constant", "linear", "quadratic", "parent_quadratic"):
        return "baseline"
    if method.startswith("hermite"):
        return "hermite"
    if method in ("chebyshev", "legendre"):
        return "spectral_polynomial"
    if method == "bernstein":
        return "bernstein"
    if method == "wendland_rbf":
        return "compact_rbf"
    if method == "tensor_train":
        return "low_rank_tensor"
    return "other"
