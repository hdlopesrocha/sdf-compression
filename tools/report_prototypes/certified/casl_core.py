#!/usr/bin/env python3
"""Core numerical/certificate utilities for the CASL report prototype.

This module is deliberately small and self-contained (NumPy + stdlib only).
All interval operations round outward with math.nextafter.  All polynomial
bounds use the stored double-precision (decoded FP32 quantized) coefficients;
the certificate therefore applies to the exact exported model evaluated in real
arithmetic, with the usual caveat that GPU binary32 arithmetic is a separate
precision tier (see RESULTS.md).
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

INF = float("inf")


def _dn(x: float) -> float:
    return math.nextafter(float(x), -INF)


def _up(x: float) -> float:
    return math.nextafter(float(x), INF)


class Interval:
    """Closed real interval with outward-rounded arithmetic."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo: float, hi: float | None = None):
        if hi is None:
            hi = lo
        if lo > hi:
            raise ValueError(f"invalid interval [{lo}, {hi}]")
        self.lo = float(lo)
        self.hi = float(hi)

    def __repr__(self) -> str:
        return f"[{self.lo:.6g}, {self.hi:.6g}]"

    @staticmethod
    def _coerce(x) -> "Interval":
        return x if isinstance(x, Interval) else Interval(float(x))

    def __add__(self, other) -> "Interval":
        o = self._coerce(other)
        return Interval(_dn(self.lo + o.lo), _up(self.hi + o.hi))

    __radd__ = __add__

    def __sub__(self, other) -> "Interval":
        o = self._coerce(other)
        return Interval(_dn(self.lo - o.hi), _up(self.hi - o.lo))

    def __rsub__(self, other) -> "Interval":
        o = self._coerce(other)
        return Interval(_dn(o.lo - self.hi), _up(o.hi - self.lo))

    def __neg__(self) -> "Interval":
        return Interval(-self.hi, -self.lo)

    def __mul__(self, other) -> "Interval":
        o = self._coerce(other)
        p = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return Interval(_dn(min(p)), _up(max(p)))

    __rmul__ = __mul__

    def square(self) -> "Interval":
        a, b = self.lo, self.hi
        if a >= 0.0:
            return Interval(_dn(a * a), _up(b * b))
        if b <= 0.0:
            return Interval(_dn(b * b), _up(a * a))
        return Interval(0.0, _up(max(a * a, b * b)))

    def sqrt(self) -> "Interval":
        if self.hi < 0.0:
            raise ValueError("sqrt of strictly negative interval")
        lo = 0.0 if self.lo <= 0.0 else _dn(math.sqrt(self.lo))
        hi = _up(math.sqrt(max(0.0, self.hi)))
        return Interval(lo, hi)

    def abs(self) -> "Interval":
        if self.lo >= 0.0:
            return self
        if self.hi <= 0.0:
            return Interval(-self.hi, -self.lo)
        return Interval(0.0, max(-self.lo, self.hi))

    def __truediv__(self, other) -> "Interval":
        o = self._coerce(other)
        if o.lo <= 0.0 <= o.hi:
            raise ZeroDivisionError("interval division through zero")
        inv = Interval(_dn(1.0 / o.hi), _up(1.0 / o.lo)) if o.lo > 0 else Interval(
            _dn(1.0 / o.hi), _up(1.0 / o.lo)
        )
        return self * inv

    def mag(self) -> float:
        return max(abs(self.lo), abs(self.hi))


def iabs(x: Interval) -> Interval:
    return x.abs()


def imax(a: Interval, b: Interval) -> Interval:
    return Interval(max(a.lo, b.lo), max(a.hi, b.hi))


def imin(a: Interval, b: Interval) -> Interval:
    return Interval(min(a.lo, b.lo), min(a.hi, b.hi))


def isqrt(x: Interval) -> Interval:
    return x.sqrt()


# ---------------------------------------------------------------------------
# Local polynomial models (same tensor basis as RecursiveBuilder/SelfOptimizing)
# ---------------------------------------------------------------------------

QUAD_TERMS = 10


def lattice_points(n: int = 5) -> np.ndarray:
    """n^3 normalized lattice points in [-1,1]^3, shape (n^3,3)."""
    axis = np.linspace(-1.0, 1.0, n)
    gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)


def poly_basis(u: np.ndarray, degree: int = 2) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    cols = [np.ones_like(x)]
    if degree >= 1:
        cols += [x, y, z]
    if degree >= 2:
        cols += [x * x, x * y, x * z, y * y, y * z, z * z]
    return np.stack(cols, axis=-1)


def eval_poly_u(coeffs: np.ndarray, u: np.ndarray) -> np.ndarray:
    deg = 0 if len(coeffs) == 1 else (1 if len(coeffs) == 4 else 2)
    return poly_basis(u, deg) @ np.asarray(coeffs, dtype=np.float64)


def fit_poly_local(values: np.ndarray, degree: int, n: int = 5) -> np.ndarray:
    """Least-squares fit of a local polynomial on the n^3 builder lattice."""
    U = lattice_points(n)
    A = poly_basis(U, degree)
    raw, *_ = np.linalg.lstsq(A, np.asarray(values, dtype=np.float64), rcond=None)
    return raw


def quantize_coeffs(raw: np.ndarray, bits: int = 16):
    """Reproduce the builder's 16/8-bit coefficient quantization.

    Returns decoded float64 coefficients (exact values of the stored float32
    decoded coefficients), plus metadata used for the quantization audit.
    """
    raw32 = np.asarray(raw, dtype=np.float32)
    if bits == 32:
        dec = raw32.astype(np.float64)
        return dec, {"bits": 32, "step": 1.0, "qmax": 1, "maxabs": float(np.max(np.abs(raw32))), "q": None}
    qmax = 32767 if bits == 16 else 127
    maxabs = float(np.max(np.abs(raw32)))
    if maxabs > 1e-8:
        step = np.float32(maxabs / float(qmax))
    else:
        step = np.float32(1.0)
    ratio = raw32 / step
    q = np.clip(np.rint(ratio), -qmax, qmax).astype(np.int32)
    dec32 = q.astype(np.float32) * step
    dec = dec32.astype(np.float64)
    return dec, {"bits": bits, "step": float(step), "qmax": qmax, "maxabs": maxabs, "q": q}


def quantization_budget(meta: dict, degree: int) -> float:
    """Analytic bound on max |p_raw - p_stored| for coefficient quantization."""
    if meta["bits"] == 32:
        return 0.0
    step = meta["step"]
    nterms = (1, 4, 10)[degree]
    eps = 2.0 ** -24
    # Coverage of max(|coeff|), coefficient rounding, and float32 q*step rounding.
    per_coeff = 0.501 * step + 8.0 * eps * (meta["maxabs"] + step)
    return float(per_coeff * nterms)


def poly_grad_world_bound(coeffs: np.ndarray, half: float) -> float:
    """Exact max ||grad F|| over the local cube [-1,1]^3 (world units).

    F is at most quadratic; its gradient is affine, and the maximum norm of an
    affine map over a box is attained at a vertex.
    """
    c = np.asarray(coeffs, dtype=np.float64)
    if len(c) == 1:
        return 0.0
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
    if len(c) == 4:
        g = np.tile(c[1:4], (8, 1))
    else:
        x, y, z = corners[:, 0], corners[:, 1], corners[:, 2]
        gx = c[1] + 2 * c[4] * x + c[5] * y + c[6] * z
        gy = c[2] + c[5] * x + 2 * c[7] * y + c[8] * z
        gz = c[3] + c[6] * x + c[8] * y + 2 * c[9] * z
        g = np.stack([gx, gy, gz], axis=-1)
    return float(np.max(np.linalg.norm(g, axis=-1)) / max(half, 1e-30))


def eval_poly_world(coeffs: np.ndarray, center: np.ndarray, half: float, pts: np.ndarray) -> np.ndarray:
    u = (np.asarray(pts, dtype=np.float64) - np.asarray(center, dtype=np.float64)) / half
    return eval_poly_u(coeffs, u)


def poly_interval_quad(coeffs: np.ndarray, ux: Interval, uy: Interval, uz: Interval) -> Interval:
    c = [Interval(float(v)) for v in coeffs]
    if len(c) == 1:
        return c[0]
    if len(c) == 4:
        return c[0] + c[1] * ux + c[2] * uy + c[3] * uz
    return (
        c[0]
        + c[1] * ux
        + c[2] * uy
        + c[3] * uz
        + c[4] * ux.square()
        + c[5] * ux * uy
        + c[6] * ux * uz
        + c[7] * uy.square()
        + c[8] * uy * uz
        + c[9] * uz.square()
    )


# ---------------------------------------------------------------------------
# Bernstein bounds
# ---------------------------------------------------------------------------
# Matrices map monomial coefficients on t in [0,1] (k=0,1,2) to degree-2
# Bernstein coefficients (j=0,1,2).  All entries are exactly representable
# dyadic rationals.
MONO2_TO_BERN2 = np.array(
    [[1.0, 0.0, 0.0], [1.0, 0.5, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64
)
# Degree-1 Bernstein -> degree-2 Bernstein elevation on [0,1].
BERN1_TO_BERN2 = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=np.float64)


def quad_coeffs_to_power_array(coeffs: np.ndarray) -> np.ndarray:
    c = np.asarray(coeffs, dtype=np.float64)
    P = np.zeros((3, 3, 3), dtype=np.float64)
    P[0, 0, 0] = c[0]
    if len(c) >= 4:
        P[1, 0, 0] = c[1]
        P[0, 1, 0] = c[2]
        P[0, 0, 1] = c[3]
    if len(c) >= 10:
        P[2, 0, 0] = c[4]
        P[1, 1, 0] = c[5]
        P[1, 0, 1] = c[6]
        P[0, 2, 0] = c[7]
        P[0, 1, 1] = c[8]
        P[0, 0, 2] = c[9]
    return P


def affine_substitute_power(P: np.ndarray, a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    """Substitute u_i = a_i + b_i t_i into a degree<=2 tensor polynomial."""
    Q = np.asarray(P, dtype=np.float64)
    for axis in range(3):
        ai, bi = float(a[axis]), float(b[axis])
        # M[j,k] gives t^k coefficient for u^k, k=0..2, j=0..2
        M = np.array(
            [[1.0, ai, ai * ai], [0.0, bi, 2.0 * ai * bi], [0.0, 0.0, bi * bi]], dtype=np.float64
        )
        Q = np.moveaxis(Q, axis, 0)
        Q = np.tensordot(M, Q, axes=([1], [0]))
        Q = np.moveaxis(Q, 0, axis)
    return Q


def power_to_bernstein2(P: np.ndarray) -> np.ndarray:
    B = np.asarray(P, dtype=np.float64)
    for axis in range(3):
        B = np.moveaxis(B, axis, 0)
        B = np.tensordot(MONO2_TO_BERN2, B, axes=([1], [0]))
        B = np.moveaxis(B, 0, axis)
    return B


def float_rounding_pad(terms: np.ndarray, n_ops: int = 40) -> float:
    """Conservative float64 forward-error pad for a small linear transform."""
    s = float(np.sum(np.abs(terms)))
    eps = 2.0 ** -53
    return n_ops * eps * (s + 1.0)


def poly_bernstein_affine(coeffs: np.ndarray, a: Sequence[float], b: Sequence[float]):
    """Degree-2 Bernstein coefficients of p(a + b*t) on t in [0,1]^3."""
    P = quad_coeffs_to_power_array(coeffs)
    Q = affine_substitute_power(P, a, b)
    B = power_to_bernstein2(Q)
    pad = float_rounding_pad(B)
    return B, pad


def poly_vs_poly_bernstein_bound(
    coeffs_model: np.ndarray,
    coeffs_ref: np.ndarray,
    a: Sequence[float],
    b: Sequence[float],
) -> float:
    """Certified max |model - ref| on u = a + b*t, t in [0,1]^3."""
    Bm, padm = poly_bernstein_affine(coeffs_model, a, b)
    Br, padr = poly_bernstein_affine(coeffs_ref, a, b)
    D = Bm - Br
    # |e| <= max(|min D coeff|, |max D coeff|) for the convex-hull enclosure.
    bound = max(abs(float(np.min(D))), abs(float(np.max(D))))
    return bound + padm + padr + float_rounding_pad(D, 20)


def elevate_trilinear_corners(corners_222: np.ndarray) -> np.ndarray:
    """Elevate degree-1 x degree-1 x degree-1 tensor Bernstein corners to degree 2."""
    V = np.asarray(corners_222, dtype=np.float64)
    for axis in range(3):
        V = np.moveaxis(V, axis, 0)
        V = np.tensordot(BERN1_TO_BERN2, V, axes=([1], [0]))
        V = np.moveaxis(V, 0, axis)
    return V


def poly_vs_trilinear_interval_bound(
    poly_coeffs: np.ndarray,
    grid: np.ndarray,
    i0: int,
    j0: int,
    k0: int,
    k_span: int,
) -> float:
    """Conservative |poly - trilinear| via interval arithmetic on aligned subcells.

    The polynomial is evaluated by interval arithmetic in node-local coordinates;
    trilinear range on a grid subcell is the interval hull of its 8 vertices
    (a multilinear function attains extrema at vertices).
    """
    b_axis = 2.0 / float(k_span)
    bound = 0.0
    for ox in range(k_span):
        ax = -1.0 + 2.0 * ox / k_span
        ux = Interval(ax, ax + b_axis)
        for oy in range(k_span):
            ay = -1.0 + 2.0 * oy / k_span
            uy = Interval(ay, ay + b_axis)
            for oz in range(k_span):
                az = -1.0 + 2.0 * oz / k_span
                uz = Interval(az, az + b_axis)
                pI = poly_interval_quad(poly_coeffs, ux, uy, uz)
                corners = grid[i0 + ox:i0 + ox + 2, j0 + oy:j0 + oy + 2, k0 + oz:k0 + oz + 2]
                dI = Interval(float(np.min(corners)), float(np.max(corners)))
                eI = pI - dI
                if eI.mag() > bound:
                    bound = eI.mag()
    return float(bound)


def poly_vs_trilinear_bernstein_bound(
    poly_coeffs: np.ndarray,
    grid: np.ndarray,
    i0: int,
    j0: int,
    k0: int,
    k_span: int,
) -> float:
    """Certified max |poly - trilinear| on an aligned k_span^3 node block.

    `grid` is indexed [x,y,z]; i0,j0,k0 are the node's lower grid vertex indices.
    The node local coordinate u in [-1,1]^3 covers the block.  Every subcell is
    certified separately with the degree-2 Bernstein difference enclosure; the
    max over all subcell coefficient magnitudes is a valid global bound.
    """
    b_axis = 2.0 / float(k_span)
    bound = 0.0
    for ox in range(k_span):
        ax = -1.0 + 2.0 * ox / k_span
        for oy in range(k_span):
            ay = -1.0 + 2.0 * oy / k_span
            for oz in range(k_span):
                az = -1.0 + 2.0 * oz / k_span
                Bm, padm = poly_bernstein_affine(poly_coeffs, (ax, ay, az), (b_axis, b_axis, b_axis))
                ix, iy, iz = i0 + ox, j0 + oy, k0 + oz
                corners = grid[ix:ix + 2, iy:iy + 2, iz:iz + 2]
                Vt = elevate_trilinear_corners(corners)
                D = Bm - Vt
                pad = padm + float_rounding_pad(Vt) + float_rounding_pad(D, 20)
                b = max(abs(float(np.min(D))), abs(float(np.max(D)))) + pad
                if b > bound:
                    bound = b
    return bound


# ---------------------------------------------------------------------------
# Analytic synthetic SDF shapes (all exact 1-Lipschitz in exact arithmetic)
# ---------------------------------------------------------------------------

@dataclass
class AnalyticShape:
    kind: str
    params: dict

    def eval_np(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64)
        if self.kind == "sphere":
            c = np.asarray(self.params["center"], dtype=np.float64)
            return np.linalg.norm(p - c, axis=-1) - self.params["radius"]
        if self.kind == "plane":
            n = np.asarray(self.params["normal"], dtype=np.float64)
            n = n / np.linalg.norm(n)
            return p @ n - self.params["offset"]
        if self.kind == "box":
            c = np.asarray(self.params["center"], dtype=np.float64)
            b = np.asarray(self.params["half"], dtype=np.float64)
            q = np.abs(p - c) - b
            outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
            inside = np.minimum(np.max(q, axis=-1), 0.0)
            return outside + inside
        if self.kind == "torus":
            R, r = self.params["R"], self.params["r"]
            x, y, z = p[..., 0], p[..., 1], p[..., 2]
            q = np.sqrt(x * x + z * z) - R
            return np.sqrt(q * q + y * y) - r
        raise ValueError(self.kind)

    def eval_interval(self, X: Interval, Y: Interval, Z: Interval) -> Interval:
        if self.kind == "sphere":
            cx, cy, cz = self.params["center"]
            dx, dy, dz = X - Interval(cx), Y - Interval(cy), Z - Interval(cz)
            return (dx.square() + dy.square() + dz.square()).sqrt() - Interval(self.params["radius"])
        if self.kind == "plane":
            n = np.asarray(self.params["normal"], dtype=np.float64)
            n = n / np.linalg.norm(n)
            return Interval(float(n[0])) * X + Interval(float(n[1])) * Y + Interval(float(n[2])) * Z - Interval(self.params["offset"])
        if self.kind == "box":
            cx, cy, cz = self.params["center"]
            bx, by, bz = self.params["half"]
            qx = (X - Interval(cx)).abs() - Interval(bx)
            qy = (Y - Interval(cy)).abs() - Interval(by)
            qz = (Z - Interval(cz)).abs() - Interval(bz)
            zero = Interval(0.0)
            sx, sy, sz = imax(qx, zero), imax(qy, zero), imax(qz, zero)
            outside = (sx.square() + sy.square() + sz.square()).sqrt()
            inside = imin(imax(qx, imax(qy, qz)), zero)
            return outside + inside
        if self.kind == "torus":
            R, r = self.params["R"], self.params["r"]
            radial = (X.square() + Z.square()).sqrt()
            q = radial - Interval(R)
            return (q.square() + Y.square()).sqrt() - Interval(r)
        raise ValueError(self.kind)

    def lip_const(self) -> float:
        return 1.0

    def poly_ref_local_coeffs(self) -> np.ndarray | None:
        """Exact linear polynomial coeffs in a node local frame are added by caller for plane."""
        return None


def analytic_poly_coeffs_in_frame(shape: AnalyticShape, center: np.ndarray, half: float) -> np.ndarray | None:
    """Return exact local quadratic coeffs for a plane, else None."""
    if shape.kind != "plane":
        return None
    n = np.asarray(shape.params["normal"], dtype=np.float64)
    n = n / np.linalg.norm(n)
    d = float(shape.params["offset"])
    c0 = float(np.dot(n, center) - d)
    return np.array([c0, half * n[0], half * n[1], half * n[2]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Trilinear grid model (rabbit reference)
# ---------------------------------------------------------------------------

class TrilinearGrid:
    """Trilinear SDF grid decoded from a .sdfc dense field payload."""

    def __init__(self, grid_xyz: np.ndarray, gmin: Sequence[float], gmax: Sequence[float], meta: dict | None = None):
        self.grid = np.asarray(grid_xyz, dtype=np.float64)  # indexed [x,y,z]
        self.gmin = np.asarray(gmin, dtype=np.float64)
        self.gmax = np.asarray(gmax, dtype=np.float64)
        self.dim = self.grid.shape[0]
        self.h = (self.gmax - self.gmin) / float(self.dim - 1)
        self.meta = meta or {}

    def eval_np(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64)
        rel = (p - self.gmin) / (self.gmax - self.gmin)
        rel = np.clip(rel, 0.0, 1.0)
        fc = rel * float(self.dim - 1)
        i0 = np.floor(fc).astype(np.int64)
        i0 = np.clip(i0, 0, self.dim - 2)
        f = fc - i0
        x0, y0, z0 = i0[..., 0], i0[..., 1], i0[..., 2]
        fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
        g = self.grid
        c000 = g[x0, y0, z0]
        c100 = g[x0 + 1, y0, z0]
        c010 = g[x0, y0 + 1, z0]
        c110 = g[x0 + 1, y0 + 1, z0]
        c001 = g[x0, y0, z0 + 1]
        c101 = g[x0 + 1, y0, z0 + 1]
        c011 = g[x0, y0 + 1, z0 + 1]
        c111 = g[x0 + 1, y0 + 1, z0 + 1]
        c00 = c000 * (1 - fx) + c100 * fx
        c10 = c010 * (1 - fx) + c110 * fx
        c01 = c001 * (1 - fx) + c101 * fx
        c11 = c011 * (1 - fx) + c111 * fx
        c0 = c00 * (1 - fy) + c10 * fy
        c1 = c01 * (1 - fy) + c11 * fy
        return c0 * (1 - fz) + c1 * fz

    def exact_lipschitz_bound(self) -> float:
        """Sound upper bound on ||grad D_h|| from grid edge differences."""
        g = self.grid
        hx, hy, hz = self.h
        max_dx = float(np.max(np.abs(np.diff(g, axis=0)))) / hx
        max_dy = float(np.max(np.abs(np.diff(g, axis=1)))) / hy
        max_dz = float(np.max(np.abs(np.diff(g, axis=2)))) / hz
        return math.sqrt(max_dx * max_dx + max_dy * max_dy + max_dz * max_dz)

    def cell_center_half(self, i0: int, j0: int, k0: int, k_span: int):
        p0 = self.gmin + np.array([i0, j0, k0], dtype=np.float64) * self.h
        p1 = self.gmin + np.array([i0 + k_span, j0 + k_span, k0 + k_span], dtype=np.float64) * self.h
        return (p0 + p1) * 0.5, float(0.5 * k_span * self.h[0])

    def grid_sample_at(self, pts: np.ndarray) -> np.ndarray:
        return self.eval_np(pts)


def decode_sdfc_sections(path: str) -> dict:
    """Return section tag -> (version, payload bytes) and header info."""
    raw = open(path, "rb").read()
    if raw[:4] != b"SDFC":
        raise ValueError("bad magic")
    version = struct.unpack_from("<I", raw, 4)[0]
    pos = 20
    sections = {}
    while pos + 16 <= len(raw):
        tagv, ver, ln = struct.unpack_from("<IIQ", raw, pos)
        tag = struct.pack(">I", tagv).decode("latin1")
        payload = raw[pos + 16: pos + 16 + ln]
        sections[tag] = (ver, payload)
        pos += 16 + ln
        if tag == "END!":
            break
    return {"version": version, "size": len(raw), "sections": sections}


def decode_dense_rabbit_grid(path: str) -> TrilinearGrid:
    """Decode dense FP32 (evaluator 1) or FP16 (evaluator 2) FLDD grid."""
    asset = decode_sdfc_sections(path)
    ver, f = asset["sections"]["FLDD"]
    off = 0

    def rd(fmt):
        nonlocal off
        sz = struct.calcsize("<" + fmt)
        v = struct.unpack_from("<" + fmt, f, off)
        off += sz
        return v if len(v) > 1 else v[0]

    alg = rd("I")
    etype = rd("I")
    dim = rd("i")
    gmin = rd("3f")
    gmax = rd("3f")
    bandW = rd("f")
    bandB = rd("i")
    bricks = rd("i")
    wlev = rd("i")
    wthr = rd("f")
    keptB = rd("Q")
    keptD = rd("Q")
    stored = rd("Q")
    runtime = rd("Q")
    zlib_mode = rd("I")
    gpu_words = rd("I")
    header_words = rd("I")
    hdr = struct.unpack_from("<16I", f, off)
    off += 64
    payload = f[off:]
    if zlib_mode:
        raise NotImplementedError("zlib FLDD not needed for rabbit dense grids")
    if etype == 1:
        arr = np.frombuffer(payload, dtype="<f4", count=dim ** 3).astype(np.float64)
        dtype = "fp32"
    elif etype == 2:
        arr = np.frombuffer(payload, dtype="<f2", count=dim ** 3).astype(np.float64)
        dtype = "fp16"
    else:
        raise ValueError(f"unsupported evaluator type {etype}")
    # Raw order is x + dim*(y + dim*z): reshape [z,y,x], transpose to [x,y,z].
    grid = arr.reshape((dim, dim, dim)).transpose(2, 1, 0).copy()
    meta = {
        "path": path,
        "asset_bytes": asset["size"],
        "algorithm_id": int(alg),
        "evaluator_type": int(etype),
        "dtype": dtype,
        "dim": int(dim),
        "gmin": list(map(float, gmin)),
        "gmax": list(map(float, gmax)),
        "fl_dd_header": list(map(int, hdr)),
        "stored_field_bytes": int(stored),
        "runtime_field_bytes": int(runtime),
        "gpu_words": int(gpu_words),
        "h": [float(x) for x in ((np.array(gmax) - np.array(gmin)) / (dim - 1))],
    }
    return TrilinearGrid(grid, gmin, gmax, meta)


# ---------------------------------------------------------------------------
# Covering-radius / Lipschitz constants
# ---------------------------------------------------------------------------

def covering_radius(half: float, n_lattice: int) -> float:
    """Exact covering radius of the n^3 lattice spanning [-half,half]^3."""
    # Spacing is 2*half/(n-1); a cube cell has half-diagonal sqrt(3)/2 of spacing.
    return math.sqrt(3.0) * half / float(n_lattice - 1)


def legacy_cover_ratio(n_lattice: int = 5) -> float:
    """The constant used in RecursiveBuilder/SelfOptimizingBuilder (half true)."""
    return 0.8660254037844386 / float(n_lattice - 1)


def graded_cover_ratio(n_lattice: int = 5) -> float:
    """True covering radius / half = sqrt(3)/(n-1)."""
    return math.sqrt(3.0) / float(n_lattice - 1)


def lipschitz_covering_bound(
    emp_error: float,
    l_ref: float,
    l_model: float,
    half: float,
    n_lattice: int = 5,
    use_true_radius: bool = True,
    floor: float = 1e-4,
) -> float:
    r = covering_radius(half, n_lattice) if use_true_radius else legacy_cover_ratio(n_lattice) * half
    return float(emp_error + (l_ref + l_model) * r + floor)


# ---------------------------------------------------------------------------
# Local model certificate methods
# ---------------------------------------------------------------------------

def dense_error(
    model_coeffs: np.ndarray,
    center: np.ndarray,
    half: float,
    ref_eval: Callable[[np.ndarray], np.ndarray],
    n: int = 17,
) -> float:
    """Dense sampled max error (empirical high-resolution reference, not exact)."""
    axis = np.linspace(-1.0, 1.0, n)
    ux, uy, uz = np.meshgrid(axis, axis, axis, indexing="ij")
    u = np.stack([ux.ravel(), uy.ravel(), uz.ravel()], axis=-1)
    pts = np.asarray(center, dtype=np.float64) + half * u
    rv = ref_eval(pts)
    mv = eval_poly_u(model_coeffs, u)
    return float(np.max(np.abs(mv - rv)))


def interval_subdiv_bound(
    model_coeffs: np.ndarray,
    shape: AnalyticShape,
    center: np.ndarray,
    half: float,
    m: int = 4,
) -> float:
    """Certified |poly - analytic SDF| via uniform m^3 interval subdivision."""
    mx = 0.0
    # Subdivide local u in [-1,1]^3 into m intervals per axis.
    edges = np.linspace(-1.0, 1.0, m + 1)
    for ix in range(m):
        ux = Interval(float(edges[ix]), float(edges[ix + 1]))
        # World bounds: center + half * u
        Xw = Interval(float(center[0])) + Interval(float(half)) * ux
        for iy in range(m):
            uy = Interval(float(edges[iy]), float(edges[iy + 1]))
            Yw = Interval(float(center[1])) + Interval(float(half)) * uy
            for iz in range(m):
                uz = Interval(float(edges[iz]), float(edges[iz + 1]))
                Zw = Interval(float(center[2])) + Interval(float(half)) * uz
                pI = poly_interval_quad(model_coeffs, ux, uy, uz)
                dI = shape.eval_interval(Xw, Yw, Zw)
                eI = pI - dI
                v = eI.mag()
                if v > mx:
                    mx = v
    return float(mx)


def plane_bernstein_bound(
    model_coeffs: np.ndarray,
    ref_coeffs: np.ndarray,
    subdiv: int = 2,
) -> float:
    """Certified |poly - linear plane| using Bernstein difference on subcells."""
    bound = 0.0
    edges = np.linspace(-1.0, 1.0, subdiv + 1)
    for ix in range(subdiv):
        ax, bx = float(edges[ix]), float(edges[ix + 1] - edges[ix])
        for iy in range(subdiv):
            ay, by = float(edges[iy]), float(edges[iy + 1] - edges[iy])
            for iz in range(subdiv):
                az, bz = float(edges[iz]), float(edges[iz + 1] - edges[iz])
                b = poly_vs_poly_bernstein_bound(model_coeffs, ref_coeffs, (ax, ay, az), (bx, by, bz))
                bound = max(bound, b)
    return float(bound)


# ---------------------------------------------------------------------------
# Certificate record packing (CASL compact/full layouts)
# ---------------------------------------------------------------------------

CERT_STATUS = {
    "PROVEN": 1,
    "CONSERVATIVE_ASSUMED": 2,
    "EMPIRICAL": 3,
    "UNSUPPORTED": 4,
}
CERT_METHOD = {
    "interval_subdiv": 1,
    "bernstein": 2,
    "lipschitz_covering": 3,
    "analytic": 4,
    "empirical": 5,
}
SIGN_UNKNOWN = 0
SIGN_OUTSIDE_BAND = 1
PRECISION_REAL_STORED = 1


def pack_runtime(status: int, method: int, eps: float, lip: float, sign_margin: float = 0.0) -> bytes:
    # 16 bytes: status, method, sign class, precision | eps, L, sign_margin
    return struct.pack(
        "<BBBBfff", status, method, SIGN_UNKNOWN, PRECISION_REAL_STORED, float(eps), float(lip), float(sign_margin)
    )


def pack_indexed(
    status: int, method: int, node_id: int, eps: float, lip: float, eps_quant: float = 0.0, eps_ref: float = 0.0
) -> bytes:
    # 24 bytes: 4 bytes tags + node id + 4 floats
    return struct.pack(
        "<BBBBIffff",
        status,
        method,
        SIGN_UNKNOWN,
        PRECISION_REAL_STORED,
        int(node_id),
        float(eps),
        float(lip),
        float(eps_quant),
        float(eps_ref),
    )


def pack_full(
    status: int,
    method: int,
    node_id: int,
    eps: float,
    lip: float,
    eps_quant: float,
    eps_ref: float,
    domain_min: Sequence[float],
    domain_max: Sequence[float],
) -> bytes:
    # 48 bytes: 8 bytes tags/id + 4 floats + 6 domain floats
    return struct.pack(
        "<BBBBIffffffffff",
        status,
        method,
        SIGN_UNKNOWN,
        PRECISION_REAL_STORED,
        int(node_id),
        float(eps),
        float(lip),
        float(eps_quant),
        float(eps_ref),
        float(domain_min[0]),
        float(domain_min[1]),
        float(domain_min[2]),
        float(domain_max[0]),
        float(domain_max[1]),
        float(domain_max[2]),
    )


def ceil_f32(x: float) -> float:
    """Outward-round a nonnegative bound to FP32 if it must be serialized as f32."""
    v = np.float32(max(0.0, float(x)))
    if float(v) < float(x):
        v = np.nextafter(v, np.float32(np.inf))
    return float(v)


def cert_record_class_bytes() -> dict:
    return {
        "runtime": struct.calcsize("<BBBBfff"),
        "indexed": struct.calcsize("<BBBBIffff"),
        "full": struct.calcsize("<BBBBIffffffffff"),
    }


if __name__ == "__main__":
    print("record sizes:", cert_record_class_bytes())
    print("covering radius N=5 H=1:", covering_radius(1.0, 5), "legacy:", legacy_cover_ratio(5))
