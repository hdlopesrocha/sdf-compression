#!/usr/bin/env python3
"""Shared numerical models for Prompt 05 geometry/topology certification.

This module extends the CASL prototype with:
  * outward-rounded interval helpers built on casl_core.Interval;
  * Fp32/Fp16/int16/int8 coefficient quantization with conservative budgets;
  * rigorous multivariate Taylor models with interval remainders and sqrt
    composition for analytic sphere/torus references;
  * adaptive interval branch-and-bound certification;
  * conservative sign classification, safe stepping, blending/LOD composition;
  * the explicit zero-set isotopy/regularity sufficient condition.

All floating point interval operations round outward with math.nextafter.
Nothing here claims a proof of compiled GPU arithmetic; that is handled by
the separate GPU numerical budget/validation experiments.
"""
from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from casl_core import (
    Interval,
    eval_poly_u,
    lattice_points,
    poly_basis,
    poly_grad_world_bound,
    poly_interval_quad,
    quantization_budget,
    quantize_coeffs,
)

TERMS = 10
MONO_EXP = (
    (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2),
)
EXP_TO_IDX = {e: i for i, e in enumerate(MONO_EXP)}


def iv_pow(a: Interval, e: int) -> Interval:
    r = Interval(1.0)
    for _ in range(e):
        r = r * a
    return r


def iv_box_monomial(lo: Sequence[float], hi: Sequence[float], exp: Sequence[int]) -> Interval:
    r = Interval(1.0)
    for ax in range(3):
        if exp[ax] > 0:
            r = r * iv_pow(Interval(float(lo[ax]), float(hi[ax])), exp[ax])
    return r


def eval_tm_interval(c: np.ndarray, rem: Interval, lo: Sequence[float], hi: Sequence[float]) -> Interval:
    x = Interval(float(lo[0]), float(hi[0]))
    y = Interval(float(lo[1]), float(hi[1]))
    z = Interval(float(lo[2]), float(hi[2]))
    return poly_interval_quad(c, x, y, z) + rem


@dataclass
class TaylorModel:
    c: np.ndarray = field(default_factory=lambda: np.zeros(TERMS, dtype=np.float64))
    rem: Interval = field(default_factory=lambda: Interval(0.0, 0.0))

    @staticmethod
    def constant(v: float) -> "TaylorModel":
        c = np.zeros(TERMS)
        c[0] = float(v)
        return TaylorModel(c)

    @staticmethod
    def variable(axis: int) -> "TaylorModel":
        c = np.zeros(TERMS)
        c[1 + axis] = 1.0
        return TaylorModel(c)

    @staticmethod
    def from_quadratic(coeffs: Sequence[float]) -> "TaylorModel":
        c = np.zeros(TERMS)
        for i, v in enumerate(coeffs[:TERMS]):
            c[i] = float(v)
        return TaylorModel(c)

    def __add__(self, other: "TaylorModel") -> "TaylorModel":
        return TaylorModel(self.c + other.c, self.rem + other.rem)

    def __sub__(self, other: "TaylorModel") -> "TaylorModel":
        return TaylorModel(self.c - other.c, self.rem - other.rem)

    def scale(self, s: float) -> "TaylorModel":
        return TaylorModel(self.c * float(s), self.rem * Interval(float(s)))

    def eval_interval(self, lo: Sequence[float], hi: Sequence[float]) -> Interval:
        return eval_tm_interval(self.c, self.rem, lo, hi)


def tm_mul(a: TaylorModel, b: TaylorModel, lo: Sequence[float], hi: Sequence[float]) -> TaylorModel:
    out_c = np.zeros(TERMS)
    rem = Interval(0.0, 0.0)
    for i in range(TERMS):
        if a.c[i] == 0.0:
            continue
        for j in range(TERMS):
            if b.c[j] == 0.0:
                continue
            exp = tuple(MONO_EXP[i][k] + MONO_EXP[j][k] for k in range(3))
            prod = a.c[i] * b.c[j]
            idx = EXP_TO_IDX.get(exp)
            mono = iv_box_monomial(lo, hi, exp)
            if idx is not None:
                out_c[idx] += prod
                # rounding uncertainty of the retained double product/sum
                err = 8.0 * 2.0 ** -53 * (abs(prod) + abs(out_c[idx]) + 1e-300)
                rem = rem + Interval(-err, err) * mono
            else:
                err = 8.0 * 2.0 ** -53 * (abs(prod) + 1e-300)
                rem = rem + Interval(prod - err, prod + err) * mono
    pA = a.eval_interval(lo, hi)
    pB = b.eval_interval(lo, hi)
    # Note: a.rem/b.rem are already included in pA/pB; use pure polynomial
    # intervals for cross terms to avoid double counting? Cross terms use
    # P_a bounds (polynomial only) plus remainders.  Conservative double
    # counting would overestimate; compute polynomial intervals separately.
    xI = Interval(float(lo[0]), float(hi[0]))
    yI = Interval(float(lo[1]), float(hi[1]))
    zI = Interval(float(lo[2]), float(hi[2]))
    polyA = poly_interval_quad(a.c, xI, yI, zI)
    polyB = poly_interval_quad(b.c, xI, yI, zI)
    rem = rem + polyA * b.rem + polyB * a.rem + a.rem * b.rem
    return TaylorModel(out_c, rem)


def tm_add(a: TaylorModel, b: TaylorModel) -> TaylorModel:
    return a + b


def tm_sub(a: TaylorModel, b: TaylorModel) -> TaylorModel:
    return a - b


def tm_sqrt(a: TaylorModel, lo: Sequence[float], hi: Sequence[float]) -> TaylorModel:
    """Rigorous Taylor model composition sqrt(a) on u in [lo,hi].

    Raises ValueError if the certified input interval is not strictly positive.
    """
    gi = a.eval_interval(lo, hi)
    if gi.lo <= 0.0:
        raise ValueError("TaylorModel sqrt: input interval touches non-positive values")
    t0 = 0.5 * (gi.lo + gi.hi)
    d = 0.5 * (gi.hi - gi.lo)
    if t0 <= 0.0:
        raise ValueError("TaylorModel sqrt: invalid expansion point")
    sqrt0 = math.sqrt(t0)
    aa = 1.0 / (2.0 * sqrt0)
    bb = -1.0 / (8.0 * t0 * sqrt0)
    # Third derivative of sqrt(t): 3/(8 t^(5/2)); bounded on [gi.lo, gi.hi] by value at gi.lo.
    m3 = 3.0 / (8.0 * (gi.lo ** 2.5))
    r3 = m3 * (d ** 3) / 6.0
    # Expand sqrt(t0 + y), y = a - t0.
    y = TaylorModel(a.c.copy(), a.rem)
    y.c[0] -= t0
    y2 = tm_mul(y, y, lo, hi)
    out = TaylorModel(np.zeros(TERMS), Interval(sqrt0, sqrt0))
    out = out + y.scale(aa) + y2.scale(bb)
    out.rem = out.rem + Interval(-r3, r3)
    return out


def tm_from_poly(coeffs: Sequence[float]) -> TaylorModel:
    return TaylorModel.from_quadratic(coeffs)


def tm_sphere_reference(center_world: Sequence[float], half: float, radius: float,
                        local_center: Sequence[float]) -> TaylorModel:
    """Taylor model of ||p-c|| - radius on local u in [-1,1]^3.

    p = local_center + half * u.  Local box is [-1,1]^3.
    """
    u = [TaylorModel.variable(i) for i in range(3)]
    p = []
    for ax in range(3):
        # world p_l = center_world + half * u (since local_center + half*u_world...)
        # local points are local_center + half*u; use directly.
        const = float(local_center[ax] - center_world[ax])
        p.append(TaylorModel.constant(const) + u[ax].scale(half))
    r2 = p[0] * p[0] if False else tm_add(tm_mul(p[0], p[0], (-1, -1, -1), (1, 1, 1)),
                                          tm_add(tm_mul(p[1], p[1], (-1, -1, -1), (1, 1, 1)),
                                                 tm_mul(p[2], p[2], (-1, -1, -1), (1, 1, 1))))
    r = tm_sqrt(r2, (-1, -1, -1), (1, 1, 1))
    return r - TaylorModel.constant(radius)


def tm_torus_reference(major_r: float, minor_r: float, local_center: Sequence[float], half: float) -> TaylorModel:
    u = [TaylorModel.variable(i) for i in range(3)]
    box = ((-1, -1, -1), (1, 1, 1))
    p = [TaylorModel.constant(float(local_center[ax])) + u[ax].scale(half) for ax in range(3)]
    xz2 = tm_add(tm_mul(p[0], p[0], *box), tm_mul(p[2], p[2], *box))
    radial = tm_sqrt(xz2, *box) - TaylorModel.constant(major_r)
    q2 = tm_add(tm_mul(radial, radial, *box), tm_mul(p[1], p[1], *box))
    outer = tm_sqrt(q2, *box) - TaylorModel.constant(minor_r)
    return outer


def tm_plane_reference(normal: Sequence[float], offset: float, local_center: Sequence[float], half: float) -> TaylorModel:
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    c = float(np.dot(n, local_center) - offset)
    out = TaylorModel.constant(c)
    for ax in range(3):
        out = out + TaylorModel.variable(ax).scale(half * float(n[ax]))
    return out


# ---------------------------------------------------------------------------
# Quantization-aware formats
# ---------------------------------------------------------------------------

def float_to_half_bits(x: float) -> int:
    # Use numpy float16 conversion (IEEE 754 round-to-nearest-even).
    with np.errstate(over="ignore", invalid="ignore"):
        return int(np.asarray(np.float16(x)).view(np.uint16))


def half_bits_to_float(b: int) -> float:
    return float(np.asarray(np.uint16(b)).view(np.float16))


def quantize_poly_format(raw: np.ndarray, fmt: str):
    """Return decoded float64 coeffs, per-coeff outward error bounds, total
    polynomial quantization error bound over u in [-1,1]^3, and step/bytes."""
    raw = np.asarray(raw, dtype=np.float64)[:TERMS].copy()
    if raw.size < TERMS:
        raw = np.pad(raw, (0, TERMS - raw.size))
    raw32 = raw.astype(np.float32)
    eps = 2.0 ** -52  # conservative binary64 pad
    err = np.zeros(TERMS, dtype=np.float64)
    decoded = np.zeros(TERMS, dtype=np.float64)
    step = 1.0
    if fmt == "fp32":
        decoded = raw32.astype(np.float64)
        for i in range(TERMS):
            err[i] = abs(raw[i] - decoded[i]) + 8.0 * eps * (abs(raw[i]) + 1e-300)
        bytes_ = 4 * TERMS
    elif fmt == "fp16":
        for i in range(TERMS):
            h = np.float16(raw32[i])
            dec = float(h)
            decoded[i] = dec
            err[i] = abs(raw[i] - dec) + 8.0 * eps * (abs(raw[i]) + 1e-300)
        bytes_ = 2 * TERMS
    elif fmt in ("int16", "int8"):
        qmax = 32767 if fmt == "int16" else 127
        maxabs = float(np.max(np.abs(raw32)))
        if maxabs > 1e-8:
            step = float(np.float32(maxabs / qmax))
        else:
            step = 1.0
        q = np.clip(np.rint(raw32.astype(np.float64) / step), -qmax, qmax).astype(np.int64)
        dec32 = (q.astype(np.float32) * np.float32(step)).astype(np.float32)
        decoded = dec32.astype(np.float64)
        for i in range(TERMS):
            mag = max(abs(float(raw32[i])), abs(decoded[i]))
            pad = max(8.0 * eps * (mag + 1e-300),
                      4.0 * 2.0 ** -24 * (mag + step))
            err[i] = abs(raw[i] - decoded[i]) + pad
        bytes_ = (2 if fmt == "int16" else 1) * TERMS + 4
    else:
        raise ValueError(fmt)
    # Error polynomial bound over |u_i| <= 1: sum_i err_i |basis_i| <= sum_i err_i.
    qbound = float(np.sum(err))
    # More detailed interval evaluation over [-1,1]^3 gives the same or tighter
    # for signed variables; sum is a valid conservative bound.  Also return
    # interval-based bound using absolute error coefficients.
    u = [Interval(-1.0, 1.0)] * 3
    eI = poly_interval_quad(err, *u)
    qbound = max(qbound, float(eI.mag()))
    return {
        "format": fmt,
        "decoded": decoded,
        "coeff_error": err,
        "quant_bound": qbound,
        "step": step,
        "bytes": int(bytes_),
    }


def quantization_measured_error(raw: np.ndarray, decoded: np.ndarray, n: int = 9) -> float:
    axis = np.linspace(-1.0, 1.0, n)
    gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
    u = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    return float(np.max(np.abs(eval_poly_u(raw, u) - eval_poly_u(decoded, u))))


# ---------------------------------------------------------------------------
# Bernstein / interval / branch-and-bound bounds for fitted polynomial cells
# ---------------------------------------------------------------------------

def poly_bernstein_affine_deg2(coeffs: np.ndarray, a: Sequence[float], b: Sequence[float]):
    """Degree-2 tensor Bernstein coefficients of p(a+b*t), t in [0,1]^3."""
    from casl_core import poly_bernstein_affine
    return poly_bernstein_affine(coeffs, a, b)


def bernstein_vs_interval_bound(
    coeffs: np.ndarray,
    ref_interval_fn: Callable[[Interval, Interval, Interval], Interval],
    m: int = 2,
) -> float:
    """Certified bound of |poly - reference| using Bernstein model range
    and interval reference range on m^3 sub-boxes of local [-1,1]^3."""
    edges = np.linspace(-1.0, 1.0, m + 1)
    bound = 0.0
    for ix in range(m):
        lo_x, hi_x = float(edges[ix]), float(edges[ix + 1])
        ax, bx = lo_x, hi_x - lo_x
        for iy in range(m):
            lo_y, hi_y = float(edges[iy]), float(edges[iy + 1])
            ay, by = lo_y, hi_y - lo_y
            for iz in range(m):
                lo_z, hi_z = float(edges[iz]), float(edges[iz + 1])
                az, bz = lo_z, hi_z - lo_z
                B, pad = poly_bernstein_affine_deg2(coeffs, (ax, ay, az), (bx, by, bz))
                model_range = Interval(float(np.min(B)) - pad, float(np.max(B)) + pad)
                # Reference interval must be evaluated in the same coordinates:
                # caller closure receives local u intervals.
                refI = ref_interval_fn(Interval(lo_x, hi_x), Interval(lo_y, hi_y), Interval(lo_z, hi_z))
                diff = model_range - refI
                bound = max(bound, float(diff.mag()))
    return float(bound)


def interval_subdiv_bound_local(
    coeffs: np.ndarray,
    ref_interval_fn: Callable[[Interval, Interval, Interval], Interval],
    m: int = 4,
) -> float:
    edges = np.linspace(-1.0, 1.0, m + 1)
    mx = 0.0
    for ix in range(m):
        ux = Interval(float(edges[ix]), float(edges[ix + 1]))
        for iy in range(m):
            uy = Interval(float(edges[iy]), float(edges[iy + 1]))
            for iz in range(m):
                uz = Interval(float(edges[iz]), float(edges[iz + 1]))
                pI = poly_interval_quad(coeffs, ux, uy, uz)
                dI = ref_interval_fn(ux, uy, uz)
                mx = max(mx, float((pI - dI).mag()))
    return float(mx)


def branch_and_bound_bound(
    coeffs: np.ndarray,
    ref_interval_fn: Callable[[Interval, Interval, Interval], Interval],
    target: float = 0.01,
    max_subtiles: int = 64,
    max_depth: int = 3,
):
    """Adaptive interval branch-and-bound in local u coordinates.

    Subdivides only boxes whose interval error exceeds target until target is
    met for all boxes or the subtile budget is exhausted.  An exhausted budget
    is reported as unresolved, never as success.
    """
    t0 = time.perf_counter()
    stack = [(((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)), 0)]
    done = []
    worst = 0.0
    unresolved = False
    subtiles = 0
    while stack:
        box, depth = stack.pop()
        (x0, x1), (y0, y1), (z0, z1) = box
        ux, uy, uz = Interval(x0, x1), Interval(y0, y1), Interval(z0, z1)
        pI = poly_interval_quad(coeffs, ux, uy, uz)
        dI = ref_interval_fn(ux, uy, uz)
        b = float((pI - dI).mag())
        if b <= target or depth >= max_depth:
            if b <= target:
                done.append(b)
                worst = max(worst, b)
            else:
                unresolved = True
                worst = max(worst, b)
                done.append(b)
                subtiles += 1
            continue
        if subtiles + 8 > max_subtiles:
            # cannot subdivide; retain this box's bound as unresolved
            unresolved = True
            done.append(b)
            worst = max(worst, b)
            subtiles += 1
            continue
        # split along all three axes (8 children), deterministic order
        xm, ym, zm = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
        for bx in ((x0, xm), (xm, x1)):
            for by in ((y0, ym), (ym, y1)):
                for bz in ((z0, zm), (zm, z1)):
                    stack.append(((bx, by, bz), depth + 1))
        subtiles += 7  # net +7 from replacing one by eight (count children on pop eventually)
    return {
        "bound": float(worst) if done else float("inf"),
        "unresolved": bool(unresolved),
        "boxes": len(done),
        "subtiles_created": subtiles,
        "time_s": time.perf_counter() - t0,
    }


def conservative_sign_certificate(
    model_interval: Interval, error_bound: float, ref_interval: Optional[Interval] = None
):
    """Return sign class (+1 outside / -1 inside / 0 uncertain) using interval
    [model - E, model + E].  Conservative: never classifies through zero."""
    E = Interval(max(0.0, float(error_bound)))
    I = model_interval - E
    if I.lo > 0.0:
        return "outside", 1, float(I.lo)
    # Note: sign convention: inside is SDF < 0; Interval class returns sign of I
    # Keep explicit interval ordering with separate helper below.
    J = model_interval + E
    if J.hi < 0.0:
        return "inside", -1, float(-J.hi)
    return "uncertain", 0, 0.0


def sign_class_from_intervals(field_interval: Interval, error_bound: float):
    E = Interval(max(0.0, float(error_bound)))
    lo = field_interval.lo - E.hi
    hi = field_interval.hi + E.hi
    if lo > 0.0:
        return "outside", 2, lo
    if hi < 0.0:
        return "inside", 1, -hi
    return "uncertain", 0, 0.0


def safe_step(field_value: float, error_bound: float, lip: float) -> float:
    if not (lip > 0.0) or not math.isfinite(lip):
        return 0.0
    num = max(0.0, abs(field_value) - max(0.0, error_bound))
    v = num / lip
    return math.nextafter(v, -math.inf) if v > 0.0 else 0.0


def blend_bound(weights, errors, grad_errors, field_mag, weight_grad):
    wsum = Interval(0.0)
    err = Interval(0.0)
    gerr = Interval(0.0)
    for w, E, G, D, dW in zip(weights, errors, grad_errors, field_mag, weight_grad):
        wI = Interval(float(w))
        wsum = wsum + wI
        err = err + wI.abs() * Interval(float(E))
        gerr = gerr + wI.abs() * Interval(float(G)) + Interval(float(D)) * Interval(float(dW))
    return {
        "weight_sum_lo": wsum.lo, "weight_sum_hi": wsum.hi,
        "weight_sum_error": float((wsum - Interval(1.0)).abs().hi),
        "value_error_bound": float(err.hi),
        "gradient_error_bound": float(gerr.hi),
    }


def lod_interpolation_bounds(error_a: float, error_b: float, grad_a: float, grad_b: float):
    # For a shared reference and D_t=(1-t)D_A+tD_B, bounds are convex.
    return {
        "value_error_bound": max(error_a, error_b),
        "gradient_error_bound": max(grad_a, grad_b),
        "error_at_t": lambda t: (1.0 - t) * error_a + t * error_b,
        "all_intermediate_bounded_if_endpoints_certified": True,
        "topology_note": "endpoint scalar bounds alone do not establish zero-set topology for all t; the isotopy condition must hold for the reference/gradient/boundary margins",
    }


def zero_set_isotopy_condition(
    error_bound: float,
    gradient_error_bound: float,
    reference_grad_lower: float,
    declared_reach: float,
    boundary_min_abs: float,
    reference_smooth_on_band: bool,
    gradient_lower_valid: bool,
    exact_sdf_reference: bool = True,
):
    """Mirror of the C++ sufficient condition. Returns status dict."""
    if not (math.isfinite(error_bound) and error_bound >= 0.0 and
            math.isfinite(gradient_error_bound) and gradient_error_bound >= 0.0):
        return {"status": "uncertified", "certified": False, "conditional": False, "rejected": False,
                "reason": "non-finite error/gradient bound"}
    if declared_reach > 0.0 and error_bound >= declared_reach:
        return {"status": "rejected", "certified": False, "conditional": False, "rejected": True,
                "reason": "error bound >= declared reach"}
    if reference_grad_lower > 0.0 and gradient_error_bound >= reference_grad_lower:
        return {"status": "rejected", "certified": False, "conditional": False, "rejected": True,
                "reason": "gradient perturbation >= reference gradient lower bound"}
    if boundary_min_abs > 0.0 and boundary_min_abs <= error_bound:
        return {"status": "rejected", "certified": False, "conditional": False, "rejected": True,
                "reason": "boundary sign margin <= error bound"}
    smooth = reference_smooth_on_band and reference_grad_lower > 0.0 and gradient_lower_valid
    reach_ok = declared_reach > error_bound if exact_sdf_reference else True
    if smooth and reach_ok and boundary_min_abs > error_bound and gradient_error_bound < reference_grad_lower:
        return {"status": "topology_certified", "certified": True, "conditional": False, "rejected": False,
                "reason": "regular zero set on tubular band; boundary signs preserved; gradient perturbation < lower bound"}
    if boundary_min_abs > error_bound and reference_grad_lower > 0.0 and gradient_error_bound < reference_grad_lower:
        return {"status": "conditional_topology_certified", "certified": False, "conditional": True, "rejected": False,
                "reason": "error/gradient/boundary inequalities hold; reference smoothness/reach proof missing"}
    return {"status": "uncertified", "certified": False, "conditional": False, "rejected": False,
            "reason": "insufficient certified regularity or margins"}


def gpu_fp32_budget(operations: int, sum_abs_terms: float, decode_error: float = 0.0):
    u = 2.0 ** -24
    n = max(1, int(operations))
    gamma = n * u / (1.0 - n * u) if n * u < 1.0 else math.inf
    # Same conservative arithmetic model as the C++ certGpuFp32Budget.
    fp32 = math.nextafter(gamma * abs(sum_abs_terms) + 4.0 * u * (abs(sum_abs_terms) + 1.0), math.inf)
    dec = math.nextafter(abs(decode_error), math.inf)
    return {
        "operations": n,
        "fp32_roundoff": fp32,
        "decode_error": dec,
        "total": math.nextafter(fp32 + dec, math.inf),
        "note": "binary32 straight-line arithmetic model; excludes FMA contraction, exact transcendental deviations and device-specific behavior",
    }


def adapt_interval_bound_with_quantization(
    decoded_coeffs: np.ndarray,
    quant_bound: float,
    ref_interval_fn: Callable[[Interval, Interval, Interval], Interval],
    target: float,
    max_subtiles: int = 64,
):
    """Branch-and-bound where model interval plus quantization error is bounded
    against the reference interval."""
    def ref_with_quant(ux, uy, uz):
        return ref_interval_fn(ux, uy, uz) + Interval(-quant_bound, quant_bound)

    # error = |model - ref|; if we add quant bound to ref interval, that's an
    # extra quant term in the error; to avoid double counting, evaluate
    # explicit model-reference bound then add quant_bound.
    r = branch_and_bound_bound(decoded_coeffs, ref_interval_fn, target=max(target - quant_bound, 1e-9),
                               max_subtiles=max_subtiles)
    r["quant_bound"] = float(quant_bound)
    r["total_bound"] = float(r["bound"] + quant_bound)
    r["resolved"] = bool(not r["unresolved"] and r["total_bound"] <= target + 1e-15)
    return r
