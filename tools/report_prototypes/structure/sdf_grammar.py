#!/usr/bin/env python3
"""Typed executable structural SDF grammar (Prompt 06 research prototype).

This module implements the structural representation layer used only by the
standalone Python/NumPy experiment under tools/report_prototypes/structure/.
It does not modify the production C++/Vulkan runtime or any .sdfc asset.

Features:
  * typed primitive productions (sphere, ellipsoid, box, rounded box, capsule,
    cylinder, cone, torus, plane) with analytic value+gradient evaluation;
  * composition productions (union, intersection, subtract, smooth variants,
    add) with explicit subgradient policy at non-smooth seams;
  * transformation productions (translate, rotate, uniform scale, anisotropic
    scale, reflection, periodic translation, radial repetition, symmetry fold);
  * local polynomial residual production with compact-support C1 window;
  * reusable parameterized definitions and bounded call instances;
  * deterministic hash-consing, canonicalization, structural hashing,
    validation (cycles, depth, bounds, parameter validity), atomically
    bounded serialization/deserialization with CRC32.
"""
from __future__ import annotations

import hashlib
import math
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

PRIMITIVES = (
    "sphere", "ellipsoid", "box", "rounded_box", "capsule",
    "cylinder", "cone", "torus", "plane",
)
COMBINE_OPS = (
    "union", "intersect", "subtract", "smooth_union",
    "smooth_intersect", "smooth_subtract", "add",
)
TRANSFORM_OPS = (
    "translate", "rotate", "scale_uniform", "scale_anisotropic",
    "reflect", "repeat_translate", "repeat_radial", "symmetry_fold",
    "mirror_x",
)
PARAM_COUNTS = {
    "sphere": 4,
    "ellipsoid": 10,
    "box": 10,
    "rounded_box": 11,
    "capsule": 9,
    "cylinder": 9,
    "cone": 10,
    "torus": 9,
    "plane": 4,
    "translate": 3,
    "rotate": 4,
    "scale_uniform": 1,
    "scale_anisotropic": 3,
    "reflect": 4,
    "repeat_translate": 3,
    "repeat_radial": 1,
    "symmetry_fold": 4,
    "mirror_x": 0,
    "residual": 19,  # center3, half3, 10 quadratic coefficients + 3? -> 16+3? see below
}
# residual stores center3, half3, blend1, c0..c9 => 17 values
PARAM_COUNTS["residual"] = 17
COMBINE_K_PARAM = {"smooth_union", "smooth_intersect", "smooth_subtract"}
OPCODES = {}
for i, op in enumerate(PRIMITIVES):
    OPCODES[("primitive", op)] = i
for i, op in enumerate(COMBINE_OPS):
    OPCODES[("combine", op)] = 16 + i
for i, op in enumerate(TRANSFORM_OPS):
    OPCODES[("transform", op)] = 32 + i
OPCODES[("residual", "local_poly")] = 48
OPCODES[("const", "const")] = 49
OPCODES[("call", "call")] = 50
OPCODE_LOOKUP = {v: k for k, v in OPCODES.items()}

NODE_KINDS = ("primitive", "combine", "transform", "residual", "const", "call")
DEFAULT_BOUNDS = {
    "max_definitions": 64,
    "max_nodes": 256,
    "max_flat_nodes": 512,
    "max_call_depth": 4,
    "max_params": 2048,
    "max_instructions": 512,
    "max_serialized_bytes": 65536,
    "max_param_abs": 1.0e4,
}
_EPS = 1e-12


def _safe_norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1)
    return np.maximum(n, _EPS)


def _cf(x: float) -> float:
    x = float(np.float32(float(x)))
    if not math.isfinite(x):
        raise ValueError("non-finite parameter")
    if x == 0.0:
        x = 0.0
    return x


def _wrap_angle(a: float) -> float:
    a = (float(a) + math.pi) % (2.0 * math.pi) - math.pi
    if abs(a + math.pi) < 1e-7:
        a = math.pi
    return a


def normalize_quat(q: Sequence[float]) -> Tuple[float, float, float, float]:
    v = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    v = v / n
    # canonical sign: first non-negligible component positive
    for c in v:
        if abs(c) > 1e-9:
            if c < 0:
                v = -v
            break
    return tuple(float(x) for x in v)


def quat_from_axis_angle(axis: Sequence[float], angle: float) -> Tuple[float, float, float, float]:
    a = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    a = a / n
    s = math.sin(0.5 * angle)
    return normalize_quat((math.cos(0.5 * angle), a[0] * s, a[1] * s, a[2] * s))


def quat_mul(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return normalize_quat((
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ))


def quat_to_matrix(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = normalize_quat(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def canonical_primitive_params(op: str, params: Sequence[float]) -> Tuple[float, ...]:
    p = [float(v) for v in params]
    if op not in PRIMITIVES:
        raise ValueError(f"unknown primitive {op}")
    if len(p) != PARAM_COUNTS[op]:
        raise ValueError(f"{op} expects {PARAM_COUNTS[op]} params, got {len(p)}")
    if op == "sphere":
        cx, cy, cz, r = p
        if not (math.isfinite(r) and r > 1e-6):
            raise ValueError("sphere radius must be positive")
        return (_cf(cx), _cf(cy), _cf(cz), _cf(r))
    if op in ("ellipsoid", "box", "rounded_box", "capsule", "cylinder", "cone", "torus"):
        cx, cy, cz = p[:3]
        q = normalize_quat(p[3:7])
        tail = p[7:]
        if op == "ellipsoid":
            if any(not (math.isfinite(v) and v > 1e-6) for v in tail):
                raise ValueError("ellipsoid radii must be positive")
        elif op == "box":
            if any(not (math.isfinite(v) and v > 1e-6) for v in tail):
                raise ValueError("box extents must be positive")
        elif op == "rounded_box":
            if any(not (math.isfinite(v) and v > 1e-6) for v in tail[:3]):
                raise ValueError("rounded_box extents must be positive")
            if not (math.isfinite(tail[3]) and tail[3] >= 0.0):
                raise ValueError("rounded_box round must be >= 0")
            tail = [tail[0], tail[1], tail[2], min(tail[3], 0.999 * min(tail[:3]))]
        elif op == "capsule":
            if not (tail[0] >= 0.0 and tail[1] > 1e-6):
                raise ValueError("capsule half-length/radius invalid")
        elif op == "cylinder":
            if not (tail[0] > 1e-6 and tail[1] > 1e-6):
                raise ValueError("cylinder half-height/radius invalid")
        elif op == "cone":
            if not (tail[0] > 1e-6 and tail[1] >= 0.0 and tail[2] >= 0.0):
                raise ValueError("cone half-height/radii invalid")
        elif op == "torus":
            if not (tail[0] > 1e-6 and tail[1] > 1e-6):
                raise ValueError("torus radii must be positive")
        return tuple(_cf(v) for v in (cx, cy, cz, *q, *tail))
    if op == "plane":
        n = np.asarray(p[:3], dtype=np.float64)
        ln = float(np.linalg.norm(n))
        if ln < 1e-9:
            raise ValueError("plane normal must be nonzero")
        n = n / ln
        # canonical normal orientation (first non-zero positive)
        for c in n:
            if abs(c) > 1e-9:
                if c < 0:
                    n = -n
                    p[3] = -p[3]
                break
        return (_cf(n[0]), _cf(n[1]), _cf(n[2]), _cf(p[3]))
    raise ValueError(op)


# ---------------------------------------------------------------------------
# Primitive value + analytic gradient
# ---------------------------------------------------------------------------

def _rot_local(P: np.ndarray, center: Tuple[float, ...], quat: Tuple[float, ...]):
    R = quat_to_matrix(quat)
    q = (P - np.asarray(center, dtype=np.float64)) @ R
    return q, R


def primitive_value_grad(op: str, params: Sequence[float], P: np.ndarray):
    """Evaluate primitive SDF-like field and analytic world gradient at P (N,3)."""
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    p = canonical_primitive_params(op, params)
    if op == "plane":
        n = np.asarray(p[:3], dtype=np.float64)
        f = P @ n - p[3]
        g = np.tile(n, (P.shape[0], 1))
        return f, g
    if op == "sphere":
        c = p[:3]
        q = P - np.asarray(c, dtype=np.float64)
        n = _safe_norm(q)
        f = n - p[3]
        g = q / n[:, None]
        return f, g
    center = p[:3]
    quat = p[3:7]
    tail = p[7:]
    q, R = _rot_local(P, center, quat)
    qx, qy, qz = q[:, 0], q[:, 1], q[:, 2]
    gl = np.zeros_like(q)
    if op == "ellipsoid":
        r = np.maximum(np.asarray(tail, dtype=np.float64), 1e-6)
        a = q / r[None, :]
        k0 = _safe_norm(a)
        b = q / (r * r)[None, :]
        k1 = _safe_norm(b)
        f = k0 * (k0 - 1.0) / k1
        dk0 = (q / (r * r)[None, :]) / k0[:, None]
        dk1 = (q / (r ** 4)[None, :]) / k1[:, None]
        gl = ((2 * k0 - 1.0)[:, None] * dk0 * k1[:, None] - (k0 * (k0 - 1.0))[:, None] * dk1) / (k1 * k1)[:, None]
    elif op in ("box", "rounded_box"):
        b = np.asarray(tail[:3], dtype=np.float64)
        if op == "rounded_box":
            r = min(float(tail[3]), 0.999 * float(np.min(b)))
            b = b - r
        qa = np.abs(q) - b[None, :]
        outside = np.maximum(qa, 0.0)
        outn = _safe_norm(outside)
        inside_max = np.max(qa, axis=1)
        f = outn + np.minimum(inside_max, 0.0)
        if op == "rounded_box":
            f = f - r
        sgn = np.sign(q)
        # outside contribution
        gl = sgn * (outside / outn[:, None])
        inside = inside_max < 0.0
        if np.any(inside):
            idx = np.argmax(qa[inside], axis=1)
            rows = np.nonzero(inside)[0]
            gl[rows, :] = 0.0
            gl[rows, idx] = sgn[rows, idx]
        # if outn == 0 and not inside (on edge/face corner) use max-axis sign subgradient
        zero_out = (~inside) & (outn < 1e-12)
        if np.any(zero_out):
            idx = np.argmax(qa[zero_out], axis=1)
            rows = np.nonzero(zero_out)[0]
            gl[rows, idx] = sgn[rows, idx]
    elif op == "capsule":
        h, r = float(tail[0]), float(tail[1])
        cy = np.clip(qy, -h, h)
        diff = q - np.stack([np.zeros_like(qx), cy, np.zeros_like(qz)], axis=1)
        dn = _safe_norm(diff)
        f = dn - r
        gl = diff / dn[:, None]
    elif op == "cylinder":
        h, r = float(tail[0]), float(tail[1])
        rad = np.sqrt(qx * qx + qz * qz)
        dx = rad - r
        dy = np.abs(qy) - h
        outx = np.maximum(dx, 0.0)
        outy = np.maximum(dy, 0.0)
        outn = np.sqrt(outx * outx + outy * outy)
        f = np.minimum(np.maximum(dx, dy), 0.0) + outn
        # radial direction (safe at axis)
        inv_rad = np.where(rad > 1e-12, 1.0 / np.maximum(rad, 1e-12), 0.0)
        rx = qx * inv_rad
        rz = qz * inv_rad
        sy = np.where(qy >= 0.0, 1.0, -1.0)
        # outside derivative: (outx*drx + outy*dy)/outn
        safe_out = np.where(outn > 1e-12, outn, 1.0)
        glx = (outx * rx) / safe_out
        glz = (outx * rz) / safe_out
        gly = (outy * sy) / safe_out
        # inside branch max(dx,dy)<0: gradient of max selection
        inside = np.maximum(dx, dy) < 0.0
        if np.any(inside):
            use_x = dx[inside] >= dy[inside]
            rows = np.nonzero(inside)[0]
            glx[rows] = 0.0
            gly[rows] = 0.0
            glz[rows] = 0.0
            ri = rows[use_x]
            glx[ri] = rx[ri]
            glz[ri] = rz[ri]
            rj = rows[~use_x]
            gly[rj] = sy[rj]
        # boundary outn==0 where both dx/dy <=0 or one zero
        gl = np.stack([glx, gly, glz], axis=1)
    elif op == "cone":
        h, r1, r2 = float(tail[0]), float(tail[1]), float(tail[2])
        # Signed implicit field: max(side, |y|-h), r(y)=r1+(r2-r1)*(y+h)/(2h).
        # This has the exact capped-cone zero set and explicit analytic
        # subgradient, but is not an exact Euclidean distance (validity class B).
        t = (qy + h) / (2.0 * h)
        ry = r1 + (r2 - r1) * t
        rad = np.sqrt(qx * qx + qz * qz)
        side = rad - ry
        cap = np.abs(qy) - h
        f = np.maximum(side, cap)
        inv_rad = np.where(rad > 1e-12, 1.0 / np.maximum(rad, 1e-12), 0.0)
        sl = (r2 - r1) / (2.0 * h)
        gx_side = qx * inv_rad
        gz_side = qz * inv_rad
        gy_side = np.full_like(qy, -sl)
        gy_cap = np.where(qy >= 0.0, 1.0, -1.0)
        use_side = side >= cap
        gl = np.where(use_side[:, None],
                      np.stack([gx_side, gy_side, gz_side], axis=1),
                      np.stack([np.zeros_like(qx), gy_cap, np.zeros_like(qz)], axis=1))
    elif op == "torus":
        major_R, r = float(tail[0]), float(tail[1])
        rad = np.sqrt(qx * qx + qz * qz)
        inv_rad = np.where(rad > 1e-12, 1.0 / np.maximum(rad, 1e-12), 0.0)
        tx = rad - major_R
        ty = qy
        n = np.sqrt(tx * tx + ty * ty)
        safe = np.maximum(n, _EPS)
        f = n - r
        glx = (tx / safe) * qx * inv_rad
        glz = (tx / safe) * qz * inv_rad
        gly = ty / safe
        gl = np.stack([glx, gly, glz], axis=1)
    else:
        raise ValueError(op)
    g = gl @ R.T
    return f, g


def primitive_center_radius(op: str, params: Sequence[float]) -> Tuple[np.ndarray, float]:
    """Bounding sphere (center, radius) of a primitive for spatial selection."""
    p = canonical_primitive_params(op, params)
    if op == "plane":
        n = np.asarray(p[:3], dtype=np.float64)
        return n * p[3], 0.0
    c = np.asarray(p[:3], dtype=np.float64)
    if op == "sphere":
        return c, p[3]
    tail = p[7:]
    if op in ("ellipsoid", "box", "rounded_box"):
        r = float(np.linalg.norm(np.asarray(tail[:3])))
        if op == "rounded_box":
            r += float(tail[3])
        return c, r
    if op == "capsule":
        return c, float(tail[0] + tail[1])
    if op == "cylinder":
        return c, float(math.sqrt(tail[0] ** 2 + tail[1] ** 2))
    if op == "cone":
        return c, float(math.sqrt(tail[0] ** 2 + max(tail[1], tail[2]) ** 2))
    if op == "torus":
        return c, float(tail[0] + tail[1])
    return c, 1.0


# ---------------------------------------------------------------------------
# Combine and transform analytic rules
# ---------------------------------------------------------------------------

def _smooth_union(a, ga, b, gb, k):
    k = max(float(k), 1e-9)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    f = b + h * (a - b) - k * h * (1.0 - h)
    interior = (h > 0.0) & (h < 1.0)
    dh_da = np.where(interior, 0.5 / k, 0.0)
    dh_db = -dh_da
    df_dh = (a - b) - k * (1.0 - 2.0 * h)
    da = h + df_dh * dh_da
    db = (1.0 - h) + df_dh * dh_db
    g = da[:, None] * ga + db[:, None] * gb
    return f, g


def combine_value_grad(op: str, params: Sequence[float], a, ga, b, gb):
    k = float(params[0]) if op in COMBINE_K_PARAM else 0.0
    if op == "union":
        take_a = a <= b
        f = np.where(take_a, a, b)
        g = np.where(take_a[:, None], ga, gb)
        return f, g
    if op == "intersect":
        take_a = a >= b
        f = np.where(take_a, a, b)
        g = np.where(take_a[:, None], ga, gb)
        return f, g
    if op == "subtract":
        take_a = a >= -b
        f = np.maximum(a, -b)
        g = np.where(take_a[:, None], ga, -gb)
        return f, g
    if op == "add":
        return a + b, ga + gb
    if op == "smooth_union":
        return _smooth_union(a, ga, b, gb, k)
    if op == "smooth_intersect":
        fneg, gneg = _smooth_union(-a, -ga, -b, -gb, k)
        return -fneg, -gneg
    if op == "smooth_subtract":
        # smax(a,-b) = -smin(-a,b)
        fneg, gneg = _smooth_union(-a, -ga, b, gb, k)
        # derivative wrt a: d(-smin(-a,b))/da = +dsmin/du |u=-a
        # gneg contains derivatives wrt u and v; but _smooth_union already
        # applied chain rule for u=-a, v=b. Thus df/da = gneg? Let's derive:
        # d/da[-smin(u=-a,b)] = + d smin/du. _smooth_union(-a,-ga,b,gb)
        # returns gradient wrt original a,b = (-d smin/du) * ga + (dsmin/dv)*gb
        # We need gradient wrt output = d smin/du * ga - d smin/dv * gb.
        # Recover via calling with positive unit? Easier call with (a,b) swapped?
        # Use relation f = -smin(u,v) with u=-a, v=b; _smooth_union called with
        # values (-a,-b? no) - instead implement directly with helper returning
        # coefficient gradients.
        k2 = max(float(k), 1e-9)
        aa, bb = -a, b
        h = np.clip(0.5 + 0.5 * (bb - aa) / k2, 0.0, 1.0)
        sm = bb + h * (aa - bb) - k2 * h * (1.0 - h)
        interior = (h > 0.0) & (h < 1.0)
        dh_daa = np.where(interior, 0.5 / k2, 0.0)
        df_dh = (aa - bb) - k2 * (1.0 - 2.0 * h)
        coeff_aa = h + df_dh * dh_daa
        coeff_bb = (1.0 - h) - df_dh * dh_daa
        # smin gradient wrt a = -coeff_aa*ga + coeff_bb*gb
        # f=-sm => grad = coeff_aa*ga - coeff_bb*gb
        return -sm, coeff_aa[:, None] * ga - coeff_bb[:, None] * gb
    raise ValueError(op)


def _quat_rotate_rows(v: np.ndarray, q: Sequence[float]) -> np.ndarray:
    R = quat_to_matrix(q)
    return v @ R.T


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _smoothstep_d(x: np.ndarray) -> np.ndarray:
    inside = (x > 0.0) & (x < 1.0)
    return np.where(inside, 6.0 * np.clip(x, 0.0, 1.0) * (1.0 - np.clip(x, 0.0, 1.0)), 0.0)


def transform_value_grad(op: str, params: Sequence[float], P: np.ndarray, child_val_grad):
    """Apply scalar-field transform node to child evaluator callback.

    `child_val_grad(Q)` returns (values, gradients) at transformed points Q.
    Returns (f, world_gradient) for f(p) = child(T(p)).
    """
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    if op == "translate":
        t = np.asarray(params, dtype=np.float64)
        f, g = child_val_grad(P - t)
        return f, g
    if op == "rotate":
        q = normalize_quat(params)
        R = quat_to_matrix(q)
        Q = P @ R  # R^T p for row vectors
        f, g = child_val_grad(Q)
        return f, g @ R.T
    if op == "scale_uniform":
        s = float(params[0])
        if s <= 1e-9:
            raise ValueError("scale_uniform must be positive")
        f, g = child_val_grad(P / s)
        return s * f, g
    if op == "scale_anisotropic":
        s = np.asarray(params, dtype=np.float64)
        if np.any(s <= 1e-9):
            raise ValueError("scale_anisotropic scales must be positive")
        smin = float(np.min(s))
        f, g = child_val_grad(P / s[None, :])
        # conservative lower-bound distance scale; vocabulary validity class B
        return smin * f, g / s[None, :] * smin
    if op == "mirror_x":
        Q = P.copy()
        Q[:, 0] = -Q[:, 0]
        f, g = child_val_grad(Q)
        g = g.copy()
        g[:, 0] = -g[:, 0]
        return f, g
    if op == "reflect":
        n = np.asarray(params[:3], dtype=np.float64)
        ln = float(np.linalg.norm(n))
        if ln < 1e-9:
            raise ValueError("reflect normal zero")
        n = n / ln
        off = float(params[3])
        d = P @ n - off
        Q = P - 2.0 * d[:, None] * n
        f, g = child_val_grad(Q)
        R = np.eye(3) - 2.0 * np.outer(n, n)
        return f, g @ R.T
    if op == "repeat_translate":
        per = np.asarray(params, dtype=np.float64)
        if np.any(per <= 1e-9):
            raise ValueError("repeat periods must be positive")
        Q = P - np.round(P / per[None, :]) * per[None, :]
        f, g = child_val_grad(Q)
        return f, g
    if op == "repeat_radial":
        n = int(round(float(params[0])))
        if n < 2:
            raise ValueError("repeat_radial sectors must be >= 2")
        sector = 2.0 * math.pi / n
        ang = np.arctan2(P[:, 2], P[:, 0])
        folded = np.mod(ang + 0.5 * sector, sector) - 0.5 * sector
        r = np.sqrt(P[:, 0] ** 2 + P[:, 2] ** 2)
        Q = P.copy()
        Q[:, 0] = r * np.cos(folded)
        Q[:, 2] = r * np.sin(folded)
        f, gq = child_val_grad(Q)
        # derivative of folded coordinate rotation: rotation by delta = folded-ang
        delta = folded - ang
        cd, sd = np.cos(-delta), np.sin(-delta)
        # rotate gradient back into original angle
        gx = gq[:, 0] * cd - gq[:, 2] * sd
        gz = gq[:, 0] * sd + gq[:, 2] * cd
        g = np.stack([gx, gq[:, 1], gz], axis=1)
        return f, g
    if op == "symmetry_fold":
        n = np.asarray(params[:3], dtype=np.float64)
        ln = float(np.linalg.norm(n))
        if ln < 1e-9:
            raise ValueError("symmetry_fold normal zero")
        n = n / ln
        off = float(params[3])
        d = P @ n - off
        neg = d < 0.0
        Q = P.copy()
        Q[neg] = Q[neg] - 2.0 * d[neg, None] * n
        f, gq = child_val_grad(Q)
        R = np.eye(3) - 2.0 * np.outer(n, n)
        g = gq.copy()
        g[neg] = gq[neg] @ R.T
        return f, g
    raise ValueError(f"unknown transform {op}")


def residual_value_grad(params: Sequence[float], P: np.ndarray):
    """Compact-support C1 local quadratic residual (standalone scalar field)."""
    p = np.asarray(params, dtype=np.float64)
    c = p[:3]
    half = np.maximum(p[3:6], 1e-6)
    blend = float(np.clip(p[6], 0.02, 0.45))
    coeffs = p[7:17]
    u = (P - c) / half
    # Window: 1 in the inner cube |u| <= 1-2*blend, smoothly zero at |u|=1.
    edge = 1.0
    inner = 1.0 - 2.0 * blend
    w = np.ones(P.shape[0], dtype=np.float64)
    dw_dp = np.zeros_like(P)
    for ax in range(3):
        au = np.abs(u[:, ax])
        s = (edge - au) / max(edge - inner, 1e-6)
        ws = _smoothstep(s)
        w *= ws
        ds_dp = -np.sign(u[:, ax]) / (half[ax] * max(edge - inner, 1e-6))
        dws_dp = _smoothstep_d(s) * ds_dp
        # product rule across axes; accumulate later
        # We'll compute derivative directly via loop with partial products
    # Recompute window gradients explicitly for correctness
    w_axes = []
    dw_axes = []
    for ax in range(3):
        au = np.abs(u[:, ax])
        s = (edge - au) / max(edge - inner, 1e-6)
        w_axes.append(_smoothstep(s))
        ds_dp = -np.sign(u[:, ax]) / (half[ax] * max(edge - inner, 1e-6))
        dw_axes.append(_smoothstep_d(s) * ds_dp)
    w = w_axes[0] * w_axes[1] * w_axes[2]
    dw_dp[:, 0] = dw_axes[0] * w_axes[1] * w_axes[2]
    dw_dp[:, 1] = w_axes[0] * dw_axes[1] * w_axes[2]
    dw_dp[:, 2] = w_axes[0] * w_axes[1] * dw_axes[2]
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    c0, c1, c2, c3, c4, c5, c6, c7, c8, c9 = coeffs
    poly = (c0 + c1 * ux + c2 * uy + c3 * uz + c4 * ux * ux + c5 * ux * uy
            + c6 * ux * uz + c7 * uy * uy + c8 * uy * uz + c9 * uz * uz)
    du_dp = 1.0 / half[None, :]
    dpoly_du = np.stack([
        c1 + 2.0 * c4 * ux + c5 * uy + c6 * uz,
        c2 + c5 * ux + 2.0 * c7 * uy + c8 * uz,
        c3 + c6 * ux + c8 * uy + 2.0 * c9 * uz,
    ], axis=1)
    dpoly_dp = dpoly_du * du_dp
    f = w * poly
    g = w[:, None] * dpoly_dp + poly[:, None] * dw_dp
    return f, g


# ---------------------------------------------------------------------------
# Program representation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParamRef:
    index: int

    def __post_init__(self):
        if not (isinstance(self.index, int) and self.index >= 0):
            raise ValueError("param ref index must be nonnegative int")


@dataclass(frozen=True)
class Node:
    kind: str
    op: str
    children: Tuple[int, ...] = ()
    params: Tuple[Any, ...] = ()
    def_id: Optional[int] = None
    args: Tuple[float, ...] = ()
    xform: Tuple[float, ...] = ()  # tx,ty,tz,qw,qx,qy,qz,scale,reflect(0/1)

    def canonical_key(self, child_hashes: Sequence[str], hash_params) -> str:
        parts = [self.kind, self.op, str(self.def_id), ",".join(child_hashes)]
        parts.append(",".join(hash_params(p) for p in self.params))
        parts.append(",".join(hash_params(a) for a in self.args))
        parts.append(",".join(hash_params(a) for a in self.xform))
        return "|".join(parts)


@dataclass
class Definition:
    name: str = ""
    num_params: int = 0
    root: int = 0
    nodes: List[Node] = field(default_factory=list)
    hash: str = ""

    def validate(self, max_nodes: int = 128) -> None:
        if not (0 <= self.root < len(self.nodes)):
            raise ValueError("definition root out of range")
        if len(self.nodes) > max_nodes:
            raise ValueError("definition exceeds max_nodes")
        depths: List[int] = []
        for i, nd in enumerate(self.nodes):
            if nd.kind not in NODE_KINDS:
                raise ValueError("definition body mistyped node")
            if nd.kind == "call":
                if nd.def_id is None or nd.def_id < 0 or nd.children:
                    raise ValueError("definition call invalid")
                if len(nd.args) == 0 and nd.def_id != -1:
                    pass
                if len(nd.xform) != 9 or any(not math.isfinite(float(v)) for v in nd.xform):
                    raise ValueError("definition call xform invalid")
                if float(nd.xform[7]) <= 1e-9:
                    raise ValueError("definition call xform scale must be positive")
                if int(round(nd.xform[8])) not in (0, 1):
                    raise ValueError("definition call reflection flag invalid")
                depths.append(0)
                continue
            if nd.kind == "const":
                if len(nd.params) != 1 or len(nd.children) != 0:
                    raise ValueError("const shape invalid")
                p0 = nd.params[0]
                if isinstance(p0, ParamRef):
                    if not (0 <= p0.index < self.num_params):
                        raise ValueError("param ref out of range")
                elif not math.isfinite(float(p0)):
                    raise ValueError("const non-finite")
                continue
            if nd.kind == "primitive":
                if nd.op not in PRIMITIVES or nd.children:
                    raise ValueError("primitive node invalid")
                if len(nd.params) != PARAM_COUNTS[nd.op]:
                    raise ValueError("primitive params count invalid")
                for p in nd.params:
                    if isinstance(p, ParamRef):
                        if not (0 <= p.index < self.num_params):
                            raise ValueError("param ref out of range")
                    else:
                        float(p)
            elif nd.kind == "combine":
                if nd.op not in COMBINE_OPS or len(nd.children) != 2:
                    raise ValueError("combine node invalid")
                if any(not (0 <= c < i) for c in nd.children):
                    raise ValueError("combine child not topological")
                if nd.op in COMBINE_K_PARAM:
                    if len(nd.params) != 1:
                        raise ValueError("smooth combine needs one k")
                    if not isinstance(nd.params[0], ParamRef):
                        if not math.isfinite(float(nd.params[0])) or float(nd.params[0]) <= 0:
                            raise ValueError("smooth combine needs positive k")
                elif nd.params:
                    raise ValueError("hard combine takes no params")
            elif nd.kind == "transform":
                if nd.op not in TRANSFORM_OPS or len(nd.children) != 1:
                    raise ValueError("transform node invalid")
                if not (0 <= nd.children[0] < i):
                    raise ValueError("transform child not topological")
                if len(nd.params) != PARAM_COUNTS[nd.op]:
                    raise ValueError("transform params count invalid")
                for p in nd.params:
                    if isinstance(p, ParamRef):
                        if not (0 <= p.index < self.num_params):
                            raise ValueError("param ref out of range")
                    elif not math.isfinite(float(p)):
                        raise ValueError("transform non-finite")
                if any(isinstance(p, ParamRef) for p in nd.params):
                    pass
                elif nd.op in ("scale_uniform", "scale_anisotropic", "repeat_translate", "repeat_radial"):
                    if any(float(p) <= 1e-9 for p in nd.params):
                        raise ValueError("transform scale/period must be positive")
            elif nd.kind == "residual":
                if nd.op != "local_poly" or len(nd.params) != PARAM_COUNTS["residual"] or len(nd.children) != 1:
                    raise ValueError("residual node invalid")
                if not (0 <= nd.children[0] < i):
                    raise ValueError("residual child not topological")
                for p in nd.params:
                    if isinstance(p, ParamRef):
                        if not (0 <= p.index < self.num_params):
                            raise ValueError("param ref out of range")
                    elif not math.isfinite(float(p)):
                        raise ValueError("residual non-finite")
            else:
                raise ValueError(f"unsupported definition node kind {nd.kind}")
        # hash-cons definition canonical hash computed after param refs kept symbolic
        # with numeric params canonicalized to float32
        child_hashes = []
        for i, nd in enumerate(self.nodes):
            h = self._node_hash(nd, child_hashes)
            child_hashes.append(h)
        self.hash = hashlib.sha256(("DEF|" + str(self.num_params) + "|" + child_hashes[self.root]).encode()).hexdigest()

    @staticmethod
    def _hp(p) -> str:
        if isinstance(p, ParamRef):
            return f"ref{p.index}"
        return repr(_cf(float(p)))

    def _node_hash(self, nd: Node, child_hashes: Sequence[str]) -> str:
        key = nd.canonical_key(child_hashes, self._hp)
        return hashlib.sha256(key.encode()).hexdigest()

    def canonical_parameters(self):
        """Return a normalized copy with numeric params canonicalized."""
        out = []
        for nd in self.nodes:
            if nd.kind == "primitive" and not any(isinstance(p, ParamRef) for p in nd.params):
                params = canonical_primitive_params(nd.op, nd.params)
            elif nd.kind == "combine":
                params = tuple(
                    (p if isinstance(p, ParamRef) else _cf(float(p)))
                    for p in nd.params
                )
            elif nd.kind == "transform":
                if any(isinstance(p, ParamRef) for p in nd.params):
                    params = nd.params
                elif nd.op == "rotate":
                    params = normalize_quat(nd.params)
                elif nd.op == "reflect" or nd.op == "symmetry_fold":
                    n = np.asarray(nd.params[:3], dtype=np.float64)
                    ln = float(np.linalg.norm(n))
                    if ln < 1e-9:
                        raise ValueError("zero normal")
                    n /= ln
                    params = tuple(float(x) for x in n) + (float(nd.params[3]),)
                else:
                    params = tuple(_cf(float(p)) for p in nd.params)
            elif nd.kind == "const":
                params = ((nd.params[0] if isinstance(nd.params[0], ParamRef) else _cf(float(nd.params[0]))),)
            elif nd.kind == "residual":
                params = tuple(
                    (p if isinstance(p, ParamRef) else _cf(float(p)))
                    for p in nd.params
                )
            else:
                params = nd.params
            out.append(Node(nd.kind, nd.op, nd.children, tuple(params), nd.def_id, nd.args, nd.xform))
        return out


class Program:
    """Typed structural SDF program with reusable definitions and bounded calls."""

    def __init__(self, nodes: Sequence[Node], root: int,
                 definitions: Optional[Sequence[Definition]] = None):
        self.nodes = list(nodes)
        self.root = int(root)
        self.definitions = list(definitions or [])
        self._flat_cache: Optional[FlatProgram] = None
        self.validate()

    def validate(self, bounds: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        b = dict(DEFAULT_BOUNDS)
        if bounds:
            b.update(bounds)
        if len(self.definitions) > b["max_definitions"]:
            raise ValueError("program exceeds max_definitions")
        if not (0 <= self.root < len(self.nodes)):
            raise ValueError("root out of range")
        if len(self.nodes) > b["max_nodes"]:
            raise ValueError("program exceeds max_nodes")
        depths = []
        n_params = 0
        for i, nd in enumerate(self.nodes):
            if nd.kind not in NODE_KINDS:
                raise ValueError(f"node {i}: unknown kind")
            if nd.kind == "call":
                if nd.def_id is None or not (0 <= nd.def_id < len(self.definitions)):
                    raise ValueError("call def_id out of range")
                if nd.children:
                    raise ValueError("call takes no direct children")
                d = self.definitions[nd.def_id]
                if len(nd.args) != d.num_params:
                    raise ValueError("call argument count mismatch")
                if any(not math.isfinite(float(a)) or abs(float(a)) > b["max_param_abs"] for a in nd.args):
                    raise ValueError("call arg invalid")
                if len(nd.xform) != 9:
                    raise ValueError("call xform must have 9 values")
                if any(not math.isfinite(float(v)) for v in nd.xform):
                    raise ValueError("call xform non-finite")
                if float(nd.xform[7]) <= 1e-9:
                    raise ValueError("call xform scale must be positive")
                if int(round(nd.xform[8])) not in (0, 1):
                    raise ValueError("call reflection flag invalid")
                n_params += len(nd.args) + 9
                depths.append(0)
            elif nd.kind == "const":
                if len(nd.params) != 1 or len(nd.children) != 0:
                    raise ValueError("const shape invalid")
                if not math.isfinite(float(nd.params[0])) or abs(float(nd.params[0])) > b["max_param_abs"]:
                    raise ValueError("const non-finite/out of bounds")
                depths.append(0)
                n_params += 1
            elif nd.kind == "primitive":
                if nd.op not in PRIMITIVES or nd.children:
                    raise ValueError("primitive node invalid")
                if len(nd.params) != PARAM_COUNTS[nd.op]:
                    raise ValueError("primitive param count invalid")
                if any(isinstance(p, ParamRef) for p in nd.params):
                    raise ValueError("ParamRef only valid inside definitions")
                if any(not math.isfinite(float(p)) or abs(float(p)) > b["max_param_abs"] for p in nd.params):
                    raise ValueError("primitive param non-finite/out of bounds")
                canonical_primitive_params(nd.op, nd.params)
                depths.append(0)
                n_params += len(nd.params)
            elif nd.kind == "combine":
                if nd.op not in COMBINE_OPS or len(nd.children) != 2:
                    raise ValueError("combine node invalid")
                if any(not (0 <= c < i) for c in nd.children):
                    raise ValueError("combine child non-topological/cycle")
                if nd.op in COMBINE_K_PARAM:
                    if len(nd.params) != 1 or not math.isfinite(float(nd.params[0])) or float(nd.params[0]) <= 0:
                        raise ValueError("smooth combine k must be positive")
                elif nd.params:
                    raise ValueError("hard combine takes no params")
                depths.append(1 + max(depths[c] for c in nd.children))
                n_params += len(nd.params)
            elif nd.kind == "transform":
                if nd.op not in TRANSFORM_OPS or len(nd.children) != 1:
                    raise ValueError("transform node invalid")
                if not (0 <= nd.children[0] < i):
                    raise ValueError("transform child non-topological/cycle")
                if len(nd.params) != PARAM_COUNTS[nd.op]:
                    raise ValueError("transform param count invalid")
                if any(not math.isfinite(float(p)) for p in nd.params):
                    raise ValueError("transform non-finite")
                if nd.op in ("scale_uniform", "scale_anisotropic", "repeat_translate", "repeat_radial"):
                    if any(float(p) <= 1e-9 for p in nd.params):
                        raise ValueError("transform scale/period must be positive")
                if nd.op == "rotate":
                    normalize_quat(nd.params)
                depths.append(1 + depths[nd.children[0]])
                n_params += len(nd.params)
            elif nd.kind == "residual":
                if nd.op != "local_poly" or len(nd.params) != PARAM_COUNTS["residual"] or len(nd.children) != 1:
                    raise ValueError("residual node invalid")
                if not (0 <= nd.children[0] < i):
                    raise ValueError("residual child non-topological/cycle")
                if any(not math.isfinite(float(p)) for p in nd.params):
                    raise ValueError("residual non-finite")
                depths.append(1 + depths[nd.children[0]])
                n_params += len(nd.params)
            if depths[-1] > b["max_nodes"]:
                raise ValueError("program depth exceeds max_nodes")
        if n_params > b["max_params"]:
            raise ValueError("program exceeds max_params")
        # validate definitions, then reject cyclic definition references by
        # requiring def_id < def_index inside definitions (we validate body
        # nodes via Definition.validate; explicit cyclic definition test uses
        # helper validate_definition_acyclic on raw definition list).
        for di, d in enumerate(self.definitions):
            d.validate(max_nodes=b["max_nodes"])
            # check that no node inside definition references a later/self def
            for nd in d.nodes:
                if nd.kind == "call":
                    if nd.def_id is None or nd.def_id >= di:
                        raise ValueError("definition call must reference earlier definition (cycle/forward ref)")
        # flatten calls (bounded) to check expanded budget and call depth
        flat = self.flatten(bounds=b)
        if len(flat.nodes) > b["max_flat_nodes"]:
            raise ValueError("expanded program exceeds max_flat_nodes")
        return {
            "valid": True,
            "nodes": len(self.nodes),
            "definitions": len(self.definitions),
            "flat_nodes": len(flat.nodes),
            "params": n_params,
            "root_depth": depths[self.root],
            "flat_root_depth": flat.depth(),
        }

    def boundary_values(self) -> Tuple[int, int]:
        # not an interval bound; only provides structural child counts
        return len(self.nodes), len(self.definitions)

    def flatten(self, bounds: Optional[Dict[str, int]] = None) -> "FlatProgram":
        if bounds is None and self._flat_cache is not None:
            return self._flat_cache
        b = dict(DEFAULT_BOUNDS)
        if bounds:
            b.update(bounds)
        out_nodes: List[FlatNode] = []

        def add(nd: FlatNode) -> int:
            if len(out_nodes) >= b["max_flat_nodes"]:
                raise ValueError("flattened program exceeds max_flat_nodes")
            out_nodes.append(nd)
            return len(out_nodes) - 1

        def wrap_xform(inner: int, xform: Sequence[float]) -> int:
            tx, ty, tz, qw, qx, qy, qz, s, refl = (float(v) for v in xform)
            cur = inner
            if int(round(refl)) != 0:
                cur = add(FlatNode("transform", "mirror_x", (cur,), ()))
            cur = add(FlatNode("transform", "scale_uniform", (cur,), (s,)))
            cur = add(FlatNode("transform", "rotate", (cur,), normalize_quat((qw, qx, qy, qz))))
            cur = add(FlatNode("transform", "translate", (cur,), (tx, ty, tz)))
            return cur

        def expand_definition(di: int, args: Tuple[float, ...], depth: int) -> int:
            if depth > b["max_call_depth"]:
                raise ValueError("call depth exceeds max_call_depth")
            d = self.definitions[di]
            local_ids: List[int] = []
            for nd in d.nodes:
                if nd.kind == "call":
                    if nd.def_id is None or nd.def_id >= di:
                        raise ValueError("definition call must reference earlier definition")
                    inner = expand_definition(int(nd.def_id), tuple(float(a) for a in nd.args), depth + 1)
                    nid = wrap_xform(inner, nd.xform)
                elif nd.kind == "const":
                    p0 = nd.params[0]
                    v0 = float(args[p0.index]) if isinstance(p0, ParamRef) else float(p0)
                    nid = add(FlatNode("const", "const", (), (v0,)))
                elif nd.kind == "primitive":
                    params = tuple(float(args[p.index]) if isinstance(p, ParamRef) else float(p) for p in nd.params)
                    canonical_primitive_params(nd.op, params)
                    nid = add(FlatNode("primitive", nd.op, (), params))
                elif nd.kind == "combine":
                    params = tuple(float(args[p.index]) if isinstance(p, ParamRef) else float(p) for p in nd.params)
                    nid = add(FlatNode("combine", nd.op, (local_ids[nd.children[0]], local_ids[nd.children[1]]), params))
                elif nd.kind == "transform":
                    params = tuple(float(args[p.index]) if isinstance(p, ParamRef) else float(p) for p in nd.params)
                    nid = add(FlatNode("transform", nd.op, (local_ids[nd.children[0]],), params))
                elif nd.kind == "residual":
                    params = tuple(float(args[p.index]) if isinstance(p, ParamRef) else float(p) for p in nd.params)
                    nid = add(FlatNode("residual", nd.op, (local_ids[nd.children[0]],), params))
                else:
                    raise ValueError("unsupported definition node kind")
                local_ids.append(nid)
            return local_ids[d.root]

        def expand_node(nid: int, depth: int) -> int:
            nd = self.nodes[nid]
            if nd.kind == "call":
                di = int(nd.def_id)
                inner = expand_definition(di, tuple(float(a) for a in nd.args), depth + 1)
                return wrap_xform(inner, nd.xform)
            if nd.kind == "const":
                return add(FlatNode("const", "const", (), (float(nd.params[0]),)))
            if nd.kind == "primitive":
                params = tuple(float(p) for p in nd.params)
                canonical_primitive_params(nd.op, params)
                return add(FlatNode("primitive", nd.op, (), params))
            if nd.kind == "combine":
                c0 = expand_node(nd.children[0], depth)
                c1 = expand_node(nd.children[1], depth)
                return add(FlatNode("combine", nd.op, (c0, c1), tuple(float(p) for p in nd.params)))
            if nd.kind == "transform":
                c = expand_node(nd.children[0], depth)
                return add(FlatNode("transform", nd.op, (c,), tuple(float(p) for p in nd.params)))
            if nd.kind == "residual":
                c = expand_node(nd.children[0], depth)
                return add(FlatNode("residual", nd.op, (c,), tuple(float(p) for p in nd.params)))
            raise ValueError("unknown node kind")

        root_flat = expand_node(self.root, 0)
        flat = FlatProgram(out_nodes, root_flat, bounds=b)
        if bounds is None:
            self._flat_cache = flat
        return flat

    def eval(self, P: np.ndarray, gradient: bool = False):
        return self.flatten().eval(P, gradient=gradient)

    def structural_hash(self) -> str:
        return serialize_digest(self)

    def stats(self) -> Dict[str, Any]:
        flat = self.flatten()
        ops: Dict[str, int] = {}
        for nd in flat.nodes:
            key = f"{nd.kind}:{nd.op}"
            ops[key] = ops.get(key, 0) + 1
        # expanded primitive/operator counts vs definitions
        return {
            "valid": True,
            "nodes": len(self.nodes),
            "definitions": len(self.definitions),
            "flat_nodes": len(flat.nodes),
            "flat_depth": flat.depth(),
            "ops": dict(sorted(ops.items())),
            "primitives": sum(1 for n in flat.nodes if n.kind == "primitive"),
            "combines": sum(1 for n in flat.nodes if n.kind == "combine"),
            "transforms": sum(1 for n in flat.nodes if n.kind == "transform"),
            "residuals": sum(1 for n in flat.nodes if n.kind == "residual"),
            "calls": sum(1 for n in self.nodes if n.kind == "call"),
            "unique_definitions": len({d.hash for d in self.definitions}),
            "shared_references": sum(1 for n in self.nodes if n.kind == "call"),
        }


@dataclass(frozen=True)
class FlatNode:
    kind: str
    op: str
    children: Tuple[int, ...]
    params: Tuple[float, ...]


class FlatProgram:
    """Flattened executable SDF program with forward-mode analytic gradients."""

    def __init__(self, nodes: Sequence[FlatNode], root: int,
                 bounds: Optional[Dict[str, int]] = None):
        self.nodes = list(nodes)
        self.root = int(root)
        self.validate(bounds)

    def validate(self, bounds: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        b = dict(DEFAULT_BOUNDS)
        if bounds:
            b.update(bounds)
        if len(self.nodes) > b["max_flat_nodes"]:
            raise ValueError("flat program exceeds max_flat_nodes")
        if not (0 <= self.root < len(self.nodes)):
            raise ValueError("flat root out of range")
        depths = []
        for i, nd in enumerate(self.nodes):
            if nd.kind == "const":
                if len(nd.children) != 0 or len(nd.params) != 1 or not math.isfinite(nd.params[0]):
                    raise ValueError("flat const invalid")
                depths.append(0)
            elif nd.kind == "primitive":
                if len(nd.children) != 0:
                    raise ValueError("flat primitive has children")
                canonical_primitive_params(nd.op, nd.params)
                depths.append(0)
            elif nd.kind == "combine":
                if len(nd.children) != 2 or any(not (0 <= c < i) for c in nd.children):
                    raise ValueError("flat combine invalid")
                if nd.op not in COMBINE_OPS:
                    raise ValueError("flat combine op invalid")
                if nd.op in COMBINE_K_PARAM:
                    if len(nd.params) != 1 or not math.isfinite(nd.params[0]) or nd.params[0] <= 0:
                        raise ValueError("flat smooth combine k must be positive")
                elif nd.params:
                    raise ValueError("flat hard combine takes no params")
                depths.append(1 + max(depths[c] for c in nd.children))
            elif nd.kind == "transform":
                if len(nd.children) != 1 or not (0 <= nd.children[0] < i):
                    raise ValueError("flat transform invalid")
                if nd.op not in TRANSFORM_OPS:
                    raise ValueError("flat transform op invalid")
                if len(nd.params) != PARAM_COUNTS[nd.op]:
                    raise ValueError("flat transform param count")
                if nd.op in ("scale_uniform", "scale_anisotropic", "repeat_translate", "repeat_radial"):
                    if any(p <= 1e-9 for p in nd.params):
                        raise ValueError("flat transform scale/period must be positive")
                if nd.op == "rotate":
                    normalize_quat(nd.params)
                depths.append(1 + depths[nd.children[0]])
            elif nd.kind == "residual":
                if nd.op != "local_poly" or len(nd.children) != 1 or nd.children[0] >= i:
                    raise ValueError("flat residual invalid")
                if len(nd.params) != PARAM_COUNTS["residual"]:
                    raise ValueError("flat residual params")
                depths.append(1 + depths[nd.children[0]])
            else:
                raise ValueError("unknown flat node kind")
            if any(not math.isfinite(float(p)) for p in nd.params):
                raise ValueError("flat node non-finite param")
        if len(self.nodes) > b["max_instructions"]:
            raise ValueError("flat program exceeds max_instructions")
        return {"valid": True, "nodes": len(self.nodes), "depth": max(depths) if depths else 0}

    def depth(self) -> int:
        memo: Dict[int, int] = {}

        def rec(i):
            if i in memo:
                return memo[i]
            nd = self.nodes[i]
            d = 0 if not nd.children else 1 + max(rec(c) for c in nd.children)
            memo[i] = d
            return d

        return rec(self.root)

    def eval(self, P: np.ndarray, gradient: bool = False):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        vals: List[np.ndarray] = []
        grads: List[np.ndarray] = []
        for i, nd in enumerate(self.nodes):
            if nd.kind == "const":
                f = np.full(P.shape[0], float(nd.params[0]))
                g = np.zeros_like(P)
            elif nd.kind == "primitive":
                f, g = primitive_value_grad(nd.op, nd.params, P)
            elif nd.kind == "combine":
                a, ga = vals[nd.children[0]], grads[nd.children[0]]
                b, gb = vals[nd.children[1]], grads[nd.children[1]]
                f, g = combine_value_grad(nd.op, nd.params, a, ga, b, gb)
            elif nd.kind == "transform":
                child = nd.children[0]
                base_f, base_g = vals[child], grads[child]

                def child_fn(Q):
                    # This callback evaluates only the child field at Q, not
                    # the whole prefix; to keep vectorized DAG evaluation we
                    # retroactively evaluate child nodes at Q only if the
                    # child is a simple subtree. Instead, evaluate child
                    # recursively via recursive helper for correctness.
                    return self._eval_subtree(child, Q)

                f, g = transform_value_grad(nd.op, nd.params, P, child_fn)
            elif nd.kind == "residual":
                base, gbase = vals[nd.children[0]], grads[nd.children[0]]
                rf, rg = residual_value_grad(nd.params, P)
                f, g = base + rf, gbase + rg
            else:
                raise ValueError(nd.kind)
            vals.append(f)
            grads.append(g)
        out_f = vals[self.root]
        return (out_f, grads[self.root]) if gradient else out_f

    def _eval_subtree(self, node_id: int, P: np.ndarray):
        """Recursively evaluate a subtree at a transformed point batch."""
        nd = self.nodes[node_id]
        if nd.kind == "const":
            return np.full(P.shape[0], float(nd.params[0])), np.zeros_like(P)
        if nd.kind == "primitive":
            return primitive_value_grad(nd.op, nd.params, P)
        if nd.kind == "combine":
            a, ga = self._eval_subtree(nd.children[0], P)
            b, gb = self._eval_subtree(nd.children[1], P)
            return combine_value_grad(nd.op, nd.params, a, ga, b, gb)
        if nd.kind == "transform":
            return transform_value_grad(
                nd.op, nd.params, P,
                lambda Q: self._eval_subtree(nd.children[0], Q),
            )
        if nd.kind == "residual":
            base, gbase = self._eval_subtree(nd.children[0], P)
            rf, rg = residual_value_grad(nd.params, P)
            return base + rf, gbase + rg
        raise ValueError(nd.kind)


# ---------------------------------------------------------------------------
# Program builder with canonical hash-consing
# ---------------------------------------------------------------------------

class ProgramBuilder:
    def __init__(self, definitions: Optional[List[Definition]] = None):
        self.nodes: List[Node] = []
        self._intern: Dict[str, int] = {}
        self._hcache: Dict[int, str] = {}
        self.definitions: List[Definition] = list(definitions or [])
        self.param_counts: List[int] = [d.num_params for d in self.definitions]

    @staticmethod
    def _hp(p) -> str:
        if isinstance(p, ParamRef):
            return f"ref{p.index}"
        return repr(_cf(float(p)))

    def _add(self, nd: Node) -> int:
        child_hashes = [self._node_hash_by_id(c) for c in nd.children]
        if nd.kind == "call":
            hkey = f"call|{nd.def_id}|{','.join(self._hp(a) for a in nd.args)}|{','.join(self._hp(v) for v in nd.xform)}"
        else:
            hkey = nd.canonical_key(child_hashes, self._hp)
        if hkey in self._intern:
            return self._intern[hkey]
        nid = len(self.nodes)
        self.nodes.append(nd)
        self._hcache[nid] = hashlib.sha256(hkey.encode()).hexdigest()
        self._intern[hkey] = nid
        return nid

    def const(self, value: float) -> int:
        return self._add(Node("const", "const", (), (_cf(value),)))

    def primitive(self, op: str, params: Sequence[float]) -> int:
        cp = canonical_primitive_params(op, params)
        return self._add(Node("primitive", op, (), cp))

    def combine(self, op: str, a: int, b: int, k: Optional[float] = None) -> int:
        if op not in COMBINE_OPS:
            raise ValueError(f"unknown combine op {op}")
        if op in COMBINE_K_PARAM:
            if k is None or k <= 0:
                raise ValueError("smooth combine requires positive k")
            params = (_cf(k),)
        else:
            params = ()
        # canonicalize commutative ops by child structural hash then rebuild
        if op in ("union", "intersect", "smooth_union", "smooth_intersect", "add"):
            ha = self._node_hash_by_id(a)
            hb = self._node_hash_by_id(b)
            if hb < ha:
                a, b = b, a
        return self._add(Node("combine", op, (a, b), params))

    def _node_hash_by_id(self, nid: int) -> str:
        cache = self._hcache
        if nid in cache:
            return cache[nid]
        nd = self.nodes[nid]
        h = hashlib.sha256(nd.canonical_key([self._node_hash_by_id(c) for c in nd.children], self._hp).encode()).hexdigest()
        cache[nid] = h
        return h

    def transform(self, op: str, child: int, params: Sequence[float]) -> int:
        if op not in TRANSFORM_OPS:
            raise ValueError(f"unknown transform {op}")
        if len(params) != PARAM_COUNTS[op]:
            raise ValueError("transform param count")
        if op == "rotate":
            params = normalize_quat(params)
        elif op in ("reflect", "symmetry_fold"):
            n = np.asarray(params[:3], dtype=np.float64)
            ln = float(np.linalg.norm(n))
            if ln < 1e-9:
                raise ValueError("zero normal")
            n /= ln
            params = tuple(float(x) for x in n) + (float(params[3]),)
        else:
            params = tuple(_cf(float(p)) for p in params)
            if op in ("scale_uniform", "scale_anisotropic", "repeat_translate") and any(p <= 1e-9 for p in params):
                raise ValueError("transform scale/period must be positive")
            if op == "repeat_radial" and (params[0] < 2.0 or abs(params[0] - round(params[0])) > 1e-6):
                raise ValueError("repeat_radial sectors must be integer >= 2")
        return self._add(Node("transform", op, (child,), params))

    def residual(self, child: int, center, half, blend: float, coeffs: Sequence[float]) -> int:
        if len(coeffs) != 10:
            raise ValueError("local residual needs 10 quadratic coefficients")
        params = tuple(float(x) for x in center) + tuple(float(x) for x in half) + (float(blend),) + tuple(float(x) for x in coeffs)
        return self._add(Node("residual", "local_poly", (child,), tuple(_cf(v) for v in params)))

    def add_definition(self, name: str, num_params: int, nodes: Sequence[Node], root: int) -> int:
        d = Definition(name=name, num_params=int(num_params), root=int(root), nodes=list(nodes))
        # canonicalize numeric primitive params that are not refs
        d.nodes = d.canonical_parameters()
        d.validate()
        # reject cyclic/forward call inside def
        di = len(self.definitions)
        for nd in d.nodes:
            if nd.kind == "call" and (nd.def_id is None or nd.def_id >= di):
                raise ValueError("definition call must reference earlier definition")
        self.definitions.append(d)
        self.param_counts.append(d.num_params)
        return len(self.definitions) - 1

    def call(self, def_id: int, args: Sequence[float], xform: Sequence[float]) -> int:
        if not (0 <= def_id < len(self.definitions)):
            raise ValueError("def_id out of range")
        if len(args) != self.definitions[def_id].num_params:
            raise ValueError("call arg count mismatch")
        if len(xform) != 9:
            raise ValueError("call xform needs 9 values")
        tx, ty, tz, qw, qx, qy, qz, s, refl = [float(v) for v in xform]
        xf = (tx, ty, tz, *normalize_quat((qw, qx, qy, qz)), s, float(int(round(refl))))
        argsf = tuple(_cf(a) for a in args)
        return self._add(Node("call", "call", (), (), def_id, argsf, xf))

    def build(self, root: int, bounds: Optional[Dict[str, int]] = None) -> Program:
        prog = Program(self.nodes, root, self.definitions)
        if bounds:
            prog.validate(bounds)
        return prog


# ---------------------------------------------------------------------------
# Serialization / digest
# ---------------------------------------------------------------------------

MAGIC_PROGRAM = b"STRP"
MAGIC_DEF = b"STRD"
FORMAT_VERSION = 1


def _pack_param_token(p) -> bytes:
    if isinstance(p, ParamRef):
        return b"\xff" + struct.pack("<H", p.index)
    return b"\x00" + struct.pack("<f", float(p))


def _unpack_param_token(buf: bytes, off: int):
    tag = buf[off]
    if tag == 0xFF:
        idx = struct.unpack_from("<H", buf, off + 1)[0]
        return ParamRef(idx), off + 3
    val = struct.unpack_from("<f", buf, off + 1)[0]
    return float(val), off + 5


def _pack_node(nd: Node, def_id_override: Optional[int] = None) -> bytes:
    key = ("residual", "local_poly") if nd.kind == "residual" else ("const", "const") if nd.kind == "const" else (nd.kind, nd.op)
    if key not in OPCODES:
        raise ValueError(f"cannot serialize node {nd.kind}:{nd.op}")
    out = bytearray()
    out.append(OPCODES[key])
    out.append(len(nd.children))
    for c in nd.children:
        out += struct.pack("<I", int(c))
    out.append(len(nd.params))
    for p in nd.params:
        out += _pack_param_token(p)
    if nd.kind == "call":
        out += struct.pack("<I", int(nd.def_id))
        out.append(len(nd.args))
        for a in nd.args:
            out += struct.pack("<f", float(a))
        identity_xform = (abs(float(nd.xform[0])) + abs(float(nd.xform[1])) + abs(float(nd.xform[2])) < 1e-12
                          and abs(float(nd.xform[3]) - 1.0) < 1e-7
                          and abs(float(nd.xform[4])) + abs(float(nd.xform[5])) + abs(float(nd.xform[6])) < 1e-12
                          and abs(float(nd.xform[7]) - 1.0) < 1e-7
                          and abs(float(nd.xform[8])) < 1e-7)
        if identity_xform:
            out.append(0)
        else:
            out.append(len(nd.xform))
            for v in nd.xform:
                out += struct.pack("<f", float(v))
    return bytes(out)


def _unpack_node(buf: bytes, off: int):
    opcode = buf[off]
    off += 1
    nchild = buf[off]
    off += 1
    children = []
    for _ in range(nchild):
        children.append(struct.unpack_from("<I", buf, off)[0])
        off += 4
    nparam = buf[off]
    off += 1
    params = []
    for _ in range(nparam):
        p, off = _unpack_param_token(buf, off)
        params.append(p)
    if opcode == OPCODES[("call", "call")]:
        def_id = struct.unpack_from("<I", buf, off)[0]
        off += 4
        nargs = buf[off]
        off += 1
        args = []
        for _ in range(nargs):
            args.append(struct.unpack_from("<f", buf, off)[0])
            off += 4
        nx = buf[off]
        off += 1
        if nx == 0:
            xform = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        else:
            xform = []
            for _ in range(nx):
                xform.append(struct.unpack_from("<f", buf, off)[0])
                off += 4
        return Node("call", "call", (), (), def_id, tuple(args), tuple(xform)), off
    key = OPCODE_LOOKUP.get(opcode)
    if key is None:
        raise ValueError("unknown opcode")
    kind, op = key
    return Node(kind, op, tuple(children), tuple(params)), off


def _definition_payload(d: Definition) -> bytes:
    out = bytearray()
    out += struct.pack("<II", d.num_params, d.root)
    out += struct.pack("<I", len(d.nodes))
    for nd in d.nodes:
        out += _pack_node(nd)
    return bytes(out)


def serialize_program(prog: Program) -> bytes:
    body = bytearray()
    body += struct.pack("<I", prog.root)
    body += struct.pack("<I", len(prog.nodes))
    for nd in prog.nodes:
        body += _pack_node(nd)
    body += struct.pack("<I", len(prog.definitions))
    for d in prog.definitions:
        payload = _definition_payload(d)
        body += struct.pack("<I", len(payload))
        body += payload
    header = MAGIC_PROGRAM + struct.pack("<II", FORMAT_VERSION, len(body))
    crc = zlib.crc32(header + body) & 0xFFFFFFFF
    data = header + struct.pack("<I", crc) + body
    if len(data) > DEFAULT_BOUNDS["max_serialized_bytes"]:
        raise ValueError("serialized program exceeds max bytes")
    return data


def deserialize_program(data: bytes) -> Program:
    if not isinstance(data, (bytes, bytearray)) or len(data) < 16:
        raise ValueError("truncated program payload")
    if data[:4] != MAGIC_PROGRAM:
        raise ValueError("bad program magic")
    version, body_len = struct.unpack_from("<II", data, 4)
    if version != FORMAT_VERSION:
        raise ValueError("unsupported program version")
    crc_stored = struct.unpack_from("<I", data, 12)[0]
    body = bytes(data[16:])
    if len(body) != body_len:
        raise ValueError("program length mismatch")
    if (zlib.crc32(data[:12] + body) & 0xFFFFFFFF) != crc_stored:
        raise ValueError("program CRC mismatch")
    off = 0
    root = struct.unpack_from("<I", body, off)[0]; off += 4
    n = struct.unpack_from("<I", body, off)[0]; off += 4
    if n > DEFAULT_BOUNDS["max_nodes"]:
        raise ValueError("program node count exceeds budget")
    nodes = []
    for _ in range(n):
        nd, off = _unpack_node(body, off)
        nodes.append(nd)
    ndefs = struct.unpack_from("<I", body, off)[0]; off += 4
    if ndefs > DEFAULT_BOUNDS["max_definitions"]:
        raise ValueError("too many definitions")
    defs = []
    for di in range(ndefs):
        ln = struct.unpack_from("<I", body, off)[0]; off += 4
        sub = body[off:off + ln]; off += ln
        if len(sub) != ln:
            raise ValueError("truncated definition")
        so = 0
        nparams, droot = struct.unpack_from("<II", sub, so); so += 8
        nnodes = struct.unpack_from("<I", sub, so)[0]; so += 4
        dnodes = []
        for _ in range(nnodes):
            nd, so = _unpack_node(sub, so)
            if nd.kind not in NODE_KINDS:
                raise ValueError("unsupported definition node")
            dnodes.append(nd)
        if so != len(sub):
            raise ValueError("definition trailing bytes")
        d = Definition(name=f"def{di}", num_params=int(nparams), root=int(droot), nodes=dnodes)
        # Definition.validate is called later by Program; check refs here:
        for nd in d.nodes:
            if nd.kind == "call":
                if nd.def_id is None or nd.def_id >= di:
                    raise ValueError("definition cyclic reference")
        defs.append(d)
    if off != len(body):
        raise ValueError("program trailing bytes")
    return Program(nodes, root, defs)


def serialize_digest(prog: Program) -> str:
    return hashlib.sha256(serialize_program(prog)).hexdigest()


def validate_definition_acyclic(defs: Sequence[Definition]) -> None:
    for di, d in enumerate(defs):
        for nd in d.nodes:
            if nd.kind == "call":
                if nd.def_id is None or nd.def_id >= di:
                    raise ValueError("cyclic or forward definition reference")


def program_bytes(prog: Program) -> bytes:
    return serialize_program(prog)
