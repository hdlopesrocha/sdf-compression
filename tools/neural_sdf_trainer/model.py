"""Analytical expression trees, spatial hierarchy, evaluation and FLDD/.nevs export."""
from __future__ import annotations
import copy
import json
import math
import os
import struct
from dataclasses import dataclass, field, asdict
from typing import Any, List, Optional, Tuple
import numpy as np

# Primitive types (match sdfc::PrimType)
PRIM_NAMES = ["sphere", "ellipsoid", "box", "rounded_box", "capsule", "cylinder", "cone", "torus", "plane"]
PRIM_IDS = {n: i for i, n in enumerate(PRIM_NAMES)}
# Op enums (match GLSL neural_field / C++ NeuralOpcode)
OP_PRIM = 0
OP_DICT = 1
OP_UNION = 2
OP_INTERSECT = 3
OP_SUBTRACT = 4
OP_SMOOTH_UNION = 5
OP_SMOOTH_INTERSECT = 6
OP_SMOOTH_SUBTRACT = 7
OP_ADD = 8
OP_POLY = 9
OP_POLY_DICT = 10
OP_NAMES = ["primitive", "dictionary-ref", "union", "intersect", "subtract", "smooth-union",
            "smooth-intersect", "smooth-subtract", "add", "polynomial-residual",
            "polynomial-template"]
OP_IDS = {n: i for i, n in enumerate(OP_NAMES)}
# C++ node flags
NODE_FLAG_LEAF = 1
NODE_FLAG_HAS_RESIDUAL = 2
NODE_FLAG_NEAR_SURF = 4
FOLD_MIRROR_X, FOLD_MIRROR_Y, FOLD_MIRROR_Z = 1, 2, 4
FOLD_REPEAT_X, FOLD_REPEAT_Y, FOLD_REPEAT_Z = 8, 16, 32
FOLD_RADIAL = 64
# High flag bit (ignored by folding) selects the conservative 1-Lipschitz ellipsoid SDF:
# (||q/r|| - 1) * min(r), which has the same exact ellipsoid zero set and gradient norm <= 1
# everywhere (the classic approximate ellipsoid SDF has unbounded gradients near its center).
FOLD_LIPSCHITZ_ELLIPSOID = 128


def _v3(x):
    return np.asarray(x, dtype=np.float64)


def _quat_normalize(q):
    q = np.asarray(q, dtype=np.float64)
    l = np.linalg.norm(q)
    if l < 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0])
    q = q / l
    if q[3] < 0:
        q = -q
    return q


def quat_from_matrix(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s; x = (m[2, 1] - m[1, 2]) / s; y = (m[0, 2] - m[2, 0]) / s; z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s; x = 0.25 * s; y = (m[0, 1] + m[1, 0]) / s; z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s; x = (m[0, 1] + m[1, 0]) / s; y = 0.25 * s; z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s; x = (m[0, 2] + m[2, 0]) / s; y = (m[1, 2] + m[2, 1]) / s; z = 0.25 * s
    return _quat_normalize([x, y, z, w])


def quat_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = _quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotate_vec(v: np.ndarray, q: np.ndarray) -> np.ndarray:
    qn = _quat_normalize(q)
    qv = qn[:3]
    w = qn[3]
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def rotate_points(points: np.ndarray, q: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    qn = _quat_normalize(q)
    qv = qn[:3]; w = qn[3]
    t = 2.0 * np.cross(np.broadcast_to(qv, points.shape), points)
    return points + w * t + np.cross(np.broadcast_to(qv, points.shape), t)


def apply_folds(q: np.ndarray, flags: int, fp: np.ndarray) -> np.ndarray:
    q = np.array(q, copy=True)
    if flags & (FOLD_MIRROR_X | FOLD_MIRROR_Y | FOLD_MIRROR_Z):
        if flags & FOLD_MIRROR_X: q[..., 0] = np.abs(q[..., 0])
        if flags & FOLD_MIRROR_Y: q[..., 1] = np.abs(q[..., 1])
        if flags & FOLD_MIRROR_Z: q[..., 2] = np.abs(q[..., 2])
    if flags & (FOLD_REPEAT_X | FOLD_REPEAT_Y | FOLD_REPEAT_Z):
        if (flags & FOLD_REPEAT_X) and fp[0] > 1e-6: q[..., 0] -= fp[0] * np.round(q[..., 0] / fp[0])
        if (flags & FOLD_REPEAT_Y) and fp[1] > 1e-6: q[..., 1] -= fp[1] * np.round(q[..., 1] / fp[1])
        if (flags & FOLD_REPEAT_Z) and fp[2] > 1e-6: q[..., 2] -= fp[2] * np.round(q[..., 2] / fp[2])
    if (flags & FOLD_RADIAL) and fp[3] > 1.5:
        n = fp[3]
        sector = 2.0 * math.pi / n
        ang = np.arctan2(q[..., 2], q[..., 0])
        folded = np.mod(ang + 0.5 * sector, sector) - 0.5 * sector
        r = np.sqrt(q[..., 0] ** 2 + q[..., 2] ** 2)
        q[..., 0] = r * np.cos(folded)
        q[..., 2] = r * np.sin(folded)
    return q


def conservative_ellipsoid_sdf(q: np.ndarray, radii) -> np.ndarray:
    """1-Lipschitz conservative ellipsoid bound with exact zero surface.

    gradient norm <= 1 everywhere and the value is non-positive inside, so it is safe for
    conservative sphere tracing; the classic ``k0*(k0-1)/k1`` approximation has gradient
    spikes near the centre for anisotropic ellipsoids.
    """
    r = np.maximum(np.asarray(radii, dtype=np.float64)[:3], 1e-5)
    k0 = np.linalg.norm(np.asarray(q, dtype=np.float64) / r, axis=-1)
    return (k0 - 1.0) * float(np.min(r))


def residual_window_np(u: np.ndarray, delta: float):
    """C1 residual correction window used by the Lipschitz-constrained type-14 hierarchy.

    Node-local correction polynomials are multiplied by this smooth compact-support window
    (per axis), which is exactly zero with zero gradient throughout the octree neighbour
    blending band ``|u| >= 1 - 2*delta``.  Consequently sibling/parent node values agree
    exactly in the blending band and the runtime's smooth octree blending introduces no
    spurious gradient spikes.  Returns ``(window, dwindow/du)`` with shapes (N,) and (N,3).
    """
    u = np.asarray(u, dtype=np.float64)
    delta = max(abs(float(delta)), 1e-4)
    edge = max(0.55, 1.0 - 2.0 * delta)
    inner = max(edge - 0.30, 0.0)
    inv = 1.0 / max(edge - inner, 1e-3)
    au = np.abs(u)
    s = np.clip((edge - au) * inv, 0.0, 1.0)
    w = s * s * (3.0 - 2.0 * s)
    ds = (-np.sign(u) * inv) * ((s > 0.0) & (s < 1.0))
    dw = 6.0 * s * (1.0 - s) * ds
    win = w[..., 0] * w[..., 1] * w[..., 2]
    dW = np.stack([
        dw[..., 0] * w[..., 1] * w[..., 2],
        w[..., 0] * dw[..., 1] * w[..., 2],
        w[..., 0] * w[..., 1] * dw[..., 2],
    ], axis=-1)
    return win, dW


def primitive_sdf_local(prim_type: int, shape: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.asarray(shape, dtype=np.float64)
    if prim_type == 0:  # sphere
        return np.linalg.norm(q, axis=-1) - p[0]
    if prim_type == 1:  # ellipsoid (matches shader sdEllipsoid)
        r = np.maximum(p[0:3], 1e-5)
        inv = p[4:7] if p[4] > 0 else 1.0 / r
        qr = q * inv
        k0 = np.linalg.norm(qr, axis=-1)
        k1 = np.linalg.norm(qr * inv, axis=-1)
        d = k0 * (k0 - 1.0) / np.maximum(k1, 1e-8)
        return np.where(k1 < 1e-8, -np.min(r), d)
    if prim_type == 2:  # box
        b = p[0:3]
        d = np.abs(q) - b
        return np.linalg.norm(np.maximum(d, 0.0), axis=-1) + np.minimum(np.max(d, axis=-1), 0.0)
    if prim_type == 3:  # rounded box
        b = p[0:3]; r = min(p[3], float(np.min(b)) * 0.999)
        return primitive_sdf_local(2, np.array([b[0] - r, b[1] - r, b[2] - r, 0, 0, 0, 0, 0]), q) - r
    if prim_type == 4:  # capsule Y
        h = p[0]; r = p[1]
        q2 = np.array(q, copy=True)
        q2[..., 1] -= np.clip(q2[..., 1], -h, h)
        return np.linalg.norm(q2, axis=-1) - r
    if prim_type == 5:  # capped cylinder Y
        h = p[0]; r = p[1]
        dx = np.sqrt(q[..., 0] ** 2 + q[..., 2] ** 2) - r
        dy = np.abs(q[..., 1]) - h
        return np.minimum(np.maximum(dx, dy), 0.0) + np.sqrt(np.maximum(dx, 0.0) ** 2 + np.maximum(dy, 0.0) ** 2)
    if prim_type == 6:  # capped cone Y
        h = p[0]; r1 = p[1]; r2 = p[2]
        qx = np.sqrt(q[..., 0] ** 2 + q[..., 2] ** 2)
        qy = q[..., 1]
        k1x = r2; k1y = h; k2x = r2 - r1; k2y = 2.0 * h
        cax = qx - np.minimum(qx, np.where(qy < 0.0, r1, r2)); cay = np.abs(qy) - h
        t = np.clip(((k1x - qx) * k2x + (k1y - qy) * k2y) / max(k2x * k2x + k2y * k2y, 1e-8), 0.0, 1.0)
        cbx = qx - k1x + k2x * t; cby = qy - k1y + k2y * t
        s = np.where((cbx < 0.0) & (cay < 0.0), -1.0, 1.0)
        d2 = np.minimum(cax * cax + cay * cay, cbx * cbx + cby * cby)
        return s * np.sqrt(d2)
    if prim_type == 7:  # torus Y
        R = p[0]; r = p[1]
        tx = np.sqrt(q[..., 0] ** 2 + q[..., 2] ** 2) - R
        return np.sqrt(tx * tx + q[..., 1] ** 2) - r
    if prim_type == 8:  # plane Y: y - h
        return q[..., 1] - p[0]
    return np.full(q.shape[:-1], 1e9)


def smin_poly(a, b, k):
    if k <= 1e-6:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax_poly(a, b, k):
    return -smin_poly(-a, -b, k)


def poly_eval_np(c: np.ndarray, u: np.ndarray, terms: int = 2) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    lim = len(c)
    if terms <= 0: lim = 1
    elif terms <= 1: lim = min(lim, 4)
    lim = max(1, min(10, lim))
    x = u[..., 0]; y = u[..., 1]; z = u[..., 2]
    basis = [np.ones_like(x), x, y, z, x * x, x * y, x * z, y * y, y * z, z * z]
    val = np.zeros_like(x)
    for i in range(lim):
        val = val + c[i] * basis[i]
    return val


def poly_grad_np(c: np.ndarray, u: np.ndarray, terms: int = 2) -> np.ndarray:
    """Gradient d(poly_val)/d(u) of the 10-coefficient local quadratic basis.

    The runtime value of a residual polynomial node is ``half * poly(u)`` with
    ``u = (p - center) / half``; its world-space gradient is therefore exactly
    ``poly_grad_np(coeffs, u)`` (the ``half`` factors cancel).
    """
    c = np.asarray(c, dtype=np.float64)
    lim = len(c)
    if terms <= 0: lim = 1
    elif terms <= 1: lim = min(lim, 4)
    lim = max(1, min(10, lim))
    x = u[..., 0]; y = u[..., 1]; z = u[..., 2]
    gx = np.zeros_like(x); gy = np.zeros_like(x); gz = np.zeros_like(x)
    if lim > 1: gx = gx + c[1]
    if lim > 2: gy = gy + c[2]
    if lim > 3: gz = gz + c[3]
    if lim > 4: gx = gx + 2.0 * c[4] * x
    if lim > 5:
        gx = gx + c[5] * y
        gy = gy + c[5] * x
    if lim > 6:
        gx = gx + c[6] * z
        gz = gz + c[6] * x
    if lim > 7: gy = gy + 2.0 * c[7] * y
    if lim > 8:
        gy = gy + c[8] * z
        gz = gz + c[8] * y
    if lim > 9: gz = gz + 2.0 * c[9] * z
    return np.stack([gx, gy, gz], axis=-1)


@dataclass
class PrimitiveNode:
    type: int = 0
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    quat: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    shape: np.ndarray = field(default_factory=lambda: np.zeros(8))
    amp: float = 1.0
    bias: float = 0.0
    fold_flags: int = 0
    fold_params: np.ndarray = field(default_factory=lambda: np.zeros(4))

    def copy(self):
        return PrimitiveNode(self.type, self.center.copy(), self.quat.copy(), self.scale.copy(),
                             self.shape.copy(), float(self.amp), float(self.bias), int(self.fold_flags), self.fold_params.copy())

    def eval(self, p, dicts, center, half, terms=2, reduced=False):
        sc = np.asarray(self.scale, dtype=np.float64)
        safe = np.where(np.abs(sc) < 1e-5, np.where(sc < 0, -1e-5, 1e-5), sc)
        local = rotate_points(p - self.center, self.quat) / safe
        local = apply_folds(local, self.fold_flags, self.fold_params)
        if self.type == 1 and (int(self.fold_flags) & FOLD_LIPSCHITZ_ELLIPSOID):
            d = conservative_ellipsoid_sdf(local, self.shape)
        else:
            d = primitive_sdf_local(self.type, self.shape, local)
        sf = float(min(abs(safe[0]), min(abs(safe[1]), abs(safe[2]))))
        return self.amp * sf * d + self.bias

    def to_dict(self):
        return {"kind": "primitive", "type": int(self.type), "center": self.center.tolist(), "quat": self.quat.tolist(),
                "scale": self.scale.tolist(), "shape": self.shape.tolist(), "amp": float(self.amp), "bias": float(self.bias),
                "fold_flags": int(self.fold_flags), "fold_params": self.fold_params.tolist()}

    @staticmethod
    def from_dict(d):
        return PrimitiveNode(int(d["type"]), _v3(d["center"]), _quat_normalize(d["quat"]), _v3(d["scale"]),
                             np.asarray(d.get("shape", [0] * 8), dtype=np.float64), float(d.get("amp", 1.0)),
                             float(d.get("bias", 0.0)), int(d.get("fold_flags", 0)),
                             np.asarray(d.get("fold_params", [0] * 4), dtype=np.float64))


@dataclass
class DictRefNode:
    dict_index: int = 0
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    quat: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    amp: float = 1.0
    bias: float = 0.0
    fold_flags: int = 0
    fold_params: np.ndarray = field(default_factory=lambda: np.zeros(4))

    def copy(self):
        return DictRefNode(self.dict_index, self.center.copy(), self.quat.copy(), self.scale.copy(),
                           float(self.amp), float(self.bias), int(self.fold_flags), self.fold_params.copy())

    def eval(self, p, dicts, center, half, terms=2, reduced=False):
        sc = np.asarray(self.scale, dtype=np.float64)
        safe = np.where(np.abs(sc) < 1e-5, np.where(sc < 0, -1e-5, 1e-5), sc)
        local = rotate_points(p - self.center, self.quat) / safe
        local = apply_folds(local, self.fold_flags, self.fold_params)
        if self.dict_index < 0 or self.dict_index >= len(dicts):
            return np.full(p.shape[:-1], 1e9)
        entry = dicts[self.dict_index]
        tree = entry.get("tree")
        if tree is None:
            return np.full(p.shape[:-1], 1e9)
        d = tree.eval(local, dicts, np.zeros(3), 1.0, terms, reduced, allow_dict=False)
        sf = float(min(abs(safe[0]), min(abs(safe[1]), abs(safe[2]))))
        return self.amp * sf * d + self.bias

    def to_dict(self):
        return {"kind": "dict_ref", "dict_index": int(self.dict_index), "center": self.center.tolist(), "quat": self.quat.tolist(),
                "scale": self.scale.tolist(), "amp": float(self.amp), "bias": float(self.bias),
                "fold_flags": int(self.fold_flags), "fold_params": self.fold_params.tolist()}

    @staticmethod
    def from_dict(d):
        return DictRefNode(int(d["dict_index"]), _v3(d["center"]), _quat_normalize(d["quat"]), _v3(d["scale"]),
                           float(d.get("amp", 1.0)), float(d.get("bias", 0.0)), int(d.get("fold_flags", 0)),
                           np.asarray(d.get("fold_params", [0] * 4), dtype=np.float64))


@dataclass
class LocalPolyDictNode:
    """Compact reference to a shared normalized polynomial residual template.

    The node's own octree center/half-size define local coordinates u=(p-center)/half.
    The dictionary entry (kind 2) stores a normalized 10-coefficient quadratic polynomial.
    Value: half * (scale * poly_template(u) + bias). No parameter-pool slots are needed.
    """
    dict_index: int = 0
    scale: float = 1.0
    bias: float = 0.0

    def copy(self):
        return LocalPolyDictNode(int(self.dict_index), float(self.scale), float(self.bias))

    def eval(self, p, dicts, center, half, terms=2, reduced=False):
        if self.dict_index < 0 or self.dict_index >= len(dicts):
            return np.full(p.shape[:-1], 1e9)
        ent = dicts[self.dict_index]
        tr = ent.get("tree") if isinstance(ent, dict) else None
        if tr is None or not isinstance(tr.root, PolyNode):
            return np.full(p.shape[:-1], 1e9)
        u = (p - np.asarray(center, dtype=np.float64)) / max(float(half), 1e-8)
        val = float(half) * (float(self.scale) * poly_eval_np(tr.root.coeffs, u, terms) + float(self.bias))
        if reduced:
            val = np.asarray([float(np.float16(np.clip(v, -65504.0, 65504.0))) for v in np.atleast_1d(val)],
                             dtype=np.float64).reshape(np.shape(val))
        return val

    def to_dict(self):
        return {"kind": "local_poly_dict", "dict_index": int(self.dict_index),
                "scale": float(self.scale), "bias": float(self.bias)}

    @staticmethod
    def from_dict(d):
        return LocalPolyDictNode(int(d["dict_index"]), float(d.get("scale", 1.0)), float(d.get("bias", 0.0)))


@dataclass
class PolyNode:
    coeffs: np.ndarray = field(default_factory=lambda: np.zeros(10))

    def copy(self):
        return PolyNode(self.coeffs.copy())

    def eval(self, p, dicts, center, half, terms=2, reduced=False):
        u = (p - np.asarray(center)) / max(float(half), 1e-8)
        return float(half) * poly_eval_np(self.coeffs, u, terms)

    def to_dict(self):
        return {"kind": "poly", "coeffs": self.coeffs.tolist()}

    @staticmethod
    def from_dict(d):
        return PolyNode(np.asarray(d["coeffs"], dtype=np.float64))


@dataclass
class OperatorNode:
    op: int = OP_UNION
    left: Any = None
    right: Any = None
    k: float = 0.0

    def copy(self):
        return OperatorNode(self.op, self.left.copy() if self.left is not None else None,
                            self.right.copy() if self.right is not None else None, float(self.k))

    def eval(self, p, dicts, center, half, terms=2, reduced=False, allow_dict=True):
        a = self.left.eval(p, dicts, center, half, terms, reduced) if hasattr(self.left, "eval") else self.left
        b = self.right.eval(p, dicts, center, half, terms, reduced) if hasattr(self.right, "eval") else self.right
        if self.op == OP_UNION: return np.minimum(a, b)
        if self.op == OP_INTERSECT: return np.maximum(a, b)
        if self.op == OP_SUBTRACT: return np.maximum(a, -b)
        if self.op == OP_SMOOTH_UNION: return smin_poly(a, b, self.k)
        if self.op == OP_SMOOTH_INTERSECT: return smax_poly(a, b, self.k)
        if self.op == OP_SMOOTH_SUBTRACT: return smax_poly(a, -b, self.k)
        if self.op == OP_ADD: return a + b
        return np.minimum(a, b)

    def to_dict(self):
        return {"kind": "operator", "op": int(self.op), "left": self.left.to_dict(), "right": self.right.to_dict(), "k": float(self.k)}

    @staticmethod
    def from_dict(d):
        return OperatorNode(int(d["op"]), node_from_dict(d["left"]), node_from_dict(d["right"]), float(d.get("k", 0.0)))


def node_from_dict(d):
    k = d.get("kind")
    if k == "primitive": return PrimitiveNode.from_dict(d)
    if k == "dict_ref": return DictRefNode.from_dict(d)
    if k == "local_poly_dict": return LocalPolyDictNode.from_dict(d)
    if k == "poly": return PolyNode.from_dict(d)
    if k == "operator": return OperatorNode.from_dict(d)
    raise ValueError(f"unknown expression node kind: {k}")


class ExprTree:
    def __init__(self, root):
        self.root = root

    def copy(self):
        return ExprTree(self.root.copy())

    def eval(self, p, dicts, center=(0, 0, 0), half=1.0, terms=2, reduced=False, allow_dict=True):
        p = np.asarray(p, dtype=np.float64)
        scalar = p.ndim == 1
        pp = p.reshape(1, 3) if scalar else p
        if isinstance(self.root, OperatorNode):
            val = self.root.eval(pp, dicts, center, half, terms, reduced)
        else:
            val = self.root.eval(pp, dicts, center, half, terms, reduced)
        return float(val[0]) if scalar else val

    def stats(self, allow_dict=True):
        prim = [0]; dref = [0]; instr = [0]
        def walk(n):
            if isinstance(n, PrimitiveNode):
                prim[0] += 1; instr[0] += 1; return True
            if isinstance(n, DictRefNode):
                if not allow_dict: return False
                dref[0] += 1; instr[0] += 1; return True
            if isinstance(n, LocalPolyDictNode):
                if not allow_dict: return False
                dref[0] += 1; instr[0] += 1; return True
            if isinstance(n, PolyNode):
                instr[0] += 1; return True
            if isinstance(n, OperatorNode):
                if not walk(n.left): return False
                if not walk(n.right): return False
                instr[0] += 1; return True
            return False
        ok = walk(self.root)
        return {"instructions": instr[0], "primitives": prim[0], "dict_refs": dref[0], "valid": ok}

    def to_dict(self):
        return {"root": self.root.to_dict()}

    @staticmethod
    def from_dict(d):
        return ExprTree(node_from_dict(d["root"]))

    def leaves(self):
        out = []
        def walk(n):
            if isinstance(n, OperatorNode):
                walk(n.left); walk(n.right)
            else:
                out.append(n)
        walk(self.root); return out


def make_primitive(prim_type: int, center, scale=None, shape=None, quat=None, amp=1.0, bias=0.0,
                   fold_flags=0, fold_params=None):
    if scale is None: scale = np.ones(3)
    if shape is None: shape = np.zeros(8)
    return PrimitiveNode(int(prim_type), _v3(center), _quat_normalize(quat if quat is not None else [0, 0, 0, 1]),
                         _v3(scale), np.asarray(shape, dtype=np.float64).reshape(8) if np.asarray(shape).size >= 8 else np.pad(np.asarray(shape, dtype=np.float64), (0, 8 - np.asarray(shape).size)),
                         float(amp), float(bias), int(fold_flags),
                         np.asarray(fold_params if fold_params is not None else [0, 0, 0, 0], dtype=np.float64))


@dataclass
class NodeRecord:
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    half: float = 0.62
    parent: int = -1
    first_child: int = -1
    depth: int = 0
    flags: int = NODE_FLAG_LEAF
    kind: int = 0                 # 0 absolute, 1 inherit, 2 relative
    tree: Optional[ExprTree] = None
    residual_window: bool = False
    empirical_error: float = 0.0
    rms_error: float = 0.0
    certified_bound: float = 0.0
    lip: float = 1.0
    eval_cost: float = 1.0
    primitive_count: int = 0
    dict_ref_count: int = 0
    candidate_count: int = 0
    pareto_count: int = 0
    decision_code: int = 0
    bound_type: int = 0
    storage_bytes: float = 0.0
    explanation: int = 40
    depth_limited: bool = False
    budget_limited: bool = False
    near_surface: bool = True
    max_available_lod: int = 0
    error_bounds: List[float] = field(default_factory=list)
    rms_bounds: List[float] = field(default_factory=list)
    instr_index: int = 0
    instr_count: int = 0

    def to_dict(self):
        d = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items() if k != "tree"}
        d["tree"] = self.tree.to_dict() if self.tree is not None else None
        return d

    @staticmethod
    def from_dict(d):
        nd = NodeRecord()
        for k, v in d.items():
            if k == "tree":
                nd.tree = ExprTree.from_dict(v) if v is not None else None
            elif k == "center":
                nd.center = np.asarray(v, dtype=np.float64)
            elif hasattr(nd, k):
                setattr(nd, k, v)
        return nd


@dataclass
class SDFModel:
    nodes: List[NodeRecord] = field(default_factory=list)
    dicts: List[dict] = field(default_factory=list)
    max_lods: int = 1
    lod_depth: List[int] = field(default_factory=list)
    blend_delta: float = 0.04
    linear_blend: bool = False
    quant_bits: int = 16
    root_half: float = 0.62
    root_min: np.ndarray = field(default_factory=lambda: np.array([-0.62, -0.62, -0.62]))
    root_max: np.ndarray = field(default_factory=lambda: np.array([0.62, 0.62, 0.62]))
    metadata: dict = field(default_factory=dict)

    @property
    def root_tree(self) -> Optional[ExprTree]:
        return self.nodes[0].tree if self.nodes else None

    @property
    def max_depth(self) -> int:
        return max((n.depth for n in self.nodes), default=0)

    def copy(self):
        m = SDFModel()
        m.nodes = []
        for n in self.nodes:
            c = copy.copy(n)
            c.center = n.center.copy()
            c.tree = n.tree.copy() if n.tree is not None else None
            c.error_bounds = list(n.error_bounds); c.rms_bounds = list(n.rms_bounds)
            m.nodes.append(c)
        m.dicts = []
        for e in self.dicts:
            de = dict(e)
            de["tree"] = e["tree"].copy() if "tree" in e and e["tree"] is not None else None
            m.dicts.append(de)
        m.max_lods = self.max_lods; m.lod_depth = list(self.lod_depth); m.blend_delta = self.blend_delta
        m.linear_blend = bool(self.linear_blend)
        m.quant_bits = self.quant_bits; m.root_half = self.root_half
        m.root_min = self.root_min.copy(); m.root_max = self.root_max.copy()
        m.metadata = copy.deepcopy(self.metadata)
        return m

    def _ancestor_path(self, idx: int):
        path = []
        cur = idx
        while cur >= 0 and len(path) < 16:
            path.append(cur)
            cur = self.nodes[cur].parent
        return path

    def descriptor_flags(self, nd: NodeRecord) -> int:
        f = 0
        if nd.first_child < 0: f |= 1
        if nd.first_child >= 0: f |= 2
        if nd.depth_limited: f |= 4
        if nd.budget_limited: f |= 8
        if nd.bound_type == 1: f |= 16
        if nd.explanation == 48: f |= 32
        if nd.explanation == 49: f |= 64
        if bool(getattr(nd, "residual_window", False)) and nd.kind == 2: f |= 128
        return f

    def eval_node_absolute(self, node_idx: int, pts: np.ndarray, terms: int = 2, reduced: bool = False):
        path = self._ancestor_path(node_idx)
        val = np.zeros(len(pts), dtype=np.float64)
        have = np.zeros(len(pts), dtype=bool)
        for ni in reversed(path):
            nd = self.nodes[ni]
            if nd.kind == 1 or nd.tree is None:
                continue
            v = nd.tree.eval(pts, self.dicts, nd.center, nd.half, terms, reduced)
            if nd.kind == 0:
                val = v.copy(); have[:] = True
            elif nd.kind == 2:
                if bool(getattr(nd, "residual_window", False)):
                    u = (pts - np.asarray(nd.center, dtype=np.float64)) / max(float(nd.half), 1e-8)
                    win, _ = residual_window_np(u, self.blend_delta)
                    v = v * win
                val = np.where(have, val + v, v); have[:] = True
        val = np.where(have, val, 1e9)
        return val

    def evaluate(self, points, lod: int = -1, terms: int = 2, cutoff_depth: Optional[int] = None,
                 reduced: bool = False):
        pts = np.asarray(points, dtype=np.float64)
        single = pts.ndim == 1
        if single: pts = pts.reshape(1, 3)
        N = len(pts)
        if cutoff_depth is None:
            if lod is None or lod < 0:
                cutoff_depth = 10 ** 6
            else:
                lod = int(max(0, min(lod, max(0, self.max_lods - 1))))
                cutoff_depth = int(self.lod_depth[lod]) if lod < len(self.lod_depth) else self.max_depth
        out = np.zeros(N, dtype=np.float64)
        delta = max(abs(self.blend_delta), 1e-4)

        def abs_val(node_idx, idx):
            return self.eval_node_absolute(node_idx, pts[idx], terms, reduced)

        def traverse(node_idx, idx, w):
            if len(idx) == 0: return
            nd = self.nodes[node_idx]
            if nd.first_child < 0 or nd.depth >= cutoff_depth:
                out[idx] += w * abs_val(node_idx, idx)
                return
            u = (pts[idx] - nd.center) / max(nd.half, 1e-8)
            p = np.clip((u + delta) / (2.0 * delta), 0.0, 1.0)
            wp = p if bool(getattr(self, "linear_blend", False)) else p * p * (3.0 - 2.0 * p)
            bx = np.abs(u[:, 0]) < delta; by = np.abs(u[:, 1]) < delta; bz = np.abs(u[:, 2]) < delta
            wx0 = np.where(bx, 1.0 - wp[:, 0], np.where(u[:, 0] < 0, 1.0, 0.0))
            wx1 = np.where(bx, wp[:, 0], np.where(u[:, 0] >= 0, 1.0, 0.0))
            wy0 = np.where(by, 1.0 - wp[:, 1], np.where(u[:, 1] < 0, 1.0, 0.0))
            wy1 = np.where(by, wp[:, 1], np.where(u[:, 1] >= 0, 1.0, 0.0))
            wz0 = np.where(bz, 1.0 - wp[:, 2], np.where(u[:, 2] < 0, 1.0, 0.0))
            wz1 = np.where(bz, wp[:, 2], np.where(u[:, 2] >= 0, 1.0, 0.0))
            for octv in range(8):
                wc = (wx1 if (octv & 1) else wx0) * (wy1 if (octv & 2) else wy0) * (wz1 if (octv & 4) else wz0)
                nw = w * wc
                mask = nw > 1e-4
                if not np.any(mask): continue
                child = nd.first_child + octv
                if child >= len(self.nodes): continue
                traverse(child, idx[mask], nw[mask])
        traverse(0, np.arange(N), np.ones(N))
        return float(out[0]) if single else out

    def evaluate_lod_time(self, points, lod_time: float, terms: int = 2) -> np.ndarray:
        """Evaluate the continuous linear LOD timeline (one second per LOD transition).

        For ``lod_time`` in ``[k, k+1)`` this returns the exact linear field blend
        ``(1 - alpha) * F_k(p) + alpha * F_{k+1}(p)`` with ``alpha = lod_time - k``,
        clamped to ``[0, max_lods - 1]``.  Matches the Vulkan runtime's continuous
        LOD interpolation timeline.
        """
        pts = np.asarray(points, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            pts = pts.reshape(1, 3)
        L = max(1, int(self.max_lods))
        t = float(np.clip(float(lod_time), 0.0, float(max(L - 1, 0))))
        la = int(np.floor(t))
        la = min(max(la, 0), L - 1)
        if la >= L - 1:
            out = self.evaluate(pts, lod=L - 1, terms=terms)
        else:
            alpha = float(t - la)
            if alpha <= 1e-12:
                out = self.evaluate(pts, lod=la, terms=terms)
            elif alpha >= 1.0 - 1e-12:
                out = self.evaluate(pts, lod=la + 1, terms=terms)
            else:
                fa = self.evaluate(pts, lod=la, terms=terms)
                fb = self.evaluate(pts, lod=la + 1, terms=terms)
                out = (1.0 - alpha) * fa + alpha * fb
        return float(out[0]) if single else out

    def evaluate_interpolated(self, points, lod_a: int, lod_b: int, alpha: float,
                              terms: int = 2) -> np.ndarray:
        """Evaluate ``(1 - alpha) * F_lod_a(p) + alpha * F_lod_b(p)`` directly."""
        pts = np.asarray(points, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            pts = pts.reshape(1, 3)
        fa = self.evaluate(pts, lod=int(lod_a), terms=terms)
        fb = self.evaluate(pts, lod=int(lod_b), terms=terms)
        a = float(np.clip(alpha, 0.0, 1.0))
        out = (1.0 - a) * fa + a * fb
        return float(out[0]) if single else out

    def _ensure_bounds(self):
        N = len(self.nodes); L = max(1, int(self.max_lods))
        for i, nd in enumerate(self.nodes):
            if len(nd.error_bounds) != L or len(nd.rms_bounds) != L:
                path = self._ancestor_path(i)
                eb = []; rb = []
                for l in range(L):
                    cutoff = self.lod_depth[l] if l < len(self.lod_depth) else self.max_depth
                    active_idx = 0
                    for k in reversed(path):
                        if self.nodes[k].depth <= cutoff: active_idx = k
                        else: break
                    an = self.nodes[active_idx]
                    b = max(max(an.empirical_error, an.rms_error) * 1.35 + 8e-5, an.rms_error * 1.2 + 5e-5, 1e-4)
                    eb.append(float(b)); rb.append(float(max(an.rms_error, 1e-4)))
                nd.error_bounds = eb; nd.rms_bounds = rb
            if nd.max_available_lod <= 0 and L > 1:
                mv = L - 1
                for l in range(L):
                    if (self.lod_depth[l] if l < len(self.lod_depth) else self.max_depth) >= nd.depth:
                        mv = l; break
                nd.max_available_lod = mv

    def compile_fldd(self):
        quant_bits = 32 if int(self.quant_bits) == 32 else 16
        def qparam(v):
            if quant_bits == 32:
                return float(np.float32(v))
            fv = float(np.float16(np.clip(v, -65504.0, 65504.0)))
            return fv

        instrs = []  # four 32-bit words each (lists [w0,w1,w2,w3])
        params: List[float] = []

        def add_params(vals):
            off = len(params)
            params.extend(qparam(v) for v in vals)
            return off

        def fbits(x):
            return struct.unpack("<I", struct.pack("<f", float(np.float32(x))))[0]

        def emit(node, allow_dict):
            if isinstance(node, PrimitiveNode):
                vals = [node.center[0], node.center[1], node.center[2], node.quat[0], node.quat[1], node.quat[2], node.quat[3],
                        node.scale[0], node.scale[1], node.scale[2], node.amp, node.bias] + list(node.shape) + list(node.fold_params)
                off = add_params(vals)
                instrs.append([OP_PRIM, off, int(node.type), int(node.fold_flags)])
                return
            if isinstance(node, DictRefNode):
                if not allow_dict: raise ValueError("nested dictionary reference is not allowed")
                vals = [node.center[0], node.center[1], node.center[2], node.quat[0], node.quat[1], node.quat[2], node.quat[3],
                        node.scale[0], node.scale[1], node.scale[2], node.amp, node.bias] + list(node.fold_params)
                off = add_params(vals)
                instrs.append([OP_DICT, off, int(node.dict_index), int(node.fold_flags)])
                return
            if isinstance(node, LocalPolyDictNode):
                if not allow_dict:
                    raise ValueError("nested dictionary reference is not allowed")
                instrs.append([OP_POLY_DICT, fbits(float(node.scale)), int(node.dict_index), fbits(float(node.bias))])
                return
            if isinstance(node, PolyNode):
                off = add_params(list(node.coeffs))
                instrs.append([OP_POLY, off, 10, 0])
                return
            if isinstance(node, OperatorNode):
                if node.op not in (OP_UNION, OP_INTERSECT, OP_SUBTRACT, OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT, OP_SMOOTH_SUBTRACT, OP_ADD):
                    raise ValueError("invalid operator")
                emit(node.left, allow_dict); emit(node.right, allow_dict)
                instrs.append([int(node.op), fbits(node.k), 0, 0])
                return
            raise ValueError("unknown expression node")

        # Compile dictionary entries first (no nested dictionary references).
        dict_blocks = []
        for di, ent in enumerate(self.dicts):
            st = len(instrs)
            tree = ent.get("tree")
            if tree is None:
                raise ValueError("dictionary entry must carry a valid expression tree")
            kind = int(ent.get("kind", 0))
            if kind == 0 and not isinstance(tree.root, PrimitiveNode):
                raise ValueError("primitive dictionary entry must contain a primitive template")
            if kind == 2 and not isinstance(tree.root, PolyNode):
                raise ValueError("residual dictionary entry must contain a polynomial template")
            emit(tree.root, False)
            cnt = len(instrs) - st
            if cnt < 1 or cnt > 32:
                raise ValueError(f"dictionary entry {di} exceeds 32 instruction limit or is empty")
            if kind == 0 and cnt != 1:
                raise ValueError("primitive dictionary entry must contain one primitive instruction")
            if kind == 2 and cnt != 1:
                raise ValueError("residual dictionary entry must contain one polynomial instruction")
            dict_blocks.append((st, cnt))

        node_blocks = []
        for ni, nd in enumerate(self.nodes):
            if nd.kind == 1 or nd.tree is None:
                node_blocks.append((0, 0, 0, 0))
                continue
            st = len(instrs)
            emit(nd.tree.root, True)
            cnt = len(instrs) - st
            if cnt > 96: raise ValueError(f"node {ni} expression exceeds 96 instruction limit")
            stt = nd.tree.stats()
            node_blocks.append((st, cnt, stt["primitives"], stt["dict_refs"]))

        N = len(self.nodes); D = len(self.dicts); I = len(instrs)
        desc_base = 16; instr_base = desc_base + 12 * N; dict_base = instr_base + 4 * I
        pool_base = dict_base + 8 * D
        if quant_bits == 16:
            halfs = np.asarray(params, dtype=np.float16).view(np.uint16).astype(np.uint32)
            if len(halfs) % 2 == 1: halfs = np.concatenate([halfs, np.zeros(1, dtype=np.uint32)])
            pool_words = [int(halfs[i]) | (int(halfs[i + 1]) << 16) for i in range(0, len(halfs), 2)]
        else:
            pool_words = [fbits(v) for v in params]
        total_words = pool_base + len(pool_words)
        w = [0] * total_words
        w[0] = 14; w[1] = desc_base; w[2] = instr_base; w[3] = N; w[4] = dict_base; w[5] = quant_bits
        w[6] = 0; w[7] = self.max_depth; w[8] = D; w[9] = I; w[10] = int(self.max_lods)
        w[11] = pool_base; w[12] = len(pool_words); w[13] = 1; w[14] = fbits(self.blend_delta)
        w[15] = (1 if D > 0 else 0) | (2 if quant_bits == 32 else 0) | (4 if bool(getattr(self, "linear_blend", False)) else 0)
        # Dictionary entries.
        for di, ent in enumerate(self.dicts):
            st, cnt = dict_blocks[di]
            b = dict_base + 8 * di
            kind = int(ent.get("kind", 0)) & 0xFF
            flags = int(ent.get("flags", 0)) & 0xFF
            ver = int(ent.get("version", 1)) & 0xFFFF
            w[b + 0] = kind | (flags << 8) | (ver << 16)
            w[b + 1] = instr_base + 4 * st
            w[b + 2] = cnt
            w[b + 3] = fbits(ent.get("radius", 0.0))
            w[b + 4] = fbits(ent.get("error", 0.0))
            w[b + 5] = fbits(ent.get("lip", 0.0))
            usage = int(ent.get("usage", 0)) & 0xFFFF; comp = int(ent.get("complexity", cnt)) & 0xFFFF
            w[b + 6] = usage | (comp << 16)
            w[b + 7] = 0
        # Node descriptors.
        self._ensure_bounds()
        for ni, nd in enumerate(self.nodes):
            st, cnt, pc, dr = node_blocks[ni]
            b = desc_base + 12 * ni
            kind = int(nd.kind)
            flags = self.descriptor_flags(nd)
            w[b + 0] = kind | (flags << 8)
            if kind != 1 and cnt > 0:
                w[b + 1] = instr_base + 4 * st
                w[b + 2] = cnt
            else:
                w[b + 1] = 0; w[b + 2] = 0
            w[b + 3] = fbits(nd.lip)
            w[b + 4] = fbits(nd.empirical_error)
            w[b + 5] = fbits(max(nd.certified_bound, nd.empirical_error))
            w[b + 6] = fbits(nd.eval_cost)
            w[b + 7] = int(pc)
            w[b + 8] = int(dr)
            cand = int(nd.candidate_count) & 0xFF; par = int(nd.pareto_count) & 0xFF
            dec = int(nd.decision_code) & 0xFF; bt = int(nd.bound_type) & 0xFF
            w[b + 9] = cand | (par << 8) | (dec << 16) | (bt << 24)
            # Storage estimate per node.
            local_slots = 0
            for i in range(cnt):
                op = instrs[st + i][0]
                local_slots += 24 if op == OP_PRIM else (16 if op == OP_DICT else (10 if op == OP_POLY else 0))
            w[b + 10] = fbits(48.0 + cnt * 16.0 + ((local_slots * (1 if quant_bits == 16 else 2) + 3) // 4) * 4.0)
            w[b + 11] = 0
        # Instructions.
        for i, ins in enumerate(instrs):
            b = instr_base + 4 * i
            for k in range(4): w[b + k] = int(ins[k]) & 0xFFFFFFFF
        # Pool.
        for i, word in enumerate(pool_words): w[pool_base + i] = int(word) & 0xFFFFFFFF
        # Keep per-node instr indices for NEVS metadata / inspection.
        for ni, nd in enumerate(self.nodes):
            st, cnt, _, _ = node_blocks[ni]
            nd.instr_index = st; nd.instr_count = cnt
        return w

    def validate_fldd(self, words=None):
        w = words if words is not None else self.compile_fldd()
        if len(w) < 16 or w[0] != 14: return False, "header type"
        desc_base, instr_base, N, dict_base = w[1], w[2], w[3], w[4]
        quant, root, max_depth, D, I, max_lods, pool_base, pool_words = w[5], w[6], w[7], w[8], w[9], w[10], w[11], w[12]
        if desc_base != 16 or N <= 0: return False, "desc/node"
        if instr_base != desc_base + 12 * N or dict_base != instr_base + 4 * I: return False, "layout bases"
        if pool_base != dict_base + 8 * D or pool_base + pool_words != len(w): return False, "pool layout"
        if quant not in (16, 32): return False, "quant"
        slots = pool_words * 2 if quant == 16 else pool_words
        def bitsf(u): return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]
        def check_instr(start, count, allow_dict, max_cnt):
            if count < 1 or count > max_cnt: return "count", None, None
            if start < instr_base or start + count * 4 > instr_base + 4 * I: return "range", None, None
            sp = 0; prims = 0; drefs = 0
            for i in range(count):
                b = start + 4 * i
                op = w[b] & 0xFF
                if op == OP_PRIM:
                    typ = w[b + 2]; off = w[b + 1]
                    if typ > 8 or off + 24 > slots: return "primitive params", None, None
                    prims += 1; sp += 1
                elif op == OP_DICT:
                    idx = w[b + 2]; off = w[b + 1]
                    if not allow_dict or idx < 0 or idx >= D or off + 16 > slots: return "dict ref", None, None
                    drefs += 1; sp += 1
                elif op == OP_POLY_DICT:
                    idx = w[b + 2]
                    if not allow_dict or idx < 0 or idx >= D: return "poly dict ref", None, None
                    sc = bitsf(w[b + 1]); bi = bitsf(w[b + 3])
                    if not (math.isfinite(sc) and math.isfinite(bi)): return "poly dict params", None, None
                    drefs += 1; sp += 1
                elif op == OP_POLY:
                    cntc = w[b + 2]; off = w[b + 1]
                    if cntc < 1 or cntc > 10 or off + cntc > slots: return "poly", None, None
                    sp += 1
                elif OP_UNION <= op <= OP_ADD:
                    if sp < 2: return "stack underflow", None, None
                    sp -= 1
                else:
                    return "opcode", None, None
                if sp > 16: return "stack overflow", None, None
            if sp != 1: return "balance", None, None
            return None, prims, drefs
        for d in range(D):
            b = dict_base + 8 * d
            st, cnt = w[b + 1], w[b + 2]
            if (st - instr_base) % 4 != 0: return False, "dict alignment"
            kind = w[b] & 0xFF
            if kind not in (0, 1, 2): return False, "invalid dictionary entry kind"
            if kind in (0, 2) and cnt != 1: return False, "primitive/polynomial dictionary entry must have one instruction"
            if cnt < 1 or cnt > 32: return False, "dictionary entry instruction count out of range"
            err, _, _ = check_instr(st, cnt, False, 32)
            if err: return False, f"dict {d}: {err}"
            if kind == 0 and (w[st] & 0xFF) != OP_PRIM: return False, "primitive dictionary entry is not a primitive"
            if kind == 2 and (w[st] & 0xFF) != OP_POLY: return False, "residual dictionary entry is not a polynomial"
        have_abs = False
        for i in range(N):
            b = desc_base + 12 * i
            w0 = w[b]; kind = w0 & 0xFF; flags = (w0 >> 8) & 0xFF
            if kind > 2: return False, "node kind"
            if kind == 0: have_abs = True
            if kind == 1:
                if w[b + 2] != 0: return False, "inherit count"
                continue
            st, cnt = w[b + 1], w[b + 2]
            if st < instr_base or (st - instr_base) % 4 != 0: return False, "node start"
            err, prims, drefs = check_instr(st, cnt, True, 96)
            if err: return False, f"node {i}: {err}"
            if prims != w[b + 7] or drefs != w[b + 8]: return False, "node counts"
            if not all(math.isfinite(bitsf(x)) and bitsf(x) >= 0 for x in (w[b + 3], w[b + 4], w[b + 5], w[b + 6], w[b + 10])):
                return False, "node metrics"
        if not have_abs: return False, "no absolute base"
        return True, "ok"

    def write_nevs(self, path: str):
        words = self.compile_fldd()
        ok, msg = self.validate_fldd(words)
        if not ok: raise ValueError("FLDD validation failed: " + msg)
        self._ensure_bounds()
        meta = dict(self.metadata)
        meta.setdefault("coordinate_system", "normalized-y-up")
        meta.setdefault("model_format", "NEVS v1 / FLDD evaluator 14")
        json_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        max_lods = int(self.max_lods); max_depth = int(self.max_depth)
        lod_depth = list(self.lod_depth)
        while len(lod_depth) < 8: lod_depth.append(lod_depth[-1] if lod_depth else 0)
        lod_depth = lod_depth[:8]
        header = bytearray()
        header += b"NEVS"
        header += struct.pack("<IIIII", 1, len(json_bytes), len(words), len(self.nodes), max_lods)
        header += struct.pack("<f", float(self.blend_delta))
        header += struct.pack("<I", max_depth)
        header += struct.pack("<3f", *[float(x) for x in self.root_min])
        header += struct.pack("<3f", *[float(x) for x in self.root_max])
        header += struct.pack("<8i", *[int(x) for x in lod_depth])
        header += struct.pack("<II", 0, 0)
        assert len(header) == 96
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(header)
            f.write(json_bytes)
            f.write(struct.pack(f"<{len(words)}I", *[int(x) & 0xFFFFFFFF for x in words]))
            for nd in self.nodes:
                flags = int(nd.flags) & 0xFFFFFFFF
                if nd.first_child < 0: flags |= NODE_FLAG_LEAF
                else: flags &= ~NODE_FLAG_LEAF
                if nd.kind == 2: flags |= NODE_FLAG_HAS_RESIDUAL
                if nd.near_surface: flags |= NODE_FLAG_NEAR_SURF
                eb = list(nd.error_bounds)[:max_lods] + [nd.empirical_error] * max(0, max_lods - len(nd.error_bounds))
                rb = list(nd.rms_bounds)[:max_lods] + [nd.rms_error] * max(0, max_lods - len(nd.rms_bounds))
                rec = struct.pack("<3ff", *[float(x) for x in nd.center], float(nd.half))
                rec += struct.pack("<iiiIiii", int(nd.parent), int(nd.first_child), int(nd.depth), flags,
                                   int(nd.max_available_lod), int(nd.primitive_count), int(nd.explanation))
                rec += struct.pack("<fff", float(nd.empirical_error), float(max(nd.certified_bound, nd.empirical_error)), float(nd.eval_cost))
                rec += struct.pack(f"<{max_lods}f", *[float(x) for x in eb])
                rec += struct.pack(f"<{max_lods}f", *[float(x) for x in rb])
                f.write(rec)

    def to_json(self) -> dict:
        d = {
            "format": "neural_evolutionary_sdf", "version": "1.0",
            "root_half": float(self.root_half), "root_min": self.root_min.tolist(), "root_max": self.root_max.tolist(),
            "max_lods": int(self.max_lods), "lod_depth": [int(x) for x in self.lod_depth],
            "blend_delta": float(self.blend_delta), "linear_blend": bool(getattr(self, "linear_blend", False)),
            "quant_bits": int(self.quant_bits),
            "dictionary": [],
            "nodes": [n.to_dict() for n in self.nodes],
        }
        for ent in self.dicts:
            e = {k: v for k, v in ent.items() if k != "tree"}
            e["tree"] = ent["tree"].to_dict() if ent.get("tree") is not None else None
            d["dictionary"].append(e)
        return d

    @staticmethod
    def from_json_obj(d: dict):
        m = SDFModel()
        m.root_half = float(d.get("root_half", 0.62))
        m.root_min = np.asarray(d.get("root_min", [-m.root_half] * 3), dtype=np.float64)
        m.root_max = np.asarray(d.get("root_max", [m.root_half] * 3), dtype=np.float64)
        m.max_lods = int(d.get("max_lods", 1)); m.lod_depth = [int(x) for x in d.get("lod_depth", [0])]
        m.blend_delta = float(d.get("blend_delta", 0.04))
        m.linear_blend = bool(d.get("linear_blend", False))
        m.quant_bits = int(d.get("quant_bits", 16))
        for ent in d.get("dictionary", []):
            e = dict(ent); e["tree"] = ExprTree.from_dict(ent["tree"]) if ent.get("tree") else None
            m.dicts.append(e)
        m.nodes = [NodeRecord.from_dict(nd) for nd in d.get("nodes", [])]
        m.metadata = d.get("metadata", {})
        return m

    def write_json(self, path: str, metadata: Optional[dict] = None):
        obj = self.to_json()
        if metadata is not None:
            obj["metadata"] = metadata
        elif self.metadata is not None:
            obj["metadata"] = self.metadata
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1)

    @staticmethod
    def load_json(path: str):
        with open(path, "r", encoding="utf-8") as f:
            return SDFModel.from_json_obj(json.load(f))


def load_model_any(path: str) -> SDFModel:
    if path.endswith(".json"):
        return SDFModel.load_json(path)
    base = path[:-5] if path.endswith(".nevs") else path
    # Prefer sibling JSON with complete tree structures.
    for cand in (base + ".json", os.path.join(os.path.dirname(path), "model.json")):
        if os.path.exists(cand):
            try:
                m = SDFModel.load_json(cand)
                return m
            except Exception:
                pass
    # Minimal fallback: parse metadata JSON in NEVS header.
    with open(path, "rb") as f:
        data = f.read(96)
        if data[:4] != b"NEVS":
            raise ValueError("not a NEVS model")
        version, jl, flddN, nodeN, maxLods = struct.unpack_from("<IIIII", data, 4)
        jbase = 96
        meta = json.loads(open(path, "rb").read()[jbase:jbase + jl].decode("utf-8"))
    raise ValueError(f"NEVS model {path} has no sibling full JSON; export model.json alongside or provide it")
