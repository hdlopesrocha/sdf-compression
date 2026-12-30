#!/usr/bin/env python3
"""Vectorised analytic field primitives and deterministic CSG helpers.

Part of the standalone Prompt 07 multi-resolution SDF research prototype.
All shapes follow the negative-inside convention and are evaluated with NumPy
float64.  Ellipsoid and rounded-box fields are exact zero sets with standard
rational/Lipschitz-normalised distance approximations, not claimed exact
Euclidean SDFs everywhere.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

DOMAIN_HALF = 0.72
DOMAIN_MIN = np.array([-DOMAIN_HALF] * 3, dtype=np.float64)
DOMAIN_MAX = np.array([DOMAIN_HALF] * 3, dtype=np.float64)
DOMAIN_CENTER = np.zeros(3, dtype=np.float64)


def quat_from_axis_angle(axis: Sequence[float], angle: float):
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    a = a / n
    s = math.sin(0.5 * angle)
    c = math.cos(0.5 * angle)
    return (float(a[0] * s), float(a[1] * s), float(a[2] * s), float(c))


def quat_from_euler_deg(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0):
    qx = quat_from_axis_angle((1, 0, 0), math.radians(rx))
    qy = quat_from_axis_angle((0, 1, 0), math.radians(ry))
    qz = quat_from_axis_angle((0, 0, 1), math.radians(rz))

    def mul(a, b):
        x1, y1, z1, w1 = a
        x2, y2, z2, w2 = b
        return (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        )

    return mul(qz, mul(qy, qx))


def quat_to_matrix(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-15:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def smin(a, b, k: float):
    if k <= 0.0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / max(k, 1e-12), 0.0, 1.0)
    return b + h * (a - b) - k * h * (1.0 - h)


def smax(a, b, k: float):
    return -smin(-a, -b, k)


def _local(P: np.ndarray, center, quat) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    c = np.asarray(center, dtype=np.float64)
    R = quat_to_matrix(quat) if quat is not None else np.eye(3)
    return (P - c[None, :]) @ R


def sphere(P, center, radius: float):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    return np.linalg.norm(P - np.asarray(center, dtype=np.float64)[None, :], axis=1) - float(radius)


def ellipsoid(P, center, radii, quat=None):
    q = _local(P, center, quat)
    r = np.asarray(radii, dtype=np.float64)
    k0 = np.sqrt(np.sum((q / r[None, :]) ** 2, axis=1))
    k1 = np.sqrt(np.sum((q / (r[None, :] ** 2)) ** 2, axis=1))
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def box(P, center, half, quat=None, rounding: float = 0.0):
    q = _local(P, center, quat)
    h = np.asarray(half, dtype=np.float64)
    r = max(float(rounding), 0.0)
    d = np.abs(q) - (h[None, :] - r)
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    inside = np.minimum(np.max(d, axis=1), 0.0)
    return outside + inside - r


def capsule(P, a, b, radius: float):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    pa = P - a[None, :]
    ba = b - a
    denom = float(np.dot(ba, ba))
    h = np.clip((pa @ ba) / max(denom, 1e-12), 0.0, 1.0)
    closest = a[None, :] + h[:, None] * ba[None, :]
    return np.linalg.norm(P - closest, axis=1) - float(radius)


def cylinder(P, center, radius: float, half_height: float, quat=None):
    q = _local(P, center, quat)
    d_rad = np.sqrt(q[:, 0] ** 2 + q[:, 1] ** 2) - float(radius)
    d_z = np.abs(q[:, 2]) - float(half_height)
    outside = np.sqrt(np.maximum(d_rad, 0.0) ** 2 + np.maximum(d_z, 0.0) ** 2)
    inside = np.minimum(np.maximum(d_rad, d_z), 0.0)
    return outside + inside


def cone(P, center, radius_bottom: float, radius_top: float, half_height: float, quat=None):
    q = _local(P, center, quat)
    z = q[:, 2] + half_height
    h = 2.0 * half_height
    t = np.clip(z / max(h, 1e-12), 0.0, 1.0)
    r = radius_bottom + (radius_top - radius_bottom) * t
    dr = np.sqrt(q[:, 0] ** 2 + q[:, 1] ** 2) - r
    dz = np.abs(q[:, 2]) - half_height
    return np.sqrt(np.maximum(dr, 0.0) ** 2 + np.maximum(dz, 0.0) ** 2) + np.minimum(np.maximum(dr, dz), 0.0)


def torus(P, center, major: float, minor: float, quat=None):
    q = _local(P, center, quat)
    q2 = np.sqrt(q[:, 0] ** 2 + q[:, 1] ** 2) - major
    return np.sqrt(q2 ** 2 + q[:, 2] ** 2) - minor


def plane(P, normal, offset: float):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(np.linalg.norm(n), 1e-12)
    return (P @ n) - float(offset)


def evaluate_parts(P: np.ndarray, parts: Sequence[dict]) -> np.ndarray:
    """Evaluate a bounded ordered CSG list. Each part carries op ('union'/'subtract')."""
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    f = np.full(P.shape[0], 10.0, dtype=np.float64)
    for i, part in enumerate(parts):
        typ = part["type"]
        if typ == "sphere":
            g = sphere(P, part["center"], part["radius"])
        elif typ == "ellipsoid":
            g = ellipsoid(P, part["center"], part["radii"], part.get("quat"))
        elif typ == "box":
            g = box(P, part["center"], part["half"], part.get("quat"), part.get("rounding", 0.0))
        elif typ == "capsule":
            g = capsule(P, part["a"], part["b"], part["radius"])
        elif typ == "cylinder":
            g = cylinder(P, part["center"], part["radius"], part["half_height"], part.get("quat"))
        elif typ == "cone":
            g = cone(P, part["center"], part["radius_bottom"], part["radius_top"], part["half_height"], part.get("quat"))
        elif typ == "torus":
            g = torus(P, part["center"], part["major"], part["minor"], part.get("quat"))
        elif typ == "plane":
            g = plane(P, part["normal"], part["offset"])
        else:
            raise ValueError(f"unknown primitive type {typ!r}")
        op = part.get("op", "union")
        k = float(part.get("k", 0.0))
        if i == 0:
            f = g
        elif op == "union":
            f = smin(f, g, k)
        elif op == "subtract":
            f = smax(f, -g, k)
        elif op == "intersect":
            f = smax(f, g, k)
        else:
            raise ValueError(f"unknown CSG op {op!r}")
    return f


def fd_gradient(fn, P: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    g = np.zeros_like(P)
    for j in range(3):
        d = np.zeros(3)
        d[j] = eps
        g[:, j] = (fn(P + d[None, :]) - fn(P - d[None, :])) / (2.0 * eps)
    return g
