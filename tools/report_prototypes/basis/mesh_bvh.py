#!/usr/bin/env python3
"""Minimal deterministic triangle-mesh BVH for exact closest-point distance queries.

Used only for the rabbit held-out exact-mesh validation subset.  Sign is taken
from the committed reference field (documented in the report); magnitude is the
exact Euclidean closest-point distance to the original triangle mesh.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np


def load_obj_triangles(path: Path | str) -> np.ndarray:
    verts = []
    tris = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = []
                for tok in parts:
                    s = tok.split("/")[0]
                    idx.append(int(s) - 1)
                if len(idx) < 3:
                    continue
                for k in range(1, len(idx) - 1):
                    tris.append((idx[0], idx[k], idx[k + 1]))
    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(tris, dtype=np.int64)
    T = np.stack([V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]], axis=1)
    return T


class _Node:
    __slots__ = ("bbox_min", "bbox_max", "left", "right", "tris")

    def __init__(self, bmin, bmax, left=None, right=None, tris=None):
        self.bbox_min = bmin
        self.bbox_max = bmax
        self.left = left
        self.right = right
        self.tris = tris


class TriangleBVH:
    def __init__(self, triangles: np.ndarray, leaf_size: int = 8):
        self.tris = np.asarray(triangles, dtype=np.float64)
        if self.tris.ndim != 3 or self.tris.shape[1:] != (3, 3):
            raise ValueError("triangles must have shape (T,3,3)")
        self.leaf_size = int(leaf_size)
        self.root = self._build(np.arange(self.tris.shape[0], dtype=np.int64))

    def _build(self, idx: np.ndarray) -> _Node:
        tr = self.tris[idx]
        bmin = np.min(tr.reshape(-1, 3), axis=0)
        bmax = np.max(tr.reshape(-1, 3), axis=0)
        if idx.size <= self.leaf_size:
            return _Node(bmin, bmax, tris=tr)
        c = tr.mean(axis=1)
        ext = np.ptp(c, axis=0)
        axis = int(np.argmax(ext))
        order = np.argsort(c[:, axis], kind="mergesort")
        mid = idx.size // 2
        left = self._build(idx[order[:mid]])
        right = self._build(idx[order[mid:]])
        return _Node(bmin, bmax, left=left, right=right)

    @staticmethod
    def _aabb_dist2(p: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> float:
        d = np.maximum(np.maximum(bmin - p, p - bmax), 0.0)
        return float(np.dot(d, d))

    @staticmethod
    def _closest_on_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[float, np.ndarray]:
        # Ericson, Real-Time Collision Detection, closest point on triangle.
        ab = b - a
        ac = c - a
        ap = p - a
        d1 = float(np.dot(ab, ap))
        d2 = float(np.dot(ac, ap))
        if d1 <= 0.0 and d2 <= 0.0:
            q = a
        else:
            bp = p - b
            d3 = float(np.dot(ab, bp))
            d4 = float(np.dot(ac, bp))
            if d3 >= 0.0 and d4 <= d3:
                q = b
            else:
                vc = d1 * d4 - d3 * d2
                if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
                    v = d1 / (d1 - d3) if (d1 - d3) != 0.0 else 0.0
                    q = a + v * ab
                else:
                    cp = p - c
                    d5 = float(np.dot(ab, cp))
                    d6 = float(np.dot(ac, cp))
                    if d6 >= 0.0 and d5 <= d6:
                        q = c
                    else:
                        vb = d5 * d2 - d1 * d6
                        if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
                            w = d2 / (d2 - d6) if (d2 - d6) != 0.0 else 0.0
                            q = a + w * ac
                        else:
                            va = d3 * d6 - d5 * d4
                            if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
                                denom = (d4 - d3) + (d5 - d6)
                                w = (d4 - d3) / denom if denom != 0.0 else 0.0
                                q = b + w * (c - b)
                            else:
                                denom = va + vb + vc
                                if denom == 0.0:
                                    q = a
                                else:
                                    v = vb / denom
                                    w = vc / denom
                                    q = a + ab * v + ac * w
        diff = p - q
        return float(np.dot(diff, diff)), q

    def closest_distance(self, points: np.ndarray) -> np.ndarray:
        P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        out = np.empty(P.shape[0], dtype=np.float64)
        for i, p in enumerate(P):
            best2 = float("inf")
            stack: List[_Node] = [self.root]
            while stack:
                nd = stack.pop()
                if self._aabb_dist2(p, nd.bbox_min, nd.bbox_max) >= best2:
                    continue
                if nd.tris is not None:
                    tr = nd.tris
                    for k in range(tr.shape[0]):
                        d2, _ = self._closest_on_triangle(p, tr[k, 0], tr[k, 1], tr[k, 2])
                        if d2 < best2:
                            best2 = d2
                else:
                    # visit nearer child first (push farther first)
                    dl = self._aabb_dist2(p, nd.left.bbox_min, nd.left.bbox_max)
                    dr = self._aabb_dist2(p, nd.right.bbox_min, nd.right.bbox_max)
                    if dl < dr:
                        stack.append(nd.right)
                        stack.append(nd.left)
                    else:
                        stack.append(nd.left)
                        stack.append(nd.right)
            out[i] = math.sqrt(max(best2, 0.0))
        return out
