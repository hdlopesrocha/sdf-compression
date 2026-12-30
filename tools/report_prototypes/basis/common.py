#!/usr/bin/env python3
"""Shared infrastructure for the Mathematical Basis Benchmark Laboratory.

Dependencies: Python standard library + NumPy only. No SciPy, no GPU.
All timings are CPU/offline prototype measurements and are labelled as such.
"""
from __future__ import annotations

import heapq
import json
import math
import os
import struct
import sys
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "assets" / "algorithms"
PROTO_RESULTS = ROOT / "assets" / "prototypes"
FIG_DIR = ROOT / "docs" / "report" / "figures" / "prototypes"
SEED = 20261230
DOMAIN_MIN = np.array([-0.62, -0.62, -0.62], dtype=np.float64)
DOMAIN_MAX = np.array([0.62, 0.62, 0.62], dtype=np.float64)
DOMAIN_CENTER = 0.5 * (DOMAIN_MIN + DOMAIN_MAX)
DOMAIN_HALF = 0.62

# Shared 5^3 local fit lattice used by the production builders and this lab.
U_AXIS5 = np.linspace(-1.0, 1.0, 5)
U_AXIS5.setflags(write=False)
_U_GX, _U_GY, _U_GZ = np.meshgrid(U_AXIS5, U_AXIS5, U_AXIS5, indexing="ij")
U_GRID5 = np.stack([_U_GX.ravel(), _U_GY.ravel(), _U_GZ.ravel()], axis=-1).astype(np.float64)
U_GRID5.setflags(write=False)
# Uniform 3^3 probe points used only by the model-independent tree partition.
_UA = np.array([-0.5, 0.0, 0.5])
_PX, _PY, _PZ = np.meshgrid(_UA, _UA, _UA, indexing="ij")
U_PROBE3 = np.stack([_PX.ravel(), _PY.ravel(), _PZ.ravel()], axis=-1).astype(np.float64)
U_PROBE3.setflags(write=False)
CORNER_SIGNS = np.array(
    [(sx, sy, sz) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
    dtype=np.float64,
)
CORNER_SIGNS.setflags(write=False)
CORNER_OCTANT = np.array(
    [((sx > 0) | ((sy > 0) << 1) | ((sz > 0) << 2)) for sx, sy, sz in CORNER_SIGNS],
    dtype=np.int32,
)


# ---------------------------------------------------------------------------
# SDFC dense reference reader (read-only) and trilinear sampling
# ---------------------------------------------------------------------------
def load_sdfc_dense(path: Path | str) -> Dict:
    path = Path(path)
    data = path.read_bytes()
    if data[:4] != b"SDFC":
        raise ValueError(f"{path}: not an SDFC file")
    version, flags, crc, nsec = struct.unpack_from("<IIII", data, 4)
    calc = zlib.crc32(data[20:]) & 0xFFFFFFFF
    if calc != crc:
        raise ValueError(f"{path}: CRC32 mismatch")
    sections: Dict[str, Tuple[int, int]] = {}
    off = 20
    for _ in range(nsec):
        tag = data[off:off + 4][::-1].decode("ascii", "replace")
        sver, slen = struct.unpack_from("<IQ", data, off + 4)
        sections[tag] = (off + 16, slen)
        off += 16 + slen
        if tag == "END!":
            break
    if "FLDD" not in sections:
        raise ValueError(f"{path}: missing FLDD")
    p, ln = sections["FLDD"]
    alg, etype = struct.unpack_from("<II", data, p)
    dim = struct.unpack_from("<i", data, p + 8)[0]
    gmin = np.array(struct.unpack_from("<3f", data, p + 12), dtype=np.float64)
    gmax = np.array(struct.unpack_from("<3f", data, p + 24), dtype=np.float64)
    zlib_flag, word_count, header_words = struct.unpack_from("<III", data, p + 88)
    if zlib_flag:
        raise ValueError(f"{path}: compressed payload not supported by this prototype")
    payload_off = p + 100 + header_words * 4
    if etype == 1:
        grid = np.frombuffer(data, dtype="<f4", count=dim ** 3, offset=payload_off).reshape(dim, dim, dim).copy()
    elif etype == 2:
        grid = np.frombuffer(data, dtype="<f2", count=dim ** 3, offset=payload_off).reshape(dim, dim, dim).astype(np.float32)
    else:
        raise ValueError(f"{path}: unsupported evaluator type {etype}")
    orig_center = np.zeros(3, dtype=np.float64)
    norm_scale = 1.0
    if "INFO" in sections:
        p_info, ln_info = sections["INFO"]
        if ln_info >= 68:
            orig_center = np.array(struct.unpack_from("<3f", data, p_info + 4 + 24 + 24), dtype=np.float64)
            norm_scale = float(struct.unpack_from("<f", data, p_info + 4 + 24 + 24 + 12)[0])
    surf_pos = np.zeros((0, 3), dtype=np.float64)
    surf_nrm = np.zeros((0, 3), dtype=np.float64)
    if "RSFC" in sections:
        p2, ln2 = sections["RSFC"]
        n = struct.unpack_from("<I", data, p2)[0]
        raw = np.frombuffer(data, dtype="<f4", count=n * 8, offset=p2 + 4).reshape(n, 8)
        surf_pos = raw[:, 0:3].astype(np.float64).copy()
        surf_nrm = raw[:, 4:7].astype(np.float64).copy()
    return {
        "grid": grid,
        "grid_min": gmin,
        "grid_max": gmax,
        "dim": dim,
        "surface_pos": surf_pos,
        "surface_normal": surf_nrm,
        "orig_center": orig_center,
        "norm_scale": norm_scale,
        "file_bytes": len(data),
    }


def sample_trilinear(grid: np.ndarray, gmin: np.ndarray, gmax: np.ndarray, points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    shape = p.shape
    p2 = p.reshape(-1, 3)
    dim = grid.shape[0]
    rel = np.clip((p2 - gmin) / (gmax - gmin), 0.0, 1.0)
    fc = rel * float(dim - 1)
    i0 = np.clip(np.floor(fc).astype(np.int32), 0, dim - 2)
    t = np.clip(fc - i0, 0.0, 1.0)
    x, y, z = i0[:, 0], i0[:, 1], i0[:, 2]
    tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
    g = grid
    c00 = g[z, y, x] * (1 - tx) + g[z, y, x + 1] * tx
    c10 = g[z, y + 1, x] * (1 - tx) + g[z, y + 1, x + 1] * tx
    c01 = g[z + 1, y, x] * (1 - tx) + g[z + 1, y, x + 1] * tx
    c11 = g[z + 1, y + 1, x] * (1 - tx) + g[z + 1, y + 1, x + 1] * tx
    out = (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz
    return out.reshape(shape[:-1])


# ---------------------------------------------------------------------------
# Reference fields and synthetic analytical geometries
# ---------------------------------------------------------------------------
class ReferenceField:
    name: str = "field"
    kind: str = "analytic"
    lipschitz: float = 1.0

    def value(self, points: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def surface_samples(self) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class RabbitField(ReferenceField):
    def __init__(self):
        self.name = "rabbit"
        self.kind = "trilinear_grid_plus_RSFC"
        self.data = load_sdfc_dense(ASSETS / "none.sdfc")
        self.grid = self.data["grid"]
        self.gmin = self.data["grid_min"]
        self.gmax = self.data["grid_max"]
        self.surface_pos = self.data["surface_pos"]
        self.surface_normal = self.data["surface_normal"]
        self.lipschitz = self._compute_grid_lipschitz()
        self._normal_norm = np.linalg.norm(self.surface_normal, axis=-1)
        self._normal_norm[self._normal_norm < 1e-12] = 1.0
        self.surface_normal = self.surface_normal / self._normal_norm[:, None]

    def _compute_grid_lipschitz(self) -> float:
        g = self.grid.astype(np.float64)
        spacing = (self.gmax - self.gmin) / float(self.data["dim"] - 1)
        ex = np.max(np.abs(np.diff(g, axis=2))) / spacing[0]
        ey = np.max(np.abs(np.diff(g, axis=1))) / spacing[1]
        ez = np.max(np.abs(np.diff(g, axis=0))) / spacing[2]
        # Valid bound for the trilinear interpolant on the grid.
        return float(math.sqrt(ex * ex + ey * ey + ez * ez))

    def value(self, points: np.ndarray) -> np.ndarray:
        return sample_trilinear(self.grid, self.gmin, self.gmax, points)

    def surface_samples(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.surface_pos, self.surface_normal


class AnalyticField(ReferenceField):
    def __init__(self, name: str, value_fn: Callable[[np.ndarray], np.ndarray],
                 surface_fn: Callable[[np.random.Generator, int], Tuple[np.ndarray, np.ndarray]],
                 kind: str = "analytic_exact_sdf"):
        self.name = name
        self.kind = kind
        self._value_fn = value_fn
        self._surface_fn = surface_fn
        self.lipschitz = 1.0

    def value(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points, dtype=np.float64)
        return self._value_fn(p.reshape(-1, 3)).reshape(p.shape[:-1])

    def surface_samples(self) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(SEED + _geom_seed_offset(self.name))
        return self._surface_fn(rng, 1200)


def _geom_seed_offset(name: str) -> int:
    return {
        "rabbit": 1, "sphere": 2, "box": 3, "torus": 4, "capsule": 5,
        "thin_slab": 6, "disconnected": 7, "high_curvature": 8,
    }.get(name, 99)


def _sphere_value(c: Tuple[float, float, float], r: float):
    cc = np.asarray(c, dtype=np.float64)
    return lambda P: np.linalg.norm(P - cc, axis=-1) - r


def _box_value(h: Tuple[float, float, float], c: Tuple[float, float, float] = (0.0, 0.0, 0.0)):
    hh = np.asarray(h, dtype=np.float64)
    cc = np.asarray(c, dtype=np.float64)
    def f(P):
        q = np.abs(P - cc) - hh
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.max(q, axis=-1), 0.0)
    return f


def _torus_value(R: float, r: float):
    def f(P):
        q = np.sqrt(P[:, 0] ** 2 + P[:, 2] ** 2) - R
        return np.sqrt(q * q + P[:, 1] ** 2) - r
    return f


def _capsule_value(half_height: float, radius: float):
    def f(P):
        q = P.copy()
        q[:, 1] = q[:, 1] - np.clip(q[:, 1], -half_height, half_height)
        return np.linalg.norm(q, axis=-1) - radius
    return f


def _disconnected_value():
    components = [((-0.30, -0.18, 0.05), 0.17), ((0.25, 0.16, -0.08), 0.20), ((0.02, 0.30, 0.26), 0.13)]
    fs = [_sphere_value(c, r) for c, r in components]
    def f(P):
        vals = np.stack([g(P) for g in fs], axis=-1)
        return np.min(vals, axis=-1)
    return f, components


def _sample_sphere(rng, n, c, r):
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=-1)[:, None]
    pos = np.asarray(c) + r * v
    return pos, v


def _sample_box(rng, n, h):
    hh = np.asarray(h, dtype=np.float64)
    areas = np.array([4 * hh[1] * hh[2], 4 * hh[1] * hh[2],
                      4 * hh[0] * hh[2], 4 * hh[0] * hh[2],
                      4 * hh[0] * hh[1], 4 * hh[0] * hh[1]], dtype=np.float64)
    areas /= areas.sum()
    faces = rng.choice(6, size=n, p=areas)
    pos = np.zeros((n, 3), dtype=np.float64)
    nrm = np.zeros((n, 3), dtype=np.float64)
    u = rng.uniform(-1, 1, size=(n, 3))
    for k in range(6):
        m = faces == k
        cnt = int(np.sum(m))
        if cnt == 0:
            continue
        axis = k // 2
        sign = -1.0 if (k % 2 == 0) else 1.0
        for a in range(3):
            if a == axis:
                pos[m, a] = sign * hh[a]
                nrm[m, a] = sign
            else:
                pos[m, a] = u[m, a] * hh[a]
    return pos, nrm


def _sample_torus(rng, n, R, r):
    u = rng.uniform(0, 2 * math.pi, n)
    v = rng.uniform(0, 2 * math.pi, n)
    rr = R + r * np.cos(v)
    pos = np.stack([rr * np.cos(u), r * np.sin(v), rr * np.sin(u)], axis=-1)
    nrm = np.stack([np.cos(v) * np.cos(u), np.sin(v), np.cos(v) * np.sin(u)], axis=-1)
    return pos, nrm


def _sample_capsule(rng, n, H, r):
    area_cyl = 2 * math.pi * r * (2 * H)
    area_caps = 4 * math.pi * r * r
    p_cyl = area_cyl / (area_cyl + area_caps)
    is_cyl = rng.random(n) < p_cyl
    pos = np.zeros((n, 3))
    nrm = np.zeros((n, 3))
    # cylinder lateral
    m = is_cyl
    cnt = int(np.sum(m))
    if cnt:
        th = rng.uniform(0, 2 * math.pi, cnt)
        yy = rng.uniform(-H, H, cnt)
        nx, nz = np.cos(th), np.sin(th)
        pos[m] = np.stack([r * nx, yy, r * nz], axis=-1)
        nrm[m] = np.stack([nx, np.zeros(cnt), nz], axis=-1)
    # caps
    m2 = ~is_cyl
    cnt2 = int(np.sum(m2))
    if cnt2:
        # hemisphere direction with y sign
        vec = rng.normal(size=(cnt2, 3))
        vec /= np.linalg.norm(vec, axis=-1)[:, None]
        # choose top/bottom hemisphere
        sgn = np.where(rng.random(cnt2) < 0.5, -1.0, 1.0)
        y = np.abs(vec[:, 1]) * sgn
        xz = np.sqrt(np.maximum(1 - y * y, 0.0))
        ang = rng.uniform(0, 2 * math.pi, cnt2)
        nx, nz = xz * np.cos(ang), xz * np.sin(ang)
        nrm[m2] = np.stack([nx, y, nz], axis=-1)
        pos[m2] = nrm[m2] * r + np.stack([np.zeros(cnt2), sgn * H, np.zeros(cnt2)], axis=-1)
    return pos, nrm


def build_geometries() -> Dict[str, ReferenceField]:
    rabbit = RabbitField()
    sphere = AnalyticField(
        "sphere", _sphere_value((0.05, -0.04, 0.03), 0.42),
        lambda rng, n: _sample_sphere(rng, n, (0.05, -0.04, 0.03), 0.42))
    box = AnalyticField("box", _box_value((0.38, 0.27, 0.33)),
                        lambda rng, n: _sample_box(rng, n, (0.38, 0.27, 0.33)))
    torus = AnalyticField("torus", _torus_value(0.34, 0.12),
                          lambda rng, n: _sample_torus(rng, n, 0.34, 0.12))
    capsule = AnalyticField("capsule", _capsule_value(0.30, 0.17),
                            lambda rng, n: _sample_capsule(rng, n, 0.30, 0.17))
    thin_slab = AnalyticField("thin_slab", _box_value((0.46, 0.045, 0.40)),
                              lambda rng, n: _sample_box(rng, n, (0.46, 0.045, 0.40)))
    disc_fn, components = _disconnected_value()
    def disconnected_surface(rng, n):
        areas = np.array([r * r for _, r in components], dtype=np.float64)
        p = areas / areas.sum()
        pos_all = []
        nrm_all = []
        counts = rng.multinomial(n, p)
        for (c, r), cnt in zip(components, counts):
            if cnt:
                pp, nn = _sample_sphere(rng, int(cnt), c, r)
                pos_all.append(pp)
                nrm_all.append(nn)
        return np.concatenate(pos_all, 0), np.concatenate(nrm_all, 0)
    disconnected = AnalyticField("disconnected", disc_fn, disconnected_surface)
    high_curv = AnalyticField("high_curvature", _torus_value(0.33, 0.055),
                              lambda rng, n: _sample_torus(rng, n, 0.33, 0.055))
    return {
        "rabbit": rabbit, "sphere": sphere, "box": box, "torus": torus,
        "capsule": capsule, "thin_slab": thin_slab,
        "disconnected": disconnected, "high_curvature": high_curv,
    }


# ---------------------------------------------------------------------------
# Model-independent adaptive partition (priority queue of trilinear error)
# ---------------------------------------------------------------------------
@dataclass
class PartitionNode:
    id: int
    parent: int
    depth: int
    center: np.ndarray
    half: float
    children: List[int] = field(default_factory=list)
    is_leaf: bool = True
    trilinear_error: float = 0.0


@dataclass
class Partition:
    geometry: str
    nodes: List[PartitionNode]
    root: int = 0
    leaf_budget: int = 128
    max_depth: int = 4

    def leaves(self) -> List[int]:
        return [n.id for n in self.nodes if n.is_leaf]

    def ancestor_path(self, node_id: int) -> List[int]:
        path = []
        cur = node_id
        while cur >= 0:
            path.append(cur)
            cur = self.nodes[cur].parent
        return list(reversed(path))

    def max_leaf_depth(self) -> int:
        return max(self.nodes[i].depth for i in self.leaves())


def _trilinear_error(value_fn: Callable[[np.ndarray], np.ndarray], center: np.ndarray, half: float) -> float:
    corners = center[None, :] + CORNER_SIGNS * half
    vc = value_fn(corners).astype(np.float64)
    probes = center[None, :] + U_PROBE3 * half
    true = value_fn(probes).astype(np.float64)
    V = {(sx, sy, sz): vc[i] for i, (sx, sy, sz) in enumerate(CORNER_SIGNS)}
    tx = (U_PROBE3[:, 0] + 1.0) * 0.5
    ty = (U_PROBE3[:, 1] + 1.0) * 0.5
    tz = (U_PROBE3[:, 2] + 1.0) * 0.5
    c00 = V[(-1, -1, -1)] * (1 - tx) + V[(1, -1, -1)] * tx
    c10 = V[(-1, 1, -1)] * (1 - tx) + V[(1, 1, -1)] * tx
    c01 = V[(-1, -1, 1)] * (1 - tx) + V[(1, -1, 1)] * tx
    c11 = V[(-1, 1, 1)] * (1 - tx) + V[(1, 1, 1)] * tx
    pred = (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz
    return float(np.max(np.abs(pred - true)))


def build_partition(geometry: str, field: ReferenceField, leaf_budget: int = 128,
                    max_depth: int = 4, tol: float = 0.0015) -> Partition:
    root = PartitionNode(0, -1, 0, DOMAIN_CENTER.copy(), DOMAIN_HALF)
    root.trilinear_error = _trilinear_error(field.value, root.center, root.half)
    nodes = [root]
    leaf_ids = {0}
    heap = [(-root.trilinear_error, 0)]
    while heap:
        neg_e, nid = heapq.heappop(heap)
        if nid not in leaf_ids:
            continue
        node = nodes[nid]
        if -neg_e <= tol or node.depth >= max_depth:
            break
        if len(leaf_ids) + 7 > leaf_budget:
            break
        leaf_ids.remove(nid)
        node.is_leaf = False
        child_half = node.half * 0.5
        # children in octant order: bit0 x, bit1 y, bit2 z
        for code in range(8):
            sx = 1.0 if (code & 1) else -1.0
            sy = 1.0 if (code & 2) else -1.0
            sz = 1.0 if (code & 4) else -1.0
            c = node.center + np.array([sx, sy, sz]) * child_half
            cid = len(nodes)
            child = PartitionNode(cid, nid, node.depth + 1, c, child_half,
                                  trilinear_error=_trilinear_error(field.value, c, child_half))
            nodes.append(child)
            node.children.append(cid)
            leaf_ids.add(cid)
            heapq.heappush(heap, (-child.trilinear_error, cid))
    return Partition(geometry=geometry, nodes=nodes, root=0, leaf_budget=leaf_budget, max_depth=max_depth)


# ---------------------------------------------------------------------------
# Quantization and serialization primitive helpers
# ---------------------------------------------------------------------------
QUANT_MODES = ["fp32", "fp16", "int16", "int8", "sparse_int16", "sparse_int8"]
QUANT_MODE_ID = {m: i for i, m in enumerate(QUANT_MODES)}
QUANT_ID_MODE = {i: m for i, m in enumerate(QUANT_MODES)}
SPARSE_REL_DEFAULT = 0.01


def quantization_mode_bits(mode: str) -> int:
    if mode == "fp32":
        return 32
    if mode == "fp16":
        return 16
    if mode in ("int16", "sparse_int16"):
        return 16
    if mode in ("int8", "sparse_int8"):
        return 8
    raise ValueError(mode)


def encode_quantized(values: np.ndarray, mode: str, sparse_rel: float = SPARSE_REL_DEFAULT) -> Dict:
    """Encode a flat scalar array into a deterministic little-endian byte block.

    Returns dict with bytes, decoded array, coefficient_error_bound array, step,
    mask, kept count, and scale.  The coefficient error bound is conservative for
    the stated mode (real-arithmetic value perturbation; FP32/FP16 bounds use a
    max-abs relative rounding bound).
    """
    if mode not in QUANT_MODES:
        raise ValueError(f"unknown quantization mode {mode}")
    a = np.asarray(values, dtype=np.float64).reshape(-1)
    n = a.size
    max_abs = float(np.max(np.abs(a))) if n else 0.0
    if mode == "fp32":
        dec = a.astype(np.float32).astype(np.float64)
        eb = 2.0 ** -22 * max(max_abs, 1e-30) + 1e-15
        bound = np.full(n, eb, dtype=np.float64)
        blob = a.astype("<f4").tobytes()
        return {"bytes": blob, "decoded": dec, "error_bound": bound, "step": 0.0,
                "mask": np.ones(n, dtype=bool), "kept": n, "scale": 0.0}
    if mode == "fp16":
        dec = a.astype(np.float16).astype(np.float64)
        eb = 2.0 ** -10 * max(max_abs, 1e-30) + 1e-15
        bound = np.full(n, eb, dtype=np.float64)
        blob = a.astype("<f2").tobytes()
        return {"bytes": blob, "decoded": dec, "error_bound": bound, "step": 0.0,
                "mask": np.ones(n, dtype=bool), "kept": n, "scale": 0.0}
    sparse = mode.startswith("sparse_")
    bits = 16 if mode.endswith("16") else 8
    qmax = 32767 if bits == 16 else 127
    qdtype = np.int16 if bits == 16 else np.int8
    if max_abs > 0.0:
        scale = np.float32(max_abs * 1.001 / float(qmax))
    else:
        scale = np.float32(1.0)
    scale_f = float(scale)
    if sparse:
        tau = sparse_rel * max_abs if max_abs > 0 else float("inf")
        if max_abs > 0:
            kept = (np.abs(a) >= tau) & (np.abs(a) > 0.0)
        else:
            kept = np.zeros(n, dtype=bool)
    else:
        kept = np.ones(n, dtype=bool)
    q = np.zeros(n, dtype=np.int64)
    if np.any(kept):
        qk = np.clip(np.rint(a[kept] / scale_f), -qmax, qmax).astype(np.int64)
        q[kept] = qk
    dec = q.astype(np.float64) * scale_f
    err = np.zeros(n, dtype=np.float64)
    if np.any(kept):
        err[kept] = 0.501 * scale_f
    if sparse:
        # omitted entries are set to zero; error magnitude is exactly |a|, bounded by tau
        omit = ~kept
        if np.any(omit):
            err[omit] = np.abs(a[omit])
        mask_bytes = np.packbits(kept.astype(np.uint8), bitorder="little").tobytes()
        blob = struct.pack("<fI", scale_f, len(mask_bytes)) + mask_bytes + q[kept].astype(qdtype).tobytes()
    else:
        mask_bytes = b""
        blob = struct.pack("<f", scale_f) + q.astype(qdtype).tobytes()
    return {"bytes": blob, "decoded": dec, "error_bound": err, "step": scale_f,
            "mask": kept, "kept": int(np.sum(kept)), "scale": scale_f,
            "mask_bytes": mask_bytes}


def decode_quantized(blob: bytes, n: int, mode: str) -> np.ndarray:
    if mode not in QUANT_MODES:
        raise ValueError(f"unknown quantization mode {mode}")
    if mode == "fp32":
        if len(blob) != 4 * n:
            raise ValueError("fp32 payload length mismatch")
        return np.frombuffer(blob, dtype="<f4", count=n).astype(np.float64)
    if mode == "fp16":
        if len(blob) != 2 * n:
            raise ValueError("fp16 payload length mismatch")
        return np.frombuffer(blob, dtype="<f2", count=n).astype(np.float64)
    sparse = mode.startswith("sparse_")
    bits = 16 if mode.endswith("16") else 8
    qdtype = np.dtype("<i2") if bits == 16 else np.dtype("<i1")
    if sparse:
        if len(blob) < 8:
            raise ValueError("truncated sparse header")
        scale_f, mlen = struct.unpack_from("<fI", blob, 0)
        if mlen != (n + 7) // 8 or 8 + mlen > len(blob):
            raise ValueError("invalid sparse mask length")
        mask_bytes = blob[8:8 + mlen]
        mask = np.unpackbits(np.frombuffer(mask_bytes, dtype=np.uint8), bitorder="little")[:n].astype(bool)
        rem = blob[8 + mlen:]
        if len(rem) % qdtype.itemsize != 0:
            raise ValueError("invalid sparse quantized payload length")
        nk = int(np.sum(mask))
        if len(rem) != nk * qdtype.itemsize:
            raise ValueError("sparse kept count mismatch")
        vals = np.frombuffer(rem, dtype=qdtype).astype(np.float64)
        out = np.zeros(n, dtype=np.float64)
        out[mask] = vals * float(scale_f)
        return out
    if len(blob) != 4 + n * qdtype.itemsize:
        raise ValueError("quantized payload length mismatch")
    scale_f = struct.unpack_from("<f", blob, 0)[0]
    q = np.frombuffer(blob, dtype=qdtype, count=n, offset=4).astype(np.float64)
    return q * float(scale_f)


def require_finite(values: np.ndarray, name: str = "values") -> np.ndarray:
    a = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    return a


# ---------------------------------------------------------------------------
# Metrics and deterministic held-out dataset helpers
# ---------------------------------------------------------------------------
def evaluate_asset_wrapper(asset, points: np.ndarray, cutoff_depth: Optional[int] = None,
                           need_gradient: bool = False, return_leaf: bool = False):
    """Asset protocol wrapper implemented by serialization.Asset."""
    return asset.evaluate(points, cutoff_depth=cutoff_depth, need_gradient=need_gradient,
                          return_leaf=return_leaf)


def angle_deg_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    denom = na * nb
    good = denom > 1e-15
    c = np.ones_like(denom)
    c[good] = np.sum(a[good] * b[good], axis=-1) / denom[good]
    c = np.clip(c, -1.0, 1.0)
    return np.degrees(np.arccos(c))


def sample_heldout(field: ReferenceField, geometry: str, n_volume: int = 2000,
                   n_near: int = 2000) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED + 100 + _geom_seed_offset(geometry))
    vol = rng.uniform(DOMAIN_MIN, DOMAIN_MAX, size=(n_volume, 3))
    surf_pos, surf_nrm = field.surface_samples()
    # choose near-surface points from surface samples deterministically
    idx = rng.integers(0, len(surf_pos), size=n_near)
    base = surf_pos[idx]
    nrm = surf_nrm[idx]
    off = rng.uniform(-0.08, 0.08, size=(n_near, 1))
    tangent = rng.normal(size=(n_near, 3))
    tangent -= np.sum(tangent * nrm, axis=-1, keepdims=True) * nrm
    tangent *= 0.05
    near = base + nrm * off + tangent
    near = np.clip(near, DOMAIN_MIN, DOMAIN_MAX)
    points = np.concatenate([vol, near], axis=0)
    return {
        "points": points,
        "volume_points": vol,
        "near_points": near,
        "surface_pos": surf_pos,
        "surface_normal": surf_nrm,
    }


def occupancy_grid(n: int = 24) -> np.ndarray:
    axis = (np.arange(n) + 0.5) / float(n) * (DOMAIN_MAX[0] - DOMAIN_MIN[0]) + DOMAIN_MIN[0]
    X, Y, Z = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)


def compute_geometry_metrics(asset, field: ReferenceField, held: Dict[str, np.ndarray],
                             occ_points: np.ndarray, cutoff_depth: Optional[int] = None,
                             include_surface: bool = True, include_occ: bool = True) -> Dict:
    pts = held["points"]
    ref = field.value(pts)
    pred = asset.evaluate(pts, cutoff_depth=cutoff_depth, need_gradient=False)
    err = pred - ref
    out = {
        "sdf_rms": float(np.sqrt(np.mean(err * err))),
        "sdf_max": float(np.max(np.abs(err))),
        "sdf_mean_abs": float(np.mean(np.abs(err))),
        "sign_mismatch_rate": float(np.mean((pred < 0.0) != (ref < 0.0))),
    }
    if include_surface:
        spos = held["surface_pos"]
        spred = asset.evaluate(spos, cutoff_depth=cutoff_depth, need_gradient=False)
        out["surface_rms"] = float(np.sqrt(np.mean(spred * spred)))
        out["surface_max"] = float(np.max(np.abs(spred)))
        _, grads = asset.evaluate(spos, cutoff_depth=cutoff_depth, need_gradient=True)
        norms = np.linalg.norm(grads, axis=-1)
        good = norms > 1e-12
        if np.any(good):
            gn = grads[good] / norms[good, None]
            ang = angle_deg_between(gn, held["surface_normal"][good])
            out["normal_mean_deg"] = float(np.mean(ang))
            out["normal_max_deg"] = float(np.max(ang))
            out["normal_zero_grad_fraction"] = float(1.0 - np.mean(good))
        else:
            out["normal_mean_deg"] = 90.0
            out["normal_max_deg"] = 180.0
            out["normal_zero_grad_fraction"] = 1.0
    if include_occ:
        rocc = field.value(occ_points)
        pocc = asset.evaluate(occ_points, cutoff_depth=cutoff_depth, need_gradient=False)
        inside_r = rocc < 0.0
        inside_p = pocc < 0.0
        tp = int(np.sum(inside_r & inside_p))
        fp = int(np.sum(~inside_r & inside_p))
        fn = int(np.sum(inside_r & ~inside_p))
        out["iou"] = float(tp / (tp + fp + fn)) if (tp + fp + fn) else 1.0
        out["occupancy_points"] = int(len(occ_points))
    return out


def zlib_size(blob: bytes) -> int:
    return len(zlib.compress(blob, 9))


def now() -> float:
    return time.perf_counter()


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return obj
    return obj
