#!/usr/bin/env python3
"""Core routines for the topology-aware SDF compression prototype.

This module is intentionally dependency-light (NumPy only) and is a
reproducible offline-research prototype for:
  * decoding SDFC v1.6 dense fields (none / uniform16) and reference grids;
  * exact-on-grid topology metrics (6/26 components, cavities, Euler
    characteristic, Betti tuple);
  * arithmetic/analytic SDF shapes with known topology;
  * a nearest-sample sampling/refinement prototype comparing uniform,
    curvature and topology-aware sampling at matched sample budgets.

Nothing here is a GPU or runtime measurement.  All timings are CPU wall-clock
measurements from Python.
"""
from __future__ import annotations

import math
import struct
import time
import zlib
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# SDFC parsing / decoding
# ---------------------------------------------------------------------------
TAG_INFO = 0x494E464F
TAG_EXPR = 0x45585052
TAG_OCTREE = 0x4F435452
TAG_BOUNDS = 0x424E4453
TAG_META = 0x4D455441
TAG_VALID = 0x56414C49
TAG_REFSURF = 0x52534643
TAG_REFGRID = 0x52475244
TAG_FIELD = 0x464C4444
TAG_CDEC = 0x43444543
TAG_END = 0x454E4421


def iter_sdfc_sections(path: Path | str):
    data = Path(path).read_bytes()
    if data[:4] != b"SDFC":
        raise ValueError(f"{path}: not an SDFC file")
    version, flags, crc, sections = struct.unpack_from("<IIII", data, 4)
    pos = 20
    for _ in range(sections):
        if pos + 16 > len(data):
            raise ValueError(f"{path}: truncated section header")
        tag, sver, length = struct.unpack_from("<IIQ", data, pos)
        pos += 16
        if pos + length > len(data):
            raise ValueError(f"{path}: truncated section payload")
        payload = data[pos : pos + length]
        pos += length
        yield tag, sver, payload
        if tag == TAG_END:
            break
    yield ("header", version, (flags, crc, sections))


def decode_sdfc_field(path: Path | str) -> Dict:
    """Decode the FLDD dense grid payload used by none.sdfc / uniform16.sdfc."""
    for tag, sver, pl in iter_sdfc_sections(path):
        if tag != TAG_FIELD:
            continue
        alg, etype = struct.unpack_from("<II", pl, 0)
        dim, = struct.unpack_from("<i", pl, 8)
        grid_min = np.array(struct.unpack_from("<3f", pl, 12), dtype=np.float64)
        grid_max = np.array(struct.unpack_from("<3f", pl, 24), dtype=np.float64)
        band_width, = struct.unpack_from("<f", pl, 36)
        band_block, band_bricks, wavelet_levels = struct.unpack_from("<iii", pl, 40)
        wavelet_threshold, = struct.unpack_from("<f", pl, 52)
        kept_bricks, kept_detail, stored_bytes, runtime_bytes = struct.unpack_from("<QQQQ", pl, 56)
        zlib_mode, gpu_word_count, header_count = struct.unpack_from("<III", pl, 88)
        header_words = struct.unpack_from(f"<{header_count}I", pl, 100)
        pos = 100 + 4 * header_count
        if zlib_mode:
            payload_words, blob_size = struct.unpack_from("<II", pl, pos)
            pos += 8
            blob = pl[pos : pos + blob_size]
            inflated = zlib.decompress(blob)
            expected = payload_words * 4
            if len(inflated) != expected:
                raise ValueError(f"{path}: inflate size mismatch")
            payload_words_arr = np.frombuffer(inflated, dtype="<u4")
        else:
            nwords = gpu_word_count - header_count
            payload_words_arr = np.frombuffer(pl, dtype="<u4", count=nwords, offset=pos)
        n = dim ** 3
        if payload_words_arr.size * (1 if etype == 1 else 2) < n:
            # Some payloads may carry trailing/alignment words; require at least n values.
            raise ValueError(f"{path}: field payload too short for {dim}^3")
        if etype == 1:
            values = payload_words_arr[:n].view("<f4").astype(np.float32, copy=True)
        elif etype == 2:
            h = payload_words_arr[: (n + 1) // 2].astype(np.uint32)
            lo = (h & 0xFFFF).astype(np.uint16)
            hi = ((h >> 16) & 0xFFFF).astype(np.uint16)
            inter = np.empty(h.size * 2, dtype=np.uint16)
            inter[0::2] = lo
            inter[1::2] = hi
            values = inter[:n].view("<f2").astype(np.float32)
        else:
            raise ValueError(f"{path}: unsupported dense field evaluator type {etype}")
        # C++ row-major layout has x fastest: flat index = (z*dim + y)*dim + x.
        # C-order reshape therefore yields array axes [z, y, x].
        grid = values.reshape(dim, dim, dim)
        return {
            "path": str(path),
            "algorithm_id": alg,
            "evaluator_type": etype,
            "dim": dim,
            "grid_min": grid_min,
            "grid_max": grid_max,
            "grid": grid,
            "band_width": band_width,
            "stored_field_bytes": stored_bytes,
            "runtime_field_bytes": runtime_bytes,
            "zlib_mode": zlib_mode,
            "header_words": header_words,
        }
    raise ValueError(f"{path}: no FLDD section")


def decode_sdfc_reference_grid(path: Path | str) -> Dict:
    for tag, sver, pl in iter_sdfc_sections(path):
        if tag != TAG_REFGRID:
            continue
        dim, = struct.unpack_from("<i", pl, 0)
        grid_min = np.array(struct.unpack_from("<3f", pl, 4), dtype=np.float64)
        grid_max = np.array(struct.unpack_from("<3f", pl, 16), dtype=np.float64)
        n, = struct.unpack_from("<I", pl, 28)
        grid = np.frombuffer(pl, dtype="<f4", count=n, offset=32).reshape(dim, dim, dim).copy()
        return {"path": str(path), "dim": dim, "grid_min": grid_min, "grid_max": grid_max, "grid": grid}
    raise ValueError(f"{path}: no RGRD section")


def sample_trilinear(grid: np.ndarray, points: np.ndarray, gmin: Sequence[float], gmax: Sequence[float]) -> np.ndarray:
    """Trilinear sample an SDFC grid array [z,y,x] at world points [N,3] (x,y,z)."""
    g = grid
    dim = g.shape[0]
    mn = np.asarray(gmin, dtype=np.float64)
    mx = np.asarray(gmax, dtype=np.float64)
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    rel = np.clip((p - mn) / (mx - mn), 0.0, 1.0)
    fc = rel * float(dim - 1)
    i0 = np.floor(fc).astype(np.int64)
    i0 = np.clip(i0, 0, dim - 1)
    i1 = np.minimum(i0 + 1, dim - 1)
    f = fc - i0
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    ix0, iy0, iz0 = i0[:, 0], i0[:, 1], i0[:, 2]
    ix1, iy1, iz1 = i1[:, 0], i1[:, 1], i1[:, 2]

    def at(iz, iy, ix):
        return g[iz, iy, ix].astype(np.float64)

    c00 = at(iz0, iy0, ix0) * (1 - fx) + at(iz0, iy0, ix1) * fx
    c10 = at(iz0, iy1, ix0) * (1 - fx) + at(iz0, iy1, ix1) * fx
    c01 = at(iz1, iy0, ix0) * (1 - fx) + at(iz1, iy0, ix1) * fx
    c11 = at(iz1, iy1, ix0) * (1 - fx) + at(iz1, iy1, ix1) * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return (c0 * (1 - fz) + c1 * fz).astype(np.float32)


# ---------------------------------------------------------------------------
# Grid conventions / analytic shapes
# ---------------------------------------------------------------------------
def grid_coords(shape: int | Tuple[int, int, int], lo: float = -1.0, hi: float = 1.0) -> np.ndarray:
    """Cell-center coordinates with array axes [z, y, x] and last dim (x,y,z)."""
    if isinstance(shape, int):
        shape = (shape, shape, shape)
    nz, ny, nx = shape
    zc = (np.arange(nz) + 0.5) / nz * (hi - lo) + lo
    yc = (np.arange(ny) + 0.5) / ny * (hi - lo) + lo
    xc = (np.arange(nx) + 0.5) / nx * (hi - lo) + lo
    Z, Y, X = np.meshgrid(zc, yc, xc, indexing="ij")
    return np.stack([X, Y, Z], axis=-1).astype(np.float64)


def vlen(v: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(v * v, axis=-1))


def sdf_sphere(center=(-0.0, 0.0, 0.0), radius: float = 0.55):
    c = np.asarray(center, dtype=np.float64)

    def f(P):
        return np.linalg.norm(P - c, axis=-1) - radius

    return f


def sdf_torus(major_r: float = 0.45, minor_r: float = 0.17):
    def f(P):
        q = np.sqrt(P[..., 0] ** 2 + P[..., 1] ** 2) - major_r
        return np.sqrt(q * q + P[..., 2] ** 2) - minor_r

    return f


def sdf_capsule(a, b, radius: float):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ab = b - a
    L = float(np.linalg.norm(ab))
    u = ab / L

    def f(P):
        q = P - a
        t = np.clip(np.sum(q * u, axis=-1), 0.0, L)
        d = q - t[..., None] * u
        return np.linalg.norm(d, axis=-1) - radius

    return f


def sdf_union(*fs):
    def f(P):
        out = fs[0](P)
        for g in fs[1:]:
            out = np.minimum(out, g(P))
        return out

    return f


def sdf_box(hx: float, hy: float, hz: float, center=(0.0, 0.0, 0.0)):
    h = np.array([hx, hy, hz], dtype=np.float64)
    c = np.asarray(center, dtype=np.float64)

    def f(P):
        q = np.abs(P - c) - h
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        inside = np.minimum(np.max(q, axis=-1), 0.0)
        return outside + inside

    return f


def sdf_shell(outer_r: float, inner_r: float):
    # CSG spherical shell: sign-correct signed distance (not Euclidean inside shell)
    def f(P):
        r = np.linalg.norm(P, axis=-1)
        return np.maximum(r - outer_r, inner_r - r)

    return f


def build_analytic_shapes() -> Dict[str, Dict]:
    """Synthetic analytic suite with known topology (beta0, beta1, beta2)."""
    shapes = {}

    def add(name, fn, expected, description, semantic=None):
        shapes[name] = {
            "name": name,
            "sdf": fn,
            "expected_betti": tuple(expected),
            "description": description,
            "semantic": semantic or {"kind": "none"},
        }

    add("sphere", sdf_sphere((0, 0, 0), 0.55), (1, 0, 0),
        "Single solid sphere r=0.55; baseline smooth component.",
        {"kind": "solid_recall"})
    add("torus", sdf_torus(0.45, 0.17), (1, 1, 0),
        "Solid torus major R=0.45, minor r=0.17; one component and one tunnel (beta1=1).",
        {"kind": "solid_recall"})
    add("two_components",
        sdf_union(sdf_sphere((-0.40, 0, 0), 0.28), sdf_sphere((0.40, 0, 0), 0.20)),
        (2, 0, 0),
        "Two disconnected spheres (r=0.28 and r=0.20), surface gap ~0.32; two components.",
        {"kind": "small_component_recall", "center": (0.40, 0, 0), "radius": 0.20})
    add("nested_cavity_shell", sdf_shell(0.62, 0.32), (1, 0, 1),
        "Spherical shell outer r=0.62 minus inner cavity r=0.32; one component, one cavity.",
        {"kind": "shell_cavity", "inner_radius": 0.32})
    add("thin_bridge",
        sdf_union(
            sdf_sphere((-0.42, 0, 0), 0.26),
            sdf_sphere((0.42, 0, 0), 0.26),
            sdf_capsule((-0.42, 0, 0), (0.42, 0, 0), 0.07),
        ),
        (1, 0, 0),
        "Two lobes joined by a thin capsule bridge r=0.07; connected, no tunnel/cavity.",
        {"kind": "thin_bridge"})
    add("thin_wall", sdf_box(0.07, 0.45, 0.45), (1, 0, 0),
        "Thin box wall thickness 0.14; solid one component, thin wall.",
        {"kind": "thin_wall"})
    add("near_contact",
        sdf_union(sdf_sphere((-0.36, 0, 0), 0.31), sdf_sphere((0.36, 0, 0), 0.31)),
        (2, 0, 0),
        "Two spheres r=0.31 with surface gap 0.10; separated (two components), near-contact.",
        {"kind": "near_contact", "gap_half_width": 0.06, "gap_radius": 0.18})
    return shapes


# ---------------------------------------------------------------------------
# Grid topology metrics
# ---------------------------------------------------------------------------
def label_components(mask: np.ndarray, connectivity: int = 6) -> Tuple[np.ndarray, Dict[int, int]]:
    """Guaranteed-convergent connected components (DFS) with 6 or 26 neighbours."""
    m = np.asarray(mask, dtype=bool)
    nz, ny, nx = m.shape
    flat = m.tobytes()
    n = m.size
    lab = [0] * n
    nb = nz * ny
    if connectivity == 6:
        neigh = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    elif connectivity == 26:
        neigh = tuple(
            (dz, dy, dx)
            for dz in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if not (dz == 0 and dy == 0 and dx == 0)
        )
    else:
        raise ValueError("connectivity must be 6 or 26")
    sizes: Dict[int, int] = {}
    cur = 0
    for start in np.flatnonzero(m):
        s = int(start)
        if lab[s] != 0:
            continue
        cur += 1
        lab[s] = cur
        stack = [s]
        count = 0
        while stack:
            v = stack.pop()
            count += 1
            z = v // nb
            rem = v - z * nb
            y = rem // nx
            x = rem - y * nx
            for dz, dy, dx in neigh:
                zz = z + dz
                yy = y + dy
                xx = x + dx
                if 0 <= zz < nz and 0 <= yy < ny and 0 <= xx < nx:
                    j = (zz * ny + yy) * nx + xx
                    if flat[j] and lab[j] == 0:
                        lab[j] = cur
                        stack.append(j)
        sizes[cur] = count
    return np.asarray(lab, dtype=np.int32).reshape(m.shape), sizes


def thin_proxy_mask(occ: np.ndarray) -> np.ndarray:
    """Existing repository-style thin proxy: occupied voxel with empty/outside
    neighbour +/-2 voxels along x, y or z."""
    occ = np.asarray(occ, dtype=bool)
    p = np.pad(occ, 2, constant_values=False)
    c = p[2:-2, 2:-2, 2:-2]
    thin = np.zeros_like(occ)
    for axis in range(3):
        sl_p = [slice(2, -2)] * 3
        sl_m = [slice(2, -2)] * 3
        sl_lo = [slice(2, -2)] * 3
        sl_hi = [slice(2, -2)] * 3
        if axis == 0:
            sl_p[0] = slice(4, None)
            sl_m[0] = slice(None, -4)
        elif axis == 1:
            sl_p[1] = slice(4, None)
            sl_m[1] = slice(None, -4)
        else:
            sl_p[2] = slice(4, None)
            sl_m[2] = slice(None, -4)
        thin |= occ & (~p[tuple(sl_p)] | ~p[tuple(sl_m)])
    return thin


def thin_core_mask(occ: np.ndarray) -> np.ndarray:
    """Occupied voxel that is locally thin: both +/-2 neighbours are empty/outside
    along at least one axis (two-sided version of the thin proxy)."""
    occ = np.asarray(occ, dtype=bool)
    p = np.pad(occ, 2, constant_values=False)
    thin = np.zeros_like(occ)
    for axis in range(3):
        sl_p = [slice(2, -2)] * 3
        sl_m = [slice(2, -2)] * 3
        if axis == 0:
            sl_p[0] = slice(4, None)
            sl_m[0] = slice(None, -4)
        elif axis == 1:
            sl_p[1] = slice(4, None)
            sl_m[1] = slice(None, -4)
        else:
            sl_p[2] = slice(4, None)
            sl_m[2] = slice(None, -4)
        thin |= occ & (~p[tuple(sl_p)] & ~p[tuple(sl_m)])
    return thin


def euler_characteristic_cubical(occ: np.ndarray) -> int:
    """Euler characteristic of the closed cubical complex formed by occupied cells.

    Uses the foreground-26 / closed-cube convention: chi = V - E + F - C.
    """
    occ = np.asarray(occ, dtype=bool)
    if not occ.any():
        return 0
    o = np.pad(occ, 1, constant_values=False)
    # faces
    fz = o[:-1, 1:-1, 1:-1] | o[1:, 1:-1, 1:-1]
    fy = o[1:-1, :-1, 1:-1] | o[1:-1, 1:, 1:-1]
    fx = o[1:-1, 1:-1, :-1] | o[1:-1, 1:-1, 1:]
    F = int(fz.sum()) + int(fy.sum()) + int(fx.sum())
    # edges parallel to z, y, x
    ez = (o[1:-1, :-1, :-1] | o[1:-1, 1:, :-1] |
          o[1:-1, :-1, 1:] | o[1:-1, 1:, 1:])
    ey = (o[:-1, 1:-1, :-1] | o[1:, 1:-1, :-1] |
          o[:-1, 1:-1, 1:] | o[1:, 1:-1, 1:])
    ex = (o[:-1, :-1, 1:-1] | o[1:, :-1, 1:-1] |
          o[:-1, 1:, 1:-1] | o[1:, 1:, 1:-1])
    E = int(ez.sum()) + int(ey.sum()) + int(ex.sum())
    # vertices
    v = (o[:-1, :-1, :-1] | o[1:, :-1, :-1] | o[:-1, 1:, :-1] | o[1:, 1:, :-1] |
         o[:-1, :-1, 1:] | o[1:, :-1, 1:] | o[:-1, 1:, 1:] | o[1:, 1:, 1:])
    V = int(v.sum())
    C = int(occ.sum())
    return V - E + F - C


def cavity_mask(occ: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Return (cavity_mask, cavity_count, cavity_voxels) using padded empty 6-components."""
    occ = np.asarray(occ, dtype=bool)
    padded = np.pad(occ, 1, constant_values=False)
    empty = ~padded
    labels, sizes = label_components(empty, connectivity=6)
    exterior = int(labels[0, 0, 0])
    cavity_labels = [l for l in sizes if l != exterior and l != 0]
    mask_padded = np.zeros_like(empty)
    for l in cavity_labels:
        mask_padded |= labels == l
    mask = mask_padded[1:-1, 1:-1, 1:-1]
    cav_vox = int(sum(sizes[l] for l in cavity_labels))
    return mask, len(cavity_labels), cav_vox


def voxel_topology(occ: np.ndarray, include_labels: bool = False) -> Dict:
    """Compute topology metrics on an occupancy grid using explicit conventions.

    Conventions:
      * solid components: both 6- and 26-connectivity are reported;
      * closed-cube cubical complex: beta0 = 26-connected solid components;
      * cavities: bounded complement components under empty 6-connectivity on a
        one-voxel padded grid; beta2 = cavities;
      * beta1 = beta0 + beta2 - chi (Euler consistency relation).
    These are empirical voxel-grid estimates, not certificates.
    """
    occ = np.asarray(occ, dtype=bool)
    t0 = time.perf_counter()
    lab6, sizes6 = label_components(occ, connectivity=6)
    lab26, sizes26 = label_components(occ, connectivity=26)
    t_labels = time.perf_counter() - t0
    t1 = time.perf_counter()
    cav_mask, n_cav, cav_vox = cavity_mask(occ)
    t_cav = time.perf_counter() - t1
    t2 = time.perf_counter()
    chi = euler_characteristic_cubical(occ)
    t_euler = time.perf_counter() - t2
    comp6 = len(sizes6)
    comp26 = len(sizes26)
    beta0 = comp26
    beta2 = n_cav
    beta1 = beta0 + beta2 - chi
    solid = int(occ.sum())
    total = int(occ.size)
    empty = total - solid
    out = {
        "grid_voxels": total,
        "solid_voxels": solid,
        "empty_voxels": empty,
        "inside_outside_counts": {"inside_solid_voxels": solid, "outside_empty_voxels": empty,
                                  "bounded_cavity_voxels": cav_vox},
        "components_6": comp6,
        "components_26": comp26,
        "component_sizes_6_top": sorted(sizes6.values(), reverse=True)[:10],
        "component_sizes_26_top": sorted(sizes26.values(), reverse=True)[:10],
        "cavities": n_cav,
        "exterior_empty_components": 1 if empty > 0 else 0,
        "euler_characteristic": int(chi),
        "betti0": int(beta0),
        "betti1_tunnels": int(beta1),
        "betti2_cavities": int(beta2),
        "betti_tuple": [int(beta0), int(beta1), int(beta2)],
        "betti_formula_consistent": bool(beta1 >= 0),
        "timing_sec": {
            "components_6_26": float(t_labels),
            "cavities": float(t_cav),
            "euler": float(t_euler),
            "total": float(time.perf_counter() - t0),
        },
    }
    if include_labels:
        out["_labels6"] = lab6
        out["_labels26"] = lab26
        out["_component_sizes6"] = sizes6
        out["_component_sizes26"] = sizes26
        out["_cavity_mask"] = cav_mask
    return out


def occupancy_iou_binary(ref: np.ndarray, comp: np.ndarray) -> Dict:
    ref = np.asarray(ref, dtype=bool)
    comp = np.asarray(comp, dtype=bool)
    both = int(np.logical_and(ref, comp).sum())
    either = int(np.logical_or(ref, comp).sum())
    fp = int(np.logical_and(~ref, comp).sum())
    fn = int(np.logical_and(ref, ~comp).sum())
    return {
        "iou": 1.0 if either == 0 else both / either,
        "sign_mismatch_fraction": float(np.logical_xor(ref, comp).mean()),
        "false_positive_fraction_of_grid": fp / ref.size,
        "false_negative_fraction_of_grid": fn / ref.size,
        "false_positive_voxels": fp,
        "false_negative_voxels": fn,
        "ref_solid_voxels": int(ref.sum()),
        "comp_solid_voxels": int(comp.sum()),
    }


def thin_recall_precision(ref_occ: np.ndarray, comp_occ: np.ndarray) -> Dict:
    thin_ref = thin_proxy_mask(ref_occ)
    thin_comp = thin_proxy_mask(comp_occ)
    tref = int(thin_ref.sum())
    tcomp = int(thin_comp.sum())
    recall = 1.0 if tref == 0 else float(np.logical_and(thin_ref, comp_occ).sum()) / tref
    # Precision: compressed thin voxels that are also reference occupied.
    precision = 1.0 if tcomp == 0 else float(np.logical_and(thin_comp, ref_occ).sum()) / tcomp
    exact_thin_recall = 1.0 if tref == 0 else float(np.logical_and(thin_ref, thin_comp).sum()) / tref
    return {
        "thin_proxy_ref_voxels": tref,
        "thin_proxy_comp_voxels": tcomp,
        "thin_recall": recall,
        "thin_precision_vs_ref_solid": precision,
        "thin_proxy_recall": exact_thin_recall,
    }


def sdf_band_error(ref_field: np.ndarray, comp_field: np.ndarray, dx: float,
                   band_half: float = 0.02) -> Dict:
    diff = np.asarray(comp_field, dtype=np.float64) - np.asarray(ref_field, dtype=np.float64)
    band = np.abs(ref_field) <= band_half
    out = {
        "sdf_rms_world": float(np.sqrt(np.mean(diff * diff))),
        "sdf_max_world": float(np.max(np.abs(diff))),
        "sdf_rms_voxels": float(np.sqrt(np.mean(diff * diff)) / dx),
        "sdf_max_voxels": float(np.max(np.abs(diff)) / dx),
        "near_surface_band_half_width": band_half,
        "near_surface_band_voxels": int(band.sum()),
    }
    if band.any():
        d = diff[band]
        out["near_surface_rms_world"] = float(np.sqrt(np.mean(d * d)))
        out["near_surface_max_world"] = float(np.max(np.abs(d)))
        out["near_surface_rms_voxels"] = float(np.sqrt(np.mean(d * d)) / dx)
        out["near_surface_max_voxels"] = float(np.max(np.abs(d)) / dx)
    return out


# ---------------------------------------------------------------------------
# Analytic semantic feature metrics
# ---------------------------------------------------------------------------
def semantic_feature_metrics(shape: Dict, pts: np.ndarray, ref_occ: np.ndarray,
                             comp_occ: np.ndarray, topo: Dict) -> Dict:
    """Shape-specific semantic metrics for protected features, on the eval grid."""
    sem = shape["semantic"]
    kind = sem["kind"]
    x = pts[..., 0]
    y = pts[..., 1]
    z = pts[..., 2]
    if kind == "solid_recall":
        ref_solid = int(ref_occ.sum())
        recall = 1.0 if ref_solid == 0 else float(np.logical_and(ref_occ, comp_occ).sum()) / ref_solid
        return {"kind": kind, "solid_recall": recall, "semantic_score": recall}
    if kind == "small_component_recall":
        c = np.asarray(sem["center"], dtype=np.float64)
        r = sem["radius"]
        region = ref_occ & (np.linalg.norm(pts - c, axis=-1) <= r + 0.03)
        recall = 1.0 if not region.any() else float(comp_occ[region].mean())
        return {"kind": kind, "small_component_recall": recall, "semantic_score": recall}
    if kind == "shell_cavity":
        r_in = sem["inner_radius"]
        rad = np.sqrt(x * x + y * y + z * z)
        cavity_region = (~ref_occ) & (rad <= r_in - 0.02)
        filled = 0.0 if not cavity_region.any() else float(comp_occ[cavity_region].mean())
        wall_region = ref_occ & (rad > r_in + 0.02)
        wall_recall = 1.0 if not wall_region.any() else float(comp_occ[wall_region].mean())
        score = 0.5 * wall_recall + 0.5 * (1.0 - filled)
        return {
            "kind": kind,
            "cavity_region_voxels": int(cavity_region.sum()),
            "cavity_filled_fraction": filled,
            "cavity_retained": bool(topo.get("cavities", 0) == 1 and filled == 0.0),
            "shell_wall_recall": wall_recall,
            "semantic_score": score,
        }
    if kind == "thin_bridge":
        rad_yz = np.sqrt(y * y + z * z)
        bridge_region = ref_occ & (np.abs(x) <= 0.16) & (rad_yz <= 0.10)
        recall = 1.0 if not bridge_region.any() else float(comp_occ[bridge_region].mean())
        return {
            "kind": kind,
            "bridge_region_voxels": int(bridge_region.sum()),
            "bridge_recall": recall,
            "bridge_preserved": bool(recall >= 0.99 and topo.get("components_26", 0) == 1),
            "semantic_score": recall,
        }
    if kind == "thin_wall":
        region = ref_occ
        recall = 1.0 if not region.any() else float(comp_occ[region].mean())
        return {
            "kind": kind,
            "wall_region_voxels": int(region.sum()),
            "wall_recall": recall,
            "semantic_score": recall,
        }
    if kind == "near_contact":
        hw = sem["gap_half_width"]
        gr = sem["gap_radius"]
        rad_yz = np.sqrt(y * y + z * z)
        corridor = (~ref_occ) & (np.abs(x) <= hw) & (rad_yz <= gr)
        closure = 0.0 if not corridor.any() else float(comp_occ[corridor].mean())
        return {
            "kind": kind,
            "gap_corridor_voxels": int(corridor.sum()),
            "gap_closure_fraction": closure,
            "gap_retained": bool(closure == 0.0 and topo.get("components_26", 0) == 2),
            "semantic_score": float(1.0 - closure),
        }
    return {"kind": "none", "semantic_score": 1.0}


# ---------------------------------------------------------------------------
# Topology-aware sampling / refinement prototype
# ---------------------------------------------------------------------------
def shift_zero(a: np.ndarray, k: int, axis: int) -> np.ndarray:
    """out[i] = a[i-k] along axis with zero padding (content shifts by +k)."""
    if k == 0:
        return a
    out = np.zeros_like(a)
    sl_dst = [slice(None)] * 3
    sl_src = [slice(None)] * 3
    if k > 0:
        sl_dst[axis] = slice(k, None)
        sl_src[axis] = slice(None, -k)
    else:
        kk = -k
        sl_dst[axis] = slice(None, -kk)
        sl_src[axis] = slice(kk, None)
    out[tuple(sl_dst)] = a[tuple(sl_src)]
    return out


def dilate6(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    for axis in range(3):
        out |= shift_zero(mask, 1, axis) | shift_zero(mask, -1, axis)
    return out


def near_gap_mask(occ: np.ndarray) -> np.ndarray:
    """Empty cells lying between solid cells within +/-2 voxels along an axis."""
    occ = np.asarray(occ, dtype=bool)
    gap = np.zeros_like(occ)
    for axis in range(3):
        # solid at coordinate +d / -d is shift_zero(occ, -d / +d)
        solid_plus = shift_zero(occ, -1, axis) | shift_zero(occ, -2, axis)
        solid_minus = shift_zero(occ, 1, axis) | shift_zero(occ, 2, axis)
        gap |= (~occ) & solid_plus & solid_minus
    return gap


def build_reference_profile(oracle: Callable[[np.ndarray], np.ndarray], R: int = 32) -> Dict:
    """Offline coarse reference topology/curvature profile used by sampling strategies."""
    t0 = time.perf_counter()
    coords = grid_coords(R)
    pts = coords.reshape(-1, 3)
    D = oracle(pts).reshape(R, R, R).astype(np.float64)
    occ = D <= 0.0
    dx = 2.0 / R
    topo = voxel_topology(occ)
    lab26, sizes26 = label_components(occ, 26)
    cav_mask, n_cav, cav_vox = cavity_mask(occ)
    thin = thin_core_mask(occ)
    gap = near_gap_mask(occ)
    gap_wall = dilate6(gap) & occ
    cavity_wall = dilate6(cav_mask) & occ
    # deep solid interior: occupied with all 6 face-neighbours occupied
    interior = occ.copy()
    for axis in range(3):
        interior &= shift_zero(occ, 1, axis) & shift_zero(occ, -1, axis)
    if not interior.any():
        interior = occ.copy()
    surface_band = np.abs(D) <= 1.5 * dx
    # curvature proxy: |Laplacian(D)| on profile grid
    gz, gy, gx = np.gradient(D, dx, dx, dx)
    lap = np.gradient(gz, dx, axis=0) + np.gradient(gy, dx, axis=1) + np.gradient(gx, dx, axis=2)
    curvature = np.abs(lap)
    strata = []
    for name, mask, weight in [
        ("thin_core_solid", thin, 3.0),
        ("gap_empty", gap, 3.0),
        ("gap_wall", gap_wall, 2.0),
        ("cavity_inside", cav_mask, 2.0),
        ("cavity_wall", cavity_wall, 2.0),
        ("component_interior", interior, 2.0),
        ("surface_band", surface_band, 1.5),
    ]:
        n = int(mask.sum())
        if n > 0:
            strata.append({"name": name, "mask": mask, "cells": coords[mask].copy(),
                           "n_cells": n, "weight": float(weight)})
    t_profile = time.perf_counter() - t0
    return {
        "R": R,
        "dx": dx,
        "coords": coords,
        "pts_flat": pts,
        "D": D,
        "occ": occ,
        "topo": topo,
        "labels26": lab26,
        "component_sizes26": sizes26,
        "cavity_mask": cav_mask,
        "n_cavities": n_cav,
        "cavity_voxels": cav_vox,
        "thin_mask": thin,
        "gap_mask": gap,
        "gap_wall_mask": gap_wall,
        "cavity_wall_mask": cavity_wall,
        "interior_mask": interior,
        "surface_band": surface_band,
        "curvature": curvature,
        "strata": strata,
        "profile_precompute_sec": t_profile,
        "profile_oracle_queries": int(R ** 3),
    }


def build_profile_maps(profile: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """Build per-profile-cell topology weights and curvature priority maps."""
    occ_shape = profile["occ"].shape
    topo_w = np.zeros(occ_shape, dtype=np.float64)
    weights = {
        "thin_core_solid": 12.0,
        "gap_empty": 12.0,
        "gap_wall": 10.0,
        "cavity_inside": 10.0,
        "cavity_wall": 8.0,
        "component_interior": 2.0,
        "surface_band": 0.5,
    }
    for s in profile["strata"]:
        w = weights.get(s["name"], 1.0)
        topo_w[s["mask"]] = np.maximum(topo_w[s["mask"]], w)
    curv = profile["curvature"]
    surf = profile["surface_band"]
    vals = curv[surf]
    med = float(np.median(vals[vals > 0])) if np.any(vals > 0) else 1.0
    curv_score = np.where(surf, curv + 0.05 * med, 0.0)
    return topo_w, curv_score


class OctLeaf:
    __slots__ = ("z", "y", "x", "d", "val", "neg", "prio", "feat", "score")

    def __init__(self, z, y, x, d, val, prio, feat=0.0, score=0.0):
        self.z = int(z)
        self.y = int(y)
        self.x = int(x)
        self.d = int(d)
        self.val = float(val)
        self.neg = bool(val <= 0.0)
        self.prio = prio
        self.feat = float(feat)
        self.score = float(score)


def _leaf_hash(z: int, y: int, x: int, d: int) -> int:
    return (z * 73856093 ^ y * 19349663 ^ x * 83492791 ^ d * 2654435761) & 0xFFFFFFFF


def _centre(z: int, y: int, x: int, d: int) -> Tuple[float, float, float]:
    ns = 2.0 / float(1 << d)
    return (-1.0 + (x + 0.5) * ns, -1.0 + (y + 0.5) * ns, -1.0 + (z + 0.5) * ns)


def build_octree_field(oracle: Callable[[np.ndarray], np.ndarray], strategy: str,
                       profile: Dict, budget_leaves: int, max_depth: int = 6) -> Dict:
    """Build a one-sample-per-leaf adaptive octree on the dyadic [-1,1]^3 domain.

    Leaf centres are exact oracle queries.  The profile grid is Rp=32 (depth 5)
    and the held-out validation grid is R=64 (depth 6), both dyadic and aligned.
    Strategies:
      * uniform: split shallowest leaves first (balanced refinement);
      * curvature: split leaves covering highest reference surface curvature from
        the shared offline profile (with a small floor on flat surfaces);
      * topology_aware: split leaves with topology-weighted mismatch against the
        offline reference profile, then topology-protected feature cells
        (thin core, narrow gap and walls, cavity interior/wall, component interior).
    """
    profile_R = int(profile["R"])
    profile_depth = int(round(math.log2(profile_R)))
    if (1 << profile_depth) != profile_R:
        raise ValueError("profile resolution must be a power of two")
    if max_depth < profile_depth:
        raise ValueError("max_depth must be >= profile depth")
    occ = profile["occ"]
    topo_w, curv_score = build_profile_maps(profile)
    t0 = time.perf_counter()

    def make_leaf(z, y, x, d, val, parent=None):
        neg = bool(val <= 0.0)
        if strategy == "uniform":
            return OctLeaf(z, y, x, d, val, (-d, _leaf_hash(z, y, x, d)))
        if strategy == "curvature":
            if d <= profile_depth:
                k = 1 << (profile_depth - d)
                sc = float(curv_score[z * k:(z + 1) * k,
                                      y * k:(y + 1) * k,
                                      x * k:(x + 1) * k].max())
            else:
                sc = parent.score
            return OctLeaf(z, y, x, d, val, (sc, -d, _leaf_hash(z, y, x, d)), score=sc)
        if strategy == "topology_aware":
            if d <= profile_depth:
                k = 1 << (profile_depth - d)
                blk_occ = occ[z * k:(z + 1) * k, y * k:(y + 1) * k, x * k:(x + 1) * k]
                blk_w = topo_w[z * k:(z + 1) * k, y * k:(y + 1) * k, x * k:(x + 1) * k]
                mis = neg != blk_occ
                misw = float(blk_w[mis].sum())
                feat = float(blk_w.max())
            else:
                misw = 0.0
                feat = parent.feat
            prio = (misw * 100.0 + feat, -d, _leaf_hash(z, y, x, d))
            return OctLeaf(z, y, x, d, val, prio, feat=feat)
        raise ValueError(f"unknown strategy {strategy}")

    roots = oracle(np.array([[0.0, 0.0, 0.0]], dtype=np.float64))
    root_val = float(roots[0])
    root = make_leaf(0, 0, 0, 0, root_val)
    leaves = [root]
    queries = 1
    splits = 0
    while len(leaves) + 7 <= budget_leaves:
        best_i = -1
        best_prio = None
        for i, l in enumerate(leaves):
            if l.d >= max_depth:
                continue
            if best_prio is None or l.prio > best_prio:
                best_prio = l.prio
                best_i = i
        if best_i < 0:
            break
        parent = leaves.pop(best_i)
        d = parent.d + 1
        z0, y0, x0 = parent.z * 2, parent.y * 2, parent.x * 2
        pts = []
        ids = []
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    z, y, x = z0 + dz, y0 + dy, x0 + dx
                    pts.append(_centre(z, y, x, d))
                    ids.append((z, y, x))
        vals = oracle(np.asarray(pts, dtype=np.float64))
        queries += 8
        splits += 1
        for (z, y, x), val in zip(ids, vals):
            leaves.append(make_leaf(z, y, x, d, float(val), parent))
    t_build = time.perf_counter() - t0
    depth_counts: Dict[int, int] = {}
    for l in leaves:
        depth_counts[l.d] = depth_counts.get(l.d, 0) + 1
    return {
        "strategy": strategy,
        "leaves": leaves,
        "leaf_count": len(leaves),
        "budget_leaves": int(budget_leaves),
        "max_depth": max_depth,
        "actual_max_depth": max(l.d for l in leaves),
        "depth_counts": {str(k): v for k, v in sorted(depth_counts.items())},
        "splits": splits,
        "oracle_queries_leaf_sampling": queries,
        "profile_oracle_queries_offline": int(profile["profile_oracle_queries"]),
        "profile_precompute_sec": float(profile["profile_precompute_sec"]),
        "octree_build_sec": float(t_build),
    }


def rasterize_octree(leaves: Sequence[OctLeaf], R: int, max_depth: int) -> np.ndarray:
    """Evaluate piecewise-constant leaf signs on a dyadic R=2^max_depth grid."""
    if (1 << max_depth) != R:
        raise ValueError("validation R must equal 2^max_depth for dyadic rasterization")
    occ = np.zeros((R, R, R), dtype=bool)
    for l in leaves:
        k = 1 << (max_depth - l.d)
        occ[l.z * k:(l.z + 1) * k, l.y * k:(l.y + 1) * k, l.x * k:(l.x + 1) * k] = l.neg
    return occ


def evaluate_octree_field(shape: Optional[Dict], octree: Dict, leaf_occ: np.ndarray,
                          eval_pts: np.ndarray, eval_shape: Tuple[int, int, int],
                          ref_occ_eval: np.ndarray, eval_ref_D: np.ndarray,
                          timings: bool = True) -> Dict:
    t0 = time.perf_counter()
    topo = voxel_topology(leaf_occ, include_labels=False)
    occ_met = occupancy_iou_binary(ref_occ_eval, leaf_occ)
    thin_met = thin_recall_precision(ref_occ_eval, leaf_occ)
    sem = {}
    if shape is not None:
        pts3 = eval_pts.reshape(eval_shape + (3,))
        sem = semantic_feature_metrics(shape, pts3, ref_occ_eval, leaf_occ, topo)
    out = {
        "sign_mismatch_fraction": occ_met["sign_mismatch_fraction"],
        "occupancy_iou": occ_met["iou"],
        "false_positive_fraction_of_grid": occ_met["false_positive_fraction_of_grid"],
        "false_negative_fraction_of_grid": occ_met["false_negative_fraction_of_grid"],
        "thin_recall": thin_met["thin_recall"],
        "thin_precision_vs_ref_solid": thin_met["thin_precision_vs_ref_solid"],
        "thin_proxy_recall": thin_met["thin_proxy_recall"],
        "thin_proxy_ref_voxels": thin_met["thin_proxy_ref_voxels"],
        "components_6": topo["components_6"],
        "components_26": topo["components_26"],
        "cavities": topo["cavities"],
        "euler_characteristic": topo["euler_characteristic"],
        "betti0": topo["betti0"],
        "betti1_tunnels": topo["betti1_tunnels"],
        "betti2_cavities": topo["betti2_cavities"],
        "betti_tuple": topo["betti_tuple"],
        "semantic": sem,
        "octree": {
            "leaf_count": octree["leaf_count"],
            "actual_max_depth": octree["actual_max_depth"],
            "depth_counts": octree["depth_counts"],
            "splits": octree["splits"],
            "oracle_queries_leaf_sampling": octree["oracle_queries_leaf_sampling"],
            "profile_oracle_queries_offline": octree["profile_oracle_queries_offline"],
        },
    }
    if shape is not None:
        exp = list(shape["expected_betti"])
        out["expected_betti"] = exp
        out["topology_exact_match"] = bool(out["betti_tuple"] == exp)
    if timings:
        out["timing_sec"] = {
            "octree_build": float(octree["octree_build_sec"]),
            "voxel_topology_on_leaf_field": float(topo["timing_sec"]["total"]),
            "total_eval": float(time.perf_counter() - t0),
        }
    return out
