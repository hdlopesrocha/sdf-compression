#!/usr/bin/env python3
"""CPU prototype for LOD-aware conservative SDF octree ray traversal.

This script accompanies docs/report/intelligent_sdf_traversal.tex.  It decodes the
reference rabbit SDF grid from assets/algorithms/none.sdfc (dense 128^3 FP32,
trilinear interpolation), builds an adaptive bounded octree with conservative
min/max interval classification, and compares two CPU primary-ray tracers on the
benchmark camera (640x480, yaw 35 deg, pitch 18 deg, distance 2.2, FOV 45 deg):

  1. baseline: conventional sphere tracing of the full trilinear field;
  2. hierarchy-first: front-to-back octree traversal that skips certified
     exterior/interior regions using per-node conservative interval certificates
     and only sphere-traces inside potential-surface leaves.

All measurements produced by this script are real measurements of this CPU
prototype (Python 3 + NumPy decoding/plotting, scalar Python tracing loops).  They
are not GPU timings of the C++/Vulkan runtime.

Reproduce from the repository root:
    python3 tools/report_prototypes/traversal/run_prototype.py
"""

from __future__ import annotations

import json
import math
import statistics
import struct
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

ROOT = Path(__file__).resolve().parents[3]
ASSET_PATH = ROOT / "assets" / "algorithms" / "none.sdfc"
JSON_OUT = ROOT / "assets" / "prototypes" / "traversal_results.json"
FIG_DIR = ROOT / "docs" / "report" / "figures" / "prototypes"
RESULTS_MD = ROOT / "tools" / "report_prototypes" / "traversal" / "RESULTS.md"

# Benchmark camera / tracing settings matching the runtime defaults used by the
# report's benchmark protocol (src/app/main.cpp, src/core/Config.hpp).
WIDTH = 640
HEIGHT = 480
YAW_DEG = 35.0
PITCH_DEG = 18.0
DISTANCE = 2.2
FOV_DEG = 45.0
TARGET = (0.0, 0.0, 0.0)
MAX_STEPS = 192
STEP_SCALE = 0.85
HIT_EPS = 1.5e-4
MAX_OCTREE_DEPTH = 6

# SDFC section tags (see src/compression/Serialization.cpp).
TAG_INFO = 0x494E464F    # "INFO" stored little-endian
TAG_FIELD = 0x464C4444   # "FLDD"


def parse_sdfc_dense_grid(path: Path):
    """Decode header/root bounds and dense FP32 reference grid from an .sdfc file."""
    data = path.read_bytes()
    if data[:4] != b"SDFC":
        raise ValueError("not an SDFC file")
    version, flags, crc, section_count = struct.unpack_from("<IIII", data, 4)
    pos = 20
    info = None
    field = None
    for _ in range(section_count):
        tag, sver, length = struct.unpack_from("<IIQ", data, pos)
        pos += 16
        payload = pos
        pos += length
        if tag == TAG_INFO:
            off = payload + 4  # format version u32
            vals = struct.unpack_from("<12f", data, off)  # origBmin/max, normBmin/max
            off += 48
            center = struct.unpack_from("<3f", data, off)
            off += 12
            scale = struct.unpack_from("<f", data, off)[0]
            off += 4
            root_min = struct.unpack_from("<3f", data, off)
            off += 12
            root_max = struct.unpack_from("<3f", data, off)
            off += 12
            root_half = struct.unpack_from("<f", data, off)[0]
            info = {
                "format_version": version >> 16,
                "format_minor": version & 0xFFFF,
                "original_bmin": list(vals[0:3]),
                "original_bmax": list(vals[3:6]),
                "normalized_bmin": list(vals[6:9]),
                "normalized_bmax": list(vals[9:12]),
                "original_center": list(center),
                "normalization_scale": scale,
                "root_min": list(root_min),
                "root_max": list(root_max),
                "root_half": root_half,
            }
        elif tag == TAG_FIELD:
            off = payload
            alg, etype, dim = struct.unpack_from("<IIi", data, off)
            off += 12
            grid_min = struct.unpack_from("<3f", data, off)
            off += 12
            grid_max = struct.unpack_from("<3f", data, off)
            off += 12
            band_width, band_block, band_bricks, wave_levels, wave_thresh = struct.unpack_from("<fiiif", data, off)
            off += 20
            off += 32  # keptBricks, keptDetailCells, storedFieldBytes, runtimeFieldBytes
            zlib_mode, word_count, header_words = struct.unpack_from("<III", data, off)
            off += 12
            header = struct.unpack_from(f"<{header_words}I", data, off)
            off += 4 * header_words
            if alg != 2 or etype != 1:
                raise ValueError(f"expected NoCompression dense FP32 field (alg=2, etype=1), got alg={alg}, etype={etype}")
            if zlib_mode != 0:
                raise ValueError("unexpected zlib-compressed dense FP32 payload")
            n = dim * dim * dim
            if word_count != header_words + n:
                raise ValueError(f"unexpected field word count {word_count}")
            grid = np.frombuffer(data, dtype="<f4", count=n, offset=off).copy()
            # GPU index layout is (z*dim + y)*dim + x -> reshape(z, y, x).
            grid = grid.reshape(dim, dim, dim)
            field = {
                "algorithm_id": alg,
                "evaluator_type": etype,
                "grid_dim": dim,
                "grid_min": list(grid_min),
                "grid_max": list(grid_max),
                "band_width": band_width,
                "band_block": band_block,
                "band_bricks_axis": band_bricks,
                "wavelet_levels": wave_levels,
                "wavelet_threshold": wave_thresh,
                "zlib_mode": zlib_mode,
                "field_word_count": word_count,
                "grid": grid,
            }
    if info is None or field is None:
        raise ValueError("missing INFO or FIELD section")
    return info, field


def camera_rays(width, height, yaw_deg, pitch_deg, distance, fov_deg, target):
    """Generate primary rays exactly matching shaders/raymarch.comp + Runtime.cpp."""
    yr = math.radians(yaw_deg)
    pr = math.radians(pitch_deg)
    tx, ty, tz = target
    pos = np.array([
        tx + math.cos(pr) * math.sin(yr) * distance,
        ty + math.sin(pr) * distance,
        tz + math.cos(pr) * math.cos(yr) * distance,
    ], dtype=np.float64)
    fwd = np.array(target, dtype=np.float64) - pos
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    cam_up /= np.linalg.norm(cam_up)
    tan_half = math.tan(math.radians(fov_deg) * 0.5)

    xs = (np.arange(width, dtype=np.float64) + 0.5) / width * 2.0 - 1.0
    ys = 1.0 - (np.arange(height, dtype=np.float64) + 0.5) / height * 2.0
    aspect = width / height
    ndc_x = xs[None, :]
    ndc_y = ys[:, None]
    dx = fwd[0] + right[0] * (ndc_x * aspect * tan_half) + cam_up[0] * (ndc_y * tan_half)
    dy = fwd[1] + right[1] * (ndc_x * aspect * tan_half) + cam_up[1] * (ndc_y * tan_half)
    dz = fwd[2] + right[2] * (ndc_x * aspect * tan_half) + cam_up[2] * (ndc_y * tan_half)
    inv_len = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
    dx *= inv_len
    dy *= inv_len
    dz *= inv_len
    return pos, dx, dy, dz, fwd, right, cam_up


def make_scalar_evaluator(grid, grid_min, grid_max, dim):
    """Scalar trilinear evaluator matching evalDenseGridAlg() (FP64 arithmetic)."""
    flat = grid.ravel().tolist()
    gx0, gy0, gz0 = map(float, grid_min)
    inv_sx = 1.0 / max(float(grid_max[0] - grid_min[0]), 1e-6)
    inv_sy = 1.0 / max(float(grid_max[1] - grid_min[1]), 1e-6)
    inv_sz = 1.0 / max(float(grid_max[2] - grid_min[2]), 1e-6)
    s = float(dim - 1)
    d = int(dim)
    d2 = d * d
    maxf = s

    def evaluate(px, py, pz):
        fx = (px - gx0) * inv_sx * s
        fy = (py - gy0) * inv_sy * s
        fz = (pz - gz0) * inv_sz * s
        if fx < 0.0:
            fx = 0.0
        elif fx > maxf:
            fx = maxf
        if fy < 0.0:
            fy = 0.0
        elif fy > maxf:
            fy = maxf
        if fz < 0.0:
            fz = 0.0
        elif fz > maxf:
            fz = maxf
        ix = int(fx)
        iy = int(fy)
        iz = int(fz)
        if ix > d - 2:
            ix = d - 2
            tx = 1.0
        else:
            tx = fx - ix
        if iy > d - 2:
            iy = d - 2
            ty = 1.0
        else:
            ty = fy - iy
        if iz > d - 2:
            iz = d - 2
            tz = 1.0
        else:
            tz = fz - iz
        o = (iz * d + iy) * d + ix
        o00 = flat[o]
        o01 = flat[o + 1]
        o10 = flat[o + d]
        o11 = flat[o + d + 1]
        o20 = flat[o + d2]
        o21 = flat[o + d2 + 1]
        o30 = flat[o + d2 + d]
        o31 = flat[o + d2 + d + 1]
        c00 = o00 + (o01 - o00) * tx
        c10 = o10 + (o11 - o10) * tx
        c01 = o20 + (o21 - o20) * tx
        c11 = o30 + (o31 - o30) * tx
        a = c00 + (c10 - c00) * ty
        b = c01 + (c11 - c01) * ty
        return a + (b - a) * tz

    return evaluate


def build_conservative_octree(grid, grid_min, grid_max, max_depth, hit_eps):
    """Build adaptive bounded octree with conservative min/max certificates.

    Each node stores its AABB, depth, certified field interval [mn, mx] and class:
      1 = certified exterior (mn > hit_eps, no hit for d < hit_eps),
      2 = certified interior (mx < -hit_eps, no hit for d < hit_eps),
      0 = potential surface (interval overlaps [-hit_eps, hit_eps]).
    Homogeneous nodes become leaves; potential nodes are subdivided up to max_depth.
    The interval is computed from all grid samples of the trilinear cells that
    overlap the node AABB, so it conservatively bounds the trilinear field on the
    node (trilinear extrema over a cell occur at cell corners).
    """
    dim = grid.shape[0]
    gmin = np.asarray(grid_min, dtype=np.float64)
    gmax = np.asarray(grid_max, dtype=np.float64)
    inv_span = 1.0 / (gmax - gmin)
    scale = float(dim - 1)
    eps = float(hit_eps)
    nodes = []
    stats = {
        "max_depth": int(max_depth),
        "node_count": 0,
        "internal_count": 0,
        "leaf_count": 0,
        "total_exterior_nodes": 0,
        "total_interior_nodes": 0,
        "total_potential_internal_nodes": 0,
        "total_potential_leaf_nodes": 0,
        "leaf_exterior": 0,
        "leaf_interior": 0,
        "leaf_potential": 0,
        "depth_histogram": {},
    }

    def sample_range(lo, hi):
        f0 = (lo - gmin) * inv_span
        f1 = (hi - gmin) * inv_span
        i0 = np.clip(np.floor(f0 * scale).astype(np.int64), 0, dim - 2)
        i1 = np.clip(np.floor(f1 * scale).astype(np.int64), 0, dim - 2) + 1
        return i0, i1

    def build(lo, hi, depth):
        idx = len(nodes)
        nodes.append(None)
        i0, i1 = sample_range(lo, hi)
        # grid axes are (z, y, x)
        sub = grid[i0[2]:i1[2] + 1, i0[1]:i1[1] + 1, i0[0]:i1[0] + 1]
        mn = float(sub.min())
        mx = float(sub.max())
        if mn > eps:
            cls = 1
        elif mx < -eps:
            cls = 2
        else:
            cls = 0
        children = None
        if cls == 0 and depth < max_depth:
            mid = (lo + hi) * 0.5
            half = mid - lo
            kids = []
            for oz in range(2):
                for oy in range(2):
                    for ox in range(2):
                        clo = np.array([lo[0] + half[0] * ox,
                                        lo[1] + half[1] * oy,
                                        lo[2] + half[2] * oz], dtype=np.float64)
                        kids.append(build(clo, clo + half, depth + 1))
            children = tuple(kids)
        nodes[idx] = (
            float(lo[0]), float(lo[1]), float(lo[2]),
            float(hi[0]), float(hi[1]), float(hi[2]),
            int(cls), float(mn), float(mx), int(depth), children,
        )
        return idx

    t0 = time.perf_counter()
    build(gmin.copy(), gmax.copy(), 0)
    build_sec = time.perf_counter() - t0

    depth_hist = {}
    for n in nodes:
        depth = n[9]
        depth_hist[depth] = depth_hist.get(depth, 0) + 1
        stats["total_" + ("exterior" if n[6] == 1 else "interior" if n[6] == 2 else
                          ("potential_internal" if n[10] is not None else "potential_leaf")) + "_nodes"] += 1
        if n[10] is None:
            stats["leaf_count"] += 1
            if n[6] == 1:
                stats["leaf_exterior"] += 1
            elif n[6] == 2:
                stats["leaf_interior"] += 1
            else:
                stats["leaf_potential"] += 1
        else:
            stats["internal_count"] += 1
    stats["node_count"] = len(nodes)
    stats["depth_histogram"] = {str(k): int(v) for k, v in sorted(depth_hist.items())}
    leaf_side = (float(gmax[0] - gmin[0])) / float(1 << max_depth)
    stats["leaf_side_length"] = leaf_side
    stats["root_bounds_min"] = list(grid_min)
    stats["root_bounds_max"] = list(grid_max)
    stats["classification_margin_eps_hit"] = eps
    stats["conservative_interval_basis"] = (
        "min/max over all grid samples of trilinear cells overlapping node AABB; "
        "trilinear extrema occur at cell corners"
    )
    stats["build_time_sec"] = build_sec
    stats["estimated_bytes"] = len(nodes) * 88  # rough Python tuple/object storage estimate
    return nodes, stats


def slab_intersect(ox, oy, oz, ix, iy, iz, x0, y0, z0, x1, y1, z1):
    """Ray-AABB slab intersection; returns (t0, t1) or None if no overlap."""
    ax = (x0 - ox) * ix
    bx = (x1 - ox) * ix
    if ax > bx:
        ax, bx = bx, ax
    ay = (y0 - oy) * iy
    by = (y1 - oy) * iy
    if ay > by:
        ay, by = by, ay
    az = (z0 - oz) * iz
    bz = (z1 - oz) * iz
    if az > bz:
        az, bz = bz, az
    t0 = ax if ax > ay else ay
    if az > t0:
        t0 = az
    t1 = bx if bx < by else by
    if bz < t1:
        t1 = bz
    if t1 < t0:
        return None
    return t0, t1


def trace_baseline(ro, dx_arr, dy_arr, dz_arr, width, height,
                   eval_fn, root_min, root_max, max_steps, step_scale, hit_eps):
    """Conventional full-field sphere tracing (matches marchRay dense path)."""
    ox, oy, oz = float(ro[0]), float(ro[1]), float(ro[2])
    rx0, ry0, rz0 = root_min
    rx1, ry1, rz1 = root_max
    eps = float(hit_eps)
    step_scale = float(step_scale)
    min_step = eps * 0.5
    n = width * height
    dxs = dx_arr.ravel().tolist()
    dys = dy_arr.ravel().tolist()
    dzs = dz_arr.ravel().tolist()

    hit = np.zeros(n, dtype=bool)
    hit_t = np.zeros(n, dtype=np.float64)
    steps_arr = np.zeros(n, dtype=np.int32)
    root_hit = np.zeros(n, dtype=bool)
    budget_exhausted = np.zeros(n, dtype=bool)

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    total_evals = 0
    for pi in range(n):
        dx = dxs[pi]
        dy = dys[pi]
        dz = dzs[pi]
        ix = 1.0 / (dx if abs(dx) >= 1e-9 else (1e-9 if dx >= 0 else -1e-9))
        iy = 1.0 / (dy if abs(dy) >= 1e-9 else (1e-9 if dy >= 0 else -1e-9))
        iz = 1.0 / (dz if abs(dz) >= 1e-9 else (1e-9 if dz >= 0 else -1e-9))
        inter = slab_intersect(ox, oy, oz, ix, iy, iz, rx0, ry0, rz0, rx1, ry1, rz1)
        if inter is None:
            continue
        t0, t1 = inter
        if t1 < 0.0:
            continue
        t_start = t0 if t0 > 0.0 else 0.0
        if t1 <= t_start:
            continue
        root_hit[pi] = True
        t = t_start
        t_end = t1
        hit_flag = False
        steps = 0
        for _ in range(max_steps):
            px = ox + dx * t
            py = oy + dy * t
            pz = oz + dz * t
            d = eval_fn(px, py, pz)
            steps += 1
            total_evals += 1
            if d < eps:
                hit_flag = True
                hit_t[pi] = t
                break
            step = d * step_scale
            if step < min_step:
                step = min_step
            t += step
            if t > t_end:
                break
        steps_arr[pi] = steps
        if hit_flag:
            hit[pi] = True
        elif steps >= max_steps:
            budget_exhausted[pi] = True
    cpu = time.process_time() - t_cpu0
    wall = time.perf_counter() - t_wall0
    return {
        "hit": hit.reshape(height, width),
        "hit_t": hit_t.reshape(height, width),
        "steps": steps_arr.reshape(height, width),
        "root_hit": root_hit.reshape(height, width),
        "budget_exhausted": budget_exhausted.reshape(height, width),
        "time_sec": cpu,
        "wall_time_sec": wall,
        "total_field_evals": total_evals,
    }


def trace_hierarchy(ro, dx_arr, dy_arr, dz_arr, width, height,
                    eval_fn, nodes, root_min, root_max,
                    max_steps, step_scale, hit_eps):
    """Hierarchy-first conservative octree traversal + local sphere tracing."""
    ox, oy, oz = float(ro[0]), float(ro[1]), float(ro[2])
    rx0, ry0, rz0 = root_min
    rx1, ry1, rz1 = root_max
    eps = float(hit_eps)
    step_scale = float(step_scale)
    min_step = eps * 0.5
    n = width * height
    dxs = dx_arr.ravel().tolist()
    dys = dy_arr.ravel().tolist()
    dzs = dz_arr.ravel().tolist()

    hit = np.zeros(n, dtype=bool)
    hit_t = np.zeros(n, dtype=np.float64)
    steps_arr = np.zeros(n, dtype=np.int32)
    root_hit = np.zeros(n, dtype=bool)
    budget_exhausted = np.zeros(n, dtype=bool)
    nodes_visited_arr = np.zeros(n, dtype=np.int32)
    leaf_entries_arr = np.zeros(n, dtype=np.int32)

    # Global traversal / classification counters.
    c_aabb = 0
    c_nodes_classified = 0
    c_cls_ext = 0
    c_cls_int = 0
    c_cls_pot_internal = 0
    c_cls_pot_leaf = 0
    c_culled = 0
    c_leaf_entries = 0
    c_skips = 0
    c_interval_skips = 0  # nodes skipped purely from stack clipping / culled

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    total_evals = 0
    slab = slab_intersect
    nodes_local = nodes
    for pi in range(n):
        dx = dxs[pi]
        dy = dys[pi]
        dz = dzs[pi]
        ix = 1.0 / (dx if abs(dx) >= 1e-9 else (1e-9 if dx >= 0 else -1e-9))
        iy = 1.0 / (dy if abs(dy) >= 1e-9 else (1e-9 if dy >= 0 else -1e-9))
        iz = 1.0 / (dz if abs(dz) >= 1e-9 else (1e-9 if dz >= 0 else -1e-9))
        c_aabb += 1
        inter = slab(ox, oy, oz, ix, iy, iz, rx0, ry0, rz0, rx1, ry1, rz1)
        if inter is None:
            continue
        t0, t1 = inter
        if t1 < 0.0:
            continue
        t_start = t0 if t0 > 0.0 else 0.0
        if t1 <= t_start:
            continue
        root_hit[pi] = True
        t_end = t1
        t_cur = t_start
        stack = [(0, t_start, t_end)]
        steps = 0
        evals = 0
        hit_flag = False
        h_t = 0.0
        visited = 0
        leaf_entries = 0

        while stack:
            if steps >= max_steps:
                break
            ni, tin, tout = stack.pop()
            if tout <= t_cur + 1e-12:
                c_culled += 1
                continue
            if tin < t_cur:
                tin = t_cur
            if tout < tin:
                c_culled += 1
                continue
            node = nodes_local[ni]
            cls = node[6]
            visited += 1
            c_nodes_classified += 1
            if cls == 1:
                c_cls_ext += 1
                c_skips += 1
                if tout > t_cur:
                    t_cur = tout
                    c_interval_skips += 1
                continue
            if cls == 2:
                c_cls_int += 1
                c_skips += 1
                if tout > t_cur:
                    t_cur = tout
                    c_interval_skips += 1
                continue
            children = node[10]
            if children is not None:
                c_cls_pot_internal += 1
                # Front-to-back ordering: collect children intersecting the
                # current ray segment, then push farthest first.
                pieces = []
                for ci in children:
                    cn = nodes_local[ci]
                    c_aabb += 1
                    # Inlined slab test for child boxes (hot path of this Python prototype).
                    cx0 = cn[0]; cy0 = cn[1]; cz0 = cn[2]
                    cx1 = cn[3]; cy1 = cn[4]; cz1 = cn[5]
                    ax = (cx0 - ox) * ix
                    bx = (cx1 - ox) * ix
                    if ax > bx:
                        ax, bx = bx, ax
                    ay = (cy0 - oy) * iy
                    by = (cy1 - oy) * iy
                    if ay > by:
                        ay, by = by, ay
                    az = (cz0 - oz) * iz
                    bz = (cz1 - oz) * iz
                    if az > bz:
                        az, bz = bz, az
                    ct0 = ax if ax > ay else ay
                    if az > ct0:
                        ct0 = az
                    ct1 = bx if bx < by else by
                    if bz < ct1:
                        ct1 = bz
                    if ct1 < ct0 or ct1 <= t_cur + 1e-12 or ct0 > t_end:
                        c_culled += 1
                        continue
                    pieces.append((ct0, ct1, ci))
                if len(pieces) > 1:
                    pieces.sort(key=lambda p: p[0], reverse=True)
                for ct0, ct1, ci in pieces:
                    stack.append((ci, ct0, ct1))
            else:
                c_cls_pot_leaf += 1
                c_leaf_entries += 1
                leaf_entries += 1
                t = tin
                while t <= tout + 1e-12 and steps < max_steps:
                    px = ox + dx * t
                    py = oy + dy * t
                    pz = oz + dz * t
                    d = eval_fn(px, py, pz)
                    steps += 1
                    evals += 1
                    total_evals += 1
                    if d < eps:
                        hit_flag = True
                        h_t = t
                        break
                    step = d * step_scale
                    if step < min_step:
                        step = min_step
                    nt = t + step
                    if nt >= tout:
                        if t >= tout:
                            break
                        t = tout
                    else:
                        t = nt
                if hit_flag:
                    break
                if steps >= max_steps:
                    break
                if tout > t_cur:
                    t_cur = tout
        steps_arr[pi] = steps
        nodes_visited_arr[pi] = visited
        leaf_entries_arr[pi] = leaf_entries
        if hit_flag:
            hit[pi] = True
            hit_t[pi] = h_t
        elif steps >= max_steps:
            budget_exhausted[pi] = True

    cpu = time.process_time() - t_cpu0
    wall = time.perf_counter() - t_wall0
    return {
        "hit": hit.reshape(height, width),
        "hit_t": hit_t.reshape(height, width),
        "steps": steps_arr.reshape(height, width),
        "root_hit": root_hit.reshape(height, width),
        "budget_exhausted": budget_exhausted.reshape(height, width),
        "nodes_visited": nodes_visited_arr.reshape(height, width),
        "leaf_entries": leaf_entries_arr.reshape(height, width),
        "time_sec": cpu,
        "wall_time_sec": wall,
        "total_field_evals": total_evals,
        "traversal_counts": {
            "aabb_tests": int(c_aabb),
            "nodes_classified": int(c_nodes_classified),
            "classified_exterior": int(c_cls_ext),
            "classified_interior": int(c_cls_int),
            "classified_potential_internal": int(c_cls_pot_internal),
            "classified_potential_leaf": int(c_cls_pot_leaf),
            "certified_exterior_skips": int(c_cls_ext),
            "certified_interior_skips": int(c_cls_int),
            "certified_region_skips_total": int(c_skips),
            "ray_interval_advances_over_skipped_nodes": int(c_interval_skips),
            "aabb_candidates_culled": int(c_culled),
            "potential_leaf_entries": int(c_leaf_entries),
        },
    }


def validate_conservative_classification(nodes, grid, grid_min, grid_max, eval_fn,
                                        hit_eps, samples=60000, seed=20261227):
    """Sample random points inside skipped leaves and verify sign certificates."""
    rng = np.random.default_rng(seed)
    skipped = [n for n in nodes if n[10] is None and n[6] != 0]
    if not skipped:
        return {"samples": 0, "violations": 0, "leaves_sampled": 0}
    pick_idx = rng.integers(0, len(skipped), size=samples)
    violations = 0
    min_margin = float("inf")
    for k in pick_idx:
        n = skipped[int(k)]
        px = n[0] + (n[3] - n[0]) * float(rng.random())
        py = n[1] + (n[4] - n[1]) * float(rng.random())
        pz = n[2] + (n[5] - n[2]) * float(rng.random())
        f = eval_fn(px, py, pz)
        if n[6] == 1:  # exterior
            margin = f - hit_eps
            if f <= 0.0:
                violations += 1
        else:  # interior
            margin = -hit_eps - f
            if f >= 0.0:
                violations += 1
        if margin < min_margin:
            min_margin = margin
    return {
        "samples": int(samples),
        "leaves_sampled_from": int(len(skipped)),
        "violations": int(violations),
        "min_margin_to_eps_threshold": float(min_margin),
        "seed": int(seed),
        "criterion": "exterior leaf samples must have F>0; interior leaf samples must have F<0",
    }


def trace_stats(trace, width, height):
    n = width * height
    hit = trace["hit"].ravel()
    root_hit = trace["root_hit"].ravel()
    steps = trace["steps"].ravel().astype(np.int64)
    hits = int(hit.sum())
    root_hits = int(root_hit.sum())
    hit_root = hit & root_hit
    miss_root = root_hit & ~hit
    total_steps = int(steps.sum())
    total_evals = int(trace["total_field_evals"])
    return {
        "total_pixels": int(n),
        "hit_pixels": hits,
        "hit_rate_all_pixels": hits / n,
        "hit_rate_root_intersecting_rays": (int(hit_root.sum()) / root_hits) if root_hits else 0.0,
        "root_box_intersecting_rays": root_hits,
        "root_box_miss_rays": int(n - root_hits),
        "miss_pixels_inside_root_box": int(miss_root.sum()),
        "budget_exhausted_rays": int(trace["budget_exhausted"].sum()),
        "total_march_steps": total_steps,
        "total_field_evaluations": total_evals,
        "avg_march_steps_all_pixels": total_steps / n,
        "avg_march_steps_root_intersecting_rays": total_steps / root_hits if root_hits else 0.0,
        "avg_march_steps_hit_rays": (int(steps.ravel()[hit].sum()) / hits) if hits else 0.0,
        "avg_march_steps_miss_rays_inside_root": (
            int(steps.ravel()[miss_root].sum()) / int(miss_root.sum())) if int(miss_root.sum()) else 0.0,
        "avg_field_evaluations_all_pixels": total_evals / n,
        "avg_field_evaluations_root_intersecting_rays": total_evals / root_hits if root_hits else 0.0,
        "avg_field_evaluations_hit_rays": (
            float(trace["steps"].ravel()[hit].sum()) / hits) if hits else 0.0,
        "cpu_trace_time_sec": float(trace["time_sec"]),
        "wall_trace_time_sec": float(trace.get("wall_time_sec", trace["time_sec"])),
        "cpu_trace_ms_per_frame": float(trace["time_sec"]) * 1000.0,
        "field_evaluations_per_sec": (total_evals / trace["time_sec"]) if trace["time_sec"] > 0 else 0.0,
    }


def trace_hierarchy_stats(trace, width, height):
    s = trace_stats(trace, width, height)
    n = width * height
    root_hits = max(int(s["root_box_intersecting_rays"]), 1)
    nodes_visited = trace["nodes_visited"].ravel().astype(np.int64)
    leaf_entries = trace["leaf_entries"].ravel().astype(np.int64)
    s.update(trace["traversal_counts"])
    s["avg_nodes_visited_all_pixels"] = int(nodes_visited.sum()) / n
    s["avg_nodes_visited_root_intersecting_rays"] = int(nodes_visited.sum()) / root_hits
    s["avg_potential_leaf_entries_root_intersecting_rays"] = int(leaf_entries.sum()) / root_hits
    s["avg_nodes_visited_hit_rays"] = (
        float(nodes_visited.ravel()[trace["hit"].ravel()].sum()) / s["hit_pixels"]) if s["hit_pixels"] else 0.0
    s["avg_nodes_visited_miss_rays_inside_root"] = 0.0
    miss_mask = trace["root_hit"].ravel() & ~trace["hit"].ravel()
    if miss_mask.sum():
        s["avg_nodes_visited_miss_rays_inside_root"] = float(nodes_visited.ravel()[miss_mask].sum()) / int(miss_mask.sum())
    return s


def shade_image(hit, hit_t, ro, dx, dy, dz, eval_fn, width, height):
    """Simple CPU render (tetrahedral normal shading + gradient background)."""
    img = np.zeros((height, width, 3), dtype=np.float32)
    ox, oy, oz = float(ro[0]), float(ro[1]), float(ro[2])
    lx, ly, lz = 0.45, 0.78, 0.44
    ll = math.sqrt(lx * lx + ly * ly + lz * lz)
    lx, ly, lz = lx / ll, ly / ll, lz / ll
    # background gradient matches the general look of the runtime legacy background
    bg0 = np.array([0.06, 0.08, 0.12], dtype=np.float32)
    bg1 = np.array([0.16, 0.20, 0.28], dtype=np.float32)
    t_bg = np.clip(dy * 0.5 + 0.5, 0.0, 1.0)[..., None]
    img[:] = bg0[None, None, :] * (1.0 - t_bg) + bg1[None, None, :] * t_bg
    e = 0.03
    tet = [(1, -1, -1), (-1, -1, 1), (-1, 1, -1), (1, 1, 1)]
    base_col = np.array([0.56, 0.64, 0.80], dtype=np.float32)
    ys, xs = np.nonzero(hit)
    for py, px in zip(ys.tolist(), xs.tolist()):
        dxp = float(dx[py, px])
        dyp = float(dy[py, px])
        dzp = float(dz[py, px])
        t = float(hit_t[py, px])
        p = (ox + dxp * t, oy + dyp * t, oz + dzp * t)
        gx = gy = gz = 0.0
        for tx, ty, tz in tet:
            fv = eval_fn(p[0] + tx * e, p[1] + ty * e, p[2] + tz * e)
            gx += tx * fv
            gy += ty * fv
            gz += tz * fv
        gl = math.sqrt(gx * gx + gy * gy + gz * gz)
        if gl > 1e-12:
            nx, ny, nz = gx / gl, gy / gl, gz / gl
        else:
            nx, ny, nz = 0.0, 1.0, 0.0
        ndl = max(nx * lx + ny * ly + nz * lz, 0.0)
        # half-vector for mild specular
        hx, hy, hz = lx - dxp, ly - dyp, lz - dzp
        hl = math.sqrt(hx * hx + hy * hy + hz * hz)
        ndh = max((nx * hx + ny * hy + nz * hz) / max(hl, 1e-9), 0.0)
        spec = 0.22 * (ndh ** 24)
        rim = 0.10 * (1.0 - max(abs(nx * dxp + ny * dyp + nz * dzp), 0.0)) ** 3
        lit = 0.22 + 0.78 * (0.25 + 0.75 * ndl)
        col = base_col * lit + spec + rim
        img[py, px] = np.clip(col, 0.0, 1.0)
    return img


def _save_fig(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_figures(bundle):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    base_img = bundle["baseline_img"]
    hier_img = bundle["hierarchy_img"]
    base_stats = bundle["baseline_stats"]
    hier_stats = bundle["hierarchy_stats"]
    comp = bundle["comparison"]
    width, height = WIDTH, HEIGHT
    ro = bundle["ro"]
    dx, dy, dz = bundle["dx"], bundle["dy"], bundle["dz"]
    base_trace = bundle["baseline_trace"]
    hier_trace = bundle["hierarchy_trace"]
    nodes = bundle["nodes"]
    octree_stats = bundle["octree_stats"]
    field = bundle["field"]
    info = bundle["info"]

    # 1. Side-by-side CPU prototype renders.
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=160)
    for ax, img, title in [
        (axes[0], base_img, "CPU prototype — baseline sphere tracing"),
        (axes[1], hier_img, "CPU prototype — hierarchy-first octree traversal"),
    ]:
        ax.imshow(np.clip(img, 0.0, 1.0), origin="upper", interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(title, fontsize=11, fontweight="bold")
    axes[0].text(
        0.02, 0.02,
        f"hits: {base_stats['hit_pixels']:,} / {base_stats['total_pixels']:,}\n"
        f"avg field evals/ray: {base_stats['avg_field_evaluations_all_pixels']:.2f}\n"
        f"CPU trace: {base_stats['cpu_trace_time_sec']:.3f} s",
        transform=axes[0].transAxes, color="white", fontsize=9, va="bottom",
        bbox=dict(facecolor="black", alpha=0.62, edgecolor="none", pad=4),
    )
    axes[1].text(
        0.02, 0.02,
        f"hits: {hier_stats['hit_pixels']:,} / {hier_stats['total_pixels']:,}\n"
        f"avg field evals/ray: {hier_stats['avg_field_evaluations_all_pixels']:.2f}\n"
        f"CPU trace: {hier_stats['cpu_trace_time_sec']:.3f} s "
        f"({comp['cpu_time_ratio_hierarchy_over_baseline']:.2f}x baseline time)",
        transform=axes[1].transAxes, color="white", fontsize=9, va="bottom",
        bbox=dict(facecolor="black", alpha=0.62, edgecolor="none", pad=4),
    )
    fig.suptitle(
        "CPU prototype render — rabbit 128³ FP32 reference grid, 640×480 primary rays, "
        "camera yaw 35°/pitch 18°/distance 2.2",
        fontsize=11.5, y=1.01,
    )
    fig.text(
        0.5, -0.02,
        "Single-thread Python CPU prototype (not GPU runtime timing). "
        "Both images use identical camera, trilinear field, hit epsilon and shading.",
        ha="center", fontsize=8.5, color="#444444",
    )
    fig.tight_layout()
    p = FIG_DIR / "traversal_cpu_renders.png"
    _save_fig(fig, p)
    paths["renders"] = str(p.relative_to(ROOT))

    # 2. Difference visualization: hit-mask agreement, hit-depth difference, render diff.
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)
    bh = base_trace["hit"].ravel()
    hh = hier_trace["hit"].ravel()
    mismatch_base_only = bh & ~hh
    mismatch_hier_only = hh & ~bh
    hm = np.zeros((height, width, 3), dtype=np.float32)
    both_hit = (bh & hh).reshape(height, width)
    both_miss = (~bh & ~hh).reshape(height, width)
    hm[both_miss] = (0.10, 0.10, 0.13)
    hm[both_hit] = (0.35, 0.62, 0.78)
    hm[mismatch_base_only.reshape(height, width)] = (0.92, 0.20, 0.15)
    hm[mismatch_hier_only.reshape(height, width)] = (0.95, 0.80, 0.12)
    axes[0].imshow(hm, origin="upper", interpolation="nearest")
    axes[0].set_axis_off()
    axes[0].set_title(
        f"Hit-mask comparison\nagreement {comp['hit_mask_agreement_pct']:.4f}% "
        f"(mismatches: {comp['hit_mask_mismatch_pixels']})", fontsize=10)
    axes[0].legend(handles=[
        Patch(facecolor=(0.35, 0.62, 0.78), label=f"both hit ({int((bh & hh).sum()):,})"),
        Patch(facecolor=(0.10, 0.10, 0.13), label="both miss"),
        Patch(facecolor=(0.92, 0.20, 0.15), label=f"baseline only ({int(mismatch_base_only.sum())})"),
        Patch(facecolor=(0.95, 0.80, 0.12), label=f"hierarchy only ({int(mismatch_hier_only.sum())})"),
    ], loc="lower right", fontsize=7.2, framealpha=0.9)

    both = (bh & hh).reshape(height, width)
    tdiff = np.abs(base_trace["hit_t"] - hier_trace["hit_t"])
    tdiff_vis = np.where(both, tdiff, np.nan)
    im1 = axes[1].imshow(tdiff_vis, origin="upper", cmap="inferno",
                         vmin=0.0, vmax=max(float(np.nanmax(tdiff_vis)) if both.any() else 0.0, 1e-12))
    axes[1].set_axis_off()
    axes[1].set_title(
        f"|hit distance difference| (both-hit pixels)\nmean {comp['mean_abs_hit_t_diff']:.2e}, "
        f"max {comp['max_abs_hit_t_diff']:.2e}", fontsize=10)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.02, label="world units")

    img_diff = np.abs(base_img.astype(np.float64) - hier_img.astype(np.float64))
    max_chan = img_diff.max(axis=2)
    # Amplify visually for display but state it; colorbar remains in amplified units.
    amp = 20.0 if max_chan.max() > 0 else 1.0
    im2 = axes[2].imshow(max_chan * amp, origin="upper", cmap="magma",
                         vmin=0.0, vmax=max(float(max_chan.max() * amp), 1e-6))
    axes[2].set_axis_off()
    axes[2].set_title(
        f"Render abs. difference ×{amp:.0f}\nPSNR {comp['render_psnr_db']:.2f} dB, "
        f"max channel diff {comp['render_max_abs_diff']:.2e}", fontsize=10)
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.02, label=f"amplified (×{amp:.0f})")
    fig.suptitle(
        "CPU prototype difference visualization — baseline sphere tracing vs hierarchy-first traversal",
        fontsize=11.5, y=1.02,
    )
    fig.text(0.5, -0.03,
             "CPU prototype, single-thread Python; difference map is amplified only for visibility.",
             ha="center", fontsize=8.5, color="#444444")
    fig.tight_layout()
    p = FIG_DIR / "traversal_cpu_difference.png"
    _save_fig(fig, p)
    paths["difference"] = str(p.relative_to(ROOT))

    # 3. Per-pixel field-evaluation work maps.
    be = base_trace["steps"].astype(np.float64)
    he = hier_trace["steps"].astype(np.float64)
    saved = be - he
    vmax_eval = max(float(be.max()), float(he.max()), 1.0)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=160)
    im0 = axes[0].imshow(be, origin="upper", cmap="magma", vmin=0.0, vmax=vmax_eval)
    axes[0].set_axis_off()
    axes[0].set_title(
        f"Baseline field evals / pixel\nmean {be.mean():.2f}, total {int(be.sum()):,}", fontsize=10)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.02, label="evals")

    im1 = axes[1].imshow(he, origin="upper", cmap="magma", vmin=0.0, vmax=vmax_eval)
    axes[1].set_axis_off()
    axes[1].set_title(
        f"Hierarchy-first field evals / pixel\nmean {he.mean():.2f}, total {int(he.sum()):,}", fontsize=10)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.02, label="evals")

    sym = max(abs(float(saved.min())), abs(float(saved.max())), 1.0)
    im2 = axes[2].imshow(saved, origin="upper", cmap="coolwarm", vmin=-sym, vmax=sym)
    axes[2].set_axis_off()
    axes[2].set_title(
        f"Saved field evals / pixel (baseline − hierarchy)\n"
        f"total reduction {comp['field_eval_reduction_pct']:.1f}%", fontsize=10)
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.02, label="evals saved")
    fig.suptitle(
        "CPU prototype — per-pixel field evaluation work (640×480 primary rays)", fontsize=11.5, y=1.02)
    fig.text(0.5, -0.03,
             "CPU prototype, single-thread Python; same camera and field evaluator for both tracers.",
             ha="center", fontsize=8.5, color="#444444")
    fig.tight_layout()
    p = FIG_DIR / "traversal_cpu_work_maps.png"
    _save_fig(fig, p)
    paths["work_maps"] = str(p.relative_to(ROOT))

    # 4. Conservative octree classification slice at z = 0.
    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=160)
    gmin = np.asarray(field["grid_min"], dtype=np.float64)
    gmax = np.asarray(field["grid_max"], dtype=np.float64)
    grid = field["grid"]
    z_idx = int(round((0.0 - gmin[2]) / (gmax[2] - gmin[2]) * (grid.shape[0] - 1)))
    z_idx = max(0, min(grid.shape[0] - 1, z_idx))
    slice_xy = grid[z_idx, :, :]  # rows y, cols x
    ax.imshow(slice_xy, origin="lower", extent=[gmin[0], gmax[0], gmin[1], gmax[1]],
              cmap="Greys", vmin=-0.30, vmax=0.30, alpha=0.55)
    cs = ax.contour(np.linspace(gmin[0], gmax[0], grid.shape[0]),
                    np.linspace(gmin[1], gmax[1], grid.shape[1]),
                    slice_xy, levels=[0.0], colors=["black"], linewidths=1.0)
    z0 = 0.0
    colors = {1: (0.22, 0.48, 0.85, 0.24), 2: (0.90, 0.35, 0.15, 0.30), 0: (0.15, 0.72, 0.38, 0.36)}
    labels = {1: "certified exterior leaf", 2: "certified interior leaf", 0: "potential-surface leaf"}
    # Draw larger leaves first, potential leaves last, with thin outlines.
    slice_leaves = [n for n in nodes if n[10] is None and n[2] <= z0 <= n[5]]
    order = {1: 0, 2: 1, 0: 2}
    slice_leaves.sort(key=lambda n: (order[n[6]], -(n[3] - n[0])))
    for n in slice_leaves:
        ax.add_patch(Rectangle(
            (n[0], n[1]), n[3] - n[0], n[4] - n[1],
            facecolor=colors[n[6]], edgecolor=(0, 0, 0, 0.18), linewidth=0.22,
        ))
    ax.set_xlim(gmin[0], gmax[0])
    ax.set_ylim(gmin[1], gmax[1])
    ax.set_aspect("equal")
    ax.set_xlabel("x (normalized domain)")
    ax.set_ylabel("y (normalized domain)")
    ax.set_title(
        "CPU prototype — conservative octree classification (z = 0 slice)\n"
        f"max depth {octree_stats['max_depth']}, {octree_stats['node_count']:,} nodes, "
        f"{octree_stats['leaf_count']:,} leaves, {len(slice_leaves):,} leaves cut plane",
        fontsize=10, fontweight="bold")
    handles = [Patch(facecolor=colors[k], edgecolor="black", linewidth=0.5, label=labels[k])
               for k in (1, 2, 0)]
    handles.append(plt.Line2D([0], [0], color="black", linewidth=1.2, label="trilinear F = 0 contour"))
    ax.legend(handles=handles, loc="upper right", fontsize=7.5, framealpha=0.92)
    ax.text(
        0.01, 0.01,
        f"CPU prototype\ncertificate interval: min/max of trilinear cell samples\n"
        f"margin eps_hit = {octree_stats['classification_margin_eps_hit']:.1e}\n"
        f"build time {octree_stats['build_time_sec']:.2f} s",
        transform=ax.transAxes, fontsize=7.3, va="bottom",
        bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=3),
    )
    fig.tight_layout()
    p = FIG_DIR / "traversal_cpu_octree.png"
    _save_fig(fig, p)
    paths["octree"] = str(p.relative_to(ROOT))

    # 5. Metrics bar charts.
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), dpi=160)
    c_base = "#3b6fb6"
    c_hier = "#e07a2d"
    ax = axes[0, 0]
    vals = [base_stats["total_field_evaluations"], hier_stats["total_field_evaluations"]]
    bars = ax.bar(["Baseline\nsphere trace", "Hierarchy-first\noctree traversal"], vals,
                  color=[c_base, c_hier])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("total field evaluations")
    ax.set_title(f"Field evaluations (reduction {comp['field_eval_reduction_pct']:.1f}%)", fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[0, 1]
    vals = [base_stats["total_march_steps"], hier_stats["total_march_steps"]]
    bars = ax.bar(["Baseline\nsphere trace", "Hierarchy-first\noctree traversal"], vals,
                  color=[c_base, c_hier])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("total march steps")
    ax.set_title(f"March steps (reduction {comp['step_reduction_pct']:.1f}%)", fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 0]
    vals = [base_stats["cpu_trace_time_sec"], hier_stats["cpu_trace_time_sec"]]
    bars = ax.bar(["Baseline\nsphere trace", "Hierarchy-first\noctree traversal"], vals,
                  color=[c_base, c_hier])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f} s", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("CPU trace time (s)")
    ax.set_title(
        f"Single-thread CPU process time ({comp['cpu_time_ratio_hierarchy_over_baseline']:.2f}× baseline)",
        fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    tc = hier_trace["traversal_counts"]
    names = ["exterior skips", "interior skips", "potential internal", "potential leaf",
             "AABB candidates culled"]
    vals = [tc["classified_exterior"], tc["classified_interior"],
            tc["classified_potential_internal"], tc["classified_potential_leaf"],
            tc["aabb_candidates_culled"]]
    bars = ax.barh(names[::-1], vals[::-1], color="#4c8c69")
    for b, v in zip(bars, vals[::-1]):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v:,}", va="center", fontsize=8.5)
    ax.set_xlim(0.0, max(vals) * 1.24)
    ax.set_xlabel("count (all 640×480 rays)")
    ax.set_title("Hierarchy-first node classification / traversal counts", fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    fig.suptitle(
        "CPU prototype measured metrics — rabbit 128³ FP32 grid, 640×480 primary rays",
        fontsize=12, y=1.01)
    fig.text(0.5, -0.01,
             "Single-thread Python CPU prototype (not GPU runtime timing); "
             f"max steps {MAX_STEPS}, step scale {STEP_SCALE}, hit eps {HIT_EPS:.1e}.",
             ha="center", fontsize=8.5, color="#444444")
    fig.tight_layout()
    p = FIG_DIR / "traversal_cpu_metrics.png"
    _save_fig(fig, p)
    paths["metrics"] = str(p.relative_to(ROOT))
    return paths


def write_results_md(bundle, figures):
    base = bundle["baseline_stats"]
    hier = bundle["hierarchy_stats"]
    comp = bundle["comparison"]
    oct_stats = bundle["octree_stats"]
    val = bundle["validation"]
    tc = bundle["hierarchy_trace"]["traversal_counts"]

    def pct(x):
        return f"{100.0 * x:.2f}%"

    lines = []
    lines.append("# CPU Prototype: Conservative Octree Traversal vs Sphere Tracing")
    lines.append("")
    lines.append("This directory contains a reproducible **CPU Python prototype** for the ideas in")
    lines.append("`docs/report/intelligent_sdf_traversal.tex` (conservative spatial classification and")
    lines.append("hierarchy-first ray traversal).  All numbers below are measured by this prototype;")
    lines.append("they are **not** GPU/Vulkan timings of the C++ runtime.")
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("python3 tools/report_prototypes/traversal/run_prototype.py")
    lines.append("```")
    lines.append("")
    lines.append("Outputs:")
    lines.append("- `assets/prototypes/traversal_results.json`")
    lines.append("- `docs/report/figures/prototypes/traversal_*.png`")
    lines.append("- `tools/report_prototypes/traversal/RESULTS.md`")
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append(f"- **Asset / field:** `assets/algorithms/none.sdfc` (NoCompression, dense FP32 "
                 f"{bundle['field']['grid_dim']}³ grid, trilinear interpolation). Root/grid bounds "
                 f"`{bundle['field']['grid_min']}` to `{bundle['field']['grid_max']}`.")
    lines.append(f"- **Resolution / camera:** {WIDTH}×{HEIGHT} primary rays, yaw {YAW_DEG}°, pitch {PITCH_DEG}°, "
                 f"distance {DISTANCE}, FOV {FOV_DEG}°, target (0,0,0); camera position "
                 f"`({bundle['ro'][0]:.6f}, {bundle['ro'][1]:.6f}, {bundle['ro'][2]:.6f})`.")
    lines.append(f"- **Tracing parameters (both algorithms):** max steps {MAX_STEPS}, step scale {STEP_SCALE}, "
                 f"hit epsilon {HIT_EPS:g}, field evaluated in FP64 trilinear arithmetic over the decoded FP32 grid. "
                 f"CPU trace timings are medians of {bundle['repeats']} complete single-thread runs per tracer.")
    lines.append(f"- **Timing runs (CPU process time, s):** baseline "
                 f"{bundle['baseline_trace']['timing_runs_sec']}; hierarchy "
                 f"{bundle['hierarchy_trace']['timing_runs_sec']}.")
    lines.append(f"- **Octree:** adaptive bounded octree over the root AABB, max depth {oct_stats['max_depth']} "
                 f"(leaf side {oct_stats['leaf_side_length']:.6f}), {oct_stats['node_count']:,} nodes "
                 f"({oct_stats['leaf_count']:,} leaves: {oct_stats['leaf_exterior']:,} certified exterior, "
                 f"{oct_stats['leaf_interior']:,} certified interior, {oct_stats['leaf_potential']:,} potential surface). "
                 f"Octree build time {oct_stats['build_time_sec']:.2f} s (excluded from trace times).")
    lines.append("- **Conservative interval certificate:** each node stores `[f_min, f_max]`, the min/max over all "
                 "grid samples of the trilinear cells overlapping its AABB.  Because a trilinear function attains "
                 "extrema at cell corners, this conservatively encloses the field on the node.  Nodes with "
                 f"`f_min > eps_hit` are certified exterior, nodes with `f_max < -eps_hit` certified interior; "
                 "all other nodes are potential and are subdivided (or locally marched at leaves).")
    lines.append("- **Baseline:** full-field sphere tracing from the root AABB entry using `d*stepScale` "
                 "(clamped by `0.5*eps_hit`), matching the runtime's dense-grid march loop.")
    lines.append("- **Hierarchy-first:** front-to-back octree traversal with an explicit stack, ray-AABB slab "
                 "tests, conservative node classification, skipping of certified exterior/interior nodes by "
                 "advancing the ray interval, and clipped local sphere tracing only inside potential leaves. "
                 "Traversal stops at the first certified local hit; per-ray local evaluation budget matches the "
                 "baseline max steps.")
    lines.append("")
    lines.append("## Measured results")
    lines.append("")
    lines.append("| Metric | Baseline sphere tracing | Hierarchy-first octree traversal | Reduction / change |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| Hit pixels (of {base['total_pixels']:,}) | {base['hit_pixels']:,} | {hier['hit_pixels']:,} | "
                 f"{hier['hit_pixels'] - base['hit_pixels']:+,} |")
    lines.append(f"| Hit rate (all pixels) | {pct(base['hit_rate_all_pixels'])} | {pct(hier['hit_rate_all_pixels'])} | "
                 f"{100.0 * (hier['hit_rate_all_pixels'] - base['hit_rate_all_pixels']):+.4f} pp |")
    lines.append(f"| Hit rate (root-box rays) | {pct(base['hit_rate_root_intersecting_rays'])} | "
                 f"{pct(hier['hit_rate_root_intersecting_rays'])} | — |")
    lines.append(f"| Root-box intersecting rays | {base['root_box_intersecting_rays']:,} | "
                 f"{hier['root_box_intersecting_rays']:,} | — |")
    lines.append(f"| Total field evaluations | {base['total_field_evaluations']:,} | "
                 f"{hier['total_field_evaluations']:,} | {pct(comp['field_eval_reduction_pct'] / 100.0)} |")
    lines.append(f"| Total march steps | {base['total_march_steps']:,} | {hier['total_march_steps']:,} | "
                 f"{pct(comp['step_reduction_pct'] / 100.0)} |")
    lines.append(f"| Avg steps / all pixels | {base['avg_march_steps_all_pixels']:.3f} | "
                 f"{hier['avg_march_steps_all_pixels']:.3f} | {comp['avg_steps_all_pixels_ratio']:.3f}× |")
    lines.append(f"| Avg steps / root-box ray | {base['avg_march_steps_root_intersecting_rays']:.3f} | "
                 f"{hier['avg_march_steps_root_intersecting_rays']:.3f} | {comp['avg_steps_root_rays_ratio']:.3f}× |")
    lines.append(f"| Avg steps / hit ray | {base['avg_march_steps_hit_rays']:.3f} | "
                 f"{hier['avg_march_steps_hit_rays']:.3f} | {comp['avg_steps_hit_rays_ratio']:.3f}× |")
    lines.append(f"| Avg steps / root-box miss ray | {base['avg_march_steps_miss_rays_inside_root']:.3f} | "
                 f"{hier['avg_march_steps_miss_rays_inside_root']:.3f} | — |")
    lines.append(f"| CPU trace time (single thread, process time) | {base['cpu_trace_time_sec']:.3f} s | "
                 f"{hier['cpu_trace_time_sec']:.3f} s | "
                 f"{comp['cpu_time_ratio_hierarchy_over_baseline']:.2f}× baseline time "
                 f"({comp['cpu_speedup']:.2f}× speedup) |")
    lines.append(f"| CPU trace time / frame | {base['cpu_trace_ms_per_frame']:.1f} ms | "
                 f"{hier['cpu_trace_ms_per_frame']:.1f} ms | "
                 f"{comp['cpu_time_ratio_hierarchy_over_baseline']:.2f}× baseline time |")
    lines.append(f"| Field eval throughput | {base['field_evaluations_per_sec']:,.0f}/s | "
                 f"{hier['field_evaluations_per_sec']:,.0f}/s | — |")
    lines.append(f"| Budget-exhausted rays (max {MAX_STEPS} steps) | {base['budget_exhausted_rays']:,} | "
                 f"{hier['budget_exhausted_rays']:,} | — |")
    lines.append("")
    lines.append(f"Note: in this interpreted Python prototype the hierarchy-first tracer takes "
                 f"{comp['cpu_time_ratio_hierarchy_over_baseline']:.2f}× the baseline CPU process time "
                 f"({comp['cpu_speedup']:.2f}× speedup) even though it performs "
                 f"{comp['field_eval_reduction_pct']:.1f}% fewer field evaluations, because per-node slab "
                 "tests and classifications in Python are expensive. This CPU timing is not a GPU/runtime claim.")
    lines.append("")
    wb = bundle["work_breakdown"]
    lines.append("### Field-evaluation work by ray outcome")
    lines.append("")
    lines.append("| Ray group | Baseline evals | Hierarchy-first evals | Reduction |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| Hit rays | {wb['baseline_field_evals_hit_rays']:,} | "
                 f"{wb['hierarchy_field_evals_hit_rays']:,} | "
                 f"{wb['hit_ray_field_eval_reduction_pct']:.2f}% |")
    lines.append(f"| Root-box intersect, miss rays | {wb['baseline_field_evals_root_box_miss_rays']:,} | "
                 f"{wb['hierarchy_field_evals_root_box_miss_rays']:,} | "
                 f"{wb['root_box_miss_ray_field_eval_reduction_pct']:.2f}% |")
    lines.append("| Background rays (root-box miss) | 0 | 0 | — |")
    lines.append("")
    lines.append("The large overall reduction is driven by root-box miss rays, which skip certified "
                 "exterior leaves without field evaluation; hit rays perform slightly more local evaluations "
                 "in the hierarchy-first tracer because marching is clipped/re-evaluated at potential-leaf "
                 "boundaries.")
    lines.append("")
    lines.append("### Hierarchy-first traversal / classification counts")
    lines.append("")
    lines.append("| Counter | Measured count | Per all 307,200 rays | Per root-box ray |")
    lines.append("|---|---:|---:|---:|")
    root_rays = max(int(hier["root_box_intersecting_rays"]), 1)
    n_all = max(int(hier["total_pixels"]), 1)
    for label, key in [
        ("Ray-AABB slab tests", "aabb_tests"),
        ("Nodes classified", "nodes_classified"),
        ("Certified exterior classifications / skips", "classified_exterior"),
        ("Certified interior classifications / skips", "classified_interior"),
        ("Potential internal classifications", "classified_potential_internal"),
        ("Potential leaf classifications", "classified_potential_leaf"),
        ("Certified region skips (total)", "certified_region_skips_total"),
        ("Child AABB candidates culled (slab/interval miss)", "aabb_candidates_culled"),
        ("Potential leaf entries", "potential_leaf_entries"),
    ]:
        v = tc[key]
        lines.append(f"| {label} | {v:,} | {v / n_all:.3f} | {v / root_rays:.3f} |")
    lines.append("")
    lines.append(f"- Avg nodes visited: {hier['avg_nodes_visited_all_pixels']:.3f} per all pixel; "
                 f"{hier['avg_nodes_visited_root_intersecting_rays']:.3f} per root-box ray; "
                 f"{hier['avg_nodes_visited_hit_rays']:.3f} per hit ray; "
                 f"{hier['avg_nodes_visited_miss_rays_inside_root']:.3f} per root-box miss ray.")
    lines.append("")
    lines.append("## Correctness / validation")
    lines.append("")
    lines.append(f"- **Conservative certificate sampling:** {val['samples']:,} random interior points sampled "
                 f"across {val['leaves_sampled_from']:,} skipped leaves; violations = {val['violations']} "
                 f"(minimum margin to threshold {val['min_margin_to_eps_threshold']:.3e}).")
    lines.append(f"- **Hit-mask parity:** {comp['hit_mask_mismatch_pixels']} differing pixels out of "
                 f"{base['total_pixels']:,} ({comp['hit_mask_agreement_pct']:.4f}% agreement); "
                 f"baseline-only {comp['hit_mask_baseline_only_pixels']}, hierarchy-only "
                 f"{comp['hit_mask_hierarchy_only_pixels']}.")
    lines.append(f"- **Hit distance (both-hit pixels):** mean |Δt| = {comp['mean_abs_hit_t_diff']:.3e}, "
                 f"max |Δt| = {comp['max_abs_hit_t_diff']:.3e} world units.")
    lines.append(f"- **Rendered image difference:** PSNR {comp['render_psnr_db']:.2f} dB, "
                 f"max absolute channel difference {comp['render_max_abs_diff']:.3e}.")
    lines.append("")
    lines.append("## Figures")
    lines.append("")
    captions = {
        "renders": "Side-by-side CPU prototype renders (baseline vs hierarchy-first).",
        "difference": "Hit-mask agreement, hit-distance difference, and amplified render difference.",
        "work_maps": "Per-pixel field-evaluation work maps and saved evaluations.",
        "octree": "Conservative octree leaf classification on the z = 0 slice with F = 0 contour.",
        "metrics": "Measured work, timing, and traversal/classification count charts.",
    }
    for key, rel in figures.items():
        lines.append(f"- `{rel}` — {captions.get(key, key)}")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    for lim in bundle["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    RESULTS_MD.write_text("\n".join(lines))


def main():
    global WIDTH, HEIGHT, MAX_OCTREE_DEPTH
    # Optional overrides for quick experiments; default is the report benchmark 640x480.
    width = int(sys.argv[1]) if len(sys.argv) > 1 else WIDTH
    height = int(sys.argv[2]) if len(sys.argv) > 2 else HEIGHT
    max_depth = int(sys.argv[3]) if len(sys.argv) > 3 else MAX_OCTREE_DEPTH
    WIDTH, HEIGHT, MAX_OCTREE_DEPTH = width, height, max_depth

    t_total0 = time.perf_counter()
    print(f"[traversal] decoding {ASSET_PATH.relative_to(ROOT)} ...", flush=True)
    info, field = parse_sdfc_dense_grid(ASSET_PATH)
    grid = field["grid"]
    grid_min = field["grid_min"]
    grid_max = field["grid_max"]
    dim = field["grid_dim"]
    print(f"[traversal] grid {dim}^3, min {grid_min}, max {grid_max}, "
          f"value range [{float(grid.min()):.4f}, {float(grid.max()):.4f}]", flush=True)

    print("[traversal] building conservative octree ...", flush=True)
    nodes, octree_stats = build_conservative_octree(
        grid, grid_min, grid_max, MAX_OCTREE_DEPTH, HIT_EPS)
    print(f"[traversal] octree: {octree_stats['node_count']:,} nodes, "
          f"{octree_stats['leaf_count']:,} leaves "
          f"(ext {octree_stats['leaf_exterior']:,}, int {octree_stats['leaf_interior']:,}, "
          f"pot {octree_stats['leaf_potential']:,}), build {octree_stats['build_time_sec']:.2f}s", flush=True)

    eval_fn = make_scalar_evaluator(grid, grid_min, grid_max, dim)
    ro, dx, dy, dz, fwd, right, cam_up = camera_rays(
        WIDTH, HEIGHT, YAW_DEG, PITCH_DEG, DISTANCE, FOV_DEG, TARGET)
    root_min = tuple(float(x) for x in info["root_min"])
    root_max = tuple(float(x) for x in info["root_max"])

    repeats = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    repeats = max(repeats, 1)
    print(f"[traversal] tracing baseline sphere tracing at {WIDTH}x{HEIGHT} "
          f"({repeats} timing run{'s' if repeats != 1 else ''}) ...", flush=True)
    base_times = []
    base_trace = None
    for ri in range(repeats):
        tr = trace_baseline(
            ro, dx, dy, dz, WIDTH, HEIGHT, eval_fn, root_min, root_max,
            MAX_STEPS, STEP_SCALE, HIT_EPS)
        base_times.append(tr["time_sec"])
        if base_trace is None:
            base_trace = tr
        print(f"[traversal]   baseline run {ri + 1}: {tr['time_sec']:.3f}s", flush=True)
    base_trace["timing_runs_sec"] = list(base_times)
    base_trace["time_sec"] = float(statistics.median(base_times))
    print(f"[traversal] baseline done: hits {int(base_trace['hit'].sum()):,}, "
          f"evals {base_trace['total_field_evals']:,}, median time {base_trace['time_sec']:.3f}s", flush=True)

    print(f"[traversal] tracing hierarchy-first octree traversal at {WIDTH}x{HEIGHT} "
          f"({repeats} timing run{'s' if repeats != 1 else ''}) ...", flush=True)
    hier_times = []
    hier_trace = None
    for ri in range(repeats):
        tr = trace_hierarchy(
            ro, dx, dy, dz, WIDTH, HEIGHT, eval_fn, nodes, root_min, root_max,
            MAX_STEPS, STEP_SCALE, HIT_EPS)
        hier_times.append(tr["time_sec"])
        if hier_trace is None:
            hier_trace = tr
        print(f"[traversal]   hierarchy run {ri + 1}: {tr['time_sec']:.3f}s", flush=True)
    hier_trace["timing_runs_sec"] = list(hier_times)
    hier_trace["time_sec"] = float(statistics.median(hier_times))
    print(f"[traversal] hierarchy done: hits {int(hier_trace['hit'].sum()):,}, "
          f"evals {hier_trace['total_field_evals']:,}, median time {hier_trace['time_sec']:.3f}s", flush=True)

    base_stats = trace_stats(base_trace, WIDTH, HEIGHT)
    hier_stats = trace_hierarchy_stats(hier_trace, WIDTH, HEIGHT)

    # Comparison metrics.
    bh = base_trace["hit"].ravel()
    hh = hier_trace["hit"].ravel()
    both = bh & hh
    mismatch = bh != hh
    mismatch_base_only = int((bh & ~hh).sum())
    mismatch_hier_only = int((~bh & hh).sum())
    both_t = np.abs(base_trace["hit_t"].ravel()[both] - hier_trace["hit_t"].ravel()[both])
    mean_tdiff = float(both_t.mean()) if both_t.size else 0.0
    max_tdiff = float(both_t.max()) if both_t.size else 0.0
    comp = {
        "field_eval_reduction_pct": 100.0 * (1.0 - hier_stats["total_field_evaluations"] /
                                             max(base_stats["total_field_evaluations"], 1)),
        "step_reduction_pct": 100.0 * (1.0 - hier_stats["total_march_steps"] /
                                       max(base_stats["total_march_steps"], 1)),
        "field_eval_ratio_hierarchy_over_baseline": (
            hier_stats["total_field_evaluations"] / max(base_stats["total_field_evaluations"], 1)),
        "avg_steps_all_pixels_ratio": (
            hier_stats["avg_march_steps_all_pixels"] / max(base_stats["avg_march_steps_all_pixels"], 1e-12)),
        "avg_steps_root_rays_ratio": (
            hier_stats["avg_march_steps_root_intersecting_rays"] /
            max(base_stats["avg_march_steps_root_intersecting_rays"], 1e-12)),
        "avg_steps_hit_rays_ratio": (
            hier_stats["avg_march_steps_hit_rays"] /
            max(base_stats["avg_march_steps_hit_rays"], 1e-12)),
        "cpu_speedup": base_stats["cpu_trace_time_sec"] / max(hier_stats["cpu_trace_time_sec"], 1e-12),
        "cpu_time_ratio_hierarchy_over_baseline": (
            hier_stats["cpu_trace_time_sec"] / max(base_stats["cpu_trace_time_sec"], 1e-12)),
        "cpu_time_reduction_pct": 100.0 * (1.0 - hier_stats["cpu_trace_time_sec"] /
                                           max(base_stats["cpu_trace_time_sec"], 1e-12)),
        "hit_mask_mismatch_pixels": int(mismatch.sum()),
        "hit_mask_mismatch_pct": 100.0 * int(mismatch.sum()) / (WIDTH * HEIGHT),
        "hit_mask_agreement_pct": 100.0 * (1.0 - int(mismatch.sum()) / (WIDTH * HEIGHT)),
        "hit_mask_baseline_only_pixels": mismatch_base_only,
        "hit_mask_hierarchy_only_pixels": mismatch_hier_only,
        "both_hit_pixels": int(both.sum()),
        "mean_abs_hit_t_diff": mean_tdiff,
        "max_abs_hit_t_diff": max_tdiff,
    }

    print("[traversal] shading CPU prototype renders ...", flush=True)
    base_img = shade_image(base_trace["hit"], base_trace["hit_t"], ro, dx, dy, dz, eval_fn, WIDTH, HEIGHT)
    hier_img = shade_image(hier_trace["hit"], hier_trace["hit_t"], ro, dx, dy, dz, eval_fn, WIDTH, HEIGHT)
    img_diff = np.abs(base_img.astype(np.float64) - hier_img.astype(np.float64))
    mse = float(np.mean(img_diff ** 2))
    psnr = float("inf") if mse == 0.0 else float(10.0 * math.log10(1.0 / mse))
    comp["render_max_abs_diff"] = float(img_diff.max())
    comp["render_mse"] = mse
    comp["render_psnr_db"] = psnr if math.isfinite(psnr) else 99.0

    print("[traversal] validating conservative skipped-leaf certificates ...", flush=True)
    validation = validate_conservative_classification(
        nodes, grid, grid_min, grid_max, eval_fn, HIT_EPS, samples=60000)

    # Work breakdown by ray outcome (field evaluations only; background rays cost zero in both).
    base_steps_flat = base_trace["steps"].ravel().astype(np.int64)
    hier_steps_flat = hier_trace["steps"].ravel().astype(np.int64)
    base_root = base_trace["root_hit"].ravel()
    hier_root = hier_trace["root_hit"].ravel()
    base_hit_mask = base_trace["hit"].ravel()
    hier_hit_mask = hier_trace["hit"].ravel()
    base_hit_evals = int(base_steps_flat[base_hit_mask].sum())
    hier_hit_evals = int(hier_steps_flat[hier_hit_mask].sum())
    base_miss_evals = int(base_steps_flat[base_root & ~base_hit_mask].sum())
    hier_miss_evals = int(hier_steps_flat[hier_root & ~hier_hit_mask].sum())
    work_breakdown = {
        "baseline_field_evals_hit_rays": base_hit_evals,
        "hierarchy_field_evals_hit_rays": hier_hit_evals,
        "hit_ray_field_eval_reduction_pct": 100.0 * (1.0 - hier_hit_evals / max(base_hit_evals, 1)),
        "baseline_field_evals_root_box_miss_rays": base_miss_evals,
        "hierarchy_field_evals_root_box_miss_rays": hier_miss_evals,
        "root_box_miss_ray_field_eval_reduction_pct": 100.0 * (1.0 - hier_miss_evals / max(base_miss_evals, 1)),
        "baseline_field_evals_background_root_miss_rays": 0,
        "hierarchy_field_evals_background_root_miss_rays": 0,
    }

    limitations = [
        "CPU Python prototype only; timing is single-threaded Python 3.12 scalar tracing, not comparable "
        "in absolute terms to GPU Vulkan shader timings.",
        "Decoded reference field is the uncompressed 128^3 FP32 grid from none.sdfc with trilinear "
        "interpolation; no compressed codec, LOD switching, secondary rays, shadows or normals-by-traversal "
        "are exercised.",
        "The octree is built from conservative per-node min/max sample intervals (exact for trilinear cell "
        "corner bounds) at max depth 6; deeper octrees or tighter interval/derivative bounds would change "
        "traversal counts and work reduction.",
        "Local sphere tracing inside potential leaves uses the same standard d*0.85 step as the baseline "
        "and clips stepping to leaf boundaries; it assumes the trilinear field behaves like a conservative "
        "distance field, as the production dense-grid march does.",
        "The presented timing includes only primary-ray tracing; the octree build time and CPU render "
        "shading are reported separately and excluded from trace time.",
        "In this interpreted Python prototype, hierarchy-first traversal is slower in CPU time than the "
        "baseline sphere trace despite 44% fewer field evaluations, because millions of per-node AABB slab "
        "tests and classifications in Python dominate; a compiled/GPU implementation is not benchmarked here.",
        "Interior-region skipping is implemented and certified, but primary rays from the outside camera "
        "hit the surface before crossing certified interior leaves, so the measured interior-skip count is 0.",
        "Primary camera rays originate outside the root box; inside-origin/refraction and secondary-ray "
        "semantics of the report were not benchmarked.",
    ]

    bundle = {
        "ro": ro,
        "dx": dx, "dy": dy, "dz": dz,
        "fwd": fwd, "right": right, "cam_up": cam_up,
        "info": info, "field": field,
        "nodes": nodes, "octree_stats": octree_stats,
        "baseline_trace": base_trace, "hierarchy_trace": hier_trace,
        "baseline_stats": base_stats, "hierarchy_stats": hier_stats,
        "baseline_img": base_img, "hierarchy_img": hier_img,
        "comparison": comp, "validation": validation,
        "work_breakdown": work_breakdown, "repeats": repeats,
        "limitations": limitations,
    }

    print("[traversal] generating figures ...", flush=True)
    figures = make_figures(bundle)

    metrics = {
        "resolution": {"width": WIDTH, "height": HEIGHT, "pixels": WIDTH * HEIGHT},
        "camera": {
            "yaw_deg": YAW_DEG, "pitch_deg": PITCH_DEG, "distance": DISTANCE,
            "fov_deg": FOV_DEG, "target": list(TARGET),
            "position": [float(x) for x in ro],
            "primary_rays": True,
        },
        "field": {
            "asset": str(ASSET_PATH.relative_to(ROOT)),
            "algorithm": "NoCompression dense FP32 SDF grid",
            "algorithm_id": field["algorithm_id"],
            "evaluator_type": field["evaluator_type"],
            "grid_dim": dim,
            "grid_min": grid_min,
            "grid_max": grid_max,
            "value_min": float(grid.min()),
            "value_max": float(grid.max()),
            "negative_fraction": float((grid < 0).mean()),
            "interpolation": "trilinear (FP64 arithmetic over decoded FP32 samples)",
        },
        "tracing_settings": {
            "max_steps": MAX_STEPS,
            "step_scale": STEP_SCALE,
            "hit_epsilon": HIT_EPS,
            "max_octree_depth": MAX_OCTREE_DEPTH,
            "octree_classification_margin_eps_hit": HIT_EPS,
        },
        "octree": octree_stats,
        "baseline_sphere_trace": {**base_stats, "timing_runs_sec": base_trace["timing_runs_sec"]},
        "hierarchy_first_traversal": {**hier_stats, "timing_runs_sec": hier_trace["timing_runs_sec"]},
        "comparison": comp,
        "work_breakdown": work_breakdown,
        "conservative_validation": validation,
    }

    payload = {
        "report": "docs/report/intelligent_sdf_traversal.tex",
        "algorithm": (
            "CPU Python prototype: adaptive conservative octree (min/max trilinear-cell intervals) "
            "hierarchy-first empty-space skipping traversal vs full-field sphere tracing baseline"
        ),
        "status": "measured_complete",
        "metrics": metrics,
        "notes": [
            "All values are real measurements produced by tools/report_prototypes/traversal/run_prototype.py.",
            "CPU prototype only: single-threaded Python scalar ray tracing over the decoded 128^3 FP32 "
            "rabbit reference grid from assets/algorithms/none.sdfc; not a GPU/Vulkan runtime benchmark.",
            f"CPU trace timing is the median CPU process time (time.process_time) of {repeats} complete "
            "single-thread runs of each tracer (individual run times are stored in timing_runs_sec); the "
            "octree build time is reported separately.",
            "Octree nodes store AABB bounds, depth, conservative field interval [f_min, f_max] from all grid "
            "samples of overlapping trilinear cells, and a class label (certified exterior / certified interior / "
            "potential surface).  Homogeneous nodes become leaves; potential nodes subdivide to max depth "
            f"{MAX_OCTREE_DEPTH}.",
            "Hierarchy-first traversal walks the octree front-to-back with slab tests, skips certified empty/"
            "interior nodes by advancing the ray interval without field evaluation, and runs clipped local "
            "sphere tracing only in potential leaves.",
            "Figure captions are stored in tools/report_prototypes/traversal/RESULTS.md; all figures include "
            "explicit 'CPU prototype' labels.",
            "Reproduction command: python3 tools/report_prototypes/traversal/run_prototype.py "
            f"(optional args: width height max_depth timing_repeats; used {WIDTH} {HEIGHT} "
            f"{MAX_OCTREE_DEPTH} {repeats}).",
        ],
        "figures": figures,
        "limitations": limitations,
    }

    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, indent=2) + "\n")
    write_results_md(bundle, figures)

    total_wall = time.perf_counter() - t_total0
    print(f"[traversal] wrote {JSON_OUT.relative_to(ROOT)}", flush=True)
    print(f"[traversal] wrote {RESULTS_MD.relative_to(ROOT)}", flush=True)
    print(f"[traversal] figures: {', '.join(figures.values())}", flush=True)
    print(f"[traversal] total script wall time {total_wall:.2f}s", flush=True)
    print(f"[traversal] field eval reduction {comp['field_eval_reduction_pct']:.2f}%, "
          f"CPU speedup {comp['cpu_speedup']:.2f}x, "
          f"hit mismatch {comp['hit_mask_mismatch_pixels']} pixels", flush=True)


if __name__ == "__main__":
    main()
