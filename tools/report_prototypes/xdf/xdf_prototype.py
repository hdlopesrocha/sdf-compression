#!/usr/bin/env python3
"""Offline/CPU XDF (Execution-Aware Predictive Cell Hierarchy) prototype.

Reproducible standalone study prototype for docs/EXECUTION_AWARE_COMPRESSION.md.
It reads the dense rabbit reference grid embedded in assets/algorithms/none.sdfc,
builds a sparse parent-predictive quadratic cell hierarchy, measures state-carrying
traversal vs ancestor re-evaluation, calibrates an execution-cost model from
measured CPU timings, parses existing adaptive/self-optimizing hand-cost payloads,
and writes figures + assets/prototypes/xdf_results.json.

ALL timings produced here are CPU/offline Python/NumPy prototype timings, NOT GPU
ray-march timings. GPU figures read from assets/algorithms/comparison.json are
explicitly labelled as GPU.
"""
import json
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "assets" / "algorithms" / "none.sdfc"
RESULTS_JSON = ROOT / "assets" / "prototypes" / "xdf_results.json"
FIG_DIR = ROOT / "docs" / "report" / "figures" / "prototypes"
FIG_DIR.mkdir(parents=True, exist_ok=True)
(ROOT / "assets" / "prototypes").mkdir(parents=True, exist_ok=True)

TOL_ERR = 0.0015
MAX_DEPTH = 5


def log(msg):
    print(f"[xdf] {msg}", flush=True)


# ----------------------------------------------------------------------------
# Reference grid decode and sampling
# ----------------------------------------------------------------------------
def load_dense_grid(path=BASE):
    b = Path(path).read_bytes()
    off = 20
    fldd = None
    nsec = struct.unpack_from("<I", b, 16)[0]
    for _ in range(nsec):
        tag = b[off:off + 4][::-1].decode("ascii", "replace")
        ver, ln = struct.unpack_from("<IQ", b, off + 4)
        if tag == "FLDD":
            fldd = (off + 16, ln)
            break
        off += 16 + ln
    if fldd is None:
        raise RuntimeError("FLDD section not found")
    p, ln = fldd
    alg, etype, dim = struct.unpack_from("<III", b, p)
    gmin = np.array(struct.unpack_from("<3f", b, p + 12), dtype=np.float64)
    gmax = np.array(struct.unpack_from("<3f", b, p + 24), dtype=np.float64)
    grid = np.frombuffer(b, dtype="<f4", count=dim ** 3, offset=p + 164)
    grid = grid.reshape((dim, dim, dim))  # [z, y, x], matches shader layout
    return grid.astype(np.float32), gmin, gmax, dim


def sample_grid(grid, gmin, gmax, pts):
    """Vectorised trilinear sample matching evalDenseGridAlg (shader)."""
    dim = grid.shape[0]
    rel = np.clip((pts - gmin) / (gmax - gmin), 0.0, 1.0)
    fc = rel * (dim - 1)
    i0 = np.clip(np.floor(fc).astype(np.int32), 0, dim - 2)
    f = np.clip(fc - i0, 0.0, 1.0)
    x0, y0, z0 = i0[:, 0], i0[:, 1], i0[:, 2]
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    c000 = grid[z0, y0, x0]
    c100 = grid[z0, y0, x1]
    c010 = grid[z0, y1, x0]
    c110 = grid[z0, y1, x1]
    c001 = grid[z1, y0, x0]
    c101 = grid[z1, y0, x1]
    c011 = grid[z1, y1, x0]
    c111 = grid[z1, y1, x1]
    c00 = c000 * (1 - fx) + c100 * fx
    c10 = c010 * (1 - fx) + c110 * fx
    c01 = c001 * (1 - fx) + c101 * fx
    c11 = c011 * (1 - fx) + c111 * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return (c0 * (1 - fz) + c1 * fz).astype(np.float64)


# ----------------------------------------------------------------------------
# Canonical local quadratic cell basis (u in [-1,1]^3)
# order: [1, x, y, z, x^2, xy, xz, y^2, yz, z^2]
# ----------------------------------------------------------------------------
FIT_GRID = np.stack(np.meshgrid([-1.0, 0.0, 1.0],
                                 [-1.0, 0.0, 1.0],
                                 [-1.0, 0.0, 1.0], indexing="ij"), axis=-1).reshape(-1, 3)
VAL_GRID = np.stack(np.meshgrid([-0.75, -0.25, 0.25, 0.75],
                                 [-0.75, -0.25, 0.25, 0.75],
                                 [-0.75, -0.25, 0.25, 0.75], indexing="ij"), axis=-1).reshape(-1, 3)


def basis(u):
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    return np.stack([np.ones_like(x), x, y, z, x * x, x * y, x * z, y * y, y * z, z * z], axis=-1)


PINV = np.linalg.pinv(basis(FIT_GRID)).T  # (27,10): values @ PINV -> coeffs


def eval_poly10(coeff, u):
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    return (coeff[..., 0] + coeff[..., 1] * x + coeff[..., 2] * y + coeff[..., 3] * z
            + coeff[..., 4] * x * x + coeff[..., 5] * x * y + coeff[..., 6] * x * z
            + coeff[..., 7] * y * y + coeff[..., 8] * y * z + coeff[..., 9] * z * z)


def build_hierarchy(grid, gmin, gmax, tol_err=TOL_ERR, max_depth=MAX_DEPTH):
    """Build sparse parent-predictive quadratic octree hierarchy from dense grid."""
    t0 = time.perf_counter()
    r = np.linspace(-1.0, 1.0, 17)
    U = np.stack(np.meshgrid(r, r, r, indexing="ij"), axis=-1).reshape(-1, 3)
    c0 = 0.5 * (gmin + gmax)
    h0 = 0.5 * (gmax - gmin)
    vals = sample_grid(grid, gmin, gmax, c0 + U * h0)
    B = basis(U)
    root_cum = np.linalg.solve(B.T @ B, B.T @ vals)
    V = c0 + VAL_GRID * h0
    root_err = float(np.max(np.abs(sample_grid(grid, gmin, gmax, V) - eval_poly10(root_cum, VAL_GRID))))

    levels = [dict(
        start=0, parent=np.array([-1], np.int32),
        ijk=np.zeros((1, 3), np.int32), centers=c0[None, :].copy(),
        halfs=np.array([h0[0]]), corr=root_cum[None, :].copy(),
        cum=root_cum[None, :].copy(), err=np.array([root_err]),
        child_ids=np.full((1, 8), -1, np.int32))]
    oct_xyz = np.array([(a, b, c) for c in (0, 1) for b in (0, 1) for a in (0, 1)], dtype=np.int32)
    next_id = 1

    for d in range(max_depth):
        lev = levels[-1]
        active = np.where(lev['err'] > tol_err)[0]
        if active.size == 0:
            break
        nsub = active.size
        n = nsub * 8
        p_ijk = lev['ijk'][active]
        ix_c = (p_ijk[:, None, 0] * 2 + oct_xyz[None, :, 0]).reshape(-1)
        iy_c = (p_ijk[:, None, 1] * 2 + oct_xyz[None, :, 1]).reshape(-1)
        iz_c = (p_ijk[:, None, 2] * 2 + oct_xyz[None, :, 2]).reshape(-1)
        side = (gmax - gmin) / (2 ** (d + 1))
        cent = np.stack([gmin[0] + (ix_c + 0.5) * side[0],
                         gmin[1] + (iy_c + 0.5) * side[1],
                         gmin[2] + (iz_c + 0.5) * side[2]], axis=-1)
        half = side[0] * 0.5
        pc = np.repeat(lev['centers'][active], 8, axis=0)
        ph = np.repeat(lev['halfs'][active], 8)
        p_cum = np.repeat(lev['cum'][active], 8, axis=0)
        u_parent = ((cent[:, None, :] - pc[:, None, :]) / ph[:, None, None]
                    + 0.5 * FIT_GRID[None, :, :])
        inh_vals = eval_poly10(p_cum[:, None, :], u_parent)
        world_fit = cent[:, None, :] + FIT_GRID[None, :, :] * half
        target = sample_grid(grid, gmin, gmax, world_fit.reshape(-1, 3)).reshape(n, 27)
        inh_coeff = inh_vals @ PINV
        corr = (target - inh_vals) @ PINV
        cum = inh_coeff + corr
        world_val = cent[:, None, :] + VAL_GRID[None, :, :] * half
        tval = sample_grid(grid, gmin, gmax, world_val.reshape(-1, 3)).reshape(n, -1)
        pred_val = eval_poly10(cum[:, None, :], VAL_GRID[None, :, :])
        err = np.max(np.abs(tval - pred_val), axis=1)
        child_ids = np.full((n, 8), -1, np.int32)
        child_start = next_id
        lev['child_ids'][active] = np.arange(child_start, child_start + n, dtype=np.int32).reshape(nsub, 8)
        parent_global = np.repeat(lev['start'] + active, 8).astype(np.int32)
        levels.append(dict(
            start=child_start, parent=parent_global,
            ijk=np.stack([ix_c, iy_c, iz_c], axis=-1),
            centers=cent, halfs=np.full(n, half), corr=corr, cum=cum,
            err=err, child_ids=child_ids))
        next_id += n
    out = {}
    for key in ['parent', 'ijk', 'centers', 'halfs', 'corr', 'cum', 'err']:
        out[key] = np.concatenate([l[key] for l in levels], axis=0)
    out['children'] = np.concatenate([l['child_ids'] for l in levels], axis=0)
    out['depth'] = np.concatenate([np.full(len(l['err']), d, np.int32) for d, l in enumerate(levels)])
    out['level_counts'] = [len(l['err']) for l in levels]
    out['leaf_counts'] = [int(np.sum(np.all(l['child_ids'] < 0, axis=1))) for l in levels]
    out['build_sec'] = time.perf_counter() - t0
    out['gmin'] = gmin
    out['gmax'] = gmax
    out['tol_err'] = tol_err
    out['max_depth'] = max_depth
    out['node_count'] = int(len(out['err']))
    return out


# ----------------------------------------------------------------------------
# XDF traversal evaluators
# ----------------------------------------------------------------------------
def collect_paths(h, pts):
    N = pts.shape[0]
    md = int(h['max_depth'])
    path = np.full((md + 1, N), -1, dtype=np.int32)
    path[0, :] = 0
    node = np.zeros(N, dtype=np.int32)
    cur_depth = np.zeros(N, dtype=np.int32)
    children = h['children']
    centers = h['centers']
    maxd = int(h['depth'].max())
    for d in range(maxd):
        mask = np.where(cur_depth == d)[0]
        if mask.size == 0:
            break
        nd = node[mask]
        octant = ((pts[mask, 0] >= centers[nd, 0]).astype(np.int32)
                  + 2 * (pts[mask, 1] >= centers[nd, 1]).astype(np.int32)
                  + 4 * (pts[mask, 2] >= centers[nd, 2]).astype(np.int32))
        ch = children[nd, octant]
        desc = ch >= 0
        if not np.any(desc):
            break
        idx = mask[desc]
        node[idx] = ch[desc]
        cur_depth[idx] = d + 1
        path[d + 1, idx] = ch[desc]
    return path, cur_depth


def _eval_at_nodes(corr, centers, halfs, nodes, pts):
    u = (pts - centers[nodes]) / halfs[nodes, None]
    return eval_poly10(corr[nodes], u)


def eval_state(h, pts, corr_override=None):
    """State-carrying traversal: each path correction evaluated once, state inherited."""
    path, depth = collect_paths(h, pts)
    corr = h['corr'] if corr_override is None else corr_override
    N = pts.shape[0]
    vals = np.zeros(N, dtype=np.float64)
    model_evals = 0
    node_visits = 0
    coeff_loads = 0
    maxd = int(h['depth'].max())
    for d in range(maxd + 1):
        mask = path[d] >= 0
        m = int(mask.sum())
        if m == 0:
            continue
        nodes = path[d, mask]
        vals[mask] += _eval_at_nodes(corr, h['centers'], h['halfs'], nodes, pts[mask])
        model_evals += m
        node_visits += m
        coeff_loads += 10 * m
    return vals, dict(field_evals=N, model_evals=model_evals, node_visits=node_visits,
                      coeff_loads=coeff_loads, mean_depth=float(depth.mean() + 1.0))


def eval_ancestor_reeval(h, pts, corr_override=None):
    """Baseline: each visited node recomputes absolute value by re-evaluating ancestors."""
    path, depth = collect_paths(h, pts)
    corr = h['corr'] if corr_override is None else corr_override
    N = pts.shape[0]
    vals = np.zeros(N, dtype=np.float64)
    model_evals = 0
    node_visits = 0
    coeff_loads = 0
    maxd = int(h['depth'].max())
    for d in range(maxd + 1):
        mask = path[d] >= 0
        m = int(mask.sum())
        if m == 0:
            continue
        idxs = np.where(mask)[0]
        p = pts[mask]
        abs_val = np.zeros(m, dtype=np.float64)
        for j in range(d + 1):
            nodes = path[j, mask]
            abs_val += _eval_at_nodes(corr, h['centers'], h['halfs'], nodes, p)
            model_evals += m
            node_visits += m
            coeff_loads += 10 * m
        if d < maxd:
            leaf = path[d + 1, mask] < 0
        else:
            leaf = np.ones(m, dtype=bool)
        vals[idxs[leaf]] = abs_val[leaf]
    return vals, dict(field_evals=N, model_evals=model_evals, node_visits=node_visits,
                      coeff_loads=coeff_loads, mean_depth=float(depth.mean() + 1.0))


def eval_state_grad(h, pts):
    """State-carrying value + analytic gradient in the same traversal pass."""
    path, depth = collect_paths(h, pts)
    N = pts.shape[0]
    vals = np.zeros(N, dtype=np.float64)
    grad = np.zeros((N, 3), dtype=np.float64)
    corr = h['corr']
    centers = h['centers']
    halfs = h['halfs']
    model_evals = 0
    maxd = int(h['depth'].max())
    for d in range(maxd + 1):
        mask = path[d] >= 0
        m = int(mask.sum())
        if m == 0:
            continue
        nodes = path[d, mask]
        p = pts[mask]
        u = (p - centers[nodes]) / halfs[nodes, None]
        c = corr[nodes]
        x, y, z = u[:, 0], u[:, 1], u[:, 2]
        vals[mask] += (c[:, 0] + c[:, 1] * x + c[:, 2] * y + c[:, 3] * z
                       + c[:, 4] * x * x + c[:, 5] * x * y + c[:, 6] * x * z
                       + c[:, 7] * y * y + c[:, 8] * y * z + c[:, 9] * z * z)
        invh = 1.0 / halfs[nodes]
        grad[mask, 0] += (c[:, 1] + 2 * c[:, 4] * x + c[:, 5] * y + c[:, 6] * z) * invh
        grad[mask, 1] += (c[:, 2] + c[:, 5] * x + 2 * c[:, 7] * y + c[:, 8] * z) * invh
        grad[mask, 2] += (c[:, 3] + c[:, 6] * x + c[:, 8] * y + 2 * c[:, 9] * z) * invh
        model_evals += m
    return vals, grad, dict(field_evals=N, model_evals=model_evals,
                            node_visits=model_evals, coeff_loads=10 * model_evals)


def eval_state_mixed(h, pts, order, coeffs_by_order):
    """State-carrying traversal with per-node model order (0 const,1 linear,2 quadratic).

    coeffs_by_order is a tuple of contiguous per-order coefficient tables (N,1)/(N,4)/(N,10)
    so coefficient gathers match each family's compact record width.
    """
    path, depth = collect_paths(h, pts)
    N = pts.shape[0]
    vals = np.zeros(N, dtype=np.float64)
    model_evals = 0
    node_visits = 0
    coeff_loads = 0
    centers = h['centers']
    halfs = h['halfs']
    maxd = int(h['depth'].max())
    counts = [0, 0, 0]
    k_by_order = (1, 4, 10)
    for d in range(maxd + 1):
        mask = path[d] >= 0
        m = int(mask.sum())
        if m == 0:
            continue
        idxs = np.where(mask)[0]
        nodes = path[d, mask]
        p = pts[mask]
        ords = order[nodes]
        for o in (0, 1, 2):
            sel = ords == o
            if not np.any(sel):
                continue
            ns = nodes[sel]
            ps = p[sel]
            c = coeffs_by_order[o][ns]
            u = (ps - centers[ns]) / halfs[ns, None]
            if o == 0:
                v = c[:, 0]
            elif o == 1:
                v = c[:, 0] + c[:, 1] * u[:, 0] + c[:, 2] * u[:, 1] + c[:, 3] * u[:, 2]
            else:
                v = eval_poly10(c, u)
            vals[idxs[sel]] += v
            k = int(sel.sum())
            counts[o] += k
            model_evals += k
            node_visits += k
            coeff_loads += k_by_order[o] * k
    return vals, dict(field_evals=N, model_evals=model_evals, node_visits=node_visits,
                      coeff_loads=coeff_loads, order_counts=counts,
                      mean_depth=float(depth.mean() + 1.0))


# ----------------------------------------------------------------------------
# Camera rays and sphere tracing (CPU/offline prototype)
# ----------------------------------------------------------------------------
def make_camera_rays(W, H, gmin, gmax, distance=2.2, fov_deg=45.0):
    aspect = W / float(H)
    tanf = math.tan(math.radians(fov_deg) * 0.5)
    xs = (np.arange(W) + 0.5) / W * 2.0 - 1.0
    ys = 1.0 - (np.arange(H) + 0.5) / H * 2.0
    gx, gy = np.meshgrid(xs, ys)
    origin = np.array([0.0, 0.0, distance], dtype=np.float64)
    dirs = np.stack([gx.ravel() * aspect * tanf,
                     gy.ravel() * tanf,
                     -np.ones(W * H)], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    origins = np.tile(origin, (W * H, 1))
    tmin = np.full(W * H, -1e30)
    tmax = np.full(W * H, 1e30)
    ok = np.ones(W * H, dtype=bool)
    for a in range(3):
        da = dirs[:, a]
        oa = origins[:, a]
        small = np.abs(da) < 1e-12
        ta = (gmin[a] - oa) / np.where(small, 1.0, da)
        tb = (gmax[a] - oa) / np.where(small, 1.0, da)
        lo = np.minimum(ta, tb)
        hi = np.maximum(ta, tb)
        ok &= ~(small & ((oa < gmin[a]) | (oa > gmax[a])))
        tmin = np.maximum(tmin, lo)
        tmax = np.minimum(tmax, hi)
    ok &= tmax > np.maximum(tmin, 0.0)
    return origins, dirs, np.maximum(tmin, 0.0) + 1e-6, tmax, ok


def raymarch(eval_batch, origins, dirs, tstart, tend, valid,
             max_steps=48, eps=0.0005, step_scale=0.9, min_step=0.0008):
    t = tstart.copy()
    active = valid.copy()
    hit = np.zeros(valid.shape[0], dtype=bool)
    counters = dict(field_evals=0, model_evals=0, node_visits=0, coeff_loads=0, batch_calls=0)
    t0 = time.perf_counter()
    for _ in range(max_steps):
        idx = np.where(active)[0]
        if idx.size == 0:
            break
        p = origins[idx] + dirs[idx] * t[idx, None]
        vals, c = eval_batch(p)
        counters['field_evals'] += int(idx.size)
        for k in ('model_evals', 'node_visits', 'coeff_loads'):
            counters[k] += int(c.get(k, 0))
        counters['batch_calls'] += 1
        hnow = vals < eps
        if np.any(hnow):
            hi = idx[hnow]
            hit[hi] = True
            active[hi] = False
        move = ~hnow
        if np.any(move):
            mi = idx[move]
            t[mi] += np.maximum(vals[move] * step_scale, min_step)
            over = t[mi] > tend[mi]
            if np.any(over):
                active[mi[over]] = False
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    counters['elapsed_ms'] = elapsed_ms
    counters['hit_rate'] = float(hit.mean())
    counters['avg_steps'] = counters['field_evals'] / max(1, valid.shape[0])
    counters['avg_model_evals_per_field'] = counters['model_evals'] / max(1, counters['field_evals'])
    return hit, t, counters


# ----------------------------------------------------------------------------
# Compact XDF page/cell byte accounting + int16 coefficient quantization
# ----------------------------------------------------------------------------
COEFF_COUNT = {0: 1, 1: 4, 2: 10}


def quantize_corr(h, order):
    """Per-cell int16 symmetric quantization with float32 per-cell step."""
    N = len(h['corr'])
    q = np.zeros((N, 10), dtype=np.int16)
    step = np.ones(N, dtype=np.float32)
    k_arr = np.array([COEFF_COUNT[int(o)] for o in order])
    # vectorised per-cell quantization grouped by order
    deq = np.zeros((N, 10), dtype=np.float64)
    for o in (0, 1, 2):
        idx = np.where(order == o)[0]
        if idx.size == 0:
            continue
        k = COEFF_COUNT[o]
        c = h['corr'][idx, :k]
        st = np.max(np.abs(c), axis=1) / 32767.0
        st = np.where(st > 1e-12, st, 1e-12).astype(np.float32)
        step[idx] = st
        qi = np.rint(c / st[:, None]).astype(np.int16)
        q[idx, :k] = qi
        deq[np.ix_(idx, np.arange(k))] = qi.astype(np.float64) * st[:, None].astype(np.float64)
    return q, step, deq


def xdf_byte_accounting(h, order, q, step):
    """Compute compact XDF page/level/pool bytes + zlib-compressed stream estimate."""
    N = len(h['corr'])
    gmin = h['gmin']
    gmax = h['gmax']
    depth = h['depth']
    maxd = int(depth.max())
    ijk = h['ijk']
    # stream construction: real bytes (not just accounting formula)
    stream = bytearray()
    global_header = 32
    stream.extend(b"XDFP" + struct.pack("<III", N, maxd + 1, 1) + bytes(global_header - 16))
    header_bytes = global_header
    level_table_bytes = 0
    page_dir_bytes = 0
    page_hdr_bytes = 0
    mask_bytes = 0
    record_bytes = 0
    coeff_bytes = 0
    page_count = 0
    cell_order = [0, 1, 2]
    for d in range(maxd + 1):
        mask_lvl = depth == d
        ids = np.where(mask_lvl)[0]
        possible = (2 ** d) ** 3
        bitset_len = (possible + 7) // 8
        # level header 16 B + sparse presence bitset over all possible cells
        lvl_header = bytearray(16)
        struct.pack_into("<III", lvl_header, 0, d, len(ids), page_count)
        stream.extend(lvl_header)
        level_table_bytes += 16
        bitset = bytearray(bitset_len)
        for ii in ids:
            lin = int(ijk[ii, 0]) + (int(ijk[ii, 1]) << d) + (int(ijk[ii, 2]) << (2 * d))
            bitset[lin >> 3] |= 1 << (lin & 7)
        stream.extend(bitset)
        level_table_bytes += bitset_len
        # group cells into 4x4x4 pages
        pages = {}
        for ii in ids:
            pkey = (int(ijk[ii, 0]) // 4, int(ijk[ii, 1]) // 4, int(ijk[ii, 2]) // 4)
            pages.setdefault(pkey, []).append(int(ii))
        page_keys = sorted(pages.keys())
        # page directory entries: 8 B (key-ish 32-bit + record offset 32-bit placeholder)
        for pk in page_keys:
            stream.extend(struct.pack("<II", (pk[0] & 0x3ff) | ((pk[1] & 0x3ff) << 10) | ((pk[2] & 0x3ff) << 20),
                                      len(stream)))
        page_dir_bytes += 8 * len(page_keys)
        page_count += len(page_keys)
        for pk in page_keys:
            cells = sorted(pages[pk], key=lambda ii: ((ijk[ii, 0] % 4) + 4 * (ijk[ii, 1] % 4) + 16 * (ijk[ii, 2] % 4)))
            pmask = 0
            for ii in cells:
                slot = int((ijk[ii, 0] % 4) + 4 * (ijk[ii, 1] % 4) + 16 * (ijk[ii, 2] % 4))
                pmask |= (1 << slot)
            # 16 B page header + 8 B presence mask
            ph = bytearray(16)
            struct.pack_into("<QII", ph, 0, pmask, d, 0)
            stream.extend(ph)
            stream.extend(struct.pack("<Q", pmask))
            page_hdr_bytes += 16
            mask_bytes += 8
            # cell records: 12 B each: uint32 poolOffset, float32 step, uint8 flags/order, uint8 err, uint16 reserved
            for ii in cells:
                o = int(order[ii])
                k = COEFF_COUNT[o]
                cbytes = k * 2
                pad = (4 - (cbytes % 4)) % 4
                off = len(stream)
                err_q = int(min(255, max(0, round(float(h['err'][ii]) / max(h['tol_err'], 1e-9) * 32))))
                stream.extend(struct.pack("<IfBBH", 0, float(step[ii]), o, err_q, 0))
                # aligned int16 coefficient values
                qb = q[ii, :k].astype("<i2").tobytes()
                stream.extend(qb + bytes(pad))
                record_bytes += 12
                coeff_bytes += cbytes + pad
    raw_bytes = len(stream)
    z = zlib.compress(bytes(stream), 9)
    # sanity: exact accounting must equal stream length
    accounted = header_bytes + level_table_bytes + page_dir_bytes + page_hdr_bytes + mask_bytes + record_bytes + coeff_bytes
    assert accounted == raw_bytes, (accounted, raw_bytes)
    return dict(
        nodes=int(N), pages=int(page_count), raw_bytes=int(raw_bytes),
        zlib_bytes=int(len(z)),
        breakdown_bytes=dict(header=header_bytes, level_tables_bitsets=int(level_table_bytes),
                             page_directory=int(page_dir_bytes), page_headers=int(page_hdr_bytes),
                             page_presence_masks=int(mask_bytes), cell_records=int(record_bytes),
                             coefficient_pool=int(coeff_bytes)),
        bytes_per_node=float(raw_bytes / N),
        expansion_ratio=float(raw_bytes / max(1, len(z))),
    )


# ----------------------------------------------------------------------------
# Microbenchmarks and calibrated cost model
# ----------------------------------------------------------------------------
def microbenchmark_kernels():
    N = 160000
    rng = np.random.default_rng(42)
    x = rng.uniform(-1, 1, N)
    y = rng.uniform(-1, 1, N)
    z = rng.uniform(-1, 1, N)
    ids = rng.integers(0, 4096, N)
    fx = rng.uniform(0, 1, N)
    fy = rng.uniform(0, 1, N)
    fz = rng.uniform(0, 1, N)
    C = {1: rng.normal(size=(4096, 1)), 4: rng.normal(size=(4096, 4)),
         8: rng.normal(size=(4096, 8)), 10: rng.normal(size=(4096, 10)),
         12: rng.normal(size=(4096, 12))}

    def const():
        c = C[1][ids]
        return c[:, 0]

    def linear():
        c = C[4][ids]
        return c[:, 0] + c[:, 1] * x + c[:, 2] * y + c[:, 3] * z

    def quadratic():
        c = C[10][ids]
        return (c[:, 0] + c[:, 1] * x + c[:, 2] * y + c[:, 3] * z + c[:, 4] * x * x
                + c[:, 5] * x * y + c[:, 6] * x * z + c[:, 7] * y * y
                + c[:, 8] * y * z + c[:, 9] * z * z)

    def trilinear():
        c = C[8][ids]
        ix, iy, iz = 1 - fx, 1 - fy, 1 - fz
        c00 = c[:, 0] * ix + c[:, 1] * fx
        c10 = c[:, 2] * ix + c[:, 3] * fx
        c01 = c[:, 4] * ix + c[:, 5] * fx
        c11 = c[:, 6] * ix + c[:, 7] * fx
        return (c00 * iy + c10 * fy) * iz + (c01 * iy + c11 * fy) * fz

    def spectral(K):
        c = C[K][ids]
        cx = np.cos(x + 0.1)
        cy = np.cos(y + 0.2)
        cz = np.cos(z + 0.3)
        v = np.zeros(N)
        for k in range(K):
            v += c[:, k] * (cx + cy + cz)
        return v

    kernels = [('constant', const), ('linear', linear), ('quadratic', quadratic),
               ('trilinear', trilinear),
               ('spectralK4', lambda: spectral(4)), ('spectralK8', lambda: spectral(8)),
               ('spectralK12', lambda: spectral(12))]
    out = {}
    for name, fn in kernels:
        fn()  # warm-up
        ts = []
        for _ in range(15):
            t0 = time.perf_counter_ns()
            fn()
            ts.append((time.perf_counter_ns() - t0) / N)
        out[name] = dict(ns_per_eval_median=float(np.median(ts)),
                         ns_per_eval_min=float(np.min(ts)),
                         ns_per_eval_std=float(np.std(ts)))
    return out


def fit_nonneg_linear(A, b, iters=4000):
    """Simple projected-gradient non-negative least squares."""
    w = np.zeros(A.shape[1])
    L = float(np.linalg.norm(A, 2) ** 2) + 1e-12
    for _ in range(iters):
        g = A.T @ (A @ w - b)
        w = np.maximum(0.0, w - g / L)
    return w


def fit_cost_model(mb, measured_runs):
    """Fit op-feature model over measured kernels; fit traversal overhead over runs."""
    # Feature rows: [1, n_coeff, n_arith_terms, n_trig_calls]
    feature_table = {
        'constant': [1, 1, 0, 0],
        'linear': [1, 4, 6, 0],
        'quadratic': [1, 10, 25, 0],
        'trilinear': [1, 8, 14, 0],
        'spectralK4': [1, 4, 12, 3],
        'spectralK8': [1, 8, 24, 3],
        'spectralK12': [1, 12, 36, 3],
    }
    names = list(feature_table.keys())
    A = np.array([feature_table[n] for n in names], dtype=np.float64)
    y = np.array([mb[n]['ns_per_eval_median'] for n in names], dtype=np.float64)
    w = fit_nonneg_linear(A, y)
    pred = A @ w
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    # leave-one-out on kernel families (unconstrained with pinv-like lstsq; include nonneg)
    loo = []
    for i in range(len(names)):
        m = np.ones(len(names), dtype=bool)
        m[i] = False
        wi = fit_nonneg_linear(A[m], y[m])
        pi = float(A[i] @ wi)
        loo.append(dict(family=names[i], measured_ns=float(y[i]), loo_pred_ns=pi,
                        rel_error=float((pi - y[i]) / y[i])))
    # Traversal/ray cost model from measured runs:
    # time_ms = b0 + b1*field_evals + b2*model_evals + b3*outer_calls
    R = np.array([[1.0, r['field_evals'], r['model_evals'], r['outer_calls']] for r in measured_runs])
    tr = np.array([r['elapsed_ms'] for r in measured_runs])
    wtr, *_ = np.linalg.lstsq(R, tr, rcond=None)
    pred_tr = R @ wtr
    r2_tr = 1.0 - float(np.sum((tr - pred_tr) ** 2)) / max(float(np.sum((tr - tr.mean()) ** 2)), 1e-12)
    # leave-one-out traversal model
    loo_tr = []
    for i in range(len(measured_runs)):
        m = np.ones(len(measured_runs), dtype=bool)
        m[i] = False
        wi = np.linalg.lstsq(R[m], tr[m], rcond=None)[0]
        pi = float(R[i] @ wi)
        loo_tr.append(dict(name=measured_runs[i]['name'], measured_ms=float(tr[i]),
                           loo_pred_ms=pi, rel_error=float((pi - tr[i]) / max(tr[i], 1e-9))))
    return dict(
        op_feature_names=['const_base', 'coeff_load', 'arith_term', 'trig_call'],
        op_weights_ns=[float(v) for v in w],
        op_fit_r2=float(r2), op_fit_mae_ns=float(np.mean(np.abs(y - pred))),
        op_loo=loo,
        op_family_features={n: feature_table[n] for n in names},
        traversal_model=dict(
            features=['intercept', 'field_evals', 'model_evals', 'outer_calls'],
            weights=[float(v) for v in wtr],
            r2=float(r2_tr), mae_ms=float(np.mean(np.abs(tr - pred_tr))),
            loo=loo_tr,
        ),
    )


# ----------------------------------------------------------------------------
# Existing adaptive / self-optimizing encoded payload inspection
# ----------------------------------------------------------------------------
def _find_section(path, wanted):
    b = Path(path).read_bytes()
    off = 20
    first = int(b[19]) if False else struct.unpack_from("<I", b, 16)[0]
    nsec = struct.unpack_from("<I", b, 16)[0]
    for _ in range(nsec):
        tag = b[off:off + 4][::-1].decode("ascii", "replace")
        ver, ln = struct.unpack_from("<IQ", b, off + 4)
        if tag == wanted:
            return b, off + 16, ln
        off += 16 + ln
    raise RuntimeError(f"section {wanted} not found in {path}")


def parse_adaptive_asset(path=ROOT / "assets" / "algorithms" / "adaptive.sdfc"):
    b, p, ln = _find_section(path, "FLDD")
    alg, etype, dim = struct.unpack_from("<III", b, p)
    h = struct.unpack_from("<16I", b, p + 100)
    N = int(h[3])
    desc = p + 100 + 64
    rows = []
    for i in range(N):
        w = struct.unpack_from("<16I", b, desc + i * 64)
        codec = w[0] & 0xFF
        flags = (w[0] >> 16) & 0xFFFF
        ev = struct.unpack("<f", struct.pack("<I", w[9]))[0]
        storage = struct.unpack("<f", struct.pack("<I", w[10]))[0]
        rms = struct.unpack("<f", struct.pack("<I", w[11]))[0]
        rows.append((codec, ev, storage, rms, flags, w[2], (w[13] & 0xFFFF)))
    a = np.array([[r[0], r[1], r[2], r[3], r[4], r[5], r[6]] for r in rows], dtype=np.float64)
    codec_names = {0: 'analytical', 1: 'hybrid', 2: 'recursive', 3: 'predictive',
                   4: 'block_transform', 5: 'gpu_texture', 6: 'lifting_wavelet',
                   7: 'symbol', 8: 'tensor_train', 9: 'direct_fallback'}
    fam = {}
    for c in sorted(set(a[:, 0].astype(int))):
        m = a[:, 0] == c
        fam[codec_names.get(c, str(c))] = dict(
            nodes=int(m.sum()), hand_eval_cost_mean=float(a[m, 1].mean()),
            hand_eval_cost_total=float(a[m, 1].sum()),
            storage_bytes_mean=float(a[m, 2].mean()),
            payload_words_mean=float(a[m, 5].mean()),
        )
    return dict(asset='adaptive.sdfc', evaluator_type=int(etype), nodes=N,
                hand_eval_cost_mean=float(a[:, 1].mean()),
                hand_eval_cost_median=float(np.median(a[:, 1])),
                hand_eval_cost_min=float(a[:, 1].min()),
                hand_eval_cost_max=float(a[:, 1].max()),
                hand_eval_cost_total=float(a[:, 1].sum()),
                storage_bytes_mean=float(a[:, 2].mean()),
                families=fam, _node_codec=a[:, 0].astype(int),
                _node_hand_cost=a[:, 1])


def parse_selfopt_asset(path=ROOT / "assets" / "algorithms" / "self_optimizing.sdfc"):
    b, p, ln = _find_section(path, "FLDD")
    h = struct.unpack_from("<16I", b, p + 100)
    N = int(h[3])
    desc = p + 100 + 64
    types = []
    costs = []
    coeffs = []
    for i in range(N):
        w = struct.unpack_from("<10I", b, desc + i * 40)
        types.append(w[0] & 0xFF)
        coeffs.append(w[2])
        costs.append(struct.unpack("<f", struct.pack("<I", w[8]))[0])
    types = np.array(types, dtype=int)
    costs = np.array(costs, dtype=np.float64)
    coeffs = np.array(coeffs, dtype=int)
    tnames = {0: 'constant', 1: 'linear', 2: 'quadratic', 3: 'spectral',
              4: 'expression', 5: 'primitive', 6: 'wavelet_trilinear', 7: 'composed'}
    fam = {}
    for t in sorted(set(types.tolist())):
        m = types == t
        fam[tnames.get(t, str(t))] = dict(
            nodes=int(m.sum()), hand_eval_cost_mean=float(costs[m].mean()),
            hand_eval_cost_total=float(costs[m].sum()),
            coeff_count_mean=float(coeffs[m].mean()),
        )
    return dict(asset='self_optimizing.sdfc', nodes=N,
                hand_eval_cost_mean=float(costs.mean()),
                hand_eval_cost_median=float(np.median(costs)),
                hand_eval_cost_min=float(costs.min()),
                hand_eval_cost_max=float(costs.max()),
                hand_eval_cost_total=float(costs.sum()),
                families=fam, _node_type=types, _node_hand_cost=costs,
                _node_coeff_count=coeffs)


# ----------------------------------------------------------------------------
# Per-leaf model-order selection experiment (hand vs calibrated cost)
# ----------------------------------------------------------------------------
def fit_leaf_candidates(grid, h):
    leaves = np.where(np.all(h['children'] < 0, axis=1))[0]
    cent = h['centers'][leaves]
    half = h['halfs'][leaves]
    target_fit = sample_grid(grid, h['gmin'], h['gmax'],
                             (cent[:, None, :] + FIT_GRID[None, :, :] * half[:, None, None]).reshape(-1, 3)
                             ).reshape(len(leaves), 27)
    target_val = sample_grid(grid, h['gmin'], h['gmax'],
                             (cent[:, None, :] + VAL_GRID[None, :, :] * half[:, None, None]).reshape(-1, 3)
                             ).reshape(len(leaves), -1)
    inh_coeff = h['cum'][leaves] - h['corr'][leaves]
    rf = target_fit - eval_poly10(inh_coeff[:, None, :], FIT_GRID[None, :, :])
    rv = target_val - eval_poly10(inh_coeff[:, None, :], VAL_GRID[None, :, :])
    B = basis(FIT_GRID)
    P4 = np.linalg.pinv(B[:, :4]).T
    cand = {
        'constant': np.mean(rf, axis=1, keepdims=True),
        'linear': rf @ P4,
        'quadratic': rf @ PINV,
    }
    u = VAL_GRID[None, :, :]
    x, y, z = u[..., 0], u[..., 1], u[..., 2]

    def ev_val(c):
        if c.shape[1] == 1:
            return np.broadcast_to(c, (c.shape[0], u.shape[1]))
        v = c[:, 0:1] + c[:, 1:2] * x + c[:, 2:3] * y + c[:, 3:4] * z
        if c.shape[1] >= 10:
            v = v + c[:, 4:5] * x * x + c[:, 5:6] * x * y + c[:, 6:7] * x * z + c[:, 7:8] * y * y \
                + c[:, 8:9] * y * z + c[:, 9:10] * z * z
        return v

    bmask = (np.abs(FIT_GRID) > 0.5).any(axis=1)
    rf_b = rf[:, bmask]
    ufb = FIT_GRID[bmask][None, :, :]
    xb, yb, zb = ufb[..., 0], ufb[..., 1], ufb[..., 2]

    def ev_b(c):
        if c.shape[1] == 1:
            return np.broadcast_to(c, (c.shape[0], ufb.shape[1]))
        v = c[:, 0:1] + c[:, 1:2] * xb + c[:, 2:3] * yb + c[:, 3:4] * zb
        if c.shape[1] >= 10:
            v = v + c[:, 4:5] * xb * xb + c[:, 5:6] * xb * yb + c[:, 6:7] * xb * zb + c[:, 7:8] * yb * yb \
                + c[:, 8:9] * yb * zb + c[:, 9:10] * zb * zb
        return v

    orders = ['constant', 'linear', 'quadratic']
    errs = []
    bed = []
    for o in orders:
        c = cand[o]
        errs.append(np.max(np.abs(rv - ev_val(c)), axis=1))
        bed.append(np.max(np.abs(rf_b - ev_b(c)), axis=1))
    return dict(leaves=leaves, candidates=cand, orders=orders,
                errs=np.array(errs), boundary_errs=np.array(bed),
                self_opt_fixed_record_bytes=12)


def select_models(fit, target_err, weights, costs_by_order):
    wE, wS, wC, wM, wB = weights
    errs = fit['errs']
    bed = fit['boundary_errs']
    bytes_arr = np.array([12 + ((COEFF_COUNT[o] * 2 + 3) // 4) * 4 for o in (0, 1, 2)], dtype=np.float64)
    J = (wE * (errs / target_err) + wS * (bytes_arr[:, None] / 256.0)
         + wC * (np.asarray(costs_by_order)[:, None] / 16.0)
         + wM * (bytes_arr[:, None] / 256.0) + wB * (bed / target_err))
    sel = np.argmin(J, axis=0)
    return sel


def build_selected_hierarchy(h, fit, sel):
    """Construct mixed-order hierarchy arrays for evaluation/accounting."""
    N = len(h['corr'])
    order = np.full(N, 2, dtype=np.int32)
    coeffs = h['corr'].copy()
    leaves = fit['leaves']
    order[leaves] = sel.astype(np.int32)
    for o, name in enumerate(fit['orders']):
        idx = leaves[sel == o]
        if idx.size == 0:
            continue
        c = fit['candidates'][name]
        k = c.shape[1]
        coeffs[idx, :] = 0.0
        coeffs[idx, :k] = c[sel == o]
    h2 = dict(h)
    h2['corr'] = coeffs
    # contiguous compact coefficient tables for each model order (prototype stand-in for page/pool records)
    coeffs_by_order = (np.ascontiguousarray(coeffs[:, :1]),
                       np.ascontiguousarray(coeffs[:, :4]),
                       np.ascontiguousarray(coeffs[:, :10]))
    return h2, order, coeffs, coeffs_by_order


# ----------------------------------------------------------------------------
# Main experiment
# ----------------------------------------------------------------------------
def main():
    t_start = time.perf_counter()
    log("loading decoded rabbit reference grid from none.sdfc FLDD")
    grid, gmin, gmax, dim = load_dense_grid()
    log(f"grid {dim}^3 bounds {gmin.tolist()}..{gmax.tolist()}")

    log(f"building sparse parent-predictive quadratic hierarchy (tol={TOL_ERR}, max_depth={MAX_DEPTH})")
    h = build_hierarchy(grid, gmin, gmax, TOL_ERR, MAX_DEPTH)
    log(f"nodes={h['node_count']} levels={h['level_counts']} build={h['build_sec']:.3f}s")
    # Accuracy vs dense grid on random points and surface-band lattice points
    rng = np.random.default_rng(7)
    query_pts = rng.uniform(gmin, gmax, size=(20000, 3))
    dense_q = sample_grid(grid, gmin, gmax, query_pts)
    val_state_q, ctr_state_q = eval_state(h, query_pts)
    val_anc_q, ctr_anc_q = eval_ancestor_reeval(h, query_pts)
    err_q = val_state_q - dense_q
    log(f"random query field RMS vs dense trilinear: {np.sqrt(np.mean(err_q**2)):.6f}")
    # surface band lattice sample
    surf_idx = np.argwhere(np.abs(grid) < 0.01)
    if len(surf_idx) > 12000:
        pick = rng.choice(len(surf_idx), 12000, replace=False)
        surf_idx = surf_idx[pick]
    surf_pts = gmin + (surf_idx.astype(np.float64) / (dim - 1)) * (gmax - gmin)
    dense_s = sample_grid(grid, gmin, gmax, surf_pts)
    val_state_s, _ = eval_state(h, surf_pts)
    err_s = val_state_s - dense_s
    log(f"surface-band field RMS vs dense trilinear: {np.sqrt(np.mean(err_s**2)):.6f} max={np.max(np.abs(err_s)):.6f}")

    # ------------------------------------------------------------------
    # (a) Point-query and ray-march traversal benchmark
    # ------------------------------------------------------------------
    log("benchmarking state-carrying vs ancestor re-evaluation traversal")
    query_runs_measured = []

    def timed_eval(fn, pts, repeat=5):
        ts = []
        last_v = last_c = None
        for _ in range(repeat):
            t0 = time.perf_counter()
            last_v, last_c = fn(h, pts)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return last_v, last_c, float(np.median(ts)), float(np.min(ts))

    query_bench = {}
    for Nq in (5000, 20000, 40000):
        pts_n = query_pts[:Nq] if Nq <= len(query_pts) else rng.uniform(gmin, gmax, size=(Nq, 3))
        v_s, c_s, med_s, min_s = timed_eval(eval_state, pts_n)
        v_a, c_a, med_a, min_a = timed_eval(eval_ancestor_reeval, pts_n)
        max_diff = float(np.max(np.abs(v_s - v_a)))
        query_bench[str(Nq)] = dict(
            points=int(Nq),
            state=dict(counters=c_s, median_ms=med_s, min_ms=min_s,
                       ms_per_1k_fields=med_s / Nq * 1000.0),
            ancestor=dict(counters=c_a, median_ms=med_a, min_ms=min_a,
                          ms_per_1k_fields=med_a / Nq * 1000.0),
            model_eval_reduction=float(c_a['model_evals'] / max(1, c_s['model_evals'])),
            time_speedup=float(med_a / med_s),
            max_value_diff=max_diff,
        )
        query_runs_measured.append(dict(name=f'query_{Nq}_state', field_evals=c_s['field_evals'],
                                        model_evals=c_s['model_evals'], outer_calls=1,
                                        elapsed_ms=med_s))
        query_runs_measured.append(dict(name=f'query_{Nq}_ancestor', field_evals=c_a['field_evals'],
                                        model_evals=c_a['model_evals'], outer_calls=1,
                                        elapsed_ms=med_a))
    log(f"query 20k: state={query_bench['20000']['state']['median_ms']:.2f}ms "
              f"ancestor={query_bench['20000']['ancestor']['median_ms']:.2f}ms "
              f"model eval reduction={query_bench['20000']['model_eval_reduction']:.2f}x")

    # Ray march at two resolutions; repeat state/ancestor for timing stability
    ray_bench = {}
    ray_runs_measured = []
    for (W, H) in [(96, 72), (160, 120)]:
        origins, dirs, tstart, tend, valid = make_camera_rays(W, H, gmin, gmax)
        key = f"{W}x{H}"
        entry = dict(width=W, height=H, total_pixels=W * H,
                     rays_in_grid=int(valid.sum()))
        # dense reference march (timed once, not averaged over repeats)
        hit_dense, t_dense, c_dense = raymarch(
            lambda p: (sample_grid(grid, gmin, gmax, p), {}),
            origins, dirs, tstart, tend, valid)
        entry['dense_trilinear'] = dict(counters=c_dense,
                                        hit_count=int(hit_dense.sum()))
        for mode, fn in [('state', eval_state), ('ancestor', eval_ancestor_reeval)]:
            reps = []
            counters = None
            for _ in range(3):
                hit, t, c = raymarch(lambda p: fn(h, p), origins, dirs, tstart, tend, valid)
                reps.append(c['elapsed_ms'])
                counters = c
            hit_count = int(hit.sum())
            # agreement with dense hit mask
            entry[mode] = dict(counters=counters, median_ms=float(np.median(reps)),
                               min_ms=float(np.min(reps)), hit_count=hit_count,
                               hit_mask_agreement=float((hit == hit_dense).mean()))
            ray_runs_measured.append(dict(name=f'ray_{W}x{H}_{mode}',
                                          field_evals=counters['field_evals'],
                                          model_evals=counters['model_evals'],
                                          outer_calls=counters['batch_calls'],
                                          elapsed_ms=float(np.median(reps))))
        entry['model_eval_reduction'] = float(
            entry['ancestor']['counters']['model_evals'] / max(1, entry['state']['counters']['model_evals']))
        entry['time_speedup'] = float(entry['ancestor']['median_ms'] / entry['state']['median_ms'])
        entry['state_vs_dense_ms_ratio'] = float(entry['state']['median_ms'] / entry['dense_trilinear']['counters']['elapsed_ms'])
        ray_bench[key] = entry
        log(f"ray {key}: state={entry['state']['median_ms']:.2f}ms "
                  f"ancestor={entry['ancestor']['median_ms']:.2f}ms "
                  f"dense={entry['dense_trilinear']['counters']['elapsed_ms']:.2f}ms "
                  f"model eval reduction={entry['model_eval_reduction']:.2f}x")

    # Analytic-gradient normal vs 4-tap full-field normal on surface-band points
    log("benchmarking analytic gradient vs 4-tap finite-difference normal")
    n_normal_pts = min(10000, len(surf_pts))
    npts = surf_pts[:n_normal_pts]
    ts_grad = []
    for _ in range(5):
        t0 = time.perf_counter()
        v_g, grad_ana, c_grad = eval_state_grad(h, npts)
        ts_grad.append((time.perf_counter() - t0) * 1000.0)
    eps_n = 0.003
    tetra = np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]], dtype=np.float64) * eps_n
    ts_4tap = []
    for _ in range(5):
        t0 = time.perf_counter()
        # 4 full field evaluations (mimics existing shader evalNormal)
        for q in range(4):
            eval_state(h, npts + tetra[q])
        ts_4tap.append((time.perf_counter() - t0) * 1000.0)
    analytic_ms = float(np.median(ts_grad))
    four_tap_ms = float(np.median(ts_4tap))
    # normal direction agreement (analytic XDF gradient vs dense-grid central diff on normal points)
    # dense grid finite difference for reference normal
    e = 0.003
    gx = (sample_grid(grid, gmin, gmax, npts + np.array([e, 0, 0])) - sample_grid(grid, gmin, gmax, npts - np.array([e, 0, 0]))) / (2 * e)
    gy = (sample_grid(grid, gmin, gmax, npts + np.array([0, e, 0])) - sample_grid(grid, gmin, gmax, npts - np.array([0, e, 0]))) / (2 * e)
    gz = (sample_grid(grid, gmin, gmax, npts + np.array([0, 0, e])) - sample_grid(grid, gmin, gmax, npts - np.array([0, 0, e]))) / (2 * e)
    gref = np.stack([gx, gy, gz], axis=-1)
    cosang = np.sum(grad_ana * gref, axis=1) / (np.linalg.norm(grad_ana, axis=1) * np.linalg.norm(gref, axis=1) + 1e-12)
    normal_deg = np.degrees(np.arccos(np.clip(np.abs(cosang), -1, 1)))
    normal_bench = dict(
        points=int(n_normal_pts),
        analytic_ms=analytic_ms,
        four_tap_full_field_ms=four_tap_ms,
        speedup=float(four_tap_ms / analytic_ms),
        analytic_field_evals=int(n_normal_pts),
        four_tap_field_evals=int(4 * n_normal_pts),
        normal_error_vs_dense_deg_mean=float(np.mean(normal_deg)),
        normal_error_vs_dense_deg_median=float(np.median(normal_deg)),
        normal_error_vs_dense_deg_p90=float(np.percentile(normal_deg, 90)),
    )
    log(f"normal {n_normal_pts} pts: analytic+grad={analytic_ms:.2f}ms "
              f"4-tap={four_tap_ms:.2f}ms speedup={normal_bench['speedup']:.2f}x")

    # ------------------------------------------------------------------
    # (b) Calibrated execution-cost model
    # ------------------------------------------------------------------
    log("microbenchmarking model kernels and fitting cost model")
    mb = microbenchmark_kernels()
    all_runs = query_runs_measured + ray_runs_measured
    cost_fit = fit_cost_model(mb, all_runs)
    quad_ns = mb['quadratic']['ns_per_eval_median']
    fam_ns = {
        'constant': mb['constant']['ns_per_eval_median'],
        'linear': mb['linear']['ns_per_eval_median'],
        'quadratic': quad_ns,
        'trilinear': mb['trilinear']['ns_per_eval_median'],
        'spectral': mb['spectralK8']['ns_per_eval_median'],
    }
    calibrated_units = {k: float(v / quad_ns * 5.0) for k, v in fam_ns.items()}
    hand_units = {'constant': 1.0, 'linear': 2.0, 'quadratic': 5.0,
                  'predictive_trilinear': 12.0, 'spectral': 21.0}
    log("calibrated kernel ns/eval: " + ", ".join(f"{k}={v:.2f}" for k, v in fam_ns.items()))
    log("calibrated units (quadratic=5): " + ", ".join(f"{k}={v:.2f}" for k, v in calibrated_units.items()))
    log(f"op-feature cost fit R2={cost_fit['op_fit_r2']:.3f} MAE={cost_fit['op_fit_mae_ns']:.2f}ns; "
              f"traversal fit R2={cost_fit['traversal_model']['r2']:.3f} MAE={cost_fit['traversal_model']['mae_ms']:.2f}ms")

    # Parse existing hand-cost encoded payloads and score with calibrated/measured per-family costs
    log("parsing adaptive.sdfc and self_optimizing.sdfc hand-cost descriptors")
    ad = parse_adaptive_asset()
    so = parse_selfopt_asset()
    # Map adaptive codecs to measured kernel families
    adaptive_family_map = {1: 'quadratic', 2: 'quadratic', 3: 'trilinear', 5: 'trilinear',
                           4: 'trilinear', 6: 'trilinear', 7: 'trilinear', 8: 'trilinear', 9: 'quadratic'}
    ad_cal_units = np.array([calibrated_units.get(adaptive_family_map.get(int(c), 'quadratic'), 5.0)
                             for c in ad['_node_codec']])
    ad['calibrated_units_mean'] = float(ad_cal_units.mean())
    ad['calibrated_units_total'] = float(ad_cal_units.sum())
    # Map self_opt model types to measured kernel families
    selfopt_family_map = {0: 'constant', 1: 'linear', 2: 'quadratic', 3: 'spectral',
                          4: 'quadratic', 5: 'quadratic', 6: 'trilinear', 7: 'quadratic'}
    so_cal_units = np.array([calibrated_units.get(selfopt_family_map.get(int(t), 'quadratic'), 5.0)
                             for t in so['_node_type']])
    so['calibrated_units_mean'] = float(so_cal_units.mean())
    so['calibrated_units_total'] = float(so_cal_units.sum())
    # restrict serializable summaries (drop private arrays)
    ad_pub = {k: v for k, v in ad.items() if not k.startswith('_')}
    so_pub = {k: v for k, v in so.items() if not k.startswith('_')}
    # comparison.json reference stats (GPU-labelled)
    comp = json.loads((ROOT / "assets" / "algorithms" / "comparison.json").read_text())
    comp_by_name = {a['name']: a for a in comp['algorithms']}
    gpu_ref = {}
    for name in ['adaptive', 'self_optimizing', 'hybrid', 'symbol', 'block_transform',
                 'tensor_train', 'gpu_texture', 'neural_lod_mimic', 'none']:
        a = comp_by_name[name]
        gpu_ref[name] = {k: a.get(k) for k in [
            'coreBytes', 'storedFieldBytes', 'runtimeFieldBytes', 'gpuAssetBuffersBytes',
            'octreeBytes', 'descriptorBytes', 'adaptiveDescriptorBytes', 'adaptivePoolBytes',
            'adaptiveRuntimeBytes', 'selfOptModelBytes', 'octreeNodeCount', 'adaptiveLeaves',
            'finestRayMs', 'autoRayMs', 'avgTraversalSteps', 'avgCorrectionEvals',
            'fallbackHitFrac', 'avgSteps', 'surfaceRms', 'surfaceMax', 'iou', 'lods',
            'evaluatorType', 'compressSec']}
        if a.get('codecName') == 'adaptive':
            gpu_ref[name]['adaptiveHandCostStats'] = {
                'nodes': ad['nodes'], 'hand_eval_cost_mean': ad['hand_eval_cost_mean'],
                'hand_eval_cost_total': ad['hand_eval_cost_total'],
                'calibrated_units_mean': ad['calibrated_units_mean'],
                'calibrated_units_total': ad['calibrated_units_total'],
            }
        if name == 'self_optimizing':
            gpu_ref[name]['selfOptHandCostStats'] = {
                'nodes': so['nodes'], 'hand_eval_cost_mean': so['hand_eval_cost_mean'],
                'hand_eval_cost_total': so['hand_eval_cost_total'],
                'calibrated_units_mean': so['calibrated_units_mean'],
                'calibrated_units_total': so['calibrated_units_total'],
            }
    gpu_ratio = gpu_ref['self_optimizing']['finestRayMs'] / gpu_ref['adaptive']['finestRayMs']
    hand_total_ratio = ad['hand_eval_cost_total'] / so['hand_eval_cost_total']
    hand_mean_ratio = ad['hand_eval_cost_mean'] / so['hand_eval_cost_mean']
    cal_total_ratio = ad['calibrated_units_total'] / so['calibrated_units_total']
    existing_compare = dict(
        adaptive_nodes=ad['nodes'], selfopt_nodes=so['nodes'],
        adaptive_hand_cost_mean=ad['hand_eval_cost_mean'],
        selfopt_hand_cost_mean=so['hand_eval_cost_mean'],
        adaptive_hand_cost_total=ad['hand_eval_cost_total'],
        selfopt_hand_cost_total=so['hand_eval_cost_total'],
        adaptive_calibrated_units_mean=ad['calibrated_units_mean'],
        selfopt_calibrated_units_mean=so['calibrated_units_mean'],
        adaptive_calibrated_units_total=ad['calibrated_units_total'],
        selfopt_calibrated_units_total=so['calibrated_units_total'],
        measured_gpu_finest_ms_ratio_selfopt_over_adaptive=float(gpu_ratio),
        hand_mean_cost_ratio_adaptive_over_selfopt=float(hand_mean_ratio),
        hand_total_cost_ratio_adaptive_over_selfopt=float(hand_total_ratio),
        calibrated_total_units_ratio_adaptive_over_selfopt=float(cal_total_ratio),
        note=('GPU finestRayMs from assets/algorithms/comparison.json; hand evalCost parsed from encoded '
              'adaptive/self-optimizing FLDD descriptors; calibrated units use measured CPU/offline kernel '
              'timings anchored to quadratic=5 and are a CPU surrogate, not a GPU calibration.'),
    )

    # ------------------------------------------------------------------
    # Per-leaf model-order selection: hand vs calibrated cost model
    # ------------------------------------------------------------------
    log("fitting const/linear/quadratic leaf candidates and comparing hand vs calibrated selection")
    fit = fit_leaf_candidates(grid, h)
    # source default config weights (SelfOptimizingBuilder.cpp / Config.hpp) and speed preset
    WEIGHTS_BALANCED = (1.0, 0.5, 0.2, 0.1, 0.2)
    WEIGHTS_SPEED = (0.5, 0.25, 0.6, 0.05, 0.1)
    TARGET_ERR = 0.004
    hand_costs_order = [1.0, 2.0, 5.0]
    cal_costs_order = [calibrated_units['constant'], calibrated_units['linear'], calibrated_units['quadratic']]
    sel_hand = select_models(fit, TARGET_ERR, WEIGHTS_SPEED, hand_costs_order)
    sel_cal = select_models(fit, TARGET_ERR, WEIGHTS_SPEED, cal_costs_order)
    sel_results = {}
    for name, sel in [('hand_cost', sel_hand), ('calibrated_cost', sel_cal)]:
        h2, order, coeffs, coeffs_by_order = build_selected_hierarchy(h, fit, sel)
        # quantize and full byte accounting
        q2, step2, deq2 = quantize_corr(h2, order)
        bytes2 = xdf_byte_accounting(h2, order, q2, step2)
        # measured mixed-order evaluation on same 20k query points
        ts = []
        last_c = None
        for _ in range(9):
            t0 = time.perf_counter()
            vals, last_c = eval_state_mixed(h2, query_pts, order, coeffs_by_order)
            ts.append((time.perf_counter() - t0) * 1000.0)
        errs_v = vals - dense_q
        pred_cal_work = float(np.dot(np.asarray(cal_costs_order), np.asarray(last_c['order_counts'], dtype=np.float64)))
        sel_results[name] = dict(
            selected_counts={fit['orders'][i]: int(np.sum(sel == i)) for i in range(3)},
            selected_fraction={fit['orders'][i]: float(np.mean(sel == i)) for i in range(3)},
            raw_bytes=int(bytes2['raw_bytes']), zlib_bytes=int(bytes2['zlib_bytes']),
            bytes_per_node=float(bytes2['bytes_per_node']),
            mean_leaf_validation_err=float(fit['errs'][sel, np.arange(len(sel))].mean()),
            mean_leaf_validation_err_hand_cost_weighted=float(
                np.sum(fit['errs'][sel, np.arange(len(sel))] * (1 if name == 'hand_cost' else 1)) / len(sel)),
            evaluated_query_rms_vs_dense=float(np.sqrt(np.mean(errs_v ** 2))),
            evaluated_query_max_vs_dense=float(np.max(np.abs(errs_v))),
            measured_query_ms=float(np.median(ts)),
            measured_query_min_ms=float(np.min(ts)),
            counters=last_c,
            mean_hand_cost_units=float(np.mean(np.asarray(hand_costs_order)[sel])),
            mean_calibrated_cost_units=float(np.mean(np.asarray(cal_costs_order)[sel])),
            predicted_calibrated_work_units_total=pred_cal_work,
            predicted_calibrated_work_units_per_field=float(pred_cal_work / max(1, last_c['field_evals'])),
        )
        log(f"selection {name}: counts={sel_results[name]['selected_counts']} "
                  f"raw={bytes2['raw_bytes']}B query={sel_results[name]['measured_query_ms']:.2f}ms "
                  f"rms={sel_results[name]['evaluated_query_rms_vs_dense']:.6f}")
    sel_results['calibrated_over_hand_measured_query_speedup'] = float(
        sel_results['hand_cost']['measured_query_ms'] / sel_results['calibrated_cost']['measured_query_ms'])
    sel_results['calibrated_over_hand_predicted_work_reduction'] = float(
        sel_results['hand_cost']['predicted_calibrated_work_units_total'] /
        sel_results['calibrated_cost']['predicted_calibrated_work_units_total'])
    sel_results['measured_time_ratio_calibrated_over_hand'] = float(
        sel_results['calibrated_cost']['measured_query_ms'] / sel_results['hand_cost']['measured_query_ms'])
    sel_results['raw_byte_reduction_pct'] = float(
        100.0 * (1.0 - sel_results['calibrated_cost']['raw_bytes'] / sel_results['hand_cost']['raw_bytes']))
    sel_results['setup'] = dict(
        target_err=TARGET_ERR, weights=dict(error=WEIGHTS_SPEED[0], storage=WEIGHTS_SPEED[1],
                                            eval=WEIGHTS_SPEED[2], memory=WEIGHTS_SPEED[3],
                                            boundary=WEIGHTS_SPEED[4]),
        hand_eval_cost_units=hand_costs_order,
        calibrated_eval_cost_units=cal_costs_order,
        leaves=int(len(fit['leaves'])),
        objective='SelfOptimizingBuilder-style J = wE*err/target + wS*bytes/256 + wC*evalCost/16 + wM*bytes/256 + wB*boundaryErr/target (speed preset weights)',
        note='Leaf corrections are fitted to residual from fixed inherited parent state; internal nodes remain quadratic; calibrated costs come from measured CPU/offline NumPy kernel timings anchored to quadratic=5.',
    )

    # ------------------------------------------------------------------
    # Compact cell/metadata byte accounting for main XDF hierarchy
    # ------------------------------------------------------------------
    log("quantizing main hierarchy and computing compact page/cell byte accounting")
    order_main = np.full(h['node_count'], 2, dtype=np.int32)
    q_main, step_main, deq_main = quantize_corr(h, order_main)
    bytes_main = xdf_byte_accounting(h, order_main, q_main, step_main)
    # accuracy after int16 quantization (per-cell step)
    val_q, ctr_q = eval_state(h, query_pts, corr_override=deq_main)
    err_q_quant = val_q - dense_q
    # surface accuracy after quantization
    val_s_q, _ = eval_state(h, surf_pts, corr_override=deq_main)
    err_s_quant = val_s_q - dense_s
    log(f"main XDF raw={bytes_main['raw_bytes']}B zlib={bytes_main['zlib_bytes']}B "
        f"bytes/node={bytes_main['bytes_per_node']:.2f} pages={bytes_main['pages']}")

    # Existing codec byte comparisons (from comparison.json)
    existing_bytes = {}
    for name in ['adaptive', 'self_optimizing', 'hybrid', 'symbol', 'block_transform',
                 'tensor_train', 'gpu_texture', 'neural_lod_mimic', 'none']:
        a = comp_by_name[name]
        node_count = ad['nodes'] if name == 'adaptive' else (so['nodes'] if name == 'self_optimizing'
                                                              else a.get('octreeNodeCount') or 0)
        existing_bytes[name] = dict(
            core_bytes=int(a['coreBytes']),
            stored_field_bytes=int(a['storedFieldBytes']),
            runtime_field_bytes=int(a['runtimeFieldBytes']),
            gpu_asset_buffers_bytes=int(a['gpuAssetBuffersBytes']),
            octree_bytes=int(a.get('octreeBytes') or 0),
            descriptor_bytes=int(a.get('descriptorBytes') or 0),
            adaptive_descriptor_bytes=int(a.get('adaptiveDescriptorBytes') or 0),
            adaptive_pool_bytes=int(a.get('adaptivePoolBytes') or 0),
            selfopt_model_bytes=int(a.get('selfOptModelBytes') or 0),
            node_count=int(node_count),
            bytes_per_node_runtime=(float(a['runtimeFieldBytes']) / node_count) if node_count else None,
            runtime_over_stored=(float(a['runtimeFieldBytes']) / a['storedFieldBytes']) if a['storedFieldBytes'] else None,
            finest_ray_ms_gpu=float(a['finestRayMs']),
            surface_rms=float(a['surfaceRms']),
            iou=float(a['iou']),
            lods=int(a['lods']),
        )
    xdf_bytes_summary = dict(
        nodes=bytes_main['nodes'], leaves=int(sum(h['leaf_counts'])),
        level_counts=h['level_counts'], pages=bytes_main['pages'],
        raw_bytes=bytes_main['raw_bytes'], zlib_bytes=bytes_main['zlib_bytes'],
        bytes_per_node=bytes_main['bytes_per_node'],
        breakdown_bytes=bytes_main['breakdown_bytes'],
        breakdown_pct={k: float(100.0 * v / bytes_main['raw_bytes']) for k, v in bytes_main['breakdown_bytes'].items()},
        quantization='per-cell int16 symmetric, float32 per-cell scale stored in 12-B cell record',
        accuracy_float=dict(query_rms=float(np.sqrt(np.mean(err_q**2))),
                            query_max=float(np.max(np.abs(err_q))),
                            surface_rms=float(np.sqrt(np.mean(err_s**2))),
                            surface_max=float(np.max(np.abs(err_s)))),
        accuracy_quantized=dict(query_rms=float(np.sqrt(np.mean(err_q_quant**2))),
                               query_max=float(np.max(np.abs(err_q_quant))),
                               surface_rms=float(np.sqrt(np.mean(err_s_quant**2))),
                               surface_max=float(np.max(np.abs(err_s_quant)))),
        layout=dict(global_header=32, level_header=16, page_header=16, page_presence_mask=8,
                    cell_record=12, page_directory_entry=8, coefficient_quant='int16 aligned 4B'),
    )

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    log("writing figures")
    plt.rcParams.update({'font.size': 9})
    # Figure 1: traversal comparison
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    q20 = query_bench['20000']
    r160 = ray_bench['160x120']
    ax = axes[0]
    labels = ['Point query\n(model/field)', 'Ray march 160x120\n(model/field)']
    state_vals = [q20['state']['counters']['model_evals'] / q20['state']['counters']['field_evals'],
                  r160['state']['counters']['model_evals'] / r160['state']['counters']['field_evals']]
    anc_vals = [q20['ancestor']['counters']['model_evals'] / q20['ancestor']['counters']['field_evals'],
                r160['ancestor']['counters']['model_evals'] / r160['ancestor']['counters']['field_evals']]
    xp = np.arange(len(labels)); w = 0.35
    ax.bar(xp - w / 2, state_vals, w, label='state-carrying', color='#2b8cbe')
    ax.bar(xp + w / 2, anc_vals, w, label='ancestor re-eval', color='#d95f0e')
    for i in range(len(labels)):
        ax.text(xp[i] - w / 2, state_vals[i] + 0.4, f'{state_vals[i]:.2f}', ha='center', fontsize=8)
        ax.text(xp[i] + w / 2, anc_vals[i] + 0.4, f'{anc_vals[i]:.2f}', ha='center', fontsize=8)
    ax.set_xticks(xp); ax.set_xticklabels(labels); ax.set_ylabel('model evals per field eval')
    ax.set_title('(a) Model work per field evaluation'); ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3)
    ax = axes[1]
    cats = ['query 20k', 'ray 96x72', 'ray 160x120']
    st_ms = [q20['state']['median_ms'], ray_bench['96x72']['state']['median_ms'], r160['state']['median_ms']]
    an_ms = [q20['ancestor']['median_ms'], ray_bench['96x72']['ancestor']['median_ms'], r160['ancestor']['median_ms']]
    xp = np.arange(len(cats)); w = 0.35
    ax.bar(xp - w / 2, st_ms, w, label='state-carrying', color='#2b8cbe')
    ax.bar(xp + w / 2, an_ms, w, label='ancestor re-eval', color='#d95f0e')
    for i in range(len(cats)):
        ax.text(xp[i] - w / 2, st_ms[i] * 1.02, f'{st_ms[i]:.1f}', ha='center', fontsize=8)
        ax.text(xp[i] + w / 2, an_ms[i] * 1.02, f'{an_ms[i]:.1f}', ha='center', fontsize=8)
    ax.set_xticks(xp); ax.set_xticklabels(cats); ax.set_ylabel('measured CPU ms (offline prototype)')
    ax.set_title('(b) Measured CPU time'); ax.set_yscale('log'); ax.grid(axis='y', alpha=0.3); ax.legend(fontsize=8)
    ax = axes[2]
    depths = np.arange(1, 7)
    ax.plot(depths, depths, 'o-', label=r'state-carrying $O(D)$', color='#2b8cbe')
    ax.plot(depths, depths * (depths + 1) / 2, 's-', label=r'ancestor re-eval $O(D^2)$', color='#d95f0e')
    mean_d = q20['state']['counters']['mean_depth']
    ax.axvline(mean_d, color='gray', ls='--', lw=1)
    ax.text(mean_d + 0.1, 2, f'mean path\n{mean_d:.2f} nodes', fontsize=8, color='gray')
    ax.set_xlabel('path nodes / depth'); ax.set_ylabel('model evals per field query')
    ax.set_title('(c) Traversal complexity'); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle('XDF prototype: state-carrying traversal vs ancestor re-evaluation (CPU/offline, not GPU)', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / 'xdf_traversal.png', dpi=150)
    plt.close(fig)

    # Figure 2: cost model calibration
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    ax = axes[0]
    fam_labels = ['constant', 'linear', 'quadratic\n(=5 anchor)', 'spectral K8', 'trilinear']
    fam_keys = ['constant', 'linear', 'quadratic', 'spectral K8', 'trilinear']
    hand_map = {'constant': 1.0, 'linear': 2.0, 'quadratic': 5.0, 'spectral K8': 21.0, 'trilinear': 12.0}
    cal_map = {'constant': calibrated_units['constant'], 'linear': calibrated_units['linear'],
               'quadratic': 5.0, 'spectral K8': calibrated_units['spectral'],
               'trilinear': calibrated_units['trilinear']}
    xp = np.arange(len(fam_labels)); w = 0.36
    ax.bar(xp - w / 2, [hand_map[k] for k in fam_keys], w, label='hand evalCost (source)', color='#d95f0e')
    ax.bar(xp + w / 2, [cal_map[k] for k in fam_keys], w, label='calibrated CPU units', color='#2b8cbe')
    ax.set_xticks(xp); ax.set_xticklabels(fam_labels, fontsize=7.5)
    ax.set_ylabel('relative eval cost units (quadratic = 5)')
    ax.set_title('(a) Hand constants vs measured kernel cost'); ax.legend(fontsize=7.5); ax.grid(axis='y', alpha=0.3)
    ax = axes[1]
    pred_tr = np.array([r['loo_pred_ms'] for r in cost_fit['traversal_model']['loo']])
    meas_tr = np.array([r['measured_ms'] for r in cost_fit['traversal_model']['loo']])
    names_tr = [r['name'] for r in cost_fit['traversal_model']['loo']]
    ax.scatter(meas_tr, pred_tr, color='#2b8cbe', s=35, zorder=3)
    lim = [min(meas_tr.min(), pred_tr.min()) * 0.8, max(meas_tr.max(), pred_tr.max()) * 1.2]
    ax.plot(lim, lim, 'k--', lw=1, label='1:1')
    for xi, yi, nm in zip(meas_tr, pred_tr, names_tr):
        ax.annotate(nm.replace('query_', 'q').replace('ray_', 'r'), (xi, yi), fontsize=6, alpha=0.7)
    ax.set_xlabel('measured CPU ms (leave-one-out)'); ax.set_ylabel('predicted CPU ms')
    ax.set_title(f"(b) Traversal/ray cost model (R2={cost_fit['traversal_model']['r2']:.3f})")
    ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
    ax = axes[2]
    per_family = list(so['families'].keys())
    hand_f = [so['families'][k]['hand_eval_cost_mean'] for k in per_family]
    cal_f = []
    for k in per_family:
        fm = {'constant': 'constant', 'linear': 'linear', 'quadratic': 'quadratic', 'spectral': 'spectral',
              'wavelet_trilinear': 'trilinear', 'primitive': 'quadratic', 'expression': 'quadratic',
              'composed': 'quadratic'}.get(k, 'quadratic')
        cal_f.append(calibrated_units[fm])
    xp = np.arange(len(per_family)); w = 0.36
    ax.bar(xp - w / 2, hand_f, w, label='hand evalCost', color='#d95f0e')
    ax.bar(xp + w / 2, cal_f, w, label='calibrated units', color='#2b8cbe')
    ax.set_xticks(xp); ax.set_xticklabels(per_family, rotation=35, ha='right', fontsize=7)
    ax.set_yscale('log'); ax.set_ylabel('mean per-node cost units')
    ax.set_title('(c) self_optimizing encoded nodes by family')
    ax.legend(fontsize=7); ax.grid(axis='y', alpha=0.3)
    fig.suptitle('XDF prototype: execution-cost model calibrated from measured CPU kernel timings (offline surrogate)', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / 'xdf_cost_model.png', dpi=150)
    plt.close(fig)

    # Figure 3: byte accounting
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    ax = axes[0]
    comp_names = ['adaptive', 'self_optimizing', 'symbol', 'block_transform', 'tensor_train', 'neural_lod_mimic']
    xs = np.arange(len(comp_names))
    disk_b = [existing_bytes[n]['stored_field_bytes'] / 1024.0 for n in comp_names]
    run_b = [existing_bytes[n]['runtime_field_bytes'] / 1024.0 for n in comp_names]
    ax.bar(xs - 0.2, disk_b, 0.38, label='existing stored/disk KB', color='#9ecae1')
    ax.bar(xs + 0.2, run_b, 0.38, label='existing runtime KB', color='#d95f0e')
    ax.axhline(bytes_main['raw_bytes'] / 1024.0, color='#2b8cbe', ls='--', lw=1.6,
               label=f"XDF prototype raw ({bytes_main['raw_bytes']/1024.0:.0f} KB)")
    ax.set_xticks(xs); ax.set_xticklabels(comp_names, rotation=25, ha='right', fontsize=7.5)
    ax.set_yscale('log'); ax.set_ylabel('KiB (log scale)')
    ax.set_title('(a) Existing codec payloads vs XDF prototype')
    ax.legend(fontsize=7); ax.grid(axis='y', alpha=0.3)
    ax = axes[1]
    bd = bytes_main['breakdown_bytes']
    keys = list(bd.keys())
    vals = [bd[k] / 1024.0 for k in keys]
    ax.barh(keys, vals, color='#2b8cbe')
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.01, i, f'{v:.1f} KB', va='center', fontsize=7.5)
    ax.set_xlabel('KiB'); ax.set_title('(b) XDF compact page/level byte breakdown')
    ax.grid(axis='x', alpha=0.3)
    ax = axes[2]
    exp_names = ['block_transform', 'tensor_train', 'predictive', 'self_optimizing', 'adaptive', 'symbol', 'XDF proto']
    # get predictive from comparison
    pred_a = comp_by_name['predictive']
    exp_vals = [existing_bytes[n]['runtime_over_stored'] for n in ['block_transform', 'tensor_train']] + \
               [pred_a['runtimeFieldBytes'] / pred_a['storedFieldBytes'],
                existing_bytes['self_optimizing']['runtime_over_stored'],
                existing_bytes['adaptive']['runtime_over_stored'],
                existing_bytes['symbol']['runtime_over_stored'],
                bytes_main['expansion_ratio']]
    colors = ['#d95f0e'] * 6 + ['#2b8cbe']
    ax.bar(exp_names, exp_vals, color=colors)
    for i, v in enumerate(exp_vals):
        ax.text(i, v * 1.04, f'{v:.2f}x', ha='center', fontsize=7.5)
    ax.set_ylabel('runtime / stored payload ratio')
    ax.set_title('(c) Disk -> runtime expansion (XDF uses raw/zlib)')
    ax.tick_params(axis='x', rotation=30, labelsize=7)
    ax.grid(axis='y', alpha=0.3)
    fig.suptitle('XDF prototype: compact cell/metadata byte accounting vs existing codecs', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / 'xdf_byte_accounting.png', dpi=150)
    plt.close(fig)

    # Figure 4: model selection experiment
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.0))
    ax = axes[0]
    ord_names = ['constant', 'linear', 'quadratic']
    xp = np.arange(3); w = 0.36
    hc = [sel_results['hand_cost']['selected_fraction'][o] * 100 for o in ord_names]
    cc = [sel_results['calibrated_cost']['selected_fraction'][o] * 100 for o in ord_names]
    ax.bar(xp - w / 2, hc, w, label='hand cost selection', color='#d95f0e')
    ax.bar(xp + w / 2, cc, w, label='calibrated cost selection', color='#2b8cbe')
    for i in range(3):
        ax.text(xp[i] - w / 2, hc[i] + 1, f'{hc[i]:.1f}%', ha='center', fontsize=7.5)
        ax.text(xp[i] + w / 2, cc[i] + 1, f'{cc[i]:.1f}%', ha='center', fontsize=7.5)
    ax.set_xticks(xp); ax.set_xticklabels(ord_names)
    ax.set_ylabel('% of leaves selected'); ax.set_title('(a) Selected leaf model order')
    ax.legend(fontsize=7.5); ax.grid(axis='y', alpha=0.3)
    ax = axes[1]
    metrics = ['measured query ms', 'raw bytes (KB)', 'query RMS x1e4']
    hvals = [sel_results['hand_cost']['measured_query_ms'],
             sel_results['hand_cost']['raw_bytes'] / 1024.0,
             sel_results['hand_cost']['evaluated_query_rms_vs_dense'] * 1e4]
    cvals = [sel_results['calibrated_cost']['measured_query_ms'],
             sel_results['calibrated_cost']['raw_bytes'] / 1024.0,
             sel_results['calibrated_cost']['evaluated_query_rms_vs_dense'] * 1e4]
    # normalize each to hand=100 for one comparison chart
    xp = np.arange(3)
    ax.bar(xp - w / 2, [100.0] * 3, w, label='hand cost selection (=100)', color='#d95f0e')
    ax.bar(xp + w / 2, [cvals[i] / hvals[i] * 100.0 for i in range(3)], w,
           label='calibrated selection', color='#2b8cbe')
    for i in range(3):
        ax.text(xp[i] + w / 2, cvals[i] / hvals[i] * 100.0 + 1.5,
                f'{cvals[i]/hvals[i]*100:.1f}', ha='center', fontsize=7.5)
    ax.set_xticks(xp); ax.set_xticklabels(metrics, fontsize=7)
    ax.set_ylabel('relative to hand-cost selection (100)')
    ax.set_title('(b) Trade-off on fixed rabbit leaves')
    ax.grid(axis='y', alpha=0.3); ax.legend(fontsize=7)
    ax = axes[2]
    # per-node cost comparison existing encoded payload totals (normalized to adaptive hand total=1)
    labels = ['hand cost\ntotal', 'calibrated\ncost total', 'GPU ray ms\n(measured)']
    # plot self_optimizing / adaptive so values > 1 are intuitive
    vals = [so['hand_eval_cost_total'] / ad['hand_eval_cost_total'],
            so['calibrated_units_total'] / ad['calibrated_units_total'],
            gpu_ref['self_optimizing']['finestRayMs'] / gpu_ref['adaptive']['finestRayMs']]
    ax.bar(labels, vals, color=['#d95f0e', '#2b8cbe', '#7b3294'])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.03, f'{v:.2f}x', ha='center', fontsize=8)
    ax.set_ylabel('self_optimizing / adaptive')
    ax.set_title('(c) Encoded payload cost totals vs measured GPU ms')
    ax.grid(axis='y', alpha=0.3)
    fig.suptitle('XDF prototype: calibrated selection vs current hand-cost encoded payloads (CPU prototype + GPU ref)', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / 'xdf_selection.png', dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Results JSON
    # ------------------------------------------------------------------
    figures = [
        'docs/report/figures/prototypes/xdf_traversal.png',
        'docs/report/figures/prototypes/xdf_cost_model.png',
        'docs/report/figures/prototypes/xdf_byte_accounting.png',
        'docs/report/figures/prototypes/xdf_selection.png',
    ]
    metrics = {
        'environment': {
            'kind': 'CPU/offline Python/NumPy standalone prototype',
            'python': sys.version.split()[0],
            'numpy': np.__version__,
            'reference_grid': 'assets/algorithms/none.sdfc FLDD dense 128^3 FP32 (decoded)',
            'domain_min': [float(x) for x in gmin],
            'domain_max': [float(x) for x in gmax],
            'mesh_or_grid_resolution': int(dim),
            'build_sec': float(h['build_sec']),
            'runtime_sec': None,
        },
        'hierarchy': {
            'type': 'sparse parent-predictive quadratic octree, additive inherited correction',
            'tolerance_max_validation_err': TOL_ERR,
            'max_depth': MAX_DEPTH,
            'nodes': int(h['node_count']),
            'leaves': int(sum(h['leaf_counts'])),
            'level_counts': [int(x) for x in h['level_counts']],
            'leaf_counts': [int(x) for x in h['leaf_counts']],
            'mean_local_model_coefficients': 10,
            'accuracy_float': dict(
                random_query_rms_vs_dense=float(np.sqrt(np.mean(err_q ** 2))),
                random_query_max_vs_dense=float(np.max(np.abs(err_q))),
                random_query_p99_abs_vs_dense=float(np.percentile(np.abs(err_q), 99)),
                surface_band_rms_vs_dense=float(np.sqrt(np.mean(err_s ** 2))),
                surface_band_max_vs_dense=float(np.max(np.abs(err_s))),
                surface_band_points=int(len(surf_pts)),
                query_points=int(len(query_pts)),
            ),
        },
        'traversal': {
            'label': 'CPU/offline measured prototype traversal (not GPU)',
            'state_carrying_vs_ancestor_reeval': {
                'point_queries': query_bench,
                'ray_march': ray_bench,
                'analytic_gradient_normal': normal_bench,
            },
        },
        'execution_cost_model': {
            'label': 'calibrated from measured CPU/offline kernel timings + traversal timings; GPU comparison data labelled separately',
            'microbenchmarks': mb,
            'calibrated_family_units_quadratic_eq_5': calibrated_units,
            'hand_eval_cost_constants_from_adaptive_selfopt_source': hand_units,
            'cost_model_fit': cost_fit,
            'existing_payload_comparison': existing_compare,
            'adaptive_encoded_payload': ad_pub,
            'self_optimizing_encoded_payload': so_pub,
            'gpu_reference_from_comparison_json': gpu_ref,
        },
        'model_selection': sel_results,
        'compact_byte_accounting': {
            'xdf_proto': xdf_bytes_summary,
            'existing_codecs_comparison_json': existing_bytes,
        },
    }
    notes = [
        'This is a standalone CPU/offline Python/NumPy prototype under tools/report_prototypes/xdf/; it does not modify or ship a GPU codec/shader and does not replace assets/algorithms/comparison.json.',
        'The rabbit reference grid is decoded directly from the existing none.sdfc FLDD dense 128^3 FP32 payload; all field accuracy numbers compare against its trilinear interpolation.',
        'State-carrying traversal evaluates each correction on the root->leaf path once and passes inherited state; ancestor re-evaluation mimics adaptive_field.glsl by recomputing absolute values via ancestor chains for every visited node.',
        'Cost-model kernel timings are measured CPU/offline NumPy timings; adaptive/self-optimizing hand evalCost values are parsed from the actual encoded FLDD descriptors in assets/algorithms/adaptive.sdfc and self_optimizing.sdfc, and GPU ray times are quoted from assets/algorithms/comparison.json and labelled GPU.',
        'Compact XDF byte accounting uses a concrete page layout (32-B global header, per-level 16-B header + sparse presence bitset, 4x4x4 cell pages with 16-B header + 8-B presence mask + 8-B page directory entry, 12-B cell record, 4-B-aligned int16 coefficient pool) and reports both raw runtime bytes and a zlib-compressed prototype stream.',
        'The model-selection experiment uses fixed leaves of the built hierarchy with const/linear/quadratic correction candidates and the source speed-preset weights/target error; selection differs slightly because measured CPU cost ratios differ from hand constants.',
    ]
    limitations = [
        'CPU/offline Python/NumPy timings do not measure GPU latency, warp divergence, register pressure, cache coalescing or hardware texture sampling; calibrated weights are an offline surrogate, not a RADV GPU calibration.',
        'The prototype hierarchy uses one canonical quadratic model family for traversal experiments and only fit-sample validation (27 fit points + 64 validation points per cell) for build error; it does not implement certified conservative bounds, sign classification, smooth midplane C1 blending, temporal LOD activation, or all XDF XIR/SPIR-V specialization paths.',
        'The ray marcher is a simple sphere tracer on the reference grid, not the repository GPU renderer; hit mask agreement is against dense trilinear marching with the same camera/eps/steps, not against repo GPU render baselines.',
        'The calibrated kernel microbenchmarks use synthetic coefficients in cache-resident NumPy arrays and Python/NumPy overhead; per-node cost mapping for existing adaptive/self_optimizing families not directly microbenchmarked (primitive/expression/composed/BC4/predictive details) is approximate proxy mapping and covers <4% of adaptive nodes and <0.2% of self_optimizing nodes.',
        'Compact byte accounting is a prototype serialization layout estimate; it does not include a full FLDD/CDEC container, CRC, loader validation, cold sections, or GPU SPIR-V payload metadata.',
        'Selection experiment uses one rabbit grid, one fixed hierarchy, one target error (0.004) and one objective preset (speed weights); results should be re-validated on multiple scenes, depths, tolerances, GPUs and actual renderer timings.',
    ]
    results = {
        'report': 'docs/EXECUTION_AWARE_COMPRESSION.md',
        'algorithm': 'XDF offline/CPU prototype: sparse parent-predictive local quadratic cell hierarchy, state-carrying traversal, calibrated execution-cost model, compact page/cell byte accounting',
        'status': 'completed_prototype',
        'code': 'tools/report_prototypes/xdf/xdf_prototype.py',
        'results_md': 'tools/report_prototypes/xdf/RESULTS.md',
        'metrics': metrics,
        'notes': notes,
        'figures': figures,
        'limitations': limitations,
        'runtime_sec': float(time.perf_counter() - t_start),
    }
    metrics['environment']['runtime_sec'] = results['runtime_sec']
    RESULTS_JSON.write_text(json.dumps(results, indent=2))
    log(f"wrote {RESULTS_JSON.relative_to(ROOT)} and 4 figures in {results['runtime_sec']:.1f}s")
    # print compact key results summary to stdout for reproducibility logs
    summary = {
        'nodes': int(h['node_count']), 'leaves': int(sum(h['leaf_counts'])),
        'query20k_state_ms': q20['state']['median_ms'],
        'query20k_ancestor_ms': q20['ancestor']['median_ms'],
        'query20k_model_eval_reduction': q20['model_eval_reduction'],
        'query20k_time_speedup': q20['time_speedup'],
        'ray160_state_ms': r160['state']['median_ms'],
        'ray160_ancestor_ms': r160['ancestor']['median_ms'],
        'ray160_model_eval_reduction': r160['model_eval_reduction'],
        'ray160_time_speedup': r160['time_speedup'],
        'normal_speedup': normal_bench['speedup'],
        'calibrated_units': calibrated_units,
        'xdf_raw_bytes': bytes_main['raw_bytes'], 'xdf_zlib_bytes': bytes_main['zlib_bytes'],
        'xdf_bytes_per_node': bytes_main['bytes_per_node'],
        'xdf_quant_surface_rms': xdf_bytes_summary['accuracy_quantized']['surface_rms'],
        'selection': {k: v for k, v in sel_results.items() if k in ['hand_cost', 'calibrated_cost']},
        'runtime_sec': results['runtime_sec'],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
