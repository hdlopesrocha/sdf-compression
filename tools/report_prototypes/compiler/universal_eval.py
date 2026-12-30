#!/usr/bin/env python3
"""Reference CPU evaluator with analytic value + gradient propagation for USIR."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from universal_ir import (Module, SCALAR, VEC3, SEM_EXACT_SDF, SEM_CONSERVATIVE_SDF,
                          SEM_ZERO_SET_IMPLICIT, SEM_APPROXIMATE_FIELD, SEM_SAMPLED_FIELD)

EPS = 1e-12
_GRID_CACHE: Dict[Tuple[str, str], np.ndarray] = {}


def _quat_matrix(q) -> np.ndarray:
    """Match field_primitives.quat_to_matrix convention: q=(x,y,z,w)."""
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


def _smin(a, b, k: float):
    if k <= 0.0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + h * (a - b) - k * h * (1.0 - h)


def _smin_deriv(a, b, k: float):
    """Return (val, dval/da, dval/db) for polynomial smooth min (subgradient outside band)."""
    if k <= 0.0:
        m = a <= b
        da = np.where(m, 1.0, 0.0)
        db = np.where(m, 0.0, 1.0)
        return np.minimum(a, b), da, db
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    val = b + h * (a - b) - k * h * (1.0 - h)
    da = h
    db = 1.0 - h
    return val, da, db


def wt1d(arr: np.ndarray) -> np.ndarray:
    """Normalized 1-D Walsh-Hadamard transform along last axis (symmetric inverse)."""
    a = np.asarray(arr, dtype=np.float64).copy()
    n = a.shape[-1]
    if n & (n - 1):
        raise ValueError("WHT length must be power of two")
    h = 1
    while h < n:
        a = a.reshape(*a.shape[:-1], n // (2 * h), 2, h)
        x = a[..., 0, :].copy()
        y = a[..., 1, :].copy()
        a[..., 0, :] = (x + y) / math.sqrt(2.0)
        a[..., 1, :] = (x - y) / math.sqrt(2.0)
        a = a.reshape(*a.shape[:-3], n)
        h *= 2
    return a


def wht3(grid: np.ndarray) -> np.ndarray:
    g = np.asarray(grid, dtype=np.float64)
    if g.ndim != 3 or len(set(g.shape)) != 1:
        raise ValueError("WHT3 expects cubic grid")
    # transform one axis at a time using moves
    t = np.moveaxis(g, 0, -1)
    t = wt1d(t)
    t = np.moveaxis(t, -1, 0)
    t = np.moveaxis(t, 1, -1)
    t = wt1d(t)
    t = np.moveaxis(t, -1, 1)
    t = np.moveaxis(t, 2, -1)
    t = wt1d(t)
    t = np.moveaxis(t, -1, 2)
    return t


def _tt_reconstruct(arrays: Dict[str, np.ndarray], meta: Dict[str, Any]) -> np.ndarray:
    cores_flat = np.asarray(arrays["cores"], dtype=np.float64)
    shape = tuple(int(v) for v in meta["shape"])
    ranks = [int(v) for v in meta["ranks"]]
    offs = [int(v) for v in meta["core_offsets"]]
    cores = []
    for i in range(len(shape)):
        sz = offs[i + 1] - offs[i]
        n = shape[i]
        r0, r1 = ranks[i], ranks[i + 1]
        if sz != r0 * n * r1:
            raise ValueError("TT core size mismatch")
        cores.append(cores_flat[offs[i]:offs[i + 1]].reshape(r0, n, r1))
    # contract left-to-right with middle axis kept
    T = cores[0]  # (1, n1, r1)
    T = np.tensordot(T, cores[1], axes=([2], [0]))  # (1, n1, n2, r2)
    T = np.tensordot(T, cores[2], axes=([3], [0]))  # (1, n1, n2, n3, 1)
    grid = T[0, :, :, :, 0]
    return np.asarray(grid, dtype=np.float64)


def _symbol_reconstruct(arrays: Dict[str, np.ndarray], meta: Dict[str, Any]) -> np.ndarray:
    dictionary = np.asarray(arrays["dictionary"], dtype=np.float64)
    bids = np.asarray(arrays["block_ids"], dtype=np.int64)
    if bids.ndim != 3:
        raise ValueError("block_ids must be (nb,nb,nb)")
    cbrt = int(round(dictionary.shape[1] ** (1.0 / 3.0)))
    if cbrt ** 3 != dictionary.shape[1]:
        raise ValueError("symbol dictionary block size not cubic")
    bdim = cbrt
    dict3 = dictionary.reshape(dictionary.shape[0], bdim, bdim, bdim)
    nb = bids.shape[0]
    if any(s != nb for s in bids.shape):
        raise ValueError("symbol block_ids must be cubic")
    dim = nb * bdim
    grid = np.zeros((dim, dim, dim), dtype=np.float64)
    # vectorized block fill: iterate over block cells
    bx, by, bz = np.meshgrid(np.arange(nb), np.arange(nb), np.arange(nb), indexing="ij")
    block_vals = dict3[bids]  # (nb,nb,nb,bdim,bdim,bdim)
    # reshape to (nb,bdim, nb,bdim, nb,bdim) then to (dim,dim,dim)
    g = block_vals.transpose(0, 3, 1, 4, 2, 5).reshape(dim, dim, dim)
    return np.asarray(g, dtype=np.float64)


def _grid_cache_key(module: Module, node_id: int, op: str, data_id: str) -> Tuple[str, str]:
    return (module.structural_hash() + f":{op}:{data_id}:{node_id}", data_id)


def get_reconstructed_grid(module: Module, node_id: int) -> np.ndarray:
    nd = module.nodes[node_id]
    did = nd.params[0]
    db = module.data[did]
    key = _grid_cache_key(module, node_id, nd.op, did)
    if key in _GRID_CACHE:
        return _GRID_CACHE[key]
    if nd.op in ("grid_sampled",):
        g = np.asarray(db.arrays["grid"], dtype=np.float64)
    elif nd.op == "wavelet_field":
        shape = tuple(int(v) for v in db.meta["shape"])
        n = int(np.prod(shape))
        full = np.zeros(n, dtype=np.float64)
        idx = np.asarray(db.arrays["indices"], dtype=np.int64)
        co = np.asarray(db.arrays["coeffs"], dtype=np.float64)
        if idx.size:
            full[idx] = co
        g = wht3(full.reshape(shape))
    elif nd.op == "tensor_field":
        g = _tt_reconstruct(db.arrays, db.meta)
    elif nd.op == "symbol_field":
        g = _symbol_reconstruct(db.arrays, db.meta)
    else:
        raise ValueError(f"{nd.op} is not a grid-backed field")
    _GRID_CACHE[key] = g
    return g


def _trilinear_with_grad(grid: np.ndarray, gmin, gmax, P: np.ndarray, want_grad: bool):
    dim = grid.shape[0]
    if grid.shape != (dim, dim, dim):
        raise ValueError("grid must be cubic for trilinear sampler")
    gmin = np.asarray(gmin, dtype=np.float64)
    gmax = np.asarray(gmax, dtype=np.float64)
    p = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    rel = (p - gmin[None, :]) / (gmax - gmin)[None, :]
    rel_c = np.clip(rel, 0.0, 1.0)
    fc = rel_c * float(dim - 1)
    i0 = np.clip(np.floor(fc).astype(np.int64), 0, dim - 2)
    t = np.clip(fc - i0, 0.0, 1.0)
    x, y, z = i0[:, 0], i0[:, 1], i0[:, 2]
    tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
    def at(dx, dy, dz):
        return grid[z + dz, y + dy, x + dx]
    c000 = at(0, 0, 0); c100 = at(1, 0, 0)
    c010 = at(0, 1, 0); c110 = at(1, 1, 0)
    c001 = at(0, 0, 1); c101 = at(1, 0, 1)
    c011 = at(0, 1, 1); c111 = at(1, 1, 1)
    c00 = c000 * (1 - tx) + c100 * tx
    c10 = c010 * (1 - tx) + c110 * tx
    c01 = c001 * (1 - tx) + c101 * tx
    c11 = c011 * (1 - tx) + c111 * tx
    c0 = c00 * (1 - ty) + c10 * ty
    c1 = c01 * (1 - ty) + c11 * ty
    val = c0 * (1 - tz) + c1 * tz
    if not want_grad:
        return val, None
    inv = 1.0 / (gmax - gmin)
    dfdx = ((c100 - c000) * (1 - ty) + (c110 - c010) * ty) * (1 - tz) + \
           ((c101 - c001) * (1 - ty) + (c111 - c011) * ty) * tz
    dfdy = (c010 - c000) * (1 - tx) * (1 - tz) + (c110 - c100) * tx * (1 - tz) + \
           (c011 - c001) * (1 - tx) * tz + (c111 - c101) * tx * tz
    dfdz = c1 - c0
    scale = np.array([(dim - 1) * inv[0], (dim - 1) * inv[1], (dim - 1) * inv[2]])
    grad = np.stack([dfdx * scale[0], dfdy * scale[1], dfdz * scale[2]], axis=1)
    # zero gradient where clamped outside domain (except inside boundary interval)
    inside = (rel >= 0.0) & (rel <= 1.0)
    grad *= inside.astype(np.float64)
    return val, grad


class EvalContext:
    def __init__(self, module: Module, want_grad: bool, lod: Optional[int] = None):
        self.module = module
        self.want_grad = bool(want_grad)
        self.lod = lod


def _eval_node(ctx: EvalContext, nid: int, P: np.ndarray, memo: Optional[Dict[int, Any]] = None,
               depth: int = 0) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if depth > 4096:
        raise RecursionError("USIR evaluation depth exceeded")
    if memo is not None and nid in memo:
        return memo[nid]
    mod = ctx.module
    nd = mod.nodes[nid]
    op = nd.op
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    N = P.shape[0]
    wg = ctx.want_grad
    res = None

    # helper to fetch child
    def ev(a: int):
        return _eval_node(ctx, a, P, memo, depth + 1)

    if op == "coord":
        val = P.copy()
        jac = np.broadcast_to(np.eye(3, dtype=np.float64), (N, 3, 3)).copy() if wg else None
        res = (val, jac)
    elif op == "vconst":
        val = np.tile(np.asarray(nd.params, dtype=np.float64), (N, 1))
        jac = np.zeros((N, 3, 3), dtype=np.float64) if wg else None
        res = (val, jac)
    elif op == "const":
        val = np.full(N, float(nd.params[0]), dtype=np.float64)
        g = np.zeros((N, 3), dtype=np.float64) if wg else None
        res = (val, g)
    elif op == "vec3":
        a, b, c = [ev(x) for x in nd.args]
        val = np.stack([a[0], b[0], c[0]], axis=1)
        if wg:
            jac = np.zeros((N, 3, 3), dtype=np.float64)
            jac[:, 0, :] = a[1]; jac[:, 1, :] = b[1]; jac[:, 2, :] = c[1]
        else:
            jac = None
        res = (val, jac)
    elif op in ("vadd", "vsub", "vmul"):
        a = ev(nd.args[0]); b = ev(nd.args[1])
        if op == "vadd":
            val = a[0] + b[0]
            jac = (a[1] + b[1]) if wg else None
        elif op == "vsub":
            val = a[0] - b[0]
            jac = (a[1] - b[1]) if wg else None
        else:
            val = a[0] * b[0]
            jac = None
            if wg:
                jac = a[1] * b[0][:, :, None] + a[0][:, :, None] * b[1]
        res = (val, jac)
    elif op == "vscale":
        a = ev(nd.args[0]); b = ev(nd.args[1])
        val = a[0] * b[0][:, None]
        if wg:
            jac = a[1] * b[0][:, None, None] + a[0][:, :, None] * b[1][:, None, :]
        else:
            jac = None
        res = (val, jac)
    elif op == "vneg":
        a = ev(nd.args[0])
        res = (-a[0], -a[1] if wg else None)
    elif op == "vdot":
        a = ev(nd.args[0]); b = ev(nd.args[1])
        val = np.sum(a[0] * b[0], axis=1)
        if wg:
            # grad = J_a^T b + J_b^T a
            g = np.einsum("nij,ni->nj", a[1], b[0]) + np.einsum("nij,ni->nj", b[1], a[0])
        else:
            g = None
        res = (val, g)
    elif op == "vlen":
        a = ev(nd.args[0])
        nrm = np.sqrt(np.maximum(np.sum(a[0] * a[0], axis=1), 1e-24))
        val = nrm
        if wg:
            g = np.einsum("nij,ni->nj", a[1], a[0] / nrm[:, None])
        else:
            g = None
        res = (val, g)
    elif op == "vcomp":
        a = ev(nd.args[0]); axis = int(nd.params[0])
        val = a[0][:, axis]
        g = a[1][:, axis, :] if wg else None
        res = (val, g)
    elif op == "translate":
        a = ev(nd.args[0]); t = np.asarray(nd.params, dtype=np.float64)
        val = a[0] - t[None, :]
        res = (val, a[1] if wg else None)
    elif op == "rotate":
        a = ev(nd.args[0]); R = _quat_matrix(nd.params)
        val = a[0] @ R
        # jac[n, comp, input] = d val_comp / d P_input = sum_j d a_j/dP_input * R[j,comp]
        jac = np.einsum("njk,ji->nik", a[1], R) if wg else None
        res = (val, jac)
    elif op == "scale_point":
        a = ev(nd.args[0]); s = np.asarray(nd.params, dtype=np.float64)
        val = a[0] / s[None, :]
        jac = a[1] / s[None, None, :] if wg else None
        res = (val, jac)
    elif op == "fold_x":
        a = ev(nd.args[0])
        val = a[0].copy(); val[:, 0] = np.abs(val[:, 0])
        if wg:
            jac = a[1].copy()
            jac[:, :, 0] *= np.where(a[0][:, 0] >= 0, 1.0, -1.0)[:, None]
        else:
            jac = None
        res = (val, jac)
    elif op == "mirror_point":
        a = ev(nd.args[0]); n = np.asarray(nd.params[:3], dtype=np.float64); d = float(nd.params[3])
        p = a[0]
        dot = p @ n - d
        val = p - 2.0 * dot[:, None] * n[None, :]
        if wg:
            # J' = J - 2 n (n^T J)
            if a[1] is not None:
                nj = np.einsum("i,nij->nj", n, a[1])
                jac = a[1] - 2.0 * n[None, :, None] * nj[:, None, :]
            else:
                # a is vec3 with no Jacobian support: coordinate transform direct
                jac = None
        else:
            jac = None
        res = (val, jac)
    elif op == "repeat_point":
        a = ev(nd.args[0]); per = np.asarray(nd.params, dtype=np.float64)
        p = a[0]
        k = np.round(p / per[None, :])
        val = p - k * per[None, :]
        jac = a[1] if wg else None
        res = (val, jac)
    elif op == "warp_twist":
        a = ev(nd.args[0]); c1, c2, c3, c5, tap = [float(v) for v in nd.params]
        p = a[0]; x, y, z = p[:, 0], p[:, 1], p[:, 2]
        theta = c1 * z + c2 * z * z + c3 * z ** 3 + c5 * z ** 5
        dth = c1 + 2 * c2 * z + 3 * c3 * z * z + 5 * c5 * z ** 4
        ct, st = np.cos(theta), np.sin(theta)
        u = ct * x + st * y
        v = -st * x + ct * y
        s = 1.0 / (1.0 + tap * z)
        val = np.stack([s * u, s * v, z], axis=1)
        if wg:
            # d(warp)/dp in row-vector convention mapping local p -> q
            Jm = np.zeros((N, 3, 3), dtype=np.float64)
            # du/dp
            du_dx = ct; du_dy = st; du_dz = dth * (-st * x + ct * y)  # dtheta*(-st*x+ct*y) = dtheta*v
            dv_dx = -st; dv_dy = ct; dv_dz = -dth * (ct * x + st * y)  # -dtheta*u
            ds_dz = -tap * s * s
            # qx = s*u; qy=s*v; qz=z
            Jm[:, 0, 0] = s * du_dx; Jm[:, 0, 1] = s * du_dy
            Jm[:, 0, 2] = s * du_dz + ds_dz * u
            Jm[:, 1, 0] = s * dv_dx; Jm[:, 1, 1] = s * dv_dy
            Jm[:, 1, 2] = s * dv_dz + ds_dz * v
            Jm[:, 2, 2] = 1.0
            jac = np.einsum("nij,njk->nik", Jm, a[1])
        else:
            jac = None
        res = (val, jac)

    # ---------------- analytical primitives ----------------
    elif op == "sphere":
        p = ev(nd.args[0])[0]; r = float(nd.params[0])
        nrm = np.sqrt(np.sum(p * p, axis=1))
        val = nrm - r
        if wg:
            pj = ev(nd.args[0])[1]
            g = np.einsum("nij,ni->nj", pj, p / np.maximum(nrm, 1e-24)[:, None])
        else:
            g = None
        res = (val, g)
    elif op == "ellipsoid":
        p = ev(nd.args[0])[0]; r = np.asarray(nd.params, dtype=np.float64)
        q = p / r[None, :]
        k0 = np.sqrt(np.sum(q * q, axis=1))
        w = p / (r * r)[None, :]
        k1 = np.sqrt(np.sum(w * w, axis=1))
        val = k0 * (k0 - 1.0) / np.maximum(k1, 1e-12)
        if wg:
            pj = ev(nd.args[0])[1]
            # dval/dp = ((2 k0 -1) dk0 k1 - (k0^2 - k0) dk1) / k1^2
            dk0 = p / ((r * r)[None, :] * np.maximum(k0, 1e-12)[:, None])
            dk1 = p / ((r ** 4)[None, :] * np.maximum(k1, 1e-12)[:, None])
            kk = np.maximum(k1, 1e-12)
            gl = (((2 * k0 - 1.0)[:, None] * dk0 * kk[:, None] -
                   (k0 * k0 - k0)[:, None] * dk1) / (kk * kk)[:, None])
            g = np.einsum("nij,ni->nj", pj, gl)
        else:
            g = None
        res = (val, g)
    elif op in ("box", "rounded_box"):
        p = ev(nd.args[0])[0]
        b = np.asarray(nd.params[:3], dtype=np.float64)
        r = float(nd.params[3]) if op == "rounded_box" else 0.0
        bb = b - r
        q = np.abs(p) - bb[None, :]
        outside = np.maximum(q, 0.0)
        outn = np.sqrt(np.sum(outside * outside, axis=1))
        mx = np.max(q, axis=1)
        val = outn + np.minimum(mx, 0.0) - r
        if wg:
            pj = ev(nd.args[0])[1]
            sgn = np.sign(p)
            gl = sgn * (outside / np.maximum(outn, 1e-24)[:, None])
            inside = mx < 0.0
            if np.any(inside):
                idx = np.argmax(q[inside], axis=1)
                rows = np.nonzero(inside)[0]
                gl[rows, :] = 0.0
                gl[rows, idx] = sgn[rows, idx]
            zero_out = (~inside) & (outn < 1e-12)
            if np.any(zero_out):
                idx = np.argmax(q[zero_out], axis=1)
                rows = np.nonzero(zero_out)[0]
                gl[rows, :] = 0.0
                gl[rows, idx] = sgn[rows, idx]
            g = np.einsum("nij,ni->nj", pj, gl)
        else:
            g = None
        res = (val, g)
    elif op == "capsule":
        p = ev(nd.args[0])[0]
        h, r = float(nd.params[0]), float(nd.params[1])
        py = np.clip(p[:, 2], -h, h)
        diff = p.copy(); diff[:, 2] = p[:, 2] - py
        nrm = np.sqrt(np.sum(diff * diff, axis=1))
        val = nrm - r
        if wg:
            pj = ev(nd.args[0])[1]
            gl = diff / np.maximum(nrm, 1e-24)[:, None]
            # only z component clamped; if |z|<=h diff_z=0
            g = np.einsum("nij,ni->nj", pj, gl)
        else:
            g = None
        res = (val, g)
    elif op == "cylinder":
        p = ev(nd.args[0])[0]
        r, h = float(nd.params[0]), float(nd.params[1])
        rad = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2)
        dx = rad - r; dy = np.abs(p[:, 2]) - h
        ox = np.maximum(dx, 0.0); oy = np.maximum(dy, 0.0)
        outn = np.sqrt(ox * ox + oy * oy)
        val = np.minimum(np.maximum(dx, dy), 0.0) + outn
        if wg:
            pj = ev(nd.args[0])[1]
            invr = np.where(rad > 1e-12, 1.0 / np.maximum(rad, 1e-12), 0.0)
            rx = p[:, 0] * invr; ry = p[:, 1] * invr
            sy = np.where(p[:, 2] >= 0, 1.0, -1.0)
            safe = np.where(outn > 1e-12, outn, 1.0)
            gl = np.zeros((N, 3), dtype=np.float64)
            gl[:, 0] = ox * rx / safe; gl[:, 1] = ox * ry / safe; gl[:, 2] = oy * sy / safe
            inside = np.maximum(dx, dy) < 0
            if np.any(inside):
                use_x = dx >= dy
                rows = np.nonzero(inside)[0]
                gl[rows, :] = 0.0
                ri = rows[use_x[inside]]
                gl[ri, 0] = rx[ri]; gl[ri, 1] = ry[ri]
                rj = rows[~use_x[inside]]
                gl[rj, 2] = sy[rj]
            zero = (outn < 1e-12) & ~inside
            if np.any(zero):
                rows = np.nonzero(zero)[0]
                # boundary: choose active axis
                use_x = dx[rows] >= dy[rows]
                gl[rows, :] = 0.0
                gl[rows[use_x], 0] = rx[rows[use_x]]; gl[rows[use_x], 1] = ry[rows[use_x]]
                gl[rows[~use_x], 2] = sy[rows[~use_x]]
            g = np.einsum("nij,ni->nj", pj, gl)
        else:
            g = None
        res = (val, g)
    elif op == "cone":
        p = ev(nd.args[0])[0]
        rb, rt, hh = [float(v) for v in nd.params]
        t_raw = (p[:, 2] + hh) / max(2.0 * hh, 1e-12)
        t = np.clip(t_raw, 0.0, 1.0)
        rr = rb + (rt - rb) * t
        rad = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2)
        dr = rad - rr
        dz = np.abs(p[:, 2]) - hh
        val = np.sqrt(np.maximum(dr, 0.0) ** 2 + np.maximum(dz, 0.0) ** 2) + \
              np.minimum(np.maximum(dr, dz), 0.0)
        if wg:
            pj = ev(nd.args[0])[1]
            invr = np.where(rad > 1e-12, 1.0 / np.maximum(rad, 1e-12), 0.0)
            rx = p[:, 0] * invr; ry = p[:, 1] * invr
            sy = np.where(p[:, 2] >= 0, 1.0, -1.0)
            dt_dz = 1.0 / max(2.0 * hh, 1e-12)
            dr_dx = rx; dr_dy = ry
            active_t = (t_raw > 0.0) & (t_raw < 1.0)
            dr_dz = np.where(active_t, -(rt - rb) * dt_dz, 0.0)
            ox = np.maximum(dr, 0.0); oz = np.maximum(dz, 0.0)
            outn = np.maximum(np.sqrt(ox * ox + oz * oz), 1e-24)
            gl = np.zeros((N, 3), dtype=np.float64)
            gl[:, 0] = ox * dr_dx / outn
            gl[:, 1] = ox * dr_dy / outn
            gl[:, 2] = (ox * dr_dz + oz * sy) / outn
            inside = np.maximum(dr, dz) < 0
            if np.any(inside):
                use_r = dr >= dz
                rows = np.nonzero(inside)[0]
                gl[rows, :] = 0.0
                rr_rows = rows[use_r[inside]]
                gl[rr_rows, 0] = rx[rr_rows]; gl[rr_rows, 1] = ry[rr_rows]; gl[rr_rows, 2] = dr_dz[rr_rows]
                rz_rows = rows[~use_r[inside]]
                gl[rz_rows, 2] = sy[rz_rows]
            g = np.einsum("nij,ni->nj", pj, gl)
        else:
            g = None
        res = (val, g)
    elif op == "torus":
        p = ev(nd.args[0])[0]
        R, r = float(nd.params[0]), float(nd.params[1])
        q2 = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2) - R
        q3 = np.sqrt(q2 * q2 + p[:, 2] ** 2)
        val = q3 - r
        if wg:
            pj = ev(nd.args[0])[1]
            rad = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2)
            invr = np.where(rad > 1e-12, 1.0 / np.maximum(rad, 1e-12), 0.0)
            gl = np.zeros((N, 3), dtype=np.float64)
            invq = np.where(q3 > 1e-12, 1.0 / np.maximum(q3, 1e-12), 0.0)
            gl[:, 0] = q2 * p[:, 0] * invr * invq
            gl[:, 1] = q2 * p[:, 1] * invr * invq
            gl[:, 2] = p[:, 2] * invq
            g = np.einsum("nij,ni->nj", pj, gl)
        else:
            g = None
        res = (val, g)
    elif op == "plane":
        p = ev(nd.args[0])[0]
        n = np.asarray(nd.params[:3], dtype=np.float64); d = float(nd.params[3])
        val = p @ n - d
        if wg:
            pj = ev(nd.args[0])[1]
            g = np.einsum("nij,i->nj", pj, n)
        else:
            g = None
        res = (val, g)
    # ---------------- scalar arithmetic / CSG ----------------
    elif op in ("add", "sub", "mul", "div", "min", "max"):
        a = ev(nd.args[0]); b = ev(nd.args[1])
        av, bv = a[0], b[0]
        if op == "add":
            val = av + bv; g = (a[1] + b[1]) if wg else None
        elif op == "sub":
            val = av - bv; g = (a[1] - b[1]) if wg else None
        elif op == "mul":
            val = av * bv
            g = (a[1] * bv[:, None] + b[1] * av[:, None]) if wg else None
        elif op == "div":
            val = av / np.maximum(bv, 1e-12)
            if wg:
                g = (a[1] * bv[:, None] - b[1] * av[:, None]) / np.maximum(bv, 1e-12)[:, None] ** 2
            else:
                g = None
        elif op == "min":
            m = av <= bv
            val = np.minimum(av, bv)
            if wg:
                g = np.where(m[:, None], a[1], b[1])
            else:
                g = None
        else:
            m = av >= bv
            val = np.maximum(av, bv)
            if wg:
                g = np.where(m[:, None], a[1], b[1])
            else:
                g = None
        res = (val, g)
    elif op == "neg":
        a = ev(nd.args[0]); res = (-a[0], -a[1] if wg else None)
    elif op == "abs":
        a = ev(nd.args[0]); s = np.where(a[0] >= 0, 1.0, -1.0)
        res = (np.abs(a[0]), a[1] * s[:, None] if wg else None)
    elif op == "sqrt":
        a = ev(nd.args[0]); s = np.sqrt(np.maximum(a[0], 0.0))
        g = a[1] / (2.0 * np.maximum(s, 1e-12)[:, None]) if wg else None
        res = (s, g)
    elif op == "exp":
        a = ev(nd.args[0])
        try:
            e = np.exp(np.clip(a[0], -60.0, 60.0))
        except Exception:
            e = np.exp(a[0])
        res = (e, a[1] * e[:, None] if wg else None)
    elif op == "tanh":
        a = ev(nd.args[0]); t = np.tanh(a[0])
        res = (t, a[1] * (1.0 - t * t)[:, None] if wg else None)
    elif op == "sign":
        a = ev(nd.args[0]); res = (np.sign(a[0]), np.zeros((N, 3)) if wg else None)
    elif op == "clamp":
        a = ev(nd.args[0]); lo, hi = float(nd.params[0]), float(nd.params[1])
        val = np.clip(a[0], lo, hi)
        if wg:
            mask = ((a[0] > lo) & (a[0] < hi)).astype(np.float64)
            g = a[1] * mask[:, None]
        else:
            g = None
        res = (val, g)
    elif op == "offset":
        a = ev(nd.args[0]); res = (a[0] + float(nd.params[0]), a[1] if wg else None)
    elif op == "scale_bias":
        a = ev(nd.args[0]); sc, bi = float(nd.params[0]), float(nd.params[1])
        res = (a[0] * sc + bi, a[1] * sc if wg else None)
    elif op in ("union", "intersect", "subtract"):
        a = ev(nd.args[0]); b = ev(nd.args[1])
        av, bv = a[0], b[0]
        if op == "union":
            m = av <= bv; val = np.minimum(av, bv)
            g = np.where(m[:, None], a[1], b[1]) if wg else None
        elif op == "intersect":
            m = av >= bv; val = np.maximum(av, bv)
            g = np.where(m[:, None], a[1], b[1]) if wg else None
        else:
            m = av >= -bv; val = np.maximum(av, -bv)
            if wg:
                g = np.where(m[:, None], a[1], -b[1])
            else:
                g = None
        res = (val, g)
    elif op in ("smooth_union", "smooth_intersect", "smooth_subtract"):
        a = ev(nd.args[0]); b = ev(nd.args[1]); k = float(nd.params[0])
        if op == "smooth_union":
            val, da, db = _smin_deriv(a[0], b[0], k)
            g = (a[1] * da[:, None] + b[1] * db[:, None]) if wg else None
        elif op == "smooth_intersect":
            val, da, db = _smin_deriv(-a[0], -b[0], k)
            val = -val
            # d(-smin(-a,-b))/da = +da, /db = +db
            g = (a[1] * da[:, None] + b[1] * db[:, None]) if wg else None
        else:
            val, da, db = _smin_deriv(-a[0], b[0], k)
            val = -val
            # d(-smin(-a,b))/da = +da, /db = -db
            g = (a[1] * da[:, None] - b[1] * db[:, None]) if wg else None
        res = (val, g)
    elif op == "residual":
        a = ev(nd.args[0]); b = ev(nd.args[1])
        if nd.params[0] == "add":
            val = a[0] + b[0]; g = (a[1] + b[1]) if wg else None
        else:
            val = a[0] * (1.0 + b[0])
            g = (a[1] * (1.0 + b[0])[:, None] + b[1] * a[0][:, None]) if wg else None
        res = (val, g)
    elif op == "gradient":
        gctx = EvalContext(mod, True, ctx.lod)
        a = _eval_node(gctx, nd.args[0], P, None, depth + 1)
        val = a[1].copy() if a[1] is not None else np.zeros((N, 3))
        jac = np.zeros((N, 3, 3)) if wg else None
        res = (val, jac)
    elif op == "poly":
        p, pj = ev(nd.args[0])
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        val = np.zeros(N, dtype=np.float64)
        gx = np.zeros(N, dtype=np.float64); gy = np.zeros(N, dtype=np.float64); gz = np.zeros(N, dtype=np.float64)
        for i, j, k, c in nd.params[0]:
            term = np.full(N, float(c))
            if i: term *= x ** i
            if j: term *= y ** j
            if k: term *= z ** k
            val += term
            if wg:
                if i:
                    tx = float(c) * i * (x ** (i - 1))
                    if j: tx *= y ** j
                    if k: tx *= z ** k
                    gx += tx
                if j:
                    ty = float(c) * j * (y ** (j - 1))
                    if i: ty *= x ** i
                    if k: ty *= z ** k
                    gy += ty
                if k:
                    tz = float(c) * k * (z ** (k - 1))
                    if i: tz *= x ** i
                    if j: tz *= y ** j
                    gz += tz
        if wg:
            gl = np.stack([gx, gy, gz], axis=1)
            g = np.einsum("nij,ni->nj", pj, gl)
        else:
            g = None
        res = (val, g)
    elif op == "repeat_union":
        offsets = nd.params[0]
        vals = []; grads = []
        for off in offsets:
            o = np.asarray(off, dtype=np.float64)
            sub = _eval_node(ctx, nd.args[0], P - o[None, :], None, depth + 1)
            vals.append(sub[0]); grads.append(sub[1])
        V = np.stack(vals, axis=1)
        idx = np.argmin(V, axis=1)
        val = V[np.arange(N), idx]
        if wg:
            G = np.stack(grads, axis=1)
            g = G[np.arange(N), idx]
        else:
            g = None
        res = (val, g)
    elif op == "symmetry_union":
        n = np.asarray(nd.params[:3], dtype=np.float64); d = float(nd.params[3])
        dot = P @ n - d
        Pm = P - 2.0 * dot[:, None] * n[None, :]
        a = ev(nd.args[0])
        b = _eval_node(ctx, nd.args[0], Pm, None, depth + 1)
        m = a[0] <= b[0]
        val = np.where(m, a[0], b[0])
        if wg:
            # gradient of mirrored child is Q^T grad; reflection matrix Q = I - 2 n n^T
            gb = b[1] - 2.0 * (b[1] @ n)[:, None] * n[None, :]
            g = np.where(m[:, None], a[1], gb)
        else:
            g = None
        res = (val, g)
    # ---------------- data-backed field families ----------------
    elif op == "rbf_field":
        db = mod.data[nd.params[0]]
        centers = np.asarray(db.arrays["centers"], dtype=np.float64)
        weights = np.asarray(db.arrays["weights"], dtype=np.float64)
        eps = float(db.meta.get("epsilon", 1.0))
        # broadcast (N,M,3)
        diff = P[:, None, :] - centers[None, :, :]
        r2 = np.sum(diff * diff, axis=2)
        E = np.exp(-(eps * eps) * r2)
        val = E @ weights
        if wg:
            # grad = sum_i w_i * (-2 eps^2) * diff_i * E_i
            g = np.einsum("nm,nmj,m->nj", E, diff, weights) * (-2.0 * eps * eps)
        else:
            g = None
        res = (val, g)
    elif op in ("grid_sampled", "wavelet_field", "symbol_field", "tensor_field"):
        db = mod.data[nd.params[0]]
        grid = get_reconstructed_grid(mod, nid)
        val, g = _trilinear_with_grad(grid, db.arrays["gmin"], db.arrays["gmax"], P, wg)
        res = (val, g)
    elif op == "region_field":
        db = mod.data[nd.params[0]]
        center = np.asarray(db.arrays["center"], dtype=np.float64)
        half = np.asarray(db.arrays["half"], dtype=np.float64)
        children = np.asarray(db.arrays["children"], dtype=np.int64)
        depth_arr = np.asarray(db.arrays["depth"], dtype=np.int64)
        basis = np.asarray(db.arrays["basis"], dtype=np.int64)
        coeff = np.asarray(db.arrays["coeff"], dtype=np.float64)
        cutoff = ctx.lod
        val = np.zeros(N, dtype=np.float64)
        grad = np.zeros((N, 3), dtype=np.float64) if wg else None
        # Region fields are defined over their root box and extended constantly
        # outside it (matching the generated GLSL clamp); this avoids arbitrary
        # quadratic extrapolation when a ray starts outside the supported domain.
        root_lo = center[0] - half[0]
        root_hi = center[0] + half[0]
        Pq = np.clip(P, root_lo[None, :], root_hi[None, :])
        outside_q = np.any(np.abs(P - Pq) > 0.0, axis=1)

        def model_eval(node_idx: int, idxs: np.ndarray):
            if idxs.size == 0:
                return
            c = center[node_idx]; h = np.maximum(half[node_idx], 1e-12)
            u = (Pq[idxs] - c[None, :]) / h[None, :]
            ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
            b = int(basis[node_idx]); co = coeff[node_idx]
            if b == 0:
                vv = np.full(idxs.size, co[0])
                gl = np.zeros((idxs.size, 3))
            elif b == 1:
                vv = co[0] + co[1] * ux + co[2] * uy + co[3] * uz
                gl = np.tile(np.array([co[1], co[2], co[3]]), (idxs.size, 1)) / h[None, :]
            elif b == 2:
                vv = (co[0] + co[1] * ux + co[2] * uy + co[3] * uz +
                      co[4] * ux * ux + co[5] * ux * uy + co[6] * ux * uz +
                      co[7] * uy * uy + co[8] * uy * uz + co[9] * uz * uz)
                glx = co[1] + 2 * co[4] * ux + co[5] * uy + co[6] * uz
                gly = co[2] + co[5] * ux + 2 * co[7] * uy + co[8] * uz
                glz = co[3] + co[6] * ux + co[8] * uy + 2 * co[9] * uz
                gl = np.stack([glx, gly, glz], axis=1) / h[None, :]
            else:
                raise ValueError(f"unsupported region basis {b}")
            val[idxs] = vv
            if wg:
                gl[outside_q[idxs]] = 0.0
                grad[idxs] = gl

        stack = [(0, np.arange(N, dtype=np.int64))]
        while stack:
            node_idx, idxs = stack.pop()
            if idxs.size == 0:
                continue
            if (cutoff is not None and int(depth_arr[node_idx]) >= int(cutoff)) or np.all(children[node_idx] < 0):
                model_eval(node_idx, idxs)
                continue
            rel = Pq[idxs] - center[node_idx][None, :]
            octant = ((rel[:, 0] >= 0).astype(np.int64) |
                      ((rel[:, 1] >= 0).astype(np.int64) << 1) |
                      ((rel[:, 2] >= 0).astype(np.int64) << 2))
            assigned = np.zeros(idxs.size, dtype=bool)
            any_child = False
            for code in range(8):
                ci = int(children[node_idx, code])
                if ci < 0:
                    continue
                any_child = True
                m = octant == code
                if np.any(m):
                    stack.append((ci, idxs[m]))
                    assigned |= m
            if not any_child:
                model_eval(node_idx, idxs)
            elif not np.all(assigned):
                # shouldn't happen with complete octree; evaluate current node model fallback
                rem = idxs[~assigned]
                model_eval(node_idx, rem)
        res = (val, grad if wg else None)
    else:
        raise ValueError(f"unsupported op {op}")

    if memo is not None:
        memo[nid] = res
    return res


def evaluate(module: Module, points: np.ndarray, root: Optional[str] = "field",
             node_id: Optional[int] = None, want_grad: bool = False,
             lod: Optional[int] = None) -> Any:
    """Evaluate a scalar/vec3 USIR root at points (N,3).

    Returns values array (N,) or (N,3); if want_grad:
      scalar root -> (values, grads[N,3])
      vec3 root   -> (values, jacobians[N,3,3]).
    """
    if node_id is None:
        if root not in module.roots:
            raise KeyError(root)
        node_id = module.roots[root]
    nd = module.nodes[node_id]
    P = np.asarray(points, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3:
        raise ValueError("points must be (N,3)")
    if not np.all(np.isfinite(P)):
        raise ValueError("non-finite query points")
    ctx = EvalContext(module, want_grad=want_grad, lod=lod)
    val, aux = _eval_node(ctx, node_id, P)
    if want_grad:
        return val, aux
    return val


def evaluate_gradient(module: Module, points: np.ndarray, root: str = "field",
                      lod: Optional[int] = None) -> np.ndarray:
    res = evaluate(module, points, root=root, want_grad=True, lod=lod)
    if isinstance(res, tuple):
        return res[1]
    raise ValueError("no gradient")


def evaluate_fd_gradient(module: Module, points: np.ndarray, root: str = "field",
                         eps: float = 1e-5, lod: Optional[int] = None) -> np.ndarray:
    P = np.asarray(points, dtype=np.float64)
    g = np.zeros_like(P)
    for j in range(3):
        d = np.zeros(3); d[j] = eps
        fp = evaluate(module, P + d[None, :], root=root, lod=lod)
        fm = evaluate(module, P - d[None, :], root=root, lod=lod)
        g[:, j] = (fp - fm) / (2 * eps)
    return g


def module_field_fn(module: Module, root: str = "field", lod: Optional[int] = None):
    def fn(P):
        return evaluate(module, P, root=root, lod=lod)
    return fn
