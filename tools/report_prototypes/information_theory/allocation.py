#!/usr/bin/env python3
"""Adaptive quantization and bit-allocation methods over grid blocks.

Computes local geometric importance from validation-only surface samples,
curvature proxy, field gradient and block quantization range, then allocates
per-block bit depths by uniform, curvature-feature, sensitivity-greedy,
error-budget or Lagrangian rate-distortion rules.  Bit-depth maps are encoded
inside the ITG1 payload metadata and counted in serialized bytes.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import metrics as ugr_metrics

DOMAIN_HALF = 0.62


def _block_index(P: np.ndarray, n: int, block: int) -> np.ndarray:
    nb = n // block
    u = np.clip((np.asarray(P, dtype=np.float64).reshape(-1, 3) + DOMAIN_HALF) / (2 * DOMAIN_HALF), 0, 1 - 1e-12)
    cell = np.floor(u * n).astype(np.int64)
    cell = np.clip(cell, 0, n - 1)
    return cell // block  # (M,3) in [0,nb)


def _block_ranges(grid: np.ndarray, block: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = grid.shape[0]; nb = n // block
    mins = np.zeros((nb, nb, nb)); maxs = np.zeros((nb, nb, nb)); ranges = np.zeros((nb, nb, nb))
    for bi in range(nb):
        for bj in range(nb):
            for bk in range(nb):
                sub = grid[bi * block:(bi + 1) * block, bj * block:(bj + 1) * block, bk * block:(bk + 1) * block]
                mn = float(np.min(sub)); mx = float(np.max(sub))
                mins[bi, bj, bk] = mn; maxs[bi, bj, bk] = mx
                ranges[bi, bj, bk] = max(mx - mn, 1e-12)
    return mins, maxs, ranges


def geometric_importance(split: Dict[str, Any], grid: np.ndarray, block: int = 4) -> Dict[str, Any]:
    """Validation-only local importance weights per quantization block."""
    n = grid.shape[0]; nb = n // block
    fn = split["_fn"]
    P = np.asarray(split["val"]["surface_P"], dtype=np.float64)
    curv = ugr_metrics.curvature_proxy(fn, P)
    # Normalize curvature robustly and combine with unit surface weight.
    cmed = float(np.median(curv)) if len(curv) else 1.0
    cscale = max(cmed, 1e-3)
    w_pts = 1.0 + 0.5 * np.clip(curv / (4.0 * cscale), 0.0, 4.0)
    bidx = _block_index(P, n, block)
    weights = np.full((nb, nb, nb), 0.01, dtype=np.float64)
    counts = np.zeros((nb, nb, nb), dtype=np.int64)
    for (bi, bj, bk), w in zip(bidx, w_pts):
        weights[bi, bj, bk] += float(w); counts[bi, bj, bk] += 1
    # Uniform near-surface probe points add small weight to blocks near surface.
    Pu = np.asarray(split["val"]["P"], dtype=np.float64)
    Vu = np.asarray(split["val"]["V"], dtype=np.float64)
    near = np.abs(Vu) < 0.12
    if np.any(near):
        bidx2 = _block_index(Pu[near], n, block)
        for (bi, bj, bk) in bidx2:
            weights[bi, bj, bk] += 0.05
    mins, maxs, ranges = _block_ranges(grid, block)
    # Encoder-side geometric importance from the input grid itself: proximity
    # to the zero set, local range and curvature proxy quantify how strongly a
    # quantization error in each block can perturb the surface / topology.
    eps = 1e-4
    G = np.zeros((n, n, n, 3), dtype=np.float64)
    for a in range(3):
        d = np.zeros((1, 1, 1, 3)); d[0, 0, 0, a] = 1.0
        G[..., a] = np.gradient(grid, axis=a)
    gn = np.linalg.norm(G, axis=-1)
    lap = np.zeros_like(grid)
    for a in range(3):
        lap += np.gradient(np.gradient(grid, axis=a), axis=a)
    curv_grid = np.abs(lap) / np.maximum(gn, 1e-4)
    for bi in range(nb):
        for bj in range(nb):
            for bk in range(nb):
                sl = (slice(bi * block, (bi + 1) * block),
                      slice(bj * block, (bj + 1) * block),
                      slice(bk * block, (bk + 1) * block))
                sub = grid[sl]; gsub = gn[sl]; csub = curv_grid[sl]
                d0 = float(np.min(np.abs(sub)))
                surf_w = 1.0 / (1.0 + (d0 / 0.06) ** 2)
                range_w = 1.0 + min(float(np.max(gsub)) / 0.8, 4.0)
                curv_w = 1.0 + min(float(np.mean(csub)) / 8.0, 4.0)
                weights[bi, bj, bk] += 10.0 * surf_w * range_w * curv_w
    w_flat = weights.reshape(-1)
    w_norm = w_flat / max(float(np.mean(w_flat)), 1e-12)
    return {"weights": weights, "weights_normalized": w_norm.reshape(nb, nb, nb),
            "counts": counts, "ranges": ranges, "mins": mins, "maxs": maxs,
            "block": block, "n": n, "nb": nb,
            "importance_summary": {"min": float(np.min(weights)), "max": float(np.max(weights)),
                                    "mean": float(np.mean(weights)),
                                    "blocks_with_surface": int(np.sum(counts > 0))}}


def quant_error_curve(ranges: np.ndarray, weights: np.ndarray, options: Sequence[int]) -> np.ndarray:
    """Estimated weighted MSE contribution per block for each bit option.

    Affine quantization with 2^b levels has step q=range/(2^b-1) and uniform
    quantization noise variance q^2/12; multiplied by the local importance.
    """
    r = np.asarray(ranges, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    err = np.zeros((len(options),) + r.shape, dtype=np.float64)
    for k, b in enumerate(options):
        lev = max((1 << int(b)) - 1, 1)
        err[k] = w * (r / lev) ** 2 / 12.0
    return err


def uniform_bits_map(nb: int, bits: int) -> np.ndarray:
    return np.full((nb, nb, nb), int(bits), dtype=np.int64)


def feature_bits_map(weights: np.ndarray, options: Sequence[int], target_mean_bits: float) -> np.ndarray:
    """Curvature/surface-density feature allocation with deterministic priority.

    Starts every block at the lowest option and raises the highest-importance
    blocks (priority = normalized weight / (number of raises already given + 1))
    until the mean bit depth reaches the requested target.
    """
    import heapq
    opts = sorted(int(x) for x in options)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    nblocks = len(w)
    cap = len(opts) - 1
    cur = np.zeros(nblocks, dtype=np.int64)
    total = float(opts[0] * nblocks)
    budget = float(target_mean_bits * nblocks)
    heap = []
    for i in range(nblocks):
        if cap > 0:
            heapq.heappush(heap, (-(w[i] / max(float(np.mean(w)), 1e-12) + 1e-9), 0, i))
    while total < budget - 1e-9 and heap:
        negp, steps, i = heapq.heappop(heap)
        db = opts[min(cur[i] + 1, cap)] - opts[cur[i]]
        if cur[i] + 1 > cap:
            continue
        if total + db > budget + 0.5 and cur[i] >= 0:
            # allow slight overshoot only if no exact match; continue trying smaller increments
            pass
        cur[i] += 1
        total += opts[cur[i]] - opts[cur[i] - 1]
        if cur[i] < cap:
            # priority decays with each raise for this block
            heapq.heappush(heap, (-(w[i] / max(float(np.mean(w)), 1e-12) + 1e-9) / (cur[i] + 1), cur[i], i))
    bits = np.asarray([opts[c] for c in cur], dtype=np.int64)
    return bits.reshape(weights.shape)


def greedy_sensitivity_bits(weights: np.ndarray, ranges: np.ndarray, options: Sequence[int],
                            target_mean_bits: float) -> np.ndarray:
    """Greedy allocation maximizing marginal error reduction per added bit."""
    opts = sorted(int(x) for x in options)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    r = np.asarray(ranges, dtype=np.float64).reshape(-1)
    nblocks = len(w)
    err = quant_error_curve(r, w, opts).reshape(len(opts), -1)
    cur = np.zeros(nblocks, dtype=np.int64)  # option index
    total_bits = float(opts[0] * nblocks)
    budget = float(target_mean_bits * nblocks)
    while total_bits < budget - 1e-9:
        best_gain = -1.0; best_block = -1; best_next = -1
        for i in range(nblocks):
            ci = cur[i]
            if ci + 1 >= len(opts):
                continue
            db = opts[ci + 1] - opts[ci]
            gain = (err[ci, i] - err[ci + 1, i]) / max(db, 1)
            if gain > best_gain:
                best_gain = gain; best_block = i; best_next = ci + 1
        if best_block < 0:
            break
        total_bits += opts[best_next] - opts[cur[best_block]]
        cur[best_block] = best_next
    bits = np.asarray([opts[c] for c in cur], dtype=np.int64)
    return bits.reshape(weights.shape)


def _block_bit_cost_est(bits_map: np.ndarray, block: int, n_bits_per_coeff: float = 1.0) -> float:
    return float(np.sum(bits_map) * (block ** 3) * n_bits_per_coeff)


def rd_optimal_bits(weights: np.ndarray, ranges: np.ndarray, options: Sequence[int],
                    lam: float, block: int = 4) -> Tuple[np.ndarray, float]:
    """Per-block discrete Lagrangian minimization D_i(b) + lambda*R_i(b)."""
    opts = sorted(int(x) for x in options)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    r = np.asarray(ranges, dtype=np.float64).reshape(-1)
    err = quant_error_curve(r, w, opts).reshape(len(opts), -1)
    coeffs = float(block ** 3)
    # rate in bits; lambda in 1/bit units
    obj = err + float(lam) * np.asarray(opts, dtype=np.float64)[:, None] * coeffs
    idx = np.argmin(obj, axis=0)
    bits = np.asarray([opts[i] for i in idx], dtype=np.int64).reshape(weights.shape)
    est_mse = float(np.mean(np.min(err, axis=0)))
    return bits, est_mse


def error_budget_bits(weights: np.ndarray, ranges: np.ndarray, options: Sequence[int],
                      target_weighted_mse: float) -> np.ndarray:
    """Choose bits minimizing count of added bits subject to estimated MSE budget."""
    opts = sorted(int(x) for x in options)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    r = np.asarray(ranges, dtype=np.float64).reshape(-1)
    err = quant_error_curve(r, w, opts).reshape(len(opts), -1)
    cur = np.zeros(len(w), dtype=np.int64)
    # current mean weighted error relative to block weights; target is in
    # normalized err units (caller sets from quant_error_curve statistics)
    while float(np.mean(err[cur, np.arange(len(w))])) > target_weighted_mse:
        best_gain = -1.0; best_i = -1; best_next = -1
        for i in range(len(w)):
            ci = cur[i]
            if ci + 1 >= len(opts):
                continue
            gain = err[ci, i] - err[ci + 1, i]
            if gain > best_gain:
                best_gain = gain; best_i = i; best_next = ci + 1
        if best_i < 0:
            break
        cur[best_i] = best_next
    bits = np.asarray([opts[c] for c in cur], dtype=np.int64)
    return bits.reshape(weights.shape)
