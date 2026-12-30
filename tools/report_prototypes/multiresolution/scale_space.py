#!/usr/bin/env python3
"""Scale-space analysis for signed distance fields and implicit geometry.

Computes separable Gaussian smoothing of sampled fields at several scales and
measures band energy, gradient/curvature variation, surface-band detail
density and the separate topology/sign effects of smoothing.  Smoothing an SDF
is treated as a geometric probe, never as a certified distance-preserving or
topology-preserving operation.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np

import geometry_analysis as ga

SCALES_CELLS = (0.0, 1.0, 2.0, 4.0)
GRID_R = 21


def _gaussian_kernel(sigma_cells: float):
    if sigma_cells <= 1e-9:
        return np.array([1.0], dtype=np.float64)
    radius = max(1, int(math.ceil(4.0 * sigma_cells)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_cells) ** 2)
    return k / k.sum()


def blur_separable(vol: np.ndarray, sigma_cells: float) -> np.ndarray:
    if sigma_cells <= 1e-9:
        return vol.copy()
    k = _gaussian_kernel(sigma_cells)
    r = len(k) // 2
    out = vol.astype(np.float64, copy=True)
    for axis in range(3):
        pad = [(0, 0)] * 3
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        for i, w in enumerate(k):
            sl = [slice(None)] * 3
            sl[axis] = slice(i, i + out.shape[axis])
            acc += w * p[tuple(sl)]
        out = acc
    return out


def _components(occ: np.ndarray) -> int:
    dims = occ.shape
    seen = np.zeros(dims, dtype=bool)
    count = 0
    from collections import deque
    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                if occ[i, j, k] and not seen[i, j, k]:
                    count += 1
                    q = deque([(i, j, k)])
                    seen[i, j, k] = True
                    while q:
                        x, y, z = q.popleft()
                        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                            nx, ny, nz = x + dx, y + dy, z + dz
                            if 0 <= nx < dims[0] and 0 <= ny < dims[1] and 0 <= nz < dims[2]:
                                if occ[nx, ny, nz] and not seen[nx, ny, nz]:
                                    seen[nx, ny, nz] = True
                                    q.append((nx, ny, nz))
    return count


def _gradient_grid(vol: np.ndarray, spacing: float) -> np.ndarray:
    g = np.zeros(vol.shape + (3,), dtype=np.float64)
    g[1:-1, :, :, 0] = (vol[2:, :, :] - vol[:-2, :, :]) / (2.0 * spacing)
    g[:, 1:-1, :, 1] = (vol[:, 2:, :] - vol[:, :-2, :]) / (2.0 * spacing)
    g[:, :, 1:-1, 2] = (vol[:, :, 2:] - vol[:, :, :-2]) / (2.0 * spacing)
    return g


def _lap_grid(vol: np.ndarray, spacing: float) -> np.ndarray:
    lap = np.zeros_like(vol)
    inv = 1.0 / (spacing * spacing)
    lap[1:-1, 1:-1, 1:-1] = (
        vol[2:, 1:-1, 1:-1] + vol[:-2, 1:-1, 1:-1]
        + vol[1:-1, 2:, 1:-1] + vol[1:-1, :-2, 1:-1]
        + vol[1:-1, 1:-1, 2:] + vol[1:-1, 1:-1, :-2]
        - 6.0 * vol[1:-1, 1:-1, 1:-1]
    ) * inv
    return lap


def analyze_scale_space(shape: ga.Shape, resolution: int = GRID_R,
                         scales_cells: Sequence[float] = SCALES_CELLS) -> Dict[str, Any]:
    R = int(resolution)
    axes = np.linspace(-ga.MODEL_HALF, ga.MODEL_HALF, R)
    spacing = float(axes[1] - axes[0])
    X, Y, Z = np.meshgrid(axes, axes, axes, indexing="ij")
    points = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    f0 = shape.value(points).reshape(R, R, R)
    levels = []
    volumes = []
    for sig in scales_cells:
        vol = blur_separable(f0, float(sig))
        volumes.append(vol)
        grad = _gradient_grid(vol, spacing)
        gmag = np.linalg.norm(grad, axis=-1)
        lap = _lap_grid(vol, spacing)
        near = np.abs(f0) < 0.16
        sign_flip_fraction = float(np.mean((vol < 0.0) != (f0 < 0.0)))
        near_sign_flip = float(np.mean(((vol < 0.0) != (f0 < 0.0))[near])) if np.any(near) else 0.0
        comps = _components(vol < 0.0)
        levels.append({
            "sigma_cells": float(sig),
            "sigma_physical": float(sig * spacing),
            "grad_magnitude_mean": float(np.mean(gmag)),
            "grad_magnitude_near_surface": float(np.mean(gmag[near])) if np.any(near) else 0.0,
            "grad_magnitude_near_std": float(np.std(gmag[near])) if np.any(near) else 0.0,
            "laplacian_abs_near_mean": float(np.mean(np.abs(lap[near]))) if np.any(near) else 0.0,
            "sign_flip_fraction": sign_flip_fraction,
            "near_surface_sign_flip_fraction": near_sign_flip,
            "inside_components": int(comps),
            "inside_fraction": float(np.mean(vol < 0.0)),
        })
    # Band energy between successive smoothed fields (high-frequency residual
    # removed by each smoothing step).
    band_rms = []
    band_surface_rms = []
    near_mask = np.abs(f0) < 0.16
    for i in range(len(volumes) - 1):
        d = volumes[i + 1] - volumes[i]
        band_rms.append(float(np.sqrt(np.mean(d ** 2))))
        band_surface_rms.append(float(np.sqrt(np.mean(d[near_mask] ** 2))) if np.any(near_mask) else 0.0)
    # Normal variation between adjacent scales near the surface.
    normal_change = []
    near_pts = near_mask
    for i in range(len(volumes) - 1):
        g0 = _gradient_grid(volumes[i], spacing)[near_pts]
        g1 = _gradient_grid(volumes[i + 1], spacing)[near_pts]
        n0 = g0 / np.maximum(np.linalg.norm(g0, axis=1, keepdims=True), 1e-12)
        n1 = g1 / np.maximum(np.linalg.norm(g1, axis=1, keepdims=True), 1e-12)
        cos = np.clip(np.sum(n0 * n1, axis=1), -1.0, 1.0)
        normal_change.append(float(np.mean(np.degrees(np.arccos(cos)))))
    # Radial power spectrum summary on the unsmoothed field.
    F = np.fft.fftn(f0)
    P = np.abs(F) ** 2
    freqs = np.fft.fftfreq(R)
    kx, ky, kz = np.meshgrid(freqs, freqs, freqs, indexing="ij")
    kmag = np.sqrt(kx * kx + ky * ky + kz * kz)
    total_power = float(np.sum(P))
    high_freq_fraction = float(np.sum(P[kmag > 0.20]) / max(total_power, 1e-30))
    mid_freq_fraction = float(np.sum(P[(kmag > 0.08) & (kmag <= 0.20)]) / max(total_power, 1e-30))
    low_freq_fraction = float(np.sum(P[kmag <= 0.08]) / max(total_power, 1e-30))
    # Multi-scale topology sensitivity: sign flips and component changes
    # relative to the unsmoothed reference.
    ref_comps = levels[0]["inside_components"]
    component_changes = [int(l["inside_components"] != ref_comps) for l in levels]
    total_band = sum(b * b for b in band_rms)
    weights = [float((b * b) / max(total_band, 1e-30)) for b in band_rms]
    # Normalized allocation guidance: finest band weight -> suggested max depth.
    detail = band_surface_rms[-1] if band_surface_rms else 0.0
    suggested_depth = int(np.clip(2 + round(3 * min(1.0, detail / 0.08)), 2, 6))
    return {
        "resolution": R,
        "spacing": spacing,
        "levels": levels,
        "band_energy_rms": band_rms,
        "band_surface_energy_rms": band_surface_rms,
        "band_energy_fraction": weights,
        "normal_change_deg_between_scales": normal_change,
        "spectrum": {
            "low_fraction": low_freq_fraction,
            "mid_fraction": mid_freq_fraction,
            "high_fraction": high_freq_fraction,
        },
        "component_changes_with_smoothing": component_changes,
        "reference_inside_components": int(ref_comps),
        "smoothing_note": (
            "Gaussian-smoothed SDFs are probes only: they are not exact distance "
            "functions and sign/components are reported separately, not assumed preserved."
        ),
        "summary": {
            "detail_surface_band_rms": float(detail),
            "high_frequency_power_fraction": high_freq_fraction,
            "max_near_surface_sign_flip_fraction": float(max(l["near_surface_sign_flip_fraction"] for l in levels)),
            "any_component_change": bool(any(component_changes)),
            "suggested_max_tree_depth": suggested_depth,
            "finest_band_fraction": float(weights[-1]) if weights else 0.0,
        },
    }


if __name__ == "__main__":
    import time
    t = time.perf_counter()
    shapes = ga.build_dataset(include_aircraft=True, include_rabbit=True)
    for sh in shapes:
        r = analyze_scale_space(sh, resolution=15)
        print(sh.name, r["summary"])
    print("elapsed", time.perf_counter() - t)
