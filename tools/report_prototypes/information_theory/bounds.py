#!/usr/bin/env python3
"""Conditional geometric lower-bound arguments and empirical estimators.

Categories are kept explicit:
  * analytic_parameter_packing: conditional lower bound for parameterized
    analytic primitives (finite-precision parameter grids separated in
    Hausdorff distance by > 2*epsilon).
  * bump_packing_*: construction-based conditional lower bounds for classes of
    surfaces containing independent disjoint smooth bumps of height >2*epsilon
    supported on disks of radius r (C^0 and C^2/curvature-bounded variants).
  * covering_entropy: log2 metric-covering number (resolution bits, not a
    packing lower bound by itself).
  * topology_descriptor: bits to enumerate component/cavity descriptors.
  * spectral: empirical effective-dimension/energy-entropy estimate.
  * lz/compression: empirical upper bound, never presented as a lower bound.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np


def analytic_parameter_packing_bits(param_ranges, epsilon: float, spacing_factor: float = 8.0) -> Dict[str, Any]:
    """Conditional packing bound for analytic parameter families.

    For each real parameter with range L, spacing > spacing_factor*epsilon is
    used as a conservative separation so that two primitive instances differ
    in Hausdorff surface distance by > 2*epsilon. Number of distinguishable
    instances M = product(floor(L / spacing)); bits = log2(M).
    """
    eps = float(epsilon)
    if eps <= 0:
        return {"bits": None, "error": "epsilon must be positive"}
    counts = []
    for L in param_ranges:
        sp = float(spacing_factor) * eps
        counts.append(max(1, int(math.floor(float(L) / max(sp, 1e-12) + 1e-9))))
    M = 1
    for c in counts:
        M *= c
    bits = math.log2(max(M, 1))
    return {"bits": float(bits), "instances": int(M), "counts": counts,
            "spacing": float(spacing_factor) * eps,
            "assumptions": "analytic primitive parameter domain bounded; spacing chosen so parameter separation implies Hausdorff surface separation > 2*epsilon; excludes metadata/header bits"}


def covering_entropy_bits(surface_area: float, epsilon: float) -> Dict[str, Any]:
    """Log2 of the number of epsilon-balls needed to cover a surface of area A."""
    eps = float(epsilon)
    if eps <= 0 or surface_area <= 0:
        return {"bits": None, "cover_number": None}
    # Euclidean disk of radius eps on a locally flat surface has area pi eps^2.
    N = max(1, int(math.ceil(float(surface_area) / (math.pi * eps * eps))))
    return {"bits": float(math.log2(N)), "cover_number": int(N),
            "assumptions": "area-local flat covering estimate log2(ceil(A/(pi eps^2))); resolution/cell count only, not a packing lower bound"}


def bump_packing_bound_bits(surface_area: float, epsilon: float, curvature_bound: Optional[float] = None,
                            kind: str = "c0") -> Dict[str, Any]:
    """Construction-based conditional lower bound from independent disjoint bumps.

    Surface class contains smooth compactly supported bumps of height h=2.1*eps
    supported on disjoint disks of radius r. Distinct binary bump patterns are
    separated by >2*eps (Hausdorff), so a decoder with <=eps error needs at
    least log2(2^N)=N bits, where N is a guaranteed number of disjoint disks.

    C^0: choose r = 2*eps and N = floor(A/(16*pi*eps^2)) (conservative factor 4
    relative to area/(4*pi*eps^2) for disjoint disks of radius r=2*eps).
    C^2 with curvature bound K: a bump of height h and radius r has second
    derivative scale >= c*h/r^2 with c=8 for the (1-s^2)^2 profile, so require
    r = max(2*eps, 4*sqrt(eps/K)); N=floor(A/(4*pi*r^2)) conservatively.
    These bounds are conditional on the declared class and are not tight.
    """
    A = float(surface_area); eps = float(epsilon)
    if A <= 0 or eps <= 0:
        return {"bits": None, "disks": None}
    if kind == "c0":
        r = 2.0 * eps
        N = max(0, int(math.floor(A / (16.0 * math.pi * eps * eps))))
        return {"bits": float(N), "disks": int(N), "support_radius": float(r),
                "height": float(2.1 * eps),
                "assumptions": "C^0/Lipschitz bump construction; conservative disjoint-disk count; not a universal bound for arbitrary encodings"}
    if kind == "c2":
        if curvature_bound is None or curvature_bound <= 0:
            return {"bits": 0.0, "disks": 0, "support_radius": None,
                    "assumptions": "curvature bound unavailable; no C^2 bump packing guarantee"}
        K = float(curvature_bound)
        r = max(2.0 * eps, 4.0 * math.sqrt(eps / K))
        N = max(0, int(math.floor(A / (4.0 * math.pi * r * r))))
        return {"bits": float(N), "disks": int(N), "support_radius": float(r),
                "height": float(2.1 * eps), "curvature_bound": K,
                "assumptions": "C^2 bounded-curvature bump packing with conservative profile constant 8; conditional on curvature class and smooth base support; not tight"}
    raise ValueError(kind)


def topology_descriptor_bits(components: int, cavities: int) -> float:
    """Bits to identify a component/cavity count pair in bounded ranges."""
    return float(math.log2(max(int(components) + 1, 1)) + math.log2(max(int(cavities) + 1, 1)))


def spectral_estimator(grid: np.ndarray, bits_per_coefficient: int = 8) -> Dict[str, Any]:
    """Empirical Fourier-domain energy entropy and effective coefficient count."""
    F = np.fft.fftn(np.asarray(grid, dtype=np.float64))
    power = np.abs(F) ** 2
    total = float(np.sum(power))
    if total <= 0:
        return {"spectral_entropy_bits": 0.0, "effective_coefficients": 0.0,
                "estimate_bits": 0.0, "category": "empirical_statistical_estimate"}
    p = power.reshape(-1) / total
    p_nz = p[p > 1e-15]
    h = float(-np.sum(p_nz * np.log2(p_nz)))
    eff = float(math.exp(h * math.log(2.0)))  # participation/effective support
    # Empirical estimate: effective complex coefficients * bits per real value
    est_bits = eff * float(bits_per_coefficient)
    return {"spectral_entropy_bits": h, "effective_coefficients": eff,
            "estimate_bits": float(est_bits), "coefficient_count": int(p.size),
            "category": "empirical_statistical_estimate",
            "note": "energy entropy and effective support of the sampled grid Fourier spectrum; a statistical estimate, not a proven lower bound"}


def lower_bound_record(name: str, descriptors: Dict[str, Any], epsilon: float,
                       grid: Optional[np.ndarray] = None) -> Dict[str, Any]:
    area = float(descriptors.get("surface_area", 0.0))
    # Field curvature proxy = |lap f|/|grad f| ~= 2*H for an SDF; use p95/2
    K_geo = max(1e-4, float(descriptors.get("curvature_p95", 0.0)) / 2.0)
    out = {
        "shape": name, "epsilon": float(epsilon),
        "surface_area": area, "curvature_bound_p95_half": K_geo,
        "conditional_lower_bounds": {
            "c0_bump_packing": bump_packing_bound_bits(area, epsilon, kind="c0"),
            "c2_bump_packing": bump_packing_bound_bits(area, epsilon, curvature_bound=K_geo, kind="c2"),
            "covering_entropy": covering_entropy_bits(area, epsilon),
            "topology_descriptor": {"bits": topology_descriptor_bits(
                descriptors.get("topology_components", 1), descriptors.get("topology_cavities", 0))},
        },
        "analytic_parameter": None,
        "spectral_estimate": spectral_estimator(grid) if grid is not None else None,
    }
    if name == "sphere":
        # sphere domain: center in [-0.3,0.3]^3, radius in [0.05,0.6]
        out["analytic_parameter"] = {
            "family": "sphere", **analytic_parameter_packing_bits([0.6, 0.6, 0.6, 0.55], epsilon)
        }
    elif name == "torus":
        # torus center 3 + major/minor radii 2
        out["analytic_parameter"] = {
            "family": "torus", **analytic_parameter_packing_bits([0.6, 0.6, 0.6, 0.4, 0.3], epsilon)
        }
    return out


if __name__ == "__main__":
    print(analytic_parameter_packing_bits([0.6, 0.6, 0.6, 0.55], 0.025))
    print(covering_entropy_bits(2.644, 0.025))
    print(bump_packing_bound_bits(2.644, 0.025, kind="c0"))
    print(bump_packing_bound_bits(2.644, 0.025, 2.17, kind="c2"))
