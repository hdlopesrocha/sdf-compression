"""NSGA-III reference-point generation, normalization, association and selection."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .pareto import non_dominated_sort, crowding_distance


def das_dennis_reference_points(m: int, divisions: int) -> np.ndarray:
    """Generate Das-Dennis simplex-lattice reference points for *m* objectives."""
    m = int(m)
    p = max(1, int(divisions))
    if m <= 0:
        raise ValueError("number of objectives must be positive")
    if m == 1:
        return np.ones((1, 1), dtype=np.float64)
    points: List[List[int]] = []

    def rec(prefix: List[int], remaining: int, slots: int) -> None:
        if slots == 1:
            points.append(prefix + [remaining])
            return
        for v in range(remaining + 1):
            rec(prefix + [v], remaining - v, slots - 1)

    rec([], p, m)
    arr = np.asarray(points, dtype=np.float64)
    arr /= float(p)
    # Unique rows preserving deterministic order.
    _, idx = np.unique(np.round(arr, 12), axis=0, return_index=True)
    return arr[np.sort(idx)]


def choose_reference_points(m: int, population_size: int, divisions: Optional[int] = None) -> Tuple[np.ndarray, int]:
    if divisions is not None:
        p = max(1, int(divisions))
        return das_dennis_reference_points(m, p), p
    p = 1
    pts = das_dennis_reference_points(m, p)
    while len(pts) < max(2, int(population_size)) and p < 6:
        p += 1
        pts = das_dennis_reference_points(m, p)
        if len(pts) > max(200, 8 * population_size):
            break
    return pts, p


def normalize_nsga3(F: np.ndarray, ideal: Optional[np.ndarray] = None,
                    nadir: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Normalize objectives using ideal point, extreme points and hyperplane intercepts."""
    F = np.asarray(F, dtype=np.float64)
    if F.ndim != 2 or len(F) == 0:
        raise ValueError("F must be a non-empty 2-D array")
    m = F.shape[1]
    ideal_v = np.min(F, axis=0) if ideal is None else np.asarray(ideal, dtype=np.float64)
    shifted = np.maximum(F - ideal_v[None, :], 0.0)
    eps = 1e-12
    extreme_indices: List[int] = []
    if len(F) >= m:
        for axis in range(m):
            w = np.full(m, 1e-6, dtype=np.float64)
            w[axis] = 1.0
            asf = np.max(shifted / w[None, :], axis=1)
            extreme_indices.append(int(np.argmin(asf)))
        E = F[extreme_indices]
        try:
            # Hyperplane through extreme points: E @ inv(a) = 1.
            inv_a = np.linalg.solve(E, np.ones(m, dtype=np.float64))
            intercepts = np.where(np.abs(inv_a) > eps, 1.0 / np.where(np.abs(inv_a) > eps, inv_a, 1.0), np.nan)
        except Exception:
            intercepts = np.full(m, np.nan)
    else:
        intercepts = np.full(m, np.nan)
    fallback_nadir = np.max(F, axis=0) if nadir is None else np.asarray(nadir, dtype=np.float64)
    bad = (~np.isfinite(intercepts)) | (intercepts <= ideal_v + 1e-9)
    if np.any(bad):
        intercepts = np.where(bad, fallback_nadir, intercepts)
    span = intercepts - ideal_v
    span = np.where(span <= 1e-9, 1.0, span)
    Fn = (F - ideal_v[None, :]) / span[None, :]
    if nadir is not None:
        nadir_v = np.asarray(nadir, dtype=np.float64)
    else:
        nadir_v = ideal_v + span
    return {"ideal": ideal_v, "extreme_indices": np.asarray(extreme_indices, dtype=np.int64),
            "intercepts": intercepts, "nadir": nadir_v, "normalized": Fn, "span": span}


def associate_to_reference_points(Fn: np.ndarray, reference_points: np.ndarray) -> Dict[str, np.ndarray]:
    Fn = np.asarray(Fn, dtype=np.float64)
    R = np.asarray(reference_points, dtype=np.float64)
    if R.ndim != 2:
        raise ValueError("reference_points must be 2-D")
    if R.shape[1] != Fn.shape[1]:
        raise ValueError("reference direction dimension mismatch")
    rr = np.maximum(np.sum(R * R, axis=1), 1e-18)
    # Projection coefficients: (Fn @ R^T) / ||r||^2.
    proj_coeff = (Fn @ R.T) / rr[None, :]
    # Perpendicular distance from Fn to each reference line through origin.
    sq_dist = np.sum(Fn * Fn, axis=1)[:, None] - 2.0 * proj_coeff * (Fn @ R.T) + (proj_coeff ** 2) * rr[None, :]
    dist = np.sqrt(np.maximum(sq_dist, 0.0))
    nearest = np.argmin(dist, axis=1)
    nearest_dist = dist[np.arange(len(Fn)), nearest]
    return {"reference_index": nearest.astype(np.int64), "distance": nearest_dist,
            "distances": dist, "projection": proj_coeff}


def assign_nsga3(pop: Sequence[Any], divisions: Optional[int] = None,
                 reference_points: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Assign NSGA-III fronts, niche metrics and analysis data to a population."""
    n = len(pop)
    if n == 0:
        return {"fronts": [], "reference_points": np.zeros((0, 0))}
    F = np.asarray([np.asarray(ind.objectives, dtype=np.float64) for ind in pop])
    m = F.shape[1]
    F = np.where(np.isfinite(F), F, 1e9)
    fronts = non_dominated_sort(F)
    if reference_points is None:
        ref_pts, divisions_used = choose_reference_points(m, max(1, n), divisions)
    else:
        ref_pts = np.asarray(reference_points, dtype=np.float64)
        divisions_used = divisions if divisions is not None else 0
    norm = normalize_nsga3(F)
    assoc = associate_to_reference_points(norm["normalized"], ref_pts)
    for rank, front in enumerate(fronts):
        cd = crowding_distance(F, front)
        for i in front:
            pop[i].rank = int(rank)
            # Distance to associated reference line reported through crowding (smaller is better),
            # while preserving positive finite value for generic consumers.
            d = float(assoc["distance"][i])
            pop[i].crowding = float(cd.get(i, 0.0)) + 1.0 / (1.0 + d)
    for i, ind in enumerate(pop):
        ind.niche = int(assoc["reference_index"][i])
        ind.niche_distance = float(assoc["distance"][i])
    return {"fronts": fronts, "reference_points": ref_pts, "divisions": divisions_used,
            "ideal": norm["ideal"], "intercepts": norm["intercepts"],
            "extreme_indices": norm["extreme_indices"], "normalized": norm["normalized"],
            "association": assoc["reference_index"], "distance": assoc["distance"]}


def nsga3_survivor_selection(pop: Sequence[Any], n_survivors: int,
                             divisions: Optional[int] = None,
                             reference_points: Optional[np.ndarray] = None) -> List[int]:
    """Return indices of *n_survivors* selected with the NSGA-III niche procedure."""
    n = len(pop)
    if n <= n_survivors:
        return list(range(n))
    details = assign_nsga3(pop, divisions, reference_points)
    fronts = details["fronts"]
    ref_pts = details["reference_points"]
    assoc = details["association"]
    dist = details["distance"]
    selected: List[int] = []
    for front in fronts:
        if len(selected) + len(front) <= n_survivors:
            selected.extend(front)
            if len(selected) == n_survivors:
                return selected
        else:
            last_front = list(front)
            break
    else:
        return selected[:n_survivors]
    # Niche counts from already selected solutions.
    niche_counts = np.zeros(len(ref_pts), dtype=np.int64)
    for i in selected:
        niche_counts[int(assoc[i])] += 1
    remaining = set(last_front)
    while len(selected) < n_survivors and remaining:
        available_refs = [r for r in range(len(ref_pts)) if any(int(assoc[i]) == r for i in remaining)]
        if not available_refs:
            break
        min_count = min(int(niche_counts[r]) for r in available_refs)
        cand_refs = [r for r in available_refs if int(niche_counts[r]) == min_count]
        # Choose reference point with fewest total solutions in the last front (standard tie-break).
        chosen_ref = min(cand_refs,
                         key=lambda r: (sum(1 for i in last_front if int(assoc[i]) == r), r))
        members = [i for i in remaining if int(assoc[i]) == chosen_ref]
        if not members:
            # Extremely unlikely, fall back to any remaining candidate.
            members = list(remaining)
        pick = min(members, key=lambda i: (float(dist[i]), i))
        selected.append(int(pick))
        niche_counts[chosen_ref] += 1
        remaining.remove(pick)
    return selected
