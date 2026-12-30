#!/usr/bin/env python3
"""Multi-objective Pareto selection, NSGA-II and MAP-Elites utilities."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

OBJECTIVE_KEYS = [
    "bytes", "field_rmse", "surface_rmse", "normal_deg", "sign_mismatch",
    "topology_penalty", "lip_violation", "gpu_ns", "instructions",
]


def objective_vector(rec: Dict[str, Any]) -> np.ndarray:
    def g(k, default=0.0):
        v = rec.get(k, default)
        try:
            v = float(v)
        except Exception:
            return default
        return v if math.isfinite(v) else 1e6
    return np.array([
        g("bytes", 1e6), g("field_rmse", 1e3), g("surface_rmse", 1e3),
        g("normal_deg", 90.0), g("sign_mismatch", 1.0),
        g("topology_penalty", 0.0), g("lip_violation", 0.0),
        g("gpu_ns", 1e3), g("instructions", 1e3),
    ], dtype=np.float64)


def dominates(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    # hard feasibility first
    fa = bool(a.get("feasible", True))
    fb = bool(b.get("feasible", True))
    if fa and not fb:
        return True
    if fb and not fa:
        return False
    va = objective_vector(a); vb = objective_vector(b)
    return bool(np.all(va <= vb) and np.any(va < vb))


def non_dominated_sort(records: Sequence[Dict[str, Any]]) -> List[List[int]]:
    n = len(records)
    S = [set() for _ in range(n)]
    count = [0] * n
    fronts: List[List[int]] = [[]]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if dominates(records[i], records[j]):
                S[i].add(j)
            elif dominates(records[j], records[i]):
                count[i] += 1
        if count[i] == 0:
            fronts[0].append(i)
    k = 0
    while k < len(fronts) and fronts[k]:
        nxt = []
        for i in fronts[k]:
            for j in S[i]:
                count[j] -= 1
                if count[j] == 0:
                    nxt.append(j)
        k += 1
        fronts.append(nxt)
    return [f for f in fronts if f]


def crowding_distance(records: Sequence[Dict[str, Any]], front: Sequence[int]) -> Dict[int, float]:
    if not front:
        return {}
    vecs = {i: objective_vector(records[i]) for i in front}
    dist = {i: 0.0 for i in front}
    if len(front) <= 2:
        for i in front:
            dist[i] = float("inf")
        return dist
    m = len(OBJECTIVE_KEYS)
    for k in range(m):
        order = sorted(front, key=lambda i: (vecs[i][k], str(records[i].get("hash", i))))
        lo = vecs[order[0]][k]; hi = vecs[order[-1]][k]
        span = hi - lo
        dist[order[0]] = float("inf"); dist[order[-1]] = float("inf")
        if span <= 1e-18:
            continue
        for pos in range(1, len(order) - 1):
            i = order[pos]
            if math.isfinite(dist[i]):
                dist[i] += (vecs[order[pos + 1]][k] - vecs[order[pos - 1]][k]) / span
    return dist


def nsga2_select(records: Sequence[Dict[str, Any]], n: int, rng: Optional[np.random.Generator] = None) -> List[int]:
    fronts = non_dominated_sort(records)
    selected: List[int] = []
    for front in fronts:
        if len(selected) + len(front) <= n:
            cd = crowding_distance(records, front)
            selected.extend(sorted(front, key=lambda i: (-(cd.get(i, 0.0) if math.isfinite(cd.get(i, 0.0)) else 1e12), str(records[i].get("hash", i)))))
        else:
            cd = crowding_distance(records, front)
            order = sorted(front, key=lambda i: (-(cd.get(i, 0.0) if math.isfinite(cd.get(i, 0.0)) else 1e12), str(records[i].get("hash", i))))
            selected.extend(order[: n - len(selected)])
            break
    # deterministically fill if needed
    if len(selected) < n:
        rest = [i for i in range(len(records)) if i not in selected]
        selected.extend(rest[: n - len(selected)])
    return selected[:n]


def pareto_front_indices(records: Sequence[Dict[str, Any]]) -> List[int]:
    fronts = non_dominated_sort(records)
    return fronts[0] if fronts else []


class MapElitesArchive:
    """Simple deterministic quality-diversity grid on bytes/error/gpu axes."""
    def __init__(self, bins: Tuple[int, int, int] = (4, 4, 3)):
        self.bins = bins
        self.cells: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        self.bounds = {
            "bytes": (40.0, 1600.0),
            "field_rmse": (0.004, 0.25),
            "gpu_ns": (0.02, 2.5),
        }

    def _index(self, rec: Dict[str, Any]) -> Tuple[int, int, int]:
        b = self.bins
        idx = []
        for key, nb in zip(("bytes", "field_rmse", "gpu_ns"), b):
            lo, hi = self.bounds[key]
            v = float(rec.get(key, hi))
            if key == "bytes":
                t = (math.log1p(max(v, 0.0)) - math.log1p(lo)) / max(math.log1p(hi) - math.log1p(lo), 1e-9)
            else:
                t = (v - lo) / max(hi - lo, 1e-9)
            t = float(np.clip(t, 0.0, 0.999999))
            idx.append(int(t * nb))
        return tuple(idx)

    def add(self, rec: Dict[str, Any]) -> bool:
        cell = self._index(rec)
        old = self.cells.get(cell)
        key = str(rec.get("hash", ""))
        if old is None or self._better(rec, old):
            self.cells[cell] = {**rec, "cell": cell}
            return True
        return False

    @staticmethod
    def _better(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
        if bool(a.get("feasible", True)) != bool(b.get("feasible", True)):
            return bool(a.get("feasible", True))
        sa = float(a.get("field_rmse", 1e9)) + 0.5 * float(a.get("surface_rmse", 1e9))
        sb = float(b.get("field_rmse", 1e9)) + 0.5 * float(b.get("surface_rmse", 1e9))
        return sa < sb - 1e-12 or (abs(sa - sb) <= 1e-12 and str(a.get("hash", "")) < str(b.get("hash", "")))

    def coverage(self) -> float:
        total = self.bins[0] * self.bins[1] * self.bins[2]
        return len(self.cells) / max(total, 1)

    def elites(self) -> List[Dict[str, Any]]:
        return [self.cells[k] for k in sorted(self.cells)]

    def diversity(self) -> float:
        cells = list(self.cells.keys())
        if len(cells) < 2:
            return 0.0
        arr = np.asarray(cells, dtype=np.float64)
        return float(np.mean(np.std(arr, axis=0)))


def diversity_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    if not records:
        return {"unique_hashes": 0, "unique_ratio": 0.0, "structural_diversity": 0.0,
                "pareto_front_size": 0, "mean_field_rmse": 0.0}
    hashes = {r.get("hash", i) for i, r in enumerate(records)}
    descs = []
    for r in records:
        descs.append([
            r.get("primitives", 0), r.get("combines", 0), r.get("transforms", 0),
            r.get("residuals", 0), math.log1p(float(r.get("bytes", 0))),
            math.log1p(float(r.get("field_rmse", 1e-3)) * 1000.0),
        ])
    arr = np.asarray(descs, dtype=np.float64)
    # mean pairwise Euclidean descriptor distance normalised by descriptor dimension
    if len(arr) > 1:
        dists = []
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                dists.append(float(np.linalg.norm(arr[i] - arr[j]) / math.sqrt(arr.shape[1])))
        sd = float(np.mean(dists)) if dists else 0.0
    else:
        sd = 0.0
    return {
        "unique_hashes": len(hashes),
        "unique_ratio": len(hashes) / max(len(records), 1),
        "structural_diversity": sd,
        "pareto_front_size": len(pareto_front_indices(records)),
        "mean_field_rmse": float(np.mean([r.get("field_rmse", 0.0) for r in records])),
    }
