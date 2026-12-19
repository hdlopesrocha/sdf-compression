"""Historical Pareto archive, dominance utilities and hypervolume monitoring."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return bool(np.all(a <= b) and np.any(a < b))


def non_dominated_sort(objectives: Sequence[np.ndarray]) -> List[List[int]]:
    """Fast non-dominated sorting returning lists of population indices per front."""
    n = len(objectives)
    if n == 0:
        return []
    objs = [np.asarray(o, dtype=np.float64) for o in objectives]
    S: List[List[int]] = [[] for _ in range(n)]
    counts = [0] * n
    fronts: List[List[int]] = [[]]
    for i in range(n):
        for j in range(i + 1, n):
            if dominates(objs[i], objs[j]):
                S[i].append(j)
                counts[j] += 1
            elif dominates(objs[j], objs[i]):
                S[j].append(i)
                counts[i] += 1
        if counts[i] == 0:
            fronts[0].append(i)
    k = 0
    while k < len(fronts) and fronts[k]:
        nxt: List[int] = []
        for i in fronts[k]:
            for j in S[i]:
                counts[j] -= 1
                if counts[j] == 0:
                    nxt.append(j)
        k += 1
        fronts.append(nxt)
    if fronts and not fronts[-1]:
        fronts.pop()
    return fronts


def crowding_distance(objectives: Sequence[np.ndarray], front: Sequence[int]) -> Dict[int, float]:
    if not front:
        return {}
    m = len(objectives[front[0]])
    dist = {i: 0.0 for i in front}
    for obj in range(m):
        ordered = sorted(front, key=lambda idx: float(objectives[idx][obj]))
        dist[ordered[0]] = 1e9
        dist[ordered[-1]] = 1e9
        lo = float(objectives[ordered[0]][obj])
        hi = float(objectives[ordered[-1]][obj])
        if hi - lo <= 1e-12:
            continue
        for pos in range(1, len(ordered) - 1):
            dist[ordered[pos]] += float(objectives[ordered[pos + 1]][obj] - objectives[ordered[pos - 1]][obj]) / (hi - lo)
    return dist


def objective_signature(obj: Sequence[float], digits: int = 8) -> Tuple[float, ...]:
    return tuple(round(float(x), digits) for x in obj)


def genotype_signature(ind: Any, quant_bits: int = 16) -> str:
    """Stable structural signature used for archive duplicate elimination."""
    try:
        tree_d = ind.tree.to_dict()
        dicts_d = []
        for e in getattr(ind, "dicts", []):
            de = {k: v for k, v in e.items() if k != "tree"}
            de["tree"] = e["tree"].to_dict() if e.get("tree") is not None else None
            dicts_d.append(de)
        blob = json.dumps({"tree": tree_d, "dicts": dicts_d, "q": int(quant_bits)}, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
        return hashlib.sha1(blob).hexdigest()
    except Exception:
        return hashlib.sha1(repr(getattr(ind, "uid", id(ind))).encode()).hexdigest()


def hypervolume_2d(points: Iterable[Sequence[float]], reference: Sequence[float]) -> float:
    """Exact 2-D hypervolume dominated by *points* below *reference* (minimization)."""
    ref = np.asarray(reference, dtype=np.float64)
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    pts = [p for p in pts if p.size >= 2 and np.all(np.isfinite(p[:2]))]
    if not pts:
        return 0.0
    pts = [p[:2] for p in pts if p[0] < ref[0] and p[1] < ref[1]]
    if not pts:
        return 0.0
    # Keep non-dominated points and sort by first objective ascending.
    nd = []
    for p in sorted(pts, key=lambda q: (q[0], q[1])):
        if any(q[0] <= p[0] and q[1] <= p[1] and (q[0] < p[0] or q[1] < p[1]) for q in nd):
            continue
        nd = [q for q in nd if not (p[0] <= q[0] and p[1] <= q[1] and (p[0] < q[0] or p[1] < q[1]))]
        nd.append(p)
    nd.sort(key=lambda q: q[0])
    hv = 0.0
    prev_y = float(ref[1])
    for x, y in nd:
        if y < prev_y:
            hv += (float(ref[0]) - float(x)) * (prev_y - float(y))
            prev_y = float(y)
    return max(0.0, hv)


def hypervolume_indicator(points: Sequence[Sequence[float]], reference: Sequence[float],
                          samples: int = 2048, seed: int = 12345) -> float:
    """Deterministic Monte-Carlo hypervolume estimate for arbitrary dimensionality.

    For two objectives the exact sweep is used.  Higher-dimensional values are
    explicitly approximate indicators with a fixed deterministic sample set.
    """
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    m = len(reference)
    if m == 2:
        return hypervolume_2d(pts, reference)
    if not pts:
        return 0.0
    # Normalize against reference box [0, ref]; objectives may be > ref (ignored).
    ref = np.asarray(reference, dtype=np.float64)
    P = np.asarray([p for p in pts if p.size >= m and np.all(np.isfinite(p[:m]))], dtype=np.float64)
    if len(P) == 0:
        return 0.0
    P = P[:, :m]
    rng = np.random.default_rng(seed)
    U = rng.uniform(0.0, 1.0, (int(samples), m))
    X = U * ref[None, :]
    dominated = np.zeros(len(X), dtype=bool)
    for p in P:
        dominated |= np.all(p[None, :] <= X, axis=1)
    return float(np.mean(dominated) * np.prod(ref))


class ParetoArchive:
    """Bounded persistent historical archive of non-dominated individuals."""

    def __init__(self, capacity: int = 48, reference_point: float = 8.0,
                 hypervolume_samples: int = 2048):
        self.capacity = max(1, int(capacity))
        self.reference_point = float(reference_point)
        self.hypervolume_samples = int(hypervolume_samples)
        self.entries: List[Any] = []
        self.signatures: set[str] = set()
        self.hypervolume_history: List[float] = []
        self.accepted = 0
        self.rejected_dominated = 0
        self.rejected_duplicate = 0

    def __len__(self) -> int:
        return len(self.entries)

    def objectives(self) -> np.ndarray:
        if not self.entries:
            return np.zeros((0, 2), dtype=np.float64)
        return np.asarray([np.asarray(e.objectives, dtype=np.float64) for e in self.entries])

    def _reference_vector(self) -> np.ndarray:
        objs = self.objectives()
        if objs.size == 0:
            return np.ones(2) * self.reference_point
        # Fixed reference box is required so hypervolume histories are comparable over time.
        m = objs.shape[1]
        return np.ones(m, dtype=np.float64) * self.reference_point

    def hypervolume(self) -> float:
        if not self.entries:
            return 0.0
        objs = self.objectives()
        ref = self._reference_vector()
        if objs.shape[1] <= 2:
            return hypervolume_2d(objs, ref)
        return hypervolume_indicator(objs, ref, samples=self.hypervolume_samples)

    def coverage(self) -> float:
        if not self.entries:
            return 0.0
        objs = self.objectives()
        # Fraction of objective dimensions with non-zero spread plus front multiplicity.
        spread = np.ptp(objs, axis=0) if len(objs) > 1 else np.zeros(objs.shape[1])
        diversity = float(np.mean(spread > 1e-9)) if spread.size else 0.0
        size_term = min(1.0, len(self.entries) / float(max(1, self.capacity)))
        # Nearest-neighbour objective-space separation.
        if len(objs) > 1:
            d = np.sqrt(((objs[:, None, :] - objs[None, :, :]) ** 2).sum(axis=2))
            np.fill_diagonal(d, np.inf)
            sep = float(np.mean(np.min(d, axis=1)))
            sep_term = min(1.0, sep / 0.05)
        else:
            sep_term = 0.0
        return float(0.4 * diversity + 0.3 * size_term + 0.3 * sep_term)

    def coverage_stats(self) -> Dict[str, float]:
        objs = self.objectives()
        if len(objs) == 0:
            return {"size": 0, "capacity": self.capacity, "coverage": 0.0,
                    "objective_spread": 0.0, "min_separation": 0.0,
                    "accepted": self.accepted, "rejected_dominated": self.rejected_dominated,
                    "rejected_duplicate": self.rejected_duplicate}
        spread = float(np.mean(np.ptp(objs, axis=0))) if len(objs) > 1 else 0.0
        if len(objs) > 1:
            d = np.sqrt(((objs[:, None, :] - objs[None, :, :]) ** 2).sum(axis=2))
            np.fill_diagonal(d, np.inf)
            sep = float(np.mean(np.min(d, axis=1)))
        else:
            sep = 0.0
        return {"size": len(self.entries), "capacity": self.capacity,
                "coverage": self.coverage(), "objective_spread": spread,
                "min_separation": sep, "accepted": self.accepted,
                "rejected_dominated": self.rejected_dominated,
                "rejected_duplicate": self.rejected_duplicate}

    def _prune(self) -> None:
        while len(self.entries) > self.capacity:
            objs = self.objectives()
            fronts = non_dominated_sort(objs)
            # Archive entries should all be non-dominated; prune by crowding distance
            # (keep the extremes of every dimension).
            front = fronts[0] if fronts else list(range(len(self.entries)))
            cd = crowding_distance(objs, front)
            removable = [i for i in front if cd.get(i, 0.0) < 1e8]
            if not removable:
                removable = list(range(len(self.entries)))
            # Remove the least crowded solution; ties broken by newest insertion order.
            victim = min(removable, key=lambda i: (cd.get(i, 0.0), i))
            try:
                sig = genotype_signature(self.entries[victim])
                self.signatures.discard(sig)
            except Exception:
                pass
            self.entries.pop(victim)

    def insert(self, ind: Any) -> bool:
        """Insert a copy if non-dominated; returns True if the archive changed."""
        objs = np.asarray(ind.objectives, dtype=np.float64)
        if objs.size == 0 or not np.all(np.isfinite(objs)):
            return False
        sig = genotype_signature(ind, quant_bits=int(getattr(ind, "metrics", {}).get("quant_bits", 16)))
        if sig in self.signatures:
            self.rejected_duplicate += 1
            return False
        new_obj = objective_signature(objs)
        for e in self.entries:
            eo = np.asarray(e.objectives, dtype=np.float64)
            if objective_signature(eo) == new_obj:
                self.rejected_duplicate += 1
                return False
            if dominates(eo, objs):
                self.rejected_dominated += 1
                return False
        # Remove entries dominated by the new solution.
        kept = []
        for e in self.entries:
            eo = np.asarray(e.objectives, dtype=np.float64)
            if dominates(objs, eo):
                esig = genotype_signature(e, quant_bits=int(getattr(e, "metrics", {}).get("quant_bits", 16)))
                self.signatures.discard(esig)
                continue
            kept.append(e)
        self.entries = kept
        copy_ind = ind.copy() if hasattr(ind, "copy") else ind
        self.entries.append(copy_ind)
        self.signatures.add(sig)
        self.accepted += 1
        self._prune()
        self.hypervolume_history.append(self.hypervolume())
        return True

    def update(self, population: Iterable[Any]) -> int:
        changed = 0
        for ind in population:
            if self.insert(ind):
                changed += 1
        return changed

    def snapshot(self) -> List[Any]:
        return [e.copy() if hasattr(e, "copy") else e for e in self.entries]

    def state_dict(self) -> Dict[str, Any]:
        return {"capacity": self.capacity, "reference_point": self.reference_point,
                "hypervolume_samples": self.hypervolume_samples,
                "entries": self.snapshot(), "signatures": sorted(self.signatures),
                "hypervolume_history": list(self.hypervolume_history),
                "accepted": self.accepted, "rejected_dominated": self.rejected_dominated,
                "rejected_duplicate": self.rejected_duplicate}

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "ParetoArchive":
        ar = cls(capacity=int(state.get("capacity", 48)),
                 reference_point=float(state.get("reference_point", 2.5)),
                 hypervolume_samples=int(state.get("hypervolume_samples", 2048)))
        ar.entries = list(state.get("entries", []))
        ar.signatures = set(state.get("signatures", []))
        ar.hypervolume_history = list(state.get("hypervolume_history", []))
        ar.accepted = int(state.get("accepted", 0))
        ar.rejected_dominated = int(state.get("rejected_dominated", 0))
        ar.rejected_duplicate = int(state.get("rejected_duplicate", 0))
        return ar
