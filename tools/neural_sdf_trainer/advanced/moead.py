"""MOEA/D weight vectors, decomposition, neighborhood replacement and state."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .nsga3 import das_dennis_reference_points
from .pareto import non_dominated_sort, crowding_distance


def generate_weight_vectors(m: int, n_points: int, method: str = "lattice",
                            rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Generate simplex weight vectors summing to one for *m* objectives."""
    m = int(m); n_points = max(1, int(n_points))
    if m <= 0:
        raise ValueError("m must be positive")
    if m == 1:
        return np.ones((n_points, 1), dtype=np.float64)
    if method in ("uniform", "dirichlet"):
        rng = rng or np.random.default_rng(7)
        out = [np.ones(m) / m]
        while len(out) < n_points:
            w = rng.dirichlet(np.ones(m))
            if all(np.linalg.norm(w - q) > 1e-6 for q in out):
                out.append(w)
        return np.asarray(out[:n_points], dtype=np.float64)
    if method not in ("lattice", "simplex-lattice", "auto"):
        raise ValueError(f"unknown weight vector method '{method}'")
    p = 1
    pts = das_dennis_reference_points(m, p)
    while len(pts) < n_points and p < 6:
        p += 1
        pts = das_dennis_reference_points(m, p)
    if len(pts) <= n_points:
        if len(pts) < n_points:
            # Fill any shortfall with deterministic jittered simplex vectors.
            rng = rng or np.random.default_rng(13)
            extra = []
            while len(pts) + len(extra) < n_points:
                extra.append(rng.dirichlet(np.ones(m)))
            pts = np.vstack([pts, np.asarray(extra)])
        return np.asarray(pts[:n_points], dtype=np.float64)
    # Farthest-point subset to preserve spread across the simplex.
    chosen = [0]
    d = np.linalg.norm(pts - pts[0], axis=1)
    while len(chosen) < n_points:
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(pts - pts[nxt], axis=1))
    return np.asarray(pts[chosen], dtype=np.float64)


def decompose_objective(objective: Sequence[float], weight: Sequence[float],
                        ideal: Optional[Sequence[float]] = None,
                        mode: str = "tchebycheff", eps: float = 1e-6) -> float:
    f = np.asarray(objective, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    w = np.maximum(w, 0.0)
    if mode in ("weighted-sum", "weighted_sum", "ws"):
        return float(np.sum(w * f))
    if mode in ("tchebycheff", "tch", "chebyshev"):
        z = np.zeros_like(f) if ideal is None else np.asarray(ideal, dtype=np.float64)
        # Use absolute value so non-ideal reference points still give a valid scalarization;
        # when ideal is the componentwise optimum, f >= ideal for all candidates.
        return float(np.max(w * np.abs(f - z)) + eps * np.sum(w * np.abs(f - z)))
    raise ValueError(f"unknown decomposition mode '{mode}'")


def neighborhood_indices(weights: np.ndarray, index: int, size: int) -> List[int]:
    weights = np.asarray(weights, dtype=np.float64)
    d = np.linalg.norm(weights - weights[int(index)][None, :], axis=1)
    order = np.argsort(d, kind="stable")
    return [int(i) for i in order[:max(1, min(int(size), len(weights)))]]


class MOEADState:
    """Stateful MOEA/D helper with neighborhoods, ideal point and replacement."""

    def __init__(self, n_weights: int, n_objectives: int, decomposition: str = "tchebycheff",
                 neighborhood_size: Optional[int] = None, replacement_limit: int = 2,
                 weight_method: str = "lattice", rng: Optional[np.random.Generator] = None):
        self.decomposition = "weighted-sum" if decomposition in ("weighted-sum", "weighted_sum", "ws") else "tchebycheff"
        if self.decomposition not in ("tchebycheff", "weighted-sum"):
            raise ValueError(f"unknown MOEA/D decomposition '{decomposition}'")
        self.weights = generate_weight_vectors(n_objectives, n_weights, weight_method, rng)
        self.n_weights = len(self.weights)
        self.neighborhood_size = int(neighborhood_size or max(2, min(self.n_weights, max(2, self.n_weights // 4))))
        self.neighborhoods = [neighborhood_indices(self.weights, i, self.neighborhood_size)
                              for i in range(self.n_weights)]
        self.replacement_limit = max(1, int(replacement_limit))
        self.ideal = np.full(n_objectives, np.inf, dtype=np.float64)
        self.history: List[List[float]] = []
        self.replacements = 0
        self.utility = np.ones(self.n_weights, dtype=np.float64)

    def update_ideal(self, objectives: Sequence[Sequence[float]]) -> np.ndarray:
        if len(objectives) == 0:
            return self.ideal
        F = np.asarray(objectives, dtype=np.float64)
        finite = np.where(np.isfinite(F), F, np.inf)
        self.ideal = np.minimum(self.ideal, np.min(finite, axis=0))
        return self.ideal

    def scalarize(self, objective: Sequence[float], weight_index: int,
                  mode: Optional[str] = None) -> float:
        mode = mode or self.decomposition
        return decompose_objective(objective, self.weights[int(weight_index)], self.ideal, mode)

    def assign(self, pop: Sequence[Any], decomposition: Optional[str] = None) -> Dict[str, Any]:
        """Assign scalar fitness/ranks to a population using decomposition objectives."""
        if not pop:
            return {"scalar": np.zeros((0, self.n_weights)), "best_index": []}
        F = np.asarray([np.asarray(ind.objectives, dtype=np.float64) for ind in pop])
        self.update_ideal(F)
        mode = decomposition or self.decomposition
        S = np.zeros((len(pop), self.n_weights), dtype=np.float64)
        for j in range(self.n_weights):
            S[:, j] = [decompose_objective(f, self.weights[j], self.ideal, mode) for f in F]
        # Map each weight/subproblem to its best individual (standard MOEA/D interpretation).
        best_idx = [int(np.argmin(S[:, j])) for j in range(self.n_weights)]
        min_scalar = np.min(S, axis=1)
        # Set rank by sorted min scalar; crowding still useful for archive exports.
        order = np.argsort(min_scalar, kind="stable")
        for rank, idx in enumerate(order):
            pop[idx].rank = int(rank)
            pop[idx].scalar_fitness = float(min_scalar[idx])
        fronts = non_dominated_sort(F)
        for front in fronts:
            cd = crowding_distance(F, front)
            for i in front:
                pop[i].crowding = float(cd.get(i, 0.0))
        self.utility = np.min(S, axis=0)
        self.history.append([float(x) for x in self.utility])
        return {"scalar": S, "min_scalar": min_scalar, "best_index": best_idx,
                "ideal": self.ideal.copy(), "fronts": fronts}

    def environmental_selection(self, pop: Sequence[Any], n_survivors: int,
                                decomposition: Optional[str] = None) -> List[int]:
        if len(pop) <= n_survivors:
            return list(range(len(pop)))
        info = self.assign(pop, decomposition)
        S = info["scalar"]
        # Choose the best individual for each subproblem first, then fill by min scalar.
        chosen: List[int] = []
        for j in range(self.n_weights):
            i = int(np.argmin(S[:, j]))
            if i not in chosen:
                chosen.append(i)
            if len(chosen) >= n_survivors:
                break
        if len(chosen) < n_survivors:
            for i in np.argsort(np.min(S, axis=1), kind="stable"):
                if int(i) not in chosen:
                    chosen.append(int(i))
                if len(chosen) >= n_survivors:
                    break
        return chosen[:n_survivors]

    def replace_neighborhood(self, pop: List[Any], subproblem: int, child: Any,
                             decomposition: Optional[str] = None) -> int:
        """Replace up to ``replacement_limit`` neighbors if child improves their scalarization."""
        mode = decomposition or self.decomposition
        self.update_ideal([np.asarray(child.objectives, dtype=np.float64)] +
                          [np.asarray(ind.objectives, dtype=np.float64) for ind in pop])
        replaced = 0
        for j in self.neighborhoods[int(subproblem) % self.n_weights]:
            if j >= len(pop):
                continue
            child_val = decompose_objective(child.objectives, self.weights[j], self.ideal, mode)
            old_val = decompose_objective(pop[j].objectives, self.weights[j], self.ideal, mode)
            if child_val <= old_val:
                pop[j] = (child.copy() if hasattr(child, "copy") else child)
                replaced += 1
                self.replacements += 1
                if replaced >= self.replacement_limit:
                    break
        return replaced

    def state_dict(self) -> Dict[str, Any]:
        return {"weights": self.weights.copy(), "neighborhoods": [list(n) for n in self.neighborhoods],
                "neighborhood_size": self.neighborhood_size, "decomposition": self.decomposition,
                "replacement_limit": self.replacement_limit, "ideal": self.ideal.copy(),
                "history": [list(h) for h in self.history], "replacements": self.replacements,
                "utility": self.utility.copy()}

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "MOEADState":
        obj = cls.__new__(cls)
        obj.weights = np.asarray(state["weights"], dtype=np.float64).copy()
        obj.n_weights = len(obj.weights)
        obj.neighborhoods = [list(x) for x in state.get("neighborhoods", [])]
        obj.neighborhood_size = int(state.get("neighborhood_size", 2))
        obj.decomposition = str(state.get("decomposition", "tchebycheff"))
        obj.replacement_limit = int(state.get("replacement_limit", 2))
        obj.ideal = np.asarray(state.get("ideal", np.full(obj.weights.shape[1], np.inf)), dtype=np.float64).copy()
        obj.history = [list(h) for h in state.get("history", [])]
        obj.replacements = int(state.get("replacements", 0))
        obj.utility = np.asarray(state.get("utility", np.ones(obj.n_weights)), dtype=np.float64).copy()
        return obj
