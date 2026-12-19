"""Structural and geometric novelty search descriptors and archive."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _walk(node: Any):
    if node is None:
        return
    yield node
    if hasattr(node, "op") and hasattr(node, "left"):
        yield from _walk(node.left)
        yield from _walk(node.right)


def primitive_family_histogram(ind: Any) -> np.ndarray:
    hist = np.zeros(9, dtype=np.float64)
    tree = getattr(ind, "tree", None)
    if tree is not None and getattr(tree, "root", None) is not None:
        for node in _walk(tree.root):
            if hasattr(node, "type"):
                t = int(node.type)
                if 0 <= t < 9:
                    hist[t] += 1.0
    if hist.sum() > 0:
        hist /= hist.sum()
    return hist


def operator_histogram(ind: Any) -> np.ndarray:
    hist = np.zeros(8, dtype=np.float64)
    tree = getattr(ind, "tree", None)
    if tree is not None and getattr(tree, "root", None) is not None:
        for node in _walk(tree.root):
            if hasattr(node, "op"):
                op = int(node.op)
                if 0 <= op < 8:
                    hist[op] += 1.0
    if hist.sum() > 0:
        hist /= hist.sum()
    return hist


def structural_feature(ind: Any) -> Dict[str, Any]:
    tree = getattr(ind, "tree", None)
    counts = np.zeros(16, dtype=np.float64)
    depth = 0; n_nodes = 0
    if tree is not None and getattr(tree, "root", None) is not None:
        def rec(node: Any, d: int) -> int:
            nonlocal depth, n_nodes
            n_nodes += 1
            depth = max(depth, d)
            if hasattr(node, "op") and hasattr(node, "left"):
                op = int(node.op)
                if 0 <= op < 8:
                    counts[op] += 1.0
                return 1 + max(rec(node.left, d + 1), rec(node.right, d + 1))
            idx = 8
            if hasattr(node, "type"):
                idx = min(8, max(0, int(node.type)))
            elif hasattr(node, "dict_index"):
                idx = 8
            elif hasattr(node, "coeffs"):
                idx = 9
            counts[idx] += 1.0
            return 1
        rec(tree.root, 1)
    if counts.sum() > 0:
        counts /= counts.sum()
    metrics = getattr(ind, "metrics", {}) or {}
    dicts = len(getattr(ind, "dicts", []) or [])
    folds = 0; repeats = 0
    if tree is not None and getattr(tree, "root", None) is not None:
        for node in _walk(tree.root):
            flags = int(getattr(node, "fold_flags", 0))
            if flags & 0x07:
                folds += 1
            if flags & 0x38:
                repeats += 1
    geom = np.asarray([
        math.log1p(1000.0 * float(metrics.get("sdf_rms", 0.0))),
        math.log1p(1000.0 * float(metrics.get("surface_max", 0.0))),
        float(metrics.get("normal_mean_deg", 0.0)) / 90.0,
        math.log1p(float(metrics.get("serialized_bytes", 0.0)) / 1024.0) / 8.0,
        math.log1p(float(metrics.get("gpu_eval_cost", 0.0))) / 4.0,
    ], dtype=np.float64)
    return {"hist": counts, "primitives": primitive_family_histogram(ind),
            "operators": operator_histogram(ind), "depth": depth, "nodes": n_nodes,
            "dictionary_entries": dicts, "symmetry_ratio": folds / max(1, n_nodes),
            "repetition_ratio": repeats / max(1, n_nodes), "geometric": geom}


def expression_tree_distance(a: Any, b: Any) -> float:
    fa = structural_feature(a); fb = structural_feature(b)
    hist_d = float(np.abs(fa["hist"] - fb["hist"]).sum())
    op_d = float(np.abs(fa["operators"] - fb["operators"]).sum())
    depth_d = abs(fa["depth"] - fb["depth"]) / max(1, max(fa["depth"], fb["depth"]))
    node_d = abs(fa["nodes"] - fb["nodes"]) / max(1, max(fa["nodes"], fb["nodes"]))
    return float(0.35 * hist_d + 0.20 * op_d + 0.25 * depth_d + 0.20 * node_d)


def structural_distance(a: Any, b: Any) -> float:
    fa = structural_feature(a); fb = structural_feature(b)
    prim_d = float(0.5 * np.abs(fa["primitives"] - fb["primitives"]).sum())
    tree_d = expression_tree_distance(a, b)
    dict_a = math.log1p(fa["dictionary_entries"]); dict_b = math.log1p(fb["dictionary_entries"])
    dict_d = abs(dict_a - dict_b) / max(1.0, dict_a + dict_b)
    geo_d = float(np.sqrt(np.mean((fa["geometric"] - fb["geometric"]) ** 2)))
    fold_d = 0.5 * (abs(fa["symmetry_ratio"] - fb["symmetry_ratio"]) +
                    abs(fa["repetition_ratio"] - fb["repetition_ratio"]))
    # Combine structural, geometric and dictionary/fold differences in [0, ~1].
    return float(0.30 * prim_d + 0.25 * tree_d + 0.15 * dict_d + 0.20 * min(geo_d, 2.0) / 2.0 + 0.10 * fold_d)


def expression_tree_distance_named(a: Any, b: Any) -> float:
    return expression_tree_distance(a, b)


class NoveltySearch:
    """Archive-based novelty score using structural/geometric descriptors."""

    def __init__(self, k: int = 4, archive_size: int = 64, threshold: float = 0.08,
                 archive_prob: float = 0.25, seed: int = 7):
        self.k = max(1, int(k))
        self.archive_size = max(1, int(archive_size))
        self.threshold = float(threshold)
        self.archive_prob = float(archive_prob)
        self.rng = np.random.default_rng(int(seed))
        self.archive: List[Any] = []
        self.history: List[float] = []
        self.insertions = 0

    def _distance(self, a: Any, b: Any) -> float:
        return structural_distance(a, b)

    def novelty_score(self, ind: Any) -> float:
        if not self.archive:
            return 1.0
        d = sorted(self._distance(ind, other) for other in self.archive)
        k = min(self.k, len(d))
        return float(np.mean(d[:k])) if k > 0 else 0.0

    def update(self, ind: Any, score: Optional[float] = None, force: bool = False) -> bool:
        if score is None:
            score = self.novelty_score(ind)
        if not force and self.archive and score < self.threshold and self.rng.random() > self.archive_prob:
            return False
        copy_ind = ind.copy() if hasattr(ind, "copy") else ind
        if len(self.archive) < self.archive_size:
            self.archive.append(copy_ind)
        else:
            # Replace a random archive member to keep exploration bounded and non-stagnating.
            idx = int(self.rng.integers(0, len(self.archive)))
            if score >= self.history[-1] if self.history else True:
                self.archive[idx] = copy_ind
            else:
                return False
        self.insertions += 1
        self.history.append(score)
        return True

    def update_population(self, population: Sequence[Any]) -> List[float]:
        scores = [self.novelty_score(ind) for ind in population]
        for ind, sc in zip(population, scores):
            self.update(ind, sc)
        return scores

    def state_dict(self) -> Dict[str, Any]:
        return {"k": self.k, "archive_size": self.archive_size, "threshold": self.threshold,
                "archive_prob": self.archive_prob, "archive": [a.copy() if hasattr(a, "copy") else a for a in self.archive],
                "history": list(self.history), "insertions": self.insertions,
                "rng_state": self.rng.bit_generator.state}

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "NoveltySearch":
        obj = cls(k=int(state.get("k", 4)), archive_size=int(state.get("archive_size", 64)),
                  threshold=float(state.get("threshold", 0.08)),
                  archive_prob=float(state.get("archive_prob", 0.25)))
        obj.archive = list(state.get("archive", []))
        obj.history = list(state.get("history", []))
        obj.insertions = int(state.get("insertions", 0))
        if "rng_state" in state:
            obj.rng.bit_generator.state = state["rng_state"]
        return obj
