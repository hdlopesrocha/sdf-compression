"""MAP-Elites quality-diversity archive with configurable behavior descriptors."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .pareto import genotype_signature


def _tree_depth(node: Any) -> int:
    if hasattr(node, "op") and hasattr(node, "left"):
        return 1 + max(_tree_depth(node.left), _tree_depth(node.right))
    return 1


def _walk(node: Any):
    yield node
    if hasattr(node, "op") and hasattr(node, "left"):
        yield from _walk(node.left)
        yield from _walk(node.right)


def expression_stats(ind: Any) -> Dict[str, float]:
    tree = getattr(ind, "tree", None)
    depth = _tree_depth(tree.root) if tree is not None and getattr(tree, "root", None) is not None else 0
    primitives = 0; operators = 0; dict_refs = 0; symmetry = 0; repetition = 0; total = 0
    if tree is not None and getattr(tree, "root", None) is not None:
        for n in _walk(tree.root):
            total += 1
            if hasattr(n, "type"):
                primitives += 1
                flags = int(getattr(n, "fold_flags", 0))
                if flags & 0x07:
                    symmetry += 1
                if flags & 0x38:
                    repetition += 1
            elif hasattr(n, "op"):
                operators += 1
            elif hasattr(n, "dict_index"):
                dict_refs += 1
    return {"tree_depth": depth, "tree_nodes": total, "root_primitives": primitives,
            "root_operators": operators, "root_dict_refs": dict_refs,
            "symmetry_ratio": symmetry / max(1, primitives),
            "repetition_ratio": repetition / max(1, primitives)}


def behavior_features(ind: Any) -> Dict[str, float]:
    m = getattr(ind, "metrics", {}) or {}
    ex = expression_stats(ind)
    nodes = max(1, int(m.get("nodes", len(getattr(ind, "nodes", [])) or 1)))
    geoms = [float(m.get(k, 0.0)) for k in ("sdf_rms", "surface_max", "normal_mean_deg")]
    return {
        "primitives": float(m.get("primitives", ex["root_primitives"])),
        "complexity": float(m.get("complexity", ex["root_operators"] + ex["root_primitives"])),
        "tree_depth": float(ex["tree_depth"]),
        "symmetry_ratio": float(ex["symmetry_ratio"]),
        "repetition_usage": float(ex["repetition_ratio"]),
        "dictionary_reuse": float(m.get("dictionary_refs", ex["root_dict_refs"])),
        "dictionary_entries": float(m.get("dictionary_entries", len(getattr(ind, "dicts", [])))),
        "hierarchy_complexity": float(math.log1p(nodes)),
        "gpu_eval_cost": float(m.get("gpu_eval_cost", 0.0)),
        "geometric_complexity": float(math.log1p(100.0 * (geoms[0] + 0.5 * geoms[1] + 0.01 * geoms[2]))),
        "nodes": float(nodes),
        "serialized_bytes": float(m.get("serialized_bytes", 0.0)),
        "sdf_rms": float(m.get("sdf_rms", 1e9)),
    }


DEFAULT_DESCRIPTOR_RANGES: Dict[str, Tuple[float, float, str]] = {
    # (min, max, scale)
    "primitives": (0.0, 24.0, "linear"),
    "complexity": (0.0, 64.0, "linear"),
    "tree_depth": (1.0, 10.0, "linear"),
    "symmetry_ratio": (0.0, 1.0, "linear"),
    "repetition_usage": (0.0, 1.0, "linear"),
    "dictionary_reuse": (0.0, 32.0, "linear"),
    "dictionary_entries": (0.0, 32.0, "linear"),
    "hierarchy_complexity": (0.0, 10.0, "linear"),
    "gpu_eval_cost": (0.0, 80.0, "linear"),
    "geometric_complexity": (0.0, 4.0, "linear"),
    "nodes": (1.0, 4096.0, "log"),
    "serialized_bytes": (1.0, 1_000_000.0, "log"),
    "sdf_rms": (1e-6, 1.0, "log"),
}


class MapElitesArchive:
    """Persistent bounded MAP-Elites archive.

    Each cell is keyed by quantized behavior descriptors and retains the valid
    individual with the best scalar quality (lower is better).
    """

    def __init__(self, descriptors: Optional[Sequence[str]] = None,
                 resolutions: Optional[Sequence[int]] = None,
                 ranges: Optional[Dict[str, Tuple[float, float, str]]] = None,
                 capacity: int = 128, fitness_key: str = "scalar_fitness"):
        self.descriptors = list(descriptors or ["primitives", "tree_depth", "dictionary_entries", "gpu_eval_cost"])
        if resolutions is None:
            resolutions = [4] * len(self.descriptors)
        elif isinstance(resolutions, int):
            resolutions = [int(resolutions)] * len(self.descriptors)
        if len(resolutions) != len(self.descriptors):
            raise ValueError("resolutions must match descriptor count")
        self.resolutions = [max(1, int(r)) for r in resolutions]
        self.ranges = dict(DEFAULT_DESCRIPTOR_RANGES)
        if ranges:
            self.ranges.update(ranges)
        for d in self.descriptors:
            if d not in self.ranges:
                self.ranges[d] = (0.0, 1.0, "linear")
        self.capacity = max(1, int(capacity))
        self.fitness_key = fitness_key
        self.cells: Dict[Tuple[int, ...], Any] = {}
        self.insertions = 0
        self.replacements = 0
        self.rejected = 0
        self.history: List[Dict[str, float]] = []

    @property
    def total_cells(self) -> int:
        prod = 1
        for r in self.resolutions:
            prod *= r
        return prod

    def coverage(self) -> float:
        return len(self.cells) / float(max(1, self.total_cells))

    def __len__(self) -> int:
        return len(self.cells)

    def _bin(self, name: str, value: float) -> int:
        lo, hi, scale = self.ranges[name]
        x = float(value)
        if not math.isfinite(x):
            x = lo if x < 0 else hi
        if scale == "log":
            x = math.log(max(x, 1e-12))
            lo = math.log(max(lo, 1e-12)); hi = math.log(max(hi, lo + 1e-12))
        if hi <= lo:
            return 0
        t = (x - lo) / (hi - lo)
        t = min(max(t, 0.0), 1.0)
        idx = int(math.floor(t * self.resolutions[self.descriptors.index(name)]))
        return max(0, min(self.resolutions[self.descriptors.index(name)] - 1, idx))

    def cell_key(self, ind: Any) -> Tuple[int, ...]:
        feats = behavior_features(ind)
        return tuple(self._bin(name, feats.get(name, 0.0)) for name in self.descriptors)

    def _fitness(self, ind: Any) -> float:
        metrics = getattr(ind, "metrics", {}) or {}
        val = getattr(ind, "scalar_fitness", None)
        if val is not None and math.isfinite(float(val)) and str(self.fitness_key) == "scalar_fitness":
            return float(val)
        if self.fitness_key in metrics:
            return float(metrics[self.fitness_key])
        # Fallback composite if scalar_fitness was not computed.
        acc = float(metrics.get("sdf_rms", 1e9)) + 0.35 * float(metrics.get("surface_max", 0.0))
        size = float(metrics.get("serialized_bytes", 1e9)) / 1e6
        return acc + 0.05 * size

    def _valid(self, ind: Any) -> bool:
        try:
            metrics = getattr(ind, "metrics", {}) or {}
            if not metrics:
                # allow synthetic tests where only tree is present
                pass
            if metrics and not math.isfinite(float(metrics.get("sdf_rms", 0.0))):
                return False
            tree = getattr(ind, "tree", None)
            if tree is not None and hasattr(tree, "stats"):
                st = tree.stats(True)
                if not st.get("valid", False):
                    return False
            return True
        except Exception:
            return False

    def _prune(self) -> None:
        while len(self.cells) > self.capacity:
            # Remove the worst-fitness cell; ties by oldest insertion order (dict order).
            victim_key = max(self.cells.keys(), key=lambda k: (self._fitness(self.cells[k]), -list(self.cells.keys()).index(k)))
            del self.cells[victim_key]

    def insert(self, ind: Any) -> Tuple[bool, bool]:
        """Return (changed, replaced_existing) for insertion/replacement."""
        if not self._valid(ind):
            self.rejected += 1
            return False, False
        key = self.cell_key(ind)
        new_fit = self._fitness(ind)
        if key in self.cells:
            old_fit = self._fitness(self.cells[key])
            if new_fit < old_fit:
                self.cells[key] = ind.copy() if hasattr(ind, "copy") else ind
                self.replacements += 1
                self._record_history()
                return True, True
            self.rejected += 1
            return False, False
        self.cells[key] = ind.copy() if hasattr(ind, "copy") else ind
        self.insertions += 1
        self._prune()
        self._record_history()
        return True, False

    def _record_history(self) -> None:
        self.history.append({"size": len(self.cells), "coverage": self.coverage(),
                             "insertions": self.insertions, "replacements": self.replacements,
                             "rejected": self.rejected})

    def update(self, population: Iterable[Any]) -> int:
        changed = 0
        for ind in population:
            ok, _ = self.insert(ind)
            if ok:
                changed += 1
        return changed

    def best(self, key: Optional[str] = None) -> Optional[Any]:
        if not self.cells:
            return None
        if key is None:
            return min(self.cells.values(), key=self._fitness)
        return min(self.cells.values(), key=lambda ind: float(getattr(ind, "metrics", {}).get(key, 1e18)))

    def elites(self, limit: Optional[int] = None) -> List[Any]:
        vals = sorted(self.cells.values(), key=self._fitness)
        return vals[:limit] if limit is not None else vals

    def stats(self) -> Dict[str, Any]:
        return {"size": len(self.cells), "capacity": self.capacity,
                "total_cells": self.total_cells, "coverage": self.coverage(),
                "descriptors": list(self.descriptors), "resolutions": list(self.resolutions),
                "insertions": self.insertions, "replacements": self.replacements,
                "rejected": self.rejected}

    def state_dict(self) -> Dict[str, Any]:
        return {"descriptors": list(self.descriptors), "resolutions": list(self.resolutions),
                "ranges": {k: tuple(v) for k, v in self.ranges.items()}, "capacity": self.capacity,
                "fitness_key": self.fitness_key,
                "cells": [(list(k), v.copy() if hasattr(v, "copy") else v) for k, v in self.cells.items()],
                "insertions": self.insertions, "replacements": self.replacements,
                "rejected": self.rejected, "history": list(self.history)}

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "MapElitesArchive":
        ar = cls(descriptors=state.get("descriptors"), resolutions=state.get("resolutions"),
                 ranges=state.get("ranges"), capacity=int(state.get("capacity", 128)),
                 fitness_key=state.get("fitness_key", "scalar_fitness"))
        ar.cells = {tuple(int(x) for x in k): v for k, v in state.get("cells", [])}
        ar.insertions = int(state.get("insertions", 0))
        ar.replacements = int(state.get("replacements", 0))
        ar.rejected = int(state.get("rejected", 0))
        ar.history = list(state.get("history", []))
        return ar
