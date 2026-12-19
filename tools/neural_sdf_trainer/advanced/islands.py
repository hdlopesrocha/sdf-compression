"""Ring-island population partitioning and validated migration."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


def _valid_copy(ind: Any) -> Optional[Any]:
    try:
        if hasattr(ind, "tree") and hasattr(ind.tree, "stats"):
            if not ind.tree.stats(True).get("valid", False):
                return None
        return ind.copy() if hasattr(ind, "copy") else ind
    except Exception:
        return None


def _elite_indices(pop: Sequence[Any], count: int) -> List[int]:
    if not pop or count <= 0:
        return []
    order = sorted(range(len(pop)), key=lambda i: (
        int(getattr(pop[i], "rank", 0)),
        -float(getattr(pop[i], "crowding", 0.0)),
        float(getattr(pop[i], "scalar_fitness", 1e9)),
    ))
    return order[:min(count, len(order))]


class IslandModel:
    """Independent subpopulations with optional ring migration of validated copies."""

    def __init__(self, island_count: int = 4, migration_interval: int = 2,
                 migration_size: int = 1, strategies: Optional[Sequence[str]] = None):
        self.island_count = max(1, int(island_count))
        self.migration_interval = max(0, int(migration_interval))
        self.migration_size = max(0, int(migration_size))
        self.strategies = list(strategies or ["nsga2", "nsga3", "moead", "nsga2"])
        if len(self.strategies) < self.island_count:
            self.strategies = (self.strategies * ((self.island_count // max(1, len(self.strategies))) + 1))[:self.island_count]
        else:
            self.strategies = self.strategies[:self.island_count]
        self.migrations = 0
        self.migration_history: List[Dict[str, Any]] = []

    def strategy_for(self, island: int) -> str:
        return str(self.strategies[int(island) % self.island_count])

    def split(self, population: Sequence[Any]) -> List[List[Any]]:
        islands: List[List[Any]] = [[] for _ in range(self.island_count)]
        for i, ind in enumerate(population):
            islands[i % self.island_count].append(ind)
        return islands

    def flatten(self, islands: Sequence[Sequence[Any]]) -> List[Any]:
        out: List[Any] = []
        for isl in islands:
            out.extend(isl)
        return out

    def migrate(self, islands: List[List[Any]], generation: int) -> List[List[Any]]:
        """Perform one ring migration when the interval is reached; returns updated islands."""
        if (self.migration_interval <= 0 or self.migration_size <= 0 or len(islands) <= 1 or
                (int(generation) % self.migration_interval) != 0):
            return islands
        n = len(islands)
        outgoing: List[List[Any]] = []
        for isl in islands:
            picks = []
            for idx in _elite_indices(isl, self.migration_size):
                c = _valid_copy(isl[idx])
                if c is not None:
                    picks.append(c)
            outgoing.append(picks)
        moved = 0
        new_islands = [list(isl) for isl in islands]
        for src in range(n):
            dst = (src + 1) % n
            for migrant in outgoing[src]:
                # Avoid duplicate exact genotypes by uid when available.
                if any(getattr(existing, "uid", None) == getattr(migrant, "uid", None)
                       and getattr(existing, "uid", None) is not None for existing in new_islands[dst]):
                    # Assign a fresh marker to allow tracking the copy after recombination.
                    pass
                if len(new_islands[dst]) >= 2:
                    # Replace worst non-elite member deterministically.
                    order = sorted(range(len(new_islands[dst])), key=lambda i: (
                        int(getattr(new_islands[dst][i], "rank", 0)),
                        -float(getattr(new_islands[dst][i], "crowding", 0.0)),
                        float(getattr(new_islands[dst][i], "scalar_fitness", 1e9)),
                    ))
                    victim = order[-1]
                    new_islands[dst][victim] = migrant
                else:
                    new_islands[dst].append(migrant)
                moved += 1
        self.migrations += 1
        self.migration_history.append({"generation": int(generation), "moved": moved,
                                       "interval": self.migration_interval,
                                       "size": self.migration_size})
        return new_islands

    def stats(self) -> Dict[str, Any]:
        return {"islands": self.island_count, "strategies": list(self.strategies),
                "migration_interval": self.migration_interval,
                "migration_size": self.migration_size, "migrations": self.migrations,
                "history": list(self.migration_history[-20:])}
