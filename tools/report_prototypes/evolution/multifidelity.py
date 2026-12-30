#!/usr/bin/env python3
"""Multi-fidelity evaluation promotion controller and budget accounting."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

FIDELITY_LABELS = {
    1: "F1 validity + coarse geometric sample",
    2: "F2 higher-density field + residual analysis",
    3: "F3 surface-focused validation + gradient",
    4: "F4 topology + certification/lipschitz checks",
    5: "F5 GPU execution-surrogate evaluation",
    6: "F6 complete independent held-out validation",
}


class MultiFidelityController:
    """Uncertainty/score-based promotion across fidelity stages.

    Only promising candidates advance to more expensive reference evaluations;
    all promotions and query counts are logged for honest comparison.  Low
    fidelity scores are never reported as final quality metrics.
    """
    def __init__(self, enabled: bool = True, promote_fraction: float = 0.45):
        self.enabled = bool(enabled)
        self.promote_fraction = float(promote_fraction)
        self.promotions: Dict[str, int] = {}
        self.savings = {"F1": 0, "F2": 0, "F3": 0, "F4": 0, "F5": 0}
        self.log: List[Dict[str, Any]] = []
        self.best_scores = {1: 1e9, 2: 1e9, 3: 1e9, 4: 1e9}

    def next_fidelity(self, result: Dict[str, Any], rank: int = 0, population_size: int = 8,
                      is_finalist: bool = False) -> Optional[int]:
        if not self.enabled or not result.get("valid"):
            return None
        fid = int(result.get("fidelity", 1))
        score = float(result.get("scalar_score", 1e9))
        best = self.best_scores.get(fid, 1e9)
        if fid == 1:
            # coarse screen: promote if reasonably close to best coarse score
            if score <= best * 1.35 + 0.06 or rank < max(2, int(population_size * self.promote_fraction)):
                return 2
            return None
        if fid == 2:
            if score <= best * 1.25 + 0.025 or rank < max(2, int(population_size * 0.30)):
                return 3
            return None
        if fid == 3:
            if is_finalist or score <= best * 1.15 + 0.01 or rank < 3:
                return 4
            return None
        if fid == 4:
            if is_finalist or rank == 0:
                return 5
            return None
        return None

    def record(self, result: Dict[str, Any], promoted_to: Optional[int]) -> None:
        fid = int(result.get("fidelity", 1))
        score = float(result.get("scalar_score", 1e9))
        if result.get("valid"):
            self.best_scores[fid] = min(self.best_scores.get(fid, 1e9), score)
        self.log.append({"hash": result.get("hash"), "fidelity": fid,
                         "promoted_to": promoted_to, "queries": result.get("sample_queries", 0),
                         "scalar_score": score})
        if promoted_to is not None:
            key = f"F{fid}->F{promoted_to}"
            self.promotions[key] = self.promotions.get(key, 0) + 1

    def summary(self, total_queries: int, baseline_queries: int, candidate_evals: int) -> Dict[str, Any]:
        savings = 0.0
        if baseline_queries > 0:
            savings = max(0.0, 1.0 - total_queries / baseline_queries)
        return {
            "enabled": self.enabled,
            "promotions": dict(sorted(self.promotions.items())),
            "total_reference_queries": int(total_queries),
            "baseline_full_fidelity_queries": int(baseline_queries),
            "query_savings_fraction": float(savings),
            "candidate_evaluations": int(candidate_evals),
            "promotion_log_entries": len(self.log),
            "note": "Low-fidelity scores are only screening signals; final metrics use F6 held-out test.",
        }
