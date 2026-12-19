"""Adaptive mutation operator selection via UCB1, Thompson Sampling and contextual LinUCB."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


MUTATION_ARMS: List[str] = [
    "parameter", "change_type", "operator", "add_primitive", "remove_primitive",
    "split_primitive", "duplicate_subtree", "symmetry", "repetition",
    "dict_extract", "dict_reuse", "simplify",
]


@dataclass
class ArmStats:
    name: str
    attempts: int = 0
    successes: int = 0
    invalid: int = 0
    accepted: int = 0
    improvements: int = 0
    total_reward: float = 0.0
    total_time: float = 0.0
    total_evals: int = 0

    @property
    def average_reward(self) -> float:
        return self.total_reward / max(1, self.attempts)

    @property
    def improvement_frequency(self) -> float:
        return self.improvements / max(1, self.attempts)

    @property
    def success_rate(self) -> float:
        return self.successes / max(1, self.attempts)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "attempts": self.attempts, "successes": self.successes,
                "invalid": self.invalid, "accepted": self.accepted,
                "improvements": self.improvements, "total_reward": self.total_reward,
                "average_reward": self.average_reward,
                "improvement_frequency": self.improvement_frequency,
                "success_rate": self.success_rate, "total_time": self.total_time,
                "total_evals": self.total_evals}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "ArmStats":
        st = ArmStats(str(d.get("name", "")))
        for k in ("attempts", "successes", "invalid", "accepted", "improvements", "total_evals"):
            if k in d:
                setattr(st, k, int(d[k]))
        for k in ("total_reward", "total_time"):
            if k in d:
                setattr(st, k, float(d[k]))
        return st


class MutationBandit:
    """Multi-armed bandit over structural/continuous mutation operators.

    Policies: fixed (probability weighted reference), ucb1, thompson, contextual.
    """

    def __init__(self, policy: str = "fixed", arms: Optional[Sequence[str]] = None,
                 exploration_c: float = 1.1, alpha: float = 1.0,
                 exploration: float = 0.05, min_trials: int = 1,
                 seed: int = 7, context_dim: int = 8):
        if policy not in ("fixed", "ucb1", "thompson", "contextual"):
            raise ValueError(f"unknown mutation policy '{policy}'")
        self.policy = policy
        self.arms = list(arms or MUTATION_ARMS)
        self.exploration_c = float(exploration_c)
        self.alpha = float(alpha)
        self.exploration = float(exploration)
        self.min_trials = max(0, int(min_trials))
        self.context_dim = int(context_dim)
        self.rng = np.random.default_rng(int(seed))
        self.stats: Dict[str, ArmStats] = {a: ArmStats(a) for a in self.arms}
        # Fixed baseline probabilities: parameter/change/add/split dominate, matching legacy.
        fixed_weights = {
            "parameter": 2.0, "change_type": 1.0, "operator": 1.0,
            "add_primitive": 0.8, "remove_primitive": 1.4, "split_primitive": 0.7,
            "duplicate_subtree": 0.7, "symmetry": 0.8, "repetition": 0.8,
            "dict_extract": 2.0, "dict_reuse": 2.0, "simplify": 0.8,
        }
        self.fixed_probabilities = np.asarray([fixed_weights.get(a, 1.0) for a in self.arms], dtype=np.float64)
        if self.fixed_probabilities.sum() <= 0:
            self.fixed_probabilities = np.ones(len(self.arms))
        self.fixed_probabilities /= self.fixed_probabilities.sum()
        # Contextual LinUCB matrices per arm.
        d = 1 + self.context_dim
        self.A = [np.eye(d, dtype=np.float64) * 1.0 for _ in self.arms]
        self.b = [np.zeros(d, dtype=np.float64) for _ in self.arms]
        self.thompson_alpha = np.ones(len(self.arms), dtype=np.float64) * max(1e-3, self.alpha)
        self.thompson_beta = np.ones(len(self.arms), dtype=np.float64) * max(1e-3, self.alpha)
        self.total_attempts = 0
        self.history: List[Dict[str, Any]] = []

    @property
    def _arm_count(self) -> int:
        return len(self.arms)

    def _context_vector(self, context: Optional[Sequence[float]]) -> np.ndarray:
        if context is None:
            c = np.zeros(self.context_dim, dtype=np.float64)
        else:
            arr = np.asarray(context, dtype=np.float64).ravel()
            c = np.zeros(self.context_dim, dtype=np.float64)
            c[:min(len(c), len(arr))] = arr[:self.context_dim]
        # Clip context features to stable range.
        c = np.nan_to_num(c, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.concatenate([[1.0], np.clip(c, -4.0, 4.0)])

    def select(self, context: Optional[Sequence[float]] = None) -> str:
        # Exploration floor: ensure each arm is attempted at least min_trials times.
        for a in self.arms:
            if self.stats[a].attempts < self.min_trials:
                return a
        if self.rng.random() < self.exploration:
            return str(self.arms[int(self.rng.integers(0, len(self.arms)))])
        if self.policy == "fixed":
            # Do not select arms with zero fixed probability (e.g. simplify in legacy mode).
            return str(self.rng.choice(self.arms, p=self.fixed_probabilities))
        counts = np.asarray([self.stats[a].attempts for a in self.arms], dtype=np.float64)
        means = np.asarray([self.stats[a].average_reward for a in self.arms], dtype=np.float64)
        if self.policy == "ucb1":
            total = max(1.0, float(np.sum(counts)))
            bonus = self.exploration_c * np.sqrt(np.log(total + 1.0) / np.maximum(counts, 1.0))
            # Normalize reward scale to [0,1] via stats; tiny optimistic bonus for untried arms.
            scores = means + bonus
            return str(self.arms[int(np.argmax(scores))])
        if self.policy == "thompson":
            samples = np.asarray([self.rng.beta(max(1e-3, self.thompson_alpha[i]),
                                                max(1e-3, self.thompson_beta[i]))
                                  for i in range(len(self.arms))], dtype=np.float64)
            return str(self.arms[int(np.argmax(samples))])
        # Contextual LinUCB.
        phi = self._context_vector(context)
        scores = np.zeros(len(self.arms), dtype=np.float64)
        for i in range(len(self.arms)):
            Ainv = np.linalg.inv(self.A[i] + 1e-8 * np.eye(len(phi)))
            theta = Ainv @ self.b[i]
            ucb = self.alpha * math.sqrt(max(0.0, float(phi @ Ainv @ phi)))
            scores[i] = float(theta @ phi) + self.exploration_c * ucb
        return str(self.arms[int(np.argmax(scores))])

    def update(self, arm: str, reward: float, *, success: bool = True, invalid: bool = False,
               accepted: bool = False, improved: bool = False, elapsed: float = 0.0,
               evals: int = 0, context: Optional[Sequence[float]] = None) -> None:
        if arm not in self.stats:
            raise KeyError(f"unknown mutation arm '{arm}'")
        r = float(reward)
        if not math.isfinite(r):
            r = -1.0
        r = float(np.clip(r, -1.0, 1.0))
        st = self.stats[arm]
        st.attempts += 1
        st.successes += int(bool(success))
        st.invalid += int(bool(invalid))
        st.accepted += int(bool(accepted))
        st.improvements += int(bool(improved))
        st.total_reward += r
        st.total_time += float(elapsed)
        st.total_evals += int(evals)
        idx = self.arms.index(arm)
        rn = (r + 1.0) * 0.5 if r < -1.0 or r > 1.0 else (0.5 + 0.5 * r)  # map [-1,1] -> [0,1]
        # Beta updates using fractional success/failure pseudo-counts.
        self.thompson_alpha[idx] += max(0.0, rn)
        self.thompson_beta[idx] += max(0.0, 1.0 - rn)
        phi = self._context_vector(context)
        self.A[idx] += np.outer(phi, phi)
        self.b[idx] += rn * phi
        self.total_attempts += 1
        self.history.append({"arm": arm, "reward": r, "attempts": self.total_attempts,
                             "accepted": bool(accepted), "invalid": bool(invalid)})

    def observe_outcome(self, arm: str, reward: float, provisional: float = 0.0,
                        accepted: bool = False, improved: bool = False,
                        context: Optional[Sequence[float]] = None) -> None:
        """Update reward statistics for an already-counted attempt without double counting."""
        if arm not in self.stats:
            return
        st = self.stats[arm]
        r = float(np.clip(reward if math.isfinite(reward) else -1.0, -1.0, 1.0))
        st.total_reward += (r - float(provisional))
        st.accepted += int(bool(accepted))
        st.improvements += int(bool(improved))
        delta = 0.5 * (r - float(provisional))
        if abs(delta) > 1e-12:
            idx = self.arms.index(arm)
            # Keep posterior parameters positive while incorporating the outcome evidence.
            if delta >= 0:
                self.thompson_alpha[idx] += delta
                self.thompson_beta[idx] = max(1e-3, self.thompson_beta[idx] - delta)
            else:
                self.thompson_beta[idx] += (-delta)
                self.thompson_alpha[idx] = max(1e-3, self.thompson_alpha[idx] + delta)
            phi = self._context_vector(context)
            self.b[idx] += delta * phi
        self.history.append({"arm": arm, "reward": r, "outcome": True,
                             "accepted": bool(accepted), "attempts": self.total_attempts})

    def stats_payload(self) -> Dict[str, Any]:
        return {"policy": self.policy, "total_attempts": self.total_attempts,
                "arms": [self.stats[a].to_dict() for a in self.arms],
                "exploration_c": self.exploration_c, "exploration": self.exploration}

    def state_dict(self) -> Dict[str, Any]:
        return {"policy": self.policy, "arms": list(self.arms),
                "exploration_c": self.exploration_c, "alpha": self.alpha,
                "exploration": self.exploration, "min_trials": self.min_trials,
                "context_dim": self.context_dim, "seed": int(self.rng.bit_generator._seed_seq.entropy if hasattr(self.rng.bit_generator, "_seed_seq") else 0),
                "rng_state": self.rng.bit_generator.state,
                "stats": {a: self.stats[a].to_dict() for a in self.arms},
                "A": [a.copy() for a in self.A], "b": [b.copy() for b in self.b],
                "thompson_alpha": self.thompson_alpha.copy(), "thompson_beta": self.thompson_beta.copy(),
                "total_attempts": self.total_attempts, "history": list(self.history[-500:])}

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "MutationBandit":
        obj = cls(policy=state.get("policy", "fixed"), arms=state.get("arms"),
                  exploration_c=float(state.get("exploration_c", 1.1)),
                  alpha=float(state.get("alpha", 1.0)),
                  exploration=float(state.get("exploration", 0.05)),
                  min_trials=int(state.get("min_trials", 1)),
                  context_dim=int(state.get("context_dim", 8)))
        obj.stats = {a: ArmStats.from_dict(state.get("stats", {}).get(a, {"name": a})) for a in obj.arms}
        obj.A = [np.asarray(a, dtype=np.float64).copy() for a in state.get("A", obj.A)]
        obj.b = [np.asarray(b, dtype=np.float64).copy() for b in state.get("b", obj.b)]
        if "thompson_alpha" in state:
            obj.thompson_alpha = np.asarray(state["thompson_alpha"], dtype=np.float64).copy()
            obj.thompson_beta = np.asarray(state["thompson_beta"], dtype=np.float64).copy()
        obj.total_attempts = int(state.get("total_attempts", 0))
        obj.history = list(state.get("history", []))
        if "rng_state" in state:
            obj.rng.bit_generator.state = state["rng_state"]
        return obj


def mutation_context(ind: Any, generation: int = 0, population_size: int = 1,
                     diversity: float = 0.0, archive_improvement: float = 0.0,
                     recent_improvement: float = 0.0) -> List[float]:
    """Normalized contextual features for adaptive mutation selection."""
    m = getattr(ind, "metrics", {}) or {}
    prims = float(m.get("primitives", 0.0)) / 24.0
    size = math.log1p(float(m.get("serialized_bytes", 0.0)) / 16384.0) / 8.0
    rms = math.log1p(float(m.get("sdf_rms", 0.0)) / 0.01) / 5.0
    gen = math.log1p(max(0, int(generation))) / 5.0
    rank = float(getattr(ind, "rank", 0.0)) / 8.0
    depth = float(m.get("max_depth", getattr(ind, "max_model_depth", lambda: 0)()))
    depth = min(1.0, depth / 8.0)
    dicts = math.log1p(float(m.get("dictionary_entries", len(getattr(ind, "dicts", []))))) / 4.0
    return [prims, size, rms, gen, rank, depth, dicts,
            float(np.clip(0.5 * diversity + 0.25 * archive_improvement + 0.25 * recent_improvement, -1.0, 1.0))]


def compute_mutation_reward(before_metrics: Dict[str, Any], after_metrics: Dict[str, Any],
                            accepted: bool, archive_improved: bool = False,
                            novelty_delta: float = 0.0, invalid: bool = False,
                            elapsed: float = 0.0, eval_cost: int = 0) -> float:
    """Normalized scalar reward for a mutation action in roughly [-1, 1]."""
    if invalid or not after_metrics:
        return -0.75
    def acc(m):
        rms = float(m.get("sdf_rms", 1.0)); mx = float(m.get("surface_max", 1.0))
        nrm = float(m.get("normal_mean_deg", 45.0)) / 45.0
        lod = float(m.get("lod_weighted_error", rms))
        return math.log1p(max(0.0, rms) / 0.01) + 0.35 * math.log1p(max(0.0, mx) / 0.01) + 0.05 * nrm + 0.15 * math.log1p(max(0.0, lod) / 0.01)
    def cost(m):
        size = math.log1p(float(m.get("serialized_bytes", 0.0)) / 4096.0)
        gpu = math.log1p(max(0.0, float(m.get("gpu_eval_cost", 0.0))))
        return 0.55 * size + 0.25 * gpu + 0.20 * math.log1p(float(m.get("primitives", 0.0)))
    a0 = acc(before_metrics); a1 = acc(after_metrics)
    c0 = cost(before_metrics); c1 = cost(after_metrics)
    acc_gain = (a0 - a1) / max(1.0, abs(a0) + 1.0)
    cost_gain = (c0 - c1) / max(1.0, abs(c0) + 1.0)
    reward = 0.55 * float(np.clip(acc_gain * 4.0, -1.0, 1.0))
    reward += 0.25 * float(np.clip(cost_gain * 4.0, -1.0, 1.0))
    reward += 0.10 if accepted else -0.05
    reward += 0.10 if archive_improved else 0.0
    reward += 0.05 * float(np.clip(novelty_delta * 2.0, -1.0, 1.0))
    if elapsed > 0:
        reward -= min(0.10, elapsed * 0.01)
    if eval_cost > 0:
        reward -= min(0.10, eval_cost * 1e-4)
    return float(np.clip(reward, -1.0, 1.0))
