#!/usr/bin/env python3
"""Discovery primitives: deterministic RNG, candidate grammar, mutation/
crossover, multi-objective Pareto utilities, learned utility models and
failure-driven candidate policies for Prompt 11.
"""
from __future__ import annotations

import copy
import hashlib
import math
import time
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import components as comp


# ---------------------------------------------------------------------------
# Deterministic JSON-serializable SplitMix64 RNG
# ---------------------------------------------------------------------------
class RNG:
    def __init__(self, seed: int = 0):
        self.state = int(seed) & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def random(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))

    def randint(self, lo: int, hi: int) -> int:
        if hi < lo:
            raise ValueError("bad range")
        return lo + int(self.next_u64() % (hi - lo + 1))

    def choice(self, seq: Sequence[Any]) -> Any:
        if not seq:
            raise ValueError("empty sequence")
        return seq[self.randint(0, len(seq) - 1)]

    def shuffle(self, seq: List[Any]) -> List[Any]:
        for i in range(len(seq) - 1, 0, -1):
            j = self.randint(0, i)
            seq[i], seq[j] = seq[j], seq[i]
        return seq

    def sample_unique(self, seq: Sequence[Any], k: int) -> List[Any]:
        idx = list(range(len(seq)))
        self.shuffle(idx)
        return [seq[i] for i in idx[:min(k, len(idx))]]

    def state_dict(self) -> int:
        return int(self.state)

    @classmethod
    def from_state(cls, state: int) -> "RNG":
        r = cls(0); r.state = int(state); return r


# ---------------------------------------------------------------------------
# Candidate grammar and mutation
# ---------------------------------------------------------------------------
BASE_PARAM_CHOICES = {
    "grid": [
        {"dim": 8, "bits": 16}, {"dim": 12, "bits": 16}, {"dim": 16, "bits": 16},
        {"dim": 8, "bits": 32}, {"dim": 12, "bits": 32}, {"dim": 16, "bits": 32},
    ],
    "wavelet": [
        {"dim": 8, "keep_fraction": 0.15, "bits": 16},
        {"dim": 8, "keep_fraction": 0.25, "bits": 16},
        {"dim": 16, "keep_fraction": 0.15, "bits": 16},
        {"dim": 16, "keep_fraction": 0.25, "bits": 16},
        {"dim": 16, "keep_fraction": 0.25, "bits": 32},
    ],
    "symbol": [
        {"dim": 8, "block_dim": 4, "n_symbols": 4, "bits": 16},
        {"dim": 8, "block_dim": 4, "n_symbols": 8, "bits": 16},
        {"dim": 12, "block_dim": 4, "n_symbols": 8, "bits": 16},
        {"dim": 12, "block_dim": 4, "n_symbols": 12, "bits": 16},
        {"dim": 16, "block_dim": 4, "n_symbols": 12, "bits": 16},
        {"dim": 16, "block_dim": 4, "n_symbols": 16, "bits": 32},
    ],
    "tensor": [
        {"dim": 8, "rank1": 2, "rank2": 3}, {"dim": 8, "rank1": 3, "rank2": 4},
        {"dim": 12, "rank1": 3, "rank2": 4}, {"dim": 12, "rank1": 4, "rank2": 6},
    ],
    "rbf": [
        {"n_centers": 16, "epsilon": 1.1, "bits": 16, "centers_mode": "farthest"},
        {"n_centers": 24, "epsilon": 1.35, "bits": 16, "centers_mode": "farthest"},
        {"n_centers": 32, "epsilon": 1.35, "bits": 16, "centers_mode": "grid"},
        {"n_centers": 40, "epsilon": 1.7, "bits": 32, "centers_mode": "farthest"},
    ],
    "region": [
        {"budget": 0.04, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
        {"budget": 0.02, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
        {"budget": 0.08, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
        {"budget": 0.04, "max_depth": 3, "min_depth": 1, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
        {"budget": 0.02, "max_depth": 1, "min_depth": 0, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
        {"budget": 0.03, "max_depth": 2, "min_depth": 0, "basis": 1, "bits": 16, "n_lattice": 4, "adapt": True},
        {"budget": 0.04, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 32, "n_lattice": 4, "adapt": True},
    ],
    "analytic_csg": [{}],
}
RESIDUAL_PARAM_CHOICES = {
    "region": [
        {"budget": 0.03, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
        {"budget": 0.015, "max_depth": 1, "min_depth": 0, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
        {"budget": 0.06, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 32, "n_lattice": 4, "adapt": True},
    ],
    "wavelet": [
        {"dim": 8, "keep_fraction": 0.25, "bits": 16},
        {"dim": 16, "keep_fraction": 0.15, "bits": 16},
    ],
    "symbol": [
        {"dim": 8, "block_dim": 4, "n_symbols": 8, "bits": 16},
        {"dim": 12, "block_dim": 4, "n_symbols": 8, "bits": 16},
    ],
    "grid": [
        {"dim": 8, "bits": 16}, {"dim": 12, "bits": 16},
    ],
    "rbf": [
        {"n_centers": 16, "epsilon": 1.35, "bits": 16, "centers_mode": "farthest"},
    ],
}
PASS_OPTIONS = [[], ["canonicalize", "algebraic", "cse_dce"],
                ["canonicalize", "algebraic", "cse_dce", "structural"]]


def make_spec(base_op: str, base_params: Dict[str, Any], residual_op: Optional[str] = None,
              residual_params: Optional[Dict[str, Any]] = None, passes: Optional[List[str]] = None) -> Dict[str, Any]:
    return comp.canonical_spec({
        "version": comp.SPEC_VERSION,
        "base": {"op": base_op, "params": dict(base_params)},
        "residual": None if residual_op is None else {"op": residual_op, "params": dict(residual_params or {})},
        "passes": list(passes or []),
    })


def manual_spec_for_shape(shape_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Human hand-selected rule baseline derived from geometry tags/catalogue."""
    tags = set(shape_meta.get("tags", []))
    if shape_meta.get("analytic_csg", False):
        return make_spec("analytic_csg", {}, passes=["canonicalize", "algebraic", "cse_dce", "structural"])
    if "terrain" in tags or "organic" in tags or "high_detail" in tags:
        return make_spec("grid", {"dim": 16, "bits": 16})
    if "high_frequency" in tags or "curved" in tags:
        return make_spec("wavelet", {"dim": 16, "keep_fraction": 0.25, "bits": 16})
    if "thin" in tags or "topology" in tags or "cavity" in tags:
        return make_spec("region", {"budget": 0.02, "max_depth": 2, "min_depth": 0, "basis": 2,
                                    "bits": 16, "n_lattice": 4, "adapt": True})
    return make_spec("region", {"budget": 0.04, "max_depth": 2, "min_depth": 0, "basis": 2,
                                "bits": 16, "n_lattice": 4, "adapt": True})


def sample_spec(rng: RNG, shape_meta: Dict[str, Any], allow_analytic: bool = True,
                residual_prob: float = 0.42) -> Dict[str, Any]:
    for _ in range(200):
        ops = ["grid", "wavelet", "symbol", "tensor", "rbf", "region"]
        if allow_analytic and shape_meta.get("analytic_csg", False):
            ops.append("analytic_csg")
        bop = rng.choice(ops)
        bparams = copy.deepcopy(rng.choice(BASE_PARAM_CHOICES[bop]))
        rop = None; rparams = None
        if bop != "analytic_csg" and rng.random() < residual_prob:
            rops = [o for o in ("region", "wavelet", "symbol", "grid", "rbf") if o != bop]
            rop = rng.choice(rops)
            rparams = copy.deepcopy(rng.choice(RESIDUAL_PARAM_CHOICES[rop]))
        passes = copy.deepcopy(rng.choice(PASS_OPTIONS))
        sp = make_spec(bop, bparams, rop, rparams, passes)
        v = comp.validate_candidate_spec(sp, shape_meta)
        if v["valid"]:
            return sp
    # fallback guaranteed valid
    return make_spec("grid", {"dim": 12, "bits": 16})


def mutate_spec(rng: RNG, spec: Dict[str, Any], shape_meta: Dict[str, Any],
                strength: int = 1, failure_hint: Optional[str] = None) -> Dict[str, Any]:
    cur = comp.canonical_spec(spec)
    for _ in range(80):
        cand = copy.deepcopy(cur)
        ops = ["grid", "wavelet", "symbol", "tensor", "rbf", "region"]
        if shape_meta.get("analytic_csg", False):
            ops.append("analytic_csg")
        n_mut = max(1, int(strength))
        for _m in range(n_mut):
            r = rng.random()
            if failure_hint == "excessive_geometric_error" or failure_hint == "incorrect_sign":
                # corrective bias: add/increase residual or increase resolution
                if cand["residual"] is None and cand["base"]["op"] != "analytic_csg":
                    rop = rng.choice(["region", "wavelet", "symbol"])
                    cand["residual"] = {"op": rop, "params": copy.deepcopy(rng.choice(RESIDUAL_PARAM_CHOICES[rop]))}
                elif cand["base"]["op"] == "region":
                    cand["base"]["params"]["max_depth"] = min(3, int(cand["base"]["params"].get("max_depth", 2)) + 1)
                    cand["residual"] = cand["residual"] or {"op": "region", "params": copy.deepcopy(RESIDUAL_PARAM_CHOICES["region"][0])}
                elif cand["base"]["op"] in ("grid", "wavelet", "symbol"):
                    # larger dim
                    curd = int(cand["base"]["params"].get("dim", 8))
                    cand["base"]["params"]["dim"] = 16 if curd < 16 else curd
                    if cand["base"]["op"] == "symbol":
                        ns = int(cand["base"]["params"].get("n_symbols", 8))
                        cand["base"]["params"]["n_symbols"] = min(16, ns + 4)
                elif cand["base"]["op"] == "analytic_csg":
                    # exact analytic already; vary passes/residual not allowed on analytic
                    cand["base"]["params"] = {}
                else:
                    rop = "region"
                    cand["residual"] = {"op": rop, "params": copy.deepcopy(RESIDUAL_PARAM_CHOICES[rop][0])}
            elif failure_hint in ("thin_feature_destruction", "lost_topology"):
                if cand["base"]["op"] == "grid" or cand["base"]["op"] == "wavelet":
                    cand["base"] = {"op": "region", "params": copy.deepcopy(rng.choice(BASE_PARAM_CHOICES["region"]))}
                elif cand["base"]["op"] == "region":
                    cand["base"]["params"]["max_depth"] = min(3, int(cand["base"]["params"].get("max_depth", 2)) + 1)
                    cand["base"]["params"]["budget"] = min(0.08, float(cand["base"]["params"].get("budget", 0.04)) * 1.5)
                if cand["residual"] is None and cand["base"]["op"] != "analytic_csg":
                    cand["residual"] = {"op": "region", "params": copy.deepcopy(RESIDUAL_PARAM_CHOICES["region"][0])}
            elif failure_hint == "poor_compression" or failure_hint == "expensive_dictionary_access":
                if cand["base"]["op"] in ("grid", "wavelet", "symbol"):
                    curd = int(cand["base"]["params"].get("dim", 16))
                    cand["base"]["params"]["dim"] = 8 if curd > 8 else curd
                    if cand["base"]["op"] == "symbol":
                        cand["base"]["params"]["n_symbols"] = max(4, int(cand["base"]["params"].get("n_symbols", 8)) // 2)
                if rng.random() < 0.5:
                    cand["residual"] = None
            elif failure_hint == "unstable_lod_transition":
                if cand["base"]["op"] == "region":
                    cand["base"]["params"]["max_depth"] = max(1, int(cand["base"]["params"].get("max_depth", 2)) - 1)
                if cand["residual"] is not None:
                    cand["residual"] = None
            else:
                # generic structural/numeric mutation
                if r < 0.32:
                    # replace/alter base op
                    bop = rng.choice(ops)
                    cand["base"] = {"op": bop, "params": copy.deepcopy(rng.choice(BASE_PARAM_CHOICES[bop]))}
                    if bop == "analytic_csg":
                        cand["residual"] = None
                elif r < 0.58 and cand["base"]["op"] != "analytic_csg":
                    # toggle/change residual
                    if cand["residual"] is None:
                        rop = rng.choice(list(RESIDUAL_PARAM_CHOICES.keys()))
                        cand["residual"] = {"op": rop, "params": copy.deepcopy(rng.choice(RESIDUAL_PARAM_CHOICES[rop]))}
                    elif rng.random() < 0.4:
                        cand["residual"] = None
                    else:
                        rop = rng.choice(list(RESIDUAL_PARAM_CHOICES.keys()))
                        cand["residual"] = {"op": rop, "params": copy.deepcopy(rng.choice(RESIDUAL_PARAM_CHOICES[rop]))}
                elif r < 0.82:
                    # mutate base params
                    bop = cand["base"]["op"]
                    choices = BASE_PARAM_CHOICES[bop]
                    if len(choices) > 1:
                        alt = [c for c in choices if c != cand["base"]["params"]]
                        if alt:
                            cand["base"]["params"] = copy.deepcopy(rng.choice(alt))
                    if cand["residual"] is not None:
                        choices_r = RESIDUAL_PARAM_CHOICES[cand["residual"]["op"]]
                        if len(choices_r) > 1 and rng.random() < 0.4:
                            alt_r = [c for c in choices_r if c != cand["residual"]["params"]]
                            if alt_r:
                                cand["residual"]["params"] = copy.deepcopy(rng.choice(alt_r))
                else:
                    cand["passes"] = copy.deepcopy(rng.choice(PASS_OPTIONS))
        cand = comp.canonical_spec(cand)
        if comp.validate_candidate_spec(cand, shape_meta)["valid"]:
            return cand
    return comp.canonical_spec(spec)


def crossover_specs(rng: RNG, a: Dict[str, Any], b: Dict[str, Any], shape_meta: Dict[str, Any]) -> Dict[str, Any]:
    a = comp.canonical_spec(a); b = comp.canonical_spec(b)
    for _ in range(30):
        base = copy.deepcopy(a["base"] if rng.random() < 0.5 else b["base"])
        if base["op"] == "analytic_csg":
            residual = None
        else:
            residual = copy.deepcopy(a["residual"] if rng.random() < 0.5 else b["residual"])
        passes = copy.deepcopy(a["passes"] if rng.random() < 0.5 else b["passes"])
        sp = comp.canonical_spec({"version": comp.SPEC_VERSION, "base": base, "residual": residual, "passes": passes})
        if comp.validate_candidate_spec(sp, shape_meta)["valid"]:
            return sp
    return a


def grammar_candidates(shape_meta: Dict[str, Any], max_items: int = 256) -> List[Dict[str, Any]]:
    """Deterministic bounded CFG enumeration: order = base op, base template,
    residual template, pass preset. Incompatible productions are pruned before
    evaluation."""
    out: List[Dict[str, Any]] = []
    seen = set()
    base_ops = ["analytic_csg", "region", "grid", "wavelet", "symbol", "tensor", "rbf"]
    if not shape_meta.get("analytic_csg", False):
        base_ops = [o for o in base_ops if o != "analytic_csg"]
    residual_options: List[Tuple[Optional[str], Optional[Dict[str, Any]]]] = [(None, None)]
    for rop, vals in RESIDUAL_PARAM_CHOICES.items():
        for v in vals:
            residual_options.append((rop, v))
    # deterministic complexity ordering: passes light/none, base templates, residuals
    for pop_i in [0, 1, 2]:
        passes = PASS_OPTIONS[pop_i]
        for bop in base_ops:
            for bvals in BASE_PARAM_CHOICES[bop]:
                res = [(None, None)] if bop == "analytic_csg" else residual_options
                for rop, rvals in res:
                    sp = make_spec(bop, bvals, rop, rvals, passes)
                    h = comp.spec_hash(sp)
                    if h in seen:
                        continue
                    if not comp.validate_candidate_spec(sp, shape_meta)["valid"]:
                        continue
                    seen.add(h); out.append(sp)
                    if len(out) >= max_items:
                        return out
    return out


# ---------------------------------------------------------------------------
# Objectives, Pareto and selection helpers
# ---------------------------------------------------------------------------
def outcome_metrics(outcome: Dict[str, Any], part: str = "val") -> Dict[str, Any]:
    m = outcome.get("metrics") or {}
    p = m.get(part) or {}
    return p if isinstance(p, dict) else {}


def selection_key(outcome: Dict[str, Any], part: str = "val") -> Tuple[Any, ...]:
    """Minimization lexicographic-ish scalar used for single-objective search;
    all individual objectives remain recorded separately in raw outcomes."""
    m = outcome.get("metrics")
    if not m or not m.get(part, {}).get("ok", False):
        return (1.0, 1e9, 1e9, 1e9)
    p = m[part]
    size = m.get("size", {})
    cpu = m.get("cpu", {})
    err = float(p.get("field_max", 1e9))
    sign = float(p.get("sign_error", 1.0))
    thin = float(p.get("thin_feature_recall", 0.0))
    iou = float(p.get("occupancy_iou", 0.0))
    topo_loss = 0.0 if p.get("topology_exact", False) else 1.0
    bytes_ = float(size.get("asset_bytes_zlib", 1e12)) / 1e6
    # Deterministic static IR complexity tie-break: measured CPU timing varies
    # across processes and is still recorded/reported in every raw outcome.
    static_nodes = float((m.get("module") or {}).get("reachable_nodes") or 0.0)
    utility = err + 0.02 * sign + 0.02 * (1.0 - thin) + 0.02 * (1.0 - iou) + 0.02 * topo_loss + 0.05 * bytes_ + 0.0001 * static_nodes
    not_feasible = 0.0 if outcome.get("feasible", False) else 1.0
    return (not_feasible, round(utility, 9), round(err, 9), int(size.get("asset_bytes_zlib", 0)))


def objective_vector(outcome: Dict[str, Any], part: str = "val") -> np.ndarray:
    """Six explicit minimization objectives preserving independent metrics."""
    m = outcome.get("metrics")
    if not m or not m.get(part, {}).get("ok", False):
        return np.array([1e3, 1.0, 1.0, 1.0, 1e9, 1e3], dtype=np.float64)
    p = m[part]
    size = m.get("size", {})
    static_nodes = float((m.get("module") or {}).get("reachable_nodes") or 0.0)
    return np.array([
        float(p.get("field_max", 1e3)),
        float(p.get("sign_error", 1.0)),
        1.0 - float(p.get("thin_feature_recall", 0.0)),
        0.0 if p.get("topology_exact", False) else 1.0,
        float(size.get("asset_bytes_zlib", 1e9)),
        static_nodes,
    ], dtype=np.float64)


OBJECTIVE_NAMES = ["val_field_max", "val_sign_error", "thin_loss", "topology_loss",
                   "asset_bytes_zlib", "ir_reachable_nodes"]


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a <= b) and np.any(a < b))


def non_dominated_indices(vectors: Sequence[np.ndarray]) -> List[int]:
    vs = [np.asarray(v, dtype=np.float64) for v in vectors]
    front = []
    for i, vi in enumerate(vs):
        if not any(dominates(vj, vi) for j, vj in enumerate(vs) if j != i and not np.array_equal(vj, vi)):
            front.append(i)
    return front


def pareto_front(records: Sequence[Dict[str, Any]], part: str = "val") -> List[Dict[str, Any]]:
    """Records have shape/spec/outcome; returns non-dominated records preserving metrics."""
    vecs = [objective_vector(r["outcome"], part) for r in records]
    idx = non_dominated_indices(vecs)
    out = []
    for i in idx:
        r = records[i]
        out.append({"shape": r["shape"], "spec": r["spec"], "spec_hash": r.get("spec_hash"),
                    "objectives": {k: float(v) for k, v in zip(OBJECTIVE_NAMES, vecs[i])},
                    "feasible": bool(r["outcome"].get("feasible", False))})
    return out


def crowding_distance(vectors: Sequence[np.ndarray]) -> np.ndarray:
    n = len(vectors)
    if n == 0:
        return np.zeros((0,))
    if n <= 2:
        return np.full(n, np.inf)
    V = np.stack(vectors).astype(np.float64)
    d = np.zeros(n)
    for j in range(V.shape[1]):
        order = np.argsort(V[:, j])
        d[order[0]] = np.inf; d[order[-1]] = np.inf
        span = V[order[-1], j] - V[order[0], j]
        if span <= 1e-12:
            continue
        for k in range(1, n - 1):
            d[order[k]] += (V[order[k + 1], j] - V[order[k - 1], j]) / span
    return d


def nsga2_select_indices(records: Sequence[Dict[str, Any]], n_select: int, part: str = "val") -> List[int]:
    if not records:
        return []
    V = [objective_vector(r["outcome"], part) for r in records]
    remaining = list(range(len(records)))
    selected: List[int] = []
    while remaining and len(selected) < n_select:
        fronts: List[List[int]] = []
        pool = list(remaining)
        while pool:
            front = []
            for i in pool:
                dominated = False
                for j in pool:
                    if i == j:
                        continue
                    if dominates(V[j], V[i]) and not np.array_equal(V[j], V[i]):
                        dominated = True; break
                if not dominated:
                    front.append(i)
            if not front:
                break
            fronts.append(front)
            pool = [i for i in pool if i not in set(front)]
        if not fronts:
            break
        first = fronts[0]
        if len(selected) + len(first) <= n_select:
            selected.extend(first)
            remaining = [i for i in remaining if i not in set(first)]
        else:
            d = crowding_distance([V[i] for i in first])
            order = sorted(range(len(first)), key=lambda k: (-d[k], first[k]))
            take = first[:]
            selected.extend([first[k] for k in order[: n_select - len(selected)]])
            break
    return selected[:n_select]


# ---------------------------------------------------------------------------
# Compact neural utility / regression helpers (training-time only, NumPy)
# ---------------------------------------------------------------------------
def _standardize(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return (X - mu) / sd, mu, sd


def fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float = 1.0) -> Dict[str, Any]:
    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]
    Xs, mu, sd = _standardize(X)
    Xa = np.column_stack([np.ones(len(Xs)), Xs])
    reg = lam * np.eye(Xa.shape[1]); reg[0, 0] = 0.0
    try:
        sol = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Y)
    except Exception:
        sol = np.linalg.lstsq(Xa, Y, rcond=None)[0]
    return {"mu": mu.tolist(), "sd": sd.tolist(), "b": sol[0].tolist(),
            "w": sol[1:].tolist(), "rows": int(len(X))}


def predict_ridge(model: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    if X.ndim == 1:
        X = X[None, :]
    mu = np.asarray(model["mu"]); sd = np.asarray(model["sd"])
    w = np.asarray(model["w"]); b = np.asarray(model["b"])
    Xs = (np.asarray(X) - mu) / sd
    return Xs @ w + b[None, :]


class MLPUtilityModel:
    """Tiny deterministic NumPy MLP regressing multiple outcome targets.
    Used only offline during candidate proposal; no neural code executes in
    any generated representation.
    """
    def __init__(self, n_in: int, hidden: int = 12, n_out: int = 3, seed: int = 17):
        self.rng = np.random.default_rng(seed)
        self.W1 = self.rng.normal(0, 0.35, size=(n_in, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = self.rng.normal(0, 0.2, size=(hidden, n_out))
        self.b2 = np.zeros(n_out)
        self.mu = np.zeros(n_in); self.sd = np.ones(n_in)
        self.ymu = np.zeros(n_out); self.ysd = np.ones(n_out)

    def fit(self, X: np.ndarray, Y: np.ndarray, epochs: int = 120, lr: float = 0.04, l2: float = 1e-4) -> Dict[str, Any]:
        X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
        Xs, self.mu, self.sd = _standardize(X)
        ymu = Y.mean(axis=0); ysd = Y.std(axis=0); ysd[ysd < 1e-9] = 1.0
        self.ymu = ymu; self.ysd = ysd
        Ys = (Y - ymu) / ysd
        mW1 = np.zeros_like(self.W1); vW1 = np.zeros_like(self.W1)
        mb1 = np.zeros_like(self.b1); vb1 = np.zeros_like(self.b1)
        mW2 = np.zeros_like(self.W2); vW2 = np.zeros_like(self.W2)
        mb2 = np.zeros_like(self.b2); vb2 = np.zeros_like(self.b2)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for step in range(1, epochs + 1):
            Z = np.tanh(Xs @ self.W1 + self.b1)
            P = Z @ self.W2 + self.b2
            E = (P - Ys) / max(len(Xs), 1)
            gW2 = Z.T @ E + l2 * self.W2
            gb2 = E.sum(axis=0)
            dZ = (E @ self.W2.T) * (1.0 - Z * Z)
            gW1 = Xs.T @ dZ + l2 * self.W1
            gb1 = dZ.sum(axis=0)
            for arr, g, m, v in ((self.W2, gW2, mW2, vW2), (self.b2, gb2, mb2, vb2),
                                 (self.W1, gW1, mW1, vW1), (self.b1, gb1, mb1, vb1)):
                m[:] = beta1 * m + (1 - beta1) * g
                v[:] = beta2 * v + (1 - beta2) * g * g
                mh = m / (1 - beta1 ** step); vh = v / (1 - beta2 ** step)
                arr -= lr * mh / (np.sqrt(vh) + eps)
        pred = self.predict(X)
        mse = float(np.mean((pred - Y) ** 2))
        return {"rows": int(len(X)), "epochs": epochs, "mse": mse, "hidden": int(self.W1.shape[1])}

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        Xs = (X - self.mu) / self.sd
        Z = np.tanh(Xs @ self.W1 + self.b1)
        Ys = Z @ self.W2 + self.b2
        return Ys * self.ysd + self.ymu

    def to_dict(self) -> Dict[str, Any]:
        return {"W1": self.W1.tolist(), "b1": self.b1.tolist(), "W2": self.W2.tolist(),
                "b2": self.b2.tolist(), "mu": self.mu.tolist(), "sd": self.sd.tolist(),
                "ymu": self.ymu.tolist(), "ysd": self.ysd.tolist()}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MLPUtilityModel":
        m = cls(len(d["mu"]), len(d["b1"]), len(d["b2"]))
        m.W1 = np.asarray(d["W1"]); m.b1 = np.asarray(d["b1"])
        m.W2 = np.asarray(d["W2"]); m.b2 = np.asarray(d["b2"])
        m.mu = np.asarray(d["mu"]); m.sd = np.asarray(d["sd"])
        m.ymu = np.asarray(d["ymu"]); m.ysd = np.asarray(d["ysd"])
        return m


def learned_target_vector(outcome: Dict[str, Any], part: str = "val") -> np.ndarray:
    m = outcome.get("metrics")
    if not m or not m.get(part, {}).get("ok", False):
        return np.array([math.log(1.0 + 1.0), math.log(1e7), 0.0])  # huge error/bytes, infeasible
    p = m[part]
    size = m.get("size", {})
    field = max(float(p.get("field_max", 1.0)), 1e-5)
    bytes_ = max(float(size.get("asset_bytes_zlib", 1e7)), 1.0)
    feas = 1.0 if outcome.get("feasible", False) else 0.0
    return np.array([math.log1p(field), math.log(bytes_), feas])


def predicted_utility(target: np.ndarray) -> float:
    """Lower is better predicted utility from [log error, log bytes, feasible]."""
    return float(target[0] * 2.0 + 0.025 * target[1] - 0.25 * target[2])


# ---------------------------------------------------------------------------
# Failure classification / policy helpers
# ---------------------------------------------------------------------------
def primary_failure_label(labels: Sequence[str]) -> Optional[str]:
    priority = ["excessive_geometric_error", "incorrect_sign", "lost_topology",
                "thin_feature_destruction", "numerical_instability", "unstable_lod_transition",
                "poor_compression", "expensive_dictionary_access", "high_register_pressure",
                "excessive_shader_complexity", "malformed_candidate", "incompatible_composition"]
    for p in priority:
        if p in labels:
            return p
    return labels[0] if labels else None


def summarize_failure_counters(history: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    c = Counter()
    for h in history:
        for lab in h.get("failure_labels", []):
            c[lab] += 1
    return dict(sorted(c.items()))
