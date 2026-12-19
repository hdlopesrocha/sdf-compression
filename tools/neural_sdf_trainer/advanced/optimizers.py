"""Continuous parameter codecs and optimizers (CMA-ES, DE, Adam, L-BFGS, hybrid).

The parameter codec edits only continuous parameters of existing expression/dictionary
trees.  Discrete primitive types, operator opcodes and tree topology are never changed.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..model import (
    PrimitiveNode, DictRefNode, LocalPolyDictNode, PolyNode, OperatorNode, ExprTree,
    OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT, OP_SMOOTH_SUBTRACT,
    FOLD_REPEAT_X, FOLD_REPEAT_Y, FOLD_REPEAT_Z, FOLD_RADIAL,
    _quat_normalize,
)


# ---------------------------------------------------------------------------
# Small tree helpers (avoid circular import with evolution.py)
# ---------------------------------------------------------------------------
def _get_node(root: Any, path: Sequence[str]) -> Any:
    node = root
    for step in path:
        node = node.left if step == "L" else node.right
    return node


def _replace_node(root: Any, path: Sequence[str], new_node: Any) -> Any:
    if not path:
        return new_node
    if path[0] == "L":
        return OperatorNode(root.op, _replace_node(root.left, path[1:], new_node), root.right, root.k)
    return OperatorNode(root.op, root.left, _replace_node(root.right, path[1:], new_node), root.k)


def _iter_paths(root: Any, path: Tuple[str, ...] = ()):
    yield root, path
    if isinstance(root, OperatorNode):
        yield from _iter_paths(root.left, path + ("L",))
        yield from _iter_paths(root.right, path + ("R",))


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return _quat_normalize(np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64))


def _quat_from_rotvec(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64)
    ang = float(np.linalg.norm(r))
    if ang < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = r / ang
    s = math.sin(0.5 * ang)
    return _quat_normalize(np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * ang)]))


POSITIVE_SHAPE_IDX = {
    0: [0], 1: [0, 1, 2], 2: [0, 1, 2], 3: [0, 1, 2, 3],
    4: [0, 1], 5: [0, 1], 6: [0, 1, 2], 7: [0, 1], 8: [],
}


@dataclass
class _Var:
    kind: str
    index: int = 0
    lo: float = -1.0
    hi: float = 1.0


@dataclass
class _Block:
    container: Optional[int]     # None => root tree; int => dictionary index
    path: Tuple[str, ...]
    base: Any
    variables: List[_Var]
    offset: int


class TreeParameterCodec:
    """Encode/decode continuous parameters of a fixed expression tree and dictionaries."""

    def __init__(self, tree: ExprTree, dicts: Sequence[dict], root_half: float = 0.62,
                 bounds_scale: float = 1.0):
        self.root_half = float(root_half)
        self.bounds_scale = max(0.05, float(bounds_scale))
        self.base_tree = tree.copy()
        self.base_dicts = []
        for e in dicts:
            de = copy.deepcopy(e)
            de["tree"] = e["tree"].copy() if e.get("tree") is not None else None
            self.base_dicts.append(de)
        self.blocks: List[_Block] = []
        self._collect_blocks()
        self.bounds = np.asarray([[v.lo, v.hi] for b in self.blocks for v in b.variables],
                                 dtype=np.float64).reshape(-1, 2)
        self.dim = int(self.bounds.shape[0])

    def _collect_blocks(self) -> None:
        offset = 0

        def add_container(container: Optional[int], tree: Optional[ExprTree]):
            nonlocal offset
            if tree is None or tree.root is None:
                return
            for node, path in _iter_paths(tree.root):
                block = self._make_block(container, path, node, offset)
                if block is not None:
                    self.blocks.append(block)
                    offset += len(block.variables)

        add_container(None, self.base_tree)
        for i, ent in enumerate(self.base_dicts):
            add_container(i, ent.get("tree"))

    def _make_block(self, container: Optional[int], path: Tuple[str, ...], node: Any, offset: int) -> Optional[_Block]:
        R = self.root_half * self.bounds_scale
        variables: List[_Var] = []
        if isinstance(node, (PrimitiveNode, DictRefNode)):
            variables += [_Var("center", i, -1.5 * R, 1.5 * R) for i in range(3)]
            variables += [_Var("rotvec", i, -math.pi, math.pi) for i in range(3)]
            variables += [_Var("scale_log", i, math.log(0.02), math.log(4.0)) for i in range(3)]
            if isinstance(node, PrimitiveNode):
                for idx in POSITIVE_SHAPE_IDX[int(node.type)]:
                    variables.append(_Var("shape_log" if int(node.type) != 3 else "shape_log", idx,
                                          math.log(0.006), math.log(2.0)))
                if int(node.type) == 8:
                    variables.append(_Var("shape_plane", 0, -1.5 * R, 1.5 * R))
            variables += [_Var("amp_log", 0, math.log(0.01), math.log(6.0)),
                          _Var("bias", 0, -1.5 * R, 1.5 * R)]
            for axis, bit in enumerate((FOLD_REPEAT_X, FOLD_REPEAT_Y, FOLD_REPEAT_Z)):
                if int(node.fold_flags) & bit:
                    variables.append(_Var("fold_repeat_log", axis, math.log(0.02), math.log(2.0)))
            if int(node.fold_flags) & FOLD_RADIAL:
                variables.append(_Var("fold_radial", 3, 1.5, 16.0))
        elif isinstance(node, PolyNode):
            variables += [_Var("poly", i, -8.0, 8.0) for i in range(10)]
        elif isinstance(node, LocalPolyDictNode):
            variables += [_Var("local_scale_log", 0, math.log(0.01), math.log(12.0)),
                          _Var("local_bias", 0, -2.0, 2.0)]
        elif isinstance(node, OperatorNode) and int(node.op) in (
                OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT, OP_SMOOTH_SUBTRACT):
            variables.append(_Var("op_k_log", 0, math.log(5e-5), math.log(2.0)))
        if not variables:
            return None
        return _Block(container, path, node.copy(), variables, offset)

    def encode(self, tree: Optional[ExprTree] = None, dicts: Optional[Sequence[dict]] = None) -> np.ndarray:
        # The codec base is fixed; encode simply reads base parameters.  Passing new trees
        # is not supported because the tree structure must remain exactly fixed.
        z = np.zeros(self.dim, dtype=np.float64)
        for b in self.blocks:
            node = b.base
            for j, v in enumerate(b.variables):
                value = self._encode_var(node, v)
                z[b.offset + j] = float(np.clip(value, v.lo, v.hi))
        return z

    @staticmethod
    def _encode_var(node: Any, v: _Var) -> float:
        if v.kind == "center":
            return float(node.center[v.index])
        if v.kind == "rotvec":
            return 0.0
        if v.kind == "scale_log":
            s = float(node.scale[v.index])
            sgn = -1.0 if s < 0 else 1.0
            return math.log(max(abs(s), 0.02))
        if v.kind in ("shape_log",):
            return math.log(max(abs(float(node.shape[v.index])), 0.006))
        if v.kind == "shape_plane":
            return float(node.shape[0])
        if v.kind == "amp_log":
            a = float(node.amp)
            return math.log(max(abs(a), 0.01))
        if v.kind == "bias":
            return float(node.bias)
        if v.kind == "fold_repeat_log":
            return math.log(max(abs(float(node.fold_params[v.index])), 0.02))
        if v.kind == "fold_radial":
            return float(node.fold_params[3])
        if v.kind == "poly":
            return float(node.coeffs[v.index])
        if v.kind == "local_scale_log":
            return math.log(max(abs(float(node.scale)), 0.01))
        if v.kind == "local_bias":
            return float(node.bias)
        if v.kind == "op_k_log":
            return math.log(max(float(node.k), 5e-5))
        return 0.0

    def _decode_block(self, b: _Block, z: np.ndarray) -> Any:
        node = b.base.copy()
        vals = z[b.offset:b.offset + len(b.variables)]
        for v, raw in zip(b.variables, vals):
            val = float(np.clip(raw, v.lo, v.hi))
            if v.kind == "center":
                node.center = np.asarray(node.center, dtype=np.float64).copy()
                node.center[v.index] = val
            elif v.kind == "rotvec":
                if v.index == 2:
                    rot = np.array([vals[0], vals[1], vals[2]], dtype=np.float64)
                    node.quat = _quat_mul(_quat_from_rotvec(rot), _quat_normalize(node.quat))
            elif v.kind == "scale_log":
                node.scale = np.asarray(node.scale, dtype=np.float64).copy()
                sgn = -1.0 if node.scale[v.index] < 0 else 1.0
                node.scale[v.index] = sgn * math.exp(val)
            elif v.kind == "shape_log":
                node.shape = np.asarray(node.shape, dtype=np.float64).copy()
                node.shape[v.index] = math.exp(val)
            elif v.kind == "shape_plane":
                node.shape = np.asarray(node.shape, dtype=np.float64).copy()
                node.shape[0] = val
            elif v.kind == "amp_log":
                sgn = -1.0 if float(node.amp) < 0 else 1.0
                node.amp = sgn * math.exp(val)
            elif v.kind == "bias":
                node.bias = val
            elif v.kind == "fold_repeat_log":
                node.fold_params = np.asarray(node.fold_params, dtype=np.float64).copy()
                node.fold_params[v.index] = math.exp(val)
            elif v.kind == "fold_radial":
                node.fold_params = np.asarray(node.fold_params, dtype=np.float64).copy()
                node.fold_params[3] = val
            elif v.kind == "poly":
                node.coeffs = np.asarray(node.coeffs, dtype=np.float64).copy()
                node.coeffs[v.index] = val
            elif v.kind == "local_scale_log":
                sgn = -1.0 if float(node.scale) < 0 else 1.0
                node.scale = sgn * math.exp(val)
            elif v.kind == "local_bias":
                node.bias = val
            elif v.kind == "op_k_log":
                node.k = math.exp(val)
        # Keep rounded-box radius below the box half dimensions.
        if isinstance(node, PrimitiveNode) and int(node.type) == 3 and len(node.shape) >= 4:
            node.shape[3] = max(1e-5, min(float(node.shape[3]), 0.999 * float(np.min(node.shape[0:3]))))
        # Quaternion normalization and finite validity check.
        if isinstance(node, (PrimitiveNode, DictRefNode)):
            if not (np.all(np.isfinite(node.center)) and np.all(np.isfinite(node.scale)) and
                    np.all(np.isfinite(node.shape if isinstance(node, PrimitiveNode) else node.fold_params)) and
                    math.isfinite(float(node.amp)) and math.isfinite(float(node.bias))):
                return None
            node.quat = _quat_normalize(node.quat)
        return node

    def decode(self, z: np.ndarray) -> Optional[Tuple[ExprTree, List[dict]]]:
        z = np.asarray(z, dtype=np.float64)
        if z.shape != (self.dim,) or not np.all(np.isfinite(z)):
            return None
        z = np.clip(z, self.bounds[:, 0] if self.dim else z, self.bounds[:, 1] if self.dim else z)
        root = self.base_tree.root.copy()
        dicts = []
        for e in self.base_dicts:
            de = copy.deepcopy(e)
            de["tree"] = e["tree"].copy() if e.get("tree") is not None else None
            dicts.append(de)
        for b in self.blocks:
            node = self._decode_block(b, z)
            if node is None:
                return None
            if b.container is None:
                root = _replace_node(root, b.path, node)
            else:
                tr = dicts[int(b.container)].get("tree")
                if tr is None:
                    return None
                tr.root = _replace_node(tr.root, b.path, node)
        return ExprTree(root), dicts

    def structure_signature(self, tree: ExprTree, dicts: Sequence[dict]) -> Tuple:
        """Discrete structure signature used to verify structure preservation."""
        def sig_node(n: Any) -> Any:
            if isinstance(n, OperatorNode):
                return ("op", int(n.op), sig_node(n.left), sig_node(n.right))
            if isinstance(n, PrimitiveNode):
                return ("prim", int(n.type), int(n.fold_flags))
            if isinstance(n, DictRefNode):
                return ("dict", int(n.dict_index), int(n.fold_flags))
            if isinstance(n, PolyNode):
                return ("poly", 10)
            if isinstance(n, LocalPolyDictNode):
                return ("local_poly", int(n.dict_index))
            return ("other", type(n).__name__)
        return (sig_node(tree.root), tuple((int(e.get("kind", 0)), sig_node(e["tree"].root))
                                           for e in dicts if e.get("tree") is not None))


# ---------------------------------------------------------------------------
# Optimizer implementations
# ---------------------------------------------------------------------------
@dataclass
class OptimizerResult:
    name: str
    best_x: np.ndarray
    best_f: float
    nfev: int
    history: List[float] = field(default_factory=list)
    state: Dict[str, Any] = field(default_factory=dict)
    restarts: int = 0
    message: str = ""


def _clip(x: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(x, bounds[:, 0]), bounds[:, 1])


def _safe_f(fun: Callable[[np.ndarray], float], x: np.ndarray, bounds: np.ndarray) -> float:
    try:
        val = float(fun(_clip(x, bounds)))
        if not math.isfinite(val):
            return 1e30
        return val
    except Exception:
        return 1e30


class CMAESOptimizer:
    """Covariance Matrix Adaptation Evolution Strategy (bounded, deterministic)."""

    name = "cmaes"

    def __init__(self, population: int = 10, sigma: float = 0.15, restarts: int = 0,
                 tol: float = 1e-8, seed: Optional[int] = None):
        self.population = max(4, int(population))
        self.sigma = float(sigma)
        self.restarts = max(0, int(restarts))
        self.tol = float(tol)
        self.seed = seed

    def optimize(self, fun: Callable[[np.ndarray], float], x0: np.ndarray, bounds: np.ndarray,
                 max_evals: Optional[int] = None, rng: Optional[np.random.Generator] = None,
                 state: Optional[Dict[str, Any]] = None, history: Optional[List[float]] = None) -> OptimizerResult:
        bounds = np.asarray(bounds, dtype=np.float64)
        n = len(bounds)
        if n == 0:
            return OptimizerResult(self.name, np.zeros(0), float(fun(np.zeros(0))), 1, state={})
        rng = rng or np.random.default_rng(42 if self.seed is None else self.seed)
        x0 = _clip(np.asarray(x0, dtype=np.float64), bounds)
        max_evals = int(max_evals) if max_evals is not None else max(self.population * 12, 80)
        hist: List[float] = [] if history is None else history
        nfev = 0
        best_x = x0.copy()
        best_f = _safe_f(fun, best_x, bounds); nfev += 1
        hist.append(best_f)
        # Selection weights.
        lam = max(self.population, 4 + int(3 * math.log(max(n, 2))))
        mu = max(1, lam // 2)
        weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        weights /= np.sum(weights)
        mueff = float(1.0 / np.sum(weights ** 2))
        cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n)
        cs = (mueff + 2.0) / (n + mueff + 5.0)
        c1 = 2.0 / ((n + 1.3) ** 2 + mueff)
        cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0) ** 2 + mueff))
        damps = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (n + 1.0)) - 1.0) + cs
        chiN = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))
        restarts_done = 0
        gen = 0
        # Optional checkpoint state restore.
        if state and "m" in state and len(state["m"]) == n:
            m = np.asarray(state["m"], dtype=np.float64).copy()
            sigma = float(state.get("sigma", self.sigma))
            C = np.asarray(state["C"], dtype=np.float64).copy()
            pc = np.asarray(state.get("pc", np.zeros(n)), dtype=np.float64).copy()
            ps = np.asarray(state.get("ps", np.zeros(n)), dtype=np.float64).copy()
            gen = int(state.get("generation", 0))
            if "best_x" in state:
                best_x = np.asarray(state["best_x"], dtype=np.float64).copy()
                best_f = float(state.get("best_f", best_f))
        else:
            m = x0.copy()
            sigma = self.sigma
            C = np.eye(n, dtype=np.float64)
            pc = np.zeros(n, dtype=np.float64)
            ps = np.zeros(n, dtype=np.float64)
        def eig_factor(Cmat: np.ndarray):
            Cmat = 0.5 * (Cmat + Cmat.T)
            evals, evecs = np.linalg.eigh(Cmat)
            evals = np.maximum(evals, 1e-14)
            D = np.sqrt(evals)
            invsqrt = (evecs * (1.0 / D)[None, :]) @ evecs.T
            return evecs, D, invsqrt

        while nfev < max_evals:
            gen += 1
            B, D, invsqrtC = eig_factor(C)
            arz = rng.standard_normal((lam, n))
            ary = (arz * D[None, :]) @ B.T
            arx = np.clip(m[None, :] + sigma * ary, bounds[:, 0][None, :], bounds[:, 1][None, :])
            fits = []
            for i in range(lam):
                if nfev >= max_evals:
                    fits.append(1e30)
                    continue
                f = _safe_f(fun, arx[i], bounds); nfev += 1
                fits.append(f)
                if f < best_f:
                    best_f = f; best_x = arx[i].copy()
            hist.append(best_f)
            if nfev >= max_evals:
                break
            order = np.argsort(fits)
            selected = order[:mu]
            old_m = m.copy()
            m = np.sum(weights[:, None] * arx[selected], axis=0)
            y_w = (m - old_m) / max(sigma, 1e-15)
            ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mueff) * (invsqrtC @ y_w)
            ps_norm = float(np.linalg.norm(ps))
            hsig = 1.0 if ps_norm / math.sqrt(max(1e-15, 1.0 - (1.0 - cs) ** (2 * gen))) / chiN < 1.4 + 2.0 / (n + 1.0) else 0.0
            pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mueff) * y_w
            artmp = (arx[selected] - old_m[None, :]) / max(sigma, 1e-15)
            rank_mu = (artmp.T * weights[None, :]) @ artmp
            C = ((1.0 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * C)
                 + cmu * rank_mu)
            C = 0.5 * (C + C.T)
            sigma *= math.exp(min(1.0, (cs / damps) * (ps_norm / chiN - 1.0)))
            if sigma < self.tol or best_f < 1e-12:
                if restarts_done < self.restarts:
                    restarts_done += 1
                    m = best_x.copy() if rng.random() < 0.5 else _clip(x0 + rng.normal(0, 0.05, n), bounds)
                    sigma = max(self.sigma, 0.08) * (1.5 ** restarts_done)
                    C = np.eye(n); pc = np.zeros(n); ps = np.zeros(n); gen = 0
                else:
                    break
        return OptimizerResult(self.name, best_x, best_f, nfev, hist,
                               {"m": m.copy(), "sigma": sigma, "C": C.copy(), "pc": pc.copy(),
                                "ps": ps.copy(), "generation": gen, "best_x": best_x.copy(),
                                "best_f": best_f}, restarts=restarts_done)


class DifferentialEvolutionOptimizer:
    """Differential Evolution supporting DE/rand/1/bin and DE/best/1/bin."""

    name = "differential-evolution"

    def __init__(self, population: int = 12, differential_weight: float = 0.6,
                 crossover_probability: float = 0.7, strategy: str = "rand1bin",
                 tolerance: float = 1e-9, seed: Optional[int] = None):
        self.population = max(4, int(population))
        self.F = float(differential_weight)
        self.CR = float(crossover_probability)
        self.strategy = strategy if strategy in ("rand1bin", "best1bin") else "rand1bin"
        self.tolerance = tolerance
        self.seed = seed

    def optimize(self, fun: Callable[[np.ndarray], float], x0: np.ndarray, bounds: np.ndarray,
                 max_evals: Optional[int] = None, rng: Optional[np.random.Generator] = None,
                 state: Optional[Dict[str, Any]] = None, history: Optional[List[float]] = None) -> OptimizerResult:
        bounds = np.asarray(bounds, dtype=np.float64)
        n = len(bounds)
        if n == 0:
            return OptimizerResult(self.name, np.zeros(0), float(fun(np.zeros(0))), 1, state={})
        rng = rng or np.random.default_rng(42 if self.seed is None else self.seed)
        x0 = _clip(np.asarray(x0, dtype=np.float64), bounds)
        max_evals = int(max_evals) if max_evals is not None else max(self.population * 12, 80)
        hist: List[float] = [] if history is None else history
        span = np.maximum(bounds[:, 1] - bounds[:, 0], 1e-9)
        nfev = 0
        diversity_history: List[float] = []
        if state and "X" in state and np.asarray(state["X"]).shape[1] == n:
            X = _clip(np.asarray(state["X"], dtype=np.float64).copy(), bounds)
            Fvals = np.asarray(state.get("Fvals", np.full(len(X), 1e30)), dtype=np.float64).copy()
            gen = int(state.get("generation", 0))
            nfev = int(state.get("nfev", 0))
        else:
            X = np.tile(x0, (self.population, 1))
            # Deterministic initial spread with one x0 member.
            for i in range(1, self.population):
                X[i] = _clip(x0 + rng.uniform(-0.35, 0.35, n) * span, bounds)
            Fvals = np.full(self.population, 1e30, dtype=np.float64)
            gen = 0
        for i in range(len(X)):
            if nfev >= max_evals:
                break
            if not math.isfinite(Fvals[i]) or Fvals[i] >= 1e30:
                Fvals[i] = _safe_f(fun, X[i], bounds); nfev += 1
        best_idx = int(np.argmin(Fvals)); best_x = X[best_idx].copy(); best_f = float(Fvals[best_idx])
        hist.append(best_f)
        npop = len(X)
        while nfev < max_evals:
            gen += 1
            for i in range(npop):
                if nfev >= max_evals:
                    break
                candidates = [k for k in range(npop) if k != i]
                if len(candidates) < 3:
                    continue
                r1, r2, r3 = rng.choice(candidates, size=3, replace=False)
                if self.strategy == "best1bin":
                    mutant = best_x + self.F * (X[r2] - X[r3])
                else:
                    mutant = X[r1] + self.F * (X[r2] - X[r3])
                trial = X[i].copy()
                jrand = int(rng.integers(0, n))
                for j in range(n):
                    if rng.random() < self.CR or j == jrand:
                        trial[j] = mutant[j]
                trial = _clip(trial, bounds)
                val = _safe_f(fun, trial, bounds); nfev += 1
                if val <= Fvals[i]:
                    X[i] = trial; Fvals[i] = val
                    if val < best_f:
                        best_f = val; best_x = trial.copy()
            hist.append(best_f)
            # Population diversity: mean normalized pairwise distance / sqrt(n).
            if npop > 1:
                mean = np.mean(X, axis=0)
                div = float(np.sqrt(np.mean(((X - mean[None, :]) / span[None, :]) ** 2)))
            else:
                div = 0.0
            diversity_history.append(div)
            if best_f < 1e-12 or (div < self.tolerance and best_f < 1e-6):
                break
        return OptimizerResult(self.name, best_x, best_f, nfev, hist,
                               {"X": X.copy(), "Fvals": Fvals.copy(), "generation": gen,
                                "nfev": nfev, "diversity": diversity_history,
                                "best_x": best_x.copy(), "best_f": best_f},
                               message=f"strategy={self.strategy}")


class AdamContinuousOptimizer:
    """Finite-difference Adam refinement for fixed structure parameters."""

    name = "adam"

    def __init__(self, steps: int = 10, lr: float = 0.02, fd_eps: float = 1e-4,
                 beta1: float = 0.9, beta2: float = 0.999):
        self.steps = max(1, int(steps))
        self.lr = float(lr)
        self.fd_eps = float(fd_eps)
        self.beta1 = float(beta1); self.beta2 = float(beta2)

    def optimize(self, fun: Callable[[np.ndarray], float], x0: np.ndarray, bounds: np.ndarray,
                 max_evals: Optional[int] = None, rng: Optional[np.random.Generator] = None,
                 state: Optional[Dict[str, Any]] = None, history: Optional[List[float]] = None) -> OptimizerResult:
        bounds = np.asarray(bounds, dtype=np.float64)
        n = len(bounds)
        x = _clip(np.asarray(x0, dtype=np.float64), bounds)
        max_evals = int(max_evals) if max_evals is not None else max(self.steps * 2 * n + 20, 50)
        hist: List[float] = [] if history is None else history
        nfev = 0
        best_x = x.copy(); best_f = _safe_f(fun, x, bounds); nfev += 1
        hist.append(best_f)
        if state and "m" in state and len(state["m"]) == n:
            m = np.asarray(state["m"], dtype=np.float64).copy()
            v = np.asarray(state.get("v", np.zeros(n)), dtype=np.float64).copy()
            t = int(state.get("t", 0))
            x = np.asarray(state.get("x", x), dtype=np.float64).copy()
        else:
            m = np.zeros(n); v = np.zeros(n); t = 0
        eps = np.maximum(self.fd_eps, self.fd_eps * np.maximum(np.abs(bounds[:, 1] - bounds[:, 0]), 1.0) * 1e-2)
        for step in range(self.steps):
            if nfev + 2 * n > max_evals:
                break
            g = np.zeros(n)
            for j in range(n):
                xp = x.copy(); xm = x.copy()
                xp[j] = min(bounds[j, 1], x[j] + eps[j])
                xm[j] = max(bounds[j, 0], x[j] - eps[j])
                h = max(xp[j] - xm[j], 1e-12)
                fp = _safe_f(fun, xp, bounds); fm = _safe_f(fun, xm, bounds); nfev += 2
                gj = (fp - fm) / h
                if not math.isfinite(gj):
                    gj = 0.0
                g[j] = float(np.clip(gj, -1e4, 1e4))
            t += 1
            m = self.beta1 * m + (1 - self.beta1) * g
            v = self.beta2 * v + (1 - self.beta2) * g * g
            mhat = m / (1 - self.beta1 ** t)
            vhat = v / (1 - self.beta2 ** t)
            trial = _clip(x - self.lr * mhat / (np.sqrt(vhat) + 1e-8), bounds)
            ft = _safe_f(fun, trial, bounds); nfev += 1
            # Accept only monotone improvements; reduce step size transparently if blocked.
            if ft < best_f:
                x = trial; best_x = trial.copy(); best_f = ft
            else:
                # Try a half-step along the same direction if budget allows.
                if nfev < max_evals:
                    trial2 = _clip(x - 0.5 * self.lr * mhat / (np.sqrt(vhat) + 1e-8), bounds)
                    ft2 = _safe_f(fun, trial2, bounds); nfev += 1
                    if ft2 < best_f:
                        x = trial2; best_x = trial2.copy(); best_f = ft2
                else:
                    x = trial
            hist.append(best_f)
            if np.linalg.norm(mhat) < 1e-8:
                break
        return OptimizerResult(self.name, best_x, best_f, nfev, hist,
                               {"m": m.copy(), "v": v.copy(), "t": t, "x": x.copy(),
                                "best_x": best_x.copy(), "best_f": best_f})


class LBFGSOptimizer:
    """Limited-memory BFGS with central finite-difference gradients and projection."""

    name = "lbfgs"

    def __init__(self, memory: int = 6, steps: int = 10, fd_eps: float = 1e-4,
                 c1: float = 1e-4):
        self.memory = max(1, int(memory))
        self.steps = max(1, int(steps))
        self.fd_eps = float(fd_eps)
        self.c1 = float(c1)

    def _gradient(self, fun: Callable[[np.ndarray], float], x: np.ndarray, bounds: np.ndarray,
                  eps: float, eval_budget: int):
        n = len(x)
        g = np.zeros(n)
        evals = 0
        for j in range(n):
            if evals + 2 > eval_budget:
                break
            E = max(eps, eps * max(1.0, abs(x[j])))
            xp = x.copy(); xm = x.copy()
            xp[j] = min(bounds[j, 1], x[j] + E)
            xm[j] = max(bounds[j, 0], x[j] - E)
            h = max(xp[j] - xm[j], 1e-12)
            fp = _safe_f(fun, xp, bounds); fm = _safe_f(fun, xm, bounds); evals += 2
            val = (fp - fm) / h
            g[j] = float(val) if math.isfinite(val) else 0.0
        return g, evals

    def optimize(self, fun: Callable[[np.ndarray], float], x0: np.ndarray, bounds: np.ndarray,
                 max_evals: Optional[int] = None, rng: Optional[np.random.Generator] = None,
                 state: Optional[Dict[str, Any]] = None, history: Optional[List[float]] = None) -> OptimizerResult:
        bounds = np.asarray(bounds, dtype=np.float64)
        n = len(bounds)
        x = _clip(np.asarray(x0, dtype=np.float64), bounds)
        if n == 0:
            return OptimizerResult(self.name, x, float(fun(x)), 1, state={})
        max_evals = int(max_evals) if max_evals is not None else max(self.steps * 2 * n + 20, 60)
        hist: List[float] = [] if history is None else history
        f = _safe_f(fun, x, bounds); nfev = 1
        hist.append(f)
        s_list: List[np.ndarray] = []
        y_list: List[np.ndarray] = []
        if state and "s_list" in state:
            s_list = [np.asarray(s, dtype=np.float64).copy() for s in state["s_list"][-self.memory:]]
            y_list = [np.asarray(y, dtype=np.float64).copy() for y in state["y_list"][-self.memory:]]
        def two_loop(grad: np.ndarray, s_hist: List[np.ndarray], y_hist: List[np.ndarray]) -> np.ndarray:
            q = grad.copy()
            k = len(s_hist)
            alpha = [0.0] * k
            rho = []
            for i in range(k - 1, -1, -1):
                sy = float(np.dot(s_hist[i], y_hist[i]))
                if sy <= 1e-12:
                    rho.append(0.0); alpha[i] = 0.0
                    continue
                r = 1.0 / sy; rho.append(r)
                alpha[i] = r * float(np.dot(s_hist[i], q))
                q -= alpha[i] * y_hist[i]
            if k > 0:
                last = k - 1
                sy = float(np.dot(s_hist[last], y_hist[last]))
                if sy > 1e-12:
                    gamma = sy / max(float(np.dot(y_hist[last], y_hist[last])), 1e-12)
                    r = gamma
                else:
                    r = 1.0
            else:
                r = 1.0
            r = q * r
            rho_rev = list(reversed(rho)) if len(rho) == k else rho
            # Store rho aligned to chronological list straightforwardly.
            rhos = []
            for i in range(k):
                sy = float(np.dot(s_hist[i], y_hist[i]))
                rhos.append(0.0 if sy <= 1e-12 else 1.0 / sy)
            for i in range(k):
                beta = rhos[i] * float(np.dot(y_hist[i], r))
                r += s_hist[i] * (alpha[i] - beta)
            return r
        for step in range(self.steps):
            remaining = max_evals - nfev
            if remaining <= 2:
                break
            g, ev = self._gradient(fun, x, bounds, self.fd_eps, remaining - 1)
            nfev += ev
            if not np.all(np.isfinite(g)):
                break
            if float(np.linalg.norm(g)) < 1e-8:
                break
            p = -two_loop(g, s_list, y_list)
            # Ensure descent direction; reset memory if not.
            if float(np.dot(p, g)) >= -1e-12:
                p = -g
                s_list = []; y_list = []
            # Projected backtracking line search along feasible direction.
            step_len = 1.0 / max(1.0, float(np.linalg.norm(p)))
            accepted = False
            x_new = x; f_new = f
            for _ in range(8):
                if nfev >= max_evals:
                    break
                cand = _clip(x + step_len * p, bounds)
                fc = _safe_f(fun, cand, bounds); nfev += 1
                if fc <= f + self.c1 * step_len * float(np.dot(g, cand - x)):
                    x_new, f_new = cand, fc
                    accepted = True
                    break
                step_len *= 0.5
            hist.append(min(f_new, f))
            if not accepted:
                # Try a tiny gradient-descent rescue step before terminating.
                if nfev < max_evals:
                    cand = _clip(x - 0.01 * g, bounds)
                    fc = _safe_f(fun, cand, bounds); nfev += 1
                    if fc < f:
                        x_new, f_new = cand, fc
                    else:
                        break
                else:
                    break
            s = x_new - x; y = (f_new - f)
            # Approximate y vector via gradient difference when budget allows.
            remaining = max_evals - nfev
            if remaining > 2:
                g_new, ev2 = self._gradient(fun, x_new, bounds, self.fd_eps, remaining - 1)
                # Only account evals; if gradient partial, still use available differences.
                nfev += ev2
                yv = g_new - g
                if float(np.dot(s, yv)) > 1e-10:
                    s_list.append(s.copy()); y_list.append(yv.copy())
                    if len(s_list) > self.memory:
                        s_list.pop(0); y_list.pop(0)
            x = x_new; f = f_new
            if np.linalg.norm(s) < 1e-10:
                break
        return OptimizerResult(self.name, x, f, nfev, hist,
                               {"s_list": [s.copy() for s in s_list],
                                "y_list": [y.copy() for y in y_list],
                                "best_x": x.copy(), "best_f": f})


# ---------------------------------------------------------------------------
# Parameter optimization objective and orchestration
# ---------------------------------------------------------------------------
class ParameterOptimizationObjective:
    """Weighted SDF objective on a bounded context subset for a fixed tree structure."""

    def __init__(self, ind: Any, context: Dict[str, np.ndarray], cfg: Any):
        self.ind = ind
        self.cfg = cfg
        self.root_half = float(getattr(cfg, "root_half", 0.62))
        self.codec = TreeParameterCodec(ind.tree, ind.dicts, self.root_half,
                                        getattr(cfg, "parameter_bounds_scale", 1.0))
        self.x0 = self.codec.encode()
        self.pos = np.asarray(context["pos"], dtype=np.float64)
        self.ref = np.asarray(context["ref"], dtype=np.float64)
        w = np.asarray(context.get("weight", np.ones(len(self.ref))), dtype=np.float64)
        self.weight = np.maximum(w, 1e-9)
        self.weight_sum = max(float(np.sum(self.weight)), 1e-9)
        self.struct_sig = self.codec.structure_signature(ind.tree, ind.dicts)
        self.nfev = 0
        self.last_loss = 1e30

    def loss(self, z: np.ndarray) -> float:
        self.nfev += 1
        decoded = self.codec.decode(z)
        if decoded is None:
            return 1e18
        tree, dicts = decoded
        try:
            pred = tree.eval(self.pos, dicts, np.zeros(3), self.root_half, 2)
            if pred.shape != self.ref.shape or not np.all(np.isfinite(pred)):
                return 1e18
            err = pred - self.ref
            val = float(np.sum(self.weight * err * err) / self.weight_sum)
            if not math.isfinite(val):
                return 1e18
            # Tiny parameter regularization prevents unbounded drift on flat regions.
            val += 1e-12 * float(np.sum(z * z))
            self.last_loss = val
            return val
        except Exception:
            return 1e18


def _context_from_dataset(dataset: Optional[dict], n: int, seed: int) -> Dict[str, np.ndarray]:
    if dataset is None:
        # Fallback synthetic context (used only if caller does not provide data).
        pos = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [-0.2, 0.1, 0.0], [0.0, 0.2, -0.1]], dtype=np.float64)
        return {"pos": pos, "ref": np.zeros(len(pos)), "weight": np.ones(len(pos))}
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    w = np.asarray(dataset.get("weight", np.ones(len(pos))), dtype=np.float64)
    N = len(pos)
    take = min(N, max(8, int(n)))
    rng = np.random.default_rng(seed)
    # Deterministic weighted-enough subset: always include surface-nearest samples plus stratified random.
    prox = np.asarray(dataset.get("proximity", np.abs(ref)), dtype=np.float64)
    near_order = np.argsort(prox)
    n_near = min(take // 2, take)
    idx = list(near_order[:n_near])
    remaining = [i for i in range(N) if i not in set(idx)]
    if remaining and len(idx) < take:
        pick = rng.choice(remaining, size=min(take - len(idx), len(remaining)), replace=False)
        idx.extend(int(x) for x in pick)
    idx = np.asarray(idx[:take], dtype=np.int64)
    return {"pos": pos[idx], "ref": ref[idx], "weight": w[idx]}


def optimize_individual_parameters(ind: Any, cfg: Any, rng: np.random.Generator,
                                   dataset: Optional[dict] = None,
                                   context: Optional[Dict[str, np.ndarray]] = None) -> Tuple[Any, Dict[str, Any]]:
    """Optimize continuous parameters of an individual without changing structure."""
    name = str(getattr(cfg, "parameter_optimizer", "none"))
    result_ind = ind.copy() if hasattr(ind, "copy") else ind
    stats: Dict[str, Any] = {"optimizer": name, "attempted": False, "accepted": False,
                             "nfev": 0, "initial_loss": None, "final_loss": None,
                             "improvement": 0.0, "structure_preserved": True,
                             "elapsed_sec": 0.0, "history": [], "sub_optimizers": {}}
    if name == "none" or getattr(cfg, "optimizer_max_evals", 0) <= 0:
        return result_ind, stats
    # Local residuals are fitted relative to the root expression; optimizing the root
    # with existing spatial corrections attached would invalidate them.  We optimize
    # structural candidates (root-only) or optimize the root and clear stale residuals.
    t0 = time.perf_counter()
    try:
        ctx = context if context is not None else _context_from_dataset(
            dataset, int(getattr(cfg, "optimizer_context_samples", 96)),
            int(getattr(cfg, "seed", 42)) + 177)
        obj = ParameterOptimizationObjective(ind, ctx, cfg)
        if obj.codec.dim == 0:
            stats["message"] = "no continuous parameters"
            return result_ind, stats
        stats["attempted"] = True
        stats["dimension"] = obj.codec.dim
        x0 = obj.x0
        bounds = obj.codec.bounds
        max_evals = max(8, int(getattr(cfg, "optimizer_max_evals", 180)))
        past = np.zeros(max_evals + 8, dtype=bool)  # not used; placeholder for clarity
        best_x = x0.copy(); best_f = obj.loss(x0)
        sub_results: Dict[str, Any] = {}
        hist: List[float] = [best_f]
        rng_local = rng
        def run_opt(opt_obj, x_start, budget, label, state=None):
            nonlocal obj
            # Reset nfev counter only for this invocation while retaining shared objective.
            before = obj.nfev
            res = opt_obj.optimize(obj.loss, x_start, bounds, max_evals=budget,
                                   rng=rng_local, state=state, history=None)
            # slice result history is relative to this call if none passed
            return res, max(1, obj.nfev - before if obj.nfev > before else res.nfev)
        if name == "cmaes":
            opt = CMAESOptimizer(population=int(getattr(cfg, "optimizer_population", 10)),
                                 sigma=float(getattr(cfg, "cma_sigma", 0.15)),
                                 seed=int(getattr(cfg, "seed", 42)))
            res, used = run_opt(opt, x0, max_evals, "cmaes")
            best_x, best_f = res.best_x.copy(), min(best_f, res.best_f)
            sub_results["cmaes"] = {"nfev": res.nfev, "best_f": res.best_f,
                                    "history": res.history[-50:], "state": res.state}
            hist = res.history
        elif name == "differential-evolution":
            opt = DifferentialEvolutionOptimizer(
                population=int(getattr(cfg, "optimizer_population", 12)),
                differential_weight=float(getattr(cfg, "de_differential_weight", 0.6)),
                crossover_probability=float(getattr(cfg, "de_crossover_probability", 0.7)),
                strategy=str(getattr(cfg, "de_strategy", "rand1bin")))
            res, used = run_opt(opt, x0, max_evals, "de")
            best_x, best_f = res.best_x.copy(), min(best_f, res.best_f)
            sub_results["de"] = {"nfev": res.nfev, "best_f": res.best_f,
                                 "diversity": res.state.get("diversity", [])[-30:],
                                 "history": res.history[-50:], "state": res.state}
            hist = res.history
        elif name == "adam":
            opt = AdamContinuousOptimizer(steps=int(getattr(cfg, "adam_steps", 10)),
                                          lr=float(getattr(cfg, "adam_lr", 0.02)),
                                          fd_eps=float(getattr(cfg, "lbfgs_fd_eps", 1e-4)))
            res, used = run_opt(opt, x0, max_evals, "adam")
            best_x, best_f = res.best_x.copy(), min(best_f, res.best_f)
            sub_results["adam"] = {"nfev": res.nfev, "best_f": res.best_f, "history": res.history[-50:], "state": res.state}
            hist = res.history
        elif name == "lbfgs":
            opt = LBFGSOptimizer(memory=int(getattr(cfg, "lbfgs_memory", 6)),
                                 steps=int(getattr(cfg, "lbfgs_steps", 10)),
                                 fd_eps=float(getattr(cfg, "lbfgs_fd_eps", 1e-4)))
            res, used = run_opt(opt, x0, max_evals, "lbfgs")
            best_x, best_f = res.best_x.copy(), min(best_f, res.best_f)
            sub_results["lbfgs"] = {"nfev": res.nfev, "best_f": res.best_f, "history": res.history[-50:], "state": res.state}
            hist = res.history
        elif name == "hybrid":
            # CMA-ES global covariance search followed by L-BFGS local polish.
            budget1 = max(int(getattr(cfg, "optimizer_population", 10)) * 4, max_evals // 2)
            opt1 = CMAESOptimizer(population=int(getattr(cfg, "optimizer_population", 10)),
                                  sigma=float(getattr(cfg, "cma_sigma", 0.15)),
                                  seed=int(getattr(cfg, "seed", 42)))
            res1, _ = run_opt(opt1, x0, budget1, "cmaes")
            if res1.best_f < best_f:
                best_x, best_f = res1.best_x.copy(), res1.best_f
            sub_results["cmaes"] = {"nfev": res1.nfev, "best_f": res1.best_f,
                                    "history": res1.history[-50:], "state": res1.state}
            remaining_budget = max(8, max_evals - (res1.nfev + 1))
            opt2 = LBFGSOptimizer(memory=int(getattr(cfg, "lbfgs_memory", 6)),
                                  steps=int(getattr(cfg, "lbfgs_steps", 10)),
                                  fd_eps=float(getattr(cfg, "lbfgs_fd_eps", 1e-4)))
            start2 = res1.best_x if math.isfinite(res1.best_f) else best_x
            res2, _ = run_opt(opt2, start2, remaining_budget, "lbfgs")
            if res2.best_f < best_f:
                best_x, best_f = res2.best_x.copy(), res2.best_f
            sub_results["lbfgs"] = {"nfev": res2.nfev, "best_f": res2.best_f,
                                    "history": res2.history[-50:], "state": res2.state}
            hist = res1.history + res2.history
        else:
            stats["message"] = f"unknown optimizer '{name}'"
            return result_ind, stats
        decoded = obj.codec.decode(best_x)
        stats.update({"nfev": int(obj.nfev), "initial_loss": float(obj.loss(x0)) if obj.codec.dim else None,
                      "final_loss": float(best_f), "history": hist[-80:],
                      "sub_optimizers": sub_results,
                      "structure_preserved": bool(decoded is not None and
                          obj.codec.structure_signature(decoded[0], decoded[1]) == obj.struct_sig)})
        initial_loss = stats["initial_loss"]
        # Recompute initial loss without polluting nfev? use stored first history value if available.
        if hist:
            initial_loss = float(hist[0])
            stats["initial_loss"] = initial_loss
        if decoded is not None and best_f < initial_loss - 1e-12 and stats["structure_preserved"]:
            tree_new, dicts_new = decoded
            result_ind.tree = tree_new
            result_ind.dicts = dicts_new
            # Root expression changes invalidate local residuals fitted to the old root.
            if getattr(result_ind, "nodes", None):
                result_ind.nodes = []
            stats["accepted"] = True
            stats["improvement"] = float(initial_loss - best_f)
        else:
            stats["accepted"] = False
            stats["improvement"] = float(initial_loss - best_f) if initial_loss is not None else 0.0
    except Exception as exc:
        stats["error"] = str(exc)
        stats["accepted"] = False
    stats["elapsed_sec"] = float(time.perf_counter() - t0)
    return result_ind, stats
