"""Deterministic bounded evolutionary search, fitting, serialization and metrics for MESP."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mesp_core import (
    BINARY_SCALAR, OP_INFO, PRIM_OPS, VEC3_UNARY, Builder, DAG, Node,
    compile_spec, evaluate, poly_basis, poly_exponents, poly_degree_for_count,
    serialize_dag, deserialize_dag, _rot_matrix,
)

DOMAIN_HALF = 0.62
PRIMITIVE_OPS = ("sphere", "ellipsoid", "box", "rounded_box", "capsule", "cylinder", "torus")
CSG_HARD_OPS = ("union", "intersect", "subtract")
CSG_SMOOTH_OPS = ("smooth_union", "smooth_intersect", "smooth_subtract")
CSG_OPS = CSG_HARD_OPS + CSG_SMOOTH_OPS


# ---------------------------------------------------------------------------
# Genotype (nested immutable specs) helpers
# ---------------------------------------------------------------------------
def _spec_children(spec):
    op = spec[0]
    if op == "point":
        return ()
    if op in BINARY_SCALAR:
        return tuple(spec[2])
    return (spec[2],)


def _rebuild(spec, children):
    op = spec[0]
    if op == "point":
        return spec
    if op in BINARY_SCALAR:
        return (op, spec[1], tuple(children))
    return (op, spec[1], children[0])


def spec_node_count(spec) -> int:
    return 1 + sum(spec_node_count(c) for c in _spec_children(spec))


def replace_at(spec, path: Tuple[int, ...], new_spec):
    if not path:
        return new_spec
    ch = list(_spec_children(spec))
    ch[path[0]] = replace_at(ch[path[0]], path[1:], new_spec)
    return _rebuild(spec, ch)


def iter_nodes(spec, path=()):
    yield path, spec
    for i, c in enumerate(_spec_children(spec)):
        yield from iter_nodes(c, path + (i,))


def poly_count(spec) -> int:
    return sum(1 for _, sp in iter_nodes(spec) if sp[0] == "poly")


def split_root_poly(spec):
    """Return (base_spec_or_None, poly_spec_or_None) for root-level polynomial residual."""
    if spec[0] == "poly":
        return None, spec
    if spec[0] == "add":
        a, b = _spec_children(spec)
        if a[0] == "poly" and b[0] != "poly":
            return b, a
        if b[0] == "poly" and a[0] != "poly":
            return a, b
    return spec, None


def _bounds(op: str, j: int, val: float, under_poly: bool) -> Tuple[float, float]:
    if op == "transform":
        if under_poly:
            return (val, val)
        if j < 3:
            return (-0.5, 0.5)
        if j < 6:
            return (-math.pi, math.pi)
        return (0.75, 1.3)
    if op == "sphere":
        return (0.02, 0.45)
    if op in ("ellipsoid", "box"):
        return (0.03, 0.45)
    if op == "rounded_box":
        return (0.005, 0.12) if j == 3 else (0.03, 0.45)
    if op == "capsule":
        return (0.01, 0.35) if j == 0 else (0.02, 0.30)
    if op == "cylinder":
        return (0.02, 0.40) if j == 0 else (0.02, 0.35)
    if op == "torus":
        return (0.05, 0.40) if j == 0 else (0.01, 0.15)
    if op in CSG_SMOOTH_OPS:
        return (0.005, 0.20)
    if op == "scale_bias":
        return (-2.0, 2.0) if j == 0 else (-0.2, 0.2)
    return (val, val)


def param_layout(spec):
    entries = []

    def rec(sp, path, under_poly):
        op = sp[0]
        if op == "poly":
            ch = _spec_children(sp)
            if ch:
                rec(ch[0], path + (0,), True)
            return
        for j, val in enumerate(sp[1]):
            lo, hi = _bounds(op, j, float(val), under_poly)
            entries.append((path, j, float(val), lo, hi))
        for ci, ch in enumerate(_spec_children(sp)):
            rec(ch, path + (ci,), under_poly)

    rec(spec, (), False)
    return entries


def get_params(spec):
    return np.asarray([e[2] for e in param_layout(spec)], dtype=np.float64)


def get_bounds(spec):
    lay = param_layout(spec)
    if not lay:
        return np.zeros(0), np.zeros(0)
    return (np.asarray([e[3] for e in lay], dtype=np.float64),
            np.asarray([e[4] for e in lay], dtype=np.float64))


def set_params(spec, values):
    counter = [0]

    def rec(sp):
        op = sp[0]
        if op == "poly":
            ch = _spec_children(sp)
            return (op, sp[1], rec(ch[0])) if ch else sp
        new_params = []
        for _ in sp[1]:
            new_params.append(float(values[counter[0]]))
            counter[0] += 1
        new_children = [rec(c) for c in _spec_children(sp)]
        return _rebuild((op, tuple(new_params), sp[2]), new_children)

    return rec(spec)


def spec_key(spec):
    op = spec[0]
    params = tuple(round(float(v), 6) for v in spec[1])
    ch = tuple(spec_key(c) for c in _spec_children(spec))
    return (op, params, ch)


def topology_key(spec):
    op = spec[0]
    return (op, tuple(topology_key(c) for c in _spec_children(spec)))


# ---------------------------------------------------------------------------
# Vec3 spec evaluation (for polynomial coordinate transforms)
# ---------------------------------------------------------------------------
def eval_vec3_spec(spec, P: np.ndarray) -> np.ndarray:
    op = spec[0]
    if op == "point":
        return P
    if op == "transform":
        q = eval_vec3_spec(spec[2], P)
        tx, ty, tz, rx, ry, rz, sx, sy, sz = spec[1]
        R = _rot_matrix(rx, ry, rz)
        sc = np.array([sx, sy, sz], dtype=np.float64)
        return ((q - np.array([tx, ty, tz])) / sc) @ R.T
    raise ValueError(f"not a vec3 spec: {op}")


# ---------------------------------------------------------------------------
# Continuous parameter optimization (bounded (1+lambda) evolution strategy)
# ---------------------------------------------------------------------------
def evaluate_fitted(spec, X, y, w, pen_bytes=1.0e-5, pen_node=5.0e-4,
                    fit_poly=True, compile_dag=True):
    """Fit linear polynomial coefficients (if root poly present), compile and score."""
    fitted = fit_poly_residual(spec, X, y, w) if fit_poly else spec
    dag, hits = compile_spec(fitted)
    pred = evaluate(dag, X)
    mse = float(np.sum(w * (pred - y) ** 2) / np.sum(w))
    rmse = math.sqrt(max(mse, 0.0))
    nbytes = len(serialize_dag(dag))
    score = rmse + pen_bytes * nbytes + pen_node * len(dag.nodes)
    return score, rmse, fitted, dag


def optimize_params(spec, X, y, w, rng, budget: int = 120,
                    pen_bytes=1.0e-5, pen_node=5.0e-4,
                    fit_poly=True, verbose=False):
    """Bounded deterministic (1+lambda) parameter ES. Poly coeffs are refit by lstsq."""
    vals = get_params(spec)
    lo, hi = get_bounds(spec)
    active = np.where((hi - lo) > 1e-9)[0]
    if budget <= 0 or active.size == 0:
        sc, rmse, fitted, dag = evaluate_fitted(spec, X, y, w, pen_bytes, pen_node, fit_poly)
        return fitted, sc, 1
    x = vals.copy()
    cur_spec = spec
    best_score, best_rmse, best_spec, best_dag = evaluate_fitted(
        set_params(spec, x), X, y, w, pen_bytes, pen_node, fit_poly)
    n_eval = 1
    sigma = 0.18 * (hi[active] - lo[active])
    sigma = np.maximum(sigma, 1e-4)
    pop = 6
    while n_eval + pop <= budget:
        cand = x[active][None, :] + rng.normal(size=(pop, active.size)) * sigma[None, :]
        cand = np.clip(cand, lo[active][None, :], hi[active][None, :])
        best_i = -1
        best_c_score = float("inf")
        best_c_info = None
        for k in range(pop):
            xc = x.copy()
            xc[active] = cand[k]
            sp = set_params(spec, xc)
            sc, rmse, fsp, dag = evaluate_fitted(sp, X, y, w, pen_bytes, pen_node, fit_poly)
            n_eval += 1
            if sc < best_c_score:
                best_c_score = sc
                best_i = k
                best_c_info = (xc, sc, rmse, fsp, dag)
        if best_c_info is not None and best_c_score < best_score - 1e-12:
            x, best_score, best_rmse, best_spec, best_dag = best_c_info
            sigma = np.minimum(sigma * 1.12, 0.35 * (hi[active] - lo[active]) + 1e-4)
        else:
            sigma = np.maximum(sigma * 0.78, 1e-4 * (hi[active] - lo[active]) + 1e-6)
    return best_spec, best_score, n_eval


# ---------------------------------------------------------------------------
# Polynomial residual fitting (variable projection / linear least squares)
# ---------------------------------------------------------------------------
def fit_poly_residual(spec, X, y, w):
    base, poly = split_root_poly(spec)
    if poly is None:
        return spec
    count = len(poly[1])
    u = eval_vec3_spec(poly[2], X)
    B = poly_basis(u, count)
    if base is None:
        resid = y.copy()
    else:
        bdag, _ = compile_spec(base)
        resid = y - evaluate(bdag, X)
    sw = np.sqrt(np.maximum(w, 0.0))
    A = B * sw[:, None]
    rhs = resid * sw
    try:
        coeffs, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    except np.linalg.LinAlgError:
        coeffs, *_ = np.linalg.lstsq(A + 1e-8 * np.eye(A.shape[0], A.shape[1]), rhs, rcond=None)
    # canonicalize coefficients for stable serialization/hash
    coeffs = np.round(coeffs, 7)
    new_poly = ("poly", tuple(float(c) for c in coeffs), poly[2])
    if base is None:
        return new_poly
    return ("add", (), (base, new_poly))


# ---------------------------------------------------------------------------
# Random genotype construction and mutations
# ---------------------------------------------------------------------------
def _random_shape_params(op, rng):
    if op == "sphere":
        return (float(rng.uniform(0.10, 0.28)),)
    if op == "ellipsoid":
        return tuple(float(v) for v in rng.uniform(0.10, 0.28, 3))
    if op == "box":
        return tuple(float(v) for v in rng.uniform(0.08, 0.24, 3))
    if op == "rounded_box":
        return tuple(float(v) for v in rng.uniform(0.08, 0.24, 3)) + (float(rng.uniform(0.02, 0.08)),)
    if op == "capsule":
        return (float(rng.uniform(0.08, 0.28)), float(rng.uniform(0.04, 0.14)))
    if op == "cylinder":
        return (float(rng.uniform(0.08, 0.28)), float(rng.uniform(0.05, 0.16)))
    if op == "torus":
        return (float(rng.uniform(0.14, 0.30)), float(rng.uniform(0.03, 0.09)))
    raise ValueError(op)


def random_primitive_spec(rng, center=None, rot=None):
    op = PRIMITIVE_OPS[int(rng.integers(0, len(PRIMITIVE_OPS)))]
    params = _random_shape_params(op, rng)
    if center is None:
        center = tuple(float(v) for v in rng.uniform(-0.28, 0.28, 3))
    if rot is None:
        # small-to-moderate rotations initially; ES explores full range
        rot = tuple(float(v) for v in rng.uniform(-0.9, 0.9, 3))
    txs = tuple(float(v) for v in center)
    rxs = tuple(float(v) for v in rot)
    return (op, params, ("transform", txs + rxs + (1.0, 1.0, 1.0), ("point", (), ())))


def random_program_spec(rng, n_prims=None):
    if n_prims is None:
        n_prims = int(rng.integers(1, 4))
    spec = random_primitive_spec(rng)
    for _ in range(n_prims - 1):
        p = random_primitive_spec(rng)
        op = ("smooth_union", "union", "subtract")[int(rng.integers(0, 3))]
        if op == "smooth_union":
            spec = ("smooth_union", (float(rng.uniform(0.02, 0.10)),), (spec, p))
        else:
            spec = (op, (), (spec, p))
    return spec


def _csg_with_new(spec, p, rng, op=None):
    if op is None:
        op = ("smooth_union", "union", "subtract")[int(rng.integers(0, 3))]
    params = (float(rng.uniform(0.02, 0.10)),) if op.startswith("smooth") else ()
    return (op, params, (spec, p))


def _data_propose_primitive(base_spec, data_subset, rng, subtract=False):
    """Residual-guided primitive proposal using training samples (generic, data-driven)."""
    Xs, ys, ws = data_subset
    if base_spec is None:
        base_pred = np.zeros_like(ys)
    else:
        try:
            bdag, _ = compile_spec(base_spec)
            base_pred = evaluate(bdag, Xs)
        except Exception:
            base_pred = np.zeros_like(ys)
    need = ys - base_pred
    if subtract:
        mask = need > 0.015
        if np.sum(mask) < 12:
            order = np.argsort(need)[-32:]
            mask = np.zeros_like(need, dtype=bool)
            mask[order] = True
    else:
        mask = need < -0.015
        if np.sum(mask) < 12:
            order = np.argsort(need)[:32]
            mask = np.zeros_like(need, dtype=bool)
            mask[order] = True
    pts = Xs[mask]
    mag = np.abs(need[mask])
    w = mag / (np.sum(mag) + 1e-12)
    c = np.sum(pts * w[:, None], axis=0)
    c = np.clip(c, -0.42, 0.42)
    d = pts - c
    cov = (d * w[:, None]).T @ d + 1e-5 * np.eye(3)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 1e-4)
    R = evecs[:, order]
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1.0
    # Euler decomposition for R = Rz(rz) @ Ry(ry) @ Rx(rx)
    ry = math.asin(max(-1.0, min(1.0, -float(R[2, 0]))))
    rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
    rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    proj = d @ R
    ext = np.quantile(np.abs(proj), 0.82, axis=0)
    ext = np.clip(ext * 1.15, 0.04, 0.40)
    op = PRIMITIVE_OPS[int(rng.integers(0, len(PRIMITIVE_OPS)))]
    if op == "sphere":
        r = float(np.clip(np.quantile(np.linalg.norm(d, axis=1), 0.82), 0.04, 0.40))
        params = (r,)
    elif op == "ellipsoid":
        params = tuple(float(v) for v in ext)
    elif op in ("box", "rounded_box"):
        params = tuple(float(v) for v in ext)
        if op == "rounded_box":
            params = params + (float(rng.uniform(0.02, 0.06)),)
    elif op in ("capsule", "cylinder"):
        params = (float(np.clip(ext[1] * 0.8, 0.02, 0.32)), float(np.clip(max(ext[0], ext[2]) * 0.7, 0.03, 0.20)))
    else:  # torus
        params = (float(np.clip(max(ext[0], ext[1]), 0.08, 0.35)), float(np.clip(min(ext[2], 0.12), 0.02, 0.10)))
    # Slight random rotation during initial proposal keeps symmetry from getting stuck.
    return (op, params, ("transform", (float(c[0]), float(c[1]), float(c[2]),
                                      float(rx), float(ry), float(rz), 1.0, 1.0, 1.0),
                         ("point", (), ())))


def mutate_structure(spec, rng, data_subset=None):
    base, poly = split_root_poly(spec)
    choice = float(rng.random())
    # Add a primitive to the base expression (wrapping inside the polynomial residual, if any)
    if choice < 0.34:
        op_choice = float(rng.random())
        subtract = op_choice < 0.24
        if data_subset is not None:
            p = _data_propose_primitive(base, data_subset, rng, subtract=subtract)
        else:
            p = random_primitive_spec(rng)
        if base is None:
            newbase = p
        elif subtract:
            newbase = ("subtract", (), (base, p))
        else:
            csg_op = "smooth_union" if rng.random() < 0.7 else "union"
            params = (float(rng.uniform(0.025, 0.10)),) if csg_op == "smooth_union" else ()
            newbase = (csg_op, params, (base, p))
        if poly is not None:
            return ("add", (), (newbase, poly))
        return newbase
    # Remove an internal CSG node (collapse to one child)
    if choice < 0.48:
        csg_nodes = [(path, sp) for path, sp in iter_nodes(spec) if sp[0] in (BINARY_SCALAR - {"add", "scale_bias"})]
        if csg_nodes:
            path, sp = csg_nodes[int(rng.integers(0, len(csg_nodes)))]
            ch = _spec_children(sp)
            keep = ch[int(rng.integers(0, 2))]
            return replace_at(spec, path, keep)
        return spec
    # Replace a primitive type/shape while preserving its coordinate transform
    if choice < 0.66:
        prim_nodes = [(path, sp) for path, sp in iter_nodes(spec) if sp[0] in PRIMITIVE_OPS]
        if prim_nodes:
            path, sp = prim_nodes[int(rng.integers(0, len(prim_nodes)))]
            newop = PRIMITIVE_OPS[int(rng.integers(0, len(PRIMITIVE_OPS)))]
            newparams = _random_shape_params(newop, rng)
            newprim = (newop, newparams, sp[2])
            return replace_at(spec, path, newprim)
        return spec
    # Change a CSG operator
    if choice < 0.78:
        csg_nodes = [(path, sp) for path, sp in iter_nodes(spec) if sp[0] in CSG_OPS]
        if csg_nodes:
            path, sp = csg_nodes[int(rng.integers(0, len(csg_nodes)))]
            newop = CSG_OPS[int(rng.integers(0, len(CSG_OPS)))]
            params = (float(rng.uniform(0.02, 0.12)),) if newop in CSG_SMOOTH_OPS else ()
            return replace_at(spec, path, (newop, params, sp[2]))
        return spec
    # Add/remove polynomial residual
    if choice < 0.88:
        if poly is None and poly_count(spec) == 0:
            deg = 4 if rng.random() < 0.55 else 2
            count = {2: 10, 4: 35}[deg]
            poly_new = ("poly", tuple(0.0 for _ in range(count)),
                        ("transform", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                       DOMAIN_HALF, DOMAIN_HALF, DOMAIN_HALF),
                         ("point", (), ())))
            return ("add", (), (spec, poly_new))
        else:
            if base is not None:
                return base
            return spec
    # Jitter a primitive transform center/rotation
    prim_nodes = [(path, sp) for path, sp in iter_nodes(spec) if sp[0] in PRIMITIVE_OPS]
    if prim_nodes:
        path, sp = prim_nodes[int(rng.integers(0, len(prim_nodes)))]
        tr = sp[2]
        tx, ty, tz, rx, ry, rz, sx, sy, sz = tr[1]
        tx += float(rng.normal(0, 0.07))
        ty += float(rng.normal(0, 0.07))
        tz += float(rng.normal(0, 0.07))
        rx += float(rng.normal(0, 0.2))
        ry += float(rng.normal(0, 0.2))
        rz += float(rng.normal(0, 0.2))
        newtr = ("transform", (tx, ty, tz, rx, ry, rz, 1.0, 1.0, 1.0), tr[2])
        return replace_at(spec, path, (sp[0], sp[1], newtr))
    return spec


def _scalar_subtrees(spec):
    out = []
    for path, sp in iter_nodes(spec):
        if sp[0] not in ("point",) and OP_INFO[sp[0]][0] == "scalar":
            out.append((path, sp))
    return out


def crossover(spec_a, spec_b, rng):
    subs_b = _scalar_subtrees(spec_b)
    if not subs_b:
        return spec_a
    _, donor = subs_b[int(rng.integers(0, len(subs_b)))]
    subs_a = _scalar_subtrees(spec_a)
    if not subs_a:
        return spec_a
    path, _ = subs_a[int(rng.integers(0, len(subs_a)))]
    child = replace_at(spec_a, path, donor)
    if spec_node_count(child) > 40:
        return spec_a
    return child


# ---------------------------------------------------------------------------
# Evolution loop
# ---------------------------------------------------------------------------
@dataclass
class EvolutionConfig:
    seed: int = 1
    population: int = 14
    generations: int = 10
    initial_budget: int = 140
    child_budget: int = 90
    elite_budget: int = 700
    search_points: int = 512
    pen_bytes: float = 1.0e-5
    pen_node: float = 5.0e-4
    max_polish: int = 2
    max_spec_nodes: int = 16
    verbose: bool = True


def run_evolution(data, cfg: EvolutionConfig):
    """data: FitDataset-like with train_x/y/w and val_x/y/w. Returns best fitted spec + log."""
    rng = np.random.default_rng(cfg.seed)
    # Search subset (deterministic stratified subsample up to search_points)
    n = data.train_x.shape[0]
    if n > cfg.search_points:
        idx = np.linspace(0, n - 1, cfg.search_points).round().astype(int)
    else:
        idx = np.arange(n)
    Xs, ys, ws = data.train_x[idx], data.train_y[idx], data.train_w[idx]

    # Deterministic basis-fit seeds + random seeds.
    poly4 = ("poly", tuple(0.0 for _ in range(35)),
             ("transform", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            DOMAIN_HALF, DOMAIN_HALF, DOMAIN_HALF),
              ("point", (), ())))
    poly2 = ("poly", tuple(0.0 for _ in range(10)), poly4[2])
    init = [poly4, poly2,
            random_program_spec(rng, 1),
            random_program_spec(rng, 2),
            ("smooth_union", (0.05,), (random_primitive_spec(rng), random_primitive_spec(rng)))]
    while len(init) < cfg.population:
        sp = random_program_spec(rng)
        if rng.random() < 0.45:
            poly_new = ("poly", tuple(0.0 for _ in range(35 if rng.random() < 0.5 else 10)), poly4[2])
            sp = ("add", (), (sp, poly_new))
        init.append(sp)

    pop = []
    total_evals = 0
    history = []
    seen_topologies = set()
    t0 = time.perf_counter()

    def polish(sp, budget, fit_poly=True):
        nonlocal total_evals
        sp2, sc, ne = optimize_params(sp, Xs, ys, ws, rng, budget=budget,
                                      pen_bytes=cfg.pen_bytes, pen_node=cfg.pen_node,
                                      fit_poly=fit_poly)
        total_evals += ne
        return sp2, sc

    # Initial population
    for sp in init:
        try:
            # validate before spending budget
            compile_spec(sp)
        except Exception:
            continue
        sp2, sc = polish(sp, cfg.initial_budget)
        fit = fit_poly_residual(sp2, Xs, ys, ws)
        sc, rmse, fit2, dag = evaluate_fitted(fit, Xs, ys, ws, cfg.pen_bytes, cfg.pen_node, fit_poly=False)
        pop.append({"spec": fit2, "score": sc, "rmse": rmse, "dag": dag,
                    "bytes": len(serialize_dag(dag)), "nodes": len(dag.nodes)})
        if cfg.verbose:
            print(f"  init: score={sc:.5f} rmse={rmse:.5f} nodes={len(dag.nodes)} bytes={len(serialize_dag(dag))} ops={dag.op_counts()}")

    # Deduplicate exact parameter specs, keep best score per structural topology.
    def prune_population(entries):
        best_by_top = {}
        for e in entries:
            k = spec_key(e["spec"])
            if k not in best_by_top or e["score"] < best_by_top[k]["score"]:
                best_by_top[k] = e
        return sorted(best_by_top.values(), key=lambda e: e["score"])

    pop = prune_population(pop)
    best = pop[0]
    history.append({"eval_calls": total_evals, "best_score": best["score"], "best_rmse": best["rmse"],
                    "best_nodes": best["nodes"], "best_bytes": best["bytes"],
                    "gen": 0, "population": len(pop)})

    for gen in range(1, cfg.generations + 1):
        offspring = []
        n_elite = min(3, len(pop))
        offspring.extend([dict(e) for e in pop[:n_elite]])
        target_children = cfg.population - n_elite
        tries = 0
        while len(offspring) < cfg.population and tries < target_children * 8:
            tries += 1
            # tournament selection among top half
            pool = pop[: max(2, len(pop) // 2)]
            p1 = pool[int(rng.integers(0, len(pool)))]
            parent = p1["spec"]
            if rng.random() < 0.15 and len(pop) > 1:
                p2 = pop[int(rng.integers(0, len(pop)))]
                child = crossover(parent, p2["spec"], rng)
            else:
                child = parent
            child = mutate_structure(child, rng, data_subset=(Xs, ys, ws))
            if spec_node_count(child) > cfg.max_spec_nodes:
                continue
            if poly_count(child) > 1:
                continue
            try:
                compile_spec(child)
            except Exception:
                continue
            tk = topology_key(child)
            if tk in seen_topologies:
                # still allow a mate with fresh parameters occasionally
                if rng.random() < 0.6:
                    continue
            seen_topologies.add(tk)
            child, sc = polish(child, cfg.child_budget)
            fit = fit_poly_residual(child, Xs, ys, ws)
            sc, rmse, fit2, dag = evaluate_fitted(fit, Xs, ys, ws, cfg.pen_bytes, cfg.pen_node, fit_poly=False)
            offspring.append({"spec": fit2, "score": sc, "rmse": rmse, "dag": dag,
                              "bytes": len(serialize_dag(dag)), "nodes": len(dag.nodes)})
        pop = prune_population(offspring)
        best = pop[0]
        history.append({"eval_calls": total_evals, "best_score": best["score"], "best_rmse": best["rmse"],
                        "best_nodes": best["nodes"], "best_bytes": best["bytes"],
                        "gen": gen, "population": len(pop)})
        if cfg.verbose:
            print(f"  gen {gen:2d}: best score={best['score']:.5f} rmse={best['rmse']:.5f} "
                  f"nodes={best['nodes']} bytes={best['bytes']} evals={total_evals}")

    # Final polish of top-k structures on the full training set; select by validation score.
    finalists = sorted(pop, key=lambda e: e["score"])[: max(1, cfg.max_polish)]
    best_final = None
    finalist_log = []
    for i, ent in enumerate(finalists):
        sp, sc, ne = optimize_params(ent["spec"], data.train_x, data.train_y, data.train_w, rng,
                                     budget=cfg.elite_budget if i == 0 else cfg.elite_budget // 2,
                                     pen_bytes=cfg.pen_bytes, pen_node=cfg.pen_node,
                                     fit_poly=True)
        total_evals += ne
        fit = fit_poly_residual(sp, data.train_x, data.train_y, data.train_w)
        sc2, rmse, fit2, dag = evaluate_fitted(fit, data.train_x, data.train_y, data.train_w,
                                              cfg.pen_bytes, cfg.pen_node, fit_poly=False)
        # Independent validation-set score (selection only; held-out test stays untouched).
        vpred = evaluate(dag, data.val_x)
        vmse = float(np.sum(data.val_w * (vpred - data.val_y) ** 2) / np.sum(data.val_w))
        val_rmse = math.sqrt(max(vmse, 0.0))
        val_score = val_rmse + cfg.pen_bytes * len(serialize_dag(dag)) + cfg.pen_node * len(dag.nodes)
        finalist_log.append({"index": i, "train_rmse": rmse, "val_rmse": val_rmse,
                             "val_score": val_score, "nodes": len(dag.nodes),
                             "bytes": len(serialize_dag(dag))})
        if cfg.verbose:
            print(f"  finalist {i}: train rmse={rmse:.6f} val rmse={val_rmse:.6f} "
                  f"nodes={len(dag.nodes)} bytes={len(serialize_dag(dag))}")
        if best_final is None or val_score < best_final["val_score"]:
            best_final = {"spec": fit2, "score": sc2, "rmse": rmse,
                          "val_rmse": val_rmse, "val_score": val_score, "dag": dag,
                          "bytes": len(serialize_dag(dag)), "nodes": len(dag.nodes)}
    elapsed = time.perf_counter() - t0
    return best_final, {
        "history": history,
        "finalists": finalist_log,
        "search_eval_calls": total_evals,
        "wall_time_sec": elapsed,
        "generations": cfg.generations,
        "population": cfg.population,
        "seed": cfg.seed,
    }
