#!/usr/bin/env python3
"""AST traversal, primitive sampling/fitting and residual basis helpers for
the Prompt 08 evolutionary SDF candidate representation."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STRUCT = ROOT / "tools" / "report_prototypes" / "structure"
for p in (HERE, STRUCT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import candidate as cand
import sdf_grammar as sg
import primitive_discovery as pd

FAMILIES = list(sg.PRIMITIVES)


def iter_nodes(ast: tuple, path: Tuple[int, ...] = ()):
    yield path, ast
    tag = ast[0]
    if tag == "comb":
        yield from iter_nodes(ast[3], path + (3,))
        yield from iter_nodes(ast[4], path + (4,))
    elif tag == "xform":
        yield from iter_nodes(ast[3], path + (3,))
    elif tag == "resid":
        yield from iter_nodes(ast[5], path + (5,))
    elif tag == "tpl":
        yield from iter_nodes(ast[1], path + (1,))


def get_at(ast: tuple, path: Sequence[int]) -> tuple:
    cur = ast
    for i in path:
        cur = cur[i]
    return cur


def replace_at(ast: tuple, path: Sequence[int], new: tuple) -> tuple:
    if not path:
        return new
    i = int(path[0])
    items = list(ast)
    items[i] = replace_at(ast[i], path[1:], new)
    return tuple(items)


def nodes_of(ast: tuple, kind: str) -> List[Tuple[Tuple[int, ...], tuple]]:
    return [(p, n) for p, n in iter_nodes(ast) if n[0] == kind]


def primitives_of(ast: tuple) -> List[Tuple[Tuple[int, ...], tuple]]:
    return nodes_of(ast, "prim")


def residual_nodes(ast: tuple) -> List[Tuple[Tuple[int, ...], tuple]]:
    return nodes_of(ast, "resid")


def transform_nodes(ast: tuple) -> List[Tuple[Tuple[int, ...], tuple]]:
    return nodes_of(ast, "xform")


def combine_nodes(ast: tuple) -> List[Tuple[Tuple[int, ...], tuple]]:
    return nodes_of(ast, "comb")


def template_nodes(ast: tuple) -> List[Tuple[Tuple[int, ...], tuple]]:
    return nodes_of(ast, "tpl")


def random_primitive(rng: np.random.Generator, op: Optional[str] = None,
                     center: Optional[np.ndarray] = None, scale: float = 0.35) -> tuple:
    if op is None:
        op = FAMILIES[int(rng.integers(0, len(FAMILIES) - 1))]  # avoid half-space plane by default
    c = np.zeros(3) if center is None else np.asarray(center, dtype=np.float64)
    c = np.clip(c + rng.normal(0, 0.05 * max(scale, 0.1), 3), -0.5, 0.5)
    q = sg.normalize_quat(rng.normal(size=4))
    s = max(0.06, scale)
    if op == "sphere":
        p = (*c, rng.uniform(0.45, 1.0) * s)
    elif op == "ellipsoid":
        p = (*c, *q, rng.uniform(0.5, 1.2) * s, rng.uniform(0.35, 0.9) * s, rng.uniform(0.5, 1.0) * s)
    elif op == "box":
        p = (*c, *q, rng.uniform(0.45, 1.0) * s, rng.uniform(0.35, 0.8) * s, rng.uniform(0.35, 0.8) * s)
    elif op == "rounded_box":
        ext = rng.uniform(0.4, 0.95, size=3) * s
        p = (*c, *q, *ext, rng.uniform(0.04, 0.18) * s)
    elif op == "capsule":
        p = (*c, *q, rng.uniform(0.25, 0.85) * s, rng.uniform(0.15, 0.4) * s)
    elif op == "cylinder":
        p = (*c, *q, rng.uniform(0.3, 0.85) * s, rng.uniform(0.18, 0.45) * s)
    elif op == "cone":
        p = (*c, *q, rng.uniform(0.3, 0.8) * s, rng.uniform(0.2, 0.5) * s, rng.uniform(0.03, 0.18) * s)
    elif op == "torus":
        p = (*c, *q, rng.uniform(0.5, 0.9) * s, rng.uniform(0.12, 0.3) * s)
    else:  # plane
        n = rng.normal(size=3); n /= max(np.linalg.norm(n), 1e-9)
        p = (*n, float(rng.uniform(-0.1, 0.1)))
    return cand.prim(op, p)


def fit_primitive(op: str, P: np.ndarray, N: Optional[np.ndarray] = None,
                  rng: Optional[np.random.Generator] = None, fallback_center=None,
                  scale: float = 0.35) -> Optional[tuple]:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    if len(P) >= 10:
        try:
            prm = pd.initial_fit(op, P, N)
            if prm is not None:
                return cand.prim(op, prm)
        except Exception:
            pass
    try:
        return random_primitive(rng or np.random.default_rng(0), op, center=fallback_center, scale=scale)
    except Exception:
        return None


def sample_random_program(rng: np.random.Generator, max_prims: int = 3,
                          allow_transforms: bool = True, allow_residual: bool = False) -> tuple:
    n = int(rng.integers(1, max_prims + 1))
    tree = random_primitive(rng)
    if allow_transforms and rng.random() < 0.35:
        tree = _random_transform(rng, tree)
    for _ in range(n - 1):
        p = random_primitive(rng)
        if allow_transforms and rng.random() < 0.3:
            p = _random_transform(rng, p)
        bop = ["union", "smooth_union", "intersect", "subtract"][int(rng.integers(0, 4))]
        tree = cand.combine(bop, tree, p, float(rng.uniform(0.02, 0.08)))
    if allow_residual and rng.random() < 0.15:
        tree = cand.residual(tree, (0.0, 0.0, 0.0), (0.6, 0.6, 0.6), 0.12,
                             [float(rng.normal(0, 0.02)) for _ in range(10)])
    return tree


def _random_transform(rng: np.random.Generator, child: tuple) -> tuple:
    op = ["translate", "rotate", "scale_uniform", "mirror_x", "repeat_translate"][int(rng.integers(0, 5))]
    if op == "translate":
        t = rng.uniform(-0.15, 0.15, 3)
        return cand.xform("translate", child, t)
    if op == "rotate":
        return cand.xform("rotate", child, rng.normal(size=4))
    if op == "scale_uniform":
        return cand.xform("scale_uniform", child, (float(rng.uniform(0.7, 1.4)),))
    if op == "mirror_x":
        return cand.xform("mirror_x", child)
    period = rng.uniform(0.12, 0.35, 3)
    period[int(rng.integers(0, 3))] = 0.0
    if np.all(period <= 1e-6):
        period[0] = 0.2
    return cand.xform("repeat_translate", child, period)


def residual_window(U: np.ndarray, blend: float) -> np.ndarray:
    U = np.asarray(U, dtype=np.float64).reshape(-1, 3)
    inner = 1.0 - 2.0 * max(float(blend), 0.02)
    w = np.ones(len(U), dtype=np.float64)
    for ax in range(3):
        s = np.clip((1.0 - np.abs(U[:, ax])) / max(1.0 - inner, 1e-6), 0.0, 1.0)
        w *= s * s * (3.0 - 2.0 * s)
    return w


def residual_basis(U: np.ndarray) -> np.ndarray:
    U = np.asarray(U, dtype=np.float64).reshape(-1, 3)
    x, y, z = U[:, 0], U[:, 1], U[:, 2]
    return np.stack([np.ones_like(x), x, y, z, x * x, x * y, x * z, y * y, y * z, z * z], axis=1)


def fit_local_residual(prog: sg.Program, shape: Any, data: Dict[str, Any],
                       center: Sequence[float], half: Sequence[float], blend: float = 0.15,
                       sample_indices: Optional[np.ndarray] = None, ridge: float = 1e-5,
                       use_gradient: bool = False) -> Optional[Tuple[float, ...]]:
    """Fit local quadratic residual correction to reference-minus-program field."""
    P_all = data["field_train_P"]
    V_all = data["field_train_V"]
    if sample_indices is None:
        idx = np.arange(len(P_all))
    else:
        idx = np.asarray(sample_indices, dtype=int)
    P = P_all[idx]
    V = V_all[idx]
    c = np.asarray(center, dtype=np.float64)
    h = np.maximum(np.asarray(half, dtype=np.float64), 1e-3)
    U = (P - c[None, :]) / h[None, :]
    inside = np.all(np.abs(U) < 0.999, axis=1)
    if int(np.sum(inside)) < 8:
        # fall back to a deterministic prefix of training points within the
        # relaxed support box; keep P/V/inside coupled after every reset.
        n_head = min(len(P_all), 160)
        P = P_all[:n_head]
        V = V_all[:n_head]
        U = (P - c[None, :]) / h[None, :]
        inside = np.all(np.abs(U) < 1.2, axis=1)
        if int(np.sum(inside)) < 8:
            idx2 = np.linspace(0, len(P_all) - 1, min(120, len(P_all))).astype(int)
            P = P_all[idx2]
            V = V_all[idx2]
            U = (P - c[None, :]) / h[None, :]
            inside = np.ones(len(P), dtype=bool)
    P = P[inside]; U = U[inside]; V = V[inside]
    try:
        residual_target = V - prog.eval(P)
    except Exception:
        return None
    if not np.all(np.isfinite(residual_target)):
        return None
    w = residual_window(U, blend)
    A = residual_basis(U) * w[:, None]
    # ridge regularisation stabilises small local supports / extrapolation
    lam = ridge * max(1.0, float(np.mean(A * A)))
    M = A.T @ A + lam * np.eye(10)
    try:
        coef = np.linalg.solve(M, A.T @ residual_target)
    except Exception:
        try:
            coef = np.linalg.lstsq(A, residual_target, rcond=None)[0]
        except Exception:
            return None
    if not np.all(np.isfinite(coef)):
        return None
    return tuple(float(v) for v in coef)


def fit_global_residual(prog: sg.Program, shape: Any, data: Dict[str, Any],
                        blend: float = 0.12, n_points: int = 200) -> Optional[Tuple[float, ...]]:
    idx = np.linspace(0, len(data["field_train_P"]) - 1, min(n_points, len(data["field_train_P"]))).astype(int)
    return fit_local_residual(prog, shape, data, (0.0, 0.0, 0.0), (0.68, 0.68, 0.68), blend, idx)


def high_error_indices(prog: sg.Program, shape: Any, data: Dict[str, Any],
                       fraction: float = 0.25, min_n: int = 16) -> np.ndarray:
    P = data["field_train_P"]
    V = data["field_train_V"]
    try:
        err = np.abs(prog.eval(P) - V)
    except Exception:
        return np.arange(min(min_n, len(P)))
    n = max(min_n, int(len(P) * fraction))
    n = min(n, len(P))
    return np.argsort(err)[::-1][:n]


def error_point_bounds(P: np.ndarray, frac: float = 0.85) -> Tuple[np.ndarray, np.ndarray]:
    if len(P) == 0:
        return np.zeros(3), np.array([0.5, 0.5, 0.5])
    c = np.mean(P, axis=0)
    # robust bbox around focus points
    lo = np.percentile(P, 100 * (1 - frac) / 2, axis=0)
    hi = np.percentile(P, 100 * (1 + frac) / 2, axis=0)
    half = np.maximum((hi - lo) * 0.5 * 1.5, 0.08)
    c = 0.5 * (lo + hi)
    return c, np.minimum(half, 0.68)


def shape_surface_subset(data: Dict[str, Any], rng: np.random.Generator, n: int = 96):
    P = data["surface_train"]
    N = data["normals_train"]
    if len(P) <= n:
        return P, N
    idx = rng.choice(len(P), size=n, replace=False)
    return P[idx], N[idx]


def program_features(stats: Dict[str, Any], genome: Optional[Any] = None) -> np.ndarray:
    return np.array([
        float(stats.get("primitives", 0)),
        float(stats.get("combines", 0)),
        float(stats.get("transforms", 0)),
        float(stats.get("residuals", 0)),
        float(stats.get("definitions", 0)),
        float(stats.get("calls", 0)),
        float(stats.get("flat_nodes", stats.get("nodes", 0))),
        float(stats.get("flat_depth", 0)),
    ], dtype=np.float64)


def fit_local_residual_hermite(prog: sg.Program, shape: Any, data: Dict[str, Any],
                               center: Sequence[float], half: Sequence[float],
                               blend: float = 0.15, n_points: int = 72,
                               ridge: float = 1e-4) -> Optional[Tuple[float, ...]]:
    """Fit local residual using value + finite-difference gradient rows."""
    P_all = data["field_train_P"]
    idx = np.linspace(0, len(P_all) - 1, min(n_points, len(P_all))).astype(int)
    P = P_all[idx]
    c = np.asarray(center, dtype=np.float64)
    h = np.maximum(np.asarray(half, dtype=np.float64), 1e-3)
    try:
        yv = data["field_train_V"][idx] - prog.eval(P)
        gy_prog = prog.eval(P, gradient=True)[1]
        eps = 2e-4
        g_ref = np.zeros_like(P)
        for ax in range(3):
            d = np.zeros(3); d[ax] = eps
            g_ref[:, ax] = (shape.value(P + d[None, :]) - shape.value(P - d[None, :])) / (2 * eps)
        gy = g_ref - gy_prog
    except Exception:
        return None

    def feat(Q):
        U = (Q - c[None, :]) / h[None, :]
        w = residual_window(U, blend)
        return residual_basis(U) * w[:, None]

    A0 = feat(P)
    grad_rows = []
    for ax in range(3):
        d = np.zeros(3); d[ax] = 1e-4
        grad_rows.append((feat(P + d[None, :]) - feat(P - d[None, :])) / (2e-4))
    # stack values (weight 1) and gradients (weight 0.08)
    Ag = np.stack([g for g in grad_rows], axis=1)  # Nx3x10
    z = 0.08
    M = np.vstack([A0, *(Ag[:, ax, :] * z for ax in range(3))])
    b = np.concatenate([yv, *(gy[:, ax] * z for ax in range(3))])
    lam = ridge * max(1.0, float(np.mean(M * M))) * np.eye(10)
    try:
        coef = np.linalg.solve(M.T @ M + lam, M.T @ b)
    except Exception:
        try:
            coef = np.linalg.lstsq(M, b, rcond=None)[0]
        except Exception:
            return None
    if not np.all(np.isfinite(coef)):
        return None
    return tuple(float(v) for v in coef)
