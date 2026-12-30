#!/usr/bin/env python3
"""Modular structural mutation operators for executable SDF genomes.

Implements primitive insertion/deletion/replacement, operator replacement,
transforms, symmetry/repetition, parameterized subprogram template
extraction/duplication/merge, residual insertion/removal, hierarchy/LOD
restructuring, basis replacement, simplification transformations and
multi-resolution residual subdivision/promotion/merge operators.
All operators return a canonical Genome candidate; independent validation and
evaluation decide acceptance.
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STRUCT = ROOT / "tools" / "report_prototypes" / "structure"
for p in (HERE, STRUCT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import candidate as cand
import genome as gm
import sdf_grammar as sg
import primitive_discovery as pd

STRUCTURAL_OPS = [
    "primitive_insertion", "primitive_deletion", "primitive_replacement",
    "boolean_operator_replacement", "transform_modification",
    "symmetry_introduction", "repetition_introduction",
    "subprogram_extraction", "subprogram_duplication", "subprogram_merge",
    "residual_insertion", "residual_removal", "hierarchy_restructuring",
    "basis_replacement", "lod_restructuring", "remove_redundant_op",
    "merge_similar_primitives", "reduce_polynomial_order",
    "replace_residual_with_primitive", "simplify_transforms",
]
MULTIRES_OPS = [
    "residual_subdivision", "residual_merge", "residual_promotion",
    "residual_promotion_primitive", "residual_scale_transfer",
]
ALL_STRUCTURAL_OPS = STRUCTURAL_OPS + MULTIRES_OPS


def _primitive_family_from_context(shape, data, rng, context, op_avoid=None, center=None):
    model = context.get("neural_model") if context else None
    features = context.get("geometry_features") if context else None
    if model is not None and features is not None and rng.random() < 0.45:
        try:
            fam = model.propose_primitive_family(features, rng, avoid=op_avoid)
            if fam:
                return fam
        except Exception:
            pass
    choices = [f for f in gm.FAMILIES if f != op_avoid and f != "plane"]
    return choices[int(rng.integers(0, len(choices)))]


def _fit_near(shape, data, rng, center, radius=0.35, op=None):
    P = data["surface_train"]
    N = data["normals_train"]
    if center is not None:
        idx = np.argsort(np.sum((P - np.asarray(center)[None, :]) ** 2, axis=1))[: min(96, len(P))]
        Ps, Ns = P[idx], N[idx]
    else:
        idx = rng.choice(len(P), size=min(96, len(P)), replace=False)
        Ps, Ns = P[idx], N[idx]
    return gm.fit_primitive(op, Ps, Ns, rng, fallback_center=center, scale=radius)


def primitive_insertion(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    context = context or {}
    tree = genome.tree
    focus_idx = context.get("error_indices")
    center = None
    radius = 0.32
    if focus_idx is not None and len(focus_idx) > 4:
        P = data["field_train_P"][focus_idx]
        c, h = gm.error_point_bounds(P, 0.85)
        center = c
        radius = float(min(0.55, max(0.12, np.max(h) * 0.9)))
    op = _primitive_family_from_context(shape, data, rng, context, center=center)
    if context is not None:
        context["_last_family"] = op
    p = _fit_near(shape, data, rng, center, radius=radius, op=op)
    if p is None:
        p = gm.random_primitive(rng, op=op, center=center, scale=radius)
    bop = ["union", "smooth_union", "union", "subtract", "intersect"][int(rng.integers(0, 5))]
    k = float(rng.uniform(0.015, 0.08)) if bop.startswith("smooth") else 0.0
    return genome.with_tree(cand.combine(bop, tree, p, k))


def primitive_deletion(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    tree = genome.tree
    combs = gm.combine_nodes(tree)
    if combs:
        path, node = combs[int(rng.integers(0, len(combs)))]
        # if node is root or nested, replace it with one child
        if rng.random() < 0.5:
            new_sub = node[3]
        else:
            new_sub = node[4]
        return genome.with_tree(gm.replace_at(tree, path, new_sub))
    xfs = gm.transform_nodes(tree)
    if xfs:
        path, node = xfs[int(rng.integers(0, len(xfs)))]
        return genome.with_tree(gm.replace_at(tree, path, node[-1]))
    res = gm.residual_nodes(tree)
    if res:
        path, node = res[int(rng.integers(0, len(res)))]
        return genome.with_tree(gm.replace_at(tree, path, node[-1]))
    # single primitive: replace with smaller/other primitive
    prims = gm.primitives_of(tree)
    if prims:
        path, node = prims[int(rng.integers(0, len(prims)))]
        p = gm.random_primitive(rng, center=np.zeros(3), scale=0.2)
        return genome.with_tree(gm.replace_at(tree, path, p))
    return genome


def primitive_replacement(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    prims = gm.primitives_of(genome.tree)
    if not prims:
        return primitive_insertion(genome, rng, shape, data, context)
    path, node = prims[int(rng.integers(0, len(prims)))]
    old_op = node[1]
    new_op = _primitive_family_from_context(shape, data, rng, context or {}, op_avoid=old_op)
    if context is not None:
        context["_last_family"] = new_op
    if new_op == old_op:
        new_op = "ellipsoid" if old_op != "ellipsoid" else "rounded_box"
    center = np.asarray(node[2][:3], dtype=np.float64)
    p = _fit_near(shape, data, rng, center, radius=0.32, op=new_op)
    if p is None:
        return genome
    return genome.with_tree(gm.replace_at(genome.tree, path, p))


def boolean_operator_replacement(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    combs = gm.combine_nodes(genome.tree)
    if not combs:
        # wrap in a combine with inserted primitive
        return primitive_insertion(genome, rng, shape, data, context)
    path, node = combs[int(rng.integers(0, len(combs)))]
    ops = [o for o in sg.COMBINE_OPS if o != node[1]]
    op = ops[int(rng.integers(0, len(ops)))]
    k = float(rng.uniform(0.02, 0.09))
    new = cand.combine(op, node[3], node[4], k)
    return genome.with_tree(gm.replace_at(genome.tree, path, new))


def transform_modification(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    xfs = gm.transform_nodes(genome.tree)
    if xfs and rng.random() < 0.65:
        path, node = xfs[int(rng.integers(0, len(xfs)))]
        op, params, child = node[1], list(node[2]), node[3]
        if rng.random() < 0.25:
            # remove the transform
            new_sub = child
        elif op == "translate":
            params = [max(-0.5, min(0.5, params[i] + rng.normal(0, 0.06))) for i in range(3)]
            new_sub = cand.xform(op, child, params)
        elif op == "rotate":
            q = np.asarray(rng.normal(size=4))
            new_sub = cand.xform(op, child, q)
        elif op == "scale_uniform":
            params = [float(np.clip(params[0] * math.exp(rng.normal(0, 0.15)), 0.3, 2.0))]
            new_sub = cand.xform(op, child, params)
        elif op == "scale_anisotropic":
            params = [float(np.clip(v * math.exp(rng.normal(0, 0.12)), 0.3, 2.0)) for v in params]
            new_sub = cand.xform(op, child, params)
        elif op == "repeat_translate":
            params = [max(0.03, abs(v + rng.normal(0, 0.04))) if v > 1e-9 else (0.15 if rng.random() < 0.2 else 0.0) for v in params]
            new_sub = cand.xform(op, child, params)
        elif op == "repeat_radial":
            new_sub = cand.xform(op, child, (float(int(rng.integers(2, 7))),))
        elif op in ("reflect", "symmetry_fold"):
            n = rng.normal(size=3)
            new_sub = cand.xform(op, child, (*n, float(rng.uniform(-0.2, 0.2))))
        else:
            new_sub = child
        return genome.with_tree(gm.replace_at(genome.tree, path, new_sub))
    node = gm.random_primitive(rng, center=np.zeros(3), scale=0.25)
    tree = gm.replace_at(genome.tree, (), cand.combine("union", genome.tree, node, 0.0))
    return genome.with_tree(gm._random_transform(rng, tree))


def _principal_normals(data):
    P = data["surface_train"]
    C = np.cov(P.T) if len(P) > 3 else np.eye(3)
    vals, vecs = np.linalg.eigh(C)
    out = [vecs[:, i] for i in range(3)]
    out += [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]
    return out


def symmetry_introduction(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    P = data["surface_train"]
    normals = _principal_normals(data)
    n = normals[int(rng.integers(0, len(normals)))]
    n = n / max(np.linalg.norm(n), 1e-9)
    off = float(np.dot(n, np.mean(P, axis=0))) if rng.random() < 0.5 else 0.0
    if rng.random() < 0.25:
        t = cand.xform("mirror_x", genome.tree)
    else:
        t = cand.xform("symmetry_fold", genome.tree, (*n, off))
    return genome.with_tree(t)


def repetition_introduction(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    P = data["surface_train"]
    span = np.maximum(np.ptp(P, axis=0), 0.05)
    if rng.random() < 0.55:
        ax = int(rng.integers(0, 3))
        period = float(span[ax] * rng.uniform(0.28, 0.55))
        p = np.zeros(3); p[ax] = period
        t = cand.xform("repeat_translate", genome.tree, p)
    else:
        sectors = float(int(rng.integers(2, 7)))
        t = cand.xform("repeat_radial", genome.tree, (sectors,))
    return genome.with_tree(t)


def subprogram_extraction(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    prims = gm.primitives_of(genome.tree)
    if not prims:
        return genome
    # prefer a repeated primitive family; otherwise extract one occurrence
    counts: Dict[str, List[Tuple[Tuple[int, ...], tuple]]] = {}
    for path, node in prims:
        counts.setdefault(node[1], []).append((path, node))
    repeated = [(op, items) for op, items in counts.items() if len(items) >= 2]
    if repeated:
        op, items = repeated[int(rng.integers(0, len(repeated)))]
        chosen = items
    else:
        op = prims[0][1][1]
        items = [prims[int(rng.integers(0, len(prims)))]]
        chosen = items
    params0 = chosen[0][1][2]
    if any(isinstance(p, tuple) for p in params0):
        return genome
    # parameter slots for all overt primitive parameters
    n_slots = len(params0)
    body = ("prim", op, tuple(("param", i) for i in range(n_slots)))
    # replace from deepest paths first
    tree = genome.tree
    for path, node in sorted(chosen, key=lambda pn: -len(pn[0])):
        args = node[2]
        tree = gm.replace_at(tree, path, cand.template(body, args))
    # respect template bound (<=8 definitions)
    return genome.with_tree(tree)


def subprogram_duplication(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    nodes = list(gm.iter_nodes(genome.tree))
    candidates = [(p, n) for p, n in nodes if p and n[0] in ("prim", "comb", "resid", "xform")]
    if not candidates:
        return primitive_insertion(genome, rng, shape, data, context)
    path, node = candidates[int(rng.integers(0, len(candidates)))]
    # duplicate the subtree with a small translation and combine
    offset = rng.uniform(-0.12, 0.12, 3)
    dup = cand.xform("translate", node, offset)
    bop = ["union", "smooth_union"][int(rng.integers(0, 2))]
    tree = gm.replace_at(genome.tree, path, cand.combine(bop, node, dup, 0.03))
    return genome.with_tree(tree)


def _merge_similar(genome: cand.Genome, rng, shape, data) -> cand.Genome:
    combs = gm.combine_nodes(genome.tree)
    if not combs:
        return genome
    # find sibling primitives under a combine
    path_choice = None
    op = "sphere"
    for path, node in combs:
        if node[3][0] == "prim" and node[4][0] == "prim":
            op = node[3][1]
            path_choice = path
            break
    if path_choice is None:
        return genome
    # fit one primitive to a surface subset near the two primitives
    pr = _fit_near(shape, data, rng, None, radius=0.4, op=op if op != "plane" else "sphere")
    if pr is None:
        return genome
    return genome.with_tree(gm.replace_at(genome.tree, path_choice, pr))


def subprogram_merge(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    return _merge_similar(genome, rng, shape, data)


def residual_insertion(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    prog = genome.compile()
    context = context or {}
    focus = context.get("error_indices")
    if focus is None or len(focus) < 8:
        focus = gm.high_error_indices(prog, shape, data, fraction=0.22)
    P = data["field_train_P"][focus]
    if rng.random() < 0.65:
        center, half = gm.error_point_bounds(P, 0.85)
        # avoid tiny support; keep box within domain
        half = np.clip(half * rng.uniform(0.9, 1.6), 0.10, 0.68)
        center = np.clip(center, -0.55, 0.55)
    else:
        center = np.zeros(3)
        half = np.array([0.68, 0.68, 0.68])
    blend = float(rng.uniform(0.06, 0.22))
    coef = gm.fit_local_residual(prog, shape, data, center, half, blend, None, ridge=float(10 ** rng.uniform(-5, -3)))
    if coef is None:
        return genome
    tree = cand.residual(genome.tree, center, half, blend, coef)
    return genome.with_tree(tree)


def residual_removal(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    res = gm.residual_nodes(genome.tree)
    if not res:
        return remove_redundant_op(genome, rng, shape, data, context)
    path, node = res[0] if rng.random() < 0.5 else res[int(rng.integers(0, len(res)))]
    return genome.with_tree(gm.replace_at(genome.tree, path, node[-1]))


def hierarchy_restructuring(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    tree = genome.tree
    # rotate associative combine trees
    combs = gm.combine_nodes(tree)
    if combs:
        path, node = combs[int(rng.integers(0, len(combs)))]
        op = node[1]
        if node[3][0] == "comb" and node[3][1] == op:
            inner = node[3]
            new_sub = cand.combine(op, inner[3], cand.combine(op, inner[4], node[4],
                                                                float(node[2][0]) if node[2] else 0.0),
                                   float(node[2][0]) if node[2] else 0.0)
            return genome.with_tree(gm.replace_at(tree, path, new_sub))
        if node[4][0] == "comb" and node[4][1] == op:
            inner = node[4]
            new_sub = cand.combine(op, cand.combine(op, node[3], inner[3],
                                                    float(node[2][0]) if node[2] else 0.0),
                                   inner[4], float(node[2][0]) if node[2] else 0.0)
            return genome.with_tree(gm.replace_at(tree, path, new_sub))
        new_sub = cand.combine(op, node[4], node[3], float(node[2][0]) if node[2] else 0.0)
        return genome.with_tree(gm.replace_at(tree, path, new_sub))
    if rng.random() < 0.5:
        return residual_insertion(genome, rng, shape, data, context)
    return primitive_insertion(genome, rng, shape, data, context)


def basis_replacement(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    res = gm.residual_nodes(genome.tree)
    if not res:
        return residual_insertion(genome, rng, shape, data, context)
    path, node = res[int(rng.integers(0, len(res)))]
    center, half, blend, child = node[1], node[2], node[3], node[5]
    # fit Hermite value+gradient basis in the rotated/anisotropic support frame
    prog_base = genome.with_tree(gm.replace_at(genome.tree, path, child)).compile()
    coef = gm.fit_local_residual_hermite(prog_base, shape, data, center, half, blend,
                                         n_points=int(rng.integers(48, 96)))
    if coef is None:
        coef = tuple(float(v) for v in np.asarray(node[4]) * rng.uniform(0.8, 1.2))
    new_sub = cand.residual(child, node[1], node[2], blend, coef)
    return genome.with_tree(gm.replace_at(genome.tree, path, new_sub))


def lod_restructuring(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    res = gm.residual_nodes(genome.tree)
    if len(res) >= 2 and rng.random() < 0.45:
        # collapse/remove one residual layer (reduces LOD depth)
        path, node = res[0]
        return genome.with_tree(gm.replace_at(genome.tree, path, node[-1]))
    if res and rng.random() < 0.5:
        # refit outer residual with alternate support/blend to restructure progressive LOD
        path, node = res[0]
        _, half, blend, child = node[1], np.asarray(node[2]), node[3], node[5]
        base = genome.with_tree(gm.replace_at(genome.tree, path, child))
        coef = gm.fit_local_residual(base.compile(), shape, data, node[1],
                                     np.clip(half * rng.uniform(0.7, 1.2), 0.08, 0.68),
                                     float(np.clip(blend * rng.uniform(0.8, 1.25), 0.05, 0.3)),
                                     gm.high_error_indices(base.compile(), shape, data, 0.25))
        if coef is not None:
            return base.with_tree(cand.residual(base.tree, node[1],
                                               np.clip(half * rng.uniform(0.7, 1.2), 0.08, 0.68),
                                               float(np.clip(blend * rng.uniform(0.8, 1.25), 0.05, 0.3)), coef))
    # add a residual layer (increases progressive LOD depth)
    return residual_insertion(genome, rng, shape, data, context)


def _simplify_once(ast: tuple) -> tuple:
    tag = ast[0]
    if tag == "comb":
        op, params, a, b = ast[1], ast[2], _simplify_once(ast[3]), _simplify_once(ast[4])
        if a == b and op in ("union", "intersect", "smooth_union", "smooth_intersect"):
            return a
        return ("comb", op, params, a, b)
    if tag == "xform":
        op, params, child = ast[1], ast[2], _simplify_once(ast[3])
        if op == "translate" and all(abs(v) < 1e-9 for v in params):
            return child
        if op == "rotate" and abs(params[0] - 1.0) < 1e-9 and all(abs(v) < 1e-9 for v in params[1:]):
            return child
        if op == "scale_uniform" and abs(params[0] - 1.0) < 1e-9:
            return child
        if op == "scale_anisotropic" and all(abs(v - 1.0) < 1e-9 for v in params):
            return child
        if op == "mirror_x" and child[0] == "xform" and child[1] == "mirror_x":
            return child[3]
        if op == "translate" and child[0] == "xform" and child[1] == "translate":
            t = tuple(float(params[i]) + float(child[2][i]) for i in range(3))
            return cand.xform("translate", child[3], t)
        if op == "scale_uniform" and child[0] == "xform" and child[1] == "scale_uniform":
            return cand.xform("scale_uniform", child[3], (float(params[0]) * float(child[2][0]),))
        if op == "rotate" and child[0] == "xform" and child[1] == "rotate":
            q = sg.quat_mul(params, child[2])
            return cand.xform("rotate", child[3], q)
        return ("xform", op, params, child)
    if tag == "resid":
        c, h, b, coef, child = ast[1], ast[2], ast[3], ast[4], _simplify_once(ast[5])
        if max(abs(v) for v in coef) < 1e-7:
            return child
        return ("resid", c, h, b, coef, child)
    if tag == "tpl":
        return ast
    return ast


def remove_redundant_op(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    new_tree = _simplify_once(genome.tree)
    if repr(new_tree) == repr(genome.tree):
        # simplify a random residual coefficient tail or inline single-use template
        res = gm.residual_nodes(genome.tree)
        if res:
            path, node = res[int(rng.integers(0, len(res)))]
            coef = list(node[4])
            coef = [0.0 if abs(v) < np.median(np.abs(coef)) else v for v in coef]
            return genome.with_tree(gm.replace_at(genome.tree, path, cand.residual(node[5], node[1], node[2], node[3], coef)))
        tpl = gm.template_nodes(genome.tree)
        if tpl:
            path, node = tpl[int(rng.integers(0, len(tpl)))]
            return genome.with_tree(gm.replace_at(genome.tree, path, _inline_template(node)))
        return genome
    return genome.with_tree(new_tree)


def _inline_template(node: tuple) -> tuple:
    body, args = node[1], node[2]

    def rec(a):
        if a[0] == "param":
            idx = int(a[1])
            return ("const", _safe_arg(args, idx))
        if a[0] == "prim":
            vals = []
            for p in a[2]:
                if isinstance(p, tuple) and p[0] == "param":
                    vals.append(_safe_arg(args, int(p[1])))
                else:
                    vals.append(p)
            return cand.prim(a[1], vals)
        if a[0] == "const":
            return a
        if a[0] == "comb":
            return cand.combine(a[1], rec(a[3]), rec(a[4]), float(a[2][0]) if a[2] else 0.0)
        if a[0] == "xform":
            return cand.xform(a[1], rec(a[3]), a[2])
        if a[0] == "resid":
            return cand.residual(rec(a[5]), a[1], a[2], a[3], a[4])
        return a
    body2 = rec(body)
    # apply call xform approximately as parent transform (identity for normal cases)
    xf = node[3]
    if abs(xf[0]) + abs(xf[1]) + abs(xf[2]) + abs(xf[4]) + abs(xf[5]) + abs(xf[6]) < 1e-9 and abs(xf[7] - 1) < 1e-9:
        return body2
    return cand.xform("translate", body2, xf[:3]) if any(abs(v) > 1e-9 for v in xf[:3]) else body2


def _safe_arg(args, idx):
    return float(args[idx]) if idx < len(args) else 0.0


def merge_similar_primitives(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    return _merge_similar(genome, rng, shape, data)


def reduce_polynomial_order(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    res = gm.residual_nodes(genome.tree)
    if not res:
        return simplify_transforms(genome, rng, shape, data, context)
    path, node = res[int(rng.integers(0, len(res)))]
    coefs = list(node[4])
    # zero quadratic terms (indices 4..9) and small linear terms
    keep_linear = rng.random() < 0.5
    new = [coefs[0]] + (coefs[1:4] if keep_linear else [0.0, 0.0, 0.0]) + [0.0] * 6
    return genome.with_tree(gm.replace_at(genome.tree, path, cand.residual(node[5], node[1], node[2], node[3], new)))


def replace_residual_with_primitive(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    res = gm.residual_nodes(genome.tree)
    if not res:
        return primitive_replacement(genome, rng, shape, data, context)
    path, node = res[int(rng.integers(0, len(res)))]
    center = np.asarray(node[1], dtype=np.float64)
    op = _primitive_family_from_context(shape, data, rng, context or {}, center=center)
    prim = _fit_near(shape, data, rng, center, radius=float(max(0.12, min(0.5, np.mean(node[2])))), op=op)
    if prim is None:
        return genome
    child = node[-1]
    if child[0] == "const" and abs(child[1]) < 1e-6:
        sub = prim
    else:
        sub = cand.combine("smooth_union", child, prim, 0.025)
    return genome.with_tree(gm.replace_at(genome.tree, path, sub))


def simplify_transforms(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    xfs = gm.transform_nodes(genome.tree)
    if not xfs:
        return remove_redundant_op(genome, rng, shape, data, context)
    path, node = xfs[int(rng.integers(0, len(xfs)))]
    # remove or neutralize transform
    if rng.random() < 0.5:
        new = node[-1]
    else:
        if node[1] == "translate":
            new = cand.xform("translate", node[3], (0.0, 0.0, 0.0))
        elif node[1] == "scale_uniform":
            new = cand.xform("scale_uniform", node[3], (1.0,))
        elif node[1] == "rotate":
            new = cand.xform("rotate", node[3], (1.0, 0.0, 0.0, 0.0))
        else:
            new = node[-1]
    return genome.with_tree(gm.replace_at(genome.tree, path, new))


# ---------------------------------------------------------------------------
# Multi-resolution operators
# ---------------------------------------------------------------------------

def residual_subdivision(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    res = gm.residual_nodes(genome.tree)
    if not res:
        return residual_insertion(genome, rng, shape, data, context)
    path, node = res[int(rng.integers(0, len(res)))]
    center = np.asarray(node[1], dtype=np.float64)
    half = np.asarray(node[2], dtype=np.float64)
    blend = float(node[3])
    child = node[-1]
    axis = int(np.argmax(half))
    # split into two half-support children along longest axis
    new_half = half.copy(); new_half[axis] *= 0.5
    c1 = center.copy(); c2 = center.copy()
    c1[axis] -= new_half[axis]; c2[axis] += new_half[axis]
    base_hexpr = gm.replace_at(genome.tree, path, child) if node[-1][0] != "const" or abs(node[-1][1]) > 1e-6 else None
    base_tree = gm.replace_at(genome.tree, path, child) if path else child
    if base_tree[0] == "const" and abs(base_tree[1]) < 1e-6:
        base_prog = cand.Genome(cand.const(0.0)).compile()
    else:
        base_prog = cand.Genome(base_tree).compile()
    focus = context.get("error_indices") if context else None
    if focus is None or len(focus) < 8:
        focus = gm.high_error_indices(base_prog, shape, data, 0.35)
    coef1 = gm.fit_local_residual(base_prog, shape, data, c1, new_half, blend, focus, ridge=1e-4)
    coef2 = gm.fit_local_residual(base_prog, shape, data, c2, new_half, blend, focus, ridge=1e-4)
    if coef1 is None or coef2 is None:
        return genome
    r1 = cand.residual(cand.const(0.0), c1, new_half, blend, coef1)
    r2 = cand.residual(cand.const(0.0), c2, new_half, blend, coef2)
    merged = cand.combine("add", r1, r2, 0.0)
    if base_tree[0] == "const" and abs(base_tree[1]) < 1e-6:
        new_sub = merged
    else:
        new_sub = cand.combine("add", base_tree, merged, 0.0)
    return genome.with_tree(gm.replace_at(genome.tree, path, new_sub))


def _is_zero_const(a):
    return a[0] == "const" and abs(float(a[1])) < 1e-6


def residual_merge(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    # look for add(combine) containing two residual standalone children
    for path, node in gm.iter_nodes(genome.tree):
        if node[0] == "comb" and node[1] == "add":
            a, b = node[3], node[4]
            if a[0] == "resid" and b[0] == "resid":
                ca = np.asarray(a[1]); cb = np.asarray(b[1])
                ha = np.asarray(a[2]); hb = np.asarray(b[2])
                c = 0.5 * (ca + cb)
                h = np.clip(np.maximum(ca + ha, cb + hb) - np.minimum(ca - ha, cb - hb), 0.08, 1.36) * 0.5
                # refit on base field zero
                blend = 0.5 * (a[3] + b[3])
                base_prog = cand.Genome(cand.const(0.0)).compile()
                # target is reference minus surrounding base? approximate on local points
                coef = gm.fit_local_residual(base_prog, shape, data, c, h, blend,
                                             gm.high_error_indices(base_prog, shape, data, 0.35), ridge=1e-4)
                if coef is None:
                    return genome
                merged = cand.residual(cand.const(0.0), c, h, blend, coef)
                return genome.with_tree(gm.replace_at(genome.tree, path, merged))
    # fallback collapse one residual layer
    res = gm.residual_nodes(genome.tree)
    if len(res) >= 2:
        path, node = res[0]
        return genome.with_tree(gm.replace_at(genome.tree, path, node[-1]))
    if res:
        path, node = res[0]
        return genome.with_tree(gm.replace_at(genome.tree, path, node[-1]))
    return genome


def residual_promotion(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    res = gm.residual_nodes(genome.tree)
    if not res:
        return residual_insertion(genome, rng, shape, data, context)
    path, node = res[int(rng.integers(0, len(res)))]
    center = np.asarray(node[1], dtype=np.float64)
    op = _primitive_family_from_context(shape, data, rng, context or {}, center=center)
    if context is not None:
        context["_last_family"] = op
    prim = _fit_near(shape, data, rng, center, radius=float(max(0.12, min(0.45, np.mean(node[2])))), op=op)
    if prim is None:
        return genome
    child = node[-1]
    if _is_zero_const(child):
        sub = prim
    else:
        sub = cand.combine("smooth_union", child, prim, float(rng.uniform(0.01, 0.05)))
    return genome.with_tree(gm.replace_at(genome.tree, path, sub))


def residual_promotion_primitive(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    return residual_promotion(genome, rng, shape, data, context)


def residual_scale_transfer(genome: cand.Genome, rng, shape, data, context=None) -> cand.Genome:
    # Move information between coarse base and fine local residual: shrink
    # residual support and refit remaining local error, or expand/merge.
    res = gm.residual_nodes(genome.tree)
    if not res:
        return residual_insertion(genome, rng, shape, data, context)
    path, node = res[int(rng.integers(0, len(res)))]
    center = np.asarray(node[1], dtype=np.float64)
    half = np.asarray(node[2], dtype=np.float64)
    blend = float(node[3])
    child = node[-1]
    base_tree = gm.replace_at(genome.tree, path, child) if path else child
    base_prog = cand.Genome(base_tree).compile()
    if rng.random() < 0.5:
        new_half = np.clip(half * rng.uniform(0.55, 0.82), 0.08, 0.68)
        focus = context.get("error_indices") if context else None
        if focus is None or len(focus) < 8:
            focus = gm.high_error_indices(base_prog, shape, data, 0.25)
        coef = gm.fit_local_residual(base_prog, shape, data, center, new_half, blend, focus, ridge=1e-4)
        if coef is None:
            return genome
        new_node = cand.residual(child, center, new_half, blend, coef)
        return genome.with_tree(gm.replace_at(genome.tree, path, new_node))
    # promote residual region to a primitive and re-add a smaller residual
    new_half = np.clip(half * 0.6, 0.08, 0.68)
    coef = gm.fit_local_residual(base_prog, shape, data, center, new_half, blend,
                                 gm.high_error_indices(base_prog, shape, data, 0.2), ridge=1e-4)
    if coef is None:
        return genome
    return genome.with_tree(gm.replace_at(genome.tree, path,
                                          cand.residual(child, center, new_half, blend, coef)))


OP_FUNCS = {
    "primitive_insertion": primitive_insertion,
    "primitive_deletion": primitive_deletion,
    "primitive_replacement": primitive_replacement,
    "boolean_operator_replacement": boolean_operator_replacement,
    "transform_modification": transform_modification,
    "symmetry_introduction": symmetry_introduction,
    "repetition_introduction": repetition_introduction,
    "subprogram_extraction": subprogram_extraction,
    "subprogram_duplication": subprogram_duplication,
    "subprogram_merge": subprogram_merge,
    "residual_insertion": residual_insertion,
    "residual_removal": residual_removal,
    "hierarchy_restructuring": hierarchy_restructuring,
    "basis_replacement": basis_replacement,
    "lod_restructuring": lod_restructuring,
    "remove_redundant_op": remove_redundant_op,
    "merge_similar_primitives": merge_similar_primitives,
    "reduce_polynomial_order": reduce_polynomial_order,
    "replace_residual_with_primitive": replace_residual_with_primitive,
    "simplify_transforms": simplify_transforms,
    "residual_subdivision": residual_subdivision,
    "residual_merge": residual_merge,
    "residual_promotion": residual_promotion,
    "residual_promotion_primitive": residual_promotion_primitive,
    "residual_scale_transfer": residual_scale_transfer,
}


def apply_structural_op(op: str, genome: cand.Genome, rng, shape, data, context=None):
    fn = OP_FUNCS.get(op)
    if fn is None:
        return None
    try:
        out = fn(genome, rng, shape, data, context)
        if isinstance(out, cand.Genome) and out.structural_hash() != genome.structural_hash():
            out.validate()
            return out
    except Exception:
        return None
    return None
