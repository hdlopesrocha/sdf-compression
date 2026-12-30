#!/usr/bin/env python3
"""Numerical mutation operators for executable evolved SDF programs.

Covers translation, rotation, scale, primitive dimensions, smoothness,
residual coefficients/support, basis-related parameter grids, quantization
precision and local-precision mutations with explicit parameter constraints.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

NUMERICAL_OPS = [
    "translation", "rotation", "scale", "primitive_dimension", "smoothness",
    "coefficient", "residual_support", "quantization", "local_precision",
]


def _clamp_center(arr, lim=0.62):
    return np.clip(arr, -lim, lim)


def translation(genome: cand.Genome, rng, shape, data, context=None):
    tree = genome.tree
    targets = []
    for path, node in gm.primitives_of(tree):
        targets.append((path, node, "prim"))
    for path, node in gm.transform_nodes(tree):
        if node[1] == "translate":
            targets.append((path, node, "xform"))
    for path, node in gm.residual_nodes(tree):
        targets.append((path, node, "resid"))
    if not targets:
        return genome
    path, node, kind = targets[int(rng.integers(0, len(targets)))]
    delta = rng.normal(0, 0.055, 3)
    if kind == "prim":
        p = list(node[2]); p[:3] = _clamp_center(np.asarray(p[:3]) + delta)
        new = ("prim", node[1], tuple(float(v) for v in p))
    elif kind == "xform":
        p = [float(v) + float(d) for v, d in zip(node[2], delta)]
        new = cand.xform("translate", node[3], _clamp_center(np.asarray(p)))
    else:
        c = _clamp_center(np.asarray(node[1]) + delta)
        new = ("resid", tuple(float(v) for v in c), node[2], node[3], node[4], node[5])
    return genome.with_tree(gm.replace_at(tree, path, new))


def rotation(genome: cand.Genome, rng, shape, data, context=None):
    tree = genome.tree
    targets = []
    for path, node in gm.primitives_of(tree):
        if node[1] in ("ellipsoid", "box", "rounded_box", "capsule", "cylinder", "cone", "torus"):
            targets.append((path, node, "prim"))
    for path, node in gm.transform_nodes(tree):
        if node[1] == "rotate":
            targets.append((path, node, "xform"))
    if not targets:
        return genome
    path, node, kind = targets[int(rng.integers(0, len(targets)))]
    axis = rng.normal(size=3); axis /= max(np.linalg.norm(axis), 1e-9)
    angle = rng.normal(0, 0.25)
    dq = sg.quat_from_axis_angle(axis, float(angle))
    if kind == "prim":
        p = list(node[2])
        q = sg.quat_mul(dq, tuple(p[3:7]))
        p[3:7] = q
        new = cand.prim(node[1], p)
    else:
        q = sg.quat_mul(dq, node[2])
        new = cand.xform("rotate", node[3], q)
    return genome.with_tree(gm.replace_at(tree, path, new))


def scale(genome: cand.Genome, rng, shape, data, context=None):
    tree = genome.tree
    targets = []
    for path, node in gm.primitives_of(tree):
        targets.append((path, node, "prim"))
    for path, node in gm.transform_nodes(tree):
        if node[1] in ("scale_uniform", "scale_anisotropic"):
            targets.append((path, node, "xform"))
    if not targets:
        return genome
    path, node, kind = targets[int(rng.integers(0, len(targets)))]
    factor = float(math.exp(rng.normal(0, 0.18)))
    if kind == "xform":
        p = [float(np.clip(v * factor, 0.3, 2.0)) for v in node[2]]
        new = cand.xform(node[1], node[3], p)
    else:
        op = node[1]; p = list(node[2])
        if op == "sphere":
            p[3] = float(np.clip(p[3] * factor, 0.01, 0.8))
        elif op in ("ellipsoid", "box"):
            p[7:10] = [float(np.clip(v * factor, 0.01, 0.8)) for v in p[7:10]]
        elif op == "rounded_box":
            p[7:10] = [float(np.clip(v * factor, 0.015, 0.8)) for v in p[7:10]]
            p[10] = min(float(p[10]), 0.9 * min(p[7:10]))
        elif op in ("capsule", "cylinder", "cone", "torus"):
            p[7:10] = [float(np.clip(v * factor, 0.01, 0.8)) for v in p[7:10]]
        else:
            return genome
        new = cand.prim(op, p)
    return genome.with_tree(gm.replace_at(tree, path, new))


def primitive_dimension(genome: cand.Genome, rng, shape, data, context=None):
    prims = gm.primitives_of(genome.tree)
    if not prims:
        return genome
    path, node = prims[int(rng.integers(0, len(prims)))]
    op = node[1]; p = list(node[2])
    if op == "sphere":
        p[3] = float(np.clip(p[3] + rng.normal(0, 0.025), 0.01, 0.8))
    else:
        # mutate one tail dimension parameter (radius/extent/height etc)
        j = int(rng.integers(7, len(p)))
        p[j] = float(np.clip(p[j] + rng.normal(0, 0.025), 0.01, 0.9))
        if op == "rounded_box":
            p[10] = min(float(p[10]), 0.9 * min(p[7:10]))
    return genome.with_tree(gm.replace_at(genome.tree, path, cand.prim(op, p)))


def smoothness(genome: cand.Genome, rng, shape, data, context=None):
    targets = []
    for path, node in gm.combine_nodes(genome.tree):
        if node[1] in sg.COMBINE_K_PARAM:
            targets.append((path, node, "comb"))
    for path, node in gm.residual_nodes(genome.tree):
        targets.append((path, node, "resid"))
    if not targets:
        # convert one hard combine into smooth
        combs = gm.combine_nodes(genome.tree)
        if not combs:
            return genome
        path, node = combs[int(rng.integers(0, len(combs)))]
        new = cand.combine("smooth_" + ("union" if node[1] in ("union", "subtract") else "intersect"),
                           node[3], node[4], float(rng.uniform(0.02, 0.08)))
        return genome.with_tree(gm.replace_at(genome.tree, path, new))
    path, node, kind = targets[int(rng.integers(0, len(targets)))]
    if kind == "comb":
        k = float(np.clip(node[2][0] * math.exp(rng.normal(0, 0.35)), 0.005, 0.25))
        new = cand.combine(node[1], node[3], node[4], k)
    else:
        b = float(np.clip(node[3] + rng.normal(0, 0.04), 0.04, 0.35))
        new = cand.residual(node[5], node[1], node[2], b, node[4])
    return genome.with_tree(gm.replace_at(genome.tree, path, new))


def coefficient(genome: cand.Genome, rng, shape, data, context=None):
    res = gm.residual_nodes(genome.tree)
    if not res:
        # perturb primitive dimension as fallback
        return primitive_dimension(genome, rng, shape, data, context)
    path, node = res[int(rng.integers(0, len(res)))]
    coef = list(node[4])
    idx = int(rng.integers(0, 10))
    step = 0.015 if idx < 4 else 0.008
    coef[idx] = float(coef[idx] + rng.normal(0, step))
    new = cand.residual(node[5], node[1], node[2], node[3], coef)
    return genome.with_tree(gm.replace_at(genome.tree, path, new))


def residual_support(genome: cand.Genome, rng, shape, data, context=None):
    res = gm.residual_nodes(genome.tree)
    if not res:
        return translation(genome, rng, shape, data, context)
    path, node = res[int(rng.integers(0, len(res)))]
    c = np.asarray(node[1], dtype=np.float64)
    h = np.asarray(node[2], dtype=np.float64)
    if rng.random() < 0.6:
        h = np.clip(h * np.exp(rng.normal(0, 0.18, 3)), 0.05, 0.7)
    else:
        ax = int(rng.integers(0, 3))
        c[ax] = float(np.clip(c[ax] + rng.normal(0, 0.04), -0.55, 0.55))
    new = cand.residual(node[5], c, h, node[3], node[4])
    return genome.with_tree(gm.replace_at(genome.tree, path, new))


def quantization(genome: cand.Genome, rng, shape, data, context=None):
    new_bits = 32 if genome.param_bits == 16 else 16
    return cand.Genome(genome.tree, param_bits=new_bits)


def local_precision(genome: cand.Genome, rng, shape, data, context=None):
    # round selected residual coefficients to a coarse local grid while
    # keeping the rest of the program precision unchanged
    res = gm.residual_nodes(genome.tree)
    if not res:
        return quantization(genome, rng, shape, data, context)
    path, node = res[int(rng.integers(0, len(res)))]
    q = float(10 ** rng.uniform(-3, -1.8))
    coef = [float(round(v / q) * q) for v in node[4]]
    new = cand.residual(node[5], node[1], node[2], node[3], coef)
    return genome.with_tree(gm.replace_at(genome.tree, path, new))


OP_FUNCS = {
    "translation": translation,
    "rotation": rotation,
    "scale": scale,
    "primitive_dimension": primitive_dimension,
    "smoothness": smoothness,
    "coefficient": coefficient,
    "residual_support": residual_support,
    "quantization": quantization,
    "local_precision": local_precision,
}


def apply_numerical_op(op: str, genome: cand.Genome, rng, shape, data, context=None):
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
