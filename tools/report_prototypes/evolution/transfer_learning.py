#!/usr/bin/env python3
"""Geometry descriptors, cross-object archive retrieval and template adaptation.

Strict split: only training-split shapes populate the persistent archive;
held-out shapes are never inserted before transfer evaluation.  Adaptation
rescales coordinates to the target bounding statistics and refits residual
coefficients to the target training split without touching test data.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STRUCT = ROOT / "tools" / "report_prototypes" / "structure"
for p in (HERE, STRUCT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import candidate as cand
import genome as gm
import sys as _sys
_sys.path.insert(0, str(STRUCT))
import neural_guidance as ng_struct
import novelty_archive as na

_GEOM_CACHE: Dict[str, np.ndarray] = {}


def shape_descriptor(shape: Any, data: Dict[str, Any]) -> np.ndarray:
    P = np.asarray(data["surface_train"], dtype=np.float64)
    N = np.asarray(data["normals_train"], dtype=np.float64)
    if len(P) > 0:
        mu = P.mean(axis=0)
        X = P - mu
        cov = X.T @ X / max(len(X), 1)
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        vals = np.maximum(vals[order], 0.0)
        ext = np.ptp(P, axis=0)
        r = np.linalg.norm(X, axis=1)
        rq = [float(np.percentile(r, q)) for q in (25, 50, 75, 90)]
        Un = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        coherence = float(np.linalg.norm(Un.mean(axis=0)))
    else:
        mu = np.zeros(3); vals = np.zeros(3); ext = np.zeros(3); rq = [0, 0, 0, 0]; coherence = 0
    inside_frac = float(np.mean(data["field_train_V"] < 0.0))
    ev = vals / max(float(np.sum(vals)), 1e-12)
    desc = np.concatenate([mu, ext, np.sqrt(vals), ev, np.asarray(rq), [coherence, inside_frac, len(P) / 320.0]])
    return np.asarray(desc, dtype=np.float64)


def geometry_features(shape: Any, data: Dict[str, Any]) -> np.ndarray:
    if shape.name in _GEOM_CACHE:
        return _GEOM_CACHE[shape.name]
    P = data["surface_train"][:: max(1, len(data["surface_train"]) // 160)]
    N = data["normals_train"][:: max(1, len(data["surface_train"]) // 160)]
    try:
        feat = ng_struct.geometric_feature_vector(P, N, curvature=np.zeros((1, 2)))
    except Exception:
        feat = np.zeros(21)
    _GEOM_CACHE[shape.name] = np.asarray(feat, dtype=np.float64)
    return _GEOM_CACHE[shape.name]


def _scaled(value, factor):
    return float(np.clip(float(value) * factor, 1e-3, 1.5))


def _remap_ast(ast: tuple, src_center, src_ext, dst_center, dst_ext) -> tuple:
    sc = np.asarray(src_center); se = np.maximum(np.asarray(src_ext), 1e-3)
    dc = np.asarray(dst_center); de = np.maximum(np.asarray(dst_ext), 1e-3)
    ratio = np.clip(de / se, 0.45, 2.2)
    mean_ratio = float(np.clip(np.mean(ratio), 0.45, 2.2))

    def mapc(c):
        return np.clip(dc + (np.asarray(c, dtype=np.float64) - sc) * ratio, -0.64, 0.64)

    tag = ast[0]
    if tag == "prim":
        op = ast[1]; p = list(ast[2])
        h = list(p[:3]); h = mapc(h)
        q = list(p[3:7]) if len(p) >= 7 and op not in ("sphere", "plane") else []
        tail = p[7:] if len(p) >= 7 and op not in ("sphere", "plane") else p[3:]
        if op == "plane":
            return ast
        if op == "sphere":
            p2 = [float(h[0]), float(h[1]), float(h[2]), _scaled(p[3], mean_ratio)]
        elif op in ("ellipsoid", "box"):
            t2 = [_scaled(tail[i], ratio[i]) for i in range(3)]
            p2 = [*h, *q, *t2]
        elif op == "rounded_box":
            t2 = [_scaled(tail[i], ratio[i]) for i in range(3)]
            r2 = min(_scaled(tail[3], mean_ratio), 0.85 * min(t2))
            p2 = [*h, *q, *t2, r2]
        elif op == "capsule":
            p2 = [*h, *q, _scaled(tail[0], mean_ratio), _scaled(tail[1], mean_ratio)]
        elif op == "cylinder":
            p2 = [*h, *q, _scaled(tail[0], ratio[2]), _scaled(tail[1], ratio[0])]
        elif op == "cone":
            p2 = [*h, *q, _scaled(tail[0], ratio[2]), _scaled(tail[1], ratio[0]), _scaled(tail[2], ratio[0])]
        elif op == "torus":
            p2 = [*h, *q, _scaled(tail[0], mean_ratio), _scaled(tail[1], mean_ratio)]
        else:
            return ast
        try:
            return cand.prim(op, p2)
        except Exception:
            return ast
    if tag == "comb":
        return ("comb", ast[1], ast[2], _remap_ast(ast[3], src_center, src_ext, dst_center, dst_ext),
                _remap_ast(ast[4], src_center, src_ext, dst_center, dst_ext))
    if tag == "xform":
        op = ast[1]; pp = ast[2]
        if op == "translate":
            c = mapc(np.asarray(pp) + sc) - dc
            return cand.xform(op, _remap_ast(ast[3], src_center, src_ext, dst_center, dst_ext), c)
        return ("xform", op, pp, _remap_ast(ast[3], src_center, src_ext, dst_center, dst_ext))
    if tag == "resid":
        c = mapc(ast[1])
        h = np.clip(np.asarray(ast[2], dtype=np.float64) * ratio, 0.05, 0.7)
        return ("resid", tuple(c), tuple(float(v) for v in h), ast[3], ast[4],
                _remap_ast(ast[5], src_center, src_ext, dst_center, dst_ext))
    if tag == "tpl":
        return ("tpl", _remap_ast(ast[1], src_center, src_ext, dst_center, dst_ext), ast[2], ast[3])
    return ast


def refit_residuals(genome: cand.Genome, shape: Any, data: Dict[str, Any]) -> cand.Genome:
    cur = genome
    # refit each residual node to the target training residual (two sweeps)
    for _ in range(2):
        res_paths = [p for p, n in gm.residual_nodes(cur.tree)]
        if not res_paths:
            break
        for path in res_paths:
            try:
                node = gm.get_at(cur.tree, path)
                if node[0] != "resid":
                    continue
                c, h, blend, coeffs, child = node[1], node[2], node[3], node[4], node[5]
                without = gm.replace_at(cur.tree, path, child)
                base_prog = cand.Genome(without, cur.param_bits).compile()
                mask = np.all(np.abs((data["field_train_P"] - np.asarray(c)) / np.maximum(np.asarray(h), 1e-4)) < 1.0, axis=1)
                idx = np.where(mask)[0]
                if len(idx) < 16:
                    idx = np.argsort(np.abs(base_prog.eval(data["field_train_P"]) - data["field_train_V"]))[::-1][:64]
                coef = gm.fit_local_residual(base_prog, shape, data, c, h, blend, idx, ridge=1e-4)
                if coef is not None:
                    cur = cur.with_tree(gm.replace_at(cur.tree, path, cand.residual(child, c, h, blend, coef)))
            except Exception:
                continue
    return cur


def adapt_template_to_target(genome: cand.Genome, target_shape: Any, target_data: Dict[str, Any],
                             source_meta: Optional[Dict[str, Any]] = None) -> cand.Genome:
    desc_t = shape_descriptor(target_shape, target_data)
    src_desc = source_meta.get("shape_descriptor") if source_meta else None
    if src_desc is not None and len(src_desc) >= 9:
        # source descriptor layout: mu[3], ext[3], sqrt(ev)[3], ...
        sc = src_desc[:3]; se = src_desc[3:6]
        dc = desc_t[:3]; de = desc_t[3:6]
    else:
        sc = np.zeros(3); se = np.ones(3); dc = desc_t[:3]; de = desc_t[3:6]
    try:
        remapped = _remap_ast(genome.tree, sc, se, dc, de)
        g = cand.Genome(remapped, genome.param_bits)
        if not g.validate().get("valid"):
            g = genome
    except Exception:
        g = genome
    return refit_residuals(g, target_shape, target_data)


def retrieve_transfer_seeds(archive: na.EvolutionArchive, target_shape: Any, target_data: Dict[str, Any],
                            k: int = 3) -> List[Dict[str, Any]]:
    desc_t = shape_descriptor(target_shape, target_data)
    entries = list(archive.templates) if archive.templates else list(archive.pareto)
    scored = []
    for e in entries:
        src = e.get("shape")
        if not src or src == target_shape.name:
            continue
        sd = e.get("shape_descriptor")
        if sd is None or len(sd) < 9:
            # fallback descriptor from stored fields
            continue
        sd = np.asarray(sd, dtype=np.float64)
        # geometry-only cosine/L2 distance normalised
        scale = np.maximum(np.abs(sd) + np.abs(desc_t), 1e-6)
        d = float(np.mean(np.abs(sd - desc_t) / scale))
        scored.append((d, e, sd))
    scored.sort(key=lambda x: (x[0], str(x[1].get("source_shape", x[1].get("shape")))))
    out = []
    used_shapes = set(); used_hashes = set()
    for dist, e, sd in scored:
        src = e.get("shape")
        h = e.get("hash")
        if h in used_hashes or src in used_shapes:
            continue
        g = archive.genome_from_entry(e)
        if g is None:
            continue
        try:
            adapted = adapt_template_to_target(g, target_shape, target_data, e)
            if not adapted.validate().get("valid"):
                continue
            try:
                pr = adapted.compile()
                fi = np.linspace(0, len(target_data["field_train_P"]) - 1, min(96, len(target_data["field_train_P"]))).astype(int)
                pred = pr.eval(target_data["field_train_P"][fi])
                train_score = float(np.sqrt(np.mean((pred - target_data["field_train_V"][fi]) ** 2)))
            except Exception:
                train_score = 9.0
            out.append({
                "genome": adapted,
                "source_shape": src,
                "source_hash": h,
                "similarity_distance": float(dist),
                "source_field_rmse": e.get("field_rmse"),
                "source_bytes": e.get("bytes"),
                "adaptation_train_rmse": train_score,
            })
            used_shapes.add(src); used_hashes.add(h)
        except Exception:
            continue
    out.sort(key=lambda x: (x.get("adaptation_train_rmse", 9.0), x["similarity_distance"]))
    return out[:k]


def augmentation_summary(seeds: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "retrieved": len(seeds),
        "sources": [s["source_shape"] for s in seeds],
        "similarity_distances": [round(float(s["similarity_distance"]), 5) for s in seeds],
        "source_hashes": [s["source_hash"] for s in seeds],
    }
