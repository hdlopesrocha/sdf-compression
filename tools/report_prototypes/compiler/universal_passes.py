#!/usr/bin/env python3
"""Compiler passes for the Universal SDF Representation Compiler prototype.

Passes operate on typed USIR modules and preserve or propagate declared
mathematical semantics/error/Lipschitz metadata.  They are deterministic and
bounded.  The integrated e-graph rewrite subset is an equality-saturation
exploration with explicit iteration/node budgets and cost-based extraction.
"""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

import universal_ir as uir
import universal_eval as ue
from universal_ir import Module, OPS, SCALAR, VEC3, canonical_params, norm_quat

META_KEEP_KEYS = ("semantics", "distance", "zero_set", "error_bound", "error_class",
                  "lipschitz", "lipschitz_class", "gradient", "sign_class", "value_bound",
                  "precision", "lods", "provenance", "preserve", "target_hints",
                  "ray_step_safe")
COMMUTATIVE = {"add", "mul", "min", "max", "union", "intersect", "smooth_union", "smooth_intersect",
               "vadd", "vmul", "vdot"}
ASSOCIATIVE = {"add", "mul", "min", "max", "union", "intersect", "vadd"}
PRIMITIVES = {"sphere", "ellipsoid", "box", "rounded_box", "capsule", "cylinder", "cone", "torus", "plane"}
DATA_OPS = {"rbf_field", "grid_sampled", "wavelet_field", "symbol_field", "tensor_field", "region_field"}


def _copy_meta_for_new_module(old_mod: Module, new_mod: Module, mapping: Dict[int, int],
                              roots_override: bool = True) -> None:
    """Preserve root semantic metadata (especially empirical error bounds and
    provenance) when a pass rewrites a module, and retain provenance on nodes."""
    for old_id, new_id in mapping.items():
        if old_id >= len(old_mod.nodes) or new_id >= len(new_mod.nodes):
            continue
        old = old_mod.nodes[old_id]
        if old.meta.get("error_class") in ("empirical", "unknown") or old.op in DATA_OPS or old.meta.get("provenance") == "neural_compiled":
            nd = new_mod.nodes[new_id]
            # preserve error/lipschitz semantics for empirical leaves/root expressions
            for k in META_KEEP_KEYS:
                if k in old.meta:
                    nd.meta[k] = _canon_meta_val(old.meta[k])
    if roots_override:
        for name, old_id in old_mod.roots.items():
            new_id = mapping.get(old_id)
            if new_id is not None:
                new_mod.roots[name] = new_id
                oldm = old_mod.nodes[old_id].meta
                nd = new_mod.nodes[new_id]
                for k in META_KEEP_KEYS:
                    if k in oldm:
                        nd.meta[k] = _canon_meta_val(oldm[k])


def _canon_meta_val(v):
    if isinstance(v, (list, tuple)):
        return tuple(_canon_meta_val(x) for x in v)
    if isinstance(v, np.generic):
        return v.item()
    return v


def _make_base_module(old: Module, name_suffix: str, intern: Optional[bool] = None) -> Module:
    m = Module(source_family=old.source_family, name=old.name + name_suffix,
               domain_min=old.domain_min, domain_max=old.domain_max,
               intern=old.intern if intern is None else bool(intern))
    m.notes = copy.deepcopy(old.notes)
    return m


def _re_add_data(m: Module, old: Module) -> Dict[str, str]:
    idmap = {}
    for did, db in old.data.items():
        arrays = {k: np.ascontiguousarray(v.copy()) for k, v in db.arrays.items()}
        idmap[did] = m.add_data(arrays, db.meta)
        # ensure deterministic id equality (content-addressed)
        assert idmap[did] == did, "data id changed unexpectedly"
    return idmap


# ---------------------------------------------------------------------------
# Quaternion / affine helper for transform fusion
# ---------------------------------------------------------------------------
def _quat_matrix(q) -> np.ndarray:
    x, y, z, w = norm_quat(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _matrix_quat(R: np.ndarray) -> Tuple[float, float, float, float]:
    # convert row-vector matrix R (our rotate op val = p @ R) to q with quat_to_matrix(q)^T? 
    # Actually _quat_matrix(q) equals fp.quat_to_matrix(q); and rotate computes p @ R.
    # Matrix-to-quaternion via standard algorithm for R^T or R? For quaternion q, our R = fp.quat_to_matrix(q)
    # is the standard active rotation matrix? Check product numerically by reconstructing:
    m = np.asarray(R, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s; x = (m[2, 1] - m[1, 2]) / s; y = (m[0, 2] - m[2, 0]) / s; z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s; x = 0.25 * s; y = (m[0, 1] + m[1, 0]) / s; z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s; x = (m[0, 1] + m[1, 0]) / s; y = 0.25 * s; z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s; x = (m[0, 2] + m[2, 0]) / s; y = (m[1, 2] + m[2, 1]) / s; z = 0.25 * s
    # Our quat_matrix(q) convention may correspond to transpose; test both signs? We use matrix directly
    # to derive via quaternion formula relation; verify in tests. Here use standard conversion and test.
    return norm_quat((x, y, z, w))


def compose_rotations(q1, q2):
    """Return q such that R(q) == R(q1) @ R(q2) in our row-vector rotate convention."""
    R = _quat_matrix(q1) @ _quat_matrix(q2)
    return _matrix_quat(R)


# ---------------------------------------------------------------------------
# Canonicalization
# ---------------------------------------------------------------------------
def canonicalize(module: Module, intern: Optional[bool] = None) -> Tuple[Module, Dict[str, Any]]:
    t0 = time.perf_counter()
    m = _make_base_module(module, ":canon", intern=(module.intern if intern is None else intern))
    _re_add_data(m, module)
    mapping: Dict[int, int] = {}
    stats = {"rule_counts": {}}
    def bump(rule):
        stats["rule_counts"][rule] = stats["rule_counts"].get(rule, 0) + 1

    def add_node(op, args, params, old_meta=None):
        nid = m.add(op, tuple(args), tuple(params))
        if old_meta is not None:
            nd = m.nodes[nid]
            # keep empirical metadata for unchanged semantic node kinds
            if old_meta.get("error_class") in ("empirical", "unknown") or op in DATA_OPS:
                for k in META_KEEP_KEYS:
                    if k in old_meta:
                        nd.meta[k] = _canon_meta_val(old_meta[k])
        return nid

    for old in module.nodes:
        op = old.op
        args = tuple(mapping[a] for a in old.args)
        params = old.params
        meta = old.meta
        if op == "translate" and m.nodes[args[0]].op == "translate":
            inner = m.nodes[args[0]]
            total = tuple(float(a) + float(b) for a, b in zip(params, inner.params))
            if all(abs(v) < 1e-15 for v in total):
                mapping[old.id] = inner.args[0]; bump("translate_cancel")
            else:
                mapping[old.id] = add_node("translate", (inner.args[0],), total, meta); bump("translate_compose")
            continue
        if op == "translate" and all(abs(float(v)) < 1e-15 for v in params):
            mapping[old.id] = args[0]; bump("translate_zero_removed"); continue
        if op == "rotate":
            if m.nodes[args[0]].op == "rotate":
                inner = m.nodes[args[0]]
                q = compose_rotations(inner.params, params)
                mapping[old.id] = add_node("rotate", (inner.args[0],), q, meta); bump("rotate_compose"); continue
            if all(abs(float(a) - b) < 1e-12 for a, b in zip(params, (0.0, 0.0, 0.0, 1.0))):
                mapping[old.id] = args[0]; bump("rotate_identity_removed"); continue
        if op == "scale_point":
            if m.nodes[args[0]].op == "scale_point":
                inner = m.nodes[args[0]]
                s = tuple(float(a) * float(b) for a, b in zip(inner.params, params))
                mapping[old.id] = add_node("scale_point", (inner.args[0],), s, meta); bump("scale_compose"); continue
            if all(abs(float(a) - 1.0) < 1e-12 for a in params):
                mapping[old.id] = args[0]; bump("scale_identity_removed"); continue
        if op == "fold_x" and m.nodes[args[0]].op == "fold_x":
            mapping[old.id] = m.nodes[args[0]].args[0]; bump("fold_x_idempotent"); continue
        if op == "mirror_point" and m.nodes[args[0]].op == "mirror_point":
            inner = m.nodes[args[0]]
            if all(abs(a - b) < 1e-12 for a, b in zip(inner.params, params)):
                mapping[old.id] = inner.args[0]; bump("mirror_involution"); continue
        if op in COMMUTATIVE and len(args) == 2:
            a0, a1 = args
            if (m.nodes[a1].digest, a1) < (m.nodes[a0].digest, a0):
                args = (a1, a0); bump("commutative_sorted")
        if op == "poly":
            # canonical_params already fused/sorted terms; count duplicate/zero removal relative to raw? params old already canonical
            pass
        # generic node rebuild with canonicalized args
        mapping[old.id] = add_node(op, args, params, meta)
    for name, rid in module.roots.items():
        m.set_root(name, mapping[rid])
    # restore root metadata from original
    for name, old_id in module.roots.items():
        nid = m.nodes[m.roots[name]]
        oldm = module.nodes[old_id].meta
        for k in META_KEEP_KEYS:
            if k in oldm:
                nid.meta[k] = _canon_meta_val(oldm[k])
    stats.update(nodes_before=len(module.nodes), nodes_after=len(m.nodes),
                 reachable_before=len(module.reachable()), reachable_after=len(m.reachable()),
                 sec=time.perf_counter() - t0)
    return m, stats


# ---------------------------------------------------------------------------
# Algebraic simplification + constant folding
# ---------------------------------------------------------------------------
def _const_value(m: Module, nid: int):
    nd = m.nodes[nid]
    if nd.op == "const":
        return float(nd.params[0])
    if nd.op == "vconst":
        return tuple(float(v) for v in nd.params)
    return None


def _fold_scalar(op: str, a: float, b: Optional[float], params) -> Optional[float]:
    try:
        if op == "add": r = a + b
        elif op == "sub": r = a - b
        elif op == "mul": r = a * b
        elif op == "div": r = a / b if abs(b) > 1e-15 else None
        elif op == "min": r = min(a, b)
        elif op == "max": r = max(a, b)
        elif op == "union": r = min(a, b)
        elif op == "intersect": r = max(a, b)
        elif op == "subtract": r = max(a, -b)
        elif op == "smooth_union":
            k = float(params[0]); h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
            r = float(b + h * (a - b) - k * h * (1.0 - h))
        elif op == "smooth_intersect":
            k = float(params[0]); h = np.clip(0.5 + 0.5 * (-b + a) / k, 0.0, 1.0)
            r = -float(-b + h * (-a + b) - k * h * (1.0 - h))
        elif op == "smooth_subtract":
            k = float(params[0]); a2, b2 = -a, b
            h = np.clip(0.5 + 0.5 * (b2 - a2) / k, 0.0, 1.0)
            r = -float(b2 + h * (a2 - b2) - k * h * (1.0 - h))
        elif op == "residual":
            r = a + b if params[0] == "add" else a * (1.0 + b)
        elif op == "neg": r = -a
        elif op == "abs": r = abs(a)
        elif op == "sqrt": r = math.sqrt(max(a, 0.0))
        elif op == "exp": r = math.exp(min(a, 600.0))
        elif op == "tanh": r = math.tanh(a)
        elif op == "offset": r = a + float(params[0])
        elif op == "scale_bias": r = a * float(params[0]) + float(params[1])
        elif op == "clamp": r = min(max(a, float(params[0])), float(params[1]))
        elif op == "sign": r = float(np.sign(a))
        else:
            return None
        r = float(r)
        return r if math.isfinite(r) else None
    except Exception:
        return None


def algebraic_simplify(module: Module, intern: Optional[bool] = None) -> Tuple[Module, Dict[str, Any]]:
    t0 = time.perf_counter()
    m = _make_base_module(module, ":alg", intern=(module.intern if intern is None else intern))
    _re_add_data(m, module)
    mapping: Dict[int, int] = {}
    rules: Dict[str, int] = {}
    def bump(r): rules[r] = rules.get(r, 0) + 1

    for old in module.nodes:
        op = old.op; args = tuple(mapping[a] for a in old.args); params = old.params; meta = old.meta
        # constant folding
        if len(args) == 1:
            cv = _const_value(m, args[0])
            if cv is not None and op in ("neg", "abs", "sqrt", "exp", "tanh", "sign", "offset", "scale_bias", "clamp"):
                r = _fold_scalar(op, float(cv), None, params)
                if r is not None:
                    nid = m.add("const", (), (r,)); mapping[old.id] = nid; bump("const_fold_unary"); continue
            if op == "residual" and cv is not None:
                r = _fold_scalar(op, float(cv), None, params)
                # residual needs two args so skip
        if len(args) == 2:
            ca = _const_value(m, args[0]); cb = _const_value(m, args[1])
            if ca is not None and cb is not None and op in ("add", "sub", "mul", "div", "min", "max",
                                                             "union", "intersect", "subtract",
                                                             "smooth_union", "smooth_intersect",
                                                             "smooth_subtract", "residual"):
                r = _fold_scalar(op, float(ca), float(cb), params)
                if r is not None:
                    nid = m.add("const", (), (r,)); mapping[old.id] = nid; bump("const_fold_binary"); continue
        # identities for scalar ops
        if op == "add" and len(args) == 2:
            ca, cb = _const_value(m, args[0]), _const_value(m, args[1])
            if ca is not None and abs(float(ca)) < 1e-15:
                mapping[old.id] = args[1]; bump("add_zero_left"); continue
            if cb is not None and abs(float(cb)) < 1e-15:
                mapping[old.id] = args[0]; bump("add_zero_right"); continue
        if op == "sub" and len(args) == 2:
            cb = _const_value(m, args[1])
            if cb is not None and abs(float(cb)) < 1e-15:
                mapping[old.id] = args[0]; bump("sub_zero_right"); continue
            if args[0] == args[1]:
                mapping[old.id] = m.add("const", (), (0.0,)); bump("sub_self_zero"); continue
        if op == "mul" and len(args) == 2:
            ca, cb = _const_value(m, args[0]), _const_value(m, args[1])
            if ca is not None and abs(float(ca) - 1.0) < 1e-15:
                mapping[old.id] = args[1]; bump("mul_one_left"); continue
            if cb is not None and abs(float(cb) - 1.0) < 1e-15:
                mapping[old.id] = args[0]; bump("mul_one_right"); continue
            if (ca is not None and abs(float(ca)) < 1e-15) or (cb is not None and abs(float(cb)) < 1e-15):
                mapping[old.id] = m.add("const", (), (0.0,)); bump("mul_zero"); continue
        if op == "div" and len(args) == 2:
            cb = _const_value(m, args[1])
            if cb is not None and abs(float(cb) - 1.0) < 1e-15:
                mapping[old.id] = args[0]; bump("div_one_right"); continue
        if op in ("min", "max", "union", "intersect") and len(args) == 2 and args[0] == args[1]:
            mapping[old.id] = args[0]; bump(f"{op}_idempotent"); continue
        if op == "neg" and m.nodes[args[0]].op == "neg":
            mapping[old.id] = m.nodes[args[0]].args[0]; bump("double_neg"); continue
        if op == "offset" and abs(float(params[0])) < 1e-15:
            mapping[old.id] = args[0]; bump("offset_zero"); continue
        if op == "scale_bias" and abs(float(params[0]) - 1.0) < 1e-15 and abs(float(params[1])) < 1e-15:
            mapping[old.id] = args[0]; bump("scale_bias_identity"); continue
        if op == "residual" and len(args) == 2:
            cb = _const_value(m, args[1])
            if cb is not None and abs(float(cb)) < 1e-15:
                mapping[old.id] = args[0]; bump("residual_zero_delta"); continue
        if op == "poly":
            terms = params[0]
            if len(terms) == 0:
                mapping[old.id] = m.add("const", (), (0.0,)); bump("empty_poly_to_const"); continue
            if len(terms) == 1 and terms[0][0] == 0 and terms[0][1] == 0 and terms[0][2] == 0:
                mapping[old.id] = m.add("const", (), (float(terms[0][3]),)); bump("constant_poly_to_const"); continue
        if op == "translate" and all(abs(float(v)) < 1e-15 for v in params):
            mapping[old.id] = args[0]; bump("translate_zero"); continue
        if op == "rotate" and all(abs(float(a) - b) < 1e-12 for a, b in zip(params, (0, 0, 0, 1))):
            mapping[old.id] = args[0]; bump("rotate_identity"); continue
        if op == "scale_point" and all(abs(float(a) - 1.0) < 1e-12 for a in params):
            mapping[old.id] = args[0]; bump("scale_identity"); continue
        # generic add preserving old meta if empirical
        nid = m.add(op, args, params)
        if meta.get("error_class") in ("empirical", "unknown") or op in DATA_OPS:
            for k in META_KEEP_KEYS:
                if k in meta: m.nodes[nid].meta[k] = _canon_meta_val(meta[k])
        mapping[old.id] = nid
    for name, rid in module.roots.items():
        m.set_root(name, mapping[rid])
    for name, old_id in module.roots.items():
        nd = m.nodes[m.roots[name]]
        oldm = module.nodes[old_id].meta
        for k in META_KEEP_KEYS:
            if k in oldm: nd.meta[k] = _canon_meta_val(oldm[k])
    return m, {"rules": rules, "total_rewrites": int(sum(rules.values())),
               "nodes_before": len(module.nodes), "nodes_after": len(m.nodes),
               "sec": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# CSE + DCE
# ---------------------------------------------------------------------------
def cse_dce(module: Module, cse: bool = True, dce: bool = True) -> Tuple[Module, Dict[str, Any]]:
    t0 = time.perf_counter()
    m = _make_base_module(module, ":cse", intern=bool(cse))
    # determine reachable if dce
    reach = module.reachable() if dce else set(range(len(module.nodes)))
    used_data = {module.nodes[i].params[0] for i in reach
                 if module.nodes[i].op in DATA_OPS}
    # copy only used data blocks? for deterministic cache keep used only; if not dce all used from reach
    for did in sorted(used_data):
        db = module.data[did]
        m.add_data({k: np.ascontiguousarray(v.copy()) for k, v in db.arrays.items()}, db.meta)
    mapping: Dict[int, int] = {}
    merged = 0
    for i, old in enumerate(module.nodes):
        if i not in reach:
            continue
        args = tuple(mapping[a] for a in old.args)
        nid = m.add(old.op, args, old.params)
        if nid < len(m.nodes) - 1 or (nid != len(m.nodes) - 1 and False):
            pass
        # count merges: if cse and mapped node reused an already-created node
        if cse:
            # compare against abnormal? m.add returned existing if key interned; track unique created
            pass
        if old.meta.get("error_class") in ("empirical", "unknown") or old.op in DATA_OPS:
            for k in META_KEEP_KEYS:
                if k in old.meta: m.nodes[nid].meta[k] = _canon_meta_val(old.meta[k])
        mapping[i] = nid
    for name, rid in module.roots.items():
        if rid in mapping:
            m.set_root(name, mapping[rid])
    for name, old_id in module.roots.items():
        if old_id in mapping:
            nd = m.nodes[m.roots[name]]
            oldm = module.nodes[old_id].meta
            for k in META_KEEP_KEYS:
                if k in oldm: nd.meta[k] = _canon_meta_val(oldm[k])
    nodes_created = len(m.nodes)
    nodes_before = len(module.nodes)
    # unique reachable node count in new
    merged = max(0, len(reach) - len(m.reachable()))
    return m, {"cse": bool(cse), "dce": bool(dce),
               "nodes_before": nodes_before, "nodes_after": len(m.nodes),
               "merged_duplicates": merged,
               "dead_nodes_removed": max(0, nodes_before - len(reach)) if dce else 0,
               "data_blocks_before": len(module.data), "data_blocks_after": len(m.data),
               "sec": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# Structural factoring / operation fusion
# ---------------------------------------------------------------------------
def _extract_translation_offset(m: Module, nid: int) -> Optional[Tuple[int, Tuple[float, float, float]]]:
    """If coord nid is a translation (possibly inside one rotate) of a base
    coordinate, return (base_coord_id, offset). Handles our frontend pattern
    rotate(translate(coord,c),q) or translate(coord,c)."""
    nd = m.nodes[nid]
    if nd.op == "translate":
        child = nd.args[0]
        ch = m.nodes[child]
        if ch.op == "coord":
            return child, tuple(float(v) for v in nd.params)
        if ch.op == "rotate":
            # translate(rotate(coord,q),c) is only translation-equivalent if q identity; reject otherwise
            return None
    if nd.op == "rotate":
        inner = m.nodes[nd.args[0]]
        if inner.op == "translate":
            base = inner.args[0]
            if m.nodes[base].op == "coord":
                # base coord is rotate(coord,q); repeat_union evaluates base(p-offset) = (p-offset)@R
                # need construct base id with coord instead of translate(coord)
                base_rot = m.add("rotate", (base,), nd.params)
                return base_rot, tuple(float(v) for v in inner.params)
        if m.nodes[nd.args[0]].op == "coord":
            return nid, (0.0, 0.0, 0.0)
    if nd.op == "coord":
        return nid, (0.0, 0.0, 0.0)
    return None


def structural_factoring(module: Module) -> Tuple[Module, Dict[str, Any]]:
    """Factor translated copies of identical primitives inside hard union trees
    into repeat_union nodes; also fuse trivial coordinate-transform chains."""
    t0 = time.perf_counter()
    m = _make_base_module(module, ":factor", intern=True)
    _re_add_data(m, module)
    stats = {"repeat_union_groups": 0, "operands_factored": 0, "symmetry_groups": 0,
             "nodes_created_base": 0, "rule_counts": {}}
    memo: Dict[int, int] = {}

    def add_preserve(old_meta, op, args, params):
        nid = m.add(op, tuple(args), tuple(params))
        if old_meta is not None and (old_meta.get("error_class") in ("empirical", "unknown") or op in DATA_OPS):
            for k in META_KEEP_KEYS:
                if k in old_meta:
                    m.nodes[nid].meta[k] = _canon_meta_val(old_meta[k])
        return nid

    def make_base_prim(first_new_id: int, base_coord: int) -> int:
        nd = m.nodes[first_new_id]
        bp = add_preserve(nd.meta, nd.op, (base_coord,), nd.params)
        stats["nodes_created_base"] += 1
        return bp

    def transform(old_id: int) -> int:
        if old_id in memo:
            return memo[old_id]
        old = module.nodes[old_id]
        op = old.op
        if op == "union":
            # flatten original hard union subtree once
            flat_old: List[int] = []
            def collect_old(nid: int):
                nd = module.nodes[nid]
                if nd.op == "union":
                    collect_old(nd.args[0]); collect_old(nd.args[1])
                else:
                    flat_old.append(nid)
            collect_old(old_id)
            flat_new = [transform(o) for o in flat_old]
            groups: Dict[str, List[Tuple[int, int, int, Tuple[float, float, float]]]] = {}
            for pos, nid in enumerate(flat_new):
                nd = m.nodes[nid]
                if nd.op not in PRIMITIVES:
                    continue
                info = _extract_translation_offset(m, nd.args[0])
                if info is None:
                    continue
                base_coord, off = info
                bkey = json.dumps([nd.op, nd.params, m.nodes[base_coord].op,
                                   m.nodes[base_coord].params], sort_keys=True)
                groups.setdefault(bkey, []).append((pos, nid, base_coord, off))
            new_by_pos: Dict[int, int] = {}
            removed: Set[int] = set()
            for bkey, items in sorted(groups.items()):
                if len(items) < 2:
                    continue
                offsets = sorted(set(it[3] for it in items))
                if len(offsets) < 2:
                    continue
                base_coord = items[0][2]
                base_prim = make_base_prim(items[0][1], base_coord)
                ru = add_preserve(m.nodes[items[0][1]].meta, "repeat_union", (base_prim,), (tuple(offsets),))
                new_by_pos[items[0][0]] = ru
                for it in items[1:]:
                    removed.add(it[0])
                stats["repeat_union_groups"] += 1
                stats["operands_factored"] += len(items)
            final_ops = [new_by_pos.get(pos, nid) for pos, nid in enumerate(flat_new) if pos not in removed]
            cur = final_ops[0]
            for b in final_ops[1:]:
                cur = m.add("union", (cur, b), ())
            # root metadata restored from old union if empirical
            if old.meta.get("error_class") in ("empirical", "unknown"):
                for k in META_KEEP_KEYS:
                    if k in old.meta: m.nodes[cur].meta[k] = _canon_meta_val(old.meta[k])
            memo[old_id] = cur
            return cur
        args = tuple(transform(a) for a in old.args)
        nid = add_preserve(old.meta, op, args, old.params)
        memo[old_id] = nid
        return nid

    for name, rid in module.roots.items():
        m.set_root(name, transform(rid))
    # Preserve only originally dead nodes (not intermediate union nodes consumed by flattening).
    orig_reach = module.reachable()
    for old in module.nodes:
        if old.id not in memo and old.id not in orig_reach:
            args = tuple(transform(a) for a in old.args)
            memo[old.id] = add_preserve(old.meta, old.op, args, old.params)
    for name, rid in module.roots.items():
        nd = m.nodes[m.roots[name]]; oldm = module.nodes[rid].meta
        for k in META_KEEP_KEYS:
            if k in oldm: nd.meta[k] = _canon_meta_val(oldm[k])
    stats.update(nodes_before=len(module.nodes), nodes_after=len(m.nodes),
                 reachable_before=len(module.reachable()), reachable_after=len(m.reachable()),
                 rule_counts={"repeat_union": stats["repeat_union_groups"]},
                 sec=time.perf_counter() - t0)
    return m, stats


# ---------------------------------------------------------------------------
# Precision optimization (quantization under error budget)
# ---------------------------------------------------------------------------
def _quant_coeffs_bits(coeff: np.ndarray, bits: int):
    c = np.asarray(coeff, dtype=np.float64)
    if bits >= 32:
        dec = c.astype(np.float32).astype(np.float64)
        return dec, 0.0, float(np.max(np.abs(dec - c))) if c.size else 0.0, float(np.sum(np.abs(dec - c)))
    maxabs = float(np.max(np.abs(c))) if c.size else 0.0
    if maxabs <= 0:
        return c.copy(), 0.0, 0.0, 0.0
    q = 32767.0 if bits == 16 else 127.0
    step = maxabs / q
    dec = np.round(c / step) * step
    return dec, float(step), float(np.max(np.abs(dec - c))), float(np.sum(np.abs(dec - c)))


def _data_payload_bytes(op: str, arrays: Dict[str, np.ndarray], bits: Optional[int] = None) -> float:
    if op == "region_field":
        if bits is not None:
            n = len(arrays["center"])
            return float(n * 10 * bits / 8.0 + n * 16)  # coeffs + compact node record
        b = arrays.get("bits")
        if b is None:
            return float(sum(v.nbytes for v in arrays.values()))
        n = len(arrays["center"])
        return float(sum(10 * int(bits_i) / 8.0 for bits_i in b) + n * 16)
    if op == "grid_sampled":
        g = arrays["grid"]
        prec = bits if bits is not None else 32
        return float(g.size * prec / 8.0)
    if op == "wavelet_field":
        c = arrays["coeffs"]
        return float(c.size * (bits or 16) / 8.0 + arrays["indices"].size * 4)
    if op == "symbol_field":
        d = arrays["dictionary"]
        b = arrays["block_ids"]
        return float(d.size * (bits or 16) / 8.0 + b.size * 1)
    if op == "rbf_field":
        c = arrays["centers"]; w = arrays["weights"]
        return float(c.size * 4 + w.size * (bits or 32) / 8.0)
    if op == "tensor_field":
        c = arrays["cores"]
        return float(c.size * (bits or 32) / 8.0)
    return float(sum(v.nbytes for v in arrays.values()))


def _source_payload_bytes(op: str, arrays: Dict[str, np.ndarray], meta: Dict[str, Any]) -> float:
    """Logical source payload bytes before quantization, using declared source precision."""
    prec = str(meta.get("precision", "fp32"))
    if op == "grid_sampled":
        bits = int(meta.get("bits", 32))
        return float(arrays["grid"].size * bits / 8.0)
    if op == "wavelet_field":
        if prec == "int8":
            bits = 8
        elif prec in ("fp16", "int16"):
            bits = 16
        else:
            bits = 32
        return float(arrays["coeffs"].size * bits / 8.0 + arrays["indices"].size * 4)
    if op == "symbol_field":
        bits = 8 if prec == "int8" else 16 if prec in ("fp16", "int16") else 32
        return float(arrays["dictionary"].size * bits / 8.0 + arrays["block_ids"].size)
    if op == "rbf_field":
        bits = 16 if prec in ("fp16", "int16") else 32
        return float(arrays["centers"].size * 32 / 8.0 + arrays["weights"].size * bits / 8.0)
    if op == "tensor_field":
        bits = 64 if prec in ("fp64", "float64") else 32 if prec == "fp32" else 16 if prec == "fp16" else 8
        return float(arrays["cores"].size * bits / 8.0)
    if op == "region_field":
        return _data_payload_bytes(op, arrays, None)
    return float(sum(v.nbytes for v in arrays.values()))


def precision_optimize(module: Module, quant_budget: float = 0.004,
                       allowed_bits: Sequence[int] = (8, 16, 32)) -> Tuple[Module, Dict[str, Any]]:
    """Choose per-data-block precision from allowed bits under a declared error budget.

    Every transformed block records its measured quantization error in metadata;
    blocks with no candidate meeting the budget fall back to the highest allowed
    precision and the measured error is retained honestly in the stats.
    """
    t0 = time.perf_counter()
    m = _make_base_module(module, ":prec", intern=module.intern)
    mapping: Dict[int, int] = {}
    did_map: Dict[str, str] = {}
    stats = {"nodes_before": len(module.nodes), "data_blocks": 0,
             "bits_histogram": {}, "bytes_before": 0.0, "bytes_after": 0.0,
             "quant_bound_max": 0.0, "fallbacks": []}
    allowed = sorted(int(b) for b in allowed_bits)

    def pick_bits(candidates, original_bits: int):
        # candidates sorted bits ascending; caller supplies quantized arrays and error
        for b, arr, qb in candidates:
            if b in allowed and qb <= quant_budget + 1e-12:
                return b, arr, qb
        # fallback: highest allowed precision that is <= original or highest allowed
        fallback = max(b for b in allowed)
        for b, arr, qb in candidates:
            if b == fallback:
                return b, arr, qb
        # if fallback not in candidates, construct it from caller via last resort (caller ensures)
        raise RuntimeError("precision candidate set missing fallback")

    def transform_data(old_did: str, op: str) -> str:
        if old_did in did_map:
            return did_map[old_did]
        db = module.data[old_did]
        arrays = {k: np.ascontiguousarray(v.copy()) for k, v in db.arrays.items()}
        meta = copy.deepcopy(db.meta)
        old_data_err = float(meta.get("error_bound", 0.0))
        old_data_qb = float(meta.get("quant_bound", 0.0))
        base_err_data = max(0.0, old_data_err - old_data_qb)
        before = _source_payload_bytes(op, arrays, meta)
        bits_hist: Dict[int, int] = {}
        if op == "region_field":
            ref = arrays.get("coeff_ref", arrays["coeff"])
            n = len(arrays["center"])
            new_coeff = np.zeros_like(ref)
            new_step = np.zeros(n); new_bits = np.zeros(n, dtype=np.int32)
            max_qb = 0.0
            for i in range(n):
                cands = []
                for b in allowed:
                    dec, st, me, qb = _quant_coeffs_bits(ref[i], b)
                    cands.append((b, dec, qb, st))
                # choose smallest bit meeting per-node quant budget; else max allowed
                chosen = None
                for b, dec, qb, st in sorted(cands):
                    if qb <= quant_budget + 1e-12:
                        chosen = (b, dec, qb, st); break
                if chosen is None:
                    chosen = max(cands, key=lambda t: t[0])
                b, dec, qb, st = chosen
                new_coeff[i] = dec; new_bits[i] = b; new_step[i] = st
                bits_hist[b] = bits_hist.get(b, 0) + 1
                max_qb = max(max_qb, qb)
            arrays["coeff"] = new_coeff; arrays["bits"] = new_bits; arrays["step"] = new_step
            meta["quant_bound"] = float(max_qb)
            precs = sorted(set(int(b) for b in new_bits))
            meta["precision"] = "mixed" if len(precs) > 1 else ("fp32" if precs == [32] else f"int{precs[0]}")
            meta["bits_histogram"] = {str(k): v for k, v in sorted(bits_hist.items())}
            after = _data_payload_bytes(op, arrays, None)
        elif op == "grid_sampled":
            g = arrays["grid"]
            cands = []
            for b in allowed:
                if b == 8:
                    maxabs = float(np.max(np.abs(g))); step = maxabs / 127.0 if maxabs > 0 else 1.0
                    cand = np.round(g / step) * step
                elif b == 16:
                    cand = g.astype(np.float16).astype(np.float64)
                elif b == 32:
                    cand = g.astype(np.float32).astype(np.float64)
                else:
                    continue
                qb = float(np.max(np.abs(cand - g))) if g.size else 0.0
                cands.append((b, cand, qb))
            if not cands:
                cands = [(32, g.astype(np.float32).astype(np.float64), float(np.max(np.abs(g.astype(np.float32).astype(np.float64) - g))))]
            b, arr, qb = pick_bits(cands, int(meta.get("bits", 32)))
            arrays["grid"] = arr
            meta["precision"] = "fp32" if b == 32 else ("fp16" if b == 16 else "int8")
            meta["quant_bound"] = qb; meta["bits"] = b
            bits_hist[b] = 1
            after = _data_payload_bytes(op, arrays, b)
        elif op == "rbf_field":
            w = arrays["weights"]
            cands = []
            for b in allowed:
                if b == 16:
                    cand = w.astype(np.float16).astype(np.float64)
                elif b == 32:
                    cand = w.astype(np.float32).astype(np.float64)
                else:
                    continue
                qb = float(np.sum(np.abs(cand - w)))
                cands.append((b, cand, qb))
            if not cands:
                cands = [(32, w.astype(np.float32).astype(np.float64), float(np.sum(np.abs(w.astype(np.float32).astype(np.float64) - w))))]
            b, arr, qb = pick_bits(cands, 32)
            arrays["weights"] = arr
            meta["precision"] = "fp16" if b == 16 else "fp32"
            meta["quant_bound"] = qb; meta["bits"] = b
            bits_hist[b] = 1
            after = _data_payload_bytes(op, arrays, b)
        elif op == "wavelet_field":
            co = arrays["coeffs"].astype(np.float64)
            shape = meta.get("shape", [1, 1, 1]); nvox = int(np.prod(shape))
            base_err = max(0.0, float(meta.get("error_bound", 0.0)) - float(meta.get("quant_bound", 0.0)))
            cands = []
            for b in allowed:
                if b == 8:
                    maxabs = float(np.max(np.abs(co))) if co.size else 0.0
                    step = maxabs / 127.0 if maxabs > 0 else 1.0
                    cand = np.round(co / step) * step
                elif b == 16:
                    cand = co.astype(np.float16).astype(np.float64)
                elif b == 32:
                    cand = co.astype(np.float32).astype(np.float64)
                else:
                    continue
                bound = float(np.sum(np.abs(cand - co)) / math.sqrt(max(nvox, 1)))
                cands.append((b, cand, bound))
            if not cands:
                cand = co.astype(np.float32).astype(np.float64)
                cands = [(32, cand, float(np.sum(np.abs(cand - co)) / math.sqrt(max(nvox, 1))))]
            b, arr, bound = pick_bits(cands, 16)
            arrays["coeffs"] = arr
            meta["quant_bound"] = float(bound)
            meta["error_bound"] = float(base_err + bound)
            meta["precision"] = "fp32" if b == 32 else ("fp16" if b == 16 else "int8")
            meta["bits"] = b
            bits_hist[b] = 1
            after = _data_payload_bytes(op, arrays, b)
        elif op == "tensor_field":
            co = arrays["cores"].astype(np.float64)
            try:
                orig_grid = ue._tt_reconstruct({"cores": co}, meta)
            except Exception:
                orig_grid = None
            base_err = max(0.0, float(meta.get("error_bound", 0.0)) - float(meta.get("quant_bound", 0.0)))
            cands = []
            for b in allowed:
                if b == 8:
                    maxabs = float(np.max(np.abs(co))) if co.size else 0.0
                    step = maxabs / 127.0 if maxabs > 0 else 1.0
                    cand = np.round(co / step) * step
                elif b == 16:
                    cand = co.astype(np.float16).astype(np.float64)
                elif b == 32:
                    cand = co.astype(np.float32).astype(np.float64)
                else:
                    continue
                try:
                    gg = ue._tt_reconstruct({"cores": cand}, meta)
                    bound = float(np.max(np.abs(gg - orig_grid))) if orig_grid is not None else 1e9
                except Exception:
                    bound = 1e9
                cands.append((b, cand, bound))
            if not cands:
                cand = co.astype(np.float32).astype(np.float64)
                cands = [(32, cand, 0.0)]
            b, arr, bound = pick_bits(cands, 32)
            arrays["cores"] = arr
            meta["quant_bound"] = float(bound)
            meta["error_bound"] = float(base_err + bound)
            meta["precision"] = "fp32" if b == 32 else ("fp16" if b == 16 else "int8")
            meta["bits"] = b
            bits_hist[b] = 1
            after = _data_payload_bytes(op, arrays, b)
        elif op == "symbol_field":
            d = arrays["dictionary"]
            base_err = max(0.0, float(meta.get("error_bound", 0.0)) - float(meta.get("quant_bound", 0.0)))
            cands = []
            for b in allowed:
                if b == 8:
                    maxabs = float(np.max(np.abs(d))) if d.size else 0.0
                    step = maxabs / 127.0 if maxabs > 0 else 1.0
                    cand = np.round(d / step) * step
                elif b == 16:
                    cand = d.astype(np.float16).astype(np.float64)
                elif b == 32:
                    cand = d.astype(np.float32).astype(np.float64)
                else:
                    continue
                qbi = float(np.max(np.abs(cand - d))) if d.size else 0.0
                cands.append((b, cand, qbi))
            if not cands:
                cand = d.astype(np.float32).astype(np.float64)
                cands = [(32, cand, float(np.max(np.abs(cand - d))) if d.size else 0.0)]
            b, arr, qbi = pick_bits(cands, 16)
            arrays["dictionary"] = arr
            meta["precision"] = "fp16" if b == 16 else "int8" if b == 8 else "fp32"
            meta["quant_bound"] = qbi
            meta["error_bound"] = float(base_err + qbi)
            meta["bits"] = b
            bits_hist[b] = 1
            after = _data_payload_bytes(op, arrays, b)
        else:
            after = _data_payload_bytes(op, arrays, None)
        if op in DATA_OPS:
            new_qb = float(meta.get("quant_bound", 0.0))
            meta["error_bound"] = float(base_err_data + new_qb)
            meta["base_error_bound"] = float(base_err_data)
            meta["quant_bound"] = new_qb
        for b, cnt in bits_hist.items():
            stats["bits_histogram"][str(b)] = stats["bits_histogram"].get(str(b), 0) + cnt
        if op in ("grid_sampled", "rbf_field", "wavelet_field", "tensor_field", "symbol_field"):
            chosen_bits = next(iter(bits_hist))
            if chosen_bits == max(allowed) and quant_budget >= 0:
                # record honest fallback when measured qb exceeds requested budget
                qb_meas = float(meta.get("quant_bound", 0.0))
                if qb_meas > quant_budget + 1e-12:
                    stats["fallbacks"].append({"op": op, "bits": chosen_bits, "quant_bound": qb_meas})
        stats["data_blocks"] += 1
        stats["bytes_before"] += before; stats["bytes_after"] += after
        stats["quant_bound_max"] = max(stats["quant_bound_max"], float(meta.get("quant_bound", 0.0)))
        new_id = m.add_data(arrays, meta)
        did_map[old_did] = new_id
        return new_id

    for old in module.nodes:
        if old.op in DATA_OPS:
            ndid = transform_data(old.params[0], old.op)
            params = (ndid,) + tuple(old.params[1:])
            nid = m.add(old.op, tuple(mapping[a] for a in old.args), params)
            if old.meta.get("error_class") in ("empirical", "unknown"):
                for k in META_KEEP_KEYS:
                    if k in old.meta: m.nodes[nid].meta[k] = _canon_meta_val(old.meta[k])
        else:
            nid = m.add(old.op, tuple(mapping[a] for a in old.args), old.params)
            if old.meta.get("error_class") in ("empirical", "unknown"):
                for k in META_KEEP_KEYS:
                    if k in old.meta: m.nodes[nid].meta[k] = _canon_meta_val(old.meta[k])
        mapping[old.id] = nid
    for name, rid in module.roots.items():
        m.set_root(name, mapping[rid])
    for name, old_id in module.roots.items():
        nd = m.nodes[m.roots[name]]; oldm = module.nodes[old_id].meta
        for k in META_KEEP_KEYS:
            if k in oldm: nd.meta[k] = _canon_meta_val(oldm[k])
        old_root_err = float(oldm.get("error_bound", 0.0))
        root_op = module.nodes[old_id].op
        if root_op in DATA_OPS and module.nodes[old_id].params:
            old_did = module.nodes[old_id].params[0]
            new_did = nd.params[0]
            old_dm = module.data[old_did].meta; new_dm = m.data[new_did].meta
            delta = max(0.0, float(new_dm.get("error_bound", 0.0)) - float(old_dm.get("error_bound", 0.0)))
            nd.meta["error_bound"] = float(max(0.0, old_root_err - float(old_dm.get("error_bound", 0.0))) + float(new_dm.get("error_bound", 0.0)))
            nd.meta["precision"] = new_dm.get("precision", "mixed")
        else:
            delta = 0.0
            for old_did, old_db in module.data.items():
                # map data either unchanged or transformed
                new_did = did_map.get(old_did)
                if new_did is None: continue
                old_e = float(old_db.meta.get("error_bound", 0.0))
                new_e = float(m.data[new_did].meta.get("error_bound", 0.0))
                delta = max(delta, new_e - old_e, 0.0)
            nd.meta["error_bound"] = float(old_root_err + delta)
            nd.meta["precision"] = "mixed_precision"
        nd.meta["quant_bound"] = max(float(nd.meta.get("quant_bound", 0.0)),
                                     float(oldm.get("quant_bound", 0.0)) + 0.0) if False else float(oldm.get("quant_bound", 0.0))
    stats["nodes_after"] = len(m.nodes); stats["sec"] = time.perf_counter() - t0
    return m, stats


# ---------------------------------------------------------------------------
# Error-budget-aware region collapsing
# ---------------------------------------------------------------------------
def trim_region_tree(module: Module, budget: float) -> Tuple[Module, Dict[str, Any]]:
    """Collapse octree subtrees whose parent model training error <= budget."""
    t0 = time.perf_counter()
    m = _make_base_module(module, ":budget", intern=module.intern)
    did_map: Dict[str, str] = {}
    mapping: Dict[int, int] = {}
    stats = {"nodes_removed": 0, "leaves_before": 0, "leaves_after": 0,
             "nodes_before": len(module.nodes), "bytes_before": 0.0, "bytes_after": 0.0}
    def transform(old_did: str) -> str:
        if old_did in did_map:
            return did_map[old_did]
        db = module.data[old_did]
        A = {k: np.asarray(v).copy() for k, v in db.arrays.items()}
        meta = copy.deepcopy(db.meta)
        before = _data_payload_bytes("region_field", A, None)
        n = len(A["center"])
        children = A["children"]
        parents = A["parent"]
        depths = A["depth"]
        errs = A.get("node_error")
        if errs is None:
            errs = np.zeros(n)
        leaves_before = int(np.sum(np.all(children < 0, axis=1)))
        keep: Set[int] = set()
        leaves_after = 0
        active_errs: List[float] = []
        def visit(idx: int):
            nonlocal leaves_after
            has_child = np.any(children[idx] >= 0)
            if has_child and float(errs[idx]) <= budget:
                keep.add(idx); leaves_after += 1; active_errs.append(float(errs[idx]))
                return
            if not has_child:
                keep.add(idx); leaves_after += 1; active_errs.append(float(errs[idx]))
                return
            keep.add(idx)
            for code in range(8):
                ci = int(children[idx, code])
                if ci >= 0:
                    visit(ci)
        if n:
            visit(0)
        # remap kept nodes preserving topological original order
        old_kept = sorted(keep)
        remap = {old: new for new, old in enumerate(old_kept)}
        newA = {}
        for k, v in A.items():
            if k in ("center", "half", "parent", "children", "depth", "basis", "coeff",
                     "coeff_ref", "step", "bits", "node_error"):
                if k == "parent":
                    arr = np.array([remap[int(v[o])] if int(v[o]) in remap else -1 for o in old_kept], dtype=np.int32)
                elif k == "children":
                    arr = np.zeros((len(old_kept), 8), dtype=np.int32)
                    for ni, o in enumerate(old_kept):
                        for c in range(8):
                            ci = int(v[o, c])
                            arr[ni, c] = remap[ci] if ci in remap else -1
                else:
                    arr = np.asarray(v)[old_kept].copy()
                newA[k] = arr
            else:
                # extra arrays if shape matches nodes, subset; else copy
                vv = np.asarray(v)
                if vv.ndim >= 1 and vv.shape[0] == n:
                    newA[k] = vv[old_kept].copy()
                else:
                    newA[k] = vv.copy()
        meta["leaf_count"] = leaves_after
        meta["node_count"] = len(old_kept)
        meta["max_depth"] = int(np.max(newA["depth"])) if len(old_kept) else 0
        meta["lods"] = int(meta["max_depth"] + 1)
        meta["error_bound"] = float(max(active_errs) + float(meta.get("quant_bound", 0.0))) if active_errs else 0.0
        meta["budget_trim"] = float(budget)
        after = _data_payload_bytes("region_field", newA, None)
        stats["nodes_removed"] += n - len(old_kept)
        stats["leaves_before"] += leaves_before
        stats["leaves_after"] += leaves_after
        stats["bytes_before"] += before; stats["bytes_after"] += after
        new_id = m.add_data(newA, meta); did_map[old_did] = new_id
        return new_id
    for old in module.nodes:
        if old.op == "region_field":
            nd = transform(old.params[0])
            nid = m.add(old.op, tuple(mapping[a] for a in old.args), (nd,))
        else:
            nid = m.add(old.op, tuple(mapping[a] for a in old.args), old.params)
        if old.meta.get("error_class") in ("empirical", "unknown"):
            for k in META_KEEP_KEYS:
                if k in old.meta: m.nodes[nid].meta[k] = _canon_meta_val(old.meta[k])
        mapping[old.id] = nid
    for name, rid in module.roots.items():
        m.set_root(name, mapping[rid])
        old_id = rid; new_id = m.roots[name]
        oldm = module.nodes[old_id].meta; nd = m.nodes[new_id]
        if module.nodes[old_id].op == "region_field" and new_id is not None and m.nodes[new_id].params:
            ndid = m.nodes[new_id].params[0]
            dm = m.data[ndid].meta
            nd.meta["error_bound"] = float(dm.get("error_bound", oldm.get("error_bound", 0.0)))
            nd.meta["lods"] = int(dm.get("lods", nd.meta.get("lods", 1)))
            nd.meta["precision"] = dm.get("precision", nd.meta.get("precision", "fp32"))
    stats["nodes_after"] = len(m.nodes); stats["sec"] = time.perf_counter() - t0
    return m, stats


# ---------------------------------------------------------------------------
# Bounded e-graph equality saturation (compact prototype)
# ---------------------------------------------------------------------------
@dataclass
class _EGNode:
    op: str
    args: Tuple[int, ...]
    params: Tuple[Any, ...]


class _EGraph:
    def __init__(self, module: Module, max_enodes: int = 12000, max_classes: int = 6000):
        self.module = module
        self.parent: List[int] = []
        self.nodes: List[Dict[_EGNode, str]] = []  # eclass -> nodes (ENode hashable? use key)
        self.enode_index: Dict[Tuple, _EGNode] = {}
        self.class_nodes: List[List[_EGNode]] = []
        self.hashcons: Dict[Tuple, int] = {}
        self.max_enodes = max_enodes
        self.max_classes = max_classes
        self.budget_hit = False
        self.enode_count = 0
        self.rules_applied: Dict[str, int] = {}
        self._init_from_module()

    def _key(self, op, args, params, kinds):
        return (op, tuple(self.find(a) for a in args), json.dumps(params, sort_keys=True, separators=(",", ":")))

    def _init_from_module(self):
        mp = {}
        for nd in self.module.nodes:
            # canonicalize args classes
            args = tuple(mp[a] for a in nd.args)
            cid = self.add(nd.op, args, nd.params)
            mp[nd.id] = cid
        self.roots = {k: self.find(mp[v]) for k, v in self.module.roots.items()}

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def add(self, op: str, args: Tuple[int, ...], params: Tuple[Any, ...]) -> int:
        args = tuple(self.find(a) for a in args)
        pkey = json.dumps(params, sort_keys=True, separators=(",", ":"))
        key = (op, args, pkey)
        # congruence key uses find(args) already
        if key in self.hashcons:
            c = self.hashcons[key]
            return self.find(c)
        if self.enode_count >= self.max_enodes or len(self.class_nodes) >= self.max_classes:
            self.budget_hit = True
            # return a fresh non-interned? create class anyway but stop rules; here allow overflow fallback
        cid = len(self.parent)
        self.parent.append(cid)
        self.class_nodes.append([_EGNode(op, args, params)])
        self.enode_count += 1
        self.hashcons[key] = cid
        return cid

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        # deterministic union by smaller id root
        if rb < ra:
            ra, rb = rb, ra
        self.parent[rb] = ra
        # move nodes
        self.class_nodes[ra].extend(self.class_nodes[rb])
        self.class_nodes[rb] = []
        # invalidate hashcons entries involving rb: rebuild canonical map lazily in rebuild
        return True

    def rebuild(self) -> bool:
        changed = False
        new_hc: Dict[Tuple, int] = {}
        for cid in range(len(self.parent)):
            if self.find(cid) != cid:
                continue
            new_list = []
            for nd in self.class_nodes[cid]:
                args = tuple(self.find(a) for a in nd.args)
                nd2 = _EGNode(nd.op, args, nd.params)
                pkey = json.dumps(nd2.params, sort_keys=True, separators=(",", ":"))
                key = (nd2.op, args, pkey)
                if key in new_hc and self.find(new_hc[key]) != cid:
                    self.union(cid, new_hc[key]); changed = True
                    break
                new_hc[key] = cid
                new_list.append(nd2)
            else:
                self.class_nodes[cid] = new_list
                continue
            # if union happened, ensure list merged (loop restart outer later)
            changed = True
        # normalize hashcons after merges
        self.hashcons = {}
        for cid in range(len(self.parent)):
            if self.find(cid) != cid:
                continue
            # dedupe nodes
            seen = set(); clean = []
            for nd in self.class_nodes[cid]:
                args = tuple(self.find(a) for a in nd.args)
                nd2 = _EGNode(nd.op, args, nd.params)
                pkey = json.dumps(nd2.params, sort_keys=True, separators=(",", ":"))
                key = (nd2.op, args, pkey)
                if key not in seen:
                    seen.add(key); clean.append(nd2); self.hashcons[key] = cid
            self.class_nodes[cid] = clean
        return changed

    def _mk_key(self, op, params):
        return json.dumps([op, params], sort_keys=True, separators=(",", ":"))

    def apply_rules(self) -> int:
        applied = 0
        # snapshot class ids
        classes = [c for c in range(len(self.parent)) if self.find(c) == c and self.class_nodes[c]]
        for c in list(classes):
            c = self.find(c)
            for nd in list(self.class_nodes[c]):
                op = nd.op; args = nd.args; params = nd.params
                def add_rew(op2, args2, params2, rule):
                    nonlocal applied
                    # guard budget before/after; allow small overflow check
                    if self.enode_count >= self.max_enodes:
                        self.budget_hit = True
                        return None
                    nid = self.add(op2, args2, params2)
                    self.rules_applied[rule] = self.rules_applied.get(rule, 0) + 1
                    applied += 1
                    return nid
                # commutativity
                if op in COMMUTATIVE and len(args) == 2 and args[0] != args[1]:
                    nid = add_rew(op, (args[1], args[0]), params, "commutative")
                    if nid is not None: self.union(c, nid)
                # identities using constant classes
                if op in ("add", "sub", "mul", "div", "union", "intersect", "min", "max", "residual") and len(args) == 2:
                    a, b = args
                    for side, arg in ((0, a), (1, b)):
                        # find constant value class
                        cv = None
                        for nd2 in self.class_nodes[self.find(arg)]:
                            if nd2.op in ("const", "vconst"):
                                cv = nd2.params; break
                        if cv is None: continue
                        if op == "add" and side == 0 or op == "add" and side == 1:
                            nid = add_rew("add", (b if side == 0 else a,), params, "add_zero") if False else None
                        # we need simply union c with the non-zero operand
                        other = b if side == 0 else a
                        val = cv[0] if isinstance(cv, (tuple, list)) else cv
                        if op in ("add", "sub", "offset") and abs(float(val)) < 1e-15:
                            if op == "offset" or op == "add" or (op == "sub" and side == 1):
                                self.rules_applied[op + "_zero"] = self.rules_applied.get(op + "_zero", 0) + 1
                                self.union(c, other); applied += 1
                        if op == "mul":
                            if abs(float(val) - 1.0) < 1e-15:
                                self.rules_applied["mul_one"] = self.rules_applied.get("mul_one", 0) + 1
                                self.union(c, other); applied += 1
                            elif abs(float(val)) < 1e-15:
                                z = self.add("const", (), (0.0,))
                                self.rules_applied["mul_zero"] = self.rules_applied.get("mul_zero", 0) + 1
                                self.union(c, z); applied += 1
                        if op == "div" and side == 1 and abs(float(val) - 1.0) < 1e-15:
                            self.rules_applied["div_one"] = self.rules_applied.get("div_one", 0) + 1
                            self.union(c, other); applied += 1
                        if op == "residual" and side == 1 and abs(float(val)) < 1e-15:
                            self.rules_applied["residual_zero"] = self.rules_applied.get("residual_zero", 0) + 1
                            self.union(c, other); applied += 1
                if op in ("union", "intersect", "min", "max") and len(args) == 2 and args[0] == args[1]:
                    self.rules_applied[op + "_idem"] = self.rules_applied.get(op + "_idem", 0) + 1
                    self.union(c, args[0]); applied += 1
                if op == "neg" and len(args) == 1:
                    inner = self.find(args[0])
                    for nd2 in self.class_nodes[inner]:
                        if nd2.op == "neg":
                            self.rules_applied["double_neg"] = self.rules_applied.get("double_neg", 0) + 1
                            self.union(c, nd2.args[0]); applied += 1
                            break
                if op in ("translate", "rotate", "scale_point") and len(args) == 1:
                    inner = self.find(args[0])
                    for nd2 in self.class_nodes[inner]:
                        if nd2.op == op:
                            if op == "translate":
                                tot = tuple(float(a) + float(b) for a, b in zip(params, nd2.params))
                                nid = add_rew("translate", (nd2.args[0],), tot, "translate_compose")
                            elif op == "scale_point":
                                tot = tuple(float(a) * float(b) for a, b in zip(params, nd2.params))
                                nid = add_rew("scale_point", (nd2.args[0],), tot, "scale_compose")
                            else:
                                q = compose_rotations(nd2.params, params)
                                nid = add_rew("rotate", (nd2.args[0],), q, "rotate_compose")
                            if nid is not None: self.union(c, nid)
                            break
                if op == "fold_x" and len(args) == 1:
                    inner = self.find(args[0])
                    for nd2 in self.class_nodes[inner]:
                        if nd2.op == "fold_x":
                            self.rules_applied["fold_x_idem"] = self.rules_applied.get("fold_x_idem", 0) + 1
                            self.union(c, nd2.args[0]); applied += 1
                            break
                if op == "scale_bias" and len(args) == 1:
                    if abs(float(params[0]) - 1.0) < 1e-15 and abs(float(params[1])) < 1e-15:
                        self.rules_applied["scale_bias_identity"] = self.rules_applied.get("scale_bias_identity", 0) + 1
                        self.union(c, args[0]); applied += 1
                if op == "offset" and len(args) == 1 and abs(float(params[0])) < 1e-15:
                    self.union(c, args[0]); applied += 1
                # constant folding arithmetic with const classes
                if op in ("add", "sub", "mul", "div", "min", "max", "union", "intersect",
                          "smooth_union", "smooth_intersect", "smooth_subtract") and len(args) == 2:
                    va = self._const_of(args[0]); vb = self._const_of(args[1])
                    if va is not None and vb is not None:
                        r = _fold_scalar(op, float(va), float(vb), params)
                        if r is not None:
                            z = self.add("const", (), (r,))
                            self.union(c, z); applied += 1
        return applied

    def _const_of(self, cid: int):
        c = self.find(cid)
        for nd in self.class_nodes[c]:
            if nd.op == "const": return float(nd.params[0])
            if nd.op == "vconst": return tuple(float(v) for v in nd.params)
        return None

    def extract(self, root_ec: int) -> Tuple[Module, Dict[str, Any]]:
        # compute minimal cost per eclass using iterative relaxation; cost = number of nodes + op weights
        INF = 1e18
        cost = [dict() for _ in range(len(self.parent))]
        best_node: List[Optional[_EGNode]] = [None] * len(self.parent)
        op_cost = lambda op: 1.0 + (1.5 if op in ("exp", "tanh", "sqrt", "div", "warp_twist") else
                                    0.7 if op in DATA_OPS else 0.0)
        for cid in range(len(self.parent)):
            if self.find(cid) != cid:
                continue
            for nd in self.class_nodes[cid]:
                if not nd.args:
                    c = op_cost(nd.op)
                    if best_node[cid] is None or (c, nd.op, repr(nd.params)) < (cost[cid].get("base", INF), best_node[cid].op, repr(best_node[cid].params)):
                        best_node[cid] = nd; cost[cid]["base"] = c
        # iterative relaxation for arbitrary DAG; handles cycles conservatively
        for _ in range(64):
            changed = False
            for cid in range(len(self.parent)):
                if self.find(cid) != cid:
                    continue
                cur = best_node[cid]
                cur_cost = op_cost(cur.op) + sum(cost[self.find(a)].get("v", INF) for a in cur.args) if cur is not None and all(
                    self.find(a) == cid or cost[self.find(a)].get("v", INF) < INF / 2 for a in cur.args) else INF
                best_c = cur_cost; best = cur
                for nd in self.class_nodes[cid]:
                    if not nd.args:
                        c = op_cost(nd.op)
                    else:
                        vals = []
                        ok = True
                        for a in nd.args:
                            fa = self.find(a)
                            if fa == cid and "v" not in cost[fa]:
                                ok = False; break
                            v = cost[fa].get("v", cost[fa].get("base", INF))
                            if v >= INF / 2: ok = False; break
                            vals.append(v)
                        if not ok: continue
                        c = op_cost(nd.op) + sum(vals)
                    if c < best_c - 1e-12 or (abs(c - best_c) < 1e-12 and best is not None and
                                              (nd.op, repr(nd.params)) < (best.op, repr(best.params))):
                        best_c = c; best = nd
                if best is not None and best_c < cost[cid].get("v", INF) - 1e-12:
                    cost[cid]["v"] = best_c; best_node[cid] = best; changed = True
            if not changed: break
        # build module
        m = Module(source_family=self.module.source_family, name=self.module.name + ":egraph",
                   domain_min=self.module.domain_min, domain_max=self.module.domain_max, intern=True)
        for did, db in self.module.data.items():
            m.add_data({k: np.ascontiguousarray(v.copy()) for k, v in db.arrays.items()}, db.meta)
        cache: Dict[int, int] = {}
        building: Set[int] = set()
        def build(cid: int) -> int:
            cid = self.find(cid)
            if cid in cache:
                return cache[cid]
            if cid in building:
                raise RuntimeError("cycle during e-graph extraction")
            building.add(cid)
            nd = best_node[cid]
            if nd is None:
                # fallback pick first non-cyclic/leaf node
                cands = [x for x in self.class_nodes[cid] if not x.args]
                if not cands:
                    raise RuntimeError("unresolved eclass extraction")
                nd = cands[0]
            args = tuple(build(a) for a in nd.args)
            nid = m.add(nd.op, args, nd.params)
            cache[cid] = nid; building.remove(cid)
            return nid
        for name, rid in self.module.roots.items():
            m.set_root(name, build(self.roots[name]))
        # copy root metadata for empirical fields from corresponding original root if op/field matches
        for name, old_id in self.module.roots.items():
            if name in m.roots:
                oldm = self.module.nodes[old_id].meta
                # only copy empirical/lipschitz if root is data/approx; otherwise keep derived
                if oldm.get("error_class") in ("empirical", "unknown"):
                    for k in META_KEEP_KEYS:
                        if k in oldm: m.nodes[m.roots[name]].meta[k] = _canon_meta_val(oldm[k])
        stats = {"classes": len([c for c in range(len(self.parent)) if self.find(c) == c]),
                 "enodes": self.enode_count, "budget_hit": self.budget_hit,
                 "rules": dict(sorted(self.rules_applied.items()))}
        return m, stats


def egraph_saturate(module: Module, max_iters: int = 8, max_enodes: int = 12000,
                    cost_extract: bool = True) -> Tuple[Module, Dict[str, Any]]:
    t0 = time.perf_counter()
    eg = _EGraph(module, max_enodes=max_enodes)
    iters = 0
    for it in range(max_iters):
        iters += 1
        if eg.budget_hit:
            break
        applied = eg.apply_rules()
        eg.rebuild()
        if applied == 0:
            break
    new_m, est = eg.extract(eg.roots.get("field", next(iter(eg.roots.values()))) if eg.roots else 0) if False else (None, {})
    # extract all roots simultaneously (root module needs all roots)
    # (rewrite extraction logic to build all roots in one module context)
    # Use fresh extraction module for all roots:
    if eg.roots:
        root0 = next(iter(eg.roots.values()))
        # replicate extraction for all roots using same cache
        INF = 1e18
        # reuse extract implementation by constructing a temporary module with only all roots:
        # easiest call extract on each root and merge? We'll modify extract to accept all roots.
    return _egraph_extract_all(module, eg, t0, iters)


def _egraph_extract_all(module: Module, eg: _EGraph, t0: float, iters: int) -> Tuple[Module, Dict[str, Any]]:
    # compute best nodes as in extract
    op_cost = lambda op: 1.0 + (1.5 if op in ("exp", "tanh", "sqrt", "div", "warp_twist") else
                                0.7 if op in DATA_OPS else 0.0)
    best_node: List[Optional[_EGNode]] = [None] * len(eg.parent)
    best_cost = [INF for INF in [1e18]] * len(eg.parent)
    for cid in range(len(eg.parent)):
        if eg.find(cid) != cid: continue
        for nd in eg.class_nodes[cid]:
            if not nd.args:
                c = op_cost(nd.op)
                if best_node[cid] is None or c < best_cost[cid] - 1e-12 or (abs(c - best_cost[cid]) < 1e-12 and (nd.op, repr(nd.params)) < (best_node[cid].op, repr(best_node[cid].params))):
                    best_node[cid] = nd; best_cost[cid] = c
    for _ in range(80):
        changed = False
        for cid in range(len(eg.parent)):
            if eg.find(cid) != cid: continue
            for nd in eg.class_nodes[cid]:
                if not nd.args:
                    c = op_cost(nd.op)
                else:
                    vals = []
                    ok = True
                    for a in nd.args:
                        fa = eg.find(a)
                        if fa == cid and best_cost[fa] >= 1e18 / 2:
                            ok = False; break
                        v = best_cost[fa]
                        if v >= 1e18 / 2:
                            ok = False; break
                        vals.append(v)
                    if not ok: continue
                    c = op_cost(nd.op) + sum(vals)
                if c < best_cost[cid] - 1e-12 or (abs(c - best_cost[cid]) < 1e-12 and best_node[cid] is not None and (nd.op, repr(nd.params)) < (best_node[cid].op, repr(best_node[cid].params))):
                    best_cost[cid] = c; best_node[cid] = nd; changed = True
        if not changed: break
    m = Module(source_family=module.source_family, name=module.name + ":egraph",
               domain_min=module.domain_min, domain_max=module.domain_max, intern=True)
    for did, db in module.data.items():
        m.add_data({k: np.ascontiguousarray(v.copy()) for k, v in db.arrays.items()}, db.meta)
    cache: Dict[int, int] = {}
    building: Set[int] = set()
    def build(cid: int) -> int:
        cid = eg.find(cid)
        if cid in cache: return cache[cid]
        if cid in building: raise RuntimeError("cycle during e-graph extraction")
        building.add(cid)
        nd = best_node[cid]
        if nd is None:
            # fallback original node if any
            nds = eg.class_nodes[cid]
            if not nds:
                raise RuntimeError("empty eclass")
            nd = nds[0]
        args = tuple(build(a) for a in nd.args)
        nid = m.add(nd.op, args, nd.params)
        cache[cid] = nid; building.remove(cid)
        return nid
    for name, rid in eg.roots.items():
        m.set_root(name, build(rid))
    for name, old_id in module.roots.items():
        if name in m.roots:
            oldm = module.nodes[old_id].meta
            if oldm.get("error_class") in ("empirical", "unknown"):
                for k in META_KEEP_KEYS:
                    if k in oldm: m.nodes[m.roots[name]].meta[k] = _canon_meta_val(oldm[k])
    stats = {"classes": len([c for c in range(len(eg.parent)) if eg.find(c) == c]),
             "enodes": eg.enode_count, "budget_hit": eg.budget_hit,
             "iterations": int(iters), "rules": dict(sorted(eg.rules_applied.items())),
             "nodes_before": len(module.nodes), "nodes_after": len(m.nodes),
             "sec": time.perf_counter() - t0}
    return m, stats


# ---------------------------------------------------------------------------
# Convenience pipeline
# ---------------------------------------------------------------------------
def optimization_pipeline(module: Module, stages: Sequence[str]) -> Tuple[Module, List[Dict[str, Any]]]:
    """stages subset: validate, canonicalize, algebraic, cse_dce, structural, precision,
    error_trim, egraph."""
    logs = []
    cur = module
    for st in stages:
        t0 = time.perf_counter()
        if st == "validate":
            v = cur.validate()
            logs.append({"stage": st, "stats": {"valid": v["valid"], "errors": v["errors"]},
                         "sec": time.perf_counter() - t0})
        elif st == "canonicalize":
            cur, stats = canonicalize(cur); logs.append({"stage": st, "stats": stats, "sec": time.perf_counter() - t0})
        elif st == "algebraic":
            cur, stats = algebraic_simplify(cur); logs.append({"stage": st, "stats": stats, "sec": time.perf_counter() - t0})
        elif st == "cse_dce":
            cur, stats = cse_dce(cur, cse=True, dce=True); logs.append({"stage": st, "stats": stats, "sec": time.perf_counter() - t0})
        elif st == "structural":
            cur, stats = structural_factoring(cur); logs.append({"stage": st, "stats": stats, "sec": time.perf_counter() - t0})
        elif st == "egraph":
            cur, stats = egraph_saturate(cur); logs.append({"stage": st, "stats": stats, "sec": time.perf_counter() - t0})
        elif st == "precision":
            cur, stats = precision_optimize(cur); logs.append({"stage": st, "stats": stats, "sec": time.perf_counter() - t0})
        elif st == "error_trim":
            cur, stats = trim_region_tree(cur, 0.06); logs.append({"stage": st, "stats": stats, "sec": time.perf_counter() - t0})
        else:
            raise ValueError(f"unknown stage {st}")
    return cur, logs
