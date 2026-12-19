"""EHSC — Evolved Hierarchical SDF Compression.

Independent training strategy combining multi-target neural geometry discovery,
structural expression evolution, composite dictionary learning, hierarchical
residual compression, rate--distortion pruning, symmetry/repetition discovery,
quantization-aware optimization, cooperating strategy populations, progressive
LODs and exact serialized-byte accounting. Exports standard NEVS/FLDD type-14
models executable by the existing GPU runtime (with backward-compatible composite
dictionary entries and compact local polynomial template references).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import pickle
import shutil
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .model import (
    SDFModel, ExprTree, NodeRecord, PrimitiveNode, DictRefNode, LocalPolyDictNode,
    PolyNode, OperatorNode, PRIM_NAMES, PRIM_IDS,
    OP_UNION, OP_INTERSECT, OP_SUBTRACT, OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT,
    OP_SMOOTH_SUBTRACT, OP_ADD, OP_DICT, OP_POLY, OP_POLY_DICT,
    NODE_FLAG_LEAF, NODE_FLAG_HAS_RESIDUAL, NODE_FLAG_NEAR_SURF,
    FOLD_MIRROR_X, FOLD_MIRROR_Y, FOLD_MIRROR_Z, FOLD_REPEAT_X, FOLD_REPEAT_Y,
    FOLD_REPEAT_Z, FOLD_RADIAL, quat_from_matrix, quat_matrix, _quat_normalize,
    primitive_sdf_local, poly_eval_np, smin_poly, smax_poly,
)
from .neural import NumpyMLP, featurize
from .mesh import (
    load_obj, TriangleBVH, generate_dataset, save_dataset, load_dataset,
    _sample_balanced_volume,
)
from .evolution import (
    TrainConfig, Individual, ReferenceEvaluator, evaluate_metrics, model_stats,
    lod_depth_vector, iter_nodes, all_leaf_paths, all_operator_paths, tree_depth,
    count_leaves, get_path, replace_path, _kmeans, _cluster_to_primitive,
    fit_node_correction, _finalize_lods_and_bounds, select_pareto_solutions,
    save_individual_artifacts, dominates, non_dominated_sort, crowding_distance,
    assign_ranks, compute_objectives, weighted_fitness, prune_dictionary,
    merge_duplicate_dicts, _dict_usage,
)

# ---------------------------------------------------------------------------
# Configuration and profile definitions
# ---------------------------------------------------------------------------
@dataclass
class EHSCConfig(TrainConfig):
    profile: str = "balanced"
    profiles: List[str] = field(default_factory=lambda: [
        "maximum_accuracy", "high_accuracy", "balanced",
        "high_compression", "extreme_compression", "custom_budget",
    ])
    strategies: List[str] = field(default_factory=lambda: [
        "accuracy", "primitive_reduction", "structural", "dictionary",
        "octree_pruning", "residual", "quantization", "symmetry", "hybrid",
    ])
    population_per_strategy: int = 2
    generations: int = 6
    population: int = 18
    max_instructions: int = 512
    max_primitives: int = 24
    max_dictionary: int = 64
    max_depth: int = 5
    max_nodes: int = 3200
    max_lods: int = 6
    error_target: float = 0.003
    adaptive_probe_budget: int = 16000
    refinement_probes_per_child: int = 27
    adaptive_near_probe_fraction: float = 0.25
    refinement_snapshot_interval: int = 16
    root_selection_tolerance: float = 0.20
    surface_fit_weight: float = 4.0
    hard_surface_max: float = 0.025
    hard_surface_rms: float = 0.02
    hard_normal_deg: float = 35.0
    hard_topology_proxy: float = 0.12
    custom_max_bytes: int = 0
    effective_quant_bits: Optional[int] = None
    quantization_aware: bool = True
    neural_outputs: str = "geometry_scout"
    use_adaptive_sampling: bool = True
    adaptive_feedback_rounds: int = 1
    symmetry_threshold: float = 0.025
    enable_pruning: bool = True
    enable_residual_templates: bool = True
    enable_composite_dictionary: bool = True
    enable_structural_mutations: bool = True
    enable_symmetry: bool = True
    enable_quantization_evolution: bool = True
    validate_profiles: bool = True
    dataset_cache: bool = True
    verbose: bool = True
    log_callback: Optional[Callable[[str], None]] = None
    status_callback: Optional[Callable[[dict], None]] = None
    pause_event: Any = None
    stop_event: Any = None
    status_dict: Any = None
    # Training dataset strategy weights (sum ~1)
    sampling_weights: Dict[str, float] = field(default_factory=lambda: {
        "uniform": 0.24, "surface": 0.18, "near": 0.20, "curvature": 0.10,
        "thin": 0.08, "sharp": 0.06, "high_error": 0.05, "intersection": 0.04,
        "uncertain": 0.05,
    })


PROFILES: Dict[str, Dict[str, Any]] = {
    "maximum_accuracy": {
        "weights": {"size": 0.25, "geo": 5.0, "max": 2.5, "normal": 1.0, "topo": 0.6, "gpu": 0.10},
        "prune_target_scale": 0.00, "residual_templates": False,
    },
    "high_accuracy": {
        "weights": {"size": 0.45, "geo": 3.6, "max": 1.8, "normal": 0.8, "topo": 0.5, "gpu": 0.15},
        "prune_target_scale": 0.25, "residual_templates": True,
    },
    "balanced": {
        "weights": {"size": 0.95, "geo": 2.4, "max": 1.2, "normal": 0.7, "topo": 0.45, "gpu": 0.22},
        "prune_target_scale": 0.55, "residual_templates": True,
    },
    "high_compression": {
        "weights": {"size": 1.5, "geo": 1.9, "max": 1.4, "normal": 0.7, "topo": 0.50, "gpu": 0.20},
        "prune_target_scale": 0.82, "residual_templates": True,
    },
    "extreme_compression": {
        "weights": {"size": 3.3, "geo": 1.0, "max": 1.1, "normal": 0.55, "topo": 0.50, "gpu": 0.25},
        "prune_target_scale": 1.00, "residual_templates": True,
    },
    "custom_budget": {
        "weights": {"size": 2.2, "geo": 1.8, "max": 0.8, "normal": 0.5, "topo": 0.4, "gpu": 0.2},
        "prune_target_scale": 0.70, "residual_templates": True,
    },
}


def _log(cfg: EHSCConfig, msg: str):
    if cfg.verbose:
        print(msg, flush=True)
    if cfg.log_callback:
        cfg.log_callback(msg)


# ---------------------------------------------------------------------------
# Quantization-aware helpers and exact serialized byte accounting
# ---------------------------------------------------------------------------
def _quant_half(v: float, effective_bits: Optional[int] = None) -> float:
    x = float(np.clip(float(v), -65504.0, 65504.0))
    h = np.float16(x)
    if effective_bits is not None and int(effective_bits) <= 8:
        u = int(h.view(np.uint16))
        u = u & 0xFFF8  # clear low 3 mantissa bits -> ~8-bit significand precision
        h = np.uint16(u).view(np.float16)
    return float(h)


def _quant_f32(v: float, effective_bits: Optional[int] = None) -> float:
    f = float(np.float32(v))
    if effective_bits is not None and int(effective_bits) <= 8:
        u = int(np.float32(f).view(np.uint32))
        u = u & 0xFFFF0000  # keep 7 mantissa bits -> ~8-bit significand
        f = float(np.uint32(u).view(np.float32))
    return f


def quantize_tree_params(tree: ExprTree, quant_bits: int = 16,
                         effective_bits: Optional[int] = None) -> ExprTree:
    """Return a copy whose continuous parameters are quantized exactly as decoded by runtime."""
    q16 = (int(quant_bits) != 32)
    def qp(v):
        return _quant_half(v, effective_bits) if q16 else _quant_f32(v, effective_bits)
    def walk(n):
        if isinstance(n, PrimitiveNode):
            p = n.copy()
            p.center = np.array([qp(x) for x in n.center], dtype=np.float64)
            p.quat = np.array([qp(x) for x in n.quat], dtype=np.float64)
            p.scale = np.array([qp(x) for x in n.scale], dtype=np.float64)
            p.shape = np.array([qp(x) for x in n.shape], dtype=np.float64)
            p.amp = qp(n.amp); p.bias = qp(n.bias)
            p.fold_params = np.array([qp(x) for x in n.fold_params], dtype=np.float64)
            return p
        if isinstance(n, DictRefNode):
            p = n.copy()
            p.center = np.array([qp(x) for x in n.center], dtype=np.float64)
            p.quat = np.array([qp(x) for x in n.quat], dtype=np.float64)
            p.scale = np.array([qp(x) for x in n.scale], dtype=np.float64)
            p.amp = qp(n.amp); p.bias = qp(n.bias)
            p.fold_params = np.array([qp(x) for x in n.fold_params], dtype=np.float64)
            return p
        if isinstance(n, LocalPolyDictNode):
            p = n.copy(); p.scale = _quant_f32(n.scale, effective_bits); p.bias = _quant_f32(n.bias, effective_bits)
            return p
        if isinstance(n, PolyNode):
            p = n.copy(); p.coeffs = np.array([qp(x) for x in n.coeffs], dtype=np.float64)
            return p
        if isinstance(n, OperatorNode):
            return OperatorNode(n.op, walk(n.left), walk(n.right), _quant_f32(n.k, effective_bits))
        raise ValueError(f"unknown node {type(n)}")
    return ExprTree(walk(tree.root))


def quantize_dicts_params(dicts: List[dict], quant_bits: int = 16,
                          effective_bits: Optional[int] = None) -> List[dict]:
    out = []
    for ent in dicts:
        e = dict(ent)
        if e.get("tree") is not None:
            e["tree"] = quantize_tree_params(e["tree"], quant_bits, effective_bits)
        out.append(e)
    return out


def quantize_individual_params(ind: Individual, quant_bits: int = 16,
                               effective_bits: Optional[int] = None) -> Individual:
    out = ind.copy()
    out.tree = quantize_tree_params(ind.tree, quant_bits, effective_bits)
    out.dicts = quantize_dicts_params(ind.dicts, quant_bits, effective_bits)
    for nd in out.nodes:
        if nd.tree is not None:
            nd.tree = quantize_tree_params(nd.tree, quant_bits, effective_bits)
    return out


def exact_model_sizes(model: SDFModel) -> Dict[str, int]:
    """Exact executor-compatible FLDD bytes and serialized core bytes."""
    words = model.compile_fldd()
    fldd_bytes = len(words) * 4
    max_lods = max(1, int(model.max_lods))
    octree_bytes = len(model.nodes) * (52 + 6 * max_lods)
    core_bytes = 1024 + fldd_bytes + octree_bytes
    return {
        "fldd_words": len(words), "fldd_bytes": int(fldd_bytes),
        "octree_bytes": int(octree_bytes), "core_bytes": int(core_bytes),
        "serialized_bytes": int(core_bytes), "memory_bytes": int(fldd_bytes + octree_bytes),
    }


def eval_root_model(tree: ExprTree, dicts: List[dict], cfg: EHSCConfig, max_lods: int = 1) -> SDFModel:
    m = SDFModel()
    nd = NodeRecord(center=np.zeros(3), half=float(cfg.root_half), parent=-1, first_child=-1, depth=0,
                    flags=NODE_FLAG_LEAF, kind=0, tree=tree.copy(), near_surface=True,
                    empirical_error=0.0, rms_error=0.0, certified_bound=0.0, lip=1.0, eval_cost=1.0)
    m.nodes = [nd]
    m.dicts = copy.deepcopy(dicts)
    m.max_lods = max(1, int(max_lods))
    m.lod_depth = [0]
    m.quant_bits = int(cfg.quant_bits)
    m.root_half = float(cfg.root_half)
    m.root_min = np.array([-cfg.root_half] * 3, dtype=np.float64)
    m.root_max = np.array([cfg.root_half] * 3, dtype=np.float64)
    return m


# ---------------------------------------------------------------------------
# Canonical expression normalization, structural hashing and simplification
# ---------------------------------------------------------------------------
COMMUTATIVE_OPS = {OP_UNION, OP_INTERSECT, OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT, OP_ADD}


def _round_float(v: float, quant_bits: int = 16, effective_bits: Optional[int] = None) -> float:
    q = _quant_half(v, effective_bits) if int(quant_bits) != 32 else _quant_f32(v, effective_bits)
    # Stable six-significant-digit canonical key avoids hash drift from floating re-association
    # in canonical template transforms while still distinguishing real parameter changes.
    return float(f"{float(q):.6g}")


def _primitive_key(n: PrimitiveNode, quant_bits: int = 16, effective_bits: Optional[int] = None) -> str:
    q = lambda x: _round_float(x, quant_bits, effective_bits)
    return ("prim:%d:%s:%s:%s:%s:%s:%s:%d:%s" % (
        int(n.type), [q(x) for x in n.center], [q(x) for x in n.quat], [q(x) for x in n.scale],
        [q(x) for x in n.shape], q(n.amp), q(n.bias), int(n.fold_flags),
        [q(x) for x in n.fold_params]))


def _dict_key(ent: dict, quant_bits: int = 16, effective_bits: Optional[int] = None) -> str:
    tr = ent.get("tree")
    if tr is None:
        return "dict:none"
    return f"dict:{int(ent.get('kind', 0))}:{_node_signature(tr.root, [], quant_bits, effective_bits)}"


def _node_signature(n, dicts: Optional[List[dict]] = None, quant_bits: int = 16,
                    effective_bits: Optional[int] = None) -> str:
    q = lambda x: _round_float(x, quant_bits, effective_bits)
    if isinstance(n, PrimitiveNode):
        return _primitive_key(n, quant_bits, effective_bits)
    if isinstance(n, DictRefNode):
        ent = dicts[n.dict_index] if dicts and 0 <= n.dict_index < len(dicts) else None
        dk = _dict_key(ent, quant_bits, effective_bits) if ent is not None else f"dictref:{n.dict_index}"
        return ("dref:%s:%s:%s:%s:%s:%s:%d:%s" % (dk, [q(x) for x in n.center],
                [q(x) for x in n.quat], [q(x) for x in n.scale], q(n.amp), q(n.bias),
                int(n.fold_flags), [q(x) for x in n.fold_params]))
    if isinstance(n, LocalPolyDictNode):
        ent = dicts[n.dict_index] if dicts and 0 <= n.dict_index < len(dicts) else None
        dk = _dict_key(ent, quant_bits, effective_bits) if ent is not None else f"polydict:{n.dict_index}"
        return f"pdref:{dk}:{q(n.scale)}:{q(n.bias)}"
    if isinstance(n, PolyNode):
        return "poly:" + ":".join(str(q(x)) for x in n.coeffs)
    if isinstance(n, OperatorNode):
        a = _node_signature(n.left, dicts, quant_bits, effective_bits)
        b = _node_signature(n.right, dicts, quant_bits, effective_bits)
        if n.op in COMMUTATIVE_OPS and b < a:
            a, b = b, a
        return f"op:{int(n.op)}:{q(n.k)}:({a},{b})"
    raise ValueError(f"unknown node {type(n)}")


def structural_hash(tree: ExprTree, dicts: Optional[List[dict]] = None,
                    quant_bits: int = 16, effective_bits: Optional[int] = None) -> str:
    sig = _node_signature(tree.root, dicts or [], quant_bits, effective_bits)
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()


def structural_hash_individual(ind: Individual, quant_bits: int = 16,
                               effective_bits: Optional[int] = None) -> str:
    """Canonical hash of root tree, dictionary signatures and residual node trees."""
    parts = [_node_signature(ind.tree.root, ind.dicts, quant_bits, effective_bits)]
    # Dictionary entries normalized by their canonical signature (order-independent for identity).
    dparts = []
    for ent in ind.dicts:
        tr = ent.get("tree")
        dparts.append(_dict_key(ent, quant_bits, effective_bits))
    parts.append("dicts:" + "|".join(sorted(dparts)))
    for nd in ind.nodes:
        if nd.kind == 1 or nd.tree is None:
            parts.append(f"node:{int(nd.kind)}")
        else:
            parts.append(f"node{int(nd.kind)}:{_node_signature(nd.tree.root, ind.dicts, quant_bits, effective_bits)}")
    return hashlib.sha256(";".join(parts).encode("utf-8")).hexdigest()


def _canonicalize_node(n, dicts=None, quant_bits=16, effective_bits=None):
    if isinstance(n, PrimitiveNode):
        p = n.copy()
        p.quat = _quat_normalize(p.quat)
        if p.type == 8:
            p.shape[1:] = 0.0
        return p
    if isinstance(n, DictRefNode):
        p = n.copy(); p.quat = _quat_normalize(p.quat); return p
    if isinstance(n, LocalPolyDictNode):
        return n.copy()
    if isinstance(n, PolyNode):
        return n.copy()
    if isinstance(n, OperatorNode):
        op = int(n.op); k = float(n.k)
        a = _canonicalize_node(n.left, dicts, quant_bits, effective_bits)
        b = _canonicalize_node(n.right, dicts, quant_bits, effective_bits)
        if op in (OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT, OP_SMOOTH_SUBTRACT) and k <= 1e-7:
            op = {OP_SMOOTH_UNION: OP_UNION, OP_SMOOTH_INTERSECT: OP_INTERSECT,
                  OP_SMOOTH_SUBTRACT: OP_SUBTRACT}[op]
            k = 0.0
        sa = _node_signature(a, dicts, quant_bits, effective_bits)
        sb = _node_signature(b, dicts, quant_bits, effective_bits)
        # Flatten associative hard operators (commutative/associative preserved exactly).
        if op in (OP_UNION, OP_INTERSECT, OP_ADD):
            def collect(node, out):
                if isinstance(node, OperatorNode) and node.op == op:
                    collect(node.left, out); collect(node.right, out)
                else:
                    out.append(node)
            items = [a, b]
            flat = []
            for it in items:
                collect(it, flat)
            # Deduplicate for idempotent hard ops.
            if op in (OP_UNION, OP_INTERSECT):
                seen = set(); uniq = []
                for it in flat:
                    key = _node_signature(it, dicts, quant_bits, effective_bits)
                    if key not in seen:
                        seen.add(key); uniq.append(it)
                flat = uniq
            if len(flat) == 1:
                return flat[0]
            # Canonical order by structural key.
            flat.sort(key=lambda it: _node_signature(it, dicts, quant_bits, effective_bits))
            # Rebuild balanced-ish left-deep deterministic tree.
            cur = flat[0]
            for it in flat[1:]:
                cur = OperatorNode(op, cur, it, 0.0)
            return cur
        if op in COMMUTATIVE_OPS and sb < sa:
            a, b = b, a
        return OperatorNode(op, a, b, k)
    raise ValueError(f"unknown node {type(n)}")


def canonicalize_tree(tree: ExprTree, dicts=None, quant_bits: int = 16,
                      effective_bits: Optional[int] = None) -> ExprTree:
    return ExprTree(_canonicalize_node(tree.root, dicts, quant_bits, effective_bits))


def simplify_tree(tree: ExprTree, dicts=None, quant_bits: int = 16,
                  effective_bits: Optional[int] = None) -> Tuple[ExprTree, int]:
    before = _node_signature(tree.root, dicts, quant_bits, effective_bits)
    out = canonicalize_tree(tree, dicts, quant_bits, effective_bits)
    after = _node_signature(out.root, dicts, quant_bits, effective_bits)
    return out, (0 if before == after else 1)


def subtree_signature(node, dicts=None, quant_bits: int = 16, effective_bits: Optional[int] = None,
                      exclude_dicts: bool = True) -> str:
    return _node_signature(node, [] if exclude_dicts else (dicts or []), quant_bits, effective_bits)


def _expr_contains_forbidden(node, forbid_poly=True, forbid_dict=True, forbid_local_poly=True) -> bool:
    if isinstance(node, OperatorNode):
        return _expr_contains_forbidden(node.left, forbid_poly, forbid_dict, forbid_local_poly) or \
               _expr_contains_forbidden(node.right, forbid_poly, forbid_dict, forbid_local_poly)
    if forbid_poly and isinstance(node, PolyNode):
        return True
    if forbid_dict and isinstance(node, DictRefNode):
        return True
    if forbid_local_poly and isinstance(node, LocalPolyDictNode):
        return True
    return False


def count_instructions(node) -> int:
    if isinstance(node, OperatorNode):
        return 1 + count_instructions(node.left) + count_instructions(node.right)
    return 1


def count_primitives_tree(node) -> int:
    if isinstance(node, OperatorNode):
        return count_primitives_tree(node.left) + count_primitives_tree(node.right)
    if isinstance(node, PrimitiveNode):
        return 1
    return 0


# ---------------------------------------------------------------------------
# Candidate evaluation, profiles, hard constraints and GPU cost
# ---------------------------------------------------------------------------
def gpu_cost_metrics(tree: ExprTree, dicts: List[dict], nodes: Optional[List[NodeRecord]] = None) -> Dict[str, float]:
    """Estimate active-path evaluation cost with depth/dictionary/traversal terms."""
    def walk(n):
        if isinstance(n, PrimitiveNode):
            return (1, 1, 0, 1, 0)  # instr, prim, dref, depth, prims-in-dictionary
        if isinstance(n, DictRefNode):
            ent = dicts[n.dict_index] if 0 <= n.dict_index < len(dicts) else None
            tr = ent.get("tree") if ent else None
            d_inst = count_instructions(tr.root) if tr is not None else 1
            d_prim = count_primitives_tree(tr.root) if tr is not None else 0
            return (1, 0, 1, 1 + d_inst, d_prim)
        if isinstance(n, LocalPolyDictNode):
            ent = dicts[n.dict_index] if 0 <= n.dict_index < len(dicts) else None
            tr = ent.get("tree") if ent else None
            d_inst = count_instructions(tr.root) if tr is not None else 1
            return (1, 0, 1, 1 + d_inst, 0)
        if isinstance(n, PolyNode):
            return (1, 0, 0, 1, 0)
        if isinstance(n, OperatorNode):
            ai, ap, ad, adp, apr = walk(n.left)
            bi, bp, bd, bdp, bpr = walk(n.right)
            return (1 + ai + bi, ap + bp, ad + bd, 1 + max(adp, bdp), apr + bpr)
        return (0, 0, 0, 0, 0)
    instr, prims, drefs, depth, prim_in_dict = walk(tree.root)
    traversal = 1.0
    residual_count = 0
    if nodes:
        maxd = max((nd.depth for nd in nodes), default=0)
        traversal = 1.0 + 0.35 * maxd + 0.08 * max(0, len(nodes) - 1) ** 0.5
        residual_count = sum(1 for nd in nodes if nd.kind == 2)
    gpu = (1.25 * prims + 0.55 * instr + 0.75 * drefs + 0.35 * depth +
           0.5 * prim_in_dict + 0.15 * traversal + 0.012 * residual_count)
    return {
        "active_path_instructions_avg": float(instr),
        "active_path_instructions_max": float(instr),
        "active_path_primitives": float(prims + prim_in_dict),
        "dictionary_indirections": float(drefs),
        "expression_depth": float(depth),
        "traversal_cost": float(traversal),
        "residual_node_count": int(residual_count),
        "gpu_eval_cost": float(gpu),
        "complexity": float(instr + 1.4 * prims + 0.8 * drefs + 0.3 * depth),
    }


def evaluate_ehsc_tree(tree: ExprTree, dicts: List[dict], dataset: dict, cfg: EHSCConfig,
                       compute_normal: bool = True, normal_samples: int = 48) -> Dict[str, Any]:
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    weight = np.asarray(dataset.get("weight", np.ones(len(ref))), dtype=np.float64)
    prox = np.asarray(dataset.get("proximity", np.abs(ref)), dtype=np.float64)
    pred = tree.eval(pos, dicts, np.zeros(3), cfg.root_half, 2)
    finite = np.isfinite(pred)
    if not np.all(finite):
        pred = np.where(finite, pred, 1e3)
    err = pred - ref
    wsum = max(float(np.sum(weight)), 1e-9)
    sdf_rms = float(np.sqrt(np.sum(weight * err * err) / wsum))
    sdf_max = float(np.max(np.abs(err))) if len(err) else 0.0
    surf_mask = prox <= max(0.03, 0.06 * cfg.root_half)
    if np.count_nonzero(surf_mask) < 8:
        surf_mask = np.ones(len(ref), dtype=bool)
    s_err = err[surf_mask]
    surface_rms = float(np.sqrt(np.mean(s_err * s_err))) if len(s_err) else sdf_rms
    surface_max = float(np.max(np.abs(s_err))) if len(s_err) else sdf_max
    surface_mean = float(np.mean(np.abs(s_err))) if len(s_err) else float(np.mean(np.abs(err)))
    normal_deg = 0.0
    grad_dev = 0.0
    if compute_normal:
        normals = np.asarray(dataset.get("normal", np.zeros_like(pos)), dtype=np.float64)
        idx = np.where(surf_mask)[0]
        if len(idx) > normal_samples:
            idx = idx[np.linspace(0, len(idx) - 1, normal_samples).astype(int)]
        if len(idx):
            pp = pos[idx]; h = 2e-3
            g = np.zeros_like(pp)
            for ax in range(3):
                dp = np.zeros(3); dp[ax] = h
                g[:, ax] = (tree.eval(pp + dp, dicts, np.zeros(3), cfg.root_half, 2) -
                            tree.eval(pp - dp, dicts, np.zeros(3), cfg.root_half, 2)) / (2.0 * h)
            gl = np.linalg.norm(g, axis=1, keepdims=True)
            gn = g / np.maximum(gl, 1e-8)
            nr = normals[idx]
            nr = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-8)
            dots = np.clip(np.abs(np.sum(gn * nr, axis=1)), 0.0, 1.0)
            normal_deg = float(np.mean(np.degrees(np.arccos(dots))))
            grad_dev = float(np.mean(np.abs(gl[:, 0] - 1.0)))
    # Topology proxy: sign disagreement away from the zero set + thin/surface flips.
    nonzero = np.abs(ref) > 0.004
    sign_bad = 0.0
    if np.any(nonzero):
        sign_bad = float(np.mean((np.sign(pred[nonzero]) != np.sign(ref[nonzero])).astype(np.float64)))
    thin_mask = np.asarray(dataset.get("strategy", np.zeros(len(ref)))) == 4
    thin_max = 0.0
    if np.any(thin_mask):
        thin_max = float(np.max(np.abs(err[thin_mask])))
    topology_proxy = float(min(1.0, sign_bad + 0.5 * max(0.0, thin_max - 0.015) / 0.025))
    model = eval_root_model(tree, dicts, cfg, max_lods=1)
    sizes = exact_model_sizes(model)
    stats_cost = gpu_cost_metrics(tree, dicts)
    metrics = {
        "sdf_rms": sdf_rms, "sdf_max": sdf_max, "surface_mean": surface_mean,
        "surface_rms": surface_rms, "surface_max": surface_max,
        "normal_mean_deg": normal_deg, "gradDev": grad_dev,
        "topology_proxy": topology_proxy, "sign_mismatch": sign_bad,
        "thin_max_error": thin_max, "samples": int(len(pos)),
        "primitives": int(count_primitives_tree(tree.root)),
        "instructions": int(count_instructions(tree.root)),
        "dictionary_entries": int(len(dicts)),
        "dictionary_refs": int(sum(1 for n, _ in iter_nodes(tree.root)
                                   if isinstance(n, (DictRefNode, LocalPolyDictNode)))),
        "nodes": 1, "leaves": 1, "subdivided": 0, "residual_nodes": 0,
        "dictionary_bytes": 0,
        "lip": 1.0,
    }
    metrics.update(sizes)
    metrics.update(stats_cost)
    metrics["complexity"] = float(stats_cost["complexity"])
    # dictionary bytes local estimate from compiled FLDD layout is folded into core_bytes
    return metrics


def evaluate_model_ehsc(model: SDFModel, dataset: dict, cfg: EHSCConfig,
                        compute_normal: bool = True, lod: int = -1,
                        normal_samples: int = 48) -> Dict[str, Any]:
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    weight = np.asarray(dataset.get("weight", np.ones(len(ref))), dtype=np.float64)
    prox = np.asarray(dataset.get("proximity", np.abs(ref)), dtype=np.float64)
    pred = model.evaluate(pos, lod=lod, terms=2)
    finite = np.isfinite(pred)
    if not np.all(finite):
        pred = np.where(finite, pred, 1e3)
    err = pred - ref
    wsum = max(float(np.sum(weight)), 1e-9)
    sdf_rms = float(np.sqrt(np.sum(weight * err * err) / wsum))
    sdf_max = float(np.max(np.abs(err))) if len(err) else 0.0
    surf_mask = prox <= max(0.03, 0.06 * cfg.root_half)
    if np.count_nonzero(surf_mask) < 8:
        surf_mask = np.ones(len(ref), dtype=bool)
    s_err = err[surf_mask]
    surface_rms = float(np.sqrt(np.mean(s_err * s_err))) if len(s_err) else sdf_rms
    surface_max = float(np.max(np.abs(s_err))) if len(s_err) else sdf_max
    surface_mean = float(np.mean(np.abs(s_err))) if len(s_err) else float(np.mean(np.abs(err)))
    normal_deg = 0.0
    grad_dev = 0.0
    if compute_normal:
        normals = np.asarray(dataset.get("normal", np.zeros_like(pos)), dtype=np.float64)
        idx = np.where(surf_mask)[0]
        if len(idx) > normal_samples:
            idx = idx[np.linspace(0, len(idx) - 1, normal_samples).astype(int)]
        if len(idx):
            pp = pos[idx]; h = 2e-3; g = np.zeros_like(pp)
            for ax in range(3):
                dp = np.zeros(3); dp[ax] = h
                g[:, ax] = (model.evaluate(pp + dp, lod=lod, terms=2) -
                            model.evaluate(pp - dp, lod=lod, terms=2)) / (2.0 * h)
            gl = np.linalg.norm(g, axis=1, keepdims=True)
            gn = g / np.maximum(gl, 1e-8)
            nr = normals[idx]
            nr = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-8)
            dots = np.clip(np.abs(np.sum(gn * nr, axis=1)), 0.0, 1.0)
            normal_deg = float(np.mean(np.degrees(np.arccos(dots))))
            grad_dev = float(np.mean(np.abs(gl[:, 0] - 1.0)))
    nonzero = np.abs(ref) > 0.004
    sign_bad = 0.0
    if np.any(nonzero):
        sign_bad = float(np.mean((np.sign(pred[nonzero]) != np.sign(ref[nonzero])).astype(np.float64)))
    thin_mask = np.asarray(dataset.get("strategy", np.zeros(len(ref)))) == 4
    thin_max = 0.0
    if np.any(thin_mask):
        thin_max = float(np.max(np.abs(err[thin_mask])))
    topology_proxy = float(min(1.0, sign_bad + 0.5 * max(0.0, thin_max - 0.015) / 0.025))
    sizes = exact_model_sizes(model)
    # Gather stats over all nodes for objective/complexity.
    prim = 0; dref = 0; instr = 0
    for ni, nd in enumerate(model.nodes):
        if nd.kind == 1 or nd.tree is None:
            continue
        st_ = nd.tree.stats(True)
        prim += st_["primitives"]; dref += st_["dict_refs"]; instr += st_["instructions"]
    for ent in model.dicts:
        tr = ent.get("tree")
        if tr is not None:
            st_ = tr.stats(False); prim += st_["primitives"]; instr += st_["instructions"]
    path_instr = []
    for i, nd in enumerate(model.nodes):
        if nd.first_child >= 0:
            continue
        pi = 0
        for k in model._ancestor_path(i):
            an = model.nodes[k]
            if an.kind != 1 and an.tree is not None:
                pi += an.tree.stats(True)["instructions"]
        path_instr.append(pi)
    avg_path_instr = float(np.mean(path_instr)) if path_instr else 0.0
    max_depth = model.max_depth
    traversal = 1.0 + 0.35 * max_depth + 0.05 * math.sqrt(max(0, len(model.nodes) - 1))
    gpu = 1.05 * avg_path_instr + 0.15 * (prim / max(1, len(model.nodes))) + 0.45 * traversal + 0.25 * dref / max(1, len(model.nodes))
    metrics = {
        "sdf_rms": sdf_rms, "sdf_max": sdf_max, "surface_mean": surface_mean,
        "surface_rms": surface_rms, "surface_max": surface_max,
        "normal_mean_deg": normal_deg, "gradDev": grad_dev,
        "topology_proxy": topology_proxy, "sign_mismatch": sign_bad,
        "thin_max_error": thin_max, "samples": int(len(pos)),
        "primitives": int(prim), "instructions": int(instr),
        "dictionary_entries": int(len(model.dicts)), "dictionary_refs": int(dref),
        "nodes": len(model.nodes),
        "leaves": sum(1 for n in model.nodes if n.first_child < 0),
        "subdivided": sum(1 for n in model.nodes if n.first_child >= 0),
        "residual_nodes": sum(1 for n in model.nodes if n.kind == 2),
        "dictionary_bytes": int(len(model.dicts) * 8 * 4),
        "active_path_instructions_avg": avg_path_instr,
        "active_path_instructions_max": float(max(path_instr) if path_instr else 0.0),
        "gpu_eval_cost": float(gpu), "complexity": float(avg_path_instr + prim),
        "lip": float(max((nd.lip for nd in model.nodes), default=1.0)),
    }
    metrics.update(sizes)
    return metrics


def hard_geometry_constraints_satisfied(metrics: Dict[str, Any], cfg: EHSCConfig) -> Tuple[bool, List[str]]:
    reasons = []
    if metrics.get("surface_max", 1e9) > float(cfg.hard_surface_max) + 1e-9:
        reasons.append(f"surface_max {metrics.get('surface_max', 0):.5f} > {cfg.hard_surface_max:.5f}")
    if metrics.get("surface_rms", 1e9) > float(cfg.hard_surface_rms) + 1e-9:
        reasons.append(f"surface_rms {metrics.get('surface_rms', 0):.5f} > {cfg.hard_surface_rms:.5f}")
    if metrics.get("normal_mean_deg", 1e9) > float(cfg.hard_normal_deg) + 1e-9:
        reasons.append(f"normal {metrics.get('normal_mean_deg', 0):.2f} > {cfg.hard_normal_deg:.2f}")
    if metrics.get("topology_proxy", 1e9) > float(cfg.hard_topology_proxy) + 1e-9:
        reasons.append(f"topology_proxy {metrics.get('topology_proxy', 0):.4f} > {cfg.hard_topology_proxy:.4f}")
    return (len(reasons) == 0), reasons


def hard_constraints_satisfied(metrics: Dict[str, Any], cfg: EHSCConfig,
                               profile: str = "balanced") -> Tuple[bool, List[str]]:
    ok, reasons = hard_geometry_constraints_satisfied(metrics, cfg)
    reasons = list(reasons)
    if profile == "custom_budget" and int(cfg.custom_max_bytes) > 0:
        if metrics.get("core_bytes", 1e18) > int(cfg.custom_max_bytes):
            reasons.append(f"core_bytes {metrics.get('core_bytes')} > custom budget {cfg.custom_max_bytes}")
    return (len(reasons) == 0), reasons


def ehsc_objective(metrics: Dict[str, Any], cfg: EHSCConfig, profile: str = "balanced") -> float:
    w = PROFILES.get(profile, PROFILES["balanced"])["weights"]
    err_scale = max(1e-4, float(cfg.error_target))
    size_term = math.log1p(float(metrics.get("core_bytes", metrics.get("file_bytes", 0))) / 4096.0)
    geo_term = math.log1p(float(metrics.get("sdf_rms", 0.0)) / err_scale)
    max_term = math.log1p(float(metrics.get("surface_max", 0.0)) / err_scale)
    norm_term = float(metrics.get("normal_mean_deg", 0.0)) / 45.0
    topo_term = float(metrics.get("topology_proxy", 0.0))
    gpu_term = float(metrics.get("gpu_eval_cost", 0.0)) / 12.0
    return float(w["size"] * size_term + w["geo"] * geo_term + w["max"] * max_term +
                 w["normal"] * norm_term + w["topo"] * topo_term + w["gpu"] * gpu_term)


def prepare_ehsc_individual(ind: Individual, dataset: dict, cfg: EHSCConfig,
                            profile: str = "balanced", compute_normal: bool = True) -> Individual:
    if cfg.quantization_aware:
        ind = quantize_individual_params(ind, cfg.quant_bits, cfg.effective_quant_bits)
    ind.tree, _ = simplify_tree(ind.tree, ind.dicts, cfg.quant_bits, cfg.effective_quant_bits)
    m = ind.to_model(cfg)
    _finalize_lods_and_bounds(m)
    metrics = evaluate_model_ehsc(m, dataset, cfg, compute_normal=compute_normal)
    ind.metrics = dict(metrics)
    ind.metrics["profile"] = profile
    ok, reasons = hard_constraints_satisfied(metrics, cfg, profile)
    ind.metrics["hard_constraints_ok"] = bool(ok)
    ind.metrics["hard_constraint_reasons"] = reasons
    ind.metrics["objective"] = ehsc_objective(metrics, cfg, profile)
    ind.scalar_fitness = float(ind.metrics["objective"])
    ind.objectives_raw = np.array([
        metrics["core_bytes"], metrics["sdf_rms"], metrics["surface_max"],
        metrics["normal_mean_deg"] / 45.0, metrics["topology_proxy"],
        metrics["gpu_eval_cost"], metrics["primitives"], metrics["instructions"],
        metrics["dictionary_entries"], metrics["nodes"],
    ], dtype=np.float64)
    ind.objectives = np.array([
        math.log1p(metrics["core_bytes"] / 4096.0), math.log1p(metrics["sdf_rms"] / max(cfg.error_target, 1e-5)),
        math.log1p(metrics["surface_max"] / max(cfg.error_target, 1e-5)), metrics["normal_mean_deg"] / 45.0,
        metrics["topology_proxy"], metrics["gpu_eval_cost"] / 12.0,
        metrics["primitives"] / max(1, cfg.max_primitives), metrics["instructions"] / max(1, cfg.max_instructions),
        metrics["dictionary_entries"] / max(1, cfg.max_dictionary), math.log1p(metrics["nodes"]),
    ], dtype=np.float64)
    return ind


def pareto_front(indices: List[Individual]) -> List[Individual]:
    if not indices:
        return []
    return list(indices)


def select_profile_solutions(ind: Individual, dataset: dict, cfg: EHSCConfig,
                             profile_names: Optional[List[str]] = None,
                             compute_normal: bool = True) -> Dict[str, Any]:
    """Select independently validated threshold-feasible candidates per profile.

    Accepts either one candidate and evaluates its profiles/variants via `metrics` overrides,
    or a list wrapped as candidate dicts by `select_ehsc_profiles` below.
    """
    names = profile_names or list(cfg.profiles)
    out = {}
    base_metrics = dict(ind.metrics)
    for name in names:
        if name not in PROFILES:
            continue
        m = dict(base_metrics)
        if name == "custom_budget" and int(cfg.custom_max_bytes) > 0:
            m["profile_byte_budget"] = int(cfg.custom_max_bytes)
        ok, reasons = hard_constraints_satisfied(m, cfg, name)
        out[name] = {
            "individual": ind,
            "profile": name,
            "metrics": m,
            "feasible": bool(ok),
            "reasons": reasons,
            "objective": ehsc_objective(m, cfg, name),
        }
    return out


def select_ehsc_profiles(candidates: List[Individual], dataset: dict, cfg: EHSCConfig,
                         profile_names: Optional[List[str]] = None,
                         validation_dataset: Optional[dict] = None,
                         compute_normal: bool = True) -> Dict[str, Dict[str, Any]]:
    """Choose one candidate per EHSC profile from a candidate pool across profiles."""
    names = profile_names or list(cfg.profiles)
    procs = []
    for ind in candidates:
        # Recompute metrics on this dataset if not present/valid.
        if "core_bytes" not in ind.metrics or ind.metrics.get("samples") != len(dataset["pos"]):
            e = prepare_ehsc_individual(ind.copy(), validation_dataset or dataset, cfg, "balanced", compute_normal)
            procs.append(e)
        else:
            procs.append(ind)
    out: Dict[str, Dict[str, Any]] = {}
    used_feasible = set()
    for name in names:
        if name not in PROFILES:
            continue
        scored = []
        for idx, ind in enumerate(procs):
            m = dict(ind.metrics)
            if not cfg.validate_profiles and "validated_metrics" not in m:
                pass
            ok, reasons = hard_constraints_satisfied(m, cfg, name)
            obj = ehsc_objective(m, cfg, name)
            scored.append((0 if ok else 1, obj, idx, m, reasons))
        scored.sort(key=lambda t: (t[0], t[1]))
        if scored and scored[0][0] == 0:
            _, obj, idx, m, reasons = scored[0]
            out[name] = {"individual": procs[idx], "profile": name, "metrics": m, "feasible": True,
                         "reasons": [], "objective": obj, "fallback_used": False}
        else:
            # No candidate satisfies all constraints for this profile. Never silently accept a
            # violating candidate: choose the best geometry-feasible fallback when one exists
            # and record the unmet constraint explicitly.
            geo_feasible = [(idx, p) for idx, p in enumerate(procs)
                            if hard_geometry_constraints_satisfied(p.metrics, cfg)[0]]
            if geo_feasible:
                if name == "custom_budget":
                    idx, p = min(geo_feasible, key=lambda t: t[1].metrics.get("core_bytes", 1e18))
                else:
                    idx, p = min(geo_feasible, key=lambda t: ehsc_objective(t[1].metrics, cfg, name))
                m = dict(p.metrics)
                ok, reasons = hard_constraints_satisfied(m, cfg, name)
                obj = ehsc_objective(m, cfg, name)
                out[name] = {"individual": p, "profile": name, "metrics": m, "feasible": False,
                             "reasons": reasons, "objective": obj, "fallback_used": True,
                             "note": "hard profile constraints unmet; geometry-feasible fallback selected and reported"}
            else:
                _, obj, idx, m, reasons = scored[0]
                out[name] = {"individual": procs[idx], "profile": name, "metrics": m, "feasible": False,
                             "reasons": reasons, "objective": obj, "fallback_used": True,
                             "note": "no geometry-feasible candidate available; lowest-objective candidate marked infeasible"}
    return out

# ---------------------------------------------------------------------------
# Composite dictionary extraction, transforms, canonicalization and pruning
# ---------------------------------------------------------------------------
def _template_transform(node) -> Optional[Tuple[Any, np.ndarray, float]]:
    if _expr_contains_forbidden(node, forbid_poly=True, forbid_dict=True, forbid_local_poly=True):
        return None
    prims = [n for n, _ in iter_nodes(node) if isinstance(n, PrimitiveNode)]
    if not prims:
        return None
    centers = np.asarray([p.center for p in prims], dtype=np.float64)
    c = centers.mean(axis=0)
    # Bounding radius includes primitive centers and shape/scale extents.
    r = 0.0
    for p, pc in zip(prims, centers):
        sc = np.maximum(np.abs(p.scale), 1e-4)
        sh = np.abs(p.shape[:3])
        ext = float(np.max(sh * sc)) if np.any(sh) else 0.05 * float(np.max(sc))
        r = max(r, float(np.linalg.norm(pc - c)) + max(ext, 0.03))
    s = max(r * 1.15, 0.05)
    return _node_to_template(node, c, s), c, s


def _node_to_template(n, c: np.ndarray, s: float):
    if isinstance(n, PrimitiveNode):
        p = n.copy()
        p.center = (n.center - c) / s
        p.scale = n.scale / s
        p.bias = float(n.bias) / s
        return p
    if isinstance(n, OperatorNode):
        left = _node_to_template(n.left, c, s)
        right = _node_to_template(n.right, c, s)
        k = float(n.k) / s if n.op in (OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT, OP_SMOOTH_SUBTRACT) else float(n.k)
        return OperatorNode(n.op, left, right, k)
    raise ValueError("forbidden node in template conversion")


def _template_signature(node, quant_bits: int = 16, effective_bits: Optional[int] = None) -> Optional[str]:
    tf = _template_transform(node)
    if tf is None:
        return None
    root, _, _ = tf
    return _node_signature(root, [], quant_bits, effective_bits)


def _replace_with_dict_refs(node, target_sig: str, dict_index: int, quant_bits: int, effective_bits,
                            allow_root: bool = False, is_root: bool = False):
    """Top-down replacement of all subtrees whose normalized-template signature matches."""
    if not isinstance(node, PrimitiveNode):  # single primitives are not composite subtrees
        tf = _template_transform(node)
        if tf is not None:
            root, c, s = tf
            if _node_signature(root, [], quant_bits, effective_bits) == target_sig:
                return DictRefNode(dict_index, c, np.array([0.0, 0.0, 0.0, 1.0]),
                                   np.array([s, s, s]), 1.0, 0.0, 0, np.zeros(4)), 1
    if isinstance(node, OperatorNode):
        l, cl = _replace_with_dict_refs(node.left, target_sig, dict_index, quant_bits, effective_bits)
        r, cr = _replace_with_dict_refs(node.right, target_sig, dict_index, quant_bits, effective_bits)
        return OperatorNode(node.op, l, r, node.k), cl + cr
    return node.copy(), 0


def _dict_ref_to_index(node, remap: Dict[int, int]):
    if isinstance(node, OperatorNode):
        return OperatorNode(node.op, _dict_ref_to_index(node.left, remap), _dict_ref_to_index(node.right, remap), node.k)
    if isinstance(node, (DictRefNode, LocalPolyDictNode)):
        nn = node.copy(); nn.dict_index = int(remap.get(nn.dict_index, nn.dict_index)); return nn
    return node.copy()


def merge_duplicate_dictionary_entries(ind: Individual, quant_bits: int = 16, effective_bits=None) -> int:
    """Merge dictionary entries with identical kind + canonical template signature; remap refs."""
    if len(ind.dicts) < 2:
        return 0
    remap: Dict[int, int] = {}
    kept: List[dict] = []
    key_to_idx: Dict[str, int] = {}
    for i, ent in enumerate(ind.dicts):
        tr = ent.get("tree")
        key = _dict_key(ent, quant_bits, effective_bits) if tr is not None else f"empty:{i}"
        if key in key_to_idx:
            remap[i] = key_to_idx[key]
        else:
            remap[i] = len(kept)
            key_to_idx[key] = len(kept)
            kept.append(copy.deepcopy(ent))
    if len(kept) == len(ind.dicts):
        return 0
    ind.tree = ExprTree(_dict_ref_to_index(ind.tree.root, remap))
    for nd in ind.nodes:
        if nd.tree is not None:
            nd.tree = ExprTree(_dict_ref_to_index(nd.tree.root, remap))
    ind.dicts = kept
    # refresh usage
    counts: Dict[int, int] = {}
    for tree in [ind.tree] + [nd.tree for nd in ind.nodes if nd.tree is not None]:
        for n, _ in iter_nodes(tree.root):
            if isinstance(n, (DictRefNode, LocalPolyDictNode)):
                counts[n.dict_index] = counts.get(n.dict_index, 0) + 1
    for i, ent in enumerate(ind.dicts):
        ent["usage"] = int(counts.get(i, 0))
    return len(remap) - len(kept) + 0


def prune_dictionary_cost_aware(ind: Individual, cfg: EHSCConfig) -> int:
    """Remove unused entries and merge duplicates; returns number of entries removed."""
    if not ind.dicts:
        return 0
    before = len(ind.dicts)
    merge_duplicate_dictionary_entries(ind, cfg.quant_bits, cfg.effective_quant_bits)
    counts: Dict[int, int] = {}
    for tree in [ind.tree] + [nd.tree for nd in ind.nodes if nd.tree is not None]:
        for n, _ in iter_nodes(tree.root):
            if isinstance(n, (DictRefNode, LocalPolyDictNode)):
                counts[n.dict_index] = counts.get(n.dict_index, 0) + 1
    keep_idx = [i for i in range(len(ind.dicts)) if counts.get(i, 0) > 0]
    if len(keep_idx) == len(ind.dicts):
        for i, ent in enumerate(ind.dicts):
            ent["usage"] = int(counts.get(i, 0))
        return before - len(ind.dicts)
    remap = {old: new for new, old in enumerate(keep_idx)}
    kept = []
    for old in keep_idx:
        ent = copy.deepcopy(ind.dicts[old]); ent["id"] = len(kept); ent["usage"] = int(counts.get(old, 0))
        kept.append(ent)
    ind.tree = ExprTree(_dict_ref_to_index(ind.tree.root, remap))
    for nd in ind.nodes:
        if nd.tree is not None:
            nd.tree = ExprTree(_dict_ref_to_index(nd.tree.root, remap))
    ind.dicts = kept
    return before - len(ind.dicts)


def _collect_composite_candidates(ind: Individual, cfg: EHSCConfig) -> Dict[str, Dict[str, Any]]:
    """Collect repeated canonicalizable composite subtrees across root and residual trees."""
    groups: Dict[str, Dict[str, Any]] = {}
    trees: List[Tuple[str, ExprTree]] = [("root", ind.tree)]
    # nodes[0] is the root node mirror of ind.tree; do not count it twice.
    for ni, nd in enumerate(ind.nodes):
        if ni == 0:
            continue
        if nd.kind != 1 and nd.tree is not None:
            trees.append((f"node{ni}", nd.tree))
    for tname, tree in trees:
        for n, path in iter_nodes(tree.root):
            if isinstance(n, PrimitiveNode):
                continue
            if _expr_contains_forbidden(n, forbid_poly=True, forbid_dict=True, forbid_local_poly=True):
                continue
            ic = count_instructions(n)
            if ic < 2 or ic > min(32, cfg.max_instructions):
                continue
            tf = _template_transform(n)
            if tf is None:
                continue
            troot, c, s = tf
            sig = _node_signature(troot, [], cfg.quant_bits, cfg.effective_quant_bits)
            g = groups.setdefault(sig, {"count": 0, "template": None, "center": c, "scale": s,
                                        "instructions": ic, "signature": sig, "uses": []})
            g["count"] += 1
            g["uses"].append((tname, path))
            if g["template"] is None:
                g["template"] = troot
                g["center"] = c; g["scale"] = s
    return groups


def apply_composite_dictionary(ind: Individual, dataset: dict, cfg: EHSCConfig,
                               profile: str = "balanced", min_uses: int = 2,
                               max_entries: Optional[int] = None) -> Tuple[Individual, Dict[str, Any]]:
    """Discover repeated composite subtrees and apply only cost-positive entries."""
    if not cfg.enable_composite_dictionary or len(ind.dicts) >= cfg.max_dictionary:
        return ind, {"applied": 0, "entries": [], "bytes_saved": 0}
    cur = ind.copy()
    cur = prepare_ehsc_individual(cur, dataset, cfg, profile, compute_normal=False)
    base_core = int(cur.metrics.get("core_bytes", 0))
    applied_entries = []
    max_new = cfg.max_dictionary - len(cur.dicts) if max_entries is None else min(max_entries, cfg.max_dictionary - len(cur.dicts))
    for _ in range(max_new):
        groups = _collect_composite_candidates(cur, cfg)
        cands = [g for g in groups.values() if g["count"] >= min_uses and g["template"] is not None]
        if not cands:
            break
        # Prefer raw byte savings potential, then usage.
        cands.sort(key=lambda g: (-(g["count"] - 1) * (g["instructions"] * 16 + 48), -g["count"], g["instructions"]))
        accepted = False
        for g in cands:
            di = len(cur.dicts)
            tmpl = g["template"]
            entry = {
                "id": di, "kind": 1, "flags": 0, "version": 1,
                "tree": ExprTree(copy.deepcopy(tmpl)),
                "radius": float(g["scale"]), "error": 0.0, "lip": 2.0,
                "usage": int(g["count"]), "complexity": int(g["instructions"]),
                "structural_hash": g["signature"], "canonical": True,
            }
            trial = cur.copy()
            trial.dicts = copy.deepcopy(cur.dicts) + [entry]
            target_sig = g["signature"]
            new_root, croot = _replace_with_dict_refs(trial.tree.root, target_sig, di, cfg.quant_bits, cfg.effective_quant_bits)
            trial.tree = ExprTree(new_root)
            total_refs = croot
            # Keep root node mirror synchronized without double-counting its references.
            for ni, nd in enumerate(trial.nodes):
                if ni == 0:
                    nd.tree = trial.tree.copy()
                    continue
                if nd.kind != 1 and nd.tree is not None:
                    tr, cc = _replace_with_dict_refs(nd.tree.root, target_sig, di, cfg.quant_bits, cfg.effective_quant_bits)
                    nd.tree = ExprTree(tr); total_refs += cc
            if total_refs < 1:
                continue
            if total_refs < min_uses:
                continue
            trial = prepare_ehsc_individual(trial, dataset, cfg, profile, compute_normal=False)
            old_m = cur.metrics; new_m = trial.metrics
            bytes_saved = int(old_m.get("core_bytes", 0)) - int(new_m.get("core_bytes", 0))
            err_ok = (new_m.get("surface_max", 1e9) <= old_m.get("surface_max", 1e9) * 1.06 + 2e-4 and
                      new_m.get("sdf_rms", 1e9) <= old_m.get("sdf_rms", 1e9) * 1.06 + 1e-4 and
                      hard_constraints_satisfied(new_m, cfg, profile)[0])
            if bytes_saved >= 1 and err_ok:
                cur = trial
                cur.dicts[-1]["usage"] = int(total_refs)
                applied_entries.append({"signature": g["signature"], "uses": int(total_refs),
                                        "instructions": int(g["instructions"]), "bytes_saved": bytes_saved})
                accepted = True
                break
        if not accepted:
            break
    prune_dictionary_cost_aware(cur, cfg)
    final_core = int(cur.metrics.get("core_bytes", base_core))
    return cur, {"applied": len(applied_entries), "entries": applied_entries,
                 "bytes_saved": int(base_core - final_core), "base_core_bytes": base_core,
                 "final_core_bytes": final_core}


# ---------------------------------------------------------------------------
# Residual polynomial template compression (compact OP_POLY_DICT references)
# ---------------------------------------------------------------------------
def compress_residual_templates(ind: Individual, dataset: dict, cfg: EHSCConfig,
                                profile: str = "balanced", max_templates: int = 12,
                                max_error_factor: float = 1.08) -> Tuple[Individual, Dict[str, Any]]:
    """Cluster normalized residual polynomials into shared dictionary templates."""
    if not cfg.enable_residual_templates:
        return ind, {"templates": 0, "converted_nodes": 0, "bytes_saved": 0}
    cur = ind.copy()
    cur = prepare_ehsc_individual(cur, dataset, cfg, profile, compute_normal=False)
    base_core = int(cur.metrics.get("core_bytes", 0))
    base_info = {"templates": 0, "converted_nodes": 0, "bytes_saved": 0}
    # Gather direct polynomial residual nodes (kind 2 and root Poly tree) not already template refs.
    poly_nodes = []
    for ni, nd in enumerate(cur.nodes):
        if nd.kind == 1 or nd.tree is None:
            continue
        if isinstance(nd.tree.root, PolyNode):
            c = np.asarray(nd.tree.root.coeffs, dtype=np.float64)
            if np.count_nonzero(np.abs(c) > 1e-9) == 0:
                continue
            # Normalize vector for clustering while ignoring constant offset via bias.
            nz = c.copy(); nz[0] = 0.0
            norm = float(np.linalg.norm(nz))
            if norm < 1e-8:
                continue
            poly_nodes.append((ni, c, nz / norm))
    if len(poly_nodes) < 4:
        return cur, base_info
    # Deterministic greedy clustering of normalized nonconstant coefficient shapes.
    clusters: List[Dict[str, Any]] = []
    for ni, c, v in poly_nodes:
        best = None; best_dot = -1e9
        for cl in clusters:
            dot = float(np.dot(cl["dir"], v))
            if dot > best_dot:
                best = cl; best_dot = dot
        if best is not None and best_dot >= 0.985:
            best["nodes"].append((ni, c))
            # Running average direction normalized.
            d = best["dir"] + v; nrm = np.linalg.norm(d)
            if nrm > 1e-9:
                best["dir"] = d / nrm
        else:
            clusters.append({"dir": v.copy(), "nodes": [(ni, c)]})
    # Sort clusters by usage; create templates with break-even cost check.
    clusters.sort(key=lambda cl: (-len(cl["nodes"]), -sum(float(np.linalg.norm(c[1:])) for _, c in cl["nodes"])))
    applied_templates = []
    converted_total = 0
    for cl in clusters:
        if len(applied_templates) >= max_templates:
            break
        if len(cl["nodes"]) < 4:
            continue
        # Build representative polynomial: mean of coefficients scaled by cluster direction energy.
        cs = np.asarray([c for _, c in cl["nodes"]], dtype=np.float64)
        tmpl = cs.mean(axis=0)
        tmpl[0] = 0.0  # constant handled by normalized bias
        # Quantize template coefficients to model precision.
        tmpl_q = np.asarray([_quant_half(x, cfg.effective_quant_bits) if cfg.quant_bits != 32
                             else _quant_f32(x, cfg.effective_quant_bits) for x in tmpl], dtype=np.float64)
        if np.linalg.norm(tmpl_q) < 1e-8:
            continue
        di = len(cur.dicts)
        entry = {"id": di, "kind": 2, "flags": 0, "version": 1,
                 "tree": ExprTree(PolyNode(tmpl_q)), "radius": 1.0, "error": 0.0,
                 "lip": 1.0, "usage": 0, "complexity": 1, "canonical": True}
        trial = cur.copy()
        trial.dicts = copy.deepcopy(cur.dicts) + [entry]
        # Fit scale and normalized bias for each cluster member from original coefficients:
        # residual = half*poly(c,u) ~= half*(scale*poly(tmpl,u)+bias)
        denom = float(np.dot(tmpl_q[1:], tmpl_q[1:]))
        count = 0
        for ni, c in cl["nodes"]:
            if ni >= len(trial.nodes) or trial.nodes[ni].tree is None:
                continue
            nd = trial.nodes[ni]
            if not isinstance(nd.tree.root, PolyNode):
                continue
            scale = float(np.dot(c[1:], tmpl_q[1:]) / max(denom, 1e-12))
            if not math.isfinite(scale) or abs(scale) < 1e-4:
                continue
            bias = float(c[0] - scale * tmpl_q[0])
            # Quantize instruction f32 scale/bias.
            scale = _quant_f32(scale, cfg.effective_quant_bits)
            bias = _quant_f32(bias, cfg.effective_quant_bits)
            nd.tree = ExprTree(LocalPolyDictNode(di, scale, bias))
            count += 1
        if count < 4:
            continue
        trial.dicts[-1]["usage"] = int(count)
        trial = prepare_ehsc_individual(trial, dataset, cfg, profile, compute_normal=False)
        old_m = cur.metrics; new_m = trial.metrics
        err_ok = (new_m.get("surface_max", 1e9) <= max(old_m.get("surface_max", 1e9) * max_error_factor, old_m.get("surface_max", 1e9) + 2e-4) and
                  new_m.get("sdf_rms", 1e9) <= old_m.get("sdf_rms", 1e9) * max_error_factor + 2e-4 and
                  hard_constraints_satisfied(new_m, cfg, profile)[0])
        bytes_saved = int(old_m.get("core_bytes", 0)) - int(new_m.get("core_bytes", 0))
        if err_ok and bytes_saved >= 1:
            cur = trial
            applied_templates.append({"dict_index": di, "uses": int(count), "bytes_saved": bytes_saved})
            converted_total += count
            # Prevent reusing indices invalidated? dicts appended, okay.
    if applied_templates:
        prune_dictionary_cost_aware(cur, cfg)
        cur = prepare_ehsc_individual(cur, dataset, cfg, profile, compute_normal=False)
    final_core = int(cur.metrics.get("core_bytes", base_core))
    return cur, {"templates": len(applied_templates), "converted_nodes": converted_total,
                 "bytes_saved": int(base_core - final_core), "details": applied_templates}

# ---------------------------------------------------------------------------
# Adaptive mixed dataset generation
# ---------------------------------------------------------------------------
def _surface_points(mesh, bvh: TriangleBVH, n: int, rng: np.random.Generator):
    return bvh.sample_surface(int(n), rng)


def generate_ehsc_dataset(mesh, bvh: TriangleBVH, samples: int = 1400, seed: int = 42,
                          root_half: float = 0.62, weights: Optional[Dict[str, float]] = None,
                          feedback_points: Optional[np.ndarray] = None,
                          near_band: float = 0.085) -> dict:
    """Deterministic mixed EHSC dataset including curvature/thin/sharp/error/CSG/uncertain samples."""
    rng = np.random.default_rng(int(seed))
    samples = max(32, int(samples))
    w = dict(weights or EHSCConfig().sampling_weights)
    cats = ["uniform", "surface", "near", "curvature", "thin", "sharp", "high_error", "intersection", "uncertain"]
    wsum = sum(max(0.0, float(w.get(k, 0.0))) for k in cats)
    if wsum <= 0:
        w = {k: 1.0 for k in cats}; wsum = float(len(cats))
    counts = {k: int(round(samples * max(0.0, float(w.get(k, 0.0))) / wsum)) for k in cats}
    # Adjust rounding to exact sample count.
    diff = samples - sum(counts.values())
    if diff != 0:
        k = max(cats, key=lambda x: counts[x])
        counts[k] += diff
    parts_pts, parts_strat, parts_curv = [], [], []
    tri = mesh.triangles
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    edge0 = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
    edge1 = np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)
    edge2 = np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)
    curvature_tri = np.maximum(edge0, np.maximum(edge1, edge2)) / np.maximum(edge0 + edge1 + edge2, 1e-9)
    cdf_curv = np.cumsum(curvature_tri); cdf_curv /= max(cdf_curv[-1], 1e-12)
    def add(pts, sid, curv=None):
        if len(pts) == 0:
            return
        parts_pts.append(np.asarray(pts, dtype=np.float64))
        parts_strat.append(np.full(len(pts), int(sid), dtype=np.int8))
        parts_curv.append(np.asarray(curv if curv is not None else np.zeros(len(pts)), dtype=np.float32))
    n = counts["uniform"]
    if n:
        # Solid-volume supervision: equal interior and exterior samples from oversampled
        # uniform candidates rather than raw uniform draws that are mostly exterior.
        vol_pts, _ = _sample_balanced_volume(bvh, n, root_half, rng)
        add(vol_pts, 0)
    for cat, sid in (("surface", 1), ("near", 2), ("thin", 4)):
        n = counts[cat]
        if not n:
            continue
        sp, sn, _ = _surface_points(mesh, bvh, n, rng)
        if cat == "surface":
            add(sp, sid)
        elif cat == "near":
            offs = rng.uniform(-near_band, near_band, (n, 1)) * rng.choice([-1.0, 1.0], (n, 1))
            add(sp + sn * offs, sid)
        else:
            offs = rng.uniform(-near_band * 0.55, near_band * 0.55, (n, 1))
            add(sp + sn * offs, sid, np.ones(n))
    n = counts["curvature"]
    if n:
        tids = np.clip(np.searchsorted(cdf_curv, rng.random(n), side="right"), 0, len(tri) - 1)
        r1 = np.sqrt(rng.random(n)); r2 = rng.random(n)
        w0 = 1.0 - r1; w1 = r1 * (1.0 - r2); w2 = r1 * r2
        hp = tri[tids, 0] * w0[:, None] + tri[tids, 1] * w1[:, None] + tri[tids, 2] * w2[:, None]
        hp = hp + mesh.normals[tids] * rng.uniform(-near_band * 0.4, near_band * 0.4, (n, 1))
        add(hp, 3, curvature_tri[tids])
    n = counts["sharp"]
    if n:
        # Points near triangle edges/vertices (sharp features) with small normal offsets.
        sp, sn, st = _surface_points(mesh, bvh, n, rng)
        t = tri[st]
        e01 = np.linalg.norm(t[:, 1] - t[:, 0], axis=1)
        e12 = np.linalg.norm(t[:, 2] - t[:, 1], axis=1)
        e20 = np.linalg.norm(t[:, 0] - t[:, 2], axis=1)
        pick = np.argmax(np.stack([e01, e12, e20], axis=1), axis=1)
        ab = np.where((pick == 0)[:, None], t[:, 1] - t[:, 0],
                      np.where((pick == 1)[:, None], t[:, 2] - t[:, 1], t[:, 0] - t[:, 2]))
        a = np.where((pick == 0)[:, None], t[:, 0], np.where((pick == 1)[:, None], t[:, 1], t[:, 2]))
        u = rng.random((n, 1))
        ep = a + ab * u
        ep = ep + mesh.normals[st] * rng.uniform(-0.02, 0.02, (n, 1))
        add(ep, 5, np.ones(n))
    n = counts["high_error"]
    if n:
        if feedback_points is not None and len(feedback_points) > 0:
            fp = np.asarray(feedback_points, dtype=np.float64)
            take = max(1, min(n, len(fp)))
            idx = np.linspace(0, len(fp) - 1, take).astype(int)
            pts = fp[idx] + rng.normal(0, 0.008, (take, 3))
        else:
            sp, sn, _ = _surface_points(mesh, bvh, n, rng)
            pts = sp + sn * rng.uniform(-0.025, 0.025, (n, 1))
        add(pts, 6, np.ones(len(pts)))
    n = counts["intersection"]
    if n:
        # Points near the zero set with perturbation across the local surface; represent
        # ambiguous CSG/surface intersections. When feedback data exists, prefer high-curvature/error
        # regions; otherwise surface-edge neighborhoods.
        sp, sn, _ = _surface_points(mesh, bvh, n, rng)
        pts = sp + sn * rng.uniform(-near_band * 0.25, near_band * 0.25, (n, 1))
        add(pts, 7, np.ones(n))
    n = counts["uncertain"]
    if n:
        sp, sn, _ = _surface_points(mesh, bvh, n, rng)
        # small jitter across zero crossing increases parity/sign ambiguity
        pts = sp + sn * rng.uniform(-0.004, 0.004, (n, 1)) + rng.normal(0, 0.002, (n, 3))
        add(pts, 8, np.ones(n))
    pts = np.concatenate(parts_pts, axis=0)
    strat = np.concatenate(parts_strat, axis=0)
    curv = np.concatenate(parts_curv, axis=0)
    # Deterministic permutation preserve mixed order.
    perm = rng.permutation(len(pts))
    pts = pts[perm]; strat = strat[perm]; curv = curv[perm]
    signed, info = bvh.signed_distance(pts)
    normals = info["normals"].copy()
    cls = np.where(signed < -1e-7, -1, np.where(signed > 1e-7, 1, 0)).astype(np.int8)
    prox = np.abs(signed)
    raw_importance = (0.35 + 1.8 * np.exp(-(prox / max(near_band, 1e-3)) ** 2) +
                      0.25 * (strat == 2) + 0.2 * (strat == 4) + 0.15 * ((strat == 5) | (strat == 7) | (strat == 8)))
    # Preserve explicit solid-volume mass share (35%) alongside surface/near-surface samples.
    importance = np.maximum(raw_importance, 1e-6).astype(np.float64)
    vol_mask = strat == 0
    if np.any(vol_mask) and np.any(~vol_mask):
        Ntot = float(len(pts))
        importance[vol_mask] *= (0.35 * Ntot) / max(float(np.sum(importance[vol_mask])), 1e-9)
        importance[~vol_mask] *= (0.65 * Ntot) / max(float(np.sum(importance[~vol_mask])), 1e-9)
    region = np.floor((pts + root_half) / (2.0 * root_half) * 4.0).astype(np.int32)
    region = np.clip(region, 0, 3)
    region_id = region[:, 0] + 4 * (region[:, 1] + 4 * region[:, 2])
    return {
        "pos": pts.astype(np.float32), "ref": signed.astype(np.float32),
        "normal": normals.astype(np.float32), "proximity": prox.astype(np.float32),
        "inside": info["inside"].astype(np.int8), "classification": cls,
        "region": region_id.astype(np.int32), "curvature": curv.astype(np.float32),
        "weight": importance.astype(np.float32), "strategy": strat, "confidence": info["confidence"].astype(np.float32),
        "root_half": np.float32(root_half), "sample_count": np.int32(len(pts)),
        "solid_weight_fraction": np.float32(float(np.sum(importance[vol_mask]) / max(float(np.sum(importance)), 1e-9))),
        "method": np.array("ehsc-mixed-exact-triangle-closest+3ray-majority-parity+balanced-solid-surface"),
        "seed": np.int32(seed),
        "strategy_counts": np.array([int(np.sum(strat == i)) for i in range(9)], dtype=np.int32),
    }


def adaptive_feedback_points(dataset: dict, model: SDFModel, cfg: EHSCConfig,
                             max_points: int = 160, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Select poorly approximated training-region points for the adaptive sampling loop."""
    rng = rng or np.random.default_rng(cfg.seed + 333)
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    if len(pos) == 0 or model is None:
        return np.zeros((0, 3), dtype=np.float64)
    pred = model.evaluate(pos, terms=2)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    err = np.abs(pred - ref)
    prox = np.asarray(dataset.get("proximity", np.abs(ref)), dtype=np.float64)
    score = err * (2.0 + 3.0 * np.exp(-(prox / max(0.05, 0.08 * cfg.root_half)) ** 2))
    order = np.argsort(score)[::-1]
    take = min(len(order), max(16, int(max_points)))
    chosen = order[:take]
    # Add local jitter around worst points to improve coverage.
    jitter = rng.normal(0.0, 0.004, (int(max_points // 3), 3))
    base = pos[chosen[:max(1, min(len(chosen), int(max_points) - len(jitter)))]]
    return np.concatenate([base, base[:len(jitter)] + jitter[:len(base)]], axis=0)[:max_points]


# ---------------------------------------------------------------------------
# Symmetry and repetition discovery
# ---------------------------------------------------------------------------
def _nearest_point_distances(points: np.ndarray, ref: np.ndarray) -> np.ndarray:
    out = np.zeros(len(points), dtype=np.float64)
    for i in range(0, len(points), 64):
        q = points[i:i + 64]
        d2 = ((q[:, None, :] - ref[None, :, :]) ** 2).sum(axis=2)
        out[i:i + 64] = np.sqrt(np.min(d2, axis=1))
    return out


def _rot_axis_points(points: np.ndarray, axis: int, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    out = points.copy()
    if axis == 0:
        out[:, 1] = c * points[:, 1] - s * points[:, 2]; out[:, 2] = s * points[:, 1] + c * points[:, 2]
    elif axis == 1:
        out[:, 0] = c * points[:, 0] + s * points[:, 2]; out[:, 2] = -s * points[:, 0] + c * points[:, 2]
    else:
        out[:, 0] = c * points[:, 0] - s * points[:, 1]; out[:, 1] = s * points[:, 0] + c * points[:, 1]
    return out


def _symmetry_candidates(mode: str, axis: int, order: int = 2, period: float = 0.0,
                         offset: float = 0.0, center: Optional[np.ndarray] = None):
    if mode == "mirror":
        return {"axis": axis, "offset": offset}
    if mode == "rotation":
        return {"axis": axis, "order": order, "center": None if center is None else center.tolist()}
    if mode == "repetition":
        return {"axis": axis, "period": period}
    if mode == "radial":
        return {"axis": axis, "order": order}
    return {}


def _transform_for_symmetry(points: np.ndarray, mode: str, cand: Dict[str, Any]) -> np.ndarray:
    q = np.asarray(points, dtype=np.float64).copy()
    axis = int(cand.get("axis", 0))
    if mode == "mirror":
        plane = float(cand.get("offset", 0.0))
        q[:, axis] = 2.0 * plane - q[:, axis]
        return q
    if mode == "rotation":
        center = np.asarray(cand.get("center", [0.0, 0.0, 0.0]), dtype=np.float64)
        return _rot_axis_points(q - center, axis, 2.0 * math.pi / max(1, int(cand.get("order", 2)))) + center
    if mode == "repetition":
        period = float(cand.get("period", 0.0))
        q[:, axis] += period
        return q
    if mode == "radial":
        return q
    return q


def detect_symmetry_point_cloud(points: np.ndarray, threshold: float = 0.025) -> Dict[str, Any]:
    """Deterministic symmetry/repetition detection on a discrete point cloud.

    For continuous mesh surfaces, `detect_symmetry_ehsc` uses exact BVH signed-distance
    queries instead; this point-cloud path is used for tests and for pre-sampled geometry.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 16:
        return {"mirror": [], "rotation": [], "repetition": [], "radial": []}
    rng = np.random.default_rng(12345)
    if len(pts) > 256:
        pts = pts[rng.choice(len(pts), 256, replace=False)]
    pts0 = pts - np.mean(pts, axis=0)
    center = np.mean(pts, axis=0)
    # Estimate point spacing so discrete clouds can still be recognized as symmetric.
    nn = _nearest_point_distances(pts, pts)
    spacing = float(np.median(nn[nn > 1e-9])) if np.any(nn > 1e-9) else 0.0
    tol = max(float(threshold), 1.35 * spacing)
    res: Dict[str, Any] = {"mirror": [], "rotation": [], "repetition": [], "radial": []}
    for axis in range(3):
        q = pts.copy(); q[:, axis] = -q[:, axis]
        d = _nearest_point_distances(q, pts)
        err = float(np.mean(d)); mx = float(np.max(d))
        if err <= tol and mx <= tol * 2.5:
            res["mirror"].append({"axis": axis, "offset": 0.0, "error": err, "max_error": mx, "accepted": True})
        box_center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
        for order in (2, 3, 4, 6):
            best_rot = None
            for ctest in (np.zeros(3), center, box_center):
                q = _rot_axis_points(pts - ctest, axis, 2.0 * math.pi / order) + ctest
                d = _nearest_point_distances(q, pts)
                err = float(np.mean(d)); mx = float(np.max(d))
                if best_rot is None or err < best_rot[0]:
                    best_rot = (err, mx, ctest)
            err, mx, ctest = best_rot
            if err <= tol and mx <= tol * 2.5:
                res["rotation"].append({"axis": axis, "order": order, "error": err, "max_error": mx,
                                        "center": ctest.tolist(), "accepted": True})
                res["radial"].append({"axis": axis, "order": order, "error": err, "accepted": True})
    # Translation repetition: derive high-frequency candidate periods from coordinate differences.
    ext = np.maximum(pts.max(axis=0) - pts.min(axis=0), 1e-6)
    for axis in range(3):
        coord = np.sort(pts[:, axis])
        diffs = []
        for i in range(len(coord)):
            for j in range(i + 1, len(coord)):
                dv = coord[j] - coord[i]
                if dv > max(0.05, 0.08 * ext[axis]):
                    diffs.append(round(float(dv), 4))
        cand_periods = []
        if diffs:
            vals, cnt = np.unique(np.asarray(diffs), return_counts=True)
            order_idx = np.argsort(cnt)[::-1]
            for idx in order_idx[:10]:
                p = float(vals[idx])
                if all(abs(p - q) > 0.02 for q in cand_periods):
                    cand_periods.append(p)
        # Always include extent fractions as fallbacks.
        for k in (2, 3, 4):
            p = float(ext[axis] / k)
            if all(abs(p - q) > 0.02 for q in cand_periods):
                cand_periods.append(p)
        found = False
        for period in cand_periods[:14]:
            if period < 0.05:
                continue
            for sign in (-1.0, 1.0):
                q = pts.copy(); q[:, axis] += sign * period
                in_extent = (q[:, axis] >= pts[:, axis].min() - 1e-6) & (q[:, axis] <= pts[:, axis].max() + 1e-6)
                if np.count_nonzero(in_extent) < max(8, len(pts) // 4):
                    continue
                d = _nearest_point_distances(q[in_extent], pts)
                err = float(np.mean(d))
                if err <= tol * 1.15:
                    res["repetition"].append({"axis": axis, "period": float(period), "sign": sign,
                                              "error": err, "accepted": True, "period_candidates": cand_periods[:4]})
                    found = True
                    break
            if found:
                break
    return res


def detect_symmetry_ehsc(dataset: dict, bvh: Optional[TriangleBVH] = None,
                         cfg: Optional[EHSCConfig] = None) -> Dict[str, Any]:
    """Detect symmetry/repetition; exact BVH signed-distance scoring in one batched query."""
    threshold = float(cfg.symmetry_threshold) if cfg is not None else 0.025
    root_half = float(dataset.get("root_half", 0.62))
    surf = None
    if bvh is not None:
        try:
            sp, _, _ = bvh.sample_surface(48, np.random.default_rng(77))
            surf = np.asarray(sp, dtype=np.float64)
        except Exception:
            surf = None
    if surf is None:
        prox = np.asarray(dataset.get("proximity", np.abs(np.asarray(dataset["ref"], dtype=np.float64))))
        pos = np.asarray(dataset["pos"], dtype=np.float64)
        surf = pos[prox < max(0.04, 0.06 * root_half)]
        if len(surf) > 512:
            surf = surf[np.random.default_rng(99).choice(len(surf), 512, replace=False)]
        out = detect_symmetry_point_cloud(surf, threshold=threshold)
        out["method"] = "point-cloud-nearest"
        out["threshold"] = threshold
        out["accepted_mirror"] = len(out["mirror"]) > 0
        out["accepted_rotation"] = len(out["rotation"]) > 0
        out["accepted_repetition"] = len(out["repetition"]) > 0
        return out
    out: Dict[str, Any] = {"mirror": [], "rotation": [], "repetition": [], "radial": []}
    center = surf.mean(axis=0)
    box_center = 0.5 * (surf.min(axis=0) + surf.max(axis=0))
    candidates = []
    # Mirror planes.
    for axis in range(3):
        q = surf.copy(); q[:, axis] = -q[:, axis]
        candidates.append(("mirror", {"axis": axis, "offset": 0.0}, q, np.ones(len(q), dtype=bool)))
    # Rotational symmetry around origin, centroid and bounding-box center.
    for axis in range(3):
        for order in (2, 3, 4, 6):
            for ctest in (np.zeros(3), center, box_center):
                q = _rot_axis_points(surf - ctest, axis, 2.0 * math.pi / order) + ctest
                candidates.append(("rotation", {"axis": axis, "order": order, "center": ctest.tolist()},
                                   q, np.ones(len(q), dtype=bool)))
    # Axial repetition candidates from extent fractions.
    ext = np.maximum(surf.max(axis=0) - surf.min(axis=0), 1e-6)
    for axis in range(3):
        for k in (2, 3, 4):
            period = float(ext[axis] / k)
            if period < 0.05:
                continue
            for sign in (-1.0, 1.0):
                q = surf.copy(); q[:, axis] += sign * period
                inside = (q[:, axis] >= surf[:, axis].min() - 1e-6) & (q[:, axis] <= surf[:, axis].max() + 1e-6)
                if np.count_nonzero(inside) >= max(8, len(surf) // 4):
                    candidates.append(("repetition", {"axis": axis, "period": period, "sign": sign,
                                                      "in_extent": inside},
                                       q, inside))
    # One batched exact query covers every candidate; result slices are deterministic.
    all_pts = np.concatenate([c[2][c[3]] for c in candidates], axis=0)
    try:
        sd_all, _ = bvh.signed_distance(all_pts)
        abs_all = np.abs(np.asarray(sd_all, dtype=np.float64))
    except Exception:
        abs_all = np.full(len(all_pts), 1e9)
    off = 0
    for mode, cand, q, mask in candidates:
        n = int(np.count_nonzero(mask))
        vals = abs_all[off:off + n]; off += n
        err = float(np.mean(vals)) if n else 1e9
        mx = float(np.max(vals)) if n else 1e9
        if mode == "mirror":
            if err <= threshold and mx <= threshold * 2.5:
                out["mirror"].append({**cand, "error": err, "max_error": mx, "accepted": True})
        elif mode == "rotation":
            if err <= threshold and mx <= threshold * 2.5:
                out["rotation"].append({**cand, "error": err, "max_error": mx, "accepted": True})
                out["radial"].append({"axis": cand["axis"], "order": cand["order"], "error": err, "accepted": True})
        else:
            if err <= threshold * 1.25:
                cc = {k: v for k, v in cand.items() if k != "in_extent"}
                out["repetition"].append({**cc, "error": err, "max_error": mx, "accepted": True})
    # Deduplicate accepted repetition candidates by (axis, period, sign).
    seen = set(); uniq_rep = []
    for rep in out["repetition"]:
        key = (rep.get("axis"), round(float(rep.get("period", 0)), 5), rep.get("sign"))
        if key in seen:
            continue
        seen.add(key); uniq_rep.append(rep)
    out["repetition"] = uniq_rep
    out["method"] = "exact-bvh-surface-signed-distance-batched"
    out["threshold"] = threshold
    out["accepted_mirror"] = len(out["mirror"]) > 0
    out["accepted_rotation"] = len(out["rotation"]) > 0
    out["accepted_repetition"] = len(out["repetition"]) > 0
    return out


# ---------------------------------------------------------------------------
# Training-time neural geometry scout
# ---------------------------------------------------------------------------
NEURAL_OUTPUT_SLICES = {
    "sdf": (0, 1), "normal": (1, 4), "curvature": (4, 5), "complexity": (5, 6),
    "symmetry_prob": (6, 7), "repetition_prob": (7, 8), "expected_error": (8, 9),
    "subdivision_prob": (9, 10), "family_probs": (10, 19), "primitive_center": (19, 22),
    "primitive_quat": (22, 26), "primitive_dims": (26, 29),
}
NEURAL_OUTPUT_DIM = 29


class EHSCGeometryField:
    """Multi-target geometry scout used only at training time."""
    def __init__(self, mlp: NumpyMLP, root_half: float = 0.62,
                 primitive_bank: Optional[List[dict]] = None,
                 symmetry_info: Optional[dict] = None):
        self.mlp = mlp
        self.root_half = float(root_half)
        self.primitive_bank = primitive_bank or []
        self.symmetry_info = symmetry_info or {}

    def predict(self, points):
        p = np.asarray(points, dtype=np.float64)
        single = p.ndim == 1
        pp = p.reshape(1, 3) if single else p
        out = self.mlp.predict(featurize(pp, self.root_half))
        result = {}
        for k, (a, b) in NEURAL_OUTPUT_SLICES.items():
            result[k] = out[:, a:b]
        # Normalize probabilities and quaternion outputs for convenience.
        fp = np.clip(out[:, 10:19], 0.0, None)
        fp = fp / np.maximum(np.sum(fp, axis=1, keepdims=True), 1e-8)
        result["family_probs"] = fp
        result["normal"] = result["normal"] / np.maximum(np.linalg.norm(result["normal"], axis=1, keepdims=True), 1e-6)
        result["primitive_quat"] = result["primitive_quat"] / np.maximum(np.linalg.norm(result["primitive_quat"], axis=1, keepdims=True), 1e-6)
        if single:
            return {k: v[0] for k, v in result.items()}
        return result

    def sdf(self, points):
        p = np.asarray(points, dtype=np.float64)
        single = p.ndim == 1
        pp = p.reshape(1, 3) if single else p
        val = self.mlp.predict(featurize(pp, self.root_half))[:, 0] * self.root_half
        return float(val[0]) if single else val

    def sdf_and_gradient(self, points, eps: float = 3e-3):
        p = np.asarray(points, dtype=np.float64)
        single = p.ndim == 1
        pp = p.reshape(1, 3) if single else p
        g = np.zeros_like(pp)
        for ax in range(3):
            dp = np.zeros(3); dp[ax] = eps
            g[:, ax] = (self.sdf(pp + dp) - self.sdf(pp - dp)) / (2.0 * eps)
        sdf = self.sdf(pp)
        if single:
            return float(sdf[0]), g[0]
        return sdf, g

    def project_to_surface(self, points, steps: int = 6, clamp_half: Optional[float] = None,
                           damping: float = 0.65):
        p = np.asarray(points, dtype=np.float64).copy()
        half = clamp_half if clamp_half is not None else self.root_half
        for _ in range(int(steps)):
            sdf, g = self.sdf_and_gradient(p)
            gl = np.linalg.norm(g, axis=1, keepdims=True)
            p = p - damping * (sdf[:, None] / np.maximum(gl, 1e-4)) * (g / np.maximum(gl, 1e-4))
            p = np.clip(p, -half, half)
        return p, self.sdf(p)


def _coarse_primitive_bank(dataset: dict, cfg: EHSCConfig, n_primitives: int = 6) -> List[dict]:
    """Deterministic coarse primitive bank used to generate neural geometry targets/proposals."""
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    prox = np.asarray(dataset.get("proximity", np.abs(ref)), dtype=np.float64)
    mask = (ref < 0.0) | (prox < max(0.05, 0.08 * cfg.root_half))
    pts = pos[mask]
    if len(pts) < n_primitives * 4:
        pts = pos
    rng = np.random.default_rng(int(cfg.seed) + 11)
    labels, centers = _kmeans(pts, int(n_primitives), rng, iterations=10)
    bank = []
    for j in range(int(n_primitives)):
        m = labels == j
        cluster_pts = pts[m] if np.any(m) else pts
        typ = int(rng.choice([0, 1, 3, 4, 5, 2]))
        prim = _cluster_to_primitive(cluster_pts, typ, seed=j)
        bank.append({"primitive": prim, "type": typ, "center": prim.center.copy(),
                     "quat": prim.quat.copy(), "shape": prim.shape.copy()})
    return bank


def _coarse_union_tree(bank: List[dict], k: float = 0.04) -> ExprTree:
    nodes = [dict(e)["primitive"].copy() for e in bank]
    root = nodes[0]
    for nd in nodes[1:]:
        root = OperatorNode(OP_SMOOTH_UNION, root, nd, k)
    return ExprTree(root)


def train_ehsc_geometry_field(dataset: dict, cfg: EHSCConfig,
                              symmetry_info: Optional[dict] = None) -> Tuple[EHSCGeometryField, Dict[str, Any]]:
    """Train the multi-target geometry scout with deterministic derived labels."""
    t0 = time.time()
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    normals = np.asarray(dataset["normal"], dtype=np.float64)
    prox = np.asarray(dataset.get("proximity", np.abs(ref)), dtype=np.float64)
    strategies = np.asarray(dataset.get("strategy", np.zeros(len(ref))), dtype=np.int64)
    curvature = np.asarray(dataset.get("curvature", np.zeros(len(ref))), dtype=np.float64)
    bank = _coarse_primitive_bank(dataset, cfg, n_primitives=6)
    coarse = _coarse_union_tree(bank)
    coarse_pred = coarse.eval(pos, [], np.zeros(3), cfg.root_half, 2)
    err_coarse = np.abs(coarse_pred - ref)
    expected_error = np.clip(err_coarse / max(cfg.root_half, 1e-6), 0.0, 1.0)
    local_curv = np.clip(0.5 * curvature + 0.5 * np.exp(-(prox / max(0.12, 0.2 * cfg.root_half)) ** 2), 0.0, 1.0)
    complexity = np.clip(0.45 * local_curv + 0.35 * expected_error + 0.20 * (strategies >= 3), 0.0, 1.0)
    subdivision = np.clip(0.7 * expected_error + 0.3 * local_curv + 0.15 * (strategies == 4), 0.0, 1.0)
    # Nearest bank primitive labels: family probabilities, centers, orientations, dimensions.
    centers = np.asarray([e["center"] for e in bank], dtype=np.float64)
    fam = np.zeros((len(pos), 9), dtype=np.float64)
    p_center = np.zeros((len(pos), 3), dtype=np.float64)
    p_quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (len(pos), 1))
    p_dims = np.zeros((len(pos), 3), dtype=np.float64)
    for i in range(len(pos)):
        d2 = np.sum((centers - pos[i]) ** 2, axis=1)
        j = int(np.argmin(d2))
        # Soft family target from nearest bank primitive plus heuristic features.
        e = bank[j]
        typ = int(e["type"])
        fam[i, typ] += 0.62
        if local_curv[i] > 0.65:
            fam[i, 0] += 0.08; fam[i, 3] += 0.08; fam[i, 2] += 0.05
        elif strategies[i] in (2, 4):
            fam[i, 4] += 0.12; fam[i, 5] += 0.10; fam[i, 1] += 0.08
        else:
            fam[i, 1] += 0.14; fam[i, 0] += 0.10
        fam[i] = np.clip(fam[i], 0.01, None)
        p_center[i] = e["center"]
        p_quat[i] = e["quat"]
        sh = np.asarray(e["shape"][:3], dtype=np.float64)
        if np.any(sh > 0):
            p_dims[i] = np.maximum(sh, 0.02)
        else:
            p_dims[i] = np.array([0.12, 0.10, 0.08])
    sym = symmetry_info or {}
    sym_p = 0.92 if sym.get("accepted_mirror") else 0.08
    rep_p = 0.92 if (sym.get("accepted_repetition") or sym.get("accepted_rotation")) else 0.08
    # Symmetry/repetition probability targets spatially modulated.
    sym_target = np.clip(sym_p * np.exp(-(np.abs(pos[:, 0]) / 0.15) ** 2) + 0.05, 0.0, 1.0)
    rep_target = np.full(len(pos), rep_p, dtype=np.float64)
    Y = np.concatenate([
        (ref / max(cfg.root_half, 1e-6)).reshape(-1, 1), normals.reshape(-1, 3),
        local_curv.reshape(-1, 1), complexity.reshape(-1, 1), sym_target.reshape(-1, 1),
        rep_target.reshape(-1, 1), expected_error.reshape(-1, 1), subdivision.reshape(-1, 1),
        fam, p_center, p_quat, p_dims,
    ], axis=1)
    weights = np.ones(NEURAL_OUTPUT_DIM, dtype=np.float64)
    weights[0] = 1.0; weights[1:4] = 0.35; weights[4:10] = 0.20
    weights[10:19] = 0.18; weights[19:22] = 0.20; weights[22:26] = 0.15; weights[26:29] = 0.20
    W = np.broadcast_to(weights, (len(pos), NEURAL_OUTPUT_DIM)).copy()
    wvec = np.asarray(dataset.get("weight", np.ones(len(ref))), dtype=np.float64)
    # Preserve the dataset's balanced solid-volume/surface weights (do not re-emphasize surface).
    W *= np.clip(wvec / max(float(np.mean(wvec)), 1e-6), 0.05, 12.0)[:, None]
    mlp = NumpyMLP(16, int(cfg.hidden), NEURAL_OUTPUT_DIM, seed=int(cfg.seed), depth=2)
    hist = mlp.fit(featurize(pos, cfg.root_half), Y, weights=W, epochs=int(cfg.epochs), lr=0.008)
    field = EHSCGeometryField(mlp, cfg.root_half, primitive_bank=bank, symmetry_info=symmetry_info)
    info = {
        "backend": "numpy-cpu", "device": "cpu", "input_dim": 16, "output_dim": NEURAL_OUTPUT_DIM,
        "hidden": int(cfg.hidden), "epochs": int(cfg.epochs), "seed": int(cfg.seed),
        "training_samples": int(len(pos)), "training_time_sec": time.time() - t0,
        "initial_loss": float(hist[0]) if hist else 0.0, "final_loss": float(hist[-1]) if hist else 0.0,
        "loss_history": [float(x) for x in hist[-20:]],
        "targets": list(NEURAL_OUTPUT_SLICES.keys()),
        "output_dim": NEURAL_OUTPUT_DIM,
    }
    return field, info


def neural_proposals(field: Optional[EHSCGeometryField], dataset: dict, cfg: EHSCConfig,
                     rng: np.random.Generator, count: int = 4) -> List[ExprTree]:
    """Generate primitive-tree proposals from neural predictions."""
    if field is None:
        return []
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    prox = np.asarray(dataset.get("proximity", np.zeros(len(pos))), dtype=np.float64)
    surf = pos[prox < max(0.05, 0.08 * cfg.root_half)]
    if len(surf) < 16:
        surf = pos
    proposals = []
    for ci in range(max(1, int(count))):
        seeds = surf[rng.choice(len(surf), min(len(surf), 48), replace=False)]
        pred = field.predict(seeds)
        err = np.asarray(pred["expected_error"]).reshape(-1)
        order = np.argsort(err)[::-1]
        k = int(rng.integers(2, 7))
        chosen = order[:min(k, len(order))]
        leaves = []
        for idx in chosen:
            typ = int(np.argmax(pred["family_probs"][idx]))
            c = np.asarray(pred["primitive_center"][idx], dtype=np.float64)
            q = _quat_normalize(np.asarray(pred["primitive_quat"][idx], dtype=np.float64))
            dims = np.clip(np.asarray(pred["primitive_dims"][idx], dtype=np.float64), 0.015, 0.45)
            shape = np.zeros(8)
            if typ == 0: shape[0] = float(np.mean(dims))
            elif typ in (1, 2, 3): shape[0:3] = dims
            elif typ in (4, 5, 6): shape[0:2] = dims[:2]
            elif typ == 7: shape[0:2] = dims[:2]
            else: shape[0] = float(np.clip(c[1], -0.2, 0.2))
            leaf = PrimitiveNode(typ, c, q, np.ones(3), shape, 1.0, 0.0, 0, np.zeros(4))
            leaves.append(leaf)
        if not leaves:
            continue
        root = leaves[0]
        for leaf in leaves[1:]:
            root = OperatorNode(OP_SMOOTH_UNION, root, leaf, 0.04)
        proposals.append(ExprTree(root))
    return proposals


def neural_guided_operator(field: Optional[EHSCGeometryField], dataset: dict, cfg: EHSCConfig,
                           rng: np.random.Generator) -> Dict[str, Any]:
    if field is None:
        return {"family": None, "subdivision_bias": 0.0, "symmetry": False, "repetition": False}
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    prox = np.asarray(dataset.get("proximity", np.zeros(len(pos))), dtype=np.float64)
    surf = pos[prox < max(0.05, 0.08 * cfg.root_half)]
    if len(surf) == 0:
        surf = pos
    idx = rng.choice(len(surf), min(8, len(surf)), replace=False)
    pred = field.predict(surf[idx])
    fam = np.asarray(pred["family_probs"]).mean(axis=0)
    return {
        "family": int(np.argmax(fam)),
        "subdivision_bias": float(np.mean(pred["subdivision_prob"])),
        "expected_error": float(np.mean(pred["expected_error"])),
        "symmetry": bool(np.mean(pred["symmetry_prob"]) > 0.5),
        "repetition": bool(np.mean(pred["repetition_prob"]) > 0.5),
    }

# ---------------------------------------------------------------------------
# Weighted residual fitting and adaptive EHSC octree refinement
# ---------------------------------------------------------------------------
def _poly_basis(points: np.ndarray, center: np.ndarray, half: float):
    u = (points - np.asarray(center, dtype=np.float64)) / max(float(half), 1e-8)
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    return np.stack([np.ones_like(x), x, y, z, x * x, x * y, x * z, y * y, y * z, z * z], axis=1), u


def _poly_corner_max(c: np.ndarray) -> float:
    mx = 0.0
    for x in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            for z in (-1.0, 1.0):
                v = (c[0] + c[1] * x + c[2] * y + c[3] * z + c[4] * x * x + c[5] * x * y +
                     c[6] * x * z + c[7] * y * y + c[8] * y * z + c[9] * z * z)
                mx = max(mx, abs(v))
    return mx


def fit_weighted_poly(points: np.ndarray, targets: np.ndarray, weights: Optional[np.ndarray],
                      center: np.ndarray, half: float, terms: int = 2, ridge: float = 1e-4,
                      quant_bits: int = 16, effective_bits: Optional[int] = None,
                      surface_weight: float = 6.0) -> Tuple[np.ndarray, float, float, float]:
    """Quantization-aware weighted quadratic/linear/constant local fit with IRLS minimax polish."""
    points = np.asarray(points, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if len(points) < 4:
        z = np.zeros(10)
        return z, float(np.max(np.abs(targets))) if len(targets) else 1e9, 0.0, 0.0
    B, u = _poly_basis(points, center, half)
    y = targets / max(float(half), 1e-8)
    if weights is None:
        w0 = np.ones(len(points), dtype=np.float64)
    else:
        w0 = np.clip(np.asarray(weights, dtype=np.float64), 0.05, 80.0)
    w0 = w0 / max(float(np.mean(w0)), 1e-9)
    cols = 10 if terms >= 2 else (4 if terms >= 1 else 1)
    tscale = max(float(np.max(np.abs(targets))), 1e-4)
    allowed_delta = max(tscale * 3.0, half * 0.5, 0.02)
    q = (lambda v: _quant_half(v, effective_bits)) if int(quant_bits) != 32 else (lambda v: _quant_f32(v, effective_bits))
    def fit_with_weights(wcur: np.ndarray, nc: int, lam: float):
        Bc = B[:, :nc]
        A = Bc.T @ (Bc * wcur[:, None]) + lam * max(1.0, float(np.sum(wcur))) * np.eye(nc)
        rhs = Bc.T @ (wcur * y)
        try:
            c0 = np.linalg.solve(A, rhs)
        except Exception:
            c0 = np.linalg.lstsq(Bc, y, rcond=None)[0]
        out = np.zeros(10, dtype=np.float64)
        out[:nc] = c0
        return out
    def quantize_c(c0: np.ndarray):
        cq = np.asarray([q(v) for v in c0], dtype=np.float64)
        if _poly_corner_max(cq) * half > allowed_delta * 1.5:
            cq = cq * (allowed_delta * 1.5 / max(_poly_corner_max(cq) * half, 1e-9))
        return cq
    def eval_c(cq: np.ndarray):
        pred = half * (B @ cq)
        err = pred - targets
        maxe = float(np.max(np.abs(err))) if len(err) else 0.0
        rmse = float(np.sqrt(np.mean(err * err))) if len(err) else 0.0
        wrms = float(np.sqrt(np.sum(w0 * err * err) / max(np.sum(w0), 1e-9))) if len(err) else 0.0
        return maxe, rmse, wrms, err
    best_c = None; best_metrics = None; best_score = 1e30
    wcur = w0.copy()
    nc = cols
    for irls in range(3):
        c0 = fit_with_weights(wcur, nc, ridge if irls == 0 else max(ridge, 1e-4))
        if _poly_corner_max(c0) * half > allowed_delta:
            if irls == 0:
                nc = min(cols, 4)
                c0 = fit_with_weights(wcur, nc, max(ridge, 1e-3))
            if _poly_corner_max(c0) * half > allowed_delta:
                c0 = fit_with_weights(wcur, 1, 1e-2); c0[1:] = 0.0; nc = 1
        cq = quantize_c(c0)
        maxe, rmse, wrms, err = eval_c(cq)
        score = maxe + 0.35 * rmse
        if score < best_score:
            best_score = score; best_c = cq; best_metrics = (maxe, rmse, wrms)
        # IRLS reweight poorly approximated points toward a lower maximum error.
        if nc >= 4 and len(points) >= 8:
            scale = max(maxe, 1e-6)
            cur_w = 0.25 + 8.0 * (np.abs(err) / scale) ** 2
            wcur = np.clip(w0 * cur_w, 0.05, 200.0)
            wcur = wcur / max(float(np.mean(wcur)), 1e-9)
    if best_c is None:
        best_c = np.zeros(10); best_metrics = (float(np.max(np.abs(targets))), float(np.sqrt(np.mean(targets ** 2))), 0.0)
    maxe, rmse, wrms = best_metrics
    zero_err = float(np.max(np.abs(targets))) if len(targets) else 0.0
    zero_rms = float(np.sqrt(np.mean(targets ** 2))) if len(targets) else 0.0
    # Reject fits that fail to improve maximum error unless they give a large RMS reduction.
    if maxe > zero_err * 1.02 + 1e-5 and not (rmse < zero_rms * 0.85 and maxe < zero_err * 1.15):
        best_c = np.zeros(10)
        err = -targets
        maxe = zero_err; rmse = float(np.sqrt(np.mean(err * err))) if len(err) else 0.0
        wrms = rmse
    return best_c, maxe, rmse, wrms


def _local_probe_design_ehsc(center: np.ndarray, half: float) -> np.ndarray:
    """27-point deterministic local quadratic design inside a child cell.

    The first 15 points match the original center/corner/face-centre design; the remaining
    12 edge-centre probes improve conditioning and reduce extrapolation error when a higher
    per-child probe budget is selected. Callers may take any prefix subset.
    """
    s = float(half) * 0.78
    offs = [np.zeros(3)]
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                offs.append(np.array([sx * s, sy * s, sz * s]))
    for ax in range(3):
        for sg in (-1.0, 1.0):
            o = np.zeros(3); o[ax] = sg * s
            offs.append(o)
    # Edge centres: two axes at +-s, third at zero (12 points).
    for zero_ax in range(3):
        others = [a for a in range(3) if a != zero_ax]
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                o = np.zeros(3); o[others[0]] = s1 * s; o[others[1]] = s2 * s
                offs.append(o)
    return np.asarray(center, dtype=np.float64)[None, :] + np.asarray(offs, dtype=np.float64)


def _node_absolute_field_pts(ind: Individual, node_idx: int, pts: np.ndarray, terms: int = 2):
    nodes = ind.nodes
    path = []
    cur = node_idx
    while cur >= 0 and len(path) < 16:
        path.append(cur); cur = nodes[cur].parent
    val = np.zeros(len(pts)); have = np.zeros(len(pts), dtype=bool)
    for ni in reversed(path):
        nd = nodes[ni]
        if nd.kind == 1 or nd.tree is None:
            continue
        v = nd.tree.eval(pts, ind.dicts, nd.center, nd.half, terms)
        if nd.kind == 0:
            val = v.copy(); have[:] = True
        else:
            val = np.where(have, val + v, v); have[:] = True
    return np.where(have, val, 1e9)


def adaptive_refine_ehsc(ind: Individual, dataset: dict, cfg: EHSCConfig,
                         bvh: Optional[TriangleBVH] = None,
                         ref_eval: Optional[ReferenceEvaluator] = None,
                         rng: Optional[np.random.Generator] = None,
                         max_new_nodes: Optional[int] = None,
                         target_error: Optional[float] = None,
                         neural_field: Optional[EHSCGeometryField] = None,
                         snapshots: Optional[List[Tuple[int, Individual]]] = None,
                         snapshot_interval: Optional[int] = None) -> Tuple[int, Dict[str, Any]]:
    """Adaptive error-driven EHSC octree refinement with weighted surface-constrained fits.

    Point ownership is updated incrementally when a cell splits, so error-map priority
    evaluation scales with the number of samples rather than leaves x samples.
    """
    if not cfg.enable_refinement or cfg.max_depth <= 0:
        return 0, {"probes_used": 0, "skipped": "disabled"}
    max_nodes = int(cfg.max_nodes if max_new_nodes is None else min(cfg.max_nodes, len(ind.nodes) + int(max_new_nodes)))
    if max_nodes <= len(ind.nodes):
        return 0, {"probes_used": 0, "skipped": "node budget"}
    if len(ind.nodes) == 0:
        ind.root_node(cfg.root_half)
    rng = rng or np.random.default_rng(cfg.seed + 444)
    target = float(target_error if target_error is not None else cfg.error_target)
    probe_budget_global = int(getattr(ref_eval, "budget", 0)) if ref_eval is not None else 0
    pos_list = [np.asarray(dataset["pos"], dtype=np.float64)]
    ref_list = [np.asarray(dataset["ref"], dtype=np.float64)]
    w_list = [np.asarray(dataset.get("weight", np.ones(len(dataset["pos"]))), dtype=np.float64)]
    surf_flag = [np.asarray(dataset.get("proximity", np.abs(dataset["ref"])), dtype=np.float64) <= max(0.04, 0.07 * cfg.root_half)]
    if ref_eval is not None and getattr(ref_eval, "bvh", None) is not None:
        try:
            # Exact zero-level surface samples are free (reference SDF is identically zero on
            # the mesh) and give dense spatial coverage for surface-constrained local fits.
            n_dense = int(min(8000, max(2000, int(cfg.samples) * 4)))
            srng = np.random.default_rng(int(cfg.seed) + 5551)
            sp, sn, _ = ref_eval.bvh.sample_surface(n_dense, srng)
            sp = np.asarray(sp, dtype=np.float64); sn = np.asarray(sn, dtype=np.float64)
            pos_list.append(sp)
            ref_list.append(np.zeros(len(sp)))
            # Bound the total dense zero-level surface mass so it cannot swamp solid-volume
            # samples in local weighted fits.
            ds_mass = float(np.sum(np.asarray(dataset.get("weight", np.ones(len(dataset["pos"]))), dtype=np.float64)))
            dense_mass = 0.25 * max(ds_mass, 1.0)
            w_list.append(np.full(len(sp), dense_mass / max(len(sp), 1), dtype=np.float64))
            surf_flag.append(np.ones(len(sp), dtype=bool))
            # Spend a bounded fraction of the exact probe budget on distributed near-surface
            # samples (exact BVH queries at normal offsets on both sides). The zero-level set
            # alone cannot identify local gradient/curvature away from the surface, which is
            # what determines near-surface maximum error in validation.
            frac = float(max(0.0, min(0.75, float(getattr(cfg, "adaptive_near_probe_fraction", 0.35)))))
            near_budget = int(min(max(0, ref_eval.remaining()), max(0, int(probe_budget_global * frac))))
            if near_budget > 0 and len(sp) > 0:
                nrng = np.random.default_rng(int(cfg.seed) + 7777)
                idx_n = nrng.integers(0, len(sp), size=near_budget)
                # Sample offsets with emphasis on the band used by surface metrics.
                mag = nrng.uniform(0.004, max(0.02, min(0.045, 0.07 * cfg.root_half)), size=near_budget)
                sgn = np.where(nrng.random(near_budget) < 0.5, -1.0, 1.0)
                q = sp[idx_n] + sn[idx_n] * (sgn * mag)[:, None]
                q_rv = ref_eval(q)
                good_n = np.isfinite(q_rv)
                if np.any(good_n):
                    pos_list.append(q[good_n])
                    ref_list.append(q_rv[good_n])
                    w_list.append(np.full(int(np.count_nonzero(good_n)), max(1.25, 0.5 * float(cfg.surface_fit_weight))))
                    surf_flag.append(np.abs(q_rv[good_n]) <= max(0.04, 0.07 * cfg.root_half))
        except Exception:
            pass
    pos = np.concatenate(pos_list, axis=0)
    ref = np.concatenate(ref_list, axis=0)
    weights = np.concatenate(w_list, axis=0)
    surf_mask = np.concatenate(surf_flag, axis=0)
    root_pred = ind.tree.eval(pos, ind.dicts, np.zeros(3), cfg.root_half, 2)
    root_err = np.abs(root_pred - ref)
    ind.nodes[0].empirical_error = float(np.max(root_err)) if len(root_err) else 0.0
    ind.nodes[0].rms_error = float(np.sqrt(np.mean(root_err ** 2))) if len(root_err) else 0.0
    ind.nodes[0].near_surface = True
    node_surf_error: List[float] = [float(np.max(root_err[surf_mask])) if np.any(surf_mask) else float(np.max(root_err)) if len(root_err) else 0.0]
    added = 0
    splits_done = 0
    snapshot_interval = int(snapshot_interval if snapshot_interval is not None
                            else getattr(cfg, "refinement_snapshot_interval", 0))
    snapshot_interval = max(0, snapshot_interval)
    if snapshots is not None:
        snapshots.append((len(ind.nodes), ind.copy()))
    probe_used = 0
    neural_cache: Dict[Tuple[int, int, int], float] = {}
    probe_budget = int(getattr(ref_eval, "budget", 0)) if ref_eval is not None else 0
    node_points: List[np.ndarray] = [np.arange(len(pos), dtype=np.int64)]
    while len(node_points) < len(ind.nodes):
        node_points.append(np.zeros(0, dtype=np.int64))
    while len(node_surf_error) < len(ind.nodes):
        node_surf_error.append(0.0)
    while added + 8 <= max_new_nodes and len(ind.nodes) + 8 <= max_nodes:
        best_idx = -1; best_priority = -1.0; best_err = 0.0
        for ni, nd in enumerate(ind.nodes):
            if nd.first_child >= 0 or nd.depth >= cfg.max_depth:
                continue
            inds = node_points[ni] if ni < len(node_points) else np.zeros(0, dtype=np.int64)
            n_pts = int(len(inds))
            err = float(nd.empirical_error) if nd.empirical_error > 0 else 0.0
            surf_err = float(node_surf_error[ni]) if ni < len(node_surf_error) else 0.0
            near = bool(surf_err > 0.0 or (np.any(surf_mask[inds]) if n_pts > 0 else nd.near_surface))
            if near:
                if max(err, surf_err) <= target * 0.75:
                    continue
                priority = (3.8 * surf_err + 0.35 * err) * (1.0 + 0.04 * math.log1p(n_pts))
            else:
                if err <= target * 1.3:
                    continue
                priority = 0.45 * err * (1.0 + 0.04 * math.log1p(n_pts))
            if neural_field is not None:
                key = (int(round(nd.center[0] * 100)), int(round(nd.center[1] * 100)), int(round(nd.center[2] * 100)))
                if key not in neural_cache:
                    try:
                        pr = neural_field.predict(nd.center[None, :])
                        neural_cache[key] = float(np.asarray(pr["subdivision_prob"]).reshape(-1)[0])
                    except Exception:
                        neural_cache[key] = 0.0
                priority *= (1.0 + 0.35 * neural_cache.get(key, 0.0))
            if priority > best_priority:
                best_priority = priority; best_idx = ni; best_err = err
        if best_idx < 0:
            break
        if ref_eval is not None and probe_budget > 0 and ref_eval.remaining() <= 0:
            break
        if ref_eval is not None and probe_budget > 0:
            need = 8 * max(1, min(27, int(getattr(cfg, "refinement_probes_per_child", 15))))
            if ref_eval.remaining() < need:
                break
        pi = best_idx
        parent = ind.nodes[pi]
        if parent.depth >= cfg.max_depth:
            break
        parent.first_child = len(ind.nodes)
        parent.flags &= ~NODE_FLAG_LEAF
        parent.explanation = 44
        ch_half = parent.half * 0.5
        parent_inds = node_points[pi] if pi < len(node_points) else np.zeros(0, dtype=np.int64)
        node_points[pi] = np.zeros(0, dtype=np.int64)
        # Partition parent-owned points into octants.
        child_inds_list = []
        child_specs = []
        ppos = pos[parent_inds] if len(parent_inds) else np.zeros((0, 3), dtype=np.float64)
        oct_codes = None
        if len(parent_inds):
            rel = ppos - parent.center
            oct_codes = ((rel[:, 0] >= 0).astype(np.int8) | ((rel[:, 1] >= 0).astype(np.int8) << 1) |
                         ((rel[:, 2] >= 0).astype(np.int8) << 2))
        for octv in range(8):
            sgn = np.array([1.0 if (octv & 1) else -1.0, 1.0 if (octv & 2) else -1.0, 1.0 if (octv & 4) else -1.0])
            ch_center = parent.center + sgn * parent.half * 0.5
            if oct_codes is not None and len(parent_inds):
                ci = parent_inds[oct_codes == octv]
            else:
                ci = np.zeros(0, dtype=np.int64)
            child_inds_list.append(ci)
            child_specs.append((ch_center, ci))
        designs = [_local_probe_design_ehsc(c, ch_half) for c, _ in child_specs] if ch_half > 1e-4 else []
        probe_vals = None
        design_len = len(designs[0]) if designs else 0
        per_child = int(getattr(cfg, "refinement_probes_per_child", 15))
        if per_child <= 0:
            per_child = design_len
        per_child = max(1, min(per_child, design_len)) if design_len else 0
        if per_child <= 15:
            keep_idx = list(range(9))[:max(1, per_child)]
        else:
            keep_idx = list(range(per_child))
        if designs and ref_eval is not None and ref_eval.remaining() > 0:
            sub = []
            for oi in range(8):
                base = oi * design_len
                sub.append(designs[oi][np.asarray(keep_idx, dtype=np.int64)])
            all_probes = np.concatenate(sub, axis=0)
            probe_vals = ref_eval(all_probes)
            probe_used += int(len(all_probes))
        use_probes = len(probe_vals) == 8 * len(keep_idx) if (probe_vals is not None and designs) else False
        for octv, (ch_center, ci) in enumerate(child_specs):
            pts = pos[ci].copy(); tgt_ref = ref[ci].copy(); pweights = weights[ci].copy()
            p_surf = surf_mask[ci].copy()
            probe_count = 0
            if probe_vals is not None and designs and ch_half > 1e-4:
                pp = designs[octv][np.asarray(keep_idx, dtype=np.int64)] if per_child > 15 or keep_idx != list(range(per_child)) else designs[octv][np.asarray(keep_idx, dtype=np.int64)]
                start = octv * len(keep_idx)
                sl = slice(start, start + len(keep_idx))
                rv = probe_vals[sl] if len(probe_vals) >= start + len(keep_idx) else np.array([])
                if len(rv) == len(pp) and len(rv) > 0:
                    good = np.isfinite(rv)
                    probe_count = int(np.count_nonzero(good))
                    if probe_count > 0:
                        pts = np.concatenate([pts, pp[good]], axis=0)
                        tgt_ref = np.concatenate([tgt_ref, rv[good]], axis=0)
                        pweights = np.concatenate([pweights, np.ones(probe_count)], axis=0)
                        # Mark every probe inside the near-surface validation band so cells whose
                        # local error lies just off the zero set (no dense zero-level sample)
                        # are still prioritized as surface cells.
                        p_surf = np.concatenate([p_surf, np.abs(rv[good]) <= max(0.045, 0.08 * cfg.root_half)], axis=0)
            near_surface = bool(np.any(np.abs(tgt_ref) <= max(ch_half * 0.65, 0.045, 0.08 * cfg.root_half))) if len(tgt_ref) else bool(parent.near_surface)
            zero_max = float(np.max(np.abs(tgt_ref))) if len(tgt_ref) else 1e9
            zero_rms = float(np.sqrt(np.mean(tgt_ref ** 2))) if len(tgt_ref) else 1e9
            if len(pts) >= 4:
                parent_field = _node_absolute_field_pts(ind, pi, pts, 2)
                delta = tgt_ref - parent_field
                zero_delta_max = float(np.max(np.abs(delta))) if len(delta) else 1e9
                zero_delta_rms = float(np.sqrt(np.mean(delta ** 2))) if len(delta) else 1e9
                fit_w = pweights.copy()
                # Dataset weights already encode balanced solid-volume/surface mass; apply only a
                # very small near-zero boost so solid probes remain dominant in the fit.
                fit_w *= (1.0 + 0.12 * np.exp(-(np.abs(tgt_ref) / max(ch_half * 0.5, 0.02)) ** 2))
                sign_eps_e = max(0.004, 0.015 * float(cfg.root_half))
                conf_sign = np.abs(tgt_ref) > sign_eps_e
                def _wrong_e(val):
                    if not np.any(conf_sign):
                        return 0
                    return int(np.count_nonzero((val[conf_sign] <= 0.0) != (tgt_ref[conf_sign] < 0.0)))
                wrong_before = _wrong_e(parent_field)
                coeffs, maxe, rmse, wrms = fit_weighted_poly(
                    pts, delta, fit_w, ch_center, ch_half, terms=2, ridge=1e-3,
                    quant_bits=cfg.quant_bits, effective_bits=cfg.effective_quant_bits,
                    surface_weight=cfg.surface_fit_weight)
                fd_vals = ch_half * poly_eval_np(coeffs, (pts - ch_center) / max(ch_half, 1e-8), 2)
                pred_after_e = parent_field + fd_vals
                wrong_after = _wrong_e(pred_after_e)
                if wrong_after > 0:
                    w_sig = fit_w.copy()
                    wrong_mask = conf_sign & ((pred_after_e <= 0.0) != (tgt_ref < 0.0))
                    w_sig[wrong_mask] = np.minimum(w_sig[wrong_mask] * 4.0 + 1e-3, 500.0)
                    c2, me2, rm2, _ = fit_weighted_poly(
                        pts, delta, w_sig, ch_center, ch_half, terms=2, ridge=1e-3,
                        quant_bits=cfg.quant_bits, effective_bits=cfg.effective_quant_bits,
                        surface_weight=cfg.surface_fit_weight)
                    fd2 = ch_half * poly_eval_np(c2, (pts - ch_center) / max(ch_half, 1e-8), 2)
                    wrong2 = _wrong_e(parent_field + fd2)
                    if wrong2 < wrong_after:
                        coeffs, fd_vals, pred_after_e = c2, fd2, parent_field + fd2
                        wrong_after = wrong2
                e_after = np.abs(pred_after_e - tgt_ref)
                maxe = float(np.max(e_after)) if len(e_after) else maxe
                rmse = float(np.sqrt(np.mean(e_after ** 2))) if len(e_after) else rmse
                surf_after = e_after[p_surf] if np.any(p_surf) else e_after
                surf_max = float(np.max(surf_after)) if len(surf_after) else maxe
                coeff_norm = float(np.linalg.norm(coeffs))
                use_inherit = False
                if wrong_after > wrong_before:
                    use_inherit = True
                if coeff_norm < 1e-6 or maxe > zero_delta_max * 1.02 + 2e-4:
                    use_inherit = True
                    coeffs = np.zeros(10); maxe = zero_delta_max; rmse = zero_delta_rms
                    e_after = np.abs(delta); surf_after = e_after[p_surf] if np.any(p_surf) else e_after
                    surf_max = float(np.max(surf_after)) if len(surf_after) else maxe
                tree = None if use_inherit else ExprTree(PolyNode(coeffs))
                kind = 1 if use_inherit else 2
                flags = NODE_FLAG_LEAF | (NODE_FLAG_HAS_RESIDUAL if not use_inherit else 0)
            else:
                coeffs = np.zeros(10); tree = None; kind = 1; flags = NODE_FLAG_LEAF
                maxe = float(parent.empirical_error); rmse = float(parent.rms_error); surf_max = maxe
                use_inherit = True
            ch = NodeRecord(center=ch_center, half=ch_half, parent=pi, first_child=-1, depth=parent.depth + 1,
                            flags=flags, kind=kind, tree=tree, empirical_error=max(maxe, 0.9 * surf_max),
                            rms_error=rmse, certified_bound=max(maxe * 1.35 + 8e-5, maxe * 1.05),
                            lip=float(parent.lip + (1.5 if not use_inherit else 0.0)),
                            eval_cost=float((1.5 + parent.eval_cost * 0.2) if not use_inherit else parent.eval_cost * 0.1),
                            primitive_count=0, dict_ref_count=0, explanation=(43 if not use_inherit else 47),
                            near_surface=near_surface, decision_code=1 if probe_count > 0 else 0)
            ind.nodes.append(ch)
            node_points.append(ci)
            child_surf_err = float(surf_max) if (len(pts) > 0 and np.any(p_surf)) else 0.0
            node_surf_error.append(float(max(child_surf_err, 0.0)))
        added += 8
        splits_done += 1
        if snapshots is not None and snapshot_interval > 0 and splits_done % snapshot_interval == 0:
            snapshots.append((len(ind.nodes), ind.copy()))
    for nd in ind.nodes:
        if nd.first_child >= 0:
            nd.flags &= ~NODE_FLAG_LEAF; nd.explanation = 44
    _finalize_lods_and_bounds(ind.to_model(cfg))
    if ref_eval is not None:
        probe_used = int(getattr(ref_eval, "budget", probe_budget) - ref_eval.remaining())
    return added, {"probes_used": probe_used, "nodes": len(ind.nodes),
                   "near_surface_probes": int(locals().get("near_budget", 0)),
                   "error_map_max": max((nd.empirical_error for nd in ind.nodes), default=0.0),
                   "dense_surface_samples": int(len(pos) - len(dataset["pos"])),
                   "source_samples": int(len(dataset["pos"]))}


# ---------------------------------------------------------------------------
# Rate-distortion octree pruning
# ---------------------------------------------------------------------------
def _collapse_subtrees(ind: Individual, collapse_nodes: Iterable[int]) -> Individual:
    """Return a copy with descendants of chosen split nodes removed and indices remapped."""
    out = ind.copy()
    n = len(out.nodes)
    keep = [True] * n
    for i in sorted(set(int(x) for x in collapse_nodes)):
        if i < 0 or i >= n or not keep[i]:
            continue
        fc = out.nodes[i].first_child
        if fc < 0:
            continue
        stack = []
        if fc + 7 < n:
            stack.extend(range(fc, fc + 8))
        while stack:
            c = stack.pop()
            if c < 0 or c >= n or not keep[c]:
                continue
            keep[c] = False
            cf = out.nodes[c].first_child
            if cf >= 0 and cf + 7 < n:
                stack.extend(range(cf, cf + 8))
        out.nodes[i].first_child = -1
        out.nodes[i].flags |= NODE_FLAG_LEAF
        out.nodes[i].explanation = 45
    mapping = {}
    newnodes = []
    for i, nd in enumerate(out.nodes):
        if keep[i]:
            mapping[i] = len(newnodes)
            nn = copy.copy(nd)
            nn.center = nd.center.copy()
            nn.tree = nd.tree.copy() if nd.tree is not None else None
            nn.error_bounds = list(nd.error_bounds); nn.rms_bounds = list(nd.rms_bounds)
            newnodes.append(nn)
    for nn in newnodes:
        if nn.parent >= 0:
            nn.parent = mapping.get(nn.parent, -1)
        if nn.first_child >= 0:
            nn.first_child = mapping.get(nn.first_child, -1)
    out.nodes = newnodes
    return out


def _split_priority(ind: Individual) -> List[Tuple[float, int]]:
    """Score split nodes by geometric benefit per removed descendant node (low = prune first)."""
    scores = []
    for i, nd in enumerate(ind.nodes):
        if nd.first_child < 0:
            continue
        # Count descendants.
        desc = 0
        stack = [nd.first_child]
        child_errors = []
        while stack:
            c = stack.pop()
            if c < 0 or c >= len(ind.nodes):
                continue
            desc += 1
            child_errors.append(float(ind.nodes[c].empirical_error))
            cf = ind.nodes[c].first_child
            if cf >= 0 and cf + 7 < len(ind.nodes):
                stack.extend(range(cf, cf + 8))
        benefit = max(child_errors) if child_errors else 0.0
        scores.append((benefit / max(1, desc), i))
    scores.sort(key=lambda x: (x[0], x[1]))
    return scores


def prune_octree_rd(ind: Individual, fraction: float, cfg: EHSCConfig) -> Individual:
    """Bottom-up rate-distortion pruning of leaf split subtrees.

    Only split nodes whose active children are currently leaves are eligible. Each step
    collapses the split with the smallest error-increase-per-removed-node ratio until the
    requested fraction of the tree's non-root nodes has been removed. This produces a
    sequence of valid nested octrees (never discarding the whole residual hierarchy on the
    first small schedule) and is driven by stored leaf error estimates.
    """
    fraction = float(max(0.0, min(1.0, fraction)))
    if fraction <= 0.0:
        return ind.copy()
    out = ind.copy()
    nodes = out.nodes
    n = len(nodes)
    if n <= 1 or nodes[0].first_child < 0:
        return out
    total_removable = n - 1
    if fraction >= 0.999:
        keep = nodes[0]
        keep.first_child = -1
        keep.flags |= NODE_FLAG_LEAF
        keep.explanation = 45
        out.nodes = [keep]
        return out
    target = int(round(fraction * total_removable))
    if target <= 0:
        return out
    active = [True] * n
    removed = 0
    # Iteratively collapse lowest-gain leaf-parent splits.
    max_steps = max(1, total_removable)
    steps = 0
    while removed < target and steps < max_steps:
        steps += 1
        best_idx = -1
        best_key = None
        best_children: List[int] = []
        for i, nd in enumerate(nodes):
            if not active[i] or nd.first_child < 0:
                continue
            fc = nd.first_child
            if fc < 0 or fc >= n:
                continue
            child_idxs: List[int] = []
            max_child_err = 0.0
            valid_leaf_parent = True
            for c in range(fc, min(n, fc + 8)):
                if not active[c]:
                    continue
                if nodes[c].first_child >= 0:
                    valid_leaf_parent = False
                    break
                child_idxs.append(c)
                max_child_err = max(max_child_err, float(nodes[c].empirical_error))
            if not valid_leaf_parent or not child_idxs:
                continue
            parent_err = float(nd.empirical_error)
            gain = max(0.0, parent_err - max_child_err)
            cost = max(1, len(child_idxs))
            score = gain / cost
            key = (score, i)
            if best_key is None or key < best_key:
                best_key = key; best_idx = i; best_children = child_idxs
        if best_idx < 0:
            break
        for c in best_children:
            active[c] = False
        nodes[best_idx].first_child = -1
        nodes[best_idx].flags |= NODE_FLAG_LEAF
        nodes[best_idx].explanation = 45
        removed += len(best_children)
    # Remap retained nodes.
    mapping: Dict[int, int] = {}
    newnodes: List[NodeRecord] = []
    for i, nd in enumerate(nodes):
        if not active[i]:
            continue
        mapping[i] = len(newnodes)
        nn = copy.copy(nd)
        nn.center = nd.center.copy()
        nn.tree = nd.tree.copy() if nd.tree is not None else None
        nn.error_bounds = list(nd.error_bounds)
        nn.rms_bounds = list(nd.rms_bounds)
        newnodes.append(nn)
    for nn in newnodes:
        if nn.parent >= 0:
            nn.parent = mapping.get(nn.parent, -1)
        if nn.first_child >= 0:
            nn.first_child = mapping.get(nn.first_child, -1)
            if nn.first_child < 0:
                nn.flags |= NODE_FLAG_LEAF
    out.nodes = newnodes
    return out


def residual_cleanup(in_ind: Individual, cfg: EHSCConfig) -> Individual:
    """Convert near-zero residual polynomials to inherit nodes and drop empty residual trees."""
    out = in_ind.copy()
    for nd in out.nodes:
        if nd.kind != 2 or nd.tree is None:
            continue
        if isinstance(nd.tree.root, PolyNode):
            c = np.asarray(nd.tree.root.coeffs, dtype=np.float64)
            if float(np.linalg.norm(c)) < 1e-7:
                nd.kind = 1; nd.tree = None; nd.flags &= ~NODE_FLAG_HAS_RESIDUAL
    return out

# ---------------------------------------------------------------------------
# Structural validation, primitive fitting and mutations
# ---------------------------------------------------------------------------
def _finite_tree(node) -> bool:
    if isinstance(node, OperatorNode):
        return math.isfinite(float(node.k)) and _finite_tree(node.left) and _finite_tree(node.right)
    if isinstance(node, PrimitiveNode):
        arrs = [node.center, node.quat, node.scale, node.shape, node.fold_params]
        return (all(np.all(np.isfinite(a)) for a in arrs) and
                math.isfinite(float(node.amp)) and math.isfinite(float(node.bias)))
    if isinstance(node, DictRefNode):
        arrs = [node.center, node.quat, node.scale, node.fold_params]
        return (all(np.all(np.isfinite(a)) for a in arrs) and
                math.isfinite(float(node.amp)) and math.isfinite(float(node.bias)))
    if isinstance(node, LocalPolyDictNode):
        return math.isfinite(float(node.scale)) and math.isfinite(float(node.bias))
    if isinstance(node, PolyNode):
        return bool(np.all(np.isfinite(node.coeffs)))
    return False


def validate_ehsc_individual(ind: Individual, cfg: EHSCConfig) -> Tuple[bool, str]:
    try:
        if len(ind.dicts) > int(cfg.max_dictionary):
            return False, "dictionary budget exceeded"
        if not _finite_tree(ind.tree.root):
            return False, "non-finite root parameters"
        st = ind.tree.stats(True)
        if not st["valid"]:
            return False, "invalid root expression"
        if st["instructions"] > int(cfg.max_instructions):
            return False, "root instruction budget exceeded"
        if st["primitives"] > int(cfg.max_primitives):
            return False, "root primitive budget exceeded"
        if tree_depth(ind.tree.root) > int(cfg.max_tree_depth):
            return False, "root tree depth budget exceeded"
        for i, ent in enumerate(ind.dicts):
            tr = ent.get("tree")
            if tr is None or not _finite_tree(tr.root):
                return False, f"dictionary entry {i} invalid/non-finite"
            kind = int(ent.get("kind", 0))
            if kind not in (0, 1, 2):
                return False, f"dictionary entry {i} unsupported kind"
            s2 = tr.stats(False)
            if not s2["valid"] or s2["instructions"] < 1 or s2["instructions"] > 32:
                return False, f"dictionary entry {i} invalid instruction tree"
            if kind == 0 and (not isinstance(tr.root, PrimitiveNode) or s2["instructions"] != 1):
                return False, f"dictionary entry {i} primitive template invalid"
            if kind == 2 and (not isinstance(tr.root, PolyNode) or s2["instructions"] != 1):
                return False, f"dictionary entry {i} residual template invalid"
            if tree_depth(tr.root) > int(cfg.max_tree_depth):
                return False, f"dictionary entry {i} depth exceeded"
        for n, _ in iter_nodes(ind.tree.root):
            if isinstance(n, (DictRefNode, LocalPolyDictNode)):
                if n.dict_index < 0 or n.dict_index >= len(ind.dicts):
                    return False, "root dictionary reference out of range"
                if isinstance(n, LocalPolyDictNode) and int(ind.dicts[n.dict_index].get("kind", 0)) != 2:
                    return False, "polynomial template reference does not target kind 2"
                if isinstance(n, DictRefNode) and int(ind.dicts[n.dict_index].get("kind", 0)) == 2:
                    return False, "dict reference targets residual template"
        for ni, nd in enumerate(ind.nodes):
            if nd.kind == 1 and nd.tree is not None:
                return False, "inherit node carries a tree"
            if nd.kind != 1 and nd.tree is None:
                return False, "node missing expression tree"
            if nd.tree is not None:
                if not _finite_tree(nd.tree.root):
                    return False, f"node {ni} non-finite expression"
                s3 = nd.tree.stats(True)
                if not s3["valid"] or s3["instructions"] > 96:
                    return False, f"node {ni} invalid expression/instruction limit"
                for n, _ in iter_nodes(nd.tree.root):
                    if isinstance(n, (DictRefNode, LocalPolyDictNode)):
                        if n.dict_index < 0 or n.dict_index >= len(ind.dicts):
                            return False, f"node {ni} dictionary ref out of range"
                        if isinstance(n, LocalPolyDictNode) and int(ind.dicts[n.dict_index].get("kind", 0)) != 2:
                            return False, f"node {ni} poly template ref wrong kind"
        return True, "ok"
    except Exception as exc:
        return False, f"validation exception: {exc}"


def _context_subset(dataset: dict, n: int = 180, seed: int = 123) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    w = np.asarray(dataset.get("weight", np.ones(len(ref))), dtype=np.float64)
    prox = np.asarray(dataset.get("proximity", np.abs(ref)), dtype=np.float64)
    n = min(int(n), len(pos))
    rng = np.random.default_rng(seed)
    surf = np.where(prox < max(0.045, 0.08 * 0.62))[0]
    n_surf = min(len(surf), n // 2)
    idx = [rng.choice(len(pos), n - n_surf, replace=False, p=w / max(w.sum(), 1e-9))]
    if n_surf > 0:
        idx.append(rng.choice(surf, n_surf, replace=False))
    idx = np.unique(np.concatenate([np.atleast_1d(x) for x in idx]))[:n]
    return pos[idx], ref[idx], w[idx]


def _primitive_shape_for_type(typ: int, ext: np.ndarray) -> np.ndarray:
    ext = np.maximum(np.abs(ext), 0.015)
    sh = np.zeros(8)
    if typ == 0:
        sh[0] = float(np.mean(ext))
    elif typ in (1, 2, 3):
        sh[0:3] = ext
        if typ == 3:
            sh[3] = float(min(0.035, 0.25 * np.min(ext)))
    elif typ in (4, 5):
        sh[0] = float(max(ext[1] * 0.75, 0.02)); sh[1] = float(max(ext[0] * 0.65, 0.015))
    elif typ == 6:
        sh[0] = float(max(ext[1] * 0.75, 0.02)); sh[1] = float(max(ext[0] * 0.65, 0.015))
        sh[2] = float(max(ext[0] * 0.5, 0.012))
    elif typ == 7:
        sh[0] = float(max(ext[0] * 0.65, 0.03)); sh[1] = float(max(min(ext[1], ext[2]) * 0.35, 0.01))
    else:
        sh[0] = 0.0
    return sh


def fit_primitive_to_subtree(node, dicts: List[dict], pts: np.ndarray, cfg: EHSCConfig,
                             rng: np.random.Generator, typ: Optional[int] = None,
                             iters: int = 70) -> Optional[PrimitiveNode]:
    """Fit one primitive to the field represented by `node` on context points."""
    if len(pts) < 8:
        return None
    targets = node.eval(pts, dicts, np.zeros(3), cfg.root_half, 2)
    if not np.all(np.isfinite(targets)):
        return None
    prims = [n for n, _ in iter_nodes(node) if isinstance(n, PrimitiveNode)]
    if prims:
        centers = np.asarray([p.center for p in prims], dtype=np.float64)
        c = centers.mean(axis=0)
        ext = np.zeros(3)
        for p in prims:
            sc = np.maximum(np.abs(p.scale), 1e-3)
            sh = np.abs(p.shape[:3]) * sc
            ext = np.maximum(ext, np.abs(p.center - c) + np.maximum(sh, 0.03))
    else:
        c = np.zeros(3); ext = np.array([0.18, 0.16, 0.16])
    if typ is None:
        typ = int(rng.integers(0, 9))
    typ = int(np.clip(typ, 0, 8))
    prim = PrimitiveNode(typ, c, np.array([0.0, 0.0, 0.0, 1.0]), np.ones(3),
                         _primitive_shape_for_type(typ, ext), 1.0, 0.0, 0, np.zeros(4))
    weights = 1.0 / (0.04 + np.abs(targets))
    weights = np.clip(weights, 0.5, 16.0)
    def loss(pp: PrimitiveNode) -> float:
        vals = pp.eval(pts, [], np.zeros(3), 1.0, 2)
        if not np.all(np.isfinite(vals)):
            return 1e18
        e = vals - targets
        return float(np.sum(weights * e * e) / max(np.sum(weights), 1e-9))
    best = loss(prim)
    for it in range(int(iters)):
        cand = prim.copy()
        cool = max(0.22, 1.0 - it / max(1, iters))
        u = rng.random()
        if u < 0.35:
            cand.center = cand.center + rng.normal(0, 0.035 * cool, 3)
        elif u < 0.72:
            nsh = [1, 3, 3, 4, 2, 2, 3, 2, 1][cand.type]
            if cand.type == 8:
                cand.shape[0] += float(rng.normal(0, 0.025 * cool))
            else:
                cand.shape[:nsh] = np.maximum(np.abs(cand.shape[:nsh]) * np.exp(rng.normal(0, 0.12 * cool, nsh)), 0.008)
        elif u < 0.88:
            ang = float(rng.normal(0, 0.2 * cool)); ax = rng.normal(0, 1, 3); ax /= max(np.linalg.norm(ax), 1e-9)
            dq = np.array([ax[0] * math.sin(ang / 2), ax[1] * math.sin(ang / 2),
                           ax[2] * math.sin(ang / 2), math.cos(ang / 2)])
            x1, y1, z1, w1 = cand.quat; x2, y2, z2, w2 = dq
            q = np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                          w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])
            cand.quat = _quat_normalize(q)
        else:
            cand.scale = np.clip(cand.scale * math.exp(float(rng.normal(0, 0.12 * cool))), 0.2, 3.0)
            cand.amp = float(np.clip(cand.amp * math.exp(float(rng.normal(0, 0.06 * cool))), 0.1, 4.0))
            cand.bias = float(cand.bias + rng.normal(0, 0.01 * cool))
        l = loss(cand)
        if l < best:
            prim = cand; best = l
    q_tree = quantize_tree_params(ExprTree(prim), cfg.quant_bits, cfg.effective_quant_bits)
    if isinstance(q_tree.root, PrimitiveNode):
        return q_tree.root
    return prim


def _leaf_primitives(node) -> List[Tuple[PrimitiveNode, Tuple[str, ...]]]:
    return [(n, p) for n, p in iter_nodes(node) if isinstance(n, PrimitiveNode)]


def _operator_paths_with_primitive_children(root):
    out = []
    for n, p in iter_nodes(root):
        if isinstance(n, OperatorNode) and n.op != OP_ADD:
            if isinstance(n.left, PrimitiveNode) and isinstance(n.right, PrimitiveNode):
                out.append((n, p))
    return out


def _pick_operator_path(root, rng, include_add=False):
    ops = [(n, p) for n, p in iter_nodes(root) if isinstance(n, OperatorNode) and (include_add or n.op != OP_ADD)]
    if not ops:
        return None
    return ops[int(rng.integers(0, len(ops)))]


def mutate_ehsc(ind: Individual, rng: np.random.Generator, cfg: EHSCConfig,
                ctx_pos: np.ndarray, ctx_ref: np.ndarray, ctx_weight: np.ndarray,
                strategy: str = "hybrid", neural_guidance: Optional[Dict[str, Any]] = None,
                symmetry_info: Optional[Dict[str, Any]] = None,
                mutation_scale: float = 1.0) -> Tuple[bool, str]:
    """Apply one EHSC structural/parameter mutation to ind in place; validate semantics."""
    before_sig = structural_hash_individual(ind, cfg.quant_bits, cfg.effective_quant_bits)
    op_name = "none"
    changed = False

    def _remove_primitive():
        pick = _pick_operator_path(ind.tree.root, rng)
        if pick is None:
            return False
        node, path = pick
        # Prefer keeping the larger/more informative child when removing a leaf branch.
        if isinstance(node.left, PrimitiveNode) and not isinstance(node.right, PrimitiveNode):
            repl = node.right.copy()
        elif isinstance(node.right, PrimitiveNode) and not isinstance(node.left, PrimitiveNode):
            repl = node.left.copy()
        else:
            repl = node.left.copy() if rng.random() < 0.5 else node.right.copy()
        ind.tree.root = replace_path(ind.tree.root, path, repl)
        return True

    def _merge_primitives():
        pairs = _operator_paths_with_primitive_children(ind.tree.root)
        if pairs:
            node, path = pairs[int(rng.integers(0, len(pairs)))]
            typ = None
            if neural_guidance and neural_guidance.get("family") is not None and rng.random() < 0.5:
                typ = int(neural_guidance["family"])
            newp = fit_primitive_to_subtree(node, ind.dicts, ctx_pos, cfg, rng, typ=typ, iters=55)
            if newp is None:
                return False
            ind.tree.root = replace_path(ind.tree.root, path, newp)
            return True
        # Fallback: replace a non-root composite subtree with one fitted primitive.
        return _replace_subtree()

    def _replace_subtree():
        cands = [(n, p) for n, p in iter_nodes(ind.tree.root) if isinstance(n, OperatorNode) and len(p) > 0]
        if not cands:
            return False
        node, path = cands[int(rng.integers(0, len(cands)))]
        if rng.random() < 0.35:
            repl = node.left.copy() if rng.random() < 0.5 else node.right.copy()
        else:
            typ = int(neural_guidance["family"]) if (neural_guidance and neural_guidance.get("family") is not None and rng.random() < 0.4) else None
            repl = fit_primitive_to_subtree(node, ind.dicts, ctx_pos, cfg, rng, typ=typ, iters=45)
            if repl is None:
                return False
        ind.tree.root = replace_path(ind.tree.root, path, repl)
        return True

    def _simplify_csg():
        smooth_ops = [(n, p) for n, p in iter_nodes(ind.tree.root)
                      if isinstance(n, OperatorNode) and n.op in (OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT, OP_SMOOTH_SUBTRACT)]
        if smooth_ops:
            node, path = smooth_ops[int(rng.integers(0, len(smooth_ops)))]
            hard = {OP_SMOOTH_UNION: OP_UNION, OP_SMOOTH_INTERSECT: OP_INTERSECT, OP_SMOOTH_SUBTRACT: OP_SUBTRACT}[node.op]
            ind.tree = ExprTree(OperatorNode(hard, node.left.copy(), node.right.copy(), 0.0))
            return True
        prev = structural_hash_individual(ind, cfg.quant_bits, cfg.effective_quant_bits)
        ind.tree, _ = simplify_tree(ind.tree, ind.dicts, cfg.quant_bits, cfg.effective_quant_bits)
        return structural_hash_individual(ind, cfg.quant_bits, cfg.effective_quant_bits) != prev

    def _merge_equivalent():
        prev = structural_hash_individual(ind, cfg.quant_bits, cfg.effective_quant_bits)
        ind.tree, _ = simplify_tree(ind.tree, ind.dicts, cfg.quant_bits, cfg.effective_quant_bits)
        return structural_hash_individual(ind, cfg.quant_bits, cfg.effective_quant_bits) != prev

    def _change_family():
        prims = _leaf_primitives(ind.tree.root)
        if not prims:
            return False
        node, path = prims[int(rng.integers(0, len(prims)))]
        typ = None
        if neural_guidance and neural_guidance.get("family") is not None and rng.random() < 0.6:
            typ = int(neural_guidance["family"])
            if typ == node.type:
                typ = None
        if typ is None:
            choices = [t for t in range(9) if t != node.type]
            typ = int(rng.choice(choices))
        newp = fit_primitive_to_subtree(node, ind.dicts, ctx_pos, cfg, rng, typ=typ, iters=50)
        if newp is None:
            return False
        ind.tree.root = replace_path(ind.tree.root, path, newp)
        return True

    def _reorganize():
        ops = [(n, p) for n, p in iter_nodes(ind.tree.root)
               if isinstance(n, OperatorNode) and n.op in (OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT, OP_ADD)]
        for n, p in ops:
            if isinstance(n.left, OperatorNode) and n.left.op == n.op:
                a = n.left.left; b = n.left.right; c = n.right
                repl = OperatorNode(n.op, a.copy(), OperatorNode(n.left.op, b.copy(), c.copy(), n.left.k), n.k)
                ind.tree.root = replace_path(ind.tree.root, p, repl)
                return True
            if isinstance(n.right, OperatorNode) and n.right.op == n.op:
                a = n.left; b = n.right.left; c = n.right.right
                repl = OperatorNode(n.op, OperatorNode(n.right.op, a.copy(), b.copy(), n.right.k), c.copy(), n.k)
                ind.tree.root = replace_path(ind.tree.root, p, repl)
                return True
        # Fallback: commute operands of a smooth operator (changes noncanonical shape).
        if ops:
            n, p = ops[int(rng.integers(0, len(ops)))]
            ind.tree.root = replace_path(ind.tree.root, p, OperatorNode(n.op, n.right.copy(), n.left.copy(), n.k))
            return True
        return False

    def _reuse_composite():
        if not cfg.enable_composite_dictionary or len(ind.dicts) >= cfg.max_dictionary:
            return False
        # Try replacing an existing matching composite occurrence with an existing dictionary entry.
        for di, ent in enumerate(ind.dicts):
            if int(ent.get("kind", 0)) != 1 or ent.get("tree") is None:
                continue
            sig = _node_signature(ent["tree"].root, [], cfg.quant_bits, cfg.effective_quant_bits)
            tr, count = _replace_with_dict_refs(ind.tree.root, sig, di, cfg.quant_bits, cfg.effective_quant_bits)
            if count > 0:
                ind.tree = ExprTree(tr)
                ent["usage"] = int(ent.get("usage", 0)) + count
                return True
        # Extract a composite subtree into a new dictionary entry and replace occurrences.
        cands = [(n, p) for n, p in iter_nodes(ind.tree.root)
                 if isinstance(n, OperatorNode) and len(p) > 0 and _template_transform(n) is not None]
        if not cands:
            return False
        cands.sort(key=lambda npth: -count_instructions(npth[0]))
        node, path = cands[int(rng.integers(0, min(len(cands), max(2, len(cands) // 2))))]
        tf = _template_transform(node)
        if tf is None:
            return False
        troot, c, s = tf
        di = len(ind.dicts)
        ind.dicts.append({"id": di, "kind": 1, "flags": 0, "version": 1,
                          "tree": ExprTree(copy.deepcopy(troot)), "radius": float(s),
                          "error": 0.0, "lip": 2.0, "usage": 1,
                          "complexity": int(count_instructions(troot)), "canonical": True})
        sig = _node_signature(troot, [], cfg.quant_bits, cfg.effective_quant_bits)
        tr, count = _replace_with_dict_refs(ind.tree.root, sig, di, cfg.quant_bits, cfg.effective_quant_bits)
        if count <= 0:
            ind.dicts.pop()
            return False
        ind.tree = ExprTree(tr)
        ind.dicts[-1]["usage"] = int(count)
        return True

    def _symmetry_fold():
        if not cfg.enable_symmetry:
            return False
        prims = _leaf_primitives(ind.tree.root)
        if not prims:
            return False
        node, path = prims[int(rng.integers(0, len(prims)))]
        new = node.copy()
        if symmetry_info and symmetry_info.get("mirror") and rng.random() < 0.75:
            cand = symmetry_info["mirror"][int(rng.integers(0, len(symmetry_info["mirror"])))]
            axis = int(cand["axis"]); offset = float(cand.get("offset", 0.0))
        else:
            axis = int(rng.integers(0, 3)); offset = 0.0
        bit = [FOLD_MIRROR_X, FOLD_MIRROR_Y, FOLD_MIRROR_Z][axis]
        new.fold_flags = int(new.fold_flags) | bit
        # Align primitive center to the mirror plane for an axis-aligned fold.
        new.center = np.asarray(new.center, dtype=np.float64).copy()
        new.center[axis] = offset
        new.quat = np.array([0.0, 0.0, 0.0, 1.0])
        new.scale = np.ones(3)
        # Scale shape to cover half-space extent; optimize shape extents by coarse fitting.
        new.shape = np.maximum(np.abs(new.shape) * 1.35, 0.03)
        ind.tree.root = replace_path(ind.tree.root, path, new)
        return True

    def _repetition_fold():
        prims = _leaf_primitives(ind.tree.root)
        if not prims:
            return False
        node, path = prims[int(rng.integers(0, len(prims)))]
        new = node.copy()
        if symmetry_info and symmetry_info.get("repetition") and rng.random() < 0.75:
            cand = symmetry_info["repetition"][int(rng.integers(0, len(symmetry_info["repetition"])))]
            axis = int(cand["axis"]); period = float(cand["period"])
        else:
            axis = int(rng.integers(0, 3)); period = float(rng.uniform(0.18, 0.42))
        bit = [FOLD_REPEAT_X, FOLD_REPEAT_Y, FOLD_REPEAT_Z][axis]
        new.fold_flags = int(new.fold_flags) | bit
        new.fold_params = np.asarray(new.fold_params, dtype=np.float64).copy()
        new.fold_params[axis] = float(max(0.05, period))
        if symmetry_info and symmetry_info.get("radial") and rng.random() < 0.4:
            rc = symmetry_info["radial"][int(rng.integers(0, len(symmetry_info["radial"])))]
            new.fold_flags |= FOLD_RADIAL
            new.fold_params[3] = float(rc.get("order", 4))
        ind.tree.root = replace_path(ind.tree.root, path, new)
        return True

    def _parameter():
        prims = _leaf_primitives(ind.tree.root)
        ops = [(n, p) for n, p in iter_nodes(ind.tree.root)
               if isinstance(n, OperatorNode) and n.op in (OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT, OP_SMOOTH_SUBTRACT) and len(p) > 0]
        if not prims and not ops:
            return False
        if ops and (not prims or rng.random() < 0.25):
            n, path = ops[int(rng.integers(0, len(ops)))]
            k = float(max(0.001, abs(n.k) + rng.normal(0, 0.015 * mutation_scale)))
            ind.tree.root = replace_path(ind.tree.root, path, OperatorNode(n.op, n.left.copy(), n.right.copy(), k))
            return True
        node, path = prims[int(rng.integers(0, len(prims)))]
        new = node.copy()
        new.center = new.center + rng.normal(0, 0.028 * mutation_scale, 3)
        ang = float(rng.normal(0, 0.14 * mutation_scale)); ax = rng.normal(0, 1, 3); ax /= max(np.linalg.norm(ax), 1e-9)
        dq = np.array([ax[0] * math.sin(ang / 2), ax[1] * math.sin(ang / 2),
                       ax[2] * math.sin(ang / 2), math.cos(ang / 2)])
        x1, y1, z1, w1 = new.quat; x2, y2, z2, w2 = dq
        q = np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])
        new.quat = _quat_normalize(q)
        new.scale = np.clip(new.scale * math.exp(float(rng.normal(0, 0.10 * mutation_scale))), 0.15, 4.0)
        if new.type != 8:
            nsh = [1, 3, 3, 4, 2, 2, 3, 2][new.type]
            new.shape[:nsh] = np.maximum(np.abs(new.shape[:nsh]) * np.exp(rng.normal(0, 0.07 * mutation_scale, nsh)), 0.008)
        else:
            new.shape[0] = float(new.shape[0] + rng.normal(0, 0.02 * mutation_scale))
        new.amp = float(np.clip(new.amp * math.exp(float(rng.normal(0, 0.06 * mutation_scale))), 0.1, 4.0))
        new.bias = float(new.bias + rng.normal(0, 0.003 * mutation_scale))
        ind.tree.root = replace_path(ind.tree.root, path, new)
        return True

    def _add_primitive():
        if count_primitives_tree(ind.tree.root) >= cfg.max_primitives:
            return False
        if len(ctx_pos) and rng.random() < 0.8:
            # Prefer context point with largest conceptual error (unknown here); sample near surface.
            c = ctx_pos[int(rng.integers(0, len(ctx_pos)))] + rng.normal(0, 0.04, 3)
        else:
            c = rng.uniform(-cfg.root_half * 0.7, cfg.root_half * 0.7, 3)
        typ = None
        if neural_guidance and neural_guidance.get("family") is not None and rng.random() < 0.7:
            typ = int(neural_guidance["family"])
        if typ is None:
            typ = int(rng.choice([0, 1, 2, 3, 4, 5, 6]))
        # Fit a small primitive to a sphere around the selected point? Use random compact default.
        s = float(rng.uniform(0.08, 0.24))
        ext = np.array([s, s * rng.uniform(0.6, 1.1), s * rng.uniform(0.6, 1.1)])
        shape = _primitive_shape_for_type(typ, ext)
        prim = PrimitiveNode(typ, c, np.array([0.0, 0.0, 0.0, 1.0]), np.ones(3), shape, 1.0, 0.0, 0, np.zeros(4))
        op = int(rng.choice([OP_UNION, OP_SMOOTH_UNION, OP_SMOOTH_UNION, OP_SUBTRACT, OP_INTERSECT]))
        k = float(rng.uniform(0.01, 0.10)) if op in (OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT, OP_SMOOTH_SUBTRACT) else 0.0
        ind.tree.root = OperatorNode(op, ind.tree.root, prim, k)
        return True

    pools = {
        "accuracy": [("parameter", _parameter), ("parameter", _parameter), ("change_type", _change_family), ("add_primitive", _add_primitive)],
        "primitive_reduction": [("remove_primitive", _remove_primitive), ("merge_primitives", _merge_primitives),
                                ("replace_subtree", _replace_subtree), ("simplify_csg", _simplify_csg)],
        "structural": [("remove_primitive", _remove_primitive), ("merge_primitives", _merge_primitives),
                       ("replace_subtree", _replace_subtree), ("simplify_csg", _simplify_csg),
                       ("merge_equivalent", _merge_equivalent), ("reorganize", _reorganize)],
        "dictionary": [("reuse_composite", _reuse_composite), ("simplify_csg", _simplify_csg),
                       ("reorganize", _reorganize)],
        "octree_pruning": [("remove_primitive", _remove_primitive), ("replace_subtree", _replace_subtree),
                           ("simplify_csg", _simplify_csg)],
        "residual": [("parameter", _parameter), ("simplify_csg", _simplify_csg), ("remove_primitive", _remove_primitive)],
        "quantization": [("parameter", _parameter), ("change_type", _change_family), ("simplify_csg", _simplify_csg)],
        "symmetry": [("symmetry_fold", _symmetry_fold), ("repetition_fold", _repetition_fold),
                     ("symmetry_fold", _symmetry_fold), ("remove_primitive", _remove_primitive)],
        "hybrid": [("parameter", _parameter), ("remove_primitive", _remove_primitive),
                   ("merge_primitives", _merge_primitives), ("replace_subtree", _replace_subtree),
                   ("simplify_csg", _simplify_csg), ("merge_equivalent", _merge_equivalent),
                   ("reorganize", _reorganize), ("reuse_composite", _reuse_composite),
                   ("change_type", _change_family), ("add_primitive", _add_primitive),
                   ("symmetry_fold", _symmetry_fold), ("repetition_fold", _repetition_fold)],
    }
    pool = pools.get(strategy, pools["hybrid"])
    # Try a small number of times until a validation-valid mutation is produced.
    for _attempt in range(4):
        op_name, fn = pool[int(rng.integers(0, len(pool)))]
        snapshot_tree = ind.tree.copy(); snapshot_dicts = copy.deepcopy(ind.dicts); snapshot_nodes = copy.deepcopy(ind.nodes)
        try:
            ok = bool(fn())
        except Exception:
            ok = False
        if ok:
            ind.tree, _ = simplify_tree(ind.tree, ind.dicts, cfg.quant_bits, cfg.effective_quant_bits)
            prune_dictionary_cost_aware(ind, cfg)
            valid, _why = validate_ehsc_individual(ind, cfg)
            if valid:
                changed = structural_hash_individual(ind, cfg.quant_bits, cfg.effective_quant_bits) != before_sig
                if changed:
                    ind.nodes = []
                    return True, op_name
        ind.tree = snapshot_tree; ind.dicts = snapshot_dicts; ind.nodes = snapshot_nodes
    return False, op_name


def polish_root_parameters(ind: Individual, ctx_pos: np.ndarray, ctx_ref: np.ndarray,
                           ctx_weight: np.ndarray, cfg: EHSCConfig,
                           rng: np.random.Generator, iterations: int = 40) -> Individual:
    """Deterministic weighted SDF coordinate hill climb on root primitive parameters."""
    out = ind.copy()
    if len(ctx_pos) < 8:
        return out
    def loss(tree: ExprTree) -> float:
        pred = tree.eval(ctx_pos, out.dicts, np.zeros(3), cfg.root_half, 2)
        if not np.all(np.isfinite(pred)):
            return 1e18
        e = pred - ctx_ref
        w = ctx_weight * (1.0 + 2.0 * np.exp(-(np.abs(ctx_ref) / max(0.12, 0.2 * cfg.root_half)) ** 2))
        return float(np.sum(w * e * e) / max(np.sum(w), 1e-9))
    prim_paths = _leaf_primitives(out.tree.root)
    if not prim_paths:
        return out
    best = loss(out.tree)
    for it in range(int(iterations)):
        node, path = prim_paths[int(rng.integers(0, len(prim_paths)))]
        # Re-fetch current node at path because replaced copies may change identity but path stays valid.
        cur_node = get_path(out.tree.root, path)
        if not isinstance(cur_node, PrimitiveNode):
            continue
        cand = cur_node.copy()
        cool = max(0.2, 1.0 - it / max(1, iterations))
        u = rng.random()
        if u < 0.30:
            cand.center = cand.center + rng.normal(0, 0.022 * cool, 3)
        elif u < 0.62:
            nsh = [1, 3, 3, 4, 2, 2, 3, 2, 1][cand.type]
            if cand.type == 8:
                cand.shape[0] += float(rng.normal(0, 0.02 * cool))
            else:
                cand.shape[:nsh] = np.maximum(np.abs(cand.shape[:nsh]) * np.exp(rng.normal(0, 0.08 * cool, nsh)), 0.008)
        elif u < 0.78:
            cand.scale = np.clip(cand.scale * math.exp(float(rng.normal(0, 0.08 * cool))), 0.15, 4.0)
        elif u < 0.90:
            ang = float(rng.normal(0, 0.12 * cool)); ax = rng.normal(0, 1, 3); ax /= max(np.linalg.norm(ax), 1e-9)
            dq = np.array([ax[0] * math.sin(ang / 2), ax[1] * math.sin(ang / 2),
                           ax[2] * math.sin(ang / 2), math.cos(ang / 2)])
            x1, y1, z1, w1 = cand.quat; x2, y2, z2, w2 = dq
            q = np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                          w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])
            cand.quat = _quat_normalize(q)
        else:
            cand.amp = float(np.clip(cand.amp * math.exp(float(rng.normal(0, 0.05 * cool))), 0.1, 4.0))
            cand.bias = float(cand.bias + rng.normal(0, 0.004 * cool))
        trial_root = replace_path(out.tree.root, path, cand)
        trial_tree = ExprTree(trial_root)
        l = loss(trial_tree)
        if l < best:
            best = l; out.tree = trial_tree
    out.tree = quantize_tree_params(out.tree, cfg.quant_bits, cfg.effective_quant_bits)
    out.tree, _ = simplify_tree(out.tree, out.dicts, cfg.quant_bits, cfg.effective_quant_bits)
    return out

# ---------------------------------------------------------------------------
# Root proposal generation, multi-strategy evolution and rate-distortion pipeline
# ---------------------------------------------------------------------------
STRATEGY_PROFILE = {
    "accuracy": "maximum_accuracy", "primitive_reduction": "high_compression",
    "structural": "balanced", "dictionary": "balanced",
    "octree_pruning": "high_compression", "residual": "balanced",
    "quantization": "balanced", "symmetry": "balanced", "hybrid": "balanced",
}


def _fit_cluster_ellipsoid(points: np.ndarray, pad: float = 0.02, scale_fac: float = 1.25) -> PrimitiveNode:
    c = points.mean(axis=0)
    q = points - c
    if len(q) >= 3:
        cov = q.T @ q / max(len(q), 1)
        try:
            vals, vecs = np.linalg.eigh(cov)
            order = np.argsort(vals)[::-1]
            vals = vals[order]; vecs = vecs[:, order]
            if np.linalg.det(vecs) < 0:
                vecs[:, -1] *= -1.0
            ext = np.sqrt(np.maximum(vals, 1e-6)) * scale_fac + pad
            quat = quat_from_matrix(vecs.T)
        except Exception:
            ext = np.array([0.12, 0.12, 0.12]); quat = np.array([0, 0, 0, 1.0])
    else:
        ext = np.array([0.12, 0.12, 0.12]); quat = np.array([0, 0, 0, 1.0])
    ext = np.maximum(ext, 0.018)
    shape = np.zeros(8); shape[0:3] = ext
    return PrimitiveNode(1, c, _quat_normalize(quat), np.ones(3), shape, 1.0, 0.0, 0, np.zeros(4))


def greedy_cluster_union(dataset: dict, cfg: EHSCConfig, k: int, substrate: int, rng: np.random.Generator,
                         opt_iters: int = 800) -> Tuple[ExprTree, Dict[str, Any]]:
    """Fit a smooth union of k ellipsoids via deterministic clustering + stochastic parameter refinement."""
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    prox = np.asarray(dataset.get("proximity", np.abs(ref)), dtype=np.float64)
    base_pts = np.vstack([pos[prox < 0.06], pos[ref < 0][::3]])
    if len(base_pts) < k * 4:
        base_pts = pos
    labels, _ = _kmeans(base_pts, int(k), np.random.default_rng(int(cfg.seed) + 42), iterations=10)
    leaves = []
    for j in range(int(k)):
        m = labels == j
        pts = base_pts[m]
        if len(pts) < 5:
            continue
        leaves.append(_fit_cluster_ellipsoid(pts))
    if not leaves:
        leaves = [_fit_cluster_ellipsoid(base_pts)]
    root = leaves[0]
    for l in leaves[1:]:
        root = OperatorNode(OP_SMOOTH_UNION, root, l, 0.03)
    ctx_pos, ctx_ref, ctx_w = _context_subset(dataset, n=360, seed=int(cfg.seed) + 17)
    # Build smooth-union tree; optimize leaf parameters on weighted surface-heavy context.
    surf_w = np.ones(len(ctx_ref))
    surf_w *= (1.0 + 3.0 * np.exp(-(np.abs(ctx_ref) / max(0.06, 0.1 * cfg.root_half)) ** 2))
    def loss(tree: ExprTree) -> float:
        pred = tree.eval(ctx_pos, [], np.zeros(3), cfg.root_half, 2)
        if not np.all(np.isfinite(pred)):
            return 1e18
        e = pred - ctx_ref
        sm = ctx_ref < 0.0
        score = float(np.sum(ctx_w * surf_w * e * e) / max(np.sum(ctx_w * surf_w), 1e-9))
        # small constraint against far-field blowup
        score += 0.02 * float(np.max(np.abs(e)) ** 2)
        return score
    tree = ExprTree(root)
    best = loss(tree)
    if opt_iters > 0 and len(leaves) > 0:
        for it in range(int(opt_iters)):
            # Pick random primitive path in current tree.
            prims = _leaf_primitives(tree.root)
            if not prims:
                break
            node, path = prims[int(rng.integers(0, len(prims)))]
            cand = node.copy()
            cool = max(0.22, 1.0 - it / max(1, int(opt_iters)))
            u = rng.random()
            if u < 0.36:
                cand.center = cand.center + rng.normal(0, 0.045 * cool, 3)
            elif u < 0.72:
                cand.shape[:3] = np.maximum(np.abs(cand.shape[:3]) * np.exp(rng.normal(0, 0.10 * cool, 3)), 0.012)
            else:
                if rng.random() < 0.55:
                    ang = float(rng.normal(0, 0.18 * cool)); ax = rng.normal(0, 1, 3); ax /= max(np.linalg.norm(ax), 1e-9)
                    dq = np.array([ax[0] * math.sin(ang / 2), ax[1] * math.sin(ang / 2),
                                   ax[2] * math.sin(ang / 2), math.cos(ang / 2)])
                    x1, y1, z1, w1 = cand.quat; x2, y2, z2, w2 = dq
                    q = np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                                  w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])
                    cand.quat = _quat_normalize(q)
                else:
                    # optimize smooth union radius occasionally
                    ops = [(n, p) for n, p in iter_nodes(tree.root) if isinstance(n, OperatorNode) and n.op == OP_SMOOTH_UNION]
                    if ops:
                        on, opath = ops[int(rng.integers(0, len(ops)))]
                        kk = float(max(0.001, on.k + rng.normal(0, 0.015 * cool)))
                        trial = ExprTree(replace_path(tree.root, opath, OperatorNode(on.op, on.left.copy(), on.right.copy(), kk)))
                        l = loss(trial)
                        if l < best:
                            best = l; tree = trial
                        continue
            trial = ExprTree(replace_path(tree.root, path, cand))
            l = loss(trial)
            if l < best:
                best = l; tree = trial
    tree = quantize_tree_params(tree, cfg.quant_bits, cfg.effective_quant_bits)
    tree, _ = simplify_tree(tree, [], cfg.quant_bits, cfg.effective_quant_bits)
    return tree, {"k": int(len(leaves)), "loss": float(best), "opt_iters": int(opt_iters)}


def _initial_root_candidates(dataset: dict, cfg: EHSCConfig, field: Optional[EHSCGeometryField],
                             rng: np.random.Generator, symmetry_info: Optional[dict]) -> List[Individual]:
    roots: List[Tuple[ExprTree, Dict[str, Any]]] = []
    ks = [4, 8, 12, 16] if cfg.population >= 8 else [4, 8]
    base_iters = int(getattr(cfg, "root_opt_iters", 1200))
    for i, k in enumerate(ks):
        iters = base_iters if k <= 12 else int(base_iters * 1.25)
        tr, info = greedy_cluster_union(dataset, cfg, k=k, substrate=i, rng=rng, opt_iters=iters)
        roots.append((tr, {"method": "greedy_cluster_union", **info}))
    if field is not None:
        for tr in neural_proposals(field, dataset, cfg, rng, count=max(2, min(4, cfg.population // 4))):
            roots.append((quantize_tree_params(tr, cfg.quant_bits, cfg.effective_quant_bits),
                          {"method": "neural_geometry_proposal"}))
    # Add a compact 2-primitive smooth-union baseline for structural simplification diversity.
    try:
        tr2, info2 = greedy_cluster_union(dataset, cfg, k=2, substrate=99, rng=rng,
                                          opt_iters=max(100, base_iters // 3))
        roots.append((tr2, {"method": "greedy_cluster_union_compact", **info2}))
    except Exception:
        pass
    out: List[Individual] = []
    seen = set()
    for tr, info in roots:
        tr, _ = simplify_tree(tr, [], cfg.quant_bits, cfg.effective_quant_bits)
        h = structural_hash(tr, [], cfg.quant_bits, cfg.effective_quant_bits)
        if h in seen:
            continue
        seen.add(h)
        ind = Individual(tree=tr, dicts=[], nodes=[], generation=0)
        ind.uid = len(out)
        out.append(ind)
    return out


def _assign_initial_populations(seeds: List[Individual], cfg: EHSCConfig,
                                dataset: dict, field: Optional[EHSCGeometryField]) -> Dict[str, List[Individual]]:
    pops: Dict[str, List[Individual]] = {}
    prepared = []
    for s in seeds:
        try:
            ind = prepare_ehsc_individual(s.copy(), dataset, cfg, "balanced", compute_normal=True)
            prepared.append(ind)
        except Exception:
            continue
    if not prepared:
        # Extreme fallback: a trivial sphere if no proposal validates.
        p = PrimitiveNode(0, np.zeros(3), np.array([0, 0, 0, 1.0]), np.ones(3),
                          np.array([0.3, 0, 0, 0, 0, 0, 0, 0]), 1.0, 0.0, 0, np.zeros(4))
        ind = prepare_ehsc_individual(Individual(tree=ExprTree(p), nodes=[], generation=0),
                                      dataset, cfg, "balanced", compute_normal=True)
        prepared = [ind]
    prepared.sort(key=lambda x: ehsc_objective(x.metrics, cfg, "maximum_accuracy"))
    pps = max(1, int(cfg.population_per_strategy))
    for si, strat in enumerate(cfg.strategies):
        pop: List[Individual] = []
        for k in range(pps):
            base = prepared[(si + k) % len(prepared)].copy()
            base.strategy = strat  # type: ignore[attr-defined]
            base.uid = si * 100 + k
            base.generation = 0
            # small initial variation for non-accuracy strategies
            if si > 0 and k > 0 or (si > 0 and len(prepared) == 1):
                base, rng0 = base, np.random.default_rng(int(cfg.seed) + si * 31 + k)
                ctx_pos, ctx_ref, ctx_w = _context_subset(dataset, n=120, seed=int(cfg.seed) + si)
                mutate_ehsc(base, rng0, cfg, ctx_pos, ctx_ref, ctx_w, strat, None,
                             base.metrics.get("symmetry", None) if isinstance(base.metrics, dict) else None, 0.8)
                try:
                    base = prepare_ehsc_individual(base, dataset, cfg, STRATEGY_PROFILE.get(strat, "balanced"), compute_normal=True)
                except Exception:
                    base = prepared[(si + k) % len(prepared)].copy(); base.strategy = strat  # type: ignore[attr-defined]
            pop.append(base)
        pops[strat] = pop
    return pops


def _collect_pareto_archive(candidates: Iterable[Individual], max_size: int = 64) -> List[Individual]:
    uniq: Dict[str, Individual] = {}
    for c in candidates:
        h = structural_hash_individual(c, 16, None)
        if h not in uniq:
            uniq[h] = c.copy()
    arr = list(uniq.values())
    if not arr:
        return []
    fronts = non_dominated_sort(arr)
    first = [arr[i] for i in fronts[0]] if fronts else arr
    first.sort(key=lambda x: x.metrics.get("core_bytes", 1e18))
    return first[:max_size]


def evolve_ehsc_root(seeds: List[Individual], dataset: dict, cfg: EHSCConfig,
                     field: Optional[EHSCGeometryField], symmetry_info: Optional[dict],
                     rng: np.random.Generator, t_start: float,
                     seed_individuals: Optional[List[Individual]] = None) -> Tuple[Dict[str, List[Individual]], List[Individual], List[dict], Dict[str, Any]]:
    pops = _assign_initial_populations(seeds, cfg, dataset, field)
    global_archive: Dict[str, Individual] = {}
    # Preserve all optimized initial seeds (not only mutated strategy populations).
    for ind in (seed_individuals or []):
        h = structural_hash_individual(ind, cfg.quant_bits, cfg.effective_quant_bits)
        global_archive[h] = ind.copy()
    for pop in pops.values():
        for ind in pop:
            h = structural_hash_individual(ind, cfg.quant_bits, cfg.effective_quant_bits)
            global_archive[h] = ind.copy()
    history = []
    eval_count = 0; cache_hits = 0
    dedup_cache: Dict[str, Individual] = {}
    stall = {s: 0 for s in cfg.strategies}
    best_prev = {s: 1e18 for s in cfg.strategies}
    ctx_pos, ctx_ref, ctx_w = _context_subset(dataset, n=170, seed=int(cfg.seed) + 5)
    seeds_info = {"initial_candidates": len(seeds), "strategies": list(cfg.strategies),
                  "population_per_strategy": int(cfg.population_per_strategy)}
    for gen in range(int(cfg.generations)):
        gen_candidates: List[Individual] = []
        gen_best = None; gen_best_obj = 1e18
        # Progressive complexity schedule tightens caps in early generations and relaxes toward final.
        sched = 0.72 + 0.28 * (gen + 1) / max(1, int(cfg.generations))
        cfg_gen = copy.copy(cfg)
        cfg_gen.max_primitives = max(2, int(round(cfg.max_primitives * sched)))
        cfg_gen.max_instructions = max(8, int(round(cfg.max_instructions * sched)))
        cfg_gen.max_dictionary = max(0, int(round(cfg.max_dictionary * sched)))
        for strat in cfg.strategies:
            pop = pops.get(strat, [])
            if not pop:
                continue
            new_pop: List[Individual] = []
            # Elitism: preserve best individual.
            pop_sorted = sorted(pop, key=lambda x: ehsc_objective(x.metrics, cfg_gen, STRATEGY_PROFILE.get(strat, "balanced")))
            elite = pop_sorted[0]
            new_pop.append(elite.copy())
            profile = STRATEGY_PROFILE.get(strat, "balanced")
            attempts = max(1, int(cfg.population_per_strategy))
            for ci in range(attempts):
                parent = pop[int(rng.integers(0, len(pop)))]
                child = parent.copy()
                # Migration: occasionally adopt a global elite from another strategy.
                if gen > 0 and rng.random() < 0.16 and global_archive:
                    donor = list(global_archive.values())[int(rng.integers(0, len(global_archive)))].copy()
                    child = donor
                    child.strategy = strat  # type: ignore[attr-defined]
                # Adaptive mutation rate increases when a strategy has stagnated.
                mut_scale = min(1.8, 0.85 + 0.25 * stall.get(strat, 0))
                guidance = neural_guided_operator(field, dataset, cfg_gen, rng) if field is not None else None
                changed, opname = mutate_ehsc(child, rng, cfg_gen, ctx_pos, ctx_ref, ctx_w, strat, guidance, symmetry_info, mut_scale)
                if not changed and rng.random() < 0.35:
                    changed, opname = mutate_ehsc(child, rng, cfg_gen, ctx_pos, ctx_ref, ctx_w, "hybrid", guidance, symmetry_info, mut_scale)
                if strat in ("accuracy", "hybrid") and rng.random() < 0.5:
                    child = polish_root_parameters(child, ctx_pos, ctx_ref, ctx_w, cfg_gen, rng,
                                                   iterations=18 if strat == "accuracy" else 10)
                if strat == "dictionary" or (strat == "hybrid" and gen % 2 == 0 and rng.random() < 0.35):
                    child, dict_info = apply_composite_dictionary(child, dataset, cfg_gen, profile, min_uses=2, max_entries=2)
                # Validate budgets and evaluate quantized candidate.
                try:
                    child = prepare_ehsc_individual(child, dataset, cfg_gen, profile, compute_normal=True)
                except Exception:
                    continue
                h = structural_hash_individual(child, cfg_gen.quant_bits, cfg_gen.effective_quant_bits)
                if h in dedup_cache:
                    cached = dedup_cache[h]
                    child.metrics = copy.deepcopy(cached.metrics)
                    eval_count += 1; cache_hits += 1
                else:
                    dedup_cache[h] = child.copy()
                    eval_count += 1
                # Final hard constraints apply to independently validated profile selection;
                # intermediate root evolution keeps diverse candidates and penalizes error via J.
                if not all(math.isfinite(float(child.metrics.get(k, 0.0))) for k in
                           ("core_bytes", "sdf_rms", "surface_max", "normal_mean_deg", "gpu_eval_cost")):
                    continue
                child.generation = gen; child.strategy = strat  # type: ignore[attr-defined]
                child.uid = len(dedup_cache) + gen * 1000
                new_pop.append(child)
                gen_candidates.append(child)
                global_archive[h] = child.copy()
                if child.metrics.get("objective", 1e18) < gen_best_obj:
                    gen_best_obj = float(child.metrics["objective"]); gen_best = child
            # Diversity maintenance: cap duplicate structural hashes in strategy population.
            uniq_pop = []
            seen = set()
            for ind in sorted(new_pop, key=lambda x: ehsc_objective(x.metrics, cfg_gen, STRATEGY_PROFILE.get(strat, "balanced"))):
                h = structural_hash_individual(ind, cfg_gen.quant_bits, cfg_gen.effective_quant_bits)
                if h in seen:
                    continue
                seen.add(h); uniq_pop.append(ind)
                if len(uniq_pop) >= max(1, int(cfg.population_per_strategy)):
                    break
            # Restart if no improvement and unique count low: inject random mutation of global elite.
            best_now = min((ehsc_objective(x.metrics, cfg_gen, profile) for x in pop), default=1e18)
            if len(uniq_pop) < max(1, int(cfg.population_per_strategy)) and global_archive:
                donor = list(global_archive.values())[int(rng.integers(0, len(global_archive)))].copy()
                donor.strategy = strat  # type: ignore[attr-defined]
                uniq_pop.append(donor)
            pops[strat] = uniq_pop
            cur_best = min((ehsc_objective(x.metrics, cfg_gen, profile) for x in uniq_pop), default=1e18)
            if cur_best >= best_prev[strat] - 1e-6:
                stall[strat] = stall.get(strat, 0) + 1
            else:
                stall[strat] = 0
            best_prev[strat] = min(best_prev.get(strat, 1e18), cur_best)
        # Archive and Pareto stats.
        archive_list = _collect_pareto_archive(list(global_archive.values()))
        best_all = min(archive_list or list(global_archive.values()),
                       key=lambda x: ehsc_objective(x.metrics, cfg, "balanced")) if global_archive else None
        if best_all is not None and (gen_best is None or
                                     ehsc_objective(best_all.metrics, cfg, "balanced") < ehsc_objective(gen_best.metrics, cfg, "balanced")):
            gen_best = best_all
        hist_entry = {
            "generation": gen,
            "best_fitness": float(gen_best.metrics.get("objective", 1e18)) if gen_best else 0.0,
            "best_core_bytes": int(gen_best.metrics.get("core_bytes", 0)) if gen_best else 0,
            "best_sdf_rms": float(gen_best.metrics.get("sdf_rms", 0.0)) if gen_best else 0.0,
            "best_surface_rms": float(gen_best.metrics.get("surface_rms", 0.0)) if gen_best else 0.0,
            "best_surface_max": float(gen_best.metrics.get("surface_max", 0.0)) if gen_best else 0.0,
            "best_normal_deg": float(gen_best.metrics.get("normal_mean_deg", 0.0)) if gen_best else 0.0,
            "best_primitives": int(gen_best.metrics.get("primitives", 0)) if gen_best else 0,
            "best_instructions": int(gen_best.metrics.get("instructions", 0)) if gen_best else 0,
            "best_dictionary_entries": int(gen_best.metrics.get("dictionary_entries", 0)) if gen_best else 0,
            "archive_size": len(archive_list),
            "unique_candidates": len(global_archive),
            "evaluations": eval_count,
            "cache_hits": cache_hits,
            "stall": dict(stall),
            "budget_scale": float(sched),
            "strategy_best": {s: float(best_prev.get(s, 0.0)) for s in cfg.strategies},
        }
        history.append(hist_entry)
        _log(cfg, f"[EHSC] gen {gen}: best core={hist_entry['best_core_bytes']}B prms={hist_entry['best_primitives']} "
                  f"instr={hist_entry['best_instructions']} surf_rms={hist_entry['best_surface_rms']:.5f} "
                  f"surf_max={hist_entry['best_surface_max']:.5f} normal={hist_entry['best_normal_deg']:.2f} archive={hist_entry['archive_size']}")
        if cfg.status_callback:
            cfg.status_callback({"generation": gen, "best": hist_entry, "history": history})
        if time.time() - t_start > cfg.time_limit and gen < int(cfg.generations) - 1:
            _log(cfg, f"[EHSC] time limit reached after generation {gen}")
            break
    archive_list = _collect_pareto_archive(list(global_archive.values()))
    info = dict(seeds_info)
    info.update({"evaluations": eval_count, "cache_hits": cache_hits, "unique_candidates": len(global_archive),
                 "archive_size": len(archive_list)})
    return pops, archive_list, history, info


def prune_to_depth(ind: Individual, cutoff: int, cfg: EHSCConfig) -> Individual:
    """Return variant containing only nodes with depth <= cutoff (higher LODs standalone)."""
    collapses = [i for i, nd in enumerate(ind.nodes) if nd.first_child >= 0 and nd.depth >= int(cutoff)]
    if not collapses and all(nd.depth <= int(cutoff) for nd in ind.nodes):
        out = ind.copy()
    else:
        out = _collapse_subtrees(ind, collapses)
    # Ensure no node deeper than cutoff remains.
    if any(nd.depth > int(cutoff) for nd in out.nodes):
        keep_nodes = [nd for nd in out.nodes if nd.depth <= int(cutoff)]
        # Rebuild contiguous parent mapping by original ordering (parents always precede children).
        mapping = {}
        newnodes = []
        old_nodes = out.nodes
        for old_i, nd in enumerate(old_nodes):
            if nd.depth <= int(cutoff):
                mapping[old_i] = len(newnodes)
                nn = copy.copy(nd); nn.center = nd.center.copy()
                nn.tree = nd.tree.copy() if nd.tree is not None else None
                nn.error_bounds = list(nd.error_bounds); nn.rms_bounds = list(nd.rms_bounds)
                newnodes.append(nn)
        for nn in newnodes:
            if nn.parent >= 0:
                nn.parent = mapping.get(nn.parent, -1)
            if nn.first_child >= 0:
                if nn.first_child in mapping:
                    nn.first_child = mapping[nn.first_child]
                else:
                    nn.first_child = -1; nn.flags |= NODE_FLAG_LEAF
        out.nodes = newnodes
    return out


def _safe_json_metadata(obj):
    if isinstance(obj, dict):
        return {str(k): _safe_json_metadata(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_safe_json_metadata(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj) if isinstance(obj, np.floating) else int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def export_ehsc_model(ind: Individual, out_dir: str, name: str, cfg: EHSCConfig,
                      metadata: Dict[str, Any]) -> Tuple[str, str]:
    model = ind.to_model(cfg)
    _finalize_lods_and_bounds(model)
    model.metadata = _safe_json_metadata(metadata)
    os.makedirs(out_dir, exist_ok=True)
    nevs = os.path.join(out_dir, f"{name}.nevs" if name != "model" else "model.nevs")
    jsonp = os.path.join(out_dir, f"{name}.json" if name != "model" else "model.json")
    model.write_nevs(nevs)
    model.write_json(jsonp, model.metadata)
    return nevs, jsonp


def evaluate_individual_pair(ind: Individual, cfg: EHSCConfig, train_dataset: dict,
                             val_dataset: dict, compute_normal: bool = True,
                             normal_samples: int = 32) -> Individual:
    out = quantize_individual_params(ind, cfg.quant_bits, cfg.effective_quant_bits) if cfg.quantization_aware else ind.copy()
    out.tree, _ = simplify_tree(out.tree, out.dicts, cfg.quant_bits, cfg.effective_quant_bits)
    model = out.to_model(cfg)
    _finalize_lods_and_bounds(model)
    vm = evaluate_model_ehsc(model, val_dataset, cfg, compute_normal=compute_normal, normal_samples=normal_samples)
    tm = evaluate_model_ehsc(model, train_dataset, cfg, compute_normal=False, normal_samples=normal_samples)
    metrics = dict(vm)
    metrics["train_metrics"] = tm
    metrics["validation_metrics"] = vm
    metrics["validation_sdf_rms"] = vm["sdf_rms"]
    metrics["validation_surface_rms"] = vm["surface_rms"]
    metrics["validation_surface_max"] = vm["surface_max"]
    metrics["validation_normal_deg"] = vm["normal_mean_deg"]
    metrics["exact_serialized_bytes"] = int(vm["core_bytes"])
    out.metrics = metrics
    out.objectives_raw = np.array([
        metrics["core_bytes"], metrics["sdf_rms"], metrics["surface_max"],
        metrics["normal_mean_deg"] / 45.0, metrics["topology_proxy"], metrics["gpu_eval_cost"],
        metrics["primitives"], metrics["instructions"], metrics["dictionary_entries"], metrics["nodes"],
    ], dtype=np.float64)
    out.objectives = np.array([
        math.log1p(metrics["core_bytes"] / 4096.0), math.log1p(metrics["sdf_rms"] / max(cfg.error_target, 1e-5)),
        math.log1p(metrics["surface_max"] / max(cfg.error_target, 1e-5)), metrics["normal_mean_deg"] / 45.0,
        metrics["topology_proxy"], metrics["gpu_eval_cost"] / 12.0,
        metrics["primitives"] / max(1, cfg.max_primitives), metrics["instructions"] / max(1, cfg.max_instructions),
        metrics["dictionary_entries"] / max(1, cfg.max_dictionary), math.log1p(metrics["nodes"]),
    ], dtype=np.float64)
    return out


def train_ehsc(cfg: EHSCConfig):
    t_start = time.time()
    rng = np.random.default_rng(int(cfg.seed))
    os.makedirs(cfg.output_dir, exist_ok=True)
    _log(cfg, f"[EHSC] loading mesh {cfg.input_path}")
    t0 = time.time()
    mesh = load_obj(cfg.input_path)
    bvh = TriangleBVH(mesh)
    mesh_time = time.time() - t0
    # Cached mixed training dataset and independent validation dataset.
    train_path = os.path.join(cfg.output_dir, "ehsc_dataset.npz")
    val_path = os.path.join(cfg.output_dir, "validation.npz")
    train_ds = None; val_ds = None
    if cfg.dataset_cache and os.path.exists(train_path):
        try:
            d = load_dataset(train_path)
            meta = d.get("metadata", {})
            if (meta.get("method", "").startswith("ehsc-mixed") and int(meta.get("samples", -1)) == int(cfg.samples)
                    and int(meta.get("seed", -1)) == int(cfg.seed)
                    and abs(float(meta.get("root_half", -1)) - float(cfg.root_half)) < 1e-6
                    and meta.get("source", "") == os.path.basename(cfg.input_path)):
                train_ds = d
        except Exception:
            train_ds = None
    if train_ds is None:
        _log(cfg, f"[EHSC] generating mixed adaptive dataset ({cfg.samples} samples, 9 strategies)")
        t0 = time.time()
        train_ds = generate_ehsc_dataset(mesh, bvh, samples=cfg.samples, seed=cfg.seed,
                                         root_half=cfg.root_half, weights=cfg.sampling_weights)
        save_dataset(train_ds, train_path, {
            "source": os.path.basename(cfg.input_path), "samples": int(cfg.samples),
            "seed": int(cfg.seed), "root_half": float(cfg.root_half),
            "method": "ehsc-mixed-exact-triangle-closest+3ray-majority-parity",
            "strategy_counts": {str(i): int(np.sum(np.asarray(train_ds["strategy"]) == i)) for i in range(9)},
            "boundary_edges": mesh.boundary_edges, "capped_triangles": mesh.capped_triangles,
            "normalization": {"center": mesh.original_center.tolist(), "scale": mesh.normalization_scale,
                              "bounds": [mesh.normalized_bounds[0].tolist(), mesh.normalized_bounds[1].tolist()]},
        })
        _log(cfg, f"[EHSC] training dataset generated in {time.time() - t0:.2f}s")
    if cfg.dataset_cache and os.path.exists(val_path):
        try:
            d = load_dataset(val_path)
            meta = d.get("metadata", {})
            if (int(meta.get("samples", -1)) == int(cfg.validation_samples)
                    and int(meta.get("seed", -1)) == int(cfg.seed) + 9173
                    and abs(float(meta.get("root_half", -1)) - float(cfg.root_half)) < 1e-6
                    and meta.get("source", "") == os.path.basename(cfg.input_path)):
                val_ds = d
        except Exception:
            val_ds = None
    if val_ds is None:
        _log(cfg, f"[EHSC] generating independent validation dataset ({cfg.validation_samples} samples)")
        t0 = time.time()
        val_ds = generate_dataset(mesh, bvh, samples=max(32, int(cfg.validation_samples)),
                                  seed=int(cfg.seed) + 9173, root_half=cfg.root_half)
        save_dataset(val_ds, val_path, {
            "source": os.path.basename(cfg.input_path), "samples": int(cfg.validation_samples),
            "seed": int(cfg.seed) + 9173, "root_half": float(cfg.root_half),
            "method": "exact-triangle-closest+3ray-majority-parity", "independent": True,
        })
        _log(cfg, f"[EHSC] validation dataset generated in {time.time() - t0:.2f}s")
    # Symmetry/repetition discovery.
    t0 = time.time()
    symmetry_info = detect_symmetry_ehsc(train_ds, bvh, cfg) if cfg.enable_symmetry else {
        "mirror": [], "rotation": [], "repetition": [], "radial": [], "accepted_mirror": False,
        "accepted_rotation": False, "accepted_repetition": False, "threshold": cfg.symmetry_threshold}
    sym_time = time.time() - t0
    _log(cfg, f"[EHSC] symmetry discovery in {sym_time:.2f}s: mirror={len(symmetry_info.get('mirror', []))} "
              f"rot={len(symmetry_info.get('rotation', []))} repeat={len(symmetry_info.get('repetition', []))}")
    # Neural geometry scout.
    field = None; neural_info: Dict[str, Any] = {"backend": "disabled"}
    if cfg.use_neural:
        _log(cfg, f"[EHSC] training multi-target neural geometry scout (epochs={cfg.epochs}, hidden={cfg.hidden})")
        t0 = time.time()
        field, neural_info = train_ehsc_geometry_field(train_ds, cfg, symmetry_info)
        _log(cfg, f"[EHSC] neural scout trained in {time.time() - t0:.2f}s loss {neural_info.get('initial_loss', 0):.4f} -> "
                  f"{neural_info.get('final_loss', 0):.4f}")
    # Neural-vs-random proposal guidance ablation measured with the same root evaluator.
    neural_guidance_delta = 0.0
    ablation: Dict[str, Any] = {}
    if field is not None:
        try:
            ctx_pos, ctx_ref, ctx_w = _context_subset(train_ds, n=260, seed=int(cfg.seed) + 71)
            n_trees = neural_proposals(field, train_ds, cfg, np.random.default_rng(int(cfg.seed) + 101), count=3)
            r_trees = []
            rng_ab = np.random.default_rng(int(cfg.seed) + 202)
            surf = np.asarray(train_ds["pos"], dtype=np.float64)[
                np.asarray(train_ds.get("proximity", np.abs(train_ds["ref"]))) < cfg.root_half * 0.15]
            if len(surf) == 0:
                surf = np.asarray(train_ds["pos"], dtype=np.float64)
            for _ in range(3):
                c = surf[int(rng_ab.integers(0, len(surf)))] + rng_ab.normal(0, 0.05, 3)
                ext = rng_ab.uniform(0.08, 0.22, 3)
                r_trees.append(ExprTree(PrimitiveNode(1, c, np.array([0, 0, 0, 1.0]), np.ones(3),
                                                      np.concatenate([ext, np.zeros(5)]), 1.0, 0.0, 0, np.zeros(4))))
            def abl_score(tr: ExprTree) -> float:
                trq = quantize_tree_params(tr, cfg.quant_bits, cfg.effective_quant_bits)
                mets = evaluate_ehsc_tree(trq, [], train_ds, cfg, compute_normal=False)
                return float(mets["sdf_rms"] + 0.35 * mets["surface_max"])
            if n_trees and r_trees:
                nb = min(abl_score(tr) for tr in n_trees)
                rb = min(abl_score(tr) for tr in r_trees)
                neural_guidance_delta = float(rb - nb)
                ablation = {"random_best": float(rb), "neural_best": float(nb),
                            "delta": neural_guidance_delta, "neural_proposals": len(n_trees),
                            "random_proposals": len(r_trees)}
                neural_info["ablation"] = ablation
                _log(cfg, f"[EHSC] neural guidance ablation: random={rb:.4f} neural={nb:.4f} delta={neural_guidance_delta:.4f}")
        except Exception as exc:
            neural_info["ablation_error"] = str(exc)
    # Initial root proposals: deterministic cluster unions + neural proposals.
    t0 = time.time()
    seeds = _initial_root_candidates(train_ds, cfg, field, rng, symmetry_info)
    _log(cfg, f"[EHSC] initial root proposals generated: {len(seeds)} in {time.time() - t0:.2f}s")
    seed_individuals = []
    for s0 in seeds:
        try:
            si = prepare_ehsc_individual(s0.copy(), train_ds, cfg, "maximum_accuracy", compute_normal=True)
            seed_individuals.append(si)
        except Exception:
            continue
    # Multi-strategy evolutionary structural/dictionary search, retaining seed archive.
    pops, archive, history, evo_info = evolve_ehsc_root(seeds, train_ds, cfg, field, symmetry_info, rng, t_start,
                                                        seed_individuals=seed_individuals)
    if not archive:
        archive = [p for pop in pops.values() for p in pop]
    root_pool: Dict[str, Individual] = {}
    for ind in list(archive) + list(seed_individuals) + [p for pop in pops.values() for p in pop]:
        root_pool[structural_hash_individual(ind, cfg.quant_bits, cfg.effective_quant_bits)] = ind
    def _root_acc_score(ind: Individual) -> float:
        m = ind.metrics
        return float(m.get("surface_rms", 1e9) + 0.55 * m.get("surface_max", 1e9) +
                     0.018 * m.get("normal_mean_deg", 0.0) + 0.001 * m.get("sdf_rms", 1e9))
    root_scored = sorted(((ind, _root_acc_score(ind)) for ind in root_pool.values()),
                         key=lambda t: (t[1], t[0].tree.stats(True)["instructions"]))
    archive = [ind for ind, _ in root_scored]
    if root_scored:
        best_root_score = root_scored[0][1]
        tol = float(getattr(cfg, "root_selection_tolerance", 0.10))
        near_best = [(ind, sc) for ind, sc in root_scored
                     if sc <= best_root_score * (1.0 + max(0.0, tol)) + 1e-9]
        # Among structurally near-best roots, prefer the simplest expression: simpler roots
        # leave smoother residuals for quadratic octree corrections, which improves final
        # accuracy, transition blending and GPU traversal cost after refinement.
        def _root_complexity(pair):
            st = pair[0].tree.stats(True)
            return (st["instructions"], st["primitives"], pair[1])
        best_root = min(near_best, key=_root_complexity)[0].copy()
    else:
        best_root = archive[0].copy()
    # Apply cost-aware composite dictionary to the best root before spatial refinement.
    if cfg.enable_composite_dictionary:
        t0 = time.time()
        best_root, dict_info_root = apply_composite_dictionary(best_root, train_ds, cfg, "balanced", min_uses=2)
        _log(cfg, f"[EHSC] composite dictionary pass in {time.time() - t0:.2f}s: applied={dict_info_root.get('applied', 0)} "
                  f"bytes_saved={dict_info_root.get('bytes_saved', 0)}")
    else:
        dict_info_root = {"applied": 0, "bytes_saved": 0}
    # Adaptive feedback samples: select worst-approximated points from initial model and query exact BVH.
    feedback_meta = {"points": 0, "rounds": 0}
    if cfg.use_adaptive_sampling and cfg.adaptive_feedback_rounds > 0:
        try:
            t0 = time.time()
            base_model = best_root.to_model(cfg)
            fb_pts = adaptive_feedback_points(train_ds, base_model, cfg, max_points=64, rng=rng)
            if len(fb_pts):
                fb_sd, fb_info = bvh.signed_distance(fb_pts)
                # Append feedback points to a local refinement dataset copy (keep cached training dataset clean).
                aug = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in train_ds.items()}
                add_pos = fb_pts.astype(np.float32)
                add_ref = fb_sd.astype(np.float32)
                add_normal = fb_info["normals"].astype(np.float32)
                aug["pos"] = np.concatenate([aug["pos"], add_pos], axis=0)
                aug["ref"] = np.concatenate([aug["ref"], add_ref], axis=0)
                aug["normal"] = np.concatenate([aug["normal"], add_normal], axis=0)
                add_prox = np.abs(fb_sd).astype(np.float32)
                aug["proximity"] = np.concatenate([aug["proximity"], add_prox], axis=0)
                aug["weight"] = np.concatenate([aug["weight"], np.full(len(fb_pts), 2.5, dtype=np.float32)], axis=0)
                aug["strategy"] = np.concatenate([aug["strategy"], np.full(len(fb_pts), 6, dtype=np.int8)], axis=0)
                aug["confidence"] = np.concatenate([aug["confidence"], fb_info["confidence"].astype(np.float32)], axis=0)
                aug["curvature"] = np.concatenate([aug["curvature"], np.zeros(len(fb_pts), dtype=np.float32)], axis=0)
                aug["sample_count"] = np.int32(len(aug["pos"]))
                refine_ds = aug
                feedback_meta = {"points": int(len(fb_pts)), "rounds": 1, "time_sec": time.time() - t0,
                                 "mean_abs_ref": float(np.mean(np.abs(fb_sd))),
                                 "strategy_id": 6}
            else:
                refine_ds = train_ds
        except Exception as exc:
            refine_ds = train_ds; feedback_meta = {"points": 0, "rounds": 0, "error": str(exc)}
    else:
        refine_ds = train_ds
    # Adaptive spatial refinement with error-driven exact BVH probes and weighted surface fits.
    t0 = time.time()
    ref_budget = int(cfg.adaptive_probe_budget)
    ev = ReferenceEvaluator(bvh, budget=ref_budget) if ref_budget > 0 else None
    best_root.nodes = []
    refine_snapshots: List[Tuple[int, Individual]] = []
    added, refine_info = adaptive_refine_ehsc(best_root, refine_ds, cfg, bvh=bvh, ref_eval=ev, rng=rng,
                                              max_new_nodes=cfg.max_nodes - 1,
                                              target_error=cfg.error_target, neural_field=field,
                                              snapshots=refine_snapshots,
                                              snapshot_interval=cfg.refinement_snapshot_interval)
    refine_time = time.time() - t0
    _log(cfg, f"[EHSC] adaptive refinement in {refine_time:.2f}s: +{added} nodes, probes={refine_info.get('probes_used', 0)}/{ref_budget}, "
              f"nodes={len(best_root.nodes)}")
    best_root = residual_cleanup(best_root, cfg)
    residual_template_info = {"templates": 0, "bytes_saved": 0}
    if cfg.enable_residual_templates:
        t0 = time.time()
        best_root, residual_template_info = compress_residual_templates(best_root, train_ds, cfg, "balanced")
        _log(cfg, f"[EHSC] residual template compression in {time.time() - t0:.2f}s: templates="
                  f"{residual_template_info.get('templates', 0)} converted={residual_template_info.get('converted_nodes', 0)} "
                  f"bytes_saved={residual_template_info.get('bytes_saved', 0)}")
    # Evaluate refined base and generate rate-distortion pruning variants for profile trade-offs.
    variants: List[Tuple[str, Individual]] = []
    base_ind = evaluate_individual_pair(best_root, cfg, train_ds, val_ds, compute_normal=True, normal_samples=32)
    variants.append(("fraction_0.00", base_ind.copy()))
    # Progressive adaptive checkpoints are inside the feasible frontier by construction
    # (they are the error-driven tree at each split count), unlike aggressive pruning of the
    # final tree which may cross the hard accuracy guards.
    for snap_nodes, snap_ind in refine_snapshots:
        if snap_nodes >= len(best_root.nodes):
            continue
        try:
            sv = residual_cleanup(snap_ind, cfg)
            svi = evaluate_individual_pair(sv, cfg, train_ds, val_ds, compute_normal=True, normal_samples=24)
            variants.append((f"snapshot_nodes_{snap_nodes}", svi))
        except Exception:
            continue
    if cfg.enable_pruning:
        for frac in (0.08, 0.16, 0.24, 0.32, 0.42, 0.52, 0.65, 0.80, 0.92):
            try:
                v = prune_octree_rd(best_root, frac, cfg)
                v = residual_cleanup(v, cfg)
                vi = evaluate_individual_pair(v, cfg, train_ds, val_ds, compute_normal=True, normal_samples=24)
                variants.append((f"fraction_{frac:.2f}", vi))
            except Exception:
                continue
    # If pruning variants are too slow/empty, still ensure multiple candidates by keeping base.
    # Evaluate profiles independently on validation metrics and hard constraints.
    cand_for_select = [v for _, v in variants]
    profile_results = select_ehsc_profiles(cand_for_select, val_ds, cfg, cfg.profiles, validation_dataset=val_ds, compute_normal=True)
    # Ensure every declared profile key exists and record infeasibility explicitly (never hide violations).
    for name in cfg.profiles:
        if name in profile_results:
            continue
        m = dict(base_ind.metrics)
        ok, reasons = hard_constraints_satisfied(m, cfg, name)
        profile_results[name] = {"individual": base_ind.copy(), "profile": name, "metrics": m,
                                 "feasible": bool(ok), "reasons": reasons,
                                 "objective": ehsc_objective(m, cfg, name)}
    selected_name = cfg.profile if cfg.profile in profile_results else "balanced"
    if selected_name not in profile_results:
        selected_name = "balanced"
    main_res = profile_results[selected_name]
    main_ind_src = main_res["individual"]
    # Re-evaluate selected main model on train/val with high-quality normal sample count.
    main_ind = evaluate_individual_pair(main_ind_src, cfg, train_ds, val_ds, compute_normal=True, normal_samples=48)
    main_model = main_ind.to_model(cfg)
    _finalize_lods_and_bounds(main_model)
    # Determine LOD cutoffs and generate standalone progressive LOD variants.
    max_lods = max(1, min(int(cfg.max_lods), main_model.max_depth + 1))
    main_model.max_lods = max_lods
    main_model.lod_depth = lod_depth_vector(max_lods, main_model.max_depth)
    main_ind = evaluate_individual_pair(main_ind_src, cfg, train_ds, val_ds, compute_normal=True, normal_samples=48)
    main_model = main_ind.to_model(cfg); _finalize_lods_and_bounds(main_model)
    main_model.max_lods = max_lods; main_model.lod_depth = lod_depth_vector(max_lods, main_model.max_depth)
    lod_dir = os.path.join(cfg.output_dir, "lods"); os.makedirs(lod_dir, exist_ok=True)
    lod_metrics = []
    for l in range(max_lods):
        cutoff = int(main_model.lod_depth[l])
        lod_ind = prune_to_depth(main_ind, cutoff, cfg)
        lod_ind.metrics = dict(main_ind.metrics)
        lod_model = lod_ind.to_model(cfg)
        _finalize_lods_and_bounds(lod_model)
        lod_model.max_lods = 1; lod_model.lod_depth = [cutoff]
        vm_l = evaluate_model_ehsc(lod_model, val_ds, cfg, compute_normal=True, normal_samples=24)
        tm_l = evaluate_model_ehsc(lod_model, train_ds, cfg, compute_normal=False, normal_samples=24)
        sizes_l = exact_model_sizes(lod_model)
        rec = {"lod": l, "depth_cutoff": cutoff,
               "sdf_rms": float(vm_l["sdf_rms"]), "sdf_max": float(vm_l["sdf_max"]),
               "surface_rms": float(vm_l["surface_rms"]), "surface_max": float(vm_l["surface_max"]),
               "normal_mean_deg": float(vm_l["normal_mean_deg"]),
               "primitives": int(tm_l["primitives"]), "instructions": int(tm_l["instructions"]),
               "dictionary_entries": int(len(lod_model.dicts)), "nodes": int(len(lod_model.nodes)),
               "exact_serialized_bytes": int(sizes_l["core_bytes"]), "fldd_bytes": int(sizes_l["fldd_bytes"]),
               "octree_bytes": int(sizes_l["octree_bytes"])}
        lod_metrics.append(rec)
        lod_meta = dict(main_model.metadata or {})
        lod_meta.update({"lod": l, "depth_cutoff": cutoff, "selection": selected_name, "ehsc_profile": selected_name,
                         "lod_metrics": rec, "project": "ehsc"})
        lod_ind.tree, _ = simplify_tree(lod_ind.tree, lod_ind.dicts, cfg.quant_bits, cfg.effective_quant_bits)
        lod_model.metadata = _safe_json_metadata(lod_meta)
        lod_model.write_nevs(os.path.join(lod_dir, f"lod{l}.nevs"))
        lod_model.write_json(os.path.join(lod_dir, f"lod{l}.json"), lod_model.metadata)
    # Export profile archive under pareto/.
    pareto_dir = os.path.join(cfg.output_dir, "pareto"); os.makedirs(pareto_dir, exist_ok=True)
    pareto_summaries = []
    exported_files = {}
    canonical_by_obj = {}
    for name in cfg.profiles:
        if name not in profile_results:
            continue
        res = profile_results[name]
        ind_p = res["individual"]
        ind_eval = evaluate_individual_pair(ind_p, cfg, train_ds, val_ds, compute_normal=True, normal_samples=32)
        m = ind_eval.metrics
        entry = {
            "name": name, "profile": name, "feasible": bool(res.get("feasible", False)),
            "reasons": list(res.get("reasons", [])),
            "sdf_rms": float(m["sdf_rms"]), "surface_rms": float(m["surface_rms"]),
            "surface_max": float(m["surface_max"]), "normal_mean_deg": float(m["normal_mean_deg"]),
            "core_bytes": int(m["core_bytes"]), "fldd_bytes": int(m["fldd_bytes"]),
            "primitives": int(m["primitives"]), "instructions": int(m["instructions"]),
            "dictionary_entries": int(m["dictionary_entries"]), "dictionary_refs": int(m["dictionary_refs"]),
            "nodes": int(m["nodes"]), "leaves": int(m["leaves"]),
            "residual_nodes": int(m["residual_nodes"]),
            "gpu_eval_cost": float(m["gpu_eval_cost"]), "topology_proxy": float(m["topology_proxy"]),
            "objective": float(res.get("objective", ehsc_objective(m, cfg, name))),
            "validation_sdf_rms": float(m.get("validation_sdf_rms", m["sdf_rms"])),
            "validation_surface_max": float(m.get("validation_surface_max", m["surface_max"])),
            "validation_normal_deg": float(m.get("validation_normal_deg", m["normal_mean_deg"])),
            "train_sdf_rms": float(m.get("train_metrics", {}).get("sdf_rms", m["sdf_rms"])),
            "train_surface_max": float(m.get("train_metrics", {}).get("surface_max", m["surface_max"])),
        }
        pareto_summaries.append(entry)
        model_meta = {
            "project": "ehsc", "version": "1.0", "profile": name, "selection": name,
            "pareto_name": name, "feasible": bool(res.get("feasible", False)),
            "feasible_reasons": list(res.get("reasons", [])),
            "strategy": "EVOLVED_HIERARCHICAL_SDF_COMPRESSION",
            "quant_bits": int(cfg.quant_bits), "effective_quant_bits": cfg.effective_quant_bits,
            "coordinate_system": "normalized-y-up",
            "reference_method": "exact-triangle-closest+3ray-majority-parity",
            "metrics": _safe_json_metadata(m), "validation": _safe_json_metadata(m.get("validation_metrics", {})),
            "train_metrics": _safe_json_metadata(m.get("train_metrics", {})),
            "exact_serialized_bytes": int(m["core_bytes"]),
            "profile_metrics": entry,
            "candidate_count": int(evo_info.get("evaluations", 0)),
            "pareto_count": len(pareto_summaries),
            "generations_completed": len(history), "population_size": int(cfg.population),
            "training_time_sec": float(time.time() - t_start),
            "neural_guidance_delta": float(neural_guidance_delta),
            "objective_names": ["core_bytes", "sdf_rms", "surface_max", "normal_mean_deg", "topology_proxy",
                                "gpu_eval_cost", "primitives", "instructions", "dictionary_entries", "nodes"],
            "limitations": "EHSC is a training strategy; runtime executes analytical FLDD type-14 instructions only. "
                           "Topology proxy is validated by the C++/GPU pipeline; conservative bounds remain empirical/local.",
        }
        nevs, jsonp = export_ehsc_model(ind_eval, pareto_dir, name, cfg, model_meta)
        exported_files[name] = {"nevs": nevs, "json": jsonp}
    # Export main selected model.
    main_metrics = main_ind.metrics
    main_entry = dict(pareto_summaries[[e["name"] for e in pareto_summaries].index(selected_name)]) if selected_name in [e["name"] for e in pareto_summaries] else {}
    main_meta = {
        "project": "ehsc", "version": "1.0", "profile": selected_name, "selection": selected_name,
        "strategy": "EVOLVED_HIERARCHICAL_SDF_COMPRESSION",
        "profile_feasible": bool(main_res.get("feasible", False)),
        "profile_reasons": list(main_res.get("reasons", [])),
        "quant_bits": int(cfg.quant_bits), "effective_quant_bits": cfg.effective_quant_bits,
        "coordinate_system": "normalized-y-up",
        "reference_method": "exact-triangle-closest+3ray-majority-parity",
        "metrics": _safe_json_metadata(main_metrics),
        "validation": _safe_json_metadata(main_metrics.get("validation_metrics", {})),
        "train_metrics": _safe_json_metadata(main_metrics.get("train_metrics", {})),
        "exact_serialized_bytes": int(main_metrics["core_bytes"]),
        "selected_metrics": _safe_json_metadata(main_metrics),
        "profile_metrics": main_entry,
        "candidate_count": int(evo_info.get("evaluations", 0)),
        "pareto_count": len(pareto_summaries),
        "generations_completed": len(history), "population_size": int(cfg.population),
        "training_time_sec": float(time.time() - t_start),
        "neural_guidance_delta": float(neural_guidance_delta),
        "error_map_max": float(max((nd.empirical_error for nd in main_ind.nodes), default=0.0)),
        "objective_names": ["core_bytes", "sdf_rms", "surface_max", "normal_mean_deg", "topology_proxy",
                            "gpu_eval_cost", "primitives", "instructions", "dictionary_entries", "nodes"],
        "limitations": "EHSC training strategy; runtime executes analytical FLDD type-14 instructions only. "
                       "Topology proxy is validated by C++/GPU validation; conservative bounds remain empirical/local.",
    }
    main_ind.tree, _ = simplify_tree(main_ind.tree, main_ind.dicts, cfg.quant_bits, cfg.effective_quant_bits)
    main_nevs, main_json = export_ehsc_model(main_ind, cfg.output_dir, "model", cfg, main_meta)
    # If selected profile differs from balanced, also export under its profile name in root dir.
    if selected_name != "balanced":
        export_ehsc_model(main_ind, cfg.output_dir, selected_name, cfg, main_meta)
    # Summary JSON.
    candidate_frontier = []
    for vname, vind in variants:
        try:
            vm = vind.metrics
            candidate_frontier.append({
                "name": vname, "core_bytes": int(vm.get("core_bytes", 0)),
                "nodes": int(vm.get("nodes", 0)), "scene": None,
                "sdf_rms": float(vm.get("sdf_rms", 0.0)),
                "surface_rms": float(vm.get("surface_rms", 0.0)),
                "surface_max": float(vm.get("surface_max", 0.0)),
                "normal_mean_deg": float(vm.get("normal_mean_deg", 0.0)),
                "topology_proxy": float(vm.get("topology_proxy", 0.0)),
                "hard_geometry_ok": bool(hard_geometry_constraints_satisfied(vm, cfg)[0]),
            })
        except Exception:
            continue
    summary = {
        "project": "evolved_hierarchical_sdf_compression", "version": "1.0",
        "strategy": "EHSC", "selection": selected_name, "profile": selected_name,
        "profile_feasible": bool(main_res.get("feasible", False)),
        "candidates": int(evo_info.get("evaluations", 0)),
        "pareto_count": len(pareto_summaries),
        "generations_completed": len(history), "population_size": int(cfg.population),
        "training_time_sec": float(time.time() - t_start),
        "timings": {"mesh_bvh": mesh_time, "symmetry": sym_time, "refinement": refine_time,
                    "dataset_generation_included": True},
        "seed": int(cfg.seed),
        "neural_guidance_delta": float(neural_guidance_delta),
        "ablation": ablation,
        "neural": neural_info,
        "symmetry": _safe_json_metadata(symmetry_info),
        "quantization": {"pool_bits": int(cfg.quant_bits), "effective_bits": cfg.effective_quant_bits,
                         "quantization_aware": bool(cfg.quantization_aware)},
        "dataset": {
            "samples": int(len(train_ds["pos"])), "validation_samples": int(len(val_ds["pos"])),
            "method": "ehsc-mixed-exact-triangle-closest+3ray-majority-parity",
            "root_half": float(cfg.root_half), "reference_source": cfg.input_path,
            "open_boundary_edges": int(mesh.boundary_edges), "capped_triangles": int(mesh.capped_triangles),
            "strategy_counts": {str(i): int(np.sum(np.asarray(train_ds["strategy"]) == i)) for i in range(9)},
            "sample_strategies": ["uniform", "surface", "near", "high_curvature", "thin_feature", "sharp_edge",
                                  "high_error_feedback", "csg_intersection", "uncertain_topology"],
            "adaptive_feedback": feedback_meta,
        },
        "evolution": _safe_json_metadata(evo_info),
        "composite_dictionary": _safe_json_metadata(dict_info_root),
        "residual_templates": _safe_json_metadata(residual_template_info),
        "refinement": _safe_json_metadata(refine_info),
        "pruning": {"enabled": bool(cfg.enable_pruning),
                    "variants": [v[0] for v in variants],
                    "progressive_snapshots": [f"snapshot_nodes_{n}" for n, _ in refine_snapshots if n < len(best_root.nodes)],
                    "snapshot_interval_splits": int(cfg.refinement_snapshot_interval),
                    "fractions": [0.0, 0.08, 0.16, 0.24, 0.32, 0.42, 0.52, 0.65, 0.80, 0.92] if cfg.enable_pruning else [0.0]},
        "parse": {"history": history},
        "pareto_solutions": pareto_summaries,
        "candidate_frontier": candidate_frontier,
        "selected_metrics": _safe_json_metadata(main_ind.metrics),
        "exact_serialized_bytes": int(main_ind.metrics["core_bytes"]),
        "lod_metrics": lod_metrics,
        "history": history,
        "files": {"model_nevs": main_nevs, "model_json": main_json, "pareto": exported_files,
                  "lods": lod_dir, "checkpoint": os.path.join(cfg.output_dir, "checkpoint.pkl"),
                  "dataset": train_path, "validation": val_path},
    }
    # Remove accidental placeholder key.
    summary.pop("parse", None)
    with open(os.path.join(cfg.output_dir, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(_safe_json_metadata(summary), f, indent=2)
    # Checkpoint (populations, archive, neural state, history).
    try:
        ck = {
            "ehsc": True, "generation": len(history), "seed": int(cfg.seed), "history": history,
            "populations": pops, "archive": archive[:32], "best_root": best_root,
            "main_individual": main_ind, "neural_state": field.mlp.state_dict() if field is not None else None,
            "neural_info": neural_info, "symmetry": symmetry_info, "profile_results": profile_results,
            "summary": summary,
        }
        with open(os.path.join(cfg.output_dir, "checkpoint.pkl"), "wb") as f:
            pickle.dump(ck, f)
    except Exception as exc:
        _log(cfg, f"[EHSC] checkpoint save failed: {exc}")
    _log(cfg, f"[EHSC] training done in {time.time() - t_start:.2f}s: profile={selected_name} "
              f"core={int(main_ind.metrics['core_bytes'])}B fldd={int(main_ind.metrics['fldd_bytes'])}B "
              f"nodes={int(main_ind.metrics['nodes'])} prms={int(main_ind.metrics['primitives'])} "
              f"surf_rms={main_ind.metrics['surface_rms']:.6f} surf_max={main_ind.metrics['surface_max']:.6f} "
              f"normal={main_ind.metrics['normal_mean_deg']:.2f}deg -> {main_nevs}")
    return {
        "summary": summary, "main_individual": main_ind, "main_model": main_model,
        "populations": pops, "archive": archive, "history": history,
        "profile_results": profile_results, "dataset": train_ds, "validation": val_ds,
        "neural_info": neural_info, "symmetry": symmetry_info, "files": summary["files"],
    }


def select_pareto_solutions_ehsc(candidates: List[Individual], dataset: dict, cfg: EHSCConfig) -> Dict[str, Individual]:
    """Return best individuals for the six EHSC profiles from a list of evaluated candidates."""
    res = select_ehsc_profiles(candidates, dataset, cfg, cfg.profiles, validation_dataset=dataset, compute_normal=False)
    return {k: v["individual"] for k, v in res.items() if v.get("feasible", False)}


# Alias used by tests/tools.
train = train_ehsc
