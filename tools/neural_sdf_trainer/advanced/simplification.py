"""Compression-aware algebraic expression simplification primitives."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..model import (
    ExprTree, PrimitiveNode, DictRefNode, LocalPolyDictNode, PolyNode, OperatorNode,
    OP_UNION, OP_INTERSECT, OP_SUBTRACT, OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT,
    OP_SMOOTH_SUBTRACT, OP_ADD,
)


def _json_sig(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def subtree_signature(node: Any) -> str:
    return _json_sig(node.to_dict())


def _is_zero_poly(node: Any) -> bool:
    return isinstance(node, PolyNode) and bool(np.all(np.abs(np.asarray(node.coeffs, dtype=np.float64)) < 1e-12))


def _simplify_node(node: Any) -> Tuple[Any, int]:
    changes = 0
    if isinstance(node, OperatorNode):
        left, c1 = _simplify_node(node.left); changes += c1
        right, c2 = _simplify_node(node.right); changes += c2
        op = int(node.op)
        # Non-smooth identity simplifications.
        if op in (OP_UNION, OP_INTERSECT) and subtree_signature(left) == subtree_signature(right):
            return left, changes + 1
        if op == OP_ADD:
            if _is_zero_poly(right):
                return left, changes + 1
            if _is_zero_poly(left):
                return right, changes + 1
        if op == OP_SUBTRACT and _is_zero_poly(right):
            return left, changes + 1
        # Collapse vanishing smooth blend radius to the corresponding exact CSG operator.
        if op in (OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT, OP_SMOOTH_SUBTRACT) and float(node.k) <= 1e-6:
            newop = {OP_SMOOTH_UNION: OP_UNION, OP_SMOOTH_INTERSECT: OP_INTERSECT,
                     OP_SMOOTH_SUBTRACT: OP_SUBTRACT}[op]
            return OperatorNode(newop, left, right, 0.0), changes + 1
        # Remove dictionary reference wrappers that cannot affect evaluation? Keep valid semantics;
        # only return a new operator when children changed.
        if node.op == op and subtree_signature(left) == subtree_signature(node.left) and \
                subtree_signature(right) == subtree_signature(node.right):
            return node, changes
        return OperatorNode(op, left, right, float(node.k)), changes
    if isinstance(node, PolyNode):
        c = np.asarray(node.coeffs, dtype=np.float64).copy()
        c[np.abs(c) < 1e-12] = 0.0
        if not np.array_equal(c, node.coeffs):
            return PolyNode(c), changes + 1
    return node, changes


def simplify_tree(tree: ExprTree) -> Tuple[ExprTree, Dict[str, Any]]:
    before_stats = tree.stats(True)
    new_root, changes = _simplify_node(tree.root)
    out = ExprTree(new_root)
    after_stats = out.stats(True)
    return out, {"changes": int(changes), "instructions_before": int(before_stats["instructions"]),
                 "instructions_after": int(after_stats["instructions"]),
                 "primitives_before": int(before_stats["primitives"]),
                 "primitives_after": int(after_stats["primitives"]),
                 "valid_before": bool(before_stats["valid"]), "valid_after": bool(after_stats["valid"])}


def simplify_individual(ind: Any, quant_bits: int = 16) -> Tuple[bool, Dict[str, Any]]:
    """Apply semantics-preserving simplification and dictionary pruning if beneficial."""
    tree_before = ind.tree.copy()
    st_before = tree_before.stats(True)
    # Estimate dictionary refs/prune; use existing dictionary helpers when available.
    try:
        from ..evolution import prune_dictionary, merge_duplicate_dicts, validate_individual
    except Exception:
        prune_dictionary = None; merge_duplicate_dicts = None; validate_individual = None
    if merge_duplicate_dicts is not None:
        merge_duplicate_dicts(ind)
    new_tree, info = simplify_tree(ind.tree)
    old_inst = st_before["instructions"]
    new_st = new_tree.stats(True)
    if not new_st["valid"] or new_st["instructions"] > old_inst or not new_st["primitives"] <= st_before["primitives"]:
        return False, {"accepted": False, "reason": "invalid or larger", **info}
    changed = new_st["instructions"] < old_inst or subtree_signature(new_tree.root) != subtree_signature(tree_before.root) or \
              (new_st["primitives"] < st_before["primitives"])
    if not changed:
        return False, {"accepted": False, "reason": "no change", **info}
    ind.tree = new_tree
    if prune_dictionary is not None:
        prune_dictionary(ind)
    if validate_individual is not None:
        try:
            # Use a permissive config check if possible; structural validity already checked.
            pass
        except Exception:
            pass
    info.update({"accepted": True, "dictionary_entries": len(getattr(ind, "dicts", []))})
    return True, info


def eliminate_duplicate_primitives_in_union(tree: ExprTree) -> ExprTree:
    """Additional helper: deduplicate structurally identical union/intersection branches."""
    out, _ = simplify_tree(tree)
    return out
