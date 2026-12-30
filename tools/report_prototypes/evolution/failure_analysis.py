#!/usr/bin/env python3
"""Failure classification, counterexample-region extraction and adaptive
failure-informed mutation-selection policy."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

FAILURE_CLASSES = [
    "invalid_program", "numerical_instability", "excessive_geometric_error",
    "poor_gradient", "topology_destruction", "excessive_residual_cost",
    "excessive_instruction_count", "poor_gpu_locality", "bad_quantization",
    "excessive_storage", "low_thin_feature_recall",
]


def classify_failures(rec: Dict[str, Any], field_threshold: float = 0.06,
                      surface_threshold: float = 0.08, normal_threshold: float = 25.0,
                      sign_threshold: float = 0.22, bytes_threshold: int = 1400,
                      instruction_threshold: int = 80) -> List[str]:
    out = []
    if not rec.get("valid", False):
        return ["invalid_program"]
    if rec.get("nonfinite", False):
        out.append("numerical_instability")
    if float(rec.get("field_rmse", 0.0)) > field_threshold or float(rec.get("surface_rmse", 0.0)) > surface_threshold:
        out.append("excessive_geometric_error")
    if float(rec.get("normal_deg", 0.0)) > normal_threshold or float(rec.get("lip_max", 0.0)) > 3.0:
        out.append("poor_gradient")
    topo = rec.get("topology") or {}
    if topo:
        if (not topo.get("topology_components_exact", True) or
                int(topo.get("cavities_predicted", 0)) != int(topo.get("cavities_reference", 0)) or
                float(topo.get("thin_feature_recall", 1.0)) < 0.55 or
                float(rec.get("sign_mismatch", 0.0)) > sign_threshold):
            out.append("topology_destruction")
        if float(topo.get("thin_feature_recall", 1.0)) < 0.55:
            out.append("low_thin_feature_recall")
    elif float(rec.get("sign_mismatch", 0.0)) > sign_threshold:
        out.append("topology_destruction")
    if int(rec.get("residuals", 0)) > 2 or float(rec.get("residual_fraction_bytes", 0.0)) > 0.55:
        out.append("excessive_residual_cost")
    if int(rec.get("instructions", rec.get("flat_nodes", 0))) > instruction_threshold:
        out.append("excessive_instruction_count")
    if int(rec.get("bytes", 0)) > bytes_threshold:
        out.append("excessive_storage")
    gpu_feat = rec.get("gpu_features") or {}
    if float(gpu_feat.get("divergence", 0.0)) > 0.5:
        out.append("poor_gpu_locality")
    if rec.get("param_bits", 16) == 16 and float(rec.get("quantization_bound", 0.0)) > 0.08:
        out.append("bad_quantization")
    return out


class FailurePolicy:
    """Adaptive mutation-type weights driven by observed failure classes and
    measured mutation success/failure history (failure-informed search)."""
    def __init__(self, ops: Sequence[str]):
        self.ops = list(ops)
        self.weights = {op: 1.0 for op in self.ops}
        self.failure_counts: Dict[str, int] = {}
        self.successes: Dict[str, int] = {}
        self.failures: Dict[str, int] = {}

    def update(self, op: str, improved: bool, failure_classes: Optional[Sequence[str]] = None,
               delta: float = 0.0) -> None:
        if op not in self.weights:
            self.weights[op] = 1.0
        if improved:
            self.successes[op] = self.successes.get(op, 0) + 1
            self.weights[op] *= 1.12
        else:
            self.failures[op] = self.failures.get(op, 0) + 1
            self.weights[op] *= 0.94
        for fc in failure_classes or []:
            self.failure_counts[fc] = self.failure_counts.get(fc, 0) + 1
        # normalise/clamp
        mean = math.exp(sum(math.log(max(v, 1e-4)) for v in self.weights.values()) / max(len(self.weights), 1))
        for k in self.weights:
            self.weights[k] = float(np.clip(self.weights[k] / max(mean, 1e-9), 0.12, 6.0))

    def classify_policy_adjustment(self, failure_counts: Optional[Dict[str, int]] = None) -> Dict[str, float]:
        fc = failure_counts if failure_counts is not None else self.failure_counts
        adj = {op: 1.0 for op in self.ops}
        if fc.get("excessive_geometric_error", 0) or fc.get("low_thin_feature_recall", 0):
            for op in ("primitive_insertion", "primitive_replacement", "residual_insertion",
                       "residual_subdivision", "residual_scale_transfer", "coefficient",
                       "local_precision", "translation", "residual_support"):
                if op in adj: adj[op] *= 1.6
        if fc.get("topology_destruction", 0):
            for op in ("primitive_replacement", "remove_redundant_op", "simplify_transforms",
                       "reduce_polynomial_order", "residual_removal", "residual_subdivision"):
                if op in adj: adj[op] *= 1.5
            for op in ("repetition_introduction", "symmetry_introduction", "boolean_operator_replacement"):
                if op in adj: adj[op] *= 0.7
        if fc.get("poor_gradient", 0):
            for op in ("basis_replacement", "primitive_replacement", "smoothness",
                       "remove_redundant_op", "simplify_transforms"):
                if op in adj: adj[op] *= 1.5
        if fc.get("excessive_residual_cost", 0) or fc.get("excessive_storage", 0):
            for op in ("residual_removal", "reduce_polynomial_order", "merge_similar_primitives",
                       "replace_residual_with_primitive", "remove_redundant_op",
                       "arithmetic_simplification", "subprogram_merge", "quantization"):
                if op in adj: adj[op] *= 1.4
        if fc.get("excessive_instruction_count", 0) or fc.get("poor_gpu_locality", 0):
            for op in ("remove_redundant_op", "simplify_transforms", "reduce_polynomial_order",
                       "subprogram_extraction", "primitive_deletion", "subprogram_merge"):
                if op in adj: adj[op] *= 1.4
            for op in ("primitive_insertion", "subprogram_duplication", "residual_insertion"):
                if op in adj: adj[op] *= 0.75
        if fc.get("invalid_program", 0) or fc.get("numerical_instability", 0) or fc.get("bad_quantization", 0):
            for op in ("primitive_deletion", "simplify_transforms", "remove_redundant_op", "quantization"):
                if op in adj: adj[op] *= 1.4
        return adj

    def weights_for(self, failure_counts: Optional[Dict[str, int]] = None) -> np.ndarray:
        adj = self.classify_policy_adjustment(failure_counts)
        w = np.array([self.weights.get(op, 1.0) * adj.get(op, 1.0) for op in self.ops], dtype=np.float64)
        w = np.maximum(w, 1e-6)
        return w / w.sum()

    def sample(self, rng: np.random.Generator, available_ops: Optional[Sequence[str]] = None,
               failure_counts: Optional[Dict[str, int]] = None) -> str:
        ops = list(available_ops) if available_ops is not None else self.ops
        w = np.array([self.weights.get(op, 1.0) * self.classify_policy_adjustment(failure_counts).get(op, 1.0)
                      for op in ops], dtype=np.float64)
        w = np.maximum(w, 1e-9)
        w /= w.sum()
        return str(ops[int(rng.choice(len(ops), p=w))])


def counterexample_indices(prog, shape, data, k: int = 48) -> np.ndarray:
    P = data["field_train_P"]; V = data["field_train_V"]
    try:
        err = np.abs(prog.eval(P) - V)
    except Exception:
        return np.arange(min(k, len(P)))
    k = min(k, len(P))
    return np.argsort(err)[::-1][:k]


def summarize_failures(failure_lists: Sequence[Sequence[str]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for lst in failure_lists:
        for fc in lst:
            out[fc] = out.get(fc, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def targeted_ops_for_record(rec: Dict[str, Any], available_ops: Sequence[str]) -> List[str]:
    """Counterexample-guided operator shortlist based on this candidate's
    actual failure/constraint classes and state."""
    out: List[str] = []
    viol = set(rec.get("violations") or [])
    if not rec.get("valid", False) or rec.get("nonfinite", False):
        out += ["remove_redundant_op", "simplify_transforms", "primitive_deletion", "quantization"]
    if "geometric_error" in viol or float(rec.get("field_rmse", 0.0)) > 0.05:
        out += ["residual_insertion", "primitive_replacement", "basis_replacement",
                "residual_subdivision", "residual_scale_transfer", "residual_support",
                "coefficient", "primitive_dimension", "smoothness", "translation"]
    if any(v in viol for v in ("sign", "sign_cavity", "thin_features", "thin_cavity_probe", "components", "cavities")):
        out += ["residual_insertion", "primitive_replacement", "basis_replacement",
                "smoothness", "hierarchy_restructuring", "primitive_insertion",
                "residual_subdivision", "translation"]
    if "gradient" in viol or float(rec.get("lip_max", 0.0)) > 4.0:
        out += ["remove_redundant_op", "simplify_transforms", "residual_removal",
                "basis_replacement", "primitive_replacement", "reduce_polynomial_order"]
    if any(v in viol for v in ("storage", "instructions")) or int(rec.get("bytes", 0)) > 300:
        out += ["remove_redundant_op", "simplify_transforms", "reduce_polynomial_order",
                "residual_removal", "subprogram_extraction", "primitive_deletion",
                "subprogram_merge", "quantization"]
    # if candidate is feasible, focus on numerical/structure refinement
    if not viol and rec.get("valid", False):
        out += ["coefficient", "residual_support", "smoothness", "primitive_dimension",
                "translation", "rotation", "basis_replacement", "residual_insertion",
                "hierarchy_restructuring", "lod_restructuring", "merge_similar_primitives",
                "reduce_polynomial_order"]
    seen = []
    for op in out:
        if op in available_ops and op not in seen:
            seen.append(op)
    return seen
