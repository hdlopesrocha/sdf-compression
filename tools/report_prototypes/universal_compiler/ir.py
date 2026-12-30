#!/usr/bin/env python3
"""Multi-level cooperating IR for the universal geometry compiler.

Five cooperating layers (semantic, structural, representation, execution,
target) are represented in one explicit, inspectable IR object rather than a
single opaque abstraction.  Passes transform the IR deterministically and
report measured changes while preserving semantics.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from contracts import (
    ContractError, CapabilityError, RepresentationContract, UnsupportedFeatureError,
    GUARANTEE_EXACT, GUARANTEE_APPROXIMATE,
)

COMPILER_VERSION = "ugc-1.0.0"
IR_VERSION = "ugc-ir-1.0"


@dataclass
class IRRegion:
    region_id: str
    bbox_min: List[float]
    bbox_max: List[float]
    role: str = "volume"
    priority: int = 0
    representation: Any = None
    representation_meta: Dict[str, Any] = field(default_factory=dict)
    error_bound: Optional[float] = None
    error_kind: str = "unknown"
    capability_requirements: List[str] = field(default_factory=list)
    conversion_lineage: List[Dict[str, Any]] = field(default_factory=list)
    execution_strategy: str = ""
    precision: str = "fp32"
    shared_payload_id: Optional[str] = None
    coordinate_frame_id: str = "world"
    transform: Dict[str, Any] = field(default_factory=lambda: {"type": "identity"})
    lod: List[Dict[str, Any]] = field(default_factory=list)
    boundary_contract: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    payload: bytes = b""

    def __post_init__(self):
        self.bbox_min = [float(x) for x in self.bbox_min]
        self.bbox_max = [float(x) for x in self.bbox_max]

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.bbox_min, dtype=np.float64), np.asarray(self.bbox_max, dtype=np.float64)

    def descriptor(self) -> Dict[str, Any]:
        rep = self.representation
        return {
            "region_id": self.region_id, "bbox_min": self.bbox_min, "bbox_max": self.bbox_max,
            "role": self.role, "priority": int(self.priority),
            "family": getattr(rep, "family", self.representation_meta.get("family")),
            "variant": getattr(rep, "variant", self.representation_meta.get("variant")),
            "contract": (rep.contract.to_dict() if rep is not None and hasattr(rep, "contract") else self.representation_meta.get("contract")),
            "error_bound": self.error_bound, "error_kind": self.error_kind,
            "capability_requirements": sorted(set(self.capability_requirements)),
            "conversion_lineage": list(self.conversion_lineage),
            "execution_strategy": self.execution_strategy,
            "precision": self.precision,
            "shared_payload_id": self.shared_payload_id,
            "coordinate_frame_id": self.coordinate_frame_id, "transform": dict(self.transform),
            "lod": list(self.lod), "boundary_contract": dict(self.boundary_contract),
            "metadata": dict(self.metadata), "payload_bytes": len(self.payload),
        }


@dataclass
class IRBoundary:
    a: str
    b: str
    contract: Dict[str, Any] = field(default_factory=lambda: {
        "positional_tolerance": 0.02, "normal_deg_tolerance": 15.0,
        "sign_consistency": True, "watertight": False,
    })
    reconciliation: str = "hard_partition"
    status: str = "unvalidated"
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"a": self.a, "b": self.b, "contract": dict(self.contract),
                "reconciliation": self.reconciliation, "status": self.status,
                "metrics": dict(self.metrics)}


@dataclass
class UniversalIR:
    name: str
    bounds_min: List[float] = field(default_factory=lambda: [-0.62, -0.62, -0.62])
    bounds_max: List[float] = field(default_factory=lambda: [0.62, 0.62, 0.62])
    composition: str = "partition"  # partition / union / overlay
    regions: List[IRRegion] = field(default_factory=list)
    boundaries: List[IRBoundary] = field(default_factory=list)
    semantic_requirements: Dict[str, Any] = field(default_factory=dict)
    global_strategy: str = "auto"
    target: str = "vulkan_compute"
    validation: Dict[str, Any] = field(default_factory=dict)
    diagnostics: List[str] = field(default_factory=list)
    passes: List[Dict[str, Any]] = field(default_factory=list)
    compiler_version: str = COMPILER_VERSION
    ir_version: str = IR_VERSION

    # ---- five cooperating layer views ----
    def semantic_layer(self) -> Dict[str, Any]:
        return {
            "name": self.name, "ir_version": self.ir_version,
            "requirements": dict(self.semantic_requirements),
            "regions": {r.region_id: {
                "distance_semantics": (r.representation.contract.distance_semantics
                                       if r.representation is not None else r.representation_meta.get("distance_semantics")),
                "geometry_domain": (r.representation.contract.geometry_domain
                                    if r.representation is not None else r.representation_meta.get("geometry_domain")),
                "capabilities": (list(sorted(r.representation.contract.capabilities.keys()))
                                 if r.representation is not None else []),
                "error_bound": r.error_bound, "error_kind": r.error_kind,
                "capability_requirements": sorted(set(r.capability_requirements)),
            } for r in self.regions},
        }

    def structural_layer(self) -> Dict[str, Any]:
        return {
            "composition": self.composition, "bounds_min": list(self.bounds_min),
            "bounds_max": list(self.bounds_max),
            "regions": [{"region_id": r.region_id, "bbox_min": list(r.bbox_min), "bbox_max": list(r.bbox_max),
                         "role": r.role, "priority": r.priority,
                         "coordinate_frame_id": r.coordinate_frame_id, "transform": dict(r.transform),
                         "lod": list(r.lod), "metadata": dict(r.metadata)} for r in self.regions],
            "boundaries": [b.to_dict() for b in self.boundaries],
        }

    def representation_layer(self) -> Dict[str, Any]:
        return {"regions": {r.region_id: {
            "family": getattr(r.representation, "family", r.representation_meta.get("family")),
            "variant": getattr(r.representation, "variant", r.representation_meta.get("variant")),
            "config": dict(getattr(r.representation, "config", r.representation_meta.get("config", {})) or {}),
            "payload_bytes": len(r.payload), "payload_sha256": hashlib.sha256(r.payload).hexdigest() if r.payload else None,
            "shared_payload_id": r.shared_payload_id, "precision": r.precision,
            "conversion_lineage": list(r.conversion_lineage),
        } for r in self.regions}}

    def execution_layer(self) -> Dict[str, Any]:
        return {"global_strategy": self.global_strategy,
                "regions": {r.region_id: {"strategy": r.execution_strategy,
                                          "capability_requirements": sorted(set(r.capability_requirements)),
                                          "precision": r.precision,
                                          "bbox": [r.bbox_min, r.bbox_max]} for r in self.regions}}

    def target_layer(self) -> Dict[str, Any]:
        return {"target": self.target, "compiler_version": self.compiler_version,
                "precision_modes": sorted({r.precision for r in self.regions}),
                "shader_kernels": [r.metadata.get("kernel", "") for r in self.regions]}

    def region_by_id(self, rid: str) -> IRRegion:
        for r in self.regions:
            if r.region_id == rid:
                return r
        raise KeyError(rid)

    def copy(self) -> "UniversalIR":
        # copy deep structural fields; shallow runtime refs are okay for compiler passes
        out = UniversalIR(
            name=self.name, bounds_min=list(self.bounds_min), bounds_max=list(self.bounds_max),
            composition=self.composition, global_strategy=self.global_strategy, target=self.target,
            semantic_requirements=copy.deepcopy(self.semantic_requirements),
            validation=copy.deepcopy(self.validation), diagnostics=list(self.diagnostics),
            passes=copy.deepcopy(self.passes), compiler_version=self.compiler_version,
            ir_version=self.ir_version,
        )
        for r in self.regions:
            rr = copy.copy(r)
            rr.bbox_min = list(r.bbox_min); rr.bbox_max = list(r.bbox_max)
            rr.capability_requirements = list(r.capability_requirements)
            rr.conversion_lineage = copy.deepcopy(r.conversion_lineage)
            rr.transform = copy.deepcopy(r.transform); rr.lod = copy.deepcopy(r.lod)
            rr.boundary_contract = copy.deepcopy(r.boundary_contract)
            rr.metadata = copy.deepcopy(r.metadata); rr.representation_meta = copy.deepcopy(r.representation_meta)
            out.regions.append(rr)
        for b in self.boundaries:
            bb = copy.copy(b); bb.contract = dict(b.contract); bb.metrics = copy.deepcopy(b.metrics)
            out.boundaries.append(bb)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name, "ir_version": self.ir_version, "compiler_version": self.compiler_version,
            "composition": self.composition, "bounds_min": list(self.bounds_min), "bounds_max": list(self.bounds_max),
            "semantic": self.semantic_layer(), "structural": self.structural_layer(),
            "representation": self.representation_layer(), "execution": self.execution_layer(),
            "target": self.target_layer(), "boundaries": [b.to_dict() for b in self.boundaries],
            "validation": dict(self.validation), "passes": list(self.passes),
            "diagnostics": list(self.diagnostics), "global_strategy": self.global_strategy,
            "target_name": self.target,
        }

    def serialized_bytes_estimate(self) -> int:
        # unique representation payload bytes + header estimate; used by passes to report savings
        seen = set(); total = 0
        for r in self.regions:
            key = r.shared_payload_id or (r.region_id + hashlib.sha256(r.payload).hexdigest())
            if key in seen:
                continue
            seen.add(key); total += len(r.payload)
        return int(total)


class PassManager:
    def __init__(self):
        self.passes: Dict[str, Any] = {}

    def register(self, name: str, fn):
        self.passes[name] = fn

    def run(self, ir: UniversalIR, names: Optional[Sequence[str]] = None) -> Tuple[UniversalIR, List[Dict[str, Any]]]:
        out = ir.copy()
        records = []
        for name in (list(names) if names is not None else list(self.passes.keys())):
            if name not in self.passes:
                raise KeyError(f"unknown compiler pass {name!r}")
            before = out.serialized_bytes_estimate(); before_regions = len(out.regions); before_bounds = len(out.boundaries)
            res = self.passes[name](out)
            if isinstance(res, tuple):
                out, info = res
            else:
                info = res or {}
            rec = {"pass": name, "before_bytes": before, "after_bytes": out.serialized_bytes_estimate(),
                   "before_regions": before_regions, "after_regions": len(out.regions),
                   "before_boundaries": before_bounds, "after_boundaries": len(out.boundaries),
                   **dict(info)}
            out.passes.append(rec)
            records.append(rec)
        return out, records


# ---------------------------------------------------------------------------
# Validated passes
# ---------------------------------------------------------------------------
def _validate_ir(ir: UniversalIR) -> UniversalIR:
    for r in ir.regions:
        if r.bbox_min and r.bbox_max and any(b <= a for a, b in zip(r.bbox_min, r.bbox_max)):
            raise ContractError(f"invalid region bounds for {r.region_id}")
        if r.representation is None and not r.representation_meta:
            raise ContractError(f"region {r.region_id} has no representation")
        if r.representation is not None:
            for cap in r.capability_requirements:
                if not r.representation.supports(cap):
                    raise CapabilityError(r.representation.family, cap,
                                          f"region {r.region_id} requires unsupported capability {cap}")
        if r.role == "surface" and r.representation is not None and r.representation.contract.geometry_domain == "volume":
            raise ContractError(f"surface role assigned volume representation in {r.region_id}")
    return ir


def pass_validate_semantics(ir: UniversalIR) -> Dict[str, Any]:
    _validate_ir(ir)
    ir.validation["semantic_pass"] = {"valid": True, "regions": len(ir.regions),
                                      "capability_requirements_checked": sum(len(r.capability_requirements) for r in ir.regions)}
    return {"semantics_valid": True, "capabilities_checked": sum(len(r.capability_requirements) for r in ir.regions)}


def pass_consolidate_shared_storage(ir: UniversalIR) -> Dict[str, Any]:
    # Share identical payload bytes across regions and identical coordinate transforms.
    payload_seen: Dict[str, str] = {}
    shared_payload_count = 0; bytes_saved = 0
    for r in ir.regions:
        if not r.payload:
            if r.representation is not None:
                r.payload = r.representation.serialize_payload()
        h = hashlib.sha256(r.payload).hexdigest() if r.payload else ""
        if h and h in payload_seen:
            r.shared_payload_id = payload_seen[h]
            shared_payload_count += 1; bytes_saved += len(r.payload)
        else:
            if h:
                payload_seen[h] = f"payload_{len(payload_seen):04d}"
            r.shared_payload_id = payload_seen.get(h) if h else None
    frames: Dict[str, str] = {}
    frame_alias = 0
    for r in ir.regions:
        key = json.dumps(r.transform, sort_keys=True)
        if key not in frames:
            frames[key] = f"frame_{len(frames):04d}"
        else:
            frame_alias += 1
        r.coordinate_frame_id = frames[key]
    ir.validation["shared_storage"] = {"shared_payloads": shared_payload_count, "unique_payloads": len(payload_seen),
                                       "bytes_saved_estimate": bytes_saved, "unique_frames": len(frames),
                                       "frame_aliases": frame_alias}
    return {"shared_payloads": shared_payload_count, "bytes_saved_estimate": bytes_saved,
            "unique_frames": len(frames)}


def pass_fold_zero_residuals(ir: UniversalIR) -> Dict[str, Any]:
    # Remove residual nodes whose declared error contribution is exactly zero.
    kept = []; removed = 0
    by_id = {r.region_id: r for r in ir.regions}
    for r in ir.regions:
        meta = r.metadata
        if meta.get("node_kind") == "residual" and float(meta.get("residual_max_abs", 1.0)) <= 1e-12:
            base_id = meta.get("base_region")
            if base_id in by_id:
                removed += 1
                # redirect boundaries referencing residual to base
                for b in ir.boundaries:
                    if b.a == r.region_id: b.a = base_id
                    if b.b == r.region_id: b.b = base_id
                continue
        kept.append(r)
    ir.regions = kept
    ir.boundaries = [b for b in ir.boundaries if b.a != b.b]
    return {"removed_zero_residual_regions": removed}


def pass_fold_identity_conversions(ir: UniversalIR) -> Dict[str, Any]:
    folded = 0
    for r in ir.regions:
        lin = r.conversion_lineage
        if not lin:
            continue
        # Remove duplicate consecutive identity / exact-weight conversions metadata without changing representation
        new = []
        prev = None
        for step in lin:
            key = (step.get("from"), step.get("to"))
            if step.get("exact") is True and prev is not None and key[0] == key[1]:
                folded += 1
                continue
            if new:
                p = new[-1]
                if p.get("from") == step.get("to") and p.get("to") == step.get("from") and step.get("exact") is True:
                    # redundant round-trip exact conversion folded
                    new.pop(); folded += 1; prev = new[-1] if new else None
                    continue
            new.append(step); prev = step
        r.conversion_lineage = new
    return {"folded_conversions": folded}


def pass_eliminate_redundant_boundaries(ir: UniversalIR) -> Dict[str, Any]:
    seen = set(); kept = []; removed = 0
    for b in ir.boundaries:
        if b.a == b.b:
            removed += 1; continue
        key = tuple(sorted((b.a, b.b))) + (json.dumps(b.contract, sort_keys=True),)
        if key in seen:
            removed += 1; continue
        seen.add(key); kept.append(b)
    ir.boundaries = kept
    return {"removed_duplicate_boundaries": removed, "remaining_boundaries": len(kept)}


def pass_propagate_error_bounds(ir: UniversalIR) -> Dict[str, Any]:
    """Propagate conversion-lineage error estimates into region upper bounds."""
    propagated = 0; unknown = 0
    for r in ir.regions:
        lineage_err = sum(float(s.get("measured_error", s.get("nominal_error", 0.0)) or 0.0)
                          for s in r.conversion_lineage)
        base = r.error_bound
        if base is None and lineage_err > 0:
            r.error_bound = lineage_err; r.error_kind = "propagated_conversion_bound"; propagated += 1
        elif base is not None:
            r.error_bound = float(base) + lineage_err; r.error_kind = r.error_kind or "combined_bound"
            propagated += 1
        else:
            unknown += 1
    # global propagated upper bound is max over region bounds (union/partition geometry)
    vals = [float(r.error_bound) for r in ir.regions if r.error_bound is not None]
    ir.semantic_requirements["propagated_global_error_bound"] = max(vals) if vals else None
    return {"bounds_propagated": propagated, "unknown_bounds": unknown,
            "global_upper_bound": max(vals) if vals else None}


def pass_specialize_precision(ir: UniversalIR, mode: str = "fp16") -> UniversalIR:
    """Apply representation-specific precision lowering where supported."""
    changed = 0
    for r in ir.regions:
        if r.precision == mode:
            continue
        rep = r.representation
        if rep is not None and rep.contract.geometry_domain == "volume" and rep.family in (
                "polynomial_implicit", "rational_implicit", "fourier_spectral", "compact_rbf"):
            try:
                rep2 = rep.with_precision(mode)
                r.representation = rep2
                r.precision = mode
                r.payload = rep2.serialize_payload()
                changed += 1
            except Exception:
                pass
    return {"precision_changed_regions": changed, "precision_mode": mode}


def pass_assign_execution_strategies(ir: UniversalIR, strategy: str = "specialized") -> UniversalIR:
    """Apply deterministic execution strategy assignment based on contracts."""
    for r in ir.regions:
        rep = r.representation
        fam = getattr(rep, "family", r.representation_meta.get("family", ""))
        if fam in ("analytic_primitive",):
            r.execution_strategy = "analytic_ray" if rep is not None and (rep.op in ("sphere", "box")) else "field_march"
        elif fam in ("bezier_patch", "nurbs_patch", "triangle_mesh"):
            r.execution_strategy = "patch_ray_triangle" if fam != "triangle_mesh" else "mesh_ray_triangle"
        elif fam == "structural_program":
            r.execution_strategy = "structural_field_march"
        elif fam in ("usir_sdf", "polynomial_implicit", "rational_implicit", "fourier_spectral",
                     "compact_rbf", "local_hermite", "sparse_volumetric", "hybrid_residual", "local_taylor_field"):
            r.execution_strategy = "field_march"
        else:
            r.execution_strategy = "field_march_conservative"
        r.metadata["kernel"] = r.execution_strategy
    ir.global_strategy = strategy
    return {"assigned_strategies": {r.region_id: r.execution_strategy for r in ir.regions}}


def default_pass_manager(precision_mode: Optional[str] = None) -> PassManager:
    pm = PassManager()
    pm.register("validate_semantics", pass_validate_semantics)
    pm.register("consolidate_shared_storage", pass_consolidate_shared_storage)
    pm.register("fold_zero_residuals", pass_fold_zero_residuals)
    pm.register("fold_identity_conversions", pass_fold_identity_conversions)
    pm.register("eliminate_redundant_boundaries", pass_eliminate_redundant_boundaries)
    pm.register("propagate_error_bounds", pass_propagate_error_bounds)
    pm.register("assign_execution_strategies", lambda ir: pass_assign_execution_strategies(ir))
    if precision_mode and precision_mode != "fp32":
        pm.register("specialize_precision", lambda ir: pass_specialize_precision(ir, precision_mode))
    return pm
