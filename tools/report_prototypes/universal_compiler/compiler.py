#!/usr/bin/env python3
"""Universal geometry compiler, evaluation metrics and execution planner."""
from __future__ import annotations

import copy
import hashlib
import math
import sys
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UGR = ROOT / "tools" / "report_prototypes" / "universal_geometry"
for p in (str(HERE), str(UGR), ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "structure",
          ROOT / "tools" / "report_prototypes" / "multiresolution"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import representations as rp
from representations import (
    UniversalRepresentation, AnalyticPrimitive, LocalTaylorField, ImplicitModelAdapter,
    LocalHermiteAdapter, SparseOctreeAdapter, USIRAdapter, StructuralProgramAdapter,
    HybridResidualAdapter, BezierPatchAdapter, NURBSPatchAdapter, TriangleMeshAdapter,
    field_curvature_proxy, normalize, _as_rays, _ray_box_interval,
)
from contracts import (
    CapabilityError, ContractError, UnsupportedFeatureError,
    GUARANTEE_EXACT, GUARANTEE_APPROXIMATE, GUARANTEE_CONSERVATIVE,
)
from hybrid_scene import UniversalObject, SpatialRegion
from ir import (
    UniversalIR, IRRegion, IRBoundary, PassManager, default_pass_manager,
    COMPILER_VERSION, pass_assign_execution_strategies,
)
import format as ugformat
from conversion_graph import ConversionGraph, FIELD_FAMILIES, SURFACE_FAMILIES
import universal_frontends as uf
import universal_metrics as um
import universal_backends as ub
import base as ugb
import implicit_models as ugim
import local_models as uglm
import structural as ugsm
import hybrid as ugh

DOMAIN_HALF = 0.62
DEFAULT_BOUNDS = ([-DOMAIN_HALF] * 3, [DOMAIN_HALF] * 3)


# ---------------------------------------------------------------------------
# Fitting helpers
# ---------------------------------------------------------------------------
def fit_representation_from_split(split: Dict[str, Any], shape_name: str, family: str,
                                   config: Optional[Dict[str, Any]] = None) -> UniversalRepresentation:
    cfg = dict(config or {})
    if family == "usir_sdf":
        kind = cfg.get("kind", "grid")
        if kind == "analytic_csg":
            m = ugim.USIRSDFBaselineModel.fit(shape_name, split, kind="analytic_csg")
            return USIRAdapter(m.module, shape_name, dict(m.config), dict(m.meta), True)
        if kind == "grid":
            m = ugim.USIRSDFBaselineModel.fit(shape_name, split, kind="grid", dim=int(cfg.get("dim", 16)), bits=int(cfg.get("bits", 16)))
            return USIRAdapter(m.module, shape_name, dict(m.config), dict(m.meta), False)
        if kind == "region":
            m = ugim.USIRSDFBaselineModel.fit(shape_name, split, kind="region", budget=float(cfg.get("budget", 0.04)),
                                              max_depth=int(cfg.get("max_depth", 2)), bits=16)
            return USIRAdapter(m.module, shape_name, dict(m.config), dict(m.meta), False)
        if kind == "wavelet":
            m = ugim.USIRSDFBaselineModel.fit(shape_name, split, kind="wavelet", dim=int(cfg.get("dim", 16)),
                                              keep_fraction=float(cfg.get("keep_fraction", 0.25)), bits=16)
            return USIRAdapter(m.module, shape_name, dict(m.config), dict(m.meta), False)
        raise ValueError(kind)
    if family == "polynomial_implicit":
        m = ugim.PolynomialImplicitModel.fit(shape_name, split, degree=int(cfg.get("degree", 4)))
        return ImplicitModelAdapter(m, shape_name)
    if family == "rational_implicit":
        m = ugim.RationalImplicitModel.fit(shape_name, split, p_degree=int(cfg.get("p_degree", 4)),
                                           q_degree=int(cfg.get("q_degree", 1)))
        return ImplicitModelAdapter(m, shape_name)
    if family == "fourier_spectral":
        m = ugim.SpectralFourierModel.fit(shape_name, split, max_freq=int(cfg.get("max_freq", 2)))
        return ImplicitModelAdapter(m, shape_name)
    if family == "compact_rbf":
        m = ugim.CompactRBFModel.fit(shape_name, split, n_centers=int(cfg.get("n_centers", 32)),
                                     support=float(cfg.get("support", 0.9)))
        return ImplicitModelAdapter(m, shape_name)
    if family == "local_hermite":
        m = uglm.LocalHermiteModel.fit(shape_name, split, depth=int(cfg.get("depth", 2)),
                                       degree=int(cfg.get("degree", 2)))
        return LocalHermiteAdapter(m, shape_name)
    if family == "sparse_volumetric":
        m = uglm.SparseOctreeModel.fit(shape_name, split, max_depth=int(cfg.get("max_depth", 3)),
                                       margin=float(cfg.get("margin", 0.035)))
        return SparseOctreeAdapter(m, shape_name)
    if family == "structural_program":
        m = ugsm.StructuralProgramModel.fit(shape_name, split, max_primitives=int(cfg.get("max_primitives", 2)),
                                            segment_k=int(cfg.get("segment_k", 2)), refine=bool(cfg.get("refine", True)))
        return StructuralProgramAdapter(m, shape_name)
    if family == "hybrid_residual":
        m = ugh.HybridModel.fit(shape_name, split, base_kind=cfg.get("base_kind", "rbf"),
                                base_config=cfg.get("base_config", {"n_centers": 24, "support": 0.8}),
                                residual_depth=int(cfg.get("residual_depth", 2)),
                                residual_degree=int(cfg.get("residual_degree", 2)))
        return HybridResidualAdapter(m, shape_name)
    if family == "bezier_patch":
        return BezierPatchAdapter.fit(shape_name, split, max_patches=int(cfg.get("max_patches", 12)),
                                      degree=int(cfg.get("degree", 2)), grid=7,
                                      tess_seg=int(cfg.get("tess_seg", 2)))
    if family == "nurbs_patch":
        return NURBSPatchAdapter.fit(shape_name, split, max_patches=int(cfg.get("max_patches", 8)),
                                     degree=int(cfg.get("degree", 2)), tess_seg=int(cfg.get("tess_seg", 2)))
    if family == "local_taylor_field":
        lo, hi = cfg.get("bbox", (DEFAULT_BOUNDS[0], DEFAULT_BOUNDS[1]))
        return LocalTaylorField.fit(split["_fn"], shape_name, (lo, hi),
                                    cells=tuple(cfg.get("cells", (2, 2, 2))),
                                    degree=int(cfg.get("degree", 3)))
    if family == "analytic_primitive":
        return AnalyticPrimitive(cfg.get("op", "sphere"), cfg["params"], shape_name)
    raise KeyError(family)


def build_sdf_baseline_object(split: Dict[str, Any], shape_name: str, config: Optional[Dict[str, Any]] = None) -> UniversalObject:
    cfg = dict(config or {})
    analytic = bool(split.get("analytic_csg", False)) and shape_name in getattr(uf, "REFERENCE_DEFS", {})
    if analytic:
        rep = fit_representation_from_split(split, shape_name, "usir_sdf", {"kind": "analytic_csg"})
    else:
        rep = fit_representation_from_split(split, shape_name, "usir_sdf", {"kind": "grid", "dim": int(cfg.get("dim", 18))})
    reg = SpatialRegion("sdf_region", rep, DEFAULT_BOUNDS[0], DEFAULT_BOUNDS[1], role="volume", priority=0,
                        label="usir_sdf_baseline", boundary_contract={"positional_tolerance": 0.02, "normal_deg_tolerance": 15.0})
    return UniversalObject(shape_name + "_sdf_only", [reg], composition="partition", bounds=DEFAULT_BOUNDS,
                           metadata={"pipeline": "sdf_only", "analytic_csg": analytic})


def single_region_object(shape_name: str, rep: UniversalRepresentation, pipeline: str = "specialized_single") -> UniversalObject:
    role = "surface" if rep.contract.geometry_domain == "surface" else "volume"
    reg = SpatialRegion("r0", rep, DEFAULT_BOUNDS[0], DEFAULT_BOUNDS[1], role=role, priority=0,
                        label=rep.variant, boundary_contract={"positional_tolerance": 0.03, "normal_deg_tolerance": 20.0})
    return UniversalObject(shape_name + "_" + pipeline, [reg], composition="partition", bounds=DEFAULT_BOUNDS,
                           metadata={"pipeline": pipeline})


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _field_eval_typed(rep_or_obj, P: np.ndarray, degree: str = "implicit") -> np.ndarray:
    if isinstance(rep_or_obj, UniversalObject):
        if degree == "sdf":
            try:
                return np.asarray(rep_or_obj.evaluate_sdf(P, require_complete=False).values, dtype=np.float64).reshape(-1)
            except CapabilityError:
                return np.asarray(rep_or_obj.evaluate_implicit(P).values, dtype=np.float64).reshape(-1)
        return np.asarray(rep_or_obj.evaluate_implicit(P).values, dtype=np.float64).reshape(-1)
    return np.asarray(rep_or_obj.evaluate_implicit(P).values, dtype=np.float64).reshape(-1)


def _gradient_typed(rep_or_obj, P: np.ndarray) -> np.ndarray:
    if isinstance(rep_or_obj, UniversalObject):
        return np.asarray(rep_or_obj.gradient(P), dtype=np.float64).reshape(-1, 3)
    return np.asarray(rep_or_obj.gradient(P), dtype=np.float64).reshape(-1, 3)


def evaluate_geometry_metrics(target: Any, split: Dict[str, Any], part: str = "test",
                              ref_curvature: Optional[np.ndarray] = None,
                              topology: bool = True) -> Dict[str, Any]:
    """Common metrics for a UniversalObject or a single representation."""
    P_s = np.asarray(split[part]["surface_P"], dtype=np.float64)
    N_ref = np.asarray(split[part]["surface_normal"], dtype=np.float64)
    P_f = np.asarray(split[part]["P"], dtype=np.float64)
    V_ref = np.asarray(split[part]["V"], dtype=np.float64)
    caps = (target.capability_status() if isinstance(target, UniversalObject) else target.contract.to_dict())
    has_field = True
    try:
        V_s = _field_eval_typed(target, P_s)
        G = _gradient_typed(target, P_s)
        gn = np.linalg.norm(G, axis=1)
        res = np.abs(V_s) / np.maximum(gn, 0.05)
        normals = normalize(G, 1e-9)
        valid_n = np.isfinite(V_s) & (gn > 1e-5)
        cos = np.clip(np.sum(normals * N_ref, axis=1), -1, 1)
        ang = np.degrees(np.arccos(cos))[valid_n]
        V_f = _field_eval_typed(target, P_f)
        field_rmse = float(np.sqrt(np.mean((V_f - V_ref) ** 2)))
        field_max = float(np.max(np.abs(V_f - V_ref)))
        sign_err = float(np.mean((V_f < 0) != (V_ref < 0)))
        curvature_err = None
        if ref_curvature is not None:
            try:
                if isinstance(target, UniversalObject):
                    V0 = _field_eval_typed(target, P_s)
                    # numerical laplacian via object
                    def ffn(Q):
                        return _field_eval_typed(target, Q)
                    cpred = field_curvature_proxy(ffn, P_s)
                else:
                    cpred = target.curvature_proxy(P_s)
                curvature_err = float(np.nanmean(np.abs(cpred - ref_curvature)))
            except Exception:
                curvature_err = None
        out = {
            "surface_rms": float(np.sqrt(np.mean(res ** 2))) if len(res) else None,
            "surface_max": float(np.max(res)) if len(res) else None,
            "surface_mean": float(np.mean(res)) if len(res) else None,
            "surface_p95": float(np.percentile(res, 95)) if len(res) else None,
            "normal_mean_deg": float(np.mean(ang)) if len(ang) else None,
            "normal_p95_deg": float(np.percentile(ang, 95)) if len(ang) else None,
            "normal_max_deg": float(np.max(ang)) if len(ang) else None,
            "curvature_proxy_mean_abs_error": curvature_err,
            "field_rmse": field_rmse, "field_max": field_max,
            "sign_mismatch_fraction": sign_err,
            "coverage_fraction": float(np.mean(res <= 0.025)) if len(res) else None,
            "field_query_available": True,
        }
    except Exception as exc:
        # surface-only evaluation
        try:
            if isinstance(target, UniversalObject):
                # surface-only composite: use first surface region surface_query
                reps = [r.representation for r in target.regions if r.role == "surface"]
                out_q = reps[0].surface_query(P_s)
            else:
                out_q = target.surface_query(P_s)
            res = np.abs(np.asarray(out_q.residual, dtype=np.float64))
            cos = np.clip(np.sum(normalize(out_q.normals) * N_ref, axis=1), -1, 1)
            ang = np.degrees(np.arccos(cos))
            out = {
                "surface_rms": float(np.sqrt(np.mean(res ** 2))),
                "surface_max": float(np.max(res)),
                "surface_mean": float(np.mean(res)),
                "surface_p95": float(np.percentile(res, 95)),
                "normal_mean_deg": float(np.mean(ang)),
                "normal_p95_deg": float(np.percentile(ang, 95)),
                "normal_max_deg": float(np.max(ang)),
                "curvature_proxy_mean_abs_error": None,
                "field_rmse": None, "field_max": None, "sign_mismatch_fraction": None,
                "coverage_fraction": float(np.mean(res <= 0.025)),
                "field_query_available": False,
                "surface_only_note": str(exc)[:120],
            }
        except Exception as exc2:
            out = {"surface_rms": None, "surface_max": None, "surface_mean": None, "surface_p95": None,
                   "normal_mean_deg": None, "normal_p95_deg": None, "normal_max_deg": None,
                   "curvature_proxy_mean_abs_error": None, "field_rmse": None, "field_max": None,
                   "sign_mismatch_fraction": None, "coverage_fraction": None,
                   "field_query_available": False, "error": str(exc2)}
    if topology and out.get("field_query_available"):
        try:
            rt = split["reference_topology"]
            Pg = np.asarray(rt["P"], dtype=np.float64)
            ref_occ = np.asarray(rt["occ"], dtype=bool)
            Vg = _field_eval_typed(target, Pg)
            Vg = np.nan_to_num(Vg, nan=1e3, posinf=1e3, neginf=-1e3)
            occ = (Vg < 0).reshape(ref_occ.shape)
            inter = int(np.sum(occ & ref_occ)); union_v = int(np.sum(occ | ref_occ))
            comps = int(um._components(occ)); cavs = int(um._cavities(occ))
            thin = np.asarray(rt["thin_mask"], dtype=bool)
            out["topology"] = {
                "components": comps, "components_ref": int(rt["components"]),
                "components_match": comps == int(rt["components"]),
                "cavities": cavs, "cavities_ref": int(rt["cavities"]),
                "cavities_match": cavs == int(rt["cavities"]),
                "occupancy_iou": float(inter / union_v) if union_v else 1.0,
                "thin_feature_recall": float(np.mean(occ[thin] == ref_occ[thin])) if np.any(thin) else None,
                "topology_exact": bool(comps == int(rt["components"]) and cavs == int(rt["cavities"])),
            }
        except Exception as exc:
            out["topology"] = {"error": str(exc)[:100]}
    else:
        out["topology"] = None
    return out


def reference_curvature_for_split(split: Dict[str, Any], part: str = "test") -> np.ndarray:
    return field_curvature_proxy(split["_fn"], split[part]["surface_P"])


def container_metrics_for_object(obj: UniversalObject, plan: Optional[Dict[str, Any]] = None,
                                 validation: Optional[Dict[str, Any]] = None,
                                 passes: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    raw = ugformat.serialize_object(obj, execution_plan=plan, validation=validation or {}, metadata={"passes": passes or []})
    return {"raw_bytes": len(raw), "zlib_bytes": len(zlib.compress(raw, 6)),
            "sha256": hashlib.sha256(raw).hexdigest(), "container": raw}


# ---------------------------------------------------------------------------
# Execution planner
# ---------------------------------------------------------------------------
DEFAULT_COST_TABLE = {
    "analytic_ray": 1.0, "patch_ray_triangle": 2.2, "mesh_ray_triangle": 2.0,
    "field_march": 3.5, "structural_field_march": 2.8, "field_march_conservative": 4.5,
}


class ExecutionPlanner:
    """Selects execution strategy per region from contracts, geometry and cost model."""
    def __init__(self, cost_table: Optional[Dict[str, float]] = None):
        self.cost_table = dict(DEFAULT_COST_TABLE)
        if cost_table:
            self.cost_table.update({k: float(v) for k, v in cost_table.items()})

    def candidates_for_region(self, region: SpatialRegion, context: Dict[str, Any]) -> List[Dict[str, Any]]:
        rep = region.representation
        fam = rep.family
        cands = []
        flops = rep.ops_estimate().get("estimated_flops_per_eval") or 100
        bounds = region.bounds()
        bbox_vol = float(np.prod(np.maximum(np.asarray(bounds[1]) - np.asarray(bounds[0]), 1e-9)))
        expected_hit = float(context.get("expected_hit_weights", {}).get(region.region_id, 1.0))
        precision = float(context.get("precision_scale", 1.0))
        if fam == "analytic_primitive":
            if rep.op in ("sphere", "box"):
                cands.append({"strategy": "analytic_ray", "guarantee": GUARANTEE_EXACT,
                              "estimated_cost": self.cost_table["analytic_ray"] * expected_hit * precision,
                              "assumptions": ["exact analytic ray intersection", "primitive intersects region bbox"]})
            cands.append({"strategy": "field_march", "guarantee": GUARANTEE_APPROXIMATE,
                          "estimated_cost": self.cost_table["field_march"] * max(1.0, flops / 60.0) * expected_hit * precision,
                          "assumptions": ["sphere tracing exact/approx SDF inside region bounds"]})
        elif fam in ("bezier_patch", "nurbs_patch"):
            tris = context.get("triangle_counts", {}).get(region.region_id, 32)
            cands.append({"strategy": "patch_ray_triangle", "guarantee": GUARANTEE_APPROXIMATE,
                          "estimated_cost": self.cost_table["patch_ray_triangle"] * (0.4 + tris / 100.0) * expected_hit * precision,
                          "assumptions": ["surface-oriented ray-triangle tessellation", "no volume field query"]})
        elif fam == "triangle_mesh":
            tris = context.get("triangle_counts", {}).get(region.region_id, 64)
            cands.append({"strategy": "mesh_ray_triangle", "guarantee": GUARANTEE_EXACT,
                          "estimated_cost": self.cost_table["mesh_ray_triangle"] * (0.4 + tris / 100.0) * expected_hit * precision,
                          "assumptions": ["exact ray-triangle intersection on linear mesh"]})
        elif fam == "structural_program":
            cands.append({"strategy": "structural_field_march", "guarantee": GUARANTEE_APPROXIMATE,
                          "estimated_cost": self.cost_table["structural_field_march"] * max(1.0, flops / 150.0) * expected_hit * precision,
                          "assumptions": ["structural program field evaluation + marching"]})
            cands.append({"strategy": "field_march", "guarantee": GUARANTEE_APPROXIMATE,
                          "estimated_cost": self.cost_table["field_march"] * max(1.0, flops / 150.0) * expected_hit * precision,
                          "assumptions": ["generic field march on program field"]})
        else:
            # field-capable families
            scale = max(0.5, flops / 200.0)
            if fam in ("sparse_volumetric",):
                scale *= 2.5
            if fam in ("local_taylor_field", "local_hermite"):
                scale *= 0.45
            if fam == "usir_sdf" and getattr(rep, "exact", False):
                # exact SDF can sphere trace reliably; non-SDF implicit needs conservative stepping
                cands.append({"strategy": "field_march", "guarantee": GUARANTEE_EXACT,
                              "estimated_cost": self.cost_table["field_march"] * scale * expected_hit * precision,
                              "assumptions": ["exact-distance sphere tracing"]})
            else:
                cands.append({"strategy": "field_march_conservative" if not (fam == "usir_sdf") else "field_march",
                              "guarantee": GUARANTEE_APPROXIMATE if fam != "usir_sdf" else GUARANTEE_EXACT,
                              "estimated_cost": self.cost_table["field_march_conservative" if fam != "usir_sdf" else "field_march"] * scale * expected_hit * precision,
                              "assumptions": ["empirical Lipschitz field marching inside region bounds"]})
        # filter by contract capability ray_intersection
        cands = [c for c in cands if rep.supports("ray_intersection")]
        return cands

    def plan_object(self, obj: UniversalObject, context: Optional[Dict[str, Any]] = None,
                    fixed_strategy: Optional[str] = None) -> Dict[str, Any]:
        context = dict(context or {})
        plan = {}
        total = 0.0
        for r in obj.regions:
            cands = self.candidates_for_region(r, context)
            if not cands:
                raise CapabilityError(r.family, "ray_intersection", f"no planner candidate for region {r.region_id}")
            if fixed_strategy:
                # keep candidates matching fixed strategy; if unsupported fallback to conservative field/patch strategy
                match = [c for c in cands if c["strategy"] == fixed_strategy]
                if not match:
                    if fixed_strategy in ("field_march", "field_march_conservative"):
                        # surface-only regions cannot be field-marched
                        if r.role == "surface":
                            match = [c for c in cands if c["strategy"].endswith("ray_triangle")]
                    if not match:
                        match = cands
                chosen = min(match, key=lambda c: c["estimated_cost"])
            else:
                chosen = min(cands, key=lambda c: (c["estimated_cost"], c["strategy"]))
            r.representation  # keep
            r.metadata["planned_strategy"] = chosen["strategy"]
            total += chosen["estimated_cost"]
            plan[r.region_id] = {"chosen": chosen, "candidates": cands,
                                 "family": r.family, "role": r.role}
        return {"regions": plan, "total_estimated_cost": float(total),
                "mode": "fixed_" + fixed_strategy if fixed_strategy else "auto_cost_model",
                "context": context}


# ---------------------------------------------------------------------------
# Compiler
# ---------------------------------------------------------------------------
@dataclass
class CompilationResult:
    ok: bool
    name: str
    object: Optional[UniversalObject]
    ir: Optional[UniversalIR]
    plan: Dict[str, Any]
    container: bytes
    container_summary: Dict[str, Any]
    stage_times_sec: Dict[str, float]
    compile_wall_sec: float
    passes: List[Dict[str, Any]]
    validation: Dict[str, Any]
    diagnostics: List[str]
    gpu_codegen: Optional[Dict[str, Any]] = None
    flags: List[str] = field(default_factory=list)
    serialization_plan: Optional[Dict[str, Any]] = None
    serialization_metadata: Optional[Dict[str, Any]] = None

    def summary(self) -> Dict[str, Any]:
        return {
            "ok": self.ok, "name": self.name, "compile_wall_sec": self.compile_wall_sec,
            "stage_times_sec": dict(self.stage_times_sec),
            "container": dict(self.container_summary),
            "plan": self.plan, "passes": self.passes, "validation": self.validation,
            "diagnostics": list(self.diagnostics), "flags": list(self.flags),
            "gpu_codegen": self.gpu_codegen,
        }


class UniversalGeometryCompiler:
    def __init__(self, graph: Optional[ConversionGraph] = None,
                 planner: Optional[ExecutionPlanner] = None,
                 pass_manager: Optional[PassManager] = None):
        self.graph = graph or ConversionGraph()
        self.planner = planner or ExecutionPlanner()
        self.pass_manager = pass_manager or default_pass_manager()

    def object_to_ir(self, obj: UniversalObject, precision: str = "fp32",
                     error_bounds: Optional[Dict[str, float]] = None) -> UniversalIR:
        ir = UniversalIR(name=obj.name, bounds_min=obj.bounds_min.tolist(), bounds_max=obj.bounds_max.tolist(),
                         composition=obj.composition, semantic_requirements={
                             "capabilities": obj.capability_status(),
                             "required_semantics": obj.metadata.get("required_semantics", []),
                         })
        for i, r in enumerate(obj.regions):
            rep = r.representation
            payload = rep.serialize_payload() if hasattr(rep, "serialize_payload") else b""
            err = None
            if error_bounds and r.region_id in error_bounds:
                err = float(error_bounds[r.region_id])
            elif r.metadata.get("error_bound") is not None:
                err = float(r.metadata["error_bound"])
            mod = IRRegion(
                region_id=r.region_id, bbox_min=r.bbox_min.tolist(), bbox_max=r.bbox_max.tolist(),
                role=r.role, priority=int(r.priority), representation=rep,
                representation_meta={
                    "family": rep.family, "variant": rep.variant,
                    "contract": rep.contract.to_dict(), "config": dict(getattr(rep, "config", {}) or {}),
                    "distance_semantics": rep.contract.distance_semantics,
                    "geometry_domain": rep.contract.geometry_domain,
                },
                error_bound=err, error_kind="declared" if err is not None else "unknown",
                capability_requirements=list(r.capability_requirements or r.metadata.get("capability_requirements", [])),
                conversion_lineage=copy.deepcopy(r.conversion_lineage or r.metadata.get("conversion_lineage", [])),
                execution_strategy=r.metadata.get("planned_strategy", ""), precision="fp32",
                metadata=dict(r.metadata), payload=payload,
            )
            # copy boundary contract, transform, lod, coordinate frame from region metadata if present
            mod.boundary_contract = dict(r.boundary_contract)
            mod.transform = dict(r.transform)
            mod.lod = list(getattr(r, "lod", []) or r.metadata.get("lod", []))
            mod.coordinate_frame_id = r.metadata.get("coordinate_frame_id", "world")
            mod.shared_payload_id = r.metadata.get("shared_payload_id")
            ir.regions.append(mod)
        links = obj.links if obj.links else obj.boundary_links_auto()
        for l in links:
            ir.boundaries.append(IRBoundary(a=l["a"], b=l["b"],
                                            contract=dict(l.get("contract", {})),
                                            reconciliation=str(l.get("reconciliation", "hard_partition"))))
        return ir

    def ir_to_object(self, ir: UniversalIR, base_object: UniversalObject) -> UniversalObject:
        regions = []
        for r in ir.regions:
            rep = r.representation
            reg = SpatialRegion(region_id=r.region_id, representation=rep, bbox_min=r.bbox_min,
                                bbox_max=r.bbox_max, role=r.role, priority=r.priority,
                                label=getattr(rep, "variant", r.representation_meta.get("variant", "")),
                                boundary_contract=dict(r.boundary_contract), transform=dict(r.transform),
                                metadata=dict(r.metadata))
            reg.conversion_lineage = list(r.conversion_lineage)
            reg.capability_requirements = list(r.capability_requirements)
            reg.execution_strategy = r.execution_strategy
            reg.precision = r.precision
            reg.error_bound = r.error_bound
            reg.error_kind = r.error_kind
            reg.lod = list(r.lod)
            if r.shared_payload_id:
                reg.metadata["shared_payload_id"] = r.shared_payload_id
            reg.metadata["region_id"] = r.region_id
            regions.append(reg)
        links = [{"a": b.a, "b": b.b, "kind": _infer_link_kind(base_object, b.a, b.b),
                  "contract": dict(b.contract), "reconciliation": b.reconciliation,
                  "axis": _infer_axis(regions, b.a, b.b)} for b in ir.boundaries]
        obj = UniversalObject(ir.name, regions, links=links, composition=ir.composition,
                              bounds=(ir.bounds_min, ir.bounds_max), metadata=dict(base_object.metadata))
        obj.reconciliation_strategy = getattr(base_object, "reconciliation_strategy", "hard")
        return obj

    def compile(self, obj: UniversalObject, strategy: str = "auto", target: str = "specialized",
                precision: str = "fp32", passes: Optional[List[str]] = None,
                validate_fn: Optional[Callable[[UniversalObject, UniversalIR], Dict[str, Any]]] = None,
                error_bounds: Optional[Dict[str, float]] = None,
                fixed_planner_strategy: Optional[str] = None,
                codegen_fn: Optional[Callable[[UniversalObject, UniversalIR], Dict[str, Any]]] = None,
                boundary_samples: int = 5, object_metadata: Optional[Dict[str, Any]] = None) -> CompilationResult:
        t_start = time.perf_counter()
        stage = {}
        diagnostics: List[str] = []
        flags: List[str] = []
        try:
            # 1 parse & validate
            t0 = time.perf_counter()
            if not isinstance(obj, UniversalObject):
                raise ContractError("compiler input must be a UniversalObject")
            ids = [r.region_id for r in obj.regions]
            if len(ids) != len(set(ids)):
                raise ContractError("duplicate region ids")
            if not obj.regions:
                raise ContractError("empty object")
            src_copy = copy.deepcopy(obj)
            stage["1_parse_validate"] = time.perf_counter() - t0

            # 2 semantics analysis + representation layer
            t0 = time.perf_counter()
            ir = self.object_to_ir(src_copy, precision=precision, error_bounds=error_bounds)
            sem = ir.semantic_layer()
            if strategy == "sdf_only":
                # enforce SDF requirement only where claimed
                pass
            stage["2_semantics_analysis"] = time.perf_counter() - t0

            # 3 identify geometric structure
            t0 = time.perf_counter()
            if not ir.boundaries:
                src_copy.links = src_copy.boundary_links_auto()
                for l in src_copy.links:
                    ir.boundaries.append(IRBoundary(a=l["a"], b=l["b"], contract=dict(l.get("contract", {}))))
            # repetition / shared structure summary
            fam_counts: Dict[str, int] = {}
            for r in ir.regions:
                f = getattr(r.representation, "family", r.representation_meta.get("family", ""))
                fam_counts[f] = fam_counts.get(f, 0) + 1
            ir.semantic_requirements["representation_family_counts"] = fam_counts
            stage["3_structure_analysis"] = time.perf_counter() - t0

            # 4 dependencies / representation graph + optional cross-rep conversions handled externally or by strategy
            t0 = time.perf_counter()
            if strategy == "cross_representation":
                # attempt a budgeted conversion of the largest non-SDF field region to a cheaper local Taylor/USIR grid representation
                changed = 0
                budget = float(error_bounds.get("conversion_error_budget", 0.06) if error_bounds else 0.06)
                for r in ir.regions:
                    rep = r.representation
                    if rep is None or rep.family in ("analytic_primitive", "usir_sdf"):
                        continue
                    if rep.contract.geometry_domain != "volume" or len(r.payload) < 200:
                        continue
                    target_fam = "local_taylor_field" if rep.family not in ("local_taylor_field",) else "polynomial_implicit"
                    conv = self.graph.convert(rep, target_fam, r.region_id, config={"cells": (1, 1, 1), "degree": 3},
                                              bounds=(r.bbox_min, r.bbox_max), max_error=budget)
                    if conv.get("ok"):
                        err = conv.get("final_error_vs_original", {}).get("surface_error_rms")
                        ok_err = err is not None and err <= budget * 1.5
                        new_bytes = len(conv["result"].serialize_payload())
                        if ok_err and new_bytes < len(r.payload):
                            old_lineage = list(r.conversion_lineage)
                            old_lineage.append({
                                "from": conv["source_family"], "to": conv["target_family"],
                                "exact": False, "measured_error": float(err), "nominal_error": float(err),
                                "conversion_record": conv.get("plan", {}).get("edge_names", []),
                            })
                            r.representation = conv["result"]
                            r.payload = conv["result"].serialize_payload()
                            r.conversion_lineage = old_lineage
                            r.error_bound = float(err) if r.error_bound is None else max(float(r.error_bound), float(err))
                            changed += 1
                diagnostics.append(f"cross_representation_converted_regions={changed}")
            stage["4_dependencies_representation"] = time.perf_counter() - t0

            # 5 optimize spatial decomposition / run passes
            t0 = time.perf_counter()
            pm = default_pass_manager(precision_mode=precision if precision != "fp32" else None)
            pass_names = passes if passes is not None else [
                "validate_semantics", "consolidate_shared_storage", "fold_zero_residuals",
                "fold_identity_conversions", "eliminate_redundant_boundaries", "propagate_error_bounds",
            ]
            if pass_names:
                ir, pass_records = pm.run(ir, pass_names)
            else:
                pass_records = []
            obj2 = self.ir_to_object(ir, src_copy)
            stage["5_optimize_spatial_passes"] = time.perf_counter() - t0

            # 6 execution planner
            t0 = time.perf_counter()
            context = {
                "expected_hit_weights": {r.region_id: 1.0 for r in obj2.regions},
                "triangle_counts": {},
                "precision_scale": 0.92 if precision in ("fp16", "int16") else 1.0,
            }
            for r in obj2.regions:
                rep = r.representation
                if rep.family in ("bezier_patch", "nurbs_patch"):
                    context["triangle_counts"][r.region_id] = len(rep.tessellate())
                elif rep.family in ("triangle_mesh",):
                    context["triangle_counts"][r.region_id] = len(rep.faces)
            plan = self.planner.plan_object(obj2, context=context, fixed_strategy=fixed_planner_strategy)
            for r in obj2.regions:
                chosen = plan["regions"][r.region_id]["chosen"]
                r.execution_strategy = chosen["strategy"]
                r.metadata["planned_strategy"] = chosen["strategy"]
                r.metadata["strategy_guarantee"] = chosen["guarantee"]
                r.metadata["strategy_estimated_cost"] = chosen["estimated_cost"]
                r.metadata["kernel"] = chosen["strategy"]
            # sync execution strategy into IR
            for irr in ir.regions:
                if irr.region_id in plan["regions"]:
                    irr.execution_strategy = plan["regions"][irr.region_id]["chosen"]["strategy"]
                    irr.metadata["kernel"] = irr.execution_strategy
            ir.passes = list(pass_records)
            stage["6_execution_planner"] = time.perf_counter() - t0

            # 7 target specialization / GPU lowering request + 8 codegen
            t0 = time.perf_counter()
            target_info = {"target": target, "precision": precision,
                           "dispatch": "unified" if target in ("unified", "vulkan_unified") else "specialized",
                           "strategy_mode": plan["mode"],
                           "planned_strategies": {rid: v["chosen"]["strategy"] for rid, v in plan["regions"].items()}}
            stage["7_target_specialize"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            codegen = None
            if codegen_fn is not None:
                try:
                    codegen = codegen_fn(obj2, ir)
                except Exception as exc:
                    diagnostics.append(f"codegen_failed:{type(exc).__name__}:{exc}")
                    flags.append("codegen_failed")
            stage["8_generate_executable"] = time.perf_counter() - t0

            # 9 validation
            t0 = time.perf_counter()
            validation: Dict[str, Any] = {}
            if validate_fn is not None:
                try:
                    validation.update(validate_fn(obj2, ir))
                except Exception as exc:
                    diagnostics.append(f"validation_failed:{type(exc).__name__}:{exc}")
                    flags.append("validation_failed")
            # boundary validation is part of compiler validation
            try:
                from boundaries import validate_object_boundaries
                bval = validate_object_boundaries(obj2, samples=boundary_samples)
                validation["boundaries"] = {
                    "links_total": bval["links_total"], "links_passed": bval["links_passed"],
                    "all_links_passed": bval["all_links_passed"],
                    "max_field_jump_rms": bval["max_field_jump_rms"],
                    "max_position_gap_rms": bval["max_position_gap_rms"],
                    "max_normal_jump_deg_mean": bval["max_normal_jump_deg_mean"],
                    "coverage": bval["coverage"], "flags": bval["flags"],
                }
                if not bval["all_links_passed"]:
                    flags.append("boundary_validation_warning")
            except Exception as exc:
                diagnostics.append(f"boundary_validation_failed:{type(exc).__name__}:{exc}")
                flags.append("boundary_validation_failed")
            # error-bound propagation check
            if validation.get("surface_rms") is not None and ir.semantic_requirements.get("propagated_global_error_bound") is not None:
                bound = float(ir.semantic_requirements["propagated_global_error_bound"])
                if validation["surface_rms"] > bound + 0.01:
                    flags.append("error_bound_underestimated")
            stage["9_validate"] = time.perf_counter() - t0

            # 10 serialize
            t0 = time.perf_counter()
            validation["compiler_validation_complete"] = True
            meta = dict(obj2.metadata)
            if object_metadata:
                meta.update(object_metadata)
            meta["passes"] = list(pass_records)
            ser_plan = {"target": target_info, "planner": {
                rid: {"strategy": v["chosen"]["strategy"], "estimated_cost": v["chosen"]["estimated_cost"],
                      "candidates": [c["strategy"] for c in v["candidates"]]} for rid, v in plan["regions"].items()}}
            raw = ugformat.serialize_object(
                obj2, execution_plan=ser_plan,
                compiler_version=COMPILER_VERSION, validation=validation, metadata=meta)
            csum = ugformat.container_summary(raw)
            stage["10_serialize"] = time.perf_counter() - t0
            total = time.perf_counter() - t_start
            return CompilationResult(
                ok=True, name=obj.name, object=obj2, ir=ir, plan=plan, container=raw,
                container_summary=csum, stage_times_sec=stage, compile_wall_sec=total,
                passes=pass_records, validation=validation, diagnostics=diagnostics,
                gpu_codegen=codegen, flags=flags,
                serialization_plan=ser_plan, serialization_metadata=meta)
        except Exception as exc:
            stage["failed"] = time.perf_counter() - t_start
            return CompilationResult(
                ok=False, name=getattr(obj, "name", "unknown"), object=None, ir=None, plan={},
                container=b"", container_summary={}, stage_times_sec=stage,
                compile_wall_sec=time.perf_counter() - t_start, passes=[], validation={},
                diagnostics=diagnostics + [f"{type(exc).__name__}:{exc}"], flags=flags + ["compile_failed"])


def _infer_link_kind(obj: UniversalObject, a: str, b: str) -> str:
    ra = next((r for r in obj.regions if r.region_id == a), None)
    rb = next((r for r in obj.regions if r.region_id == b), None)
    if ra is None or rb is None:
        return "volume_volume_partition"
    if ra.role == "surface" or rb.role == "surface":
        return "volume_surface_overlay"
    return "volume_volume_partition"


def _infer_axis(regions: List[SpatialRegion], a: str, b: str) -> int:
    ra = next((r for r in regions if r.region_id == a), None)
    rb = next((r for r in regions if r.region_id == b), None)
    if ra is None or rb is None:
        return 0
    for axis in range(3):
        if abs(ra.bbox_max[axis] - rb.bbox_min[axis]) < 1e-8 or abs(rb.bbox_max[axis] - ra.bbox_min[axis]) < 1e-8:
            return axis
    # otherwise axis with smallest overlap length
    overlaps = [min(ra.bbox_max[k], rb.bbox_max[k]) - max(ra.bbox_min[k], rb.bbox_min[k]) for k in range(3)]
    return int(np.argmin(overlaps))
