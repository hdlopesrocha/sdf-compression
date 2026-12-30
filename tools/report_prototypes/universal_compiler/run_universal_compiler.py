#!/usr/bin/env python3
"""Prompt 13 benchmark driver: universal geometry compiler & representation
interoperability.  Runs all ten required experiments on actual models,
compilers, containers and Vulkan shaders; writes raw JSON + optional docs."""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import hashlib
import json
import math
import os
import resource
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UGR = ROOT / "tools" / "report_prototypes" / "universal_geometry"
for p in (str(HERE), str(UGR), ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "structure",
          ROOT / "tools" / "report_prototypes" / "multiresolution"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import dataset as ugc_ds
import representations as rp
from representations import (
    UniversalRepresentation, AnalyticPrimitive, LocalTaylorField, ImplicitModelAdapter,
    LocalHermiteAdapter, SparseOctreeAdapter, USIRAdapter, StructuralProgramAdapter,
    HybridResidualAdapter, BezierPatchAdapter, NURBSPatchAdapter, TriangleMeshAdapter,
    field_curvature_proxy, normalize,
)
from contracts import CapabilityError, ContractError, UnsupportedFeatureError, MalformedAssetError
import compiler as cp
from compiler import UniversalGeometryCompiler, ExecutionPlanner, DEFAULT_COST_TABLE
from conversion_graph import ConversionGraph, FIELD_FAMILIES, SURFACE_FAMILIES
from ir import (
    UniversalIR, IRRegion, IRBoundary, PassManager, default_pass_manager,
    pass_validate_semantics, pass_consolidate_shared_storage, pass_fold_zero_residuals,
    pass_fold_identity_conversions, pass_eliminate_redundant_boundaries,
    pass_propagate_error_bounds, COMPILER_VERSION,
)
from hybrid_scene import UniversalObject, SpatialRegion
import boundaries as bd
import format as ugformat
import selection as sel
import scenes
import gpu_pipeline as gpu

DOMAIN_HALF = 0.62
BOUNDS = ([-DOMAIN_HALF] * 3, [DOMAIN_HALF] * 3)
TARGET_RMS = 0.025
TARGET_MAX = 0.09

REP_FAMILY_CONFIGS = {
    "polynomial_implicit": {"degree": 4},
    "rational_implicit": {"p_degree": 4, "q_degree": 1},
    "fourier_spectral": {"max_freq": 2},
    "compact_rbf": {"n_centers": 32, "support": 0.9},
    "local_hermite": {"depth": 2, "degree": 2},
    "sparse_volumetric": {"max_depth": 2, "margin": 0.035},
    "local_taylor_field": {"cells": (2, 2, 2), "degree": 3},
    "structural_program": {"max_primitives": 2, "segment_k": 2, "refine": True},
    "hybrid_residual": {"base_kind": "rbf", "base_config": {"n_centers": 24, "support": 0.8},
                        "residual_depth": 2, "residual_degree": 2},
    "bezier_patch": {"max_patches": 12, "degree": 2, "tess_seg": 2},
    "nurbs_patch": {"max_patches": 8, "degree": 2, "tess_seg": 2},
}
SPECIALIZED_FAMILIES = list(REP_FAMILY_CONFIGS.keys())


def sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _device_info() -> Dict[str, Any]:
    import subprocess
    info = {"vulkan_device": "AMD Radeon Graphics (RADV REMBRANDT)",
            "driver": "radv / Mesa 25.2.8-0ubuntu0.24.04.5",
            "backend": "existing tools/report_prototypes/compiler/universal_gpu_runner.cpp + Vulkan GLSL/SPIR-V"}
    try:
        out = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            if "deviceName" in line and "AMD" in line:
                info["vulkan_device"] = line.split("=", 1)[1].strip()
            if "driverInfo" in line and "Mesa" in line:
                info["driver"] = line.split("=", 1)[1].strip()
    except Exception:
        pass
    info["cpu_count"] = os.cpu_count()
    info["numpy"] = np.__version__
    info["python"] = sys.version.split()[0]
    return info


def _production_hashes(root: Path) -> Dict[str, Any]:
    paths: List[Path] = []
    for rel in ("src", "include", "shaders", "assets/algorithms"):
        p = root / rel
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix not in (".pyc", ".o"):
                    paths.append(f)
        elif p.is_file():
            paths.append(p)
    for rel in ("CMakeLists.txt",):
        p = root / rel
        if p.is_file():
            paths.append(p)
    h = hashlib.sha256(); listed = []
    for f in sorted(set(paths)):
        rel = str(f.relative_to(root)); fb = hashlib.sha256(f.read_bytes()).hexdigest()
        h.update(rel.encode()); h.update(fb.encode())
        listed.append({"path": rel, "sha256": fb})
    return {"combined_sha256": h.hexdigest(), "file_count": len(listed), "files": listed}


def dataset_summary(d: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema": d["schema"], "dataset_hash": d["dataset_hash"],
        "shape_count": d["shape_count"], "shape_names": d["shape_names"],
        "topology_grid_n": d["topology_grid_n"], "all_tags": d["all_tags"],
        "category_counts": {c: sum(1 for m in d["metadata"].values() if m["category"] == c)
                            for c in sorted({m["category"] for m in d["metadata"].values()})},
        "shapes": {name: {
            "category": m["category"], "tags": m["tags"], "description": m["description"],
            "analytic_csg": m["analytic_csg"], "source": m["source"],
            "features": m["features"], "reference_topology": m["reference_topology"],
            "sample_counts": m["sample_counts"],
        } for name, m in d["metadata"].items()},
    }


def _ref_curvature(split: Dict[str, Any], part: str = "test") -> np.ndarray:
    return field_curvature_proxy(split["_fn"], split[part]["surface_P"])


def measure_cpu_us(obj: Any, split: Dict[str, Any], part: str = "test") -> float:
    P = np.asarray(split[part]["surface_P"], dtype=np.float64)
    if isinstance(obj, UniversalObject):
        cap = obj.capability_status()
        if cap["field_eval"] != "partial_volume_only" and cap["field_eval"] and False:
            pass
        if any(r.role == "volume" for r in obj.regions) and cap["field_eval"] in ("complete", "partial_volume_only"):
            fn = lambda Q: obj.evaluate_implicit(Q, require_complete=False).values
        else:
            surf = [r for r in obj.regions if r.role == "surface"]
            fn = lambda Q: surf[0].representation.surface_query(Q).residual
    else:
        if obj.contract.geometry_domain == "surface":
            fn = lambda Q: obj.surface_query(Q).residual
        else:
            fn = lambda Q: obj.evaluate_implicit(Q).values
    fn(P[:min(4, len(P))])
    times = []
    for _ in range(3):
        t0 = time.perf_counter(); fn(P); times.append((time.perf_counter() - t0) * 1e6 / max(len(P), 1))
    return float(np.median(times))


def compact_geometry(m: Dict[str, Any]) -> Dict[str, Any]:
    top = m.get("topology") or {}
    return {
        "surface_rms": m.get("surface_rms"), "surface_max": m.get("surface_max"),
        "surface_mean": m.get("surface_mean"), "surface_p95": m.get("surface_p95"),
        "normal_mean_deg": m.get("normal_mean_deg"), "normal_p95_deg": m.get("normal_p95_deg"),
        "normal_max_deg": m.get("normal_max_deg"),
        "curvature_proxy_mean_abs_error": m.get("curvature_proxy_mean_abs_error"),
        "field_rmse": m.get("field_rmse"), "field_max": m.get("field_max"),
        "sign_mismatch_fraction": m.get("sign_mismatch_fraction"),
        "coverage_fraction": m.get("coverage_fraction"),
        "field_query_available": m.get("field_query_available"),
        "topology": top if top else None,
        "topology_exact": top.get("topology_exact") if top else None,
        "occupancy_iou": top.get("occupancy_iou") if top else None,
        "thin_feature_recall": top.get("thin_feature_recall") if top else None,
    }


def boundary_compact(b: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "links_total": b.get("links_total"), "links_passed": b.get("links_passed"),
        "all_links_passed": b.get("all_links_passed"), "flags": b.get("flags", []),
        "coverage": b.get("coverage"), "max_field_jump_rms": b.get("max_field_jump_rms"),
        "max_position_gap_rms": b.get("max_position_gap_rms"),
        "max_normal_jump_deg_mean": b.get("max_normal_jump_deg_mean"),
        "links": [{
            "a": l.get("a"), "b": l.get("b"), "kind": l.get("kind"), "passed": l.get("passed"),
            "axis": l.get("axis"), "surface_crossings": l.get("surface_crossings"),
            "field_jump_rms": l.get("field_jump_rms"), "position_gap_rms": l.get("position_gap_rms"),
            "position_gap_max": l.get("position_gap_max"),
            "normal_jump_deg_mean": l.get("normal_jump_deg_mean"),
            "normal_jump_deg_max": l.get("normal_jump_deg_max"),
            "confident_sign_mismatch_fraction": l.get("confident_sign_mismatch_fraction"),
            "zero_crossing_field_jump_rms": l.get("zero_crossing_field_jump_rms"),
            "checks": l.get("checks"),
        } for l in b.get("links", [])],
    }


def _compile_and_validate(compiler: UniversalGeometryCompiler, obj: UniversalObject, split: Optional[Dict[str, Any]],
                          strategy: str, target: str = "specialized", precision: str = "fp32",
                          passes: Optional[List[str]] = None, topology: bool = True,
                          boundary_samples: int = 5, ref_curvature: Optional[np.ndarray] = None,
                          validate: bool = True, fixed_planner_strategy: Optional[str] = None) -> Dict[str, Any]:
    vf = None
    if validate and split is not None:
        def vf(o, ir):
            m = cp.evaluate_geometry_metrics(o, split, part="test", ref_curvature=ref_curvature, topology=topology)
            return compact_geometry(m)
    plist = passes
    if plist is None and precision != "fp32":
        plist = ["validate_semantics", "consolidate_shared_storage", "fold_zero_residuals",
                 "fold_identity_conversions", "eliminate_redundant_boundaries",
                 "propagate_error_bounds", "specialize_precision"]
    t0 = time.perf_counter()
    res = compiler.compile(obj, strategy=strategy, target=target, precision=precision, passes=plist,
                           validate_fn=vf, fixed_planner_strategy=fixed_planner_strategy,
                           boundary_samples=boundary_samples)
    if res.ok and split is not None and not (validate and vf is not None):
        m = cp.evaluate_geometry_metrics(res.object, split, part="test", ref_curvature=ref_curvature, topology=topology)
        res.validation.update(compact_geometry(m))
    return {"result": res, "wall_sec": time.perf_counter() - t0}


def _fit_baseline(dataset: Dict[str, Any], name: str):
    sp = dataset["shapes"][name]
    obj = cp.build_sdf_baseline_object(sp, name)
    return obj, sp


def _fit_specialized(dataset: Dict[str, Any], name: str, fam: str):
    sp = dataset["shapes"][name]
    rep = cp.fit_representation_from_split(sp, name, fam, REP_FAMILY_CONFIGS.get(fam, {}))
    obj = cp.single_region_object(name, rep)
    return obj, sp


# ===========================================================================
# Experiments
# ===========================================================================
def exp1_sdf_only(dataset, compiler, args, log):
    log("[E1] existing SDF-only pipeline across 14 shapes")
    rows = []; gpu_rows = []
    gpu_shapes = ["sphere", "aircraft_assembly", "rabbit", "mixed_smooth_sharp"]
    for name in dataset["shape_names"]:
        sp = dataset["shapes"][name]
        obj, _ = _fit_baseline(dataset, name)
        ad = obj.regions[0].representation
        cfg = dict(getattr(ad, "config", {}))
        rc = _ref_curvature(sp)
        comp = _compile_and_validate(compiler, obj, sp, "sdf_only", target="specialized", passes=["validate_semantics"],
                                     topology=True, boundary_samples=3, ref_curvature=rc)
        res = comp["result"]
        val = cp.evaluate_geometry_metrics(obj, sp, part="val", topology=False)
        cpu_us = measure_cpu_us(obj, sp)
        payload = ad.serialize()
        row = {
            "shape": name, "family": ad.family, "variant": ad.variant, "config": cfg,
            "exact_sdf": bool(getattr(ad, "exact", False)),
            "validation": compact_geometry(val),
            "test": compact_geometry(res.validation) if res.ok else None,
            "compile": {
                "ok": res.ok, "wall_sec": comp["wall_sec"],
                "container_raw_bytes": res.container_summary.get("raw_bytes"),
                "container_zlib_bytes": res.container_summary.get("zlib_bytes"),
                "payload_raw_bytes": payload["raw_bytes"], "payload_zlib_bytes": payload["zlib_bytes"],
                "parameter_count": payload.get("parameter_count"),
                "header_bytes": res.container_summary.get("header_bytes") if "header_bytes" in res.container_summary else None,
                "strategy": list(res.plan.get("regions", {}).values())[0]["chosen"]["strategy"] if res.ok else None,
                "flags": res.flags, "diagnostics": res.diagnostics,
            },
            "cpu_eval_us_per_point": cpu_us,
            "capability_contract": ad.contract.to_dict(),
            "container_summary": res.container_summary,
        }
        rows.append(row)
        if name in gpu_shapes:
            g = gpu.measure_usir_gpu(ad, sp["test"]["P"][:208], width=args.width, height=args.height,
                                     iters=args.iters, warmup=args.warmup, include_radv=True)
            g["shape"] = name
            gpu_rows.append(g)
        log(f"  [E1] {name}: test_rms={row['test']['surface_rms'] if row['test'] else None} "
            f"container={row['compile']['container_zlib_bytes']}B compile={comp['wall_sec']:.3f}s")
    ok_rows = [r for r in rows if r["compile"]["ok"] and r["test"]]
    summary = {
        "shapes": len(rows), "compiled_ok": len(ok_rows),
        "target_passed_test": sum(1 for r in ok_rows if r["test"]["surface_rms"] <= TARGET_RMS and r["test"]["surface_max"] <= TARGET_MAX),
        "mean_test_surface_rms": float(np.mean([r["test"]["surface_rms"] for r in ok_rows])),
        "mean_test_surface_max": float(np.mean([r["test"]["surface_max"] for r in ok_rows])),
        "mean_test_normal_deg": float(np.mean([r["test"]["normal_mean_deg"] for r in ok_rows])),
        "mean_container_raw_bytes": float(np.mean([r["compile"]["container_raw_bytes"] for r in ok_rows])),
        "mean_container_zlib_bytes": float(np.mean([r["compile"]["container_zlib_bytes"] for r in ok_rows])),
        "total_container_zlib_bytes": int(sum(r["compile"]["container_zlib_bytes"] for r in ok_rows)),
        "mean_payload_zlib_bytes": float(np.mean([r["compile"]["payload_zlib_bytes"] for r in ok_rows])),
        "mean_compile_wall_sec": float(np.mean([r["compile"]["wall_sec"] for r in ok_rows])),
        "mean_cpu_eval_us_per_point": float(np.mean([r["cpu_eval_us_per_point"] for r in ok_rows])),
        "mean_topology_exact_fraction": float(np.mean([1.0 if r["test"].get("topology_exact") else 0.0 for r in ok_rows])),
    }
    return {"id": "E1", "title": "Existing SDF-only pipeline (USIR analytic/CSG or sampled grid baseline)",
            "protocol": "Existing USIR SDF representation fitted per shape; compiled through the Prompt 13 compiler container/serialization path with semantic validation only; test metrics on identical splits; actual USIR GPU eval/march measured on representative shapes.",
            "rows": rows, "gpu_rows": gpu_rows, "summary": summary}


def exp2_specialized(dataset, compiler, planner, args, log):
    log("[E2] multiple specialized representations without interoperability")
    rows = []; gpu_rows = []
    families = SPECIALIZED_FAMILIES
    gpu_shapes = ["sphere", "aircraft_assembly", "rabbit", "mixed_smooth_sharp"]
    winners = []
    for name in dataset["shape_names"]:
        sp = dataset["shapes"][name]
        per_family = {}
        for fam in families:
            t0 = time.perf_counter()
            try:
                obj = cp.single_region_object(name, cp.fit_representation_from_split(sp, name, fam, REP_FAMILY_CONFIGS.get(fam, {})))
                fit_sec = time.perf_counter() - t0
                val = cp.evaluate_geometry_metrics(obj, sp, part="val", topology=False)
                test = cp.evaluate_geometry_metrics(obj, sp, part="test", topology=False)
                comp = _compile_and_validate(compiler, obj, sp, "specialized_single_family", target="specialized",
                                             passes=["validate_semantics"], topology=False, boundary_samples=1,
                                             validate=False)
                res = comp["result"]
                payload = obj.regions[0].representation.serialize()
                cpu_us = measure_cpu_us(obj, sp)
                rec = {
                    "shape": name, "family": fam, "variant": obj.regions[0].representation.variant,
                    "config": dict(REP_FAMILY_CONFIGS.get(fam, {})),
                    "fit_sec": fit_sec, "compile_sec": comp["wall_sec"], "compile_ok": res.ok,
                    "validation": compact_geometry(val), "test": compact_geometry(test),
                    "container_raw_bytes": res.container_summary.get("raw_bytes"),
                    "container_zlib_bytes": res.container_summary.get("zlib_bytes"),
                    "payload_raw_bytes": payload["raw_bytes"], "payload_zlib_bytes": payload["zlib_bytes"],
                    "parameter_count": payload.get("parameter_count"),
                    "cpu_eval_us_per_point": cpu_us,
                    "validation_feasible": bool(val["surface_rms"] is not None and val["surface_rms"] <= TARGET_RMS
                                                and val["surface_max"] is not None and val["surface_max"] <= TARGET_MAX),
                    "test_target_passed": bool(test["surface_rms"] is not None and test["surface_rms"] <= TARGET_RMS
                                               and test["surface_max"] is not None and test["surface_max"] <= TARGET_MAX),
                    "flags": res.flags,
                }
            except Exception as exc:
                rec = {"shape": name, "family": fam, "error": f"{type(exc).__name__}: {exc}", "compile_ok": False}
            rows.append(rec); per_family[fam] = rec
        # select best single family using validation metrics only, then min zlib container/payload bytes
        valid = [(fam, r) for fam, r in per_family.items() if "error" not in r]
        feasible = [(fam, r) for fam, r in valid if r["validation_feasible"]]
        if feasible:
            wf, wr = min(feasible, key=lambda t: (t[1]["container_zlib_bytes"], t[1]["validation"]["surface_rms"], t[0]))
            rule = "validation_feasible_min_container_zlib_bytes"
        else:
            wf, wr = min(valid, key=lambda t: (t[1]["validation"]["surface_rms"] if t[1]["validation"]["surface_rms"] is not None else 1e9,
                                               t[1]["container_zlib_bytes"], t[0]))
            rule = "no_validation_feasible_min_validation_rms"
        win = {"shape": name, "selected_family": wf, "selection_rule": rule,
               "validation_feasible": wr["validation_feasible"], "validation": wr["validation"],
               "test": wr["test"], "container_zlib_bytes": wr["container_zlib_bytes"],
               "payload_zlib_bytes": wr["payload_zlib_bytes"], "compile_sec": wr["compile_sec"],
               "cpu_eval_us_per_point": wr["cpu_eval_us_per_point"],
               "families_fitted": len(valid), "families_feasible": [f for f, _ in feasible]}
        winners.append(win)
        if name in gpu_shapes:
            # actual GPU render of the best single-family representation (no interoperability)
            obj = cp.single_region_object(name, cp.fit_representation_from_split(sp, name, wf, REP_FAMILY_CONFIGS.get(wf, {})))
            plan = planner.plan_object(obj)
            strategies = {rid: v["chosen"]["strategy"] for rid, v in plan["regions"].items()}
            g = gpu.measure_unified_strategy_variant(obj, strategies, tag=f"e2_{name}_{wf}",
                                                     width=args.width, height=args.height, iters=args.iters,
                                                     warmup=args.warmup, include_radv=True)
            g["shape"] = name; g["family"] = wf
            gpu_rows.append(g)
        log(f"  [E2] {name}: winner={wf} test_rms={win['test']['surface_rms']:.4f} z={win['container_zlib_bytes']}B")
    ok = [r for r in rows if "error" not in r]
    fam_summary = {}
    for fam in families:
        fr = [r for r in ok if r["family"] == fam]
        if not fr:
            continue
        fam_summary[fam] = {
            "shapes": len(fr),
            "val_feasible": int(sum(1 for r in fr if r["validation_feasible"])),
            "test_pass": int(sum(1 for r in fr if r["test_target_passed"])),
            "mean_test_rms": float(np.mean([r["test"]["surface_rms"] for r in fr if r["test"]["surface_rms"] is not None])) if any(r["test"]["surface_rms"] is not None for r in fr) else None,
            "mean_test_max": float(np.mean([r["test"]["surface_max"] for r in fr if r["test"]["surface_max"] is not None])) if any(r["test"]["surface_max"] is not None for r in fr) else None,
            "mean_normal_deg": float(np.mean([r["test"]["normal_mean_deg"] for r in fr if r["test"]["normal_mean_deg"] is not None])) if any(r["test"]["normal_mean_deg"] is not None for r in fr) else None,
            "mean_container_zlib_bytes": float(np.mean([r["container_zlib_bytes"] for r in fr if r["container_zlib_bytes"] is not None])) if fr else None,
            "mean_payload_zlib_bytes": float(np.mean([r["payload_zlib_bytes"] for r in fr if r["payload_zlib_bytes"] is not None])) if fr else None,
            "mean_compile_sec": float(np.mean([r["compile_sec"] for r in fr])),
            "mean_cpu_eval_us_per_point": float(np.mean([r["cpu_eval_us_per_point"] for r in fr])) if fr else None,
            "semantics": fr[0]["variant"],
        }
    summary = {
        "families": families, "shapes": dataset["shape_count"], "rows_ok": len(ok),
        "family_summary": fam_summary,
        "winner_counts": {f: sum(1 for w in winners if w["selected_family"] == f) for f in sorted({w["selected_family"] for w in winners})},
        "winners_validation_feasible": sum(1 for w in winners if w["validation_feasible"]),
        "winners_test_pass": sum(1 for w in winners if w["test"]["surface_rms"] is not None
                                 and w["test"]["surface_rms"] <= TARGET_RMS and w["test"]["surface_max"] <= TARGET_MAX),
        "note": "No single specialized family is combined with another here: there is no interoperability, boundary contract, mixed object or cross-family compiler; this is the multi-specialized non-interoperable baseline.",
    }
    return {"id": "E2", "title": "Multiple specialized representations without interoperability",
            "protocol": "Eleven single-family representations fitted per shape; each compiled as an isolated one-region object (no mixed representation graph or cross-family interoperability); best single family selected by validation target then complete container zlib bytes; test metrics on identical splits.",
            "rows": rows, "winners": winners, "family_summary": fam_summary,
            "gpu_rows": gpu_rows, "summary": summary}


def build_common_auto(dataset, log):
    log("[common] building validation-constrained auto spatial decompositions for 14 shapes")
    out = {}
    for name in dataset["shape_names"]:
        sp = dataset["shapes"][name]
        t0 = time.perf_counter()
        res = sel.build_auto_partition_object(sp, name, grid=(2, 1, 2), part="val")
        # attach candidate portfolio as representation-level LOD/alternate data
        for reg, rec in zip(res["object"].regions, res["regions"]):
            reg.lod = [{"candidate": k, "val_score": v.get("val_score"), "zlib_bytes": v.get("zlib_bytes"),
                        "feasible": v.get("feasible")} for k, v in rec["candidates"].items()]
        res["build_sec_total"] = time.perf_counter() - t0
        out[name] = res
        log(f"  [common] {name}: {res['selection_counts']} regions={len(res['object'].regions)} "
            f"candidates={res['candidate_count']} pareto={res['pareto_records']} ({res['build_sec_total']:.2f}s)")
    return out


def exp3_unified_graph(dataset, compiler, args, common, log, hybrid_objs):
    log("[E3] unified representation graph compilation")
    rows = []; gpu_rows = []
    for name in dataset["shape_names"]:
        sp = dataset["shapes"][name]
        info = common[name]; obj = copy.deepcopy(info["object"])
        rc = _ref_curvature(sp)
        comp = _compile_and_validate(compiler, obj, sp, "unified_graph", target="unified",
                                     topology=True, boundary_samples=5, ref_curvature=rc)
        res = comp["result"]
        val = cp.evaluate_geometry_metrics(res.object if res.ok else obj, sp, part="val", topology=False)
        cpu_us = measure_cpu_us(res.object if res.ok else obj, sp)
        row = {
            "shape": name, "decomposition": "auto_region_selection",
            "selection_rule": info["object"].metadata.get("selection_rule"),
            "selection_counts": info["selection_counts"],
            "region_count": len(res.object.regions) if res.ok else len(obj.regions),
            "candidate_count": info["candidate_count"], "pareto_records": info["pareto_records"],
            "validation": compact_geometry(val),
            "test": compact_geometry(res.validation) if res.ok else None,
            "compile": {
                "ok": res.ok, "wall_sec": comp["wall_sec"], "stage_times_sec": res.stage_times_sec,
                "container_raw_bytes": res.container_summary.get("raw_bytes"),
                "container_zlib_bytes": res.container_summary.get("zlib_bytes"),
                "passes": res.passes, "flags": res.flags, "diagnostics": res.diagnostics,
                "plan_mode": res.plan.get("mode"),
                "strategies": {rid: v["chosen"]["strategy"] for rid, v in res.plan.get("regions", {}).items()},
            },
            "boundaries": res.validation.get("boundaries"),
            "boundary_detail_flags": res.validation.get("boundaries", {}).get("flags", []),
            "cpu_eval_us_per_point": cpu_us,
            "ir_layers": list(res.ir.semantic_layer().keys()) if res.ok and res.ir else [],
            "container_summary": res.container_summary,
        }
        rows.append(row)
        if name in ("sphere", "aircraft_assembly", "rabbit", "mixed_smooth_sharp"):
            strategies = row["compile"]["strategies"]
            g = gpu.measure_unified_strategy_variant(res.object, strategies, tag=f"e3_{name}",
                                                     width=args.width, height=args.height, iters=args.iters,
                                                     warmup=args.warmup, include_radv=True)
            g["shape"] = name; gpu_rows.append(g)
        log(f"  [E3] {name}: test_rms={row['test']['surface_rms'] if row['test'] else None} "
            f"boundaries={row['boundaries']['links_passed'] if row['boundaries'] else None}/"
            f"{row['boundaries']['links_total'] if row['boundaries'] else None} "
            f"z={row['compile']['container_zlib_bytes']}B")
    # explicit canonical mixed-object graphs
    hybrid_rows = []
    for key, hinfo in hybrid_objs.items():
        obj = copy.deepcopy(hinfo["object"])
        sp = dataset["shapes"][hinfo["reference_shape"]]
        rc = _ref_curvature(sp)
        comp = _compile_and_validate(compiler, obj, sp, "hybrid_spatial_graph", target="unified",
                                     topology=True, boundary_samples=7, ref_curvature=rc)
        res = comp["result"]
        hybrid_rows.append({
            "object": key, "reference_shape": hinfo["reference_shape"],
            "build_sec": hinfo.get("build_sec"), "families": obj.metadata.get("families"),
            "capability_status": obj.capability_status(),
            "test": compact_geometry(res.validation) if res.ok else None,
            "compile": {
                "ok": res.ok, "wall_sec": comp["wall_sec"], "stage_times_sec": res.stage_times_sec,
                "container_raw_bytes": res.container_summary.get("raw_bytes"),
                "container_zlib_bytes": res.container_summary.get("zlib_bytes"),
                "passes": res.passes, "flags": res.flags, "diagnostics": res.diagnostics,
                "plan_mode": res.plan.get("mode"),
                "strategies": {rid: v["chosen"]["strategy"] for rid, v in res.plan.get("regions", {}).items()},
            },
            "boundaries": res.validation.get("boundaries"),
            "boundary_objects": boundary_compact(bd.validate_object_boundaries(res.object if res.ok else obj, samples=7)),
            "container_summary": res.container_summary,
        })
        bcompact = hybrid_rows[-1]["boundary_objects"]
        log(f"  [E3-hybrid] {key}: test_rms={hybrid_rows[-1]['test']['surface_rms']} "
            f"boundaries={bcompact['links_passed']}/{bcompact['links_total']}")
    ok = [r for r in rows if r["compile"]["ok"] and r["test"]]
    summary = {
        "shapes": len(rows), "compiled_ok": len(ok),
        "test_target_passed": sum(1 for r in ok if r["test"]["surface_rms"] <= TARGET_RMS and r["test"]["surface_max"] <= TARGET_MAX),
        "mean_test_surface_rms": float(np.mean([r["test"]["surface_rms"] for r in ok])),
        "mean_test_surface_max": float(np.mean([r["test"]["surface_max"] for r in ok])),
        "mean_test_normal_deg": float(np.mean([r["test"]["normal_mean_deg"] for r in ok])),
        "mean_container_raw_bytes": float(np.mean([r["compile"]["container_raw_bytes"] for r in ok])),
        "mean_container_zlib_bytes": float(np.mean([r["compile"]["container_zlib_bytes"] for r in ok])),
        "total_container_zlib_bytes": int(sum(r["compile"]["container_zlib_bytes"] for r in ok)),
        "mean_compile_wall_sec": float(np.mean([r["compile"]["wall_sec"] for r in ok])),
        "boundary_links_total": int(sum((r["boundaries"] or {}).get("links_total", 0) for r in ok)),
        "boundary_links_passed": int(sum((r["boundaries"] or {}).get("links_passed", 0) for r in ok)),
        "boundary_warning_shapes": [r["shape"] for r in ok if not (r["boundaries"] or {}).get("all_links_passed", True)],
        "hybrid_objects": len(hybrid_rows),
        "hybrid_objects_boundaries_passed": sum(1 for h in hybrid_rows if h["boundary_objects"]["all_links_passed"]),
    }
    return {"id": "E3", "title": "Unified representation graph with multi-level IR and compiler passes",
            "protocol": "Same 14 validation-selected region decompositions compiled as explicit mixed-representation graphs through the five-layer IR, passes, execution planner, validation and deterministic UGC1 serialization; plus two canonical hybrid sphere objects (analytic+structural+local Taylor+hybrid residual partition, and analytic volume+Bezier patch surface overlay).",
            "rows": rows, "hybrid_rows": hybrid_rows, "gpu_rows": gpu_rows, "summary": summary}


def exp4_hybrid_decomposition(dataset, compiler, args, common, log):
    log("[E4] hybrid spatial decomposition, boundaries and reconciliation")
    decomp_rows = []
    for name in dataset["shape_names"]:
        sp = dataset["shapes"][name]
        info = common[name]; obj = copy.deepcopy(info["object"])
        t0 = time.perf_counter()
        bval = bd.validate_object_boundaries(obj, samples=7)
        bsec = time.perf_counter() - t0
        metrics = cp.evaluate_geometry_metrics(obj, sp, part="test", topology=False)
        payload_sum = sum(len(r.representation.serialize_payload()) for r in obj.regions)
        raw = ugformat.serialize_object(obj)
        decomp_rows.append({
            "shape": name, "grid": info["grid"], "selection_counts": info["selection_counts"],
            "region_records": [{
                "region_id": r["region_id"], "chosen": r["chosen"], "selection_rule": r["selection_rule"],
                "pareto_front": r["pareto_front"],
                "candidates": {k: {kk: vv for kk, vv in v.items() if kk in (
                    "family", "surface_rms", "surface_max", "field_rmse", "sign_mismatch_fraction",
                    "val_score", "feasible", "raw_bytes", "zlib_bytes", "compile_sec")}
                    for k, v in r["candidates"].items()},
            } for r in info["regions"]],
            "candidate_count": info["candidate_count"], "pareto_records": info["pareto_records"],
            "fit_wall_sec": info["build_sec_total"], "candidate_fit_sec": info["candidate_fit_sec"],
            "test": compact_geometry(metrics),
            "boundary_validation_sec": bsec,
            "boundaries": boundary_compact(bval),
            "region_payload_bytes_sum": int(payload_sum),
            "container_raw_bytes": len(raw), "container_zlib_bytes": len(zlib.compress(raw, 6)),
            "boundary_metadata_overhead_bytes_estimate": len(raw) - int(payload_sum),
            "compile_wrapper_wall_sec_est": info["build_sec_total"],
        })
        log(f"  [E4] {name}: regions={obj.regions and len(obj.regions)} boundaries={bval['links_passed']}/{bval['links_total']} "
            f"gap={bval['max_position_gap_rms']} norm={bval['max_normal_jump_deg_mean']}")
    # grid granularity ablation on challenging subset
    grid_rows = []
    subset = ["sphere", "aircraft_assembly", "rabbit", "mixed_smooth_sharp"]
    for name in subset:
        sp = dataset["shapes"][name]
        for grid in [(1, 1, 1), (2, 1, 2), (2, 2, 2)]:
            t0 = time.perf_counter()
            info = sel.build_auto_partition_object(sp, name, grid=grid, part="val")
            build_sec = time.perf_counter() - t0
            obj = info["object"]
            tb = time.perf_counter()
            bval = bd.validate_object_boundaries(obj, samples=5)
            bsec = time.perf_counter() - tb
            met = cp.evaluate_geometry_metrics(obj, sp, part="test", topology=False)
            comp = _compile_and_validate(compiler, obj, sp, "hybrid_spatial", target="specialized",
                                         passes=["validate_semantics"], topology=False, boundary_samples=3,
                                         validate=False)
            res = comp["result"]
            grid_rows.append({
                "shape": name, "grid": list(grid), "region_count": len(obj.regions),
                "selection_counts": info["selection_counts"], "candidate_count": info["candidate_count"],
                "pareto_records": info["pareto_records"], "build_sec": build_sec,
                "candidate_fit_sec": info["candidate_fit_sec"], "boundary_validation_sec": bsec,
                "compile_sec": comp["wall_sec"], "test": compact_geometry(met),
                "boundaries": boundary_compact(bval),
                "container_raw_bytes": res.container_summary.get("raw_bytes"),
                "container_zlib_bytes": res.container_summary.get("zlib_bytes"),
            })
            log(f"  [E4-grid] {name} {grid}: rms={met['surface_rms']:.4f} z={res.container_summary.get('zlib_bytes')}B "
                f"bnd={bval['links_passed']}/{bval['links_total']}")
    # reconciliation strategies on hybrid_partition_sphere
    rec_rows = []
    h = scenes.build_hybrid_partition_sphere(dataset)
    obj = h["object"]; sp = dataset["shapes"]["sphere"]
    links = obj.links
    for strat in ["hard", "overlap", "blend"]:
        r = bd.reconcile_object(obj, strategy=strat, overlap=0.015, band=0.035, links=links,
                                reference_fn=sp["_fn"], samples=7)
        rec_rows.append(r)
        log(f"  [E4-reconcile] {strat}: raw_jump={r['raw_seam_jump_rms']} eff={r['effective_seam_jump_rms']} "
            f"gaps={r['coverage']['gap_volume_fraction']} overlaps={r['coverage']['overlap_volume_fraction']} "
            f"ref_err={r.get('object_field_error_vs_reference')} "
            f"rays_multi={r['rays_multi_region_hits']} conflict={r['rays_depth_conflict_fraction']}")
    summary = {
        "common_shapes": len(decomp_rows),
        "mean_boundary_links_total": float(np.mean([r["boundaries"]["links_total"] for r in decomp_rows])),
        "mean_boundary_links_passed": float(np.mean([r["boundaries"]["links_passed"] for r in decomp_rows])),
        "boundary_all_passed_shapes": sum(1 for r in decomp_rows if r["boundaries"]["all_links_passed"]),
        "mean_boundary_validation_sec": float(np.mean([r["boundary_validation_sec"] for r in decomp_rows])),
        "mean_fit_wall_sec": float(np.mean([r["fit_wall_sec"] for r in decomp_rows])),
        "mean_container_zlib_bytes": float(np.mean([r["container_zlib_bytes"] for r in decomp_rows])),
        "mean_test_rms": float(np.mean([r["test"]["surface_rms"] for r in decomp_rows if r["test"]["surface_rms"] is not None])),
        "reconciliation": {r["strategy"]: {
            "raw_seam_jump_rms": r["raw_seam_jump_rms"], "effective_seam_jump_rms": r["effective_seam_jump_rms"],
            "gap_volume_fraction": r["coverage"]["gap_volume_fraction"],
            "overlap_volume_fraction": r["coverage"]["overlap_volume_fraction"],
            "rays_multi_region_hits": r["rays_multi_region_hits"],
            "rays_sequential_multi_region_hits": r.get("rays_sequential_multi_region_hits"),
            "rays_near_duplicate_surface_hits": r.get("rays_near_duplicate_surface_hits"),
            "rays_depth_conflict_fraction": r["rays_depth_conflict_fraction"],
            "object_field_error_vs_reference": r.get("object_field_error_vs_reference"),
            "boundary_links_passed": r["boundaries"]["links_passed"],
            "boundary_links_total": r["boundaries"]["links_total"],
        } for r in rec_rows},
    }
    return {"id": "E4", "title": "Hybrid spatial decomposition, candidate Pareto archive and boundary reconciliation",
            "protocol": "Auto spatial decomposition on all 14 shapes with validation-only candidate fitting/selection (analytic sphere fit, local Taylor cells, local compact RBF) and measured boundary continuity; grid granularity 1x1x1/2x1x2/2x2x2 tested on four representative shapes; hard vs overlapping ownership vs smoothstep transition blending compared on the hybrid partition sphere with measured seam, coverage, intersection consistency and reference deviation.",
            "rows": decomp_rows, "grid_ablation": grid_rows, "reconciliation": rec_rows, "summary": summary}


def exp5_conversions(dataset, compiler, args, common, log):
    log("[E5] cross-representation conversion graph and compilation optimization")
    graph = ConversionGraph()
    graph_summary = graph.graph_summary()
    # actual conversion case studies from analytic sphere + surface patch
    sph = AnalyticPrimitive("sphere", {"center": [0.0, 0.0, 0.0], "radius": 0.46}, "sphere")
    sp = dataset["shapes"]["sphere"]
    cases = []
    target_configs = [
        ("structural_program", {"max_primitives": 1, "segment_k": 1}),
        ("local_taylor_field", {"cells": (2, 2, 2), "degree": 3}),
        ("polynomial_implicit", {"degree": 4}),
        ("compact_rbf", {"n_centers": 32, "support": 1.0}),
        ("local_hermite", {"depth": 1, "degree": 3}),
        ("sparse_volumetric", {"max_depth": 2}),
        ("bezier_patch", {"max_patches": 8, "degree": 2}),
        ("nurbs_patch", {"max_patches": 6, "degree": 2}),
        ("triangle_mesh", {"grid_n": 10}),
        ("hybrid_residual", {"base_kind": "rbf", "base_config": {"n_centers": 24, "support": 0.9},
                             "residual_depth": 2, "residual_degree": 2}),
        ("usir_sdf", {"dim": 10}),
    ]
    for target, cfg in target_configs:
        t0 = time.perf_counter()
        try:
            conv = graph.convert(sph, target, f"conv_{target}", cfg, bounds=(BOUNDS[0], BOUNDS[1]), max_error=1.0)
            wall = time.perf_counter() - t0
            if conv.get("ok"):
                rec = conv["records"][-1]
                cases.append({
                    "source": "analytic_primitive", "target": target, "ok": True,
                    "steps": conv["plan"]["steps"], "conversion_count": conv["plan"]["conversion_count"],
                    "edge_names": conv["plan"]["edge_names"], "plan_estimated_error": conv["plan"]["estimated_error"],
                    "wall_sec": wall, "conversion_sec": conv["runtime_sec"],
                    "target_raw_bytes": rec["target_bytes"], "target_zlib_bytes": rec["target_zlib_bytes"],
                    "source_payload_bytes": len(sph.serialize_payload()),
                    "exact": rec["exact"], "error_vs_original": rec["error_vs_original"],
                    "measured_metadata": rec["measured"],
                    "edge_metadata": conv["edge_metadata"],
                })
            else:
                cases.append({"source": "analytic_primitive", "target": target, "ok": False,
                              "error": conv.get("error"), "plan": conv.get("plan"), "wall_sec": wall})
        except Exception as exc:
            cases.append({"source": "analytic_primitive", "target": target, "ok": False,
                          "error": f"{type(exc).__name__}: {exc}", "wall_sec": time.perf_counter() - t0})
        log(f"  [E5-case] sphere -> {target}: ok={cases[-1].get('ok')} steps={cases[-1].get('steps')} "
            f"err={cases[-1].get('error_vs_original', cases[-1].get('error'))}")
    # surface -> implicit and mesh conversions
    patch_obj = rp.BezierPatchAdapter.fit("sphere", sp, max_patches=8, degree=2, tess_seg=2)
    cap_plans = []
    for source_obj, cap, budget in [(sph, "signed_distance_eval", 0.05),
                                    (patch_obj, "field_eval", 0.1),
                                    (patch_obj, "ray_intersection", 0.05),
                                    (sph, "surface_query", 0.15)]:
        plan = graph.plan_for_capability(source_obj, cap, max_error=budget, max_cost=None)
        cap_plans.append({"source_family": source_obj.family, "capability": cap, "max_error": budget,
                          "plan": {k: v for k, v in plan.items() if k != "edges"},
                          "edge_names": plan.get("edge_names", [])})
        log(f"  [E5-cap] {source_obj.family} needs {cap}: feasible={plan.get('feasible')} steps={plan.get('steps')}")
    # actual surface -> implicit conversion
    patch_conversion = None
    try:
        pc = graph.convert(patch_obj, "compact_rbf", "patch_to_rbf", {"n_centers": 32, "support": 0.8},
                           bounds=(BOUNDS[0], BOUNDS[1]), max_error=0.2)
        if pc.get("ok"):
            patch_conversion = {
                "ok": True, "steps": pc["plan"]["steps"], "wall_sec": pc["runtime_sec"],
                "error": pc["records"][-1]["error_vs_original"],
                "target_bytes": pc["records"][-1]["target_bytes"],
                "target_zlib_bytes": pc["records"][-1]["target_zlib_bytes"],
                "exact": pc["records"][-1]["exact"],
            }
        else:
            patch_conversion = {"ok": False, "error": pc.get("error")}
    except Exception as exc:
        patch_conversion = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    # compiler cross-representation strategy on common objects
    opt_rows = []
    for name in dataset["shape_names"]:
        sp = dataset["shapes"][name]
        obj = copy.deepcopy(common[name]["object"])
        c0 = _compile_and_validate(compiler, obj, sp, "unified_graph", target="specialized",
                                   topology=False, boundary_samples=3, validate=False)
        c1 = _compile_and_validate(compiler, obj, sp, "cross_representation", target="specialized",
                                   topology=False, boundary_samples=3, validate=False)
        r0 = c0["result"]; r1 = c1["result"]
        opt_rows.append({
            "shape": name, "baseline_ok": r0.ok, "cross_ok": r1.ok,
            "baseline_raw_bytes": r0.container_summary.get("raw_bytes"),
            "baseline_zlib_bytes": r0.container_summary.get("zlib_bytes"),
            "cross_raw_bytes": r1.container_summary.get("raw_bytes"),
            "cross_zlib_bytes": r1.container_summary.get("zlib_bytes"),
            "bytes_saved_zlib": (r0.container_summary.get("zlib_bytes") or 0) - (r1.container_summary.get("zlib_bytes") or 0),
            "baseline_families": [getattr(r.representation, "family", "") for r in r0.object.regions] if r0.ok else [],
            "cross_families": [getattr(r.representation, "family", "") for r in r1.object.regions] if r1.ok else [],
            "baseline_test": compact_geometry(cp.evaluate_geometry_metrics(r0.object, sp, topology=False)) if r0.ok else None,
            "cross_test": compact_geometry(cp.evaluate_geometry_metrics(r1.object, sp, topology=False)) if r1.ok else None,
            "baseline_compile_sec": c0["wall_sec"], "cross_compile_sec": c1["wall_sec"],
            "diagnostics": r1.diagnostics,
        })
    ok_cases = [c for c in cases if c.get("ok")]
    summary = {
        "graph_nodes": len(graph_summary["nodes"]), "graph_edges": graph_summary["edge_count"],
        "exact_edges": sum(1 for e in graph_summary["edges"] if e["exact"]),
        "conversion_cases_attempted": len(cases), "conversion_cases_ok": len(ok_cases),
        "mean_wall_sec_per_case": float(np.mean([c["wall_sec"] for c in ok_cases])) if ok_cases else None,
        "direct_capability_matches": sum(1 for p in cap_plans if p["plan"].get("interoperability") == "direct_capability_match"),
        "conversion_required_capability_plans": sum(1 for p in cap_plans if p["plan"].get("interoperability") == "conversion_required"),
        "cross_rep_opt_total_bytes_saved_zlib": int(sum(r["bytes_saved_zlib"] for r in opt_rows)),
        "cross_rep_opt_shapes_changed": sum(1 for r in opt_rows if r["bytes_saved_zlib"] > 0),
        "cross_rep_opt_mean_compile_sec": float(np.mean([r["cross_compile_sec"] for r in opt_rows])),
        "note": "Conversion graph never forces unnecessary conversions: direct capability matches return a zero-step plan; approximate conversions are measured and stamped with topology/validation requirements.",
    }
    return {"id": "E5", "title": "Cross-representation conversion graph and compilation optimization",
            "protocol": "Directed conversion graph with declared assumptions/exactness/error/complexity/memory/topology-risk/validation; real conversions executed on analytic sphere -> 11 target families plus surface-patch -> implicit and capability planning; compiler cross-representation pass tested against unified graph baseline on the same 14 decomposed shapes.",
            "graph": graph_summary, "conversion_cases": cases,
            "capability_planning": cap_plans, "surface_to_implicit_conversion": patch_conversion,
            "cross_representation_optimization": opt_rows, "summary": summary}


def calibrate_planner(dataset, args, log):
    log("[calib] measuring actual per-strategy GPU shader costs for planner calibration")
    sp = dataset["shapes"]["sphere"]
    # representative models/strategies
    calib_defs = [
        ("analytic_ray", lambda: AnalyticPrimitive("sphere", {"center": [0, 0, 0], "radius": 0.46}, "sphere"), "analytic_ray"),
        ("field_march", lambda: LocalTaylorField.fit(sp["_fn"], "calib_local", (BOUNDS[0], BOUNDS[1]), cells=(2, 2, 2), degree=3), "field_march_conservative"),
        ("structural_field_march", lambda: __import__("conversion_graph").primitive_to_structural(AnalyticPrimitive("sphere", {"center": [0, 0, 0], "radius": 0.46}, "sphere")), "structural_field_march"),
        ("patch_ray_triangle", lambda: BezierPatchAdapter.fit("sphere", sp, max_patches=8, degree=2, tess_seg=2), "patch_ray_triangle"),
        ("field_implicit_poly", lambda: cp.fit_representation_from_split(sp, "sphere", "polynomial_implicit", {"degree": 4}), "field_march_conservative"),
    ]
    rows = []; measured = {}
    for label, factory, strategy in calib_defs:
        try:
            rep = factory()
            obj = cp.single_region_object("calib_" + label, rep)
            g = gpu.measure_unified_strategy_variant(obj, {"r0": strategy}, tag=f"calib_{label}",
                                                     width=args.width, height=args.height, iters=args.iters,
                                                     warmup=args.warmup, include_radv=True)
            rows.append({"label": label, "strategy": strategy, "gpu": g})
            if g.get("ok") and g.get("gpu_ms_median"):
                measured[label] = float(g["gpu_ms_median"])
            log(f"  [calib] {label}: ok={g.get('ok')} ms={g.get('gpu_ms_median')} spv={g.get('spv_bytes')}")
        except Exception as exc:
            rows.append({"label": label, "strategy": strategy, "error": f"{type(exc).__name__}: {exc}"})
            log(f"  [calib] {label}: ERROR {exc}")
    base = measured.get("analytic_ray") or (min(measured.values()) if measured else 1.0)
    calibrated = dict(DEFAULT_COST_TABLE)
    def rel(label, default=None):
        if label in measured and base > 0:
            return max(0.25, float(measured[label]) / float(base))
        return default
    if rel("analytic_ray") is not None:
        calibrated["analytic_ray"] = rel("analytic_ray")
    if rel("field_march") is not None:
        calibrated["field_march_conservative"] = rel("field_march")
        calibrated["field_march"] = max(0.25, rel("field_march") * 0.8)
    if rel("structural_field_march") is not None:
        calibrated["structural_field_march"] = rel("structural_field_march")
    if rel("patch_ray_triangle") is not None:
        calibrated["patch_ray_triangle"] = rel("patch_ray_triangle")
    return {"rows": rows, "measured_ms": measured, "cost_table": calibrated,
            "normalization_base_ms_analytic": base}


def exp6_strategy_selection(dataset, compiler, planner, args, common, hybrid_objs, calib, log):
    log("[E6] automatic execution strategy selection vs fixed strategies")
    rows = []
    objects = {
        "hybrid_partition_sphere": hybrid_objs["partition"]["object"],
        "hybrid_surface_sphere": hybrid_objs["surface"]["object"],
        "auto_mixed_smooth_sharp": common["mixed_smooth_sharp"]["object"],
        "auto_rabbit": common["rabbit"]["object"],
        "auto_aircraft": common["aircraft_assembly"]["object"],
    }
    for key, obj0 in objects.items():
        obj = copy.deepcopy(obj0)
        auto_plan = planner.plan_object(obj)
        auto_strat = {rid: v["chosen"]["strategy"] for rid, v in auto_plan["regions"].items()}
        fixed_plan = planner.plan_object(obj, fixed_strategy="field_march")
        fixed_strat = {rid: v["chosen"]["strategy"] for rid, v in fixed_plan["regions"].items()}
        g_auto = gpu.measure_unified_strategy_variant(obj, auto_strat, tag=f"e6_auto_{key}",
                                                      width=args.width, height=args.height, iters=args.iters,
                                                      warmup=args.warmup, include_radv=True)
        if fixed_strat == auto_strat:
            g_fixed = dict(g_auto); g_fixed["same_assignment"] = True
        else:
            g_fixed = gpu.measure_unified_strategy_variant(obj, fixed_strat, tag=f"e6_fixed_{key}",
                                                           width=args.width, height=args.height, iters=args.iters,
                                                           warmup=args.warmup, include_radv=False)
        row = {
            "object": key, "regions": len(obj.regions),
            "auto": {"strategies": auto_strat, "estimated_cost": auto_plan["total_estimated_cost"],
                     "regional_candidates": {rid: [{"strategy": c["strategy"], "estimated_cost": c["estimated_cost"],
                                                    "guarantee": c["guarantee"]} for c in v["candidates"]]
                                             for rid, v in auto_plan["regions"].items()},
                     "gpu": g_auto},
            "fixed_field_march": {"strategies": fixed_strat,
                                  "estimated_cost": fixed_plan["total_estimated_cost"],
                                  "same_assignment": fixed_strat == auto_strat, "gpu": g_fixed},
        }
        if g_auto.get("ok") and g_fixed.get("ok") and not g_fixed.get("same_assignment"):
            row["gpu_ms_saved_by_auto"] = float((g_fixed.get("gpu_ms_median") or 0.0) - (g_auto.get("gpu_ms_median") or 0.0))
            row["speedup_auto_vs_fixed"] = float((g_fixed.get("gpu_ms_median") or 0.0) / g_auto["gpu_ms_median"]) if g_auto.get("gpu_ms_median") else None
        rows.append(row)
        log(f"  [E6] {key}: auto_ms={g_auto.get('gpu_ms_median')} fixed_ms={g_fixed.get('gpu_ms_median')} same={row['fixed_field_march']['same_assignment']}")
    diffs = [r for r in rows if not r["fixed_field_march"]["same_assignment"] and r["auto"]["gpu"].get("ok") and r["fixed_field_march"]["gpu"].get("ok")]
    summary = {
        "objects": len(rows), "calibrated_cost_table": calib["cost_table"],
        "objects_with_changed_assignment": len(diffs),
        "mean_auto_ms_changed": float(np.mean([r["auto"]["gpu"]["gpu_ms_median"] for r in diffs])) if diffs else None,
        "mean_fixed_ms_changed": float(np.mean([r["fixed_field_march"]["gpu"]["gpu_ms_median"] for r in diffs])) if diffs else None,
        "mean_speedup_auto_vs_fixed": float(np.mean([r["speedup_auto_vs_fixed"] for r in diffs if r.get("speedup_auto_vs_fixed")])) if diffs else None,
        "note": "Planner uses measured calibrated relative GPU costs plus mathematical capability/guarantee filtering; fixed field_march is infeasible for surface-only patches (kept on ray-triangle) and falls back to best capability-valid candidate when a forced strategy is unsupported.",
    }
    return {"id": "E6", "title": "Automatic execution strategy selection",
            "protocol": "Execution planner chooses per-region strategy from capability-valid candidates using geometry/bounds/complexity/cost model calibrated by actual Vulkan single-kernel timings; compared with fixed all-field-march strategy on the same objects under identical 96x72 rendering protocol.",
            "rows": rows, "summary": summary}


def _cpu_gpu_consistency(obj, gpu_values, width, height, max_rays=32):
    vals = np.asarray(gpu_values, dtype=np.float64)
    flat = vals.ravel()
    hits = np.where(flat > 0)[0]
    misses = np.where(flat <= 0)[0]
    nh = min(max_rays // 2, 16) if len(hits) else 0
    nm = min(max_rays // 2, 16) if len(misses) else 0
    idx_h = hits[np.linspace(0, len(hits) - 1, nh).astype(int)] if nh else np.array([], dtype=np.int64)
    idx_m = misses[np.linspace(0, len(misses) - 1, nm).astype(int)] if nm else np.array([], dtype=np.int64)
    idx = np.concatenate([idx_h, idx_m]).astype(np.int64)
    if len(idx) == 0:
        return {"sampled_rays": 0}
    ro, rd = gpu.camera_rays(width, height)
    cpu_vals = np.full(len(idx), -1.0, dtype=np.float64)
    for k, i in enumerate(idx):
        res = obj.ray_intersect(ro[i], rd[i], t_min=1e-4, t_max=4.0)
        if res.hit[0]:
            cpu_vals[k] = res.t[0]
    g = flat[idx]
    gh = g > 0; ch = cpu_vals > 0
    union = int(np.sum(gh | ch)); inter = int(np.sum(gh & ch))
    both = gh & ch
    diff = np.abs(g[both] - cpu_vals[both]) if np.any(both) else np.array([])
    return {
        "sampled_rays": int(len(idx)),
        "sampled_gpu_hits": int(np.sum(gh)), "sampled_cpu_hits": int(np.sum(ch)),
        "hit_mask_agreement": float(np.mean(gh == ch)),
        "hit_mask_iou": float(inter / union) if union else 1.0,
        "common_hits": int(np.sum(both)),
        "depth_max_abs_diff": float(np.max(diff)) if len(diff) else 0.0,
        "depth_mean_abs_diff": float(np.mean(diff)) if len(diff) else 0.0,
    }


def exp7_8_gpu(dataset, compiler, planner, args, common, hybrid_objs, log):
    log("[E7/E8] unified GPU dispatch vs specialized GPU pipelines")
    objs = {
        "hybrid_partition_sphere": hybrid_objs["partition"]["object"],
        "hybrid_surface_sphere": hybrid_objs["surface"]["object"],
        "auto_mixed_smooth_sharp": common["mixed_smooth_sharp"]["object"],
        "auto_aircraft": common["aircraft_assembly"]["object"],
    }
    rows = []; unified_rows = []; specialized_rows = []
    for key, obj0 in objs.items():
        obj = copy.deepcopy(obj0)
        plan = planner.plan_object(obj)
        strategies = {rid: v["chosen"]["strategy"] for rid, v in plan["regions"].items()}
        t0 = time.perf_counter()
        meas = gpu.measure_unified_vs_specialized(obj, strategies, width=args.width, height=args.height,
                                                  iters=args.iters, warmup=args.warmup, include_radv=True)
        wall = time.perf_counter() - t0
        cpu_consistency = None
        if meas.get("ok"):
            cpu_consistency = _cpu_gpu_consistency(obj, meas["unified_values"], args.width, args.height, max_rays=32)
            meas.pop("unified_values", None); meas.pop("specialized_combined_values", None)
        row = {"object": key, "measure_wall_sec": wall, "measurement": meas,
               "cpu_gpu_consistency": cpu_consistency,
               "payload_bytes": sum(len(r.representation.serialize_payload()) for r in obj.regions),
               "gpu_data_floats": None}
        if meas.get("ok"):
            # add data bytes for unified and specialized
            ub = gpu.build_shader_source(obj, strategies, None)
            row["gpu_data_floats"] = len(ub["data"])
            row["gpu_data_bytes"] = len(ub["data"]) * 4
            row["unified_source_bytes"] = meas["unified"].get("source_bytes")
            row["unified_spv_bytes"] = meas["unified"].get("spv_bytes")
            row["unified_instructions"] = meas["unified"].get("spirv_stats", {}).get("instructions")
            row["unified_branch_ops"] = meas["unified"].get("spirv_stats", {}).get("branch_ops")
            row["unified_loops"] = meas["unified"].get("spirv_stats", {}).get("loops")
            row["unified_radv"] = meas["unified"].get("radv")
            row["specialized_total_gpu_ms"] = meas["specialized_total_gpu_ms"]
            row["unified_gpu_ms"] = meas["unified_gpu_ms"]
            row["speedup_specialized_vs_unified"] = meas["speedup_specialized_vs_unified"]
            row["unified_faster"] = bool(meas["unified_gpu_ms"] < meas["specialized_total_gpu_ms"])
            unified_rows.append({
                "object": key, "strategies": strategies,
                "gpu_ms_median": meas["unified_gpu_ms"],
                "source_bytes": meas["unified"].get("source_bytes"),
                "spv_bytes": meas["unified"].get("spv_bytes"),
                "spirv_stats": meas["unified"].get("spirv_stats"),
                "radv": meas["unified"].get("radv"),
                "compile_ms": meas["unified"].get("compile_ms"),
                "dispatch_count": 1,
                "gpu_data_bytes": row["gpu_data_bytes"],
                "hit_mask_vs_specialized_iou": (meas.get("agreement_unified_vs_specialized") or {}).get("hit_mask_iou"),
                "cpu_gpu_consistency": cpu_consistency,
                "divergence_proxy": meas.get("divergence_proxy"),
            })
            specialized_rows.append({
                "object": key, "dispatch_count": meas["dispatch_count_specialized"],
                "strategies": sorted({g["strategy"] for g in meas["specialized_groups"]}),
                "groups": meas["specialized_groups"],
                "total_gpu_ms": meas["specialized_total_gpu_ms"],
                "total_compile_ms": meas["specialized_total_compile_ms"],
                "total_spv_bytes": meas["specialized_total_spv_bytes"],
                "total_source_bytes": meas["specialized_total_source_bytes"],
                "estimated_dispatch_overhead_ms": meas.get("estimated_process_dispatch_overhead_ms"),
                "dispatch_probe_wall_ms": {"unified": meas.get("dispatch_probe_unified_wall_ms"),
                                           "specialized": meas.get("dispatch_probe_specialized_wall_ms")},
                "agreement_unified_vs_specialized": meas.get("agreement_unified_vs_specialized"),
                "gpu_data_bytes_specialized_union_estimate": row["gpu_data_bytes"],
            })
            log(f"  [E7/8] {key}: unified={meas['unified_gpu_ms']:.4f}ms "
                f"specialized_sum={meas['specialized_total_gpu_ms']:.4f}ms "
                f"groups={meas['dispatch_count_specialized']} iou={row['unified_rows'] if False else (meas.get('agreement_unified_vs_specialized') or {}).get('hit_mask_iou')} "
                f"cpu_consistency={cpu_consistency}")
        else:
            log(f"  [E7/8] {key}: FAILED stage={meas.get('stage')} error={meas.get('error')}")
        rows.append(row)
    valid = [r for r in rows if r["measurement"].get("ok")]
    e7 = {"id": "E7", "title": "Unified GPU dispatch shader (single multi-strategy kernel)",
          "protocol": "Actual Vulkan/SPIR-V unified shader containing all region strategy branches/field/triangle kernels compiled and timed at 96x72 with 3 iterations; RADV shader stats, code size, hit/depth agreement vs specialized and CPU sampled rays and divergence proxy recorded.",
          "rows": unified_rows,
          "summary": {
              "objects": len(unified_rows),
              "mean_unified_gpu_ms": float(np.mean([r["gpu_ms_median"] for r in unified_rows])) if unified_rows else None,
              "mean_unified_spv_bytes": float(np.mean([r["spv_bytes"] for r in unified_rows])) if unified_rows else None,
              "mean_unified_instructions": float(np.mean([r["spirv_stats"].get("instructions", 0) for r in unified_rows])) if unified_rows else None,
              "unified_faster_count": sum(1 for r in valid if r["unified_faster"]),
          }}
    e8 = {"id": "E8", "title": "Specialized GPU pipelines (per-strategy kernel groups)",
          "protocol": "Same regions compiled as separate specialized shaders grouped by execution strategy, executed as separate Vulkan dispatches and combined by nearest depth; actual GPU kernel time summed and dispatch overhead estimated from measured multi-invocation wall times; compared with unified dispatch and CPU sampled rays.",
          "rows": specialized_rows,
          "summary": {
              "objects": len(specialized_rows),
              "mean_specialized_total_gpu_ms": float(np.mean([r["total_gpu_ms"] for r in specialized_rows])) if specialized_rows else None,
              "mean_dispatch_count": float(np.mean([r["dispatch_count"] for r in specialized_rows])) if specialized_rows else None,
              "mean_total_spv_bytes": float(np.mean([r["total_spv_bytes"] for r in specialized_rows])) if specialized_rows else None,
              "specialized_faster_count": sum(1 for r in valid if not r["unified_faster"]),
          }}
    detailed = {"rows": rows}
    return e7, e8, detailed


def exp9_lod(dataset, compiler, planner, args, log):
    log("[E9] representation-specific LOD")
    shapes = ["sphere", "aircraft_assembly", "rabbit", "mixed_smooth_sharp"]
    rows = []; transitions = []; gpu_rows = []
    ladders = {
        "usir_sdf": [("grid8", "usir_sdf", {"kind": "grid", "dim": 8}),
                     ("grid12", "usir_sdf", {"kind": "grid", "dim": 12}),
                     ("grid16", "usir_sdf", {"kind": "grid", "dim": 16})],
        "local_hermite": [("d1_q2", "local_hermite", {"depth": 1, "degree": 2}),
                          ("d2_q2", "local_hermite", {"depth": 2, "degree": 2}),
                          ("d3_q2", "local_hermite", {"depth": 3, "degree": 2})],
        "local_taylor_field": [("cells1_c2", "local_taylor_field", {"cells": (1, 1, 1), "degree": 2}),
                               ("cells2_c2", "local_taylor_field", {"cells": (2, 1, 2), "degree": 2}),
                               ("cells3_c2", "local_taylor_field", {"cells": (3, 2, 3), "degree": 2})],
        "bezier_patch": [("p4_q2", "bezier_patch", {"max_patches": 4, "degree": 2, "tess_seg": 2}),
                         ("p8_q2", "bezier_patch", {"max_patches": 8, "degree": 2, "tess_seg": 2}),
                         ("p16_q2", "bezier_patch", {"max_patches": 16, "degree": 2, "tess_seg": 2})],
        "nurbs_patch": [("p4_q2", "nurbs_patch", {"max_patches": 4, "degree": 2, "tess_seg": 2}),
                        ("p8_q2", "nurbs_patch", {"max_patches": 8, "degree": 2, "tess_seg": 2}),
                        ("p12_q2", "nurbs_patch", {"max_patches": 12, "degree": 2, "tess_seg": 2})],
        "structural_program": [("prims1", "structural_program", {"max_primitives": 1, "segment_k": 1}),
                               ("prims2", "structural_program", {"max_primitives": 2, "segment_k": 2}),
                               ("prims4", "structural_program", {"max_primitives": 4, "segment_k": 4})],
        "sparse_volumetric": [("d2", "sparse_volumetric", {"max_depth": 2}),
                              ("d3", "sparse_volumetric", {"max_depth": 3})],
    }
    gpu_families_shapes = {("usir_sdf", sh) for sh in shapes} | {
        ("local_hermite", "sphere"), ("local_hermite", "rabbit"),
        ("local_taylor_field", "sphere"), ("local_taylor_field", "rabbit"),
        ("bezier_patch", "sphere"), ("bezier_patch", "rabbit"),
        ("structural_program", "sphere"),
    }
    for fam, ladder in ladders.items():
        for sh in shapes:
            sp = dataset["shapes"][sh]
            cached_masks = {}
            prev = None
            for li, (tag, fit_fam, cfg) in enumerate(ladder):
                t0 = time.perf_counter()
                try:
                    rep = cp.fit_representation_from_split(sp, sh, fit_fam, cfg)
                    fit_sec = time.perf_counter() - t0
                    obj = cp.single_region_object(sh + "_lod_" + tag, rep)
                    # attach planner strategy via calibrated planner
                    plan = planner.plan_object(obj)
                    strategies = {rid: v["chosen"]["strategy"] for rid, v in plan["regions"].items()}
                    topo_flag = bool(sh in ("sphere", "rabbit") and fit_fam not in ("bezier_patch", "nurbs_patch", "sparse_volumetric"))
                    comp = _compile_and_validate(compiler, obj, sp, "lod_level", target="specialized",
                                                 passes=["validate_semantics"], topology=topo_flag,
                                                 boundary_samples=1, validate=True)
                    res = comp["result"]
                    met = compact_geometry(res.validation) if res.ok else compact_geometry(cp.evaluate_geometry_metrics(obj, sp, topology=False))
                    cpu_us = measure_cpu_us(obj, sp)
                    payload = rep.serialize()
                    # GPU measurement on subset
                    gpu_rec = None; mask = None
                    sil_iou = None
                    mask = None
                    if (fam, sh) in gpu_families_shapes:
                        if fam == "usir_sdf":
                            g = gpu.measure_usir_gpu(rep, sp["test"]["P"][:96], width=args.width, height=args.height,
                                                     iters=args.iters, warmup=args.warmup, include_radv=(li == 1),
                                                     return_values=True)
                            if g.get("ok") and g.get("march", {}).get("ok"):
                                gpu_rec = {"eval_ns_per_item": (g.get("eval") or {}).get("gpu_ns_per_item"),
                                           "eval_gpu_ms": (g.get("eval") or {}).get("gpu_ms_median"),
                                           "march_gpu_ms": g["march"].get("gpu_ms_median"),
                                           "hit_fraction": g["march"].get("hit_fraction"),
                                           "compile_ms": g.get("compile_ms"),
                                           "spv_bytes": g.get("spv_bytes"),
                                           "cpu_gpu_max_abs_diff": (g.get("eval") or {}).get("cpu_gpu_max_abs_diff"),
                                           "radv": g.get("radv"),
                                           "target": "usir_gpu_backend"}
                                if "values" in g:
                                    mask = np.asarray(g["values"]) >= 0
                        else:
                            g = gpu.measure_unified_strategy_variant(obj, strategies, tag=f"e9_{fam}_{sh}_{tag}",
                                                                     width=args.width, height=args.height,
                                                                     iters=args.iters, warmup=args.warmup,
                                                                     include_radv=(li == 1), return_values=True)
                            if g.get("ok"):
                                gpu_rec = {"gpu_ms_median": g.get("gpu_ms_median"), "spv_bytes": g.get("spv_bytes"),
                                           "source_bytes": g.get("source_bytes"),
                                           "instructions": g.get("spirv_stats", {}).get("instructions"),
                                           "radv": g.get("radv"), "compile_ms": g.get("compile_ms"),
                                           "target": "unified_single_region_shader", "strategies": strategies}
                                if "values" in g:
                                    mask = np.asarray(g["values"]) >= 0
                    if mask is not None and cached_masks.get("prev") is not None:
                        mprev = cached_masks["prev"]; union = np.sum(mprev | mask)
                        sil_iou = float(np.sum(mprev & mask) / union) if union else 1.0
                    if mask is not None:
                        cached_masks["prev"] = mask
                        if gpu_rec is not None:
                            gpu_rec["silhouette_iou_prev"] = sil_iou
                    row = {
                        "family": fam, "shape": sh, "level": li, "tag": tag, "config": cfg,
                        "fit_sec": fit_sec, "compile_sec": comp["wall_sec"], "compile_ok": res.ok,
                        "surface_only": rep.contract.geometry_domain == "surface",
                        "test": met,
                        "container_raw_bytes": res.container_summary.get("raw_bytes") if res.ok else None,
                        "container_zlib_bytes": res.container_summary.get("zlib_bytes") if res.ok else None,
                        "payload_raw_bytes": payload["raw_bytes"], "payload_zlib_bytes": payload["zlib_bytes"],
                        "parameter_count": payload["parameter_count"],
                        "cpu_eval_us_per_point": cpu_us,
                        "gpu": gpu_rec,
                        "silhouette_iou_prev": sil_iou,
                        "flags": res.flags,
                    }
                    if gpu_rec and fam != "usir_sdf" and "gpu_ms_median" in gpu_rec:
                        # capture mask by measuring again? measure_unified_strategy_variant doesn't return values; use silhouette from separate quick call if needed
                        pass
                    rows.append(row)
                    if prev is not None:
                        tr = {
                            "family": fam, "shape": sh, "from_level": li - 1, "to_level": li,
                            "rms_delta": (met["surface_rms"] - prev["test"]["surface_rms"]) if met.get("surface_rms") is not None and prev["test"].get("surface_rms") is not None else None,
                            "zlib_bytes_delta": (row["container_zlib_bytes"] - prev["container_zlib_bytes"]) if row["container_zlib_bytes"] is not None and prev["container_zlib_bytes"] is not None else None,
                            "rms_improves": bool(met["surface_rms"] <= prev["test"]["surface_rms"] + 1e-9) if met.get("surface_rms") is not None and prev["test"].get("surface_rms") is not None else None,
                            "storage_increases": bool(row["container_zlib_bytes"] >= prev["container_zlib_bytes"] - 1e-9) if row["container_zlib_bytes"] is not None and prev["container_zlib_bytes"] is not None else None,
                            "topology_exact_prev": prev["test"].get("topology_exact"),
                            "topology_exact": met.get("topology_exact"),
                            "topology_changed": bool(met.get("topology_exact") != prev["test"].get("topology_exact")) if (met.get("topology_exact") is not None and prev["test"].get("topology_exact") is not None) else None,
                            "gpu_ms_prev": prev["gpu"].get("march_gpu_ms", prev["gpu"].get("gpu_ms_median")) if prev["gpu"] else None,
                            "gpu_ms": gpu_rec.get("march_gpu_ms", gpu_rec.get("gpu_ms_median")) if gpu_rec else None,
                            "silhouette_iou_prev": sil_iou,
                        }
                        transitions.append(tr)
                    if gpu_rec:
                        gpu_rows.append({"family": fam, "shape": sh, "level": li, "tag": tag, **gpu_rec,
                                         "silhouette_iou_prev": sil_iou})
                    prev = row
                    log(f"  [E9] {fam}/{sh}/{tag}: rms={met['surface_rms']} z={row['container_zlib_bytes']} gpu={gpu_rec}")
                except Exception as exc:
                    rows.append({"family": fam, "shape": sh, "level": li, "tag": tag, "error": f"{type(exc).__name__}: {exc}"})
                    log(f"  [E9] {fam}/{sh}/{tag}: ERROR {exc}")
    summ = {}
    for fam in ladders:
        fr = [r for r in rows if r["family"] == fam and "error" not in r]
        ft = [t for t in transitions if t["family"] == fam]
        if not fr:
            continue
        summ[fam] = {
            "levels": len(ladders[fam]), "rows": len(fr),
            "levels_with_rms": {str(r["level"]): float(np.mean([x["test"]["surface_rms"] for x in fr if x["level"] == r["level"] and x["test"].get("surface_rms") is not None])) for r in fr if r["test"].get("surface_rms") is not None},
            "mean_rms_improves_rate": float(np.mean([1.0 if t["rms_improves"] else 0.0 for t in ft if t["rms_improves"] is not None])) if any(t["rms_improves"] is not None for t in ft) else None,
            "mean_storage_increases_rate": float(np.mean([1.0 if t["storage_increases"] else 0.0 for t in ft if t["storage_increases"] is not None])) if any(t["storage_increases"] is not None for t in ft) else None,
            "topology_checks": int(sum(1 for t in ft if t["topology_changed"] is not None)),
            "topology_changes": int(sum(1 for t in ft if t["topology_changed"] is True)),
            "gpu_levels_measured": len({(g["shape"], g["level"]) for g in gpu_rows if g["family"] == fam}),
            "mean_gpu_ms": float(np.mean([g.get("march_gpu_ms", g.get("gpu_ms_median")) for g in gpu_rows if g["family"] == fam and (g.get("march_gpu_ms") or g.get("gpu_ms_median"))])) if any(g["family"] == fam for g in gpu_rows) else None,
            "mean_silhouette_iou_prev": float(np.mean([g["silhouette_iou_prev"] for g in gpu_rows if g["family"] == fam and g.get("silhouette_iou_prev") is not None])) if any(g.get("silhouette_iou_prev") is not None for g in gpu_rows if g["family"] == fam) else None,
        }
    return {"id": "E9", "title": "Representation-specific LOD ladders and transitions",
            "protocol": "Family-specific complexity ladders (grid resolution, Hermite depth, local Taylor cell count, Bezier/NURBS patch count, structural primitive budget, sparse depth) fitted and compiled on four representative shapes; storage, error, compile, CPU and actual GPU timing measured; topology checked where field-capable; transitions are measured not assumed monotone.",
            "rows": rows, "transitions": transitions, "gpu_rows": gpu_rows, "summary": summ}


def exp10_combined(dataset, compiler, planner, args, common, hybrid_objs, log):
    log("[E10] combined universal geometric system")
    rows = []; gpu_rows = []
    for name in dataset["shape_names"]:
        sp = dataset["shapes"][name]
        base_obj = copy.deepcopy(common[name]["object"])
        rc = _ref_curvature(sp)
        # fp32 compile
        c32 = _compile_and_validate(compiler, base_obj, sp, "combined_universal_system", target="unified",
                                    precision="fp32", topology=True, boundary_samples=5, ref_curvature=rc)
        # fp16 compile (representation-specific where supported)
        c16 = _compile_and_validate(compiler, copy.deepcopy(base_obj), sp, "combined_universal_system", target="unified",
                                    precision="fp16", topology=True, boundary_samples=5, ref_curvature=rc)
        r32 = c32["result"]; r16 = c16["result"]
        r16_val = None; r16_test = None
        if r16.ok:
            r16_val = cp.evaluate_geometry_metrics(r16.object, sp, part="val", topology=False)
            r16_test = compact_geometry(r16.validation)
            val_ok = r16_val["surface_rms"] is not None and r16_val["surface_rms"] <= TARGET_RMS and r16_val["surface_max"] <= TARGET_MAX
        else:
            val_ok = False
        fp16_changed_regions = sum(1 for r in (r16.object.regions if r16.ok else []) if r.precision != "fp32")
        selected_precision = "fp32"; chosen_res = r32; chosen_wall = c32["wall_sec"]; chosen_val = None; chosen_test = module_test = None
        if (r16.ok and val_ok and fp16_changed_regions > 0
                and r16.container_summary.get("zlib_bytes", 1e12) < r32.container_summary.get("zlib_bytes", 1e12)):
            selected_precision = "fp16"; chosen_res = r16; chosen_wall = c16["wall_sec"]
            chosen_val = r16_val; chosen_test = r16_test
        else:
            chosen_val = cp.evaluate_geometry_metrics(r32.object, sp, part="val", topology=False) if r32.ok else None
            chosen_test = compact_geometry(r32.validation) if r32.ok else None
        # serialization roundtrip determinism for combined asset on representative shapes
        det = None
        if r32.ok and name in ("sphere", "mixed_smooth_sharp", "rabbit"):
            raw1 = chosen_res.container
            meta_ser = dict(chosen_res.object.metadata)
            ser_plan = chosen_res.serialization_plan if chosen_res.serialization_plan is not None else chosen_res.plan
            ser_meta = chosen_res.serialization_metadata if chosen_res.serialization_metadata is not None else meta_ser
            raw_a = ugformat.serialize_object(chosen_res.object, execution_plan=ser_plan,
                                              validation=chosen_res.validation, metadata=ser_meta)
            raw_b = ugformat.serialize_object(chosen_res.object, execution_plan=ser_plan,
                                              validation=chosen_res.validation, metadata=ser_meta)
            try:
                view = ugformat.parse_container(raw1)
                reobj = view.load_object()
                Pprobe = sp["test"]["P"][:16]
                try:
                    v_orig = chosen_res.object.evaluate_implicit(Pprobe, require_complete=False).values
                    v_new = reobj.evaluate_implicit(Pprobe, require_complete=False).values
                    maxdiff = float(np.max(np.abs(v_orig - v_new)))
                except Exception:
                    maxdiff = None
                det = {"deterministic_serializer_repeat_equal": bool(raw_a == raw_b),
                       "deterministic_serializer_matches_compiler": bool(raw_a == raw1),
                       "partial_header_bytes": view.metadata_only_loaded_bytes(),
                       "total_container_bytes": view.total_bytes,
                       "roundtrip_field_max_abs_diff": maxdiff,
                       "container_summary": ugformat.container_summary(raw1)}
            except Exception as exc:
                det = {"error": f"{type(exc).__name__}: {exc}"}
        row = {
            "shape": name, "selected_precision": selected_precision,
            "selection_rule": "validation_target_feasible_min_container_zlib_bytes among fp32/fp16",
            "fp16_validation_feasible": bool(val_ok), "fp16_available": bool(r16.ok),
            "fp16_changed_regions": int(fp16_changed_regions),
            "fp32": {"container_raw_bytes": r32.container_summary.get("raw_bytes"),
                     "container_zlib_bytes": r32.container_summary.get("zlib_bytes"),
                     "compile_sec": c32["wall_sec"], "flags": r32.flags,
                     "stage_times_sec": r32.stage_times_sec},
            "fp16": {"ok": r16.ok, "container_raw_bytes": r16.container_summary.get("raw_bytes") if r16.ok else None,
                     "container_zlib_bytes": r16.container_summary.get("zlib_bytes") if r16.ok else None,
                     "compile_sec": c16["wall_sec"], "validation": compact_geometry(r16_val) if r16_val else None,
                     "test": compact_geometry(r16_test) if r16_test else None, "flags": r16.flags},
            "selected": {
                "raw_bytes": chosen_res.container_summary.get("raw_bytes") if chosen_res.ok else None,
                "zlib_bytes": chosen_res.container_summary.get("zlib_bytes") if chosen_res.ok else None,
                "compile_wall_sec": chosen_wall,
                "stage_times_sec": chosen_res.stage_times_sec if chosen_res.ok else None,
                "validation": compact_geometry(chosen_val) if chosen_val else None,
                "test": chosen_test,
                "boundaries": chosen_res.validation.get("boundaries") if chosen_res.ok else None,
                "passes": chosen_res.passes if chosen_res.ok else None,
                "flags": chosen_res.flags if chosen_res.ok else [],
                "strategies": {rid: v["chosen"]["strategy"] for rid, v in chosen_res.plan.get("regions", {}).items()} if chosen_res.ok else {},
                "regions": len(chosen_res.object.regions) if chosen_res.ok else None,
                "families": [getattr(r.representation, "family", "") for r in chosen_res.object.regions] if chosen_res.ok else [],
                "portfolio_levels_per_region": [len(r.lod) for r in chosen_res.object.regions] if chosen_res.ok else [],
            },
            "determinism_serialization": det,
            "cpu_eval_us_per_point": measure_cpu_us(chosen_res.object if chosen_res.ok else base_obj, sp),
            "selection_counts": common[name]["selection_counts"],
        }
        rows.append(row)
        if name in ("sphere", "aircraft_assembly", "rabbit", "mixed_smooth_sharp") and chosen_res.ok:
            strategies = row["selected"]["strategies"]
            g = gpu.measure_unified_strategy_variant(chosen_res.object, strategies, tag=f"e10_{name}",
                                                     width=args.width, height=args.height, iters=args.iters,
                                                     warmup=args.warmup, include_radv=True)
            g["shape"] = name; g["precision"] = selected_precision
            gpu_rows.append(g)
        log(f"  [E10] {name}: precision={selected_precision} test_rms={chosen_test['surface_rms'] if chosen_test else None} "
            f"z={row['selected']['zlib_bytes']}B compile={chosen_wall:.2f}s "
            f"bnd={row['selected']['boundaries'] and str(row['selected']['boundaries'].get('links_passed'))+'/'+str(row['selected']['boundaries'].get('links_total'))}")
    # explicit representation-specific precision LOD study on families that
    # can actually be lowered to fp16 storage/evaluation
    precision_lod = []
    p_shapes = ["sphere", "aircraft_assembly", "rabbit", "mixed_smooth_sharp"]
    p_families = [("polynomial_implicit", {"degree": 4}),
                  ("rational_implicit", {"p_degree": 4, "q_degree": 1}),
                  ("fourier_spectral", {"max_freq": 2}),
                  ("compact_rbf", {"n_centers": 32, "support": 0.9})]
    for sh in p_shapes:
        sp_p = dataset["shapes"][sh]
        for fam, cfg in p_families:
            base = cp.single_region_object(sh + "_prec", cp.fit_representation_from_split(sp_p, sh, fam, cfg))
            cp32 = _compile_and_validate(compiler, copy.deepcopy(base), sp_p, "precision_lod", target="specialized",
                                         precision="fp32", topology=False, boundary_samples=1, validate=True)
            cp16 = _compile_and_validate(compiler, copy.deepcopy(base), sp_p, "precision_lod", target="specialized",
                                         precision="fp16", topology=False, boundary_samples=1, validate=True)
            r32p = cp32["result"]; r16p = cp16["result"]
            changed = sum(1 for r in (r16p.object.regions if r16p.ok else []) if r.precision == "fp16")
            rec = {"shape": sh, "family": fam, "fp16_changed_regions": changed,
                   "fp32_ok": r32p.ok, "fp16_ok": r16p.ok,
                   "fp32_zlib_bytes": r32p.container_summary.get("zlib_bytes") if r32p.ok else None,
                   "fp16_zlib_bytes": r16p.container_summary.get("zlib_bytes") if r16p.ok else None,
                   "fp32_test": compact_geometry(r32p.validation) if r32p.ok else None,
                   "fp16_test": compact_geometry(r16p.validation) if r16p.ok else None,
                   "fp32_compile_sec": cp32["wall_sec"], "fp16_compile_sec": cp16["wall_sec"],
                   "fp16_validation_feasible": bool(r16p.ok and r16p.validation.get("surface_rms") is not None
                                                    and r16p.validation["surface_rms"] <= TARGET_RMS
                                                    and r16p.validation["surface_max"] <= TARGET_MAX),
                   "bytes_saved_zlib": (r32p.container_summary.get("zlib_bytes", 0) - r16p.container_summary.get("zlib_bytes", 0)) if r32p.ok and r16p.ok else None}
            if r32p.ok and r16p.ok:
                rec["fp16_rms_delta"] = (rec["fp16_test"]["surface_rms"] - rec["fp32_test"]["surface_rms"])
            precision_lod.append(rec)
            log(f"  [E10-prec] {sh}/{fam}: changed={changed} fp32={rec['fp32_zlib_bytes']}B fp16={rec['fp16_zlib_bytes']}B "
                f"rms_delta={rec.get('fp16_rms_delta')} feasible={rec['fp16_validation_feasible']}")
    ok = [r for r in rows if r["selected"]["test"] and r["selected"]["test"].get("surface_rms") is not None]
    summary = {
        "shapes": len(rows), "compiled_ok": sum(1 for r in rows if r["selected"]["raw_bytes"] is not None),
        "precision_lod_cases": len(precision_lod),
        "precision_lod_fp16_changed": sum(1 for r in precision_lod if r["fp16_changed_regions"] > 0),
        "precision_lod_fp16_feasible": sum(1 for r in precision_lod if r["fp16_validation_feasible"]),
        "precision_lod_mean_zlib_saved": float(np.mean([r["bytes_saved_zlib"] for r in precision_lod if r["bytes_saved_zlib"] is not None])) if precision_lod else None,
        "selected_fp16_shapes": sum(1 for r in rows if r["selected_precision"] == "fp16"),
        "test_target_passed": sum(1 for r in ok if r["selected"]["test"]["surface_rms"] <= TARGET_RMS and r["selected"]["test"]["surface_max"] <= TARGET_MAX),
        "mean_test_surface_rms": float(np.mean([r["selected"]["test"]["surface_rms"] for r in ok])) if ok else None,
        "mean_test_surface_max": float(np.mean([r["selected"]["test"]["surface_max"] for r in ok])) if ok else None,
        "mean_test_normal_deg": float(np.mean([r["selected"]["test"]["normal_mean_deg"] for r in ok if r["selected"]["test"].get("normal_mean_deg") is not None])) if ok else None,
        "mean_container_raw_bytes": float(np.mean([r["selected"]["raw_bytes"] for r in rows if r["selected"]["raw_bytes"] is not None])),
        "mean_container_zlib_bytes": float(np.mean([r["selected"]["zlib_bytes"] for r in rows if r["selected"]["zlib_bytes"] is not None])),
        "total_container_zlib_bytes": int(sum(r["selected"]["zlib_bytes"] or 0 for r in rows)),
        "mean_compile_wall_sec": float(np.mean([r["selected"]["compile_wall_sec"] for r in rows if r["selected"]["compile_wall_sec"] is not None])),
        "mean_cpu_eval_us_per_point": float(np.mean([r["cpu_eval_us_per_point"] for r in rows])),
        "boundary_links_total": int(sum((r["selected"]["boundaries"] or {}).get("links_total", 0) for r in rows if r["selected"].get("boundaries"))),
        "boundary_links_passed": int(sum((r["selected"]["boundaries"] or {}).get("links_passed", 0) for r in rows if r["selected"].get("boundaries"))),
        "shapes_with_all_boundaries_passed": sum(1 for r in rows if (r["selected"]["boundaries"] or {}).get("all_links_passed")),
        "determinism_checks": [r["determinism_serialization"] for r in rows if r.get("determinism_serialization")],
        "mean_portfolio_levels_per_region": float(np.mean([float(np.mean(r["selected"]["portfolio_levels_per_region"])) for r in rows if r["selected"]["portfolio_levels_per_region"]])) if any(r["selected"]["portfolio_levels_per_region"] for r in rows) else None,
    }
    return {"id": "E10", "title": "Combined universal geometric system",
            "protocol": "Full pipeline on all 14 shapes: automatic region decomposition + candidate Pareto archive, five-layer IR and compiler passes, calibrated execution planner, representation-specific fp32/fp16 precision selection under validation constraints, actual validation and boundary contracts, deterministic UGC1 serialization and actual GPU execution; hybrid objects from E3 also compiled with this pipeline. A separate precision-LOD study lowers polynomial/rational/spectral/RBF implicit models to fp16 on four representative shapes.",
            "rows": rows, "precision_lod": precision_lod, "gpu_rows": gpu_rows, "summary": summary}


def ablations(compiler, dataset, args, common, hybrid_objs, log):
    log("[ablations] compiler passes, serialization, synthetic optimization and representation-level overhead")
    out: Dict[str, Any] = {}
    # Pass ablation on hybrid_partition_sphere
    obj = copy.deepcopy(hybrid_objs["partition"]["object"])
    sp = dataset["shapes"]["sphere"]
    pass_sequences = {
        "validate_only": ["validate_semantics"],
        "all_passes": ["validate_semantics", "consolidate_shared_storage", "fold_zero_residuals",
                       "fold_identity_conversions", "eliminate_redundant_boundaries", "propagate_error_bounds"],
        "shared_storage": ["validate_semantics", "consolidate_shared_storage"],
        "boundary_elimination": ["validate_semantics", "eliminate_redundant_boundaries"],
        "error_propagation": ["validate_semantics", "propagate_error_bounds"],
    }
    pass_rows = []
    for label, plist in pass_sequences.items():
        c = _compile_and_validate(compiler, copy.deepcopy(obj), sp, "pass_ablation", target="specialized",
                                  passes=plist, topology=False, boundary_samples=3, validate=False)
        r = c["result"]
        pass_rows.append({"sequence": label, "passes": plist, "ok": r.ok,
                          "raw_bytes": r.container_summary.get("raw_bytes"),
                          "zlib_bytes": r.container_summary.get("zlib_bytes"),
                          "compile_sec": c["wall_sec"],
                          "pass_records": r.passes,
                          "semantic_requirements": r.ir.semantic_requirements if r.ok else None,
                          "test_rms": cp.evaluate_geometry_metrics(r.object, sp, topology=False)["surface_rms"] if r.ok else None})
    out["compiler_pass_ablation"] = pass_rows
    # synthetic cross-representation optimization object: duplicate payloads, residual zero, identity conversion, duplicate link
    sph = AnalyticPrimitive("sphere", {"center": [0, 0, 0], "radius": 0.46}, "sphere")
    r1 = SpatialRegion("a", sph, [-DOMAIN_HALF, -DOMAIN_HALF, -DOMAIN_HALF], [0.0, DOMAIN_HALF, 0.0], role="volume",
                       priority=0, metadata={"region_index": 0})
    r2 = SpatialRegion("b", sph, [0.0, -DOMAIN_HALF, -DOMAIN_HALF], [DOMAIN_HALF, DOMAIN_HALF, 0.0], role="volume",
                       priority=0, metadata={"region_index": 1})
    r3 = SpatialRegion("residual_zero", sph, [0.0, -DOMAIN_HALF, 0.0], [DOMAIN_HALF, DOMAIN_HALF, DOMAIN_HALF],
                       role="volume", priority=0, metadata={"region_index": 2, "node_kind": "residual",
                                                            "size": 1.0, "residual_max_abs": 0.0, "base_region": "a"})
    links = [
        {"a": "a", "b": "b", "kind": "volume_volume_partition", "axis": 0},
        {"a": "a", "b": "b", "kind": "volume_volume_partition", "axis": 0},
        {"a": "residual_zero", "b": "b", "kind": "volume_volume_partition", "axis": 2},
        {"a": "b", "b": "residual_zero", "kind": "volume_volume_partition", "axis": 2},
    ]
    syn = UniversalObject("synthetic_opt", [r1, r2, r3], links=links, composition="partition", bounds=BOUNDS)
    c_none = _compile_and_validate(compiler, copy.deepcopy(syn), None, "synthetic", passes=[], validate=False)
    c_opt = _compile_and_validate(compiler, copy.deepcopy(syn), None, "synthetic",
                                  passes=["validate_semantics", "consolidate_shared_storage", "fold_zero_residuals",
                                          "fold_identity_conversions", "eliminate_redundant_boundaries",
                                          "propagate_error_bounds"], validate=False)
    out["synthetic_cross_representation_optimization"] = {
        "baseline": {"regions": len(c_none["result"].object.regions) if c_none["result"].ok else None,
                     "raw_bytes": c_none["result"].container_summary.get("raw_bytes"),
                     "zlib_bytes": c_none["result"].container_summary.get("zlib_bytes")},
        "optimized": {"regions": len(c_opt["result"].object.regions) if c_opt["result"].ok else None,
                      "raw_bytes": c_opt["result"].container_summary.get("raw_bytes"),
                      "zlib_bytes": c_opt["result"].container_summary.get("zlib_bytes"),
                      "passes": c_opt["result"].passes},
        "bytes_saved_raw": (c_none["result"].container_summary.get("raw_bytes", 0) - c_opt["result"].container_summary.get("raw_bytes", 0)) if c_opt["result"].ok else None,
        "bytes_saved_zlib": (c_none["result"].container_summary.get("zlib_bytes", 0) - c_opt["result"].container_summary.get("zlib_bytes", 0)) if c_opt["result"].ok else None,
    }
    # serialization ablation on hybrid partition sphere
    raw = ugformat.serialize_object(obj, execution_plan={"target": "unified"}, validation={"ok": True})
    raw2 = ugformat.serialize_object(obj, execution_plan={"target": "unified"}, validation={"ok": True})
    view = ugformat.parse_container(raw)
    parse_t0 = time.perf_counter(); view_m = ugformat.parse_container(raw); parse_meta_sec = time.perf_counter() - parse_t0
    load_t0 = time.perf_counter(); reloaded = view_m.load_object(); load_full_sec = time.perf_counter() - load_t0
    # unknown optional/mandatory representation tests
    opt_desc = {"region_id": "future_optional_region", "representation_type": "future_nurbs_v2",
                "optional": True, "payload_section": "r000", "payload_bytes": 0, "payload_sha256": "",
                "bbox_min": [-0.1, -0.1, -0.1], "bbox_max": [0.1, 0.1, 0.1], "role": "surface", "priority": 5}
    raw_opt = ugformat.inject_header_region(raw, opt_desc)
    view_opt = ugformat.parse_container(raw_opt)
    obj_opt = None; opt_error = None
    try:
        obj_opt = view_opt.load_object()
    except Exception as exc:
        opt_error = f"{type(exc).__name__}: {exc}"
    mand_desc = dict(opt_desc, region_id="future_mandatory_region", optional=False)
    raw_mand = ugformat.inject_header_region(raw, mand_desc)
    mand_rejected = False; mand_error = None
    try:
        ugformat.parse_container(raw_mand)
    except UnsupportedFeatureError as exc:
        mand_rejected = True; mand_error = str(exc)
    except Exception as exc:
        mand_error = f"{type(exc).__name__}: {exc}"
    # corruption and versioning
    corrupt_rejected = False
    try:
        ugformat.parse_container(raw[:-4] + bytes([raw[-4] ^ 0xFF]) + raw[-3:])
    except MalformedAssetError:
        corrupt_rejected = True
    minor_raw = ugformat.downgrade_minor_version(raw, 1, 9)
    minor_ok = False
    try:
        v9 = ugformat.parse_container(minor_raw); minor_ok = len(v9.warnings) > 0
    except Exception:
        pass
    major_rejected = False
    try:
        ugformat.parse_container(ugformat.downgrade_minor_version(raw, 2, 0))
    except UnsupportedFeatureError:
        major_rejected = True
    out["serialization"] = {
        "deterministic_repeat_equal": bool(raw == raw2),
        "raw_bytes": len(raw), "zlib_bytes": len(zlib.compress(raw, 6)),
        "header_bytes": view.metadata_only_loaded_bytes(), "payload_bytes": len(view.payload_blob),
        "parse_header_sec": parse_meta_sec, "full_load_sec": load_full_sec,
        "partial_fraction_of_bytes": view.metadata_only_loaded_bytes() / max(len(raw), 1),
        "reloaded_regions": len(reloaded.regions),
        "unknown_optional_region_skipped": bool(obj_opt is not None and opt_error is None),
        "unknown_optional_warnings": view_opt.warnings,
        "unknown_mandatory_region_rejected": mand_rejected,
        "unknown_mandatory_error": mand_error,
        "corrupted_crc_rejected": corrupt_rejected,
        "newer_minor_forward_compatible": minor_ok,
        "newer_major_rejected": major_rejected,
        "container_summary": ugformat.container_summary(raw),
    }
    # boundary metrics all common objects + hybrid objects
    common_b = []
    for name in dataset["shape_names"]:
        bv = bd.validate_object_boundaries(common[name]["object"], samples=3)
        common_b.append({"shape": name, "links_total": bv["links_total"], "links_passed": bv["links_passed"]})
    out["boundary_summary"] = {
        "common": common_b,
        "hybrid_partition_sphere": boundary_compact(bd.validate_object_boundaries(hybrid_objs["partition"]["object"], samples=7)),
        "hybrid_surface_sphere": boundary_compact(bd.validate_object_boundaries(hybrid_objs["surface"]["object"], samples=7)),
    }
    return out


def build_recommendations(dataset, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, calib):
    return [
        {"recommendation": "Use the typed capability/contract layer as the mandatory front-end for every mixed-representation object; never expose a generic evaluate() that conflates SDF, implicit zero-set, surface-only and occupancy semantics.",
         "evidence": {"restriction": "E2 isolated single families compiled without mixed graph; E3/E10 reject unsupported capability assignments and keep surface-only patches partial-field", "contract_families": len(rp.contract_catalog())}},
        {"recommendation": "Adopt UGC1-style versioned containers (not .sdfc modifications) for heterogeneous compiled geometry, with deterministic serialization, metadata-only partial loading, unknown-optional tolerance and safe rejection of unsupported mandatory representation types.",
         "evidence": {"serialization_checks": "see ablations.serialization", "format": "UGC1 v1.0; existing .sdfc untouched"}},
        {"recommendation": "Use the conversion graph planner for capability-gap resolution and avoid conversions when direct capability matching exists; require validation for every approximate path (seams, topology risk, field scale).",
         "evidence": {"graph_edges": e5["summary"]["graph_edges"], "conversion_cases_ok": e5["summary"]["conversion_cases_ok"], "direct_matches": e5["summary"]["direct_capability_matches"]}},
        {"recommendation": "Prefer per-region representation selection with validation-constrained Pareto archives over forcing one representation per object; report boundary continuity explicitly because seams/storage overhead are real costs.",
         "evidence": {"E3_test_pass": e3["summary"]["test_target_passed"], "E10_test_pass": e10["summary"]["test_target_passed"], "E4_boundary_passes": e4["summary"]["boundary_all_passed_shapes"], "E3_boundary_warnings": e3["summary"]["boundary_warning_shapes"]}},
        {"recommendation": "Use the execution planner with measured calibrated per-strategy costs; analytic ray intersection wins for exact primitives, surface patches should use ray-triangle, and field-bearing regions use capability-appropriate marching.",
         "evidence": {"calibration": calib["cost_table"], "E6": e6["summary"]}},
        {"recommendation": "Choose unified vs specialized GPU execution per object/region based on measurement and dispatch count: unified reduces dispatch overhead and code count for small mixed objects, while specialized kernels can be faster or smaller depending on strategy grouping and shader complexity.",
         "evidence": {"E7_unified_mean_ms": e7["summary"]["mean_unified_gpu_ms"], "E8_specialized_mean_ms": e8["summary"]["mean_specialized_total_gpu_ms"], "E7_faster": e7["summary"]["unified_faster_count"], "E8_faster": e8["summary"]["specialized_faster_count"]}},
        {"recommendation": "Apply smoothstep blending only as an explicit, measured reconciliation option: it removes ownership discontinuity but changes geometry relative to the reference; prefer exact partition + validated boundary contracts or controlled overlap where appropriate.",
         "evidence": e4["summary"]["reconciliation"]},
        {"recommendation": "Do not claim production readiness: preserve .sdfc/FLDD and all production codecs; integrate only the capability contracts, UGC1 serialization and planner/validation ideas after explicit review and a production adapter.",
         "evidence": {"production_changes": 0, "scope": "isolated research prototype; Prompt 12/11 artifacts preserved"}},
    ]


LIMITATIONS = [
    "The 14-shape dataset is deterministic analytical/sampled geometry with two custom interoperability challenges; results characterize this benchmark, not arbitrary production assets or all mathematical representation families.",
    "Explicit capability contracts prevent semantic confusion, but conversions between zero-set fields, meshes and parametric patches are approximate unless marked exact; topology/watertightness/error bounds require empirical validation and are not formal proofs.",
    "Some representation boundaries fail validation on challenging shapes (e.g., fixed 2x1x2 decompositions of sharp/organic shapes); these are reported as real limitations, not hidden by blending.",
    "The automatic region planner uses a modest candidate pool (analytic sphere fit, local Taylor cells, local compact RBF) and validation samples; larger candidate pools and learned/joint region optimization remain future work.",
    "Unified GPU dispatch compiles all region strategy code into one shader (code size/register pressure grows with object complexity); specialized pipelines use grouped per-strategy kernels and actual GPU kernel time sums plus process-level dispatch-overhead estimates that include research-runner launch overhead.",
    "GPU rendering uses a fixed research camera at 96x72 and fixed domain; hit fractions are modest and empty rays dominate; timings are single-machine observations on the AMD RADV device and vary with shared load.",
    "The compiler's cross-representation optimization pass is deliberately conservative (only converts when validation error is bounded and bytes strictly decrease); measured savings on the 14 auto-decomposed objects are modest and reported honestly.",
    "Serialization container header is metadata-rich and dominates bytes for tiny objects; UGC1 is a research format, not a production on-disk contract, and no .sdfc asset or runtime path was modified.",
    "LOD ladders are distinct configurations, not guaranteed nested hierarchies; topology/silhouette changes are measured rather than assumed, and sparse volumetric/NURBS GPU LOD execution is only partially sampled."
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "assets" / "prototypes" / "universal_geometry_compiler_results.json"))
    ap.add_argument("--results-md", default=str(HERE / "RESULTS.md"))
    ap.add_argument("--figures-dir", default=str(ROOT / "docs" / "report" / "figures" / "prototypes"))
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--height", type=int, default=72)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--steps", default="all")
    args = ap.parse_args()
    def log(msg): print(msg, flush=True)
    t_start = time.perf_counter()
    device = _device_info()
    log("[1/10] building deterministic interoperability dataset")
    dataset = ugc_ds.build_dataset()
    log(f"      {dataset['shape_count']} shapes, hash {dataset['dataset_hash'][:16]}... built {time.perf_counter()-t_start:.1f}s")
    steps = set(args.steps.split(",")) if args.steps != "all" else {
        "calib", "e1", "e2", "common", "e3", "e4", "e5", "e6", "e7", "e9", "e10", "abl"}
    calib = calibrate_planner(dataset, args, log) if "calib" in steps else None
    planner = ExecutionPlanner(cost_table=(calib or {}).get("cost_table") if calib else None)
    compiler = UniversalGeometryCompiler(graph=ConversionGraph(), planner=planner)
    # build canonical hybrid objects once
    log("[common] building canonical hybrid objects")
    hpart = scenes.build_hybrid_partition_sphere(dataset)
    hsurf = scenes.build_hybrid_surface_sphere(dataset)
    hybrid_objs = {"partition": hpart, "surface": hsurf}
    common = build_common_auto(dataset, log) if steps & {"e3", "e4", "e6", "e7", "e10", "abl"} or "all" in steps else {}
    results_exp: Dict[str, Any] = {}
    if "e1" in steps:
        results_exp["existing_sdf_only_pipeline"] = exp1_sdf_only(dataset, compiler, args, log)
    if "e2" in steps:
        results_exp["specialized_without_interoperability"] = exp2_specialized(dataset, compiler, planner, args, log)
    if "e3" in steps:
        results_exp["unified_representation_graph"] = exp3_unified_graph(dataset, compiler, args, common, log, hybrid_objs)
    if "e4" in steps:
        results_exp["hybrid_spatial_decomposition"] = exp4_hybrid_decomposition(dataset, compiler, args, common, log)
    if "e5" in steps:
        results_exp["cross_representation_compilation"] = exp5_conversions(dataset, compiler, args, common, log)
    if "e6" in steps:
        results_exp["automatic_execution_strategy_selection"] = exp6_strategy_selection(dataset, compiler, planner, args, common, hybrid_objs, calib, log)
    e7 = e8 = gpu_detailed = None
    if "e7" in steps:
        e7, e8, gpu_detailed = exp7_8_gpu(dataset, compiler, planner, args, common, hybrid_objs, log)
        results_exp["unified_gpu_dispatch"] = e7
        results_exp["specialized_gpu_pipelines"] = e8
    if "e9" in steps:
        results_exp["representation_specific_lod"] = exp9_lod(dataset, compiler, planner, args, log)
    if "e10" in steps:
        results_exp["combined_universal_system"] = exp10_combined(dataset, compiler, planner, args, common, hybrid_objs, log)
    abl = ablations(compiler, dataset, args, common, hybrid_objs, log) if "abl" in steps else {}
    if not results_exp and not abl:
        log("No steps selected; writing minimal result artifact.")
    recs = []
    if all(k in results_exp for k in ("existing_sdf_only_pipeline", "specialized_without_interoperability",
                                      "unified_representation_graph", "hybrid_spatial_decomposition",
                                      "cross_representation_compilation", "automatic_execution_strategy_selection",
                                      "unified_gpu_dispatch", "specialized_gpu_pipelines",
                                      "representation_specific_lod", "combined_universal_system")):
        recs = build_recommendations(dataset, results_exp["existing_sdf_only_pipeline"],
                                     results_exp["specialized_without_interoperability"],
                                     results_exp["unified_representation_graph"],
                                     results_exp["hybrid_spatial_decomposition"],
                                     results_exp["cross_representation_compilation"],
                                     results_exp["automatic_execution_strategy_selection"],
                                     results_exp["unified_gpu_dispatch"], results_exp["specialized_gpu_pipelines"],
                                     results_exp["representation_specific_lod"],
                                     results_exp["combined_universal_system"], calib)
    results = {
        "schema": "ugc13-universal-geometry-compiler-results-v1",
        "prompt": 13,
        "name": "Universal Geometry Compiler & Representation Interoperability",
        "algorithm": "Universal geometric compilation architecture (typed contracts, multi-level IR, conversion graph, hybrid composition, execution planner, UGC1 container and mixed GPU dispatch)",
        "description": "Isolated Prompt 13 research prototype studying typed representation capability contracts, mathematical interoperability, conversion graph planning, multi-level cooperating IR, automatic region selection and execution planning, hybrid spatial composition/boundaries, deterministic versioned serialization and actual unified vs specialized Vulkan GPU execution.",
        "status": "measured prototype",
        "report": "universal_geometry_compiler_interoperability.tex",
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "wall_sec": None,
        "artifact_naming_note": "Deliverable path assets/prototypes/universal_compiler_results.json is already occupied by the preserved Prompt 09 USIR compiler artifact; Prompt 13 writes assets/prototypes/universal_geometry_compiler_results.json so previous results/tests remain intact.",
        "protocol": {
            "dataset": {"schema": dataset["schema"], "dataset_hash": dataset["dataset_hash"],
                        "shapes": dataset["shape_count"], "topology_grid_n": dataset["topology_grid_n"],
                        "splits": "identical deterministic train/val/test/surface_fit splits; region selection and precision selection use validation only"},
            "targets": {"surface_rms": TARGET_RMS, "surface_max": TARGET_MAX},
            "surface_error_definition": "field-capable representations: |f(P)|/max(||grad f(P)||,0.05) at reference surface points; surface-only patches/meshes: projection/triangle residual",
            "gpu": {"width": args.width, "height": args.height, "iterations": args.iters, "warmup": args.warmup,
                    "backend": "existing universal_gpu_runner Vulkan/SPIR-V compute runner; unified mixed shader vs grouped specialized shaders; RADV_DEBUG=shaderstats with disk cache disabled",
                    "camera": "fixed ro=(0,0,2.4) toward origin, fov factor 0.75; depth t output; CPU reference sampled rays"},
            "hardware": device,
            "production_isolation": "new code lives under tools/report_prototypes/universal_compiler/; no production codec, shader, runtime, .sdfc asset, Prompt 09 USIR compiler artifact, Prompt 11/12 prototype artifact or existing comparison protocol modified",
        },
        "dataset": dataset_summary(dataset),
        "representation_contracts": rp.contract_catalog(),
        "conversion_graph_summary": {"nodes": FIELD_FAMILIES + SURFACE_FAMILIES,
                                     "edges": len(ConversionGraph().edges)},
        "compiler_pipeline": ["parse_and_validate", "analyze_semantics", "identify_geometric_structure",
                              "representation_dependencies", "optimize_spatial_decomposition_passes",
                              "select_execution_algorithms", "specialize_target_gpu",
                              "generate_executable_data_shaders", "validate_numerical_geometric_behavior",
                              "serialize_final_asset"],
        "planner_calibration": calib,
        "hybrid_objects": {
            "hybrid_partition_sphere": {
                "object": hpart["object"].descriptor(), "reference_shape": "sphere",
                "capabilities": hpart["object"].capability_status(),
                "build_sec": hpart.get("build_sec"), "families": hpart["object"].metadata.get("families"),
                "boundary_validation": boundary_compact(bd.validate_object_boundaries(hpart["object"], samples=7)),
                "geometry_metrics": compact_geometry(cp.evaluate_geometry_metrics(hpart["object"], dataset["shapes"]["sphere"], topology=True, ref_curvature=_ref_curvature(dataset["shapes"]["sphere"]))),
            },
            "hybrid_surface_sphere": {
                "object": hsurf["object"].descriptor(), "reference_shape": "sphere",
                "capabilities": hsurf["object"].capability_status(),
                "build_sec": hsurf.get("build_sec"), "patches": hsurf.get("patches"),
                "boundary_validation": boundary_compact(bd.validate_object_boundaries(hsurf["object"], samples=7)),
                "volume_geometry_metrics": compact_geometry(cp.evaluate_geometry_metrics(hsurf["object"], dataset["shapes"]["sphere"], topology=True, ref_curvature=_ref_curvature(dataset["shapes"]["sphere"]))),
            },
        },
        "experiments": results_exp,
        "ablations": abl,
        "gpu_detailed": gpu_detailed,
        "recommendations": recs,
        "limitations": LIMITATIONS,
        "production_baseline_hashes": _production_hashes(ROOT),
        "process_rss_kb_peak": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    results["wall_sec"] = time.perf_counter() - t_start
    results = sanitize(results)
    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1))
    log(f"[write] {out_path} ({out_path.stat().st_size/1024:.0f} KiB) in {results['wall_sec']:.1f}s")
    if not args.no_md:
        try:
            import report_md
            report_md.generate_results_md(results, Path(args.results_md))
            log(f"      wrote {args.results_md}")
        except Exception as exc:
            log(f"      WARN results markdown failed: {type(exc).__name__}: {exc}")
    if not args.no_figures:
        try:
            import figures
            results_figs = figures.generate_all(results, Path(args.figures_dir))
            results["figures"] = results_figs
            out_path.write_text(json.dumps(sanitize(results), indent=1))
            log(f"      wrote {len(results_figs)} figures to {args.figures_dir}")
        except Exception as exc:
            log(f"      WARN figures failed: {type(exc).__name__}: {exc}")
    print("DONE universal geometry compiler")


if __name__ == "__main__":
    main()
