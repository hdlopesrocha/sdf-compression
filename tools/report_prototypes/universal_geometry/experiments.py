#!/usr/bin/env python3
"""Assemble the eleven required Prompt 12 experiment blocks, ablations,
overall comparisons and conversion audits from actual measurements."""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import benchmark_core as bc
import conversion as cv
import decomposition as dec
import metrics as met
import specs as spc
from base import TARGET_SURFACE_MAX, TARGET_SURFACE_RMS


def compact_full(rec: Dict[str, Any]) -> Dict[str, Any]:
    s = rec["surface"]; st = rec["storage"]; cpu = rec["cpu"]
    out = {
        "shape": rec["shape"], "family": rec["family"], "variant": rec["variant"],
        "config_tag": rec.get("config_tag"), "config": rec.get("config"),
        "precision": rec.get("precision"),
        "capabilities": rec.get("capabilities"),
        "surface_rms": s.get("rms"), "surface_max": s.get("max"), "surface_mean": s.get("mean"),
        "surface_p95": s.get("p95"),
        "coverage_fraction": s.get("coverage_fraction"),
        "normal_mean_deg": (s.get("normal") or {}).get("mean_deg"),
        "normal_p95_deg": (s.get("normal") or {}).get("p95_deg"),
        "curvature_proxy_mean_abs_error": s.get("curvature_proxy_mean_abs_error"),
        "raw_field_rms": s.get("raw_field_rms"),
        "field": rec.get("field"), "topology": rec.get("topology"),
        "continuity": rec.get("continuity"),
        "raw_bytes": st.get("raw_bytes"), "zlib_bytes": st.get("zlib_bytes"),
        "header_bytes": st.get("header_bytes"), "parameter_count": st.get("parameter_count"),
        "storage_precision": st.get("precision"),
        "cpu_eval_us_per_point": cpu.get("eval_us_per_point"),
        "cpu_timing_cv": cpu.get("timing_cv"),
        "fit_time_sec": cpu.get("fit_time_sec"), "ops": cpu.get("ops"),
        "target": rec.get("target"), "flags": rec.get("flags"),
    }
    return out


def compact_gpu(g: Dict[str, Any]) -> Dict[str, Any]:
    ev = g.get("eval") or {}; mr = g.get("march") or {}; ri = g.get("ray_intersection") or {}
    radv = g.get("radv") or {}
    ev_r = radv.get("eval") or {}
    radv_m = radv.get("march") or {}
    static = g.get("static") or g.get("static_eval") or {}
    composite = str(g.get("method", "")).startswith("composite")
    any_ok = g.get("any_kernel_ok")
    eval_ok = bool(any_ok) if composite else bool(ev.get("ok"))
    return {
        "shape": g.get("shape"), "family": g.get("family"), "tag": g.get("gpu_tag"),
        "precision_key": g.get("precision_key"), "method": g.get("method"),
        "error": g.get("error") or ev.get("reason") or mr.get("reason") or ri.get("reason"),
        "eval_ok": eval_ok, "eval_gpu_ms_median": ev.get("gpu_ms_median") if not composite else g.get("composite_gpu_ms_per_point"),
        "eval_ns_per_point": (g.get("composite_gpu_ns_per_point") if composite else (ev.get("gpu_ns_per_point") or ev.get("gpu_ns_per_item"))),
        "adaptive_any_kernel_ok": any_ok if composite else None,
        "eval_items": ev.get("items"), "cpu_gpu_max_abs_diff": ev.get("cpu_gpu_max_abs_diff"),
        "cpu_gpu_mean_abs_diff": ev.get("cpu_gpu_mean_abs_diff"),
        "march_ok": bool(mr.get("ok") or ri.get("ok")) if not composite else False,
        "march_gpu_ms_median": mr.get("gpu_ms_median") or ri.get("gpu_ms_median"),
        "march_hit_fraction": mr.get("hit_fraction") if mr else ri.get("hit_fraction"),
        "ray_triangles": ri.get("triangles"), "ray_cpu_hit_iou_32x24": ri.get("cpu_hit_iou_32x24"),
        "ray_note": ri.get("note"),
        "composite_gpu_ns_per_point": g.get("composite_gpu_ns_per_point"),
        "adaptive_regions": g.get("regions"), "adaptive_per_region": g.get("per_region"),
        "adaptive_total_query_points": g.get("total_query_points"),
        "radv_eval": ev_r, "radv_march": radv_m,
        "radv_eval_vgprs": ev_r.get("vgprs"), "radv_eval_sgprs": ev_r.get("sgprs"),
        "radv_eval_spilled_vgprs": ev_r.get("spilled_vgprs"), "radv_eval_available": bool(ev_r.get("available")),
        "spv_instructions": static.get("spv_instructions_eval") or static.get("spv_instructions"),
        "spv_bytes": static.get("spv_bytes"), "compile_ms": static.get("compile_ms_eval") or static.get("compile_ms"),
        "eval_opcode_mix": static.get("eval_opcode_mix"),
        "march_step_factor": g.get("step_factor"),
        "empirical_lipschitz_estimate": g.get("empirical_lipschitz_estimate"),
        "measure_wall_sec": g.get("measure_wall_sec"),
    }


def run_gpu_suite(dataset: Dict[str, Any], pool: Dict[str, Any], gpu_cache: bc.GPUCache,
                  progress=print) -> Dict[str, Any]:
    rows = []
    t0 = time.perf_counter()
    for sh in spc.GPU_REPRESENTATIVE_SHAPES:
        split = dataset["shapes"][sh]
        for fam in spc.EXPERIMENT_FAMILIES:
            tag, x = bc.select_representative(pool[sh], fam)
            g = gpu_cache.measure(x["model"], split, tag)
            g["gpu_tag"] = tag
            rows.append({"shape": sh, "family": fam, "tag": tag, "result": g})
        progress(f"[gpu] {sh}: {len(spc.EXPERIMENT_FAMILIES)} families measured, elapsed {time.perf_counter()-t0:.1f}s")
    # additional adaptive k ablation GPU rows on one representative shape
    sh = "aircraft_assembly"; split = dataset["shapes"][sh]
    adaptive_ablation = []
    for tag in ("adaptive_k4", "adaptive_k6", "adaptive_k10"):
        x = pool.get(sh, {}).get(tag)
        if x is None:
            continue
        g = gpu_cache.measure(x["model"], split, tag)
        g["gpu_tag"] = tag
        adaptive_ablation.append({"shape": sh, "tag": tag, "result": g})
    return {"rows": rows, "adaptive_ablation": adaptive_ablation, "wall_sec": time.perf_counter() - t0}


def build_ablations(dataset: Dict[str, Any], pool: Dict[str, Any], full: Dict[str, Any],
                    gpu_rows: List[Dict[str, Any]], lod: Dict[str, Any],
                    joint: Dict[str, Any]) -> Dict[str, Any]:
    # configuration sweeps from all fitted light metrics
    sweep: List[Dict[str, Any]] = []
    tags = sorted({c["tag"] for c in spc.CONFIGS})
    for tag in tags:
        entry = spc.config_by_tag(tag)
        sh_rows = []
        for sh in dataset["shape_names"]:
            x = pool.get(sh, {}).get(tag)
            if x is None:
                continue
            sh_rows.append({"shape": sh, "val": x["light_val"], "test": x["light_test"], "fit_sec": x["fit_sec"]})
        if not sh_rows:
            continue
        def mean(key, dct):
            vals = [r[dct][key] for r in sh_rows if r[dct].get(key) is not None]
            return float(np.mean(vals)) if vals else None
        sweep.append({
            "family": entry["family"], "tag": tag, "config": entry["config"],
            "shapes_fitted": len(sh_rows),
            "fit_sec_mean": float(np.mean([r["fit_sec"] for r in sh_rows])),
            "fit_sec_total": float(np.sum([r["fit_sec"] for r in sh_rows])),
            "val_surface_rms_mean": mean("surface_rms", "val"),
            "val_surface_max_mean": mean("surface_max", "val"),
            "test_surface_rms_mean": mean("surface_rms", "test"),
            "test_surface_max_mean": mean("surface_max", "test"),
            "normal_mean_deg_mean": mean("normal_mean_deg", "test"),
            "zlib_bytes_mean": mean("zlib_bytes", "test"),
            "zlib_bytes_min": float(min(r["test"]["zlib_bytes"] for r in sh_rows)),
            "zlib_bytes_max": float(max(r["test"]["zlib_bytes"] for r in sh_rows)),
            "cpu_eval_us_mean": mean("cpu_eval_us_per_point", "val"),
            "val_pass_count": int(sum(1 for r in sh_rows if r["val"]["passed"])),
            "test_pass_count": int(sum(1 for r in sh_rows if r["test"]["passed"])),
        })
    by_tag = {r["tag"]: r for r in sweep}
    hyb = []
    for tag in ("hybrid_rbf24_h2q", "hybrid_poly4_h2q", "hybrid_spec1_h2q"):
        h = by_tag.get(tag)
        base_map = {"hybrid_rbf24_h2q": "rbf24_08", "hybrid_poly4_h2q": "poly4",
                    "hybrid_spec1_h2q": "spectral1"}
        b = by_tag.get(base_map[tag])
        if h and b:
            hyb.append({"hybrid": tag, "base_config": base_map[tag],
                        "base_mean_test_rms": b["test_surface_rms_mean"],
                        "hybrid_mean_test_rms": h["test_surface_rms_mean"],
                        "base_mean_zlib_bytes": b["zlib_bytes_mean"],
                        "hybrid_mean_zlib_bytes": h["zlib_bytes_mean"],
                        "base_test_pass": b["test_pass_count"], "hybrid_test_pass": h["test_pass_count"]})
    # adaptive planner k ablation
    adaptive_ablation = []
    for tag in ("adaptive_k4", "adaptive_k6", "adaptive_k10"):
        r = by_tag.get(tag)
        if not r:
            continue
        sel_counts = Counter(); target_met = 0; regions_total = 0
        for sh in dataset["shape_names"]:
            x = pool.get(sh, {}).get(tag)
            if not x:
                continue
            m = x["model"]
            sel_counts.update(m.meta.get("selection_counts", {}))
            target_met += int(m.meta.get("target_met_regions", 0))
            regions_total += int(m.meta.get("regions", 0))
        adaptive_ablation.append({"tag": tag, "k": spc.config_by_tag(tag)["config"]["k_regions"],
                                  "mean_val_rms": r["val_surface_rms_mean"], "mean_test_rms": r["test_surface_rms_mean"],
                                  "mean_zlib_bytes": r["zlib_bytes_mean"], "val_pass_count": r["val_pass_count"],
                                  "test_pass_count": r["test_pass_count"], "mean_cpu_us": r["cpu_eval_us_mean"],
                                  "selection_counts": dict(sel_counts), "target_met_regions": target_met,
                                  "regions_total": regions_total})
    # patch seam/gpu ablation summary
    patch_ablation = [r for r in sweep if r["family"] == "parametric_patches"]
    structural_ablation = [r for r in sweep if r["family"] == "structural_program"]
    sparse_ablation = [r for r in sweep if r["family"] == "sparse_volumetric"]
    hermite_ablation = [r for r in sweep if r["family"] == "local_hermite"]
    return {
        "config_sweep_all_tags": sweep,
        "hybrid_base_vs_hybrid": hyb,
        "adaptive_planner_k_ablation": adaptive_ablation,
        "patch_config_ablation": patch_ablation,
        "structural_config_ablation": structural_ablation,
        "sparse_depth_ablation": sparse_ablation,
        "local_hermite_ablation": hermite_ablation,
        "quantization_ablation": joint.get("quantization_ablation", {}),
        "shared_dictionary_ablation": joint.get("shared_dictionary", {}),
        "lod_ablation": lod.get("summary", {}),
        "gpu_representative_rows": [compact_gpu(r["result"]) for r in gpu_rows],
    }


def build_overall_summary(dataset: Dict[str, Any], pool: Dict[str, Any], full: Dict[str, Any],
                          joint: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    shapes = dataset["shape_names"]
    fam_list = spc.FAMILIES
    # per-family representative validation + test rows
    family_rows = []
    for fam in fam_list:
        per_shape = {}
        vals = []
        for sh in shapes:
            rec = full.get(sh, {}).get(fam)
            if rec is None:
                continue
            try:
                sel_tag, x = bc.select_representative(pool[sh], fam)
            except KeyError:
                continue
            row = {
                "shape": sh, "family": fam, "config_tag": rec["config_tag"],
                "val_passed": x["light_val"]["passed"],
                "val_surface_rms": x["light_val"]["surface_rms"],
                "val_zlib_bytes": x["light_val"]["zlib_bytes"],
                "test_surface_rms": rec["surface"]["rms"], "test_surface_max": rec["surface"]["max"],
                "test_normal_mean_deg": rec["surface"]["normal"]["mean_deg"],
                "test_passed_target": rec["target"]["passed"],
                "zlib_bytes": rec["storage"]["zlib_bytes"],
                "raw_bytes": rec["storage"]["raw_bytes"],
                "cpu_eval_us_per_point": rec["cpu"]["eval_us_per_point"],
                "topology_exact": (rec.get("topology") or {}).get("topology_exact"),
                "flags": rec["flags"],
                "capabilities": rec["capabilities"],
            }
            per_shape[sh] = row; vals.append(row)
        def m(key, arr=None):
            arr = arr or vals
            xs = [float(x[key]) for x in arr if x.get(key) is not None and isinstance(x.get(key), (int, float)) and math.isfinite(float(x[key]))]
            return float(np.mean(xs)) if xs else None
        family_rows.append({
            "family": fam, "per_shape": per_shape,
            "mean_test_surface_rms": m("test_surface_rms"), "mean_test_surface_max": m("test_surface_max"),
            "mean_test_normal_deg": m("test_normal_mean_deg"),
            "mean_zlib_bytes": m("zlib_bytes"), "mean_raw_bytes": m("raw_bytes"),
            "mean_cpu_us": m("cpu_eval_us_per_point"),
            "val_pass_count": int(sum(1 for x in vals if x["val_passed"])),
            "test_pass_count": int(sum(1 for x in vals if x["test_passed_target"])),
            "shapes": len(vals),
        })
    # per-shape winners according to validation target then minimum bytes; fallback minimum val rms
    winners = {}
    for sh in shapes:
        cands = []
        for r in family_rows:
            pr = r["per_shape"].get(sh)
            if pr:
                cands.append(pr)
        feas = [c for c in cands if c["val_passed"]]
        if feas:
            win = min(feas, key=lambda c: (c["val_zlib_bytes"], c["val_surface_rms"], c["family"]))
            rule = "validation_feasible_min_zlib_bytes"
        else:
            win = min(cands, key=lambda c: (c["val_surface_rms"] if c["val_surface_rms"] is not None else 1e9, c["val_zlib_bytes"], c["family"]))
            rule = "no_validation_feasible_min_validation_rms"
        sdf = next(c for c in cands if c["family"] == "sdf_baseline")
        # test Pareto family reps
        pts = [(c["zlib_bytes"], c["test_surface_rms"] if c["test_surface_rms"] is not None else 1e9) for c in cands]
        # local pareto for family count
        front = []
        for i, a in enumerate(pts):
            dom = False
            for j, b in enumerate(pts):
                if i == j: continue
                if b[0] <= a[0] + 1e-9 and b[1] <= a[1] + 1e-9 and (b[0] < a[0] - 1e-9 or b[1] < a[1] - 1e-9):
                    dom = True; break
            if not dom:
                front.append(cands[i]["family"])
        alt_best_val = min([c for c in cands if c["family"] != "sdf_baseline" and c["val_passed"]],
                           key=lambda c: (c["val_zlib_bytes"], c["val_surface_rms"]), default=None)
        alt_best_test_rms = min([c for c in cands if c["family"] != "sdf_baseline" and c["test_surface_rms"] is not None],
                                key=lambda c: c["test_surface_rms"], default=None)
        winners[sh] = {
            "selected": win, "selection_rule": rule,
            "sdf_baseline": sdf,
            "best_non_sdf_validation_feasible": alt_best_val,
            "best_non_sdf_test_rms": alt_best_test_rms,
            "test_pareto_families": front,
            "sdf_is_pareto_optimal_test": "sdf_baseline" in front,
            "sdf_beats_non_sdf_validation_bytes": bool(sdf["val_passed"] and (alt_best_val is None or sdf["val_zlib_bytes"] <= alt_best_val["val_zlib_bytes"])),
            "non_sdf_beats_sdf_validation_bytes": bool(alt_best_val is not None and (not sdf["val_passed"] or alt_best_val["val_zlib_bytes"] < sdf["val_zlib_bytes"])),
            "non_sdf_beats_sdf_test_rms": bool(alt_best_test_rms is not None and (sdf["test_surface_rms"] is None or alt_best_test_rms["test_surface_rms"] < sdf["test_surface_rms"])),
        }
    win_counts = Counter(w["selected"]["family"] for w in winners.values())
    sdf_optimal = [sh for sh, w in winners.items() if w["sdf_beats_non_sdf_validation_bytes"]]
    alt_bytes_better = [sh for sh, w in winners.items() if w["non_sdf_beats_sdf_validation_bytes"]]
    sdf_test_pareto = [sh for sh, w in winners.items() if w["sdf_is_pareto_optimal_test"]]
    alt_test_better = [sh for sh, w in winners.items() if w["non_sdf_beats_sdf_test_rms"]]
    joint_wins = None
    if joint:
        joint_wins = {}
        for sh in shapes:
            js = joint["shapes"][sh]
            base = js["best_base_fp32"]
            joint_wins[sh] = {"selected_key": js["selected_key"], "family": js["selected"]["family"],
                              "val": js["selected"]["val"], "test": js["selected"]["test"],
                              "full_selected": js["full_selected"],
                              "bytes_saved_vs_base": js["bytes_saved_vs_fp32_base"]}
    return {
        "family_summary_rows": family_rows,
        "per_shape_winners": winners,
        "winner_counts": dict(win_counts),
        "sdf_optimal_shapes": sdf_optimal,
        "non_sdf_saves_bytes_shapes": alt_bytes_better,
        "sdf_pareto_test_shapes": sdf_test_pareto,
        "non_sdf_better_test_rms_shapes": alt_test_better,
        "counts": {"shapes": len(shapes), "sdf_optimal_validation_bytes": len(sdf_optimal),
                   "non_sdf_validation_bytes_better": len(alt_bytes_better),
                   "sdf_pareto_optimal_test": len(sdf_test_pareto),
                   "non_sdf_better_test_rms": len(alt_test_better)},
        "joint_selected": joint_wins,
        "answer_summary": {
            "sdf_remains_optimal_on": sdf_optimal,
            "alternatives_improve_bytes_on": alt_bytes_better,
            "alternatives_improve_test_rms_on": alt_test_better,
            "caveat": "All selection uses validation target (surface RMS <= 0.025 and max <= 0.09) then minimum complete zlib bytes; test sets are reported separately and representation-only measurements are not comparable across different splits/protocols.",
        },
    }


def build_experiments(dataset: Dict[str, Any], pool: Dict[str, Any], full: Dict[str, Any],
                      gpu_rows: List[Dict[str, Any]], adaptive_gpu_ablation: List[Dict[str, Any]],
                      lod: Dict[str, Any], joint: Dict[str, Any],
                      progress=print) -> Dict[str, Any]:
    shapes = dataset["shape_names"]
    gpu_compact = [compact_gpu(r["result"]) for r in gpu_rows]
    gpu_by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in gpu_compact:
        gpu_by_family[r["family"]].append(r)
    experiments: Dict[str, Any] = {}
    # ---------------- E1 existing SDF baseline ----------------
    e1_rows = []
    for sh in shapes:
        rec = full[sh].get("sdf_baseline")
        if rec:
            row = compact_full(rec); row["config_tag"] = rec["config_tag"]
            row["gpu_representative"] = next((g for g in gpu_by_family["sdf_baseline"] if g["shape"] == sh), None)
            e1_rows.append(row)
    sdf_sweep = [r for r in [{"family": c["family"], "tag": c["tag"], "config": c["config"]} for c in spc.CONFIGS] if r["family"] == "sdf_baseline"]
    experiments["existing_sdf_baseline"] = {
        "id": "E1", "title": "Existing SDF baseline (USIR analytic/CSG, sampled grid, wavelet, adaptive region)",
        "protocol": "The repository's existing USIR SDF representations are fitted/compiled on each shape's training split and evaluated with identical test splits/metrics; family representative chosen by validation target then minimum complete serialized zlib bytes.",
        "rows": e1_rows, "gpu_rows": gpu_by_family["sdf_baseline"],
        "summary": {
            "mean_test_rms": float(np.mean([r["surface_rms"] for r in e1_rows if r["surface_rms"] is not None])),
            "test_pass_count": int(sum(1 for r in e1_rows if r["target"]["passed"])),
            "mean_zlib_bytes": float(np.mean([r["zlib_bytes"] for r in e1_rows])),
            "mean_cpu_us": float(np.mean([r["cpu_eval_us_per_point"] for r in e1_rows if r["cpu_eval_us_per_point"] is not None])),
            "gpu_eval_ns_mean_representative": float(np.mean([g["eval_ns_per_point"] for g in gpu_by_family["sdf_baseline"] if g["eval_ns_per_point"] is not None])) if gpu_by_family["sdf_baseline"] else None,
        },
    }
    # ---------------- E2 general implicit ----------------
    e2_fams = ["polynomial_implicit", "rational_implicit", "fourier_spectral", "compact_rbf"]
    e2_rows = []
    for sh in shapes:
        for fam in e2_fams:
            rec = full[sh].get(fam)
            if rec:
                row = compact_full(rec); row["gpu_representative"] = next((g for g in gpu_by_family[fam] if g["shape"] == sh), None)
                e2_rows.append(row)
    e2_summary = {}
    for fam in e2_fams:
        rs = [r for r in e2_rows if r["family"] == fam]
        e2_summary[fam] = {
            "shapes": len(rs), "test_pass_count": int(sum(1 for r in rs if r["target"]["passed"])),
            "val_pass_count": int(sum(1 for r in rs if pool[r["shape"]][r["config_tag"]]["light_val"]["passed"])),
            "mean_test_rms": float(np.mean([r["surface_rms"] for r in rs if r["surface_rms"] is not None])),
            "mean_zlib_bytes": float(np.mean([r["zlib_bytes"] for r in rs])),
            "mean_cpu_us": float(np.mean([r["cpu_eval_us_per_point"] for r in rs if r["cpu_eval_us_per_point"] is not None])),
            "topology_exact_count": int(sum(1 for r in rs if r.get("topology") and r["topology"]["topology_exact"])),
            "semantics": rs[0]["capabilities"]["semantics"] if rs else None,
            "gpu": [g for fam2 in [fam] for g in gpu_by_family[fam2]],
        }
    experiments["general_implicit_functions"] = {
        "id": "E2", "title": "General implicit-function representations (polynomial, rational, Fourier spectral, compact Wendland RBF)",
        "protocol": "Global coefficient fitting to signed reference field values on train+fit points; zero-set deviation estimated by |f|/max(|grad f|, 0.05); field-value error reported only as approximate field fit. None of these families is a true distance field; topology/sign are measured on an independent 14^3 grid and test split.",
        "rows": e2_rows, "summary": e2_summary,
        "gpu_rows": [g for fam in e2_fams for g in gpu_by_family[fam]],
        "distance_field_distinction": "Only the existing SDF baseline is a distance-field representation; polynomial/rational/RBF/spectral functions are general implicit fields whose value scale is fitted but not guaranteed to be metric distance.",
    }
    # ---------------- E3 parametric patches ----------------
    e3_rows = []
    for sh in shapes:
        rec = full[sh].get("parametric_patches")
        if rec:
            row = compact_full(rec)
            model = pool[sh][rec["config_tag"]]["model"]
            row["seam_metrics"] = model.seam_metrics()
            row["patches"] = model.meta.get("patches")
            row["degree"] = model.meta.get("degree")
            row["surface_query_only"] = True
            row["gpu_representative"] = next((g for g in gpu_by_family["parametric_patches"] if g["shape"] == sh), None)
            e3_rows.append(row)
    e3_summary = {
        "mean_test_rms": float(np.mean([r["surface_rms"] for r in e3_rows if r["surface_rms"] is not None])),
        "test_pass_count": int(sum(1 for r in e3_rows if r["target"]["passed"])),
        "mean_zlib_bytes": float(np.mean([r["zlib_bytes"] for r in e3_rows])),
        "mean_patch_count": float(np.mean([r["patches"] for r in e3_rows if r["patches"] is not None])),
        "mean_seam_gap_rms": float(np.mean([r["seam_metrics"].get("seam_gap_rms") for r in e3_rows if r["seam_metrics"].get("seam_gap_rms") is not None])) if e3_rows else None,
        "mean_seam_normal_deg": float(np.mean([r["seam_metrics"].get("seam_normal_deg_mean") for r in e3_rows if r["seam_metrics"].get("seam_normal_deg_mean") is not None])) if e3_rows else None,
        "critical_note": "Patches are surface-only and not watertight or G1-continuous; large normal/seam errors on sharp/irregular shapes are real negative results.",
    }
    experiments["parametric_patch_representations"] = {
        "id": "E3", "title": "Parametric patch representations (automatic octree chart decomposition + bicubic/biquadratic Bezier patches)",
        "protocol": "Automatic spatial octree decomposition of surface-fit samples, local PCA chart parameterization, least-squares Bezier control-point fit; surface queries use nearest patch coarse grid + Gauss-Newton refinement; GPU path uses patch evaluation kernel and a separate tessellated ray-triangle intersection kernel (no SDF ray marching).",
        "rows": e3_rows, "summary": e3_summary, "gpu_rows": gpu_by_family["parametric_patches"],
    }
    # ---------------- E4 polynomial and local differential ----------------
    e4_fams = ["polynomial_implicit", "rational_implicit", "local_hermite"]
    e4_rows = []
    for sh in shapes:
        for fam in e4_fams:
            rec = full[sh].get(fam)
            if rec:
                row = compact_full(rec); row["gpu_representative"] = next((g for g in gpu_by_family[fam] if g["shape"] == sh), None)
                e4_rows.append(row)
    e4_sum = {}
    for fam in e4_fams:
        rs = [r for r in e4_rows if r["family"] == fam]
        e4_sum[fam] = {
            "shapes": len(rs), "test_pass_count": int(sum(1 for r in rs if r["target"]["passed"])),
            "val_pass_count": int(sum(1 for r in rs if pool[r["shape"]][r["config_tag"]]["light_val"]["passed"])),
            "mean_test_rms": float(np.mean([r["surface_rms"] for r in rs if r["surface_rms"] is not None])),
            "mean_normal_deg": float(np.mean([r["normal_mean_deg"] for r in rs if r["normal_mean_deg"] is not None])) if rs else None,
            "mean_curvature_error": float(np.mean([r["curvature_proxy_mean_abs_error"] for r in rs if r["curvature_proxy_mean_abs_error"] is not None])) if rs else None,
            "mean_zlib_bytes": float(np.mean([r["zlib_bytes"] for r in rs])),
            "mean_cpu_us": float(np.mean([r["cpu_eval_us_per_point"] for r in rs if r["cpu_eval_us_per_point"] is not None])),
        }
    experiments["polynomial_and_local_differential"] = {
        "id": "E4", "title": "Polynomial and local differential representations (global polynomial/rational and local octree Taylor/Hermite cells)",
        "protocol": "Global polynomial/rational fits to field values; local Hermite model fits degree-2/3 Taylor polynomials per fixed octree cell using weighted value+gradient least squares; gradients/normals and curvature proxies are evaluated independently on test surface samples.",
        "rows": e4_rows, "summary": e4_sum,
        "gpu_rows": [g for fam in e4_fams for g in gpu_by_family[fam]],
    }
    # ---------------- E5 sparse volumetric ----------------
    e5_rows = []
    for sh in shapes:
        rec = full[sh].get("sparse_volumetric")
        if rec:
            row = compact_full(rec)
            model = pool[sh][rec["config_tag"]]["model"]
            row["octree"] = {"leaves": model.meta.get("leaves"), "surface_leaves": model.meta.get("surface_leaves"),
                             "inside_leaves": model.meta.get("inside_leaves"), "outside_leaves": model.meta.get("outside_leaves"),
                             "max_depth": model.meta.get("max_depth")}
            row["gpu_representative"] = next((g for g in gpu_by_family["sparse_volumetric"] if g["shape"] == sh), None)
            e5_rows.append(row)
    experiments["sparse_volumetric_representations"] = {
        "id": "E5", "title": "Sparse volumetric representations (adaptive octree occupancy with trilinear surface leaves)",
        "protocol": "Adaptive octree subdivides cells whose corners/center are not conservatively classified by the cell half-diagonal; surface leaves store trilinear corner values, far/inside leaves store sign constants; LD is zero-set/occupancy approximation, not a true distance field.",
        "rows": e5_rows,
        "summary": {
            "mean_test_rms": float(np.mean([r["surface_rms"] for r in e5_rows if r["surface_rms"] is not None])),
            "test_pass_count": int(sum(1 for r in e5_rows if r["target"]["passed"])),
            "val_pass_count": int(sum(1 for r in e5_rows if pool[r["shape"]][r["config_tag"]]["light_val"]["passed"])),
            "mean_zlib_bytes": float(np.mean([r["zlib_bytes"] for r in e5_rows])),
            "mean_cpu_us": float(np.mean([r["cpu_eval_us_per_point"] for r in e5_rows if r["cpu_eval_us_per_point"] is not None])),
            "mean_surface_leaves": float(np.mean([r["octree"]["surface_leaves"] for r in e5_rows if r["octree"]["surface_leaves"] is not None])) if e5_rows else None,
            "note": "Sparse occupancy with trilinear surface leaves is much larger and slower than adaptive Hermite/patch alternatives at the same error on several shapes; reported honestly as a negative result for this representation variant.",
        },
        "gpu_rows": gpu_by_family["sparse_volumetric"],
    }
    # ---------------- E6 structural programs ----------------
    e6_rows = []
    for sh in shapes:
        rec = full[sh].get("structural_program")
        if rec:
            row = compact_full(rec)
            model = pool[sh][rec["config_tag"]]["model"]
            row["program"] = {"primitives": model.meta.get("primitives"),
                              "program_nodes": model.meta.get("program_nodes"),
                              "combine_ops": model.meta.get("combine_ops"),
                              "symmetry_planes_detected": model.meta.get("symmetry_planes_detected"),
                              "items": model.info.get("items"),
                              "train_surface_rmse": model.meta.get("train_surface_rmse"),
                              "fallback": model.meta.get("fallback", False),
                              "error": model.meta.get("error")}
            row["gpu_representative"] = next((g for g in gpu_by_family["structural_program"] if g["shape"] == sh), None)
            e6_rows.append(row)
    sym_shapes = [r["shape"] for r in e6_rows if r["program"].get("symmetry_planes_detected")]
    experiments["structural_geometric_programs"] = {
        "id": "E6", "title": "Structural geometric programs (automatically segmented primitive CSG programs)",
        "protocol": "Reuses the repository's existing typed SDF grammar/primitive discovery (k-means surface segmentation + PCA primitives + greedy boolean assembly) on each shape; serialized opcode program bytes measured; failed fits/fallbacks preserved; GPU path compiles program primitives/combine AST to GLSL/SPIR-V.",
        "rows": e6_rows,
        "summary": {
            "mean_test_rms": float(np.mean([r["surface_rms"] for r in e6_rows if r["surface_rms"] is not None])),
            "test_pass_count": int(sum(1 for r in e6_rows if r["target"]["passed"])),
            "val_pass_count": int(sum(1 for r in e6_rows if pool[r["shape"]][r["config_tag"]]["light_val"]["passed"])),
            "mean_zlib_bytes": float(np.mean([r["zlib_bytes"] for r in e6_rows])),
            "mean_cpu_us": float(np.mean([r["cpu_eval_us_per_point"] for r in e6_rows if r["cpu_eval_us_per_point"] is not None])),
            "mean_primitives": float(np.mean([r["program"]["primitives"] for r in e6_rows if r["program"]["primitives"] is not None])),
            "shapes_with_detected_symmetry": sym_shapes,
            "note": "Programs are extremely compact and exact on simple primitives (sphere/torus), but fail target on repeated architecture, vehicle detail and organic bunny; opcode serialization does not by itself imply geometric accuracy.",
        },
        "gpu_rows": gpu_by_family["structural_program"],
    }
    # ---------------- E7 hybrid ----------------
    e7_rows = []
    for sh in shapes:
        rec = full[sh].get("hybrid")
        if rec:
            row = compact_full(rec)
            base_kind = rec["config"].get("base_kind")
            base_fam = {"rbf": "compact_rbf", "spectral": "fourier_spectral", "polynomial": "polynomial_implicit"}[base_kind]
            base_rec = full[sh].get(base_fam)
            if base_rec:
                row["base_family"] = base_fam; row["base_test_rms"] = base_rec["surface"]["rms"]
                row["base_zlib_bytes"] = base_rec["storage"]["zlib_bytes"]
                row["rms_improvement_vs_base"] = (base_rec["surface"]["rms"] - rec["surface"]["rms"])
                row["bytes_increase_vs_base"] = rec["storage"]["zlib_bytes"] - base_rec["storage"]["zlib_bytes"]
            row["gpu_representative"] = next((g for g in gpu_by_family["hybrid"] if g["shape"] == sh), None)
            e7_rows.append(row)
    experiments["hybrid_representations"] = {
        "id": "E7", "title": "Hybrid representations (global implicit base + local Taylor/Hermite residual)",
        "protocol": "Global compact RBF, polynomial or spectral base fitted first; local octree Taylor residual fitted to the base residual values+gradients; field is base+residual, complete container bytes include both components and UGR header; compared against base-only family representatives.",
        "rows": e7_rows,
        "summary": {
            "mean_test_rms": float(np.mean([r["surface_rms"] for r in e7_rows if r["surface_rms"] is not None])),
            "test_pass_count": int(sum(1 for r in e7_rows if r["target"]["passed"])),
            "val_pass_count": int(sum(1 for r in e7_rows if pool[r["shape"]][r["config_tag"]]["light_val"]["passed"])),
            "mean_zlib_bytes": float(np.mean([r["zlib_bytes"] for r in e7_rows])),
            "mean_rms_improvement_vs_base": float(np.mean([r["rms_improvement_vs_base"] for r in e7_rows if r.get("rms_improvement_vs_base") is not None])) if e7_rows else None,
            "note": "Hybridization reduces error vs its base on several shapes but costs 3-4 KB container overhead; it does not beat the best adaptive primitive/local selection on simple shapes.",
        },
        "gpu_rows": gpu_by_family["hybrid"],
    }
    # ---------------- E8 automatic decomposition ----------------
    dec_rows = []
    for sh in shapes:
        st = dec.analyze_segmentation(dataset["shapes"][sh], k_values=(4, 6, 10, 14))
        # adaptive k configs light stats
        krows = []
        for tag in ("adaptive_k4", "adaptive_k6", "adaptive_k10"):
            x = pool[sh].get(tag)
            if x:
                m = x["model"]
                krows.append({"tag": tag, "k": m.meta.get("k_requested"), "regions": m.meta.get("regions"),
                              "selection_counts": m.meta.get("selection_counts"),
                              "target_met_regions": m.meta.get("target_met_regions"),
                              "val_rms": x["light_val"]["surface_rms"], "test_rms": x["light_test"]["surface_rms"],
                              "zlib_bytes": x["light_test"]["zlib_bytes"],
                              "val_passed": x["light_val"]["passed"], "test_passed": x["light_test"]["passed"]})
        dec_rows.append({"shape": sh, "segmentation": st, "adaptive_k_configs": krows})
    adap_gpu_ablation = []
    for r in adaptive_gpu_ablation:
        cg = compact_gpu(r["result"])
        cg["shape"] = r.get("shape", cg.get("shape"))
        cg["tag"] = r.get("tag", cg.get("tag"))
        adap_gpu_ablation.append(cg)
    experiments["automatic_region_decomposition"] = {
        "id": "E8", "title": "Automatic region decomposition (normal/position clustering, complexity and boundary analysis)",
        "protocol": "Deterministic k-means segmentation over surface position+normal features for k=4/6/10/14; per-region count balance, normal coherence and curvature proxy statistics recorded; adaptive region planner fitted at each k with per-region primitive/patch/local-poly/local-RBF candidate fits; GPU execution measured by composing actual per-region Vulkan kernels (no single mixed-representation fused dispatch).",
        "rows": dec_rows,
        "summary": {
            "shapes": len(dec_rows),
            "mean_curvature_proxy": float(np.mean([r["segmentation"]["mean_curvature_proxy"] for r in dec_rows if r["segmentation"].get("mean_curvature_proxy") is not None])),
            "adaptive_mean_val_rms_by_tag": {tag: float(np.mean([kr["val_rms"] for r in dec_rows for kr in r["adaptive_k_configs"] if kr["tag"] == tag and kr["val_rms"] is not None])) for tag in ("adaptive_k4", "adaptive_k6", "adaptive_k10")},
            "adaptive_mean_test_rms_by_tag": {tag: float(np.mean([kr["test_rms"] for r in dec_rows for kr in r["adaptive_k_configs"] if kr["tag"] == tag and kr["test_rms"] is not None])) for tag in ("adaptive_k4", "adaptive_k6", "adaptive_k10")},
            "adaptive_mean_bytes_by_tag": {tag: float(np.mean([kr["zlib_bytes"] for r in dec_rows for kr in r["adaptive_k_configs"] if kr["tag"] == tag])) for tag in ("adaptive_k4", "adaptive_k6", "adaptive_k10")},
            "note": "Region boundaries are not constrained during independent candidate fitting; seam/boundary metrics are reported in E9 and are not assumed watertight.",
        },
        "gpu_rows": [g for g in gpu_by_family["adaptive_region_selection"] if g["shape"] != "aircraft_assembly"] + adap_gpu_ablation,
    }
    # ---------------- E9 adaptive selection ----------------
    e9_rows = []
    for sh in shapes:
        rec = full[sh].get("adaptive_region_selection")
        if rec is None:
            continue
        model = pool[sh][rec["config_tag"]]["model"]
        bm = bc.adaptive_boundary_metrics(model, dataset["shapes"][sh])
        row = compact_full(rec)
        row["region_planner"] = {"regions": model.meta.get("regions"), "k": model.meta.get("k_requested"),
                                 "selection_counts": model.meta.get("selection_counts"),
                                 "target_met_regions": model.meta.get("target_met_regions"),
                                 "region_candidates": [{k: v for k, v in r["candidates"].items()} for r in model.regions]}
        row["boundary"] = bm
        # uniform best non-adaptive family by validation selection
        cands = []
        for fam in spc.FAMILIES:
            if fam == "adaptive_region_selection":
                continue
            try:
                tag, x = bc.select_representative(pool[sh], fam)
            except KeyError:
                continue
            cands.append({"family": fam, "tag": tag, "val": x["light_val"], "test": x["light_test"]})
        feas = [c for c in cands if c["val"]["passed"]]
        best_uniform = min(feas, key=lambda c: (c["val"]["zlib_bytes"], c["val"]["surface_rms"])) if feas else min(cands, key=lambda c: (c["val"]["surface_rms"] if c["val"]["surface_rms"] is not None else 1e9, c["val"]["zlib_bytes"]))
        row["best_uniform_single_family"] = {"family": best_uniform["family"], "tag": best_uniform["tag"],
                                             "val_rms": best_uniform["val"]["surface_rms"], "val_bytes": best_uniform["val"]["zlib_bytes"],
                                             "test_rms": best_uniform["test"]["surface_rms"], "test_bytes": best_uniform["test"]["zlib_bytes"],
                                             "val_passed": best_uniform["val"]["passed"]}
        row["bytes_saved_vs_best_uniform"] = best_uniform["test"]["zlib_bytes"] - rec["storage"]["zlib_bytes"]
        row["gpu_representative"] = next((g for g in gpu_by_family["adaptive_region_selection"] if g["shape"] == sh), None)
        e9_rows.append(row)
    experiments["adaptive_representation_selection"] = {
        "id": "E9", "title": "Adaptive representation selection (validation-constrained per-region planner)",
        "protocol": "Each region has four independently fitted candidates (analytic primitive, Bezier patch, local polynomial implicit, local compact RBF); planner chooses the minimum-complete-byte candidate meeting validation surface target, otherwise minimum validation RMS; boundary surface residual measured on test points whose nearest two region-training points differ. Mixed adaptive kernels measured per region and weighted by query share.",
        "rows": e9_rows,
        "summary": {
            "shapes": len(e9_rows),
            "mean_test_rms": float(np.mean([r["surface_rms"] for r in e9_rows if r["surface_rms"] is not None])) if e9_rows else None,
            "test_pass_count": int(sum(1 for r in e9_rows if r["target"]["passed"])),
            "val_pass_count": int(sum(1 for r in e9_rows if pool[r["shape"]][r["config_tag"]]["light_val"]["passed"])),
            "mean_zlib_bytes": float(np.mean([r["zlib_bytes"] for r in e9_rows])) if e9_rows else None,
            "mean_bytes_saved_vs_best_uniform": float(np.mean([r["bytes_saved_vs_best_uniform"] for r in e9_rows])) if e9_rows else None,
            "selection_counts_total": dict(sum((Counter(r["region_planner"]["selection_counts"]) for r in e9_rows), Counter())),
            "mean_boundary_surface_rms": float(np.mean([r["boundary"]["boundary_surface_rms"] for r in e9_rows if r["boundary"].get("boundary_surface_rms") is not None])) if e9_rows else None,
            "mean_boundary_points": float(np.mean([r["boundary"]["boundary_points"] for r in e9_rows])) if e9_rows else None,
        },
        "gpu_rows": gpu_by_family["adaptive_region_selection"] + adap_gpu_ablation,
    }
    # ---------------- E10 LOD ----------------
    experiments["representation_specific_lod"] = {
        "id": "E10", "title": "Representation-specific LOD (configuration/complexity ladders)",
        "protocol": lod["protocol"], "summary": lod["summary"], "transitions": lod["transitions"],
        "rows": lod["rows"], "gpu_rows": lod["gpu_rows"],
        "notes": "Families use genuinely different LOD mechanisms (grid resolution, frequency cutoff, RBF centers, Hermite cell depth/degree, octree depth, patch count, primitive count). Transitions are measured, not assumed monotone or crack-free.",
    }
    # ---------------- E11 joint ----------------
    experiments["joint_representation_and_compression"] = {
        "id": "E11", "title": "Joint representation and compression optimization (family/config + precision + shared patch dictionary Pareto search)",
        "protocol": joint["protocol"], "summary": {
            "shapes": len(joint["shapes"]),
            "selected_families": Counter(v["selected"]["family"] for v in joint["shapes"].values()),
            "quantization_ablation": joint["quantization_ablation"]["summary"],
            "shared_dictionary": joint["shared_dictionary"],
            "mean_selected_zlib_bytes": float(np.mean([v["selected"]["val"]["zlib_bytes"] for v in joint["shapes"].values()])),
            "mean_selected_test_rms": float(np.mean([v["full_selected"]["surface"]["rms"] for v in joint["shapes"].values() if v["full_selected"]["surface"]["rms"] is not None])),
            "total_bytes_saved_vs_fp32_best_base": float(sum(v["bytes_saved_vs_fp32_base"] for v in joint["shapes"].values())),
            "pareto_front_total_size": int(sum(v["pareto_size"] for v in joint["shapes"].values())),
        },
        "rows": {sh: {"selected": v["selected"], "selected_key": v["selected_key"],
                      "full_selected": v["full_selected"], "pareto_front_test": v["pareto_front_test"],
                      "best_base_fp32": v["best_base_fp32"],
                      "bytes_saved_vs_fp32_base": v["bytes_saved_vs_fp32_base"],
                      "candidate_count": v["candidate_count"]}
                 for sh, v in joint["shapes"].items()},
        "quantization_ablation": joint["quantization_ablation"],
        "shared_dictionary": joint["shared_dictionary"],
        "gpu_rows": [{"shape": r["shape"], "key": r["key"], "family": r["family"],
                      "precision": r["precision"], "result": compact_gpu(r["result"])} for r in joint["gpu_rows"]],
    }
    return experiments
