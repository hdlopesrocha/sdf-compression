#!/usr/bin/env python3
"""Generate RESULTS.md from the Prompt 12 raw results JSON."""
from __future__ import annotations

import json
import math
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence

FAMILY_LABELS = {
    "sdf_baseline": "Existing SDF baseline (USIR)",
    "polynomial_implicit": "Polynomial implicit",
    "rational_implicit": "Rational implicit",
    "fourier_spectral": "Fourier spectral implicit",
    "compact_rbf": "Compact Wendland RBF",
    "local_hermite": "Local Hermite/Taylor cells",
    "sparse_volumetric": "Sparse volumetric octree",
    "parametric_patches": "Parametric Bezier patches",
    "structural_program": "Structural CSG programs",
    "hybrid": "Hybrid base + local residual",
    "adaptive_region_selection": "Adaptive region selection",
}


def _f(x: Any, nd: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    try:
        v = float(x)
        if not math.isfinite(v):
            return "—"
        if abs(v) != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.3e}"
        return f"{v:.{nd}f}"
    except Exception:
        return str(x)


def _i(x: Any) -> str:
    if x is None:
        return "—"
    try:
        return f"{int(round(float(x))):,}"
    except Exception:
        return str(x)


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> List[str]:
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join("" if c is None else str(c) for c in r) + " |")
    return out


def _row(rec: Dict[str, Any]) -> List[Any]:
    t = rec.get("target") or {}
    return [rec.get("shape"), rec.get("family"), rec.get("config_tag") or rec.get("variant"),
            _f(rec.get("surface_rms")), _f(rec.get("surface_max")),
            _f(rec.get("normal_mean_deg"), 2), _f(rec.get("curvature_proxy_mean_abs_error"), 3),
            _i(rec.get("zlib_bytes")), _i(rec.get("raw_bytes")),
            _f(rec.get("cpu_eval_us_per_point"), 2), _f(rec.get("fit_time_sec"), 2),
            _f(rec.get("field", {}).get("rmse"), 4) if isinstance(rec.get("field"), dict) else "N/A",
            _f(rec.get("topology", {}).get("occupancy_iou"), 3) if isinstance(rec.get("topology"), dict) else "N/A",
            "yes" if t.get("passed") else "no",
            ", ".join(rec.get("flags") or []) or "—"]


SURFACE_HEADERS = ["shape", "family", "config", "test RMS", "test max", "normal mean°",
                   "curvature err", "zlib B", "raw B", "CPU µs/pt", "fit s",
                   "field RMSE", "topo IoU", "target", "flags"]


def _gpu_headers():
    return ["shape", "family", "tag", "eval ok", "eval ns/pt", "eval ms", "CPU/GPU max diff",
            "march/render ok", "march ms", "hit frac", "VGPR", "SGPR", "spill", "SPIR-V instr", "composite ns/pt", "note"]


def _gpu_row(g: Dict[str, Any]) -> List[Any]:
    return [g.get("shape"), g.get("family"), g.get("tag"), "yes" if g.get("eval_ok") else "no",
            _f(g.get("eval_ns_per_point"), 1), _f(g.get("eval_gpu_ms_median"), 4),
            _f(g.get("cpu_gpu_max_abs_diff"), 8), "yes" if g.get("march_ok") else "no",
            _f(g.get("march_gpu_ms_median"), 4), _f(g.get("march_hit_fraction"), 4),
            g.get("radv_eval_vgprs") if g.get("radv_eval_vgprs") is not None else "—",
            g.get("radv_eval_sgprs") if g.get("radv_eval_sgprs") is not None else "—",
            g.get("radv_eval_spilled_vgprs") if g.get("radv_eval_spilled_vgprs") is not None else "—",
            g.get("spv_instructions") if g.get("spv_instructions") is not None else "—",
            _f(g.get("composite_gpu_ns_per_point"), 1),
            (g.get("error") or g.get("ray_note") or "")[:70]]


def generate_results_md(results: Dict[str, Any], path) -> None:
    L: List[str] = []
    A = L.append
    proto = results["protocol"]; ds = results["dataset"]; ex = results["experiments"]
    ov = results["overall"]; abl = results["ablations"]
    shapes = ds["shape_names"]
    A("# Prompt 12 — Universal Geometric Representation Discovery")
    A("")
    A(f"Generated: `{results.get('generated_at')}` · schema `{results.get('schema')}` · "
      f"wall time `{_f(results.get('wall_sec'), 1)} s` · dataset hash `{ds.get('dataset_hash')}`.")
    A("")
    A("All numbers in this document are generated from `assets/prototypes/universal_geometry_results.json` "
      "(raw measured output of this run). Every family is fitted and evaluated on the same deterministic "
      "14-shape dataset with the same validation/test splits, target thresholds, storage accounting "
      "(complete serialized container + zlib-6), and hardware. Unsupported metrics are explicitly `N/A`.")
    A("")
    c = ov["counts"]
    fam_sum = {r["family"]: r for r in ov["family_summary_rows"]}
    A("## Executive summary")
    A("")
    A(f"- **Existing SDF baseline vs alternatives:** the USIR SDF baseline is the only family with "
      f"`{fam_sum.get('sdf_baseline', {}).get('val_pass_count')}/{c['shapes']}` validation and "
      f"`{fam_sum.get('sdf_baseline', {}).get('test_pass_count')}/{c['shapes']}` test target passes; "
      f"mean test surface RMS `{_f(fam_sum.get('sdf_baseline', {}).get('mean_test_surface_rms'))}`, "
      f"mean complete zlib size `{_i(fam_sum.get('sdf_baseline', {}).get('mean_zlib_bytes'))} B`.")
    A(f"- **Answer to \"does SDF remain optimal?\"** SDF remains the lowest validation-feasible byte "
      f"representative on `{c['sdf_optimal_validation_bytes']}/{c['shapes']}` shapes and remains on the "
      f"test error–size Pareto front on `{c['sdf_pareto_optimal_test']}/{c['shapes']}` shapes. "
      f"Non-SDF families beat its validation-feasible byte count on `{c['non_sdf_validation_bytes_better']}/{c['shapes']}` "
      f"shapes (mostly analytically decomposable or smooth/periodic shapes) and beat its test RMS on "
      f"`{c['non_sdf_better_test_rms']}/{c['shapes']}` shapes. The answer is representation-dependent, "
      "not a universal replacement.")
    A(f"- **Winners by validation-target + minimum bytes:** `{ov['winner_counts']}`.")
    A(f"- **Best non-SDF byte family:** `{min([r for r in ov['family_summary_rows'] if r['family'] != 'sdf_baseline'], key=lambda r: r['mean_zlib_bytes'])['family']}`; "
      f"**best non-SDF mean test-RMS family:** `{min([r for r in ov['family_summary_rows'] if r['family'] != 'sdf_baseline' and r['mean_test_surface_rms'] is not None], key=lambda r: r['mean_test_surface_rms'])['family']}`.")
    e11 = ex["joint_representation_and_compression"]["summary"]
    A(f"- **Joint optimization:** validation-selected joint family/precision/dictionary search "
      f"selected `{dict(e11['selected_families'])}` across shapes; total zlib bytes saved versus best "
      f"FP32 base model `{_i(e11['total_bytes_saved_vs_fp32_best_base'])} B`.")
    A(f"- **Actual GPU execution:** {len(abl['gpu_representative_rows'])} representative rows measured "
      f"through Vulkan/SPIR-V on `{proto['hardware']['vulkan_device']}`; CPU↔GPU evaluation matches to "
      f"the reported max absolute differences (see GPU table). Sparse volumetric and parametric patch "
      "evaluation are much more expensive than compact field/primitive kernels on this hardware.")
    A("- **Honest negative results:** sparse occupancy is large and slow at these budgets; patch "
      "representations have large seam/normal errors and are surface-only; structural programs fail "
      "on organic/repeated complex detail; several rational/compact-RBF variants exhibit validation→test "
      "generalization gaps. Details in every experiment and in the limitations section.")
    A("")

    # Protocol
    A("## 1. Shared benchmark protocol")
    A("")
    A(f"- **Dataset:** `{ds['schema']}`, `{ds['shape_count']}` shapes, deterministic hash `{ds['dataset_hash']}`, "
      f"topology grid `{ds['topology_grid_n']}^3`, identical splits for every algorithm.")
    A(f"- **Targets:** surface RMS ≤ `{proto['targets']['surface_rms']}`, surface max ≤ `{proto['targets']['surface_max']}`.")
    A(f"- **Surface deviation:** {proto['surface_error_definition']}")
    A("- **Field error:** " + proto["field_error_definition"])
    A("- **Topology:** " + proto["topology_definition"])
    A(f"- **Selection rule:** {proto['selection_rule']} — {proto['split_separation']}.")
    A(f"- **CPU timing:** {proto['cpu_timing']}")
    A("- **GPU protocol:** " + "; ".join(f"{k}={v}" for k, v in proto["gpu_protocol"].items() if k != "usir_const_profile_limit"))
    A(f"- **USIR profile note:** {proto['gpu_protocol'].get('usir_const_profile_limit')}")
    A(f"- **Hardware:** `{proto['hardware']}`")
    A(f"- **Production isolation:** {proto['production_isolation']}. Production baseline hash: "
      f"`{results.get('production_baseline_hashes', {}).get('combined_sha256')}` "
      f"({results.get('production_baseline_hashes', {}).get('file_count')} files).")
    A("")

    # Dataset table
    A("## 2. Dataset coverage")
    A("")
    rows = []
    for sh in shapes:
        x = ds["shapes"][sh]
        rows.append([sh, x.get("category"), ", ".join(x.get("tags") or []),
                     _f(x.get("features", {}).get("components"), 0),
                     _f(x.get("features", {}).get("cavities"), 0),
                     _f(x.get("features", {}).get("high_freq_energy_fraction"), 3),
                     x.get("reference_topology_counts", {}).get("components", "—"),
                     x.get("reference_topology_counts", {}).get("cavities", "—")])
    L += _table(["shape", "category", "tags", "feat comp", "feat cav", "high-freq frac",
                 "ref test comp", "ref test cav"], rows)
    A("")
    A(f"Category counts: `{ds.get('category_counts')}`. Coverage includes organic (`rabbit`), mechanical "
      "(`mechanical_assembly`, `sharp_box`), aircraft (`aircraft_assembly`), vehicle (`vehicle`), "
      "architecture (`repeated_architecture`), terrain (`terrain`), smooth analytic (`sphere`, `torus`), "
      "thin/high-curvature (`thin_concavity`, `curved_ripple`), repeated structures (`repeated_structures`), "
      "complex topology/cavities (`hollow_shell`, `disconnected_parts`) and mixed smooth/detailed shapes.")
    A("")

    # Capabilities
    A("## 3. Representation families and capabilities")
    A("")
    caps: Dict[str, Dict[str, Any]] = {}
    for block in ex.values():
        for r in block.get("rows", []):
            if isinstance(r, dict) and r.get("family") and r.get("capabilities") and r["family"] not in caps:
                caps[r["family"]] = r["capabilities"]
    cap_rows = []
    for fam in (["sdf_baseline", "polynomial_implicit", "rational_implicit", "fourier_spectral",
                 "compact_rbf", "local_hermite", "sparse_volumetric", "parametric_patches",
                 "structural_program", "hybrid", "adaptive_region_selection"]):
        cp = caps.get(fam, {})
        cap_rows.append([fam, FAMILY_LABELS.get(fam, fam), cp.get("field_query"), cp.get("surface_query"),
                         cp.get("gradient"), cp.get("topology"), cp.get("exact_sdf"),
                         str(cp.get("semantics", ""))[:120]])
    L += _table(["family", "label", "field query", "surface query", "gradient", "topology", "exact SDF", "semantics/capability note"], cap_rows)
    A("")
    A("Field families are zero-set/signed-field approximations and are **not** assumed to be distance fields "
      "(only the SDF baseline carries distance-field semantics). Surface-only families (`parametric_patches`, "
      "adaptive mixed regions) expose no global field/topology query and report field/topology as `N/A`.")
    A("")
    A("### Overall family summary (selected validation representative per shape, full test evaluation)")
    A("")
    rows = []
    for r in ov["family_summary_rows"]:
        rows.append([r["family"], r["shapes"], _f(r["mean_test_surface_rms"]), _f(r["mean_test_surface_max"]),
                     _f(r["mean_test_normal_deg"], 2), _i(r["mean_zlib_bytes"]), _i(r["mean_raw_bytes"]),
                     _f(r["mean_cpu_us"], 2), f"{r['val_pass_count']}/{r['shapes']}", f"{r['test_pass_count']}/{r['shapes']}"])
    L += _table(["family", "shapes", "mean test RMS", "mean test max", "mean normal°", "mean zlib B",
                 "mean raw B", "mean CPU µs/pt", "val pass", "test pass"], rows)
    A("")

    # E1 existing SDF baseline
    e = ex["existing_sdf_baseline"]
    A("## 4. Experiment E1 — Existing SDF baseline")
    A("")
    if isinstance(e["protocol"], dict):
        A("```json"); A(json.dumps(e["protocol"], indent=2)); A("```")
    else:
        A(e["protocol"])
    A("")
    L += _table(SURFACE_HEADERS, [_row(r) for r in e["rows"]])
    A("")
    A(f"Summary: `{e['summary']}`")
    A("")
    A("GPU representative rows for the baseline:")
    A("")
    L += _table(_gpu_headers(), [_gpu_row(g) for g in e.get("gpu_rows", [])])
    A("")

    # E2 implicit
    e = ex["general_implicit_functions"]
    A("## 5. Experiment E2 — General implicit functions")
    A("")
    if isinstance(e["protocol"], dict):
        A("```json"); A(json.dumps(e["protocol"], indent=2)); A("```")
    else:
        A(e["protocol"])
    A("")
    A(e["distance_field_distinction"])
    A("")
    L += _table(SURFACE_HEADERS, [_row(r) for r in e["rows"]])
    A("")
    A("Per-family summary:")
    A("")
    rows = []
    for fam, s in e["summary"].items():
        rows.append([fam, s["shapes"], s["val_pass_count"], s["test_pass_count"], _f(s["mean_test_rms"]),
                     _i(s["mean_zlib_bytes"]), _f(s["mean_cpu_us"], 2), s["topology_exact_count"], s["semantics"]])
    L += _table(["family", "shapes", "val pass", "test pass", "mean test RMS", "mean zlib B",
                 "mean CPU µs/pt", "topology exact", "semantics"], rows)
    A("")
    A("### GPU execution (E2 families)")
    A("")
    L += _table(_gpu_headers(), [_gpu_row(g) for g in e.get("gpu_rows", [])])
    A("")

    # E3 patches
    e = ex["parametric_patch_representations"]
    A("## 6. Experiment E3 — Parametric patch representations")
    A("")
    if isinstance(e["protocol"], dict):
        A("```json"); A(json.dumps(e["protocol"], indent=2)); A("```")
    else:
        A(e["protocol"])
    A("")
    A(f"**Critical note:** {e['summary'].get('critical_note')}")
    A("")
    rows = []
    for r in e["rows"]:
        sm = r.get("seam_metrics") or {}
        rows.append([r["shape"], r["config_tag"], r.get("patches"), r.get("degree"),
                     _f(r.get("surface_rms")), _f(r.get("surface_max")), _f(r.get("normal_mean_deg"), 1),
                     _f(r.get("coverage_fraction"), 3), _f(sm.get("seam_gap_rms")), _f(sm.get("seam_gap_max")),
                     _f(sm.get("seam_normal_deg_mean"), 1), _f(sm.get("seam_normal_deg_max"), 1),
                     _i(r.get("zlib_bytes")), _i(r.get("raw_bytes")), _f(r.get("cpu_eval_us_per_point"), 1),
                     "yes" if (r.get("target") or {}).get("passed") else "no"])
    L += _table(["shape", "config", "patches", "deg", "test RMS", "test max", "normal°", "coverage",
                 "seam gap RMS", "seam gap max", "seam normal mean°", "seam normal max°", "zlib B", "raw B",
                 "CPU µs/pt", "target"], rows)
    A("")
    A(f"Summary: `{e['summary']}`")
    A("")
    A("Patch GPU path: custom Bezier evaluation kernel and tessellated ray–triangle intersection (not SDF ray marching):")
    A("")
    L += _table(_gpu_headers(), [_gpu_row(g) for g in e.get("gpu_rows", [])])
    A("")

    # E4 polynomial & local differential
    e = ex["polynomial_and_local_differential"]
    A("## 7. Experiment E4 — Polynomial and local differential representations")
    A("")
    if isinstance(e["protocol"], dict):
        A("```json"); A(json.dumps(e["protocol"], indent=2)); A("```")
    else:
        A(e["protocol"])
    A("")
    L += _table(SURFACE_HEADERS, [_row(r) for r in e["rows"]])
    A("")
    rows = []
    for fam, s in e["summary"].items():
        rows.append([fam, s["shapes"], s["val_pass_count"], s["test_pass_count"], _f(s["mean_test_rms"]),
                     _f(s["mean_normal_deg"], 2), _f(s["mean_curvature_error"], 4), _i(s["mean_zlib_bytes"]),
                     _f(s["mean_cpu_us"], 2)])
    L += _table(["family", "shapes", "val pass", "test pass", "mean test RMS", "mean normal°",
                 "mean curvature err", "mean zlib B", "mean CPU µs/pt"], rows)
    A("")
    A("### GPU execution (E4 families)")
    A("")
    L += _table(_gpu_headers(), [_gpu_row(g) for g in e.get("gpu_rows", [])])
    A("")

    # E5 sparse
    e = ex["sparse_volumetric_representations"]
    A("## 8. Experiment E5 — Sparse volumetric representations")
    A("")
    if isinstance(e["protocol"], dict):
        A("```json"); A(json.dumps(e["protocol"], indent=2)); A("```")
    else:
        A(e["protocol"])
    A("")
    rows = []
    for r in e["rows"]:
        o = r.get("octree") or {}
        rows.append([r["shape"], r["config_tag"], o.get("max_depth"), o.get("leaves"), o.get("surface_leaves"),
                     o.get("inside_leaves"), o.get("outside_leaves"), _f(r.get("surface_rms")),
                     _f(r.get("surface_max")), _f(r.get("normal_mean_deg"), 1), _i(r.get("zlib_bytes")),
                     _i(r.get("raw_bytes")), _f(r.get("cpu_eval_us_per_point"), 1),
                     "yes" if (r.get("target") or {}).get("passed") else "no", ", ".join(r.get("flags") or [])])
    L += _table(["shape", "config", "max depth", "leaves", "surface leaves", "inside", "outside", "test RMS",
                 "test max", "normal°", "zlib B", "raw B", "CPU µs/pt", "target", "flags"], rows)
    A("")
    A(f"Summary & negative-result note: `{e['summary']}`")
    A("")
    A("### GPU execution (E5)")
    A("")
    L += _table(_gpu_headers(), [_gpu_row(g) for g in e.get("gpu_rows", [])])
    A("")

    # E6 structural
    e = ex["structural_geometric_programs"]
    A("## 9. Experiment E6 — Structural geometric programs")
    A("")
    if isinstance(e["protocol"], dict):
        A("```json"); A(json.dumps(e["protocol"], indent=2)); A("```")
    else:
        A(e["protocol"])
    A("")
    rows = []
    for r in e["rows"]:
        p = r.get("program") or {}
        rows.append([r["shape"], r["config_tag"], p.get("primitives"), p.get("program_nodes"),
                     ",".join(p.get("combine_ops") or []), ",".join(p.get("symmetry_planes_detected") or []),
                     _f(r.get("surface_rms")), _f(r.get("surface_max")), _f(r.get("normal_mean_deg"), 1),
                     _f(r.get("field", {}).get("rmse"), 4) if isinstance(r.get("field"), dict) else "N/A",
                     _f(r.get("topology", {}).get("occupancy_iou"), 3) if isinstance(r.get("topology"), dict) else "N/A",
                     _i(r.get("zlib_bytes")), _i(r.get("raw_bytes")), _f(r.get("cpu_eval_us_per_point"), 2),
                     "yes" if (r.get("target") or {}).get("passed") else "no",
                     "FALLBACK" if p.get("fallback") else (p.get("error") or "")])
    L += _table(["shape", "config", "prims", "program nodes", "combine ops", "field symmetry axes",
                 "test RMS", "test max", "normal°", "field RMSE", "topo IoU", "zlib B", "raw B",
                 "CPU µs/pt", "target", "note"], rows)
    A("")
    A(f"Summary: `{e['summary']}`")
    A("")
    A("### GPU execution (E6)")
    A("")
    L += _table(_gpu_headers(), [_gpu_row(g) for g in e.get("gpu_rows", [])])
    A("")

    # E7 hybrid
    e = ex["hybrid_representations"]
    A("## 10. Experiment E7 — Hybrid representations")
    A("")
    if isinstance(e["protocol"], dict):
        A("```json"); A(json.dumps(e["protocol"], indent=2)); A("```")
    else:
        A(e["protocol"])
    A("")
    rows = []
    for r in e["rows"]:
        rows.append([r["shape"], r["config_tag"], r.get("base_family"), _f(r.get("base_test_rms")),
                     _f(r.get("surface_rms")), _f(r.get("rms_improvement_vs_base")),
                     _i(r.get("base_zlib_bytes")), _i(r.get("zlib_bytes")), _i(r.get("bytes_increase_vs_base")),
                     _f(r.get("normal_mean_deg"), 1), _f(r.get("cpu_eval_us_per_point"), 2),
                     "yes" if (r.get("target") or {}).get("passed") else "no", ", ".join(r.get("flags") or [])])
    L += _table(["shape", "config", "base family", "base RMS", "hybrid RMS", "RMS improvement",
                 "base zlib B", "hybrid zlib B", "byte increase", "normal°", "CPU µs/pt", "target", "flags"], rows)
    A("")
    A(f"Summary: `{e['summary']}`")
    A("")
    A("### GPU execution (E7)")
    A("")
    L += _table(_gpu_headers(), [_gpu_row(g) for g in e.get("gpu_rows", [])])
    A("")

    # E8 decomposition
    e = ex["automatic_region_decomposition"]
    A("## 11. Experiment E8 — Automatic region decomposition")
    A("")
    if isinstance(e["protocol"], dict):
        A("```json"); A(json.dumps(e["protocol"], indent=2)); A("```")
    else:
        A(e["protocol"])
    A("")
    rows = []
    for r in e["rows"]:
        seg = r.get("segmentation") or {}
        ks = {x["k"]: x for x in seg.get("k_values", [])}
        k4 = ks.get(4, {})
        k6 = ks.get(6, {})
        k10 = ks.get(10, {})
        ad = {x["tag"]: x for x in r.get("adaptive_k_configs", [])}
        a4 = ad.get("adaptive_k4", {}); a6 = ad.get("adaptive_k6", {}); a10 = ad.get("adaptive_k10", {})
        rows.append([r["shape"], _f(seg.get("mean_curvature_proxy"), 2),
                     _f(k4.get("mean_normal_spread_deg"), 1), _f(k6.get("mean_normal_spread_deg"), 1),
                     _f(k10.get("mean_normal_spread_deg"), 1),
                     _f(a4.get("test_rms")), _i(a4.get("zlib_bytes")),
                     _f(a6.get("test_rms")), _i(a6.get("zlib_bytes")),
                     _f(a10.get("test_rms")), _i(a10.get("zlib_bytes")),
                     str(a6.get("selection_counts"))])
    L += _table(["shape", "mean curv proxy", "normal spread k4°", "k6°", "k10°",
                 "adapt k4 test RMS", "k4 zlib B", "k6 RMS", "k6 B", "k10 RMS", "k10 B", "k6 selections"], rows)
    A("")
    A(f"Summary: `{e['summary']}`")
    A("")
    A("Composite GPU timings (actual per-region Vulkan kernels weighted by held-out query share):")
    A("")
    L += _table(_gpu_headers(), [_gpu_row(g) for g in e.get("gpu_rows", [])])
    A("")

    # E9 adaptive selection
    e = ex["adaptive_representation_selection"]
    A("## 12. Experiment E9 — Adaptive representation selection")
    A("")
    if isinstance(e["protocol"], dict):
        A("```json"); A(json.dumps(e["protocol"], indent=2)); A("```")
    else:
        A(e["protocol"])
    A("")
    rows = []
    for r in e["rows"]:
        rp = r.get("region_planner") or {}; b = r.get("boundary") or {}; u = r.get("best_uniform_single_family") or {}
        gr = r.get("gpu_representative") or {}
        rows.append([r["shape"], rp.get("regions"), str(rp.get("selection_counts")),
                     _f(r.get("surface_rms")), _f(r.get("surface_max")), _f(r.get("normal_mean_deg"), 1),
                     _i(r.get("zlib_bytes")), _f(u.get("test_rms")), u.get("family"), _i(u.get("test_bytes")),
                     _i(r.get("bytes_saved_vs_best_uniform")), _f(b.get("boundary_surface_rms")),
                     b.get("boundary_points"), _f(b.get("boundary_normal_mean_deg"), 1),
                     _f(gr.get("composite_gpu_ns_per_point") or gr.get("eval_ns_per_point"), 1),
                     "yes" if (r.get("target") or {}).get("passed") else "no"])
    L += _table(["shape", "regions", "selected candidates", "test RMS", "test max", "normal°", "zlib B",
                 "best uniform test RMS", "best uniform family", "best uniform B", "bytes saved vs uniform",
                 "boundary RMS", "boundary pts", "boundary normal°", "composite GPU ns/pt", "target"], rows)
    A("")
    A(f"Summary: `{e['summary']}`")
    A("")
    A("### GPU execution (E9 adaptive planners, composite = sum of actual per-region kernels weighted by query share)")
    A("")
    L += _table(_gpu_headers(), [_gpu_row(g) for g in e.get("gpu_rows", [])])
    A("")

    # E10 LOD
    e = ex["representation_specific_lod"]
    A("## 13. Experiment E10 — Representation-specific LOD")
    A("")
    if isinstance(e["protocol"], dict):
        A("```json"); A(json.dumps(e["protocol"], indent=2)); A("```")
    else:
        A(e["protocol"])
    A("")
    A(f"**Note:** {e['notes']}")
    A("")
    rows = []
    for fam, s in e["summary"].items():
        lv_rows = []
        for ls in s["level_summary"]:
            lv_rows.append(f"L{ls['level']}: rms {_f(ls['mean_test_rms'])}, {_i(ls['mean_zlib_bytes'])}B, pass {ls['test_pass_count']}/{ls['shapes']}, topo {ls['topology_exact_count']}/{ls['topology_checked']}, seam {_f(ls.get('mean_seam_gap_rms'))}, sil {_f(ls.get('mean_silhouette_iou_prev'), 3)}")
        rows.append([fam, s["levels"], _f(s["error_improvement_rate"], 2), _f(s["storage_increase_rate"], 2),
                     f"{s['topology_change_count']}/{s['topology_checked_transitions']}",
                     _f(s["mean_silhouette_iou_prev"], 3), s["gpu_levels_measured"],
                     _f(s["mean_gpu_eval_ns"], 1), _f(s["mean_gpu_march_ms"], 4), " ; ".join(lv_rows)])
    L += _table(["family", "levels", "RMS improves rate", "storage increases rate", "topology changes",
                 "mean silhouette IoU", "GPU levels", "GPU eval ns/pt", "GPU march/ray ms", "level summary"], rows)
    A("")
    A("LOD transition-by-transition rows (valid/test deltas, topology changes, seam delta, silhouette IoU):")
    A("")
    rows = []
    for t in e["transitions"]:
        rows.append([t["shape"], t["family"], f"L{t['from_level']}→L{t['to_level']}", _f(t.get("test_rms_delta")),
                     _i(t.get("zlib_bytes_delta")) if t.get("zlib_bytes_delta") is not None else "—",
                     t.get("rms_improves_or_equal"), t.get("storage_increases_or_equal"),
                     t.get("topology_changed"), _f(t.get("seam_gap_delta")), _f(t.get("silhouette_iou_prev"), 3)])
    L += _table(["shape", "family", "transition", "test RMS delta", "bytes delta", "RMS improves", "storage increases",
                 "topology changed", "seam gap delta", "silhouette IoU"], rows)
    A("")
    A("GPU LOD measurements (actual Vulkan kernels; patch uses ray–triangle intersection):")
    A("")
    L += _table(_gpu_headers(), [_gpu_row(g) for g in e.get("gpu_rows", [])])
    A("")

    # E11 joint
    e = ex["joint_representation_and_compression"]
    A("## 14. Experiment E11 — Joint representation + compression optimization")
    A("")
    if isinstance(e["protocol"], dict):
        A("```json"); A(json.dumps(e["protocol"], indent=2)); A("```")
    else:
        A(e["protocol"])
    A("")
    rows = []
    for sh, v in e["rows"].items():
        sel = v["selected"]; fs = v["full_selected"]; bb = v["best_base_fp32"]
        rows.append([sh, v["selected_key"], sel["family"], sel["precision"],
                     _f(fs["surface"]["rms"]), _f(fs["surface"]["max"]),
                     _i(fs["storage"]["zlib_bytes"]), _i(fs["storage"]["raw_bytes"]),
                     "yes" if fs["target"]["passed"] else "no",
                     bb["key"], bb["family"], _f(bb["test"]["surface_rms"]), _i(bb["test"]["zlib_bytes"]),
                     _i(v["bytes_saved_vs_fp32_base"]), v["candidate_count"], ", ".join(x["key"] for x in v["pareto_front_test"])])
    L += _table(["shape", "selected key", "family", "precision", "test RMS", "test max", "zlib B", "raw B",
                 "test target", "best FP32 base key", "base family", "base test RMS", "base zlib B",
                 "bytes saved vs base", "candidates", "test Pareto front keys"], rows)
    A("")
    A(f"Summary: `{e['summary']}`")
    A("")
    A("### Weighted/family precision quantization ablation")
    A("")
    qs = e["quantization_ablation"]["summary"]
    A(f"Summary: rows `{qs.get('rows')}`, ok `{qs.get('ok')}`, mean byte reduction fraction `{_f(qs.get('mean_bytes_reduction_fraction'), 3)}`, "
      f"mean validation RMS increase `{_f(qs.get('mean_val_rms_increase'), 5)}`, validation-pass retention `{qs.get('pass_retention_count')}/{qs.get('base_pass_count')}`.")
    A("")
    rows = []
    for r in e["quantization_ablation"]["rows"]:
        if "error" in r:
            rows.append([r["shape"], r["family"], r.get("base_tag"), r.get("precision"), "ERROR", r["error"]])
        else:
            rows.append([r["shape"], r["family"], r["base_tag"], r["precision"], _f(r["base_test_rms"]),
                         _f(r["quant_test_rms"]), _i(r["base_zlib_bytes"]), _i(r["quant_zlib_bytes"]),
                         _f(r["bytes_reduction_fraction"], 3), _f(r["base_val_rms"]), _f(r["quant_val_rms"]),
                         r["base_val_passed"], r["quant_val_passed"]])
    L += _table(["shape", "family", "base config", "precision", "base test RMS", "quant test RMS",
                 "base zlib B", "quant zlib B", "byte reduction", "base val RMS", "quant val RMS",
                 "base val pass", "quant val pass"], rows[:80])
    if len(e["quantization_ablation"]["rows"]) > 80:
        A("")
        A(f"({len(e['quantization_ablation']['rows']) - 80} additional rows are in the raw JSON.)")
    A("")
    A("### Shared patch template dictionary")
    A("")
    d = e["shared_dictionary"]
    A(f"Available `{d.get('available')}`, K `{d.get('K')}`, degree `{d.get('degree')}`, dictionary zlib bytes "
      f"`{_i(d.get('dictionary_zlib_bytes'))}`, encoded shapes `{d.get('shapes_encoded')}`, "
      f"dataset patch16 FP32 total `{_i(d.get('dataset_patch16_fp32_total_bytes'))} B` vs shared dictionary total "
      f"`{_i(d.get('dataset_patch16_shared_dictionary_total_bytes'))} B`, saved `{_i(d.get('dataset_total_bytes_saved'))} B` "
      f"({_f((d.get('dataset_total_saving_fraction') or 0) * 100, 1)}%).")
    A("")
    rows = []
    for v in d.get("variants", []):
        rows.append([v["shape"], v["base_tag"], _i(v["fp32_zlib_bytes"]), _f(v["fp32_rms"]),
                     _i(v["dict_standalone_zlib_bytes"]), _i(v["dict_shared_zlib_bytes"]),
                     _f(v["dict_amortized_dataset_bytes"], 1), _f(v["dict_rms"]),
                     _f(v["control_max_abs_error"], 5)])
    L += _table(["shape", "base patch", "FP32 zlib B", "FP32 RMS", "dict standalone B", "dict shared B",
                 "dict amortized B", "dict RMS", "max control error"], rows)
    A("")
    A("GPU measurements for selected joint finalists:")
    A("")
    L += _table(_gpu_headers(), [_gpu_row(g["result"]) for g in e.get("gpu_rows", [])])
    A("")

    # GPU summary already included; conversion
    A("## 15. Conversion methods and limitations")
    A("")
    A("### Conversion taxonomy")
    A("")
    conv = results["conversion"]
    rows = [[t["source"], t["target"], t["class"], "yes" if t.get("exact") else "no", t["notes"]] for t in conv["taxonomy"]]
    L += _table(["source", "target", "class", "exact", "notes"], rows)
    A("")
    A("### Implicit field ↔ triangle mesh round-trip audit")
    A("")
    A(conv["protocol"]["mesh_sdf_roundtrip"])
    A("")
    rows = []
    for sh, v in conv["mesh_sdf_roundtrip"].items():
        m = v["mesh"]
        rows.append([sh, v["grid_n"], m.get("vertices"), m.get("triangles"), m.get("watertight"),
                     m.get("boundary_edges"), m.get("nonmanifold_edges"), m.get("euler_characteristic"),
                     _f(m.get("volume"), 4), _f(v.get("vertex_reference_field_abs_rms"), 5),
                     _f(v.get("vertex_reference_field_abs_max"), 4), _f(v.get("distance_vs_field_abs_diff_mean"), 5),
                     _f(v.get("distance_vs_field_abs_diff_max"), 4)])
    L += _table(["shape", "grid n", "verts", "tris", "watertight", "boundary edges", "nonmanifold edges",
                 "Euler χ", "volume", "vertex |ref field| RMS", "vertex |ref field| max",
                 "mesh-dist vs |field| mean", "mesh-dist vs |field| max"], rows)
    A("")
    A("### Fitted-model zero-set mesh export")
    A("")
    A(conv["protocol"].get("fitted_model_mesh_export") or "")
    A("")
    rows = []
    for v in conv.get("fitted_model_mesh_export", []):
        if "error" in v:
            rows.append([v["shape"], v["family"], "ERROR", v["error"], "", "", "", "", ""])
        else:
            m = v.get("mesh") or {}
            rows.append([v["shape"], v["family"], v.get("tag"), m.get("triangles"), m.get("watertight"),
                         v.get("model_field_nonfinite_grid_nodes"), _f(v.get("vertices_reference_abs_field_rms"), 5),
                         _f(v.get("vertices_reference_abs_field_max"), 4), _f(v.get("bbox", {}).get("min", [None])[0]) if v.get("bbox") else "—"])
    L += _table(["shape", "family", "config", "triangles", "watertight", "nonfinite grid nodes",
                 "vertex |ref field| RMS", "vertex |ref field| max", "bbox min x"], rows)
    A("")

    # Ablations
    A("## 16. Ablations and configuration sweeps")
    A("")
    A("### All configuration-sweep rows (mean over fitted shapes)")
    A("")
    rows = []
    for r in abl["config_sweep_all_tags"]:
        rows.append([r["family"], r["tag"], r["shapes_fitted"], _f(r["val_surface_rms_mean"]), _f(r["test_surface_rms_mean"]),
                     _f(r["test_surface_max_mean"]), _f(r["normal_mean_deg_mean"], 1), _i(r["zlib_bytes_mean"]),
                     _f(r["cpu_eval_us_mean"], 2), _f(r["fit_sec_mean"], 2), f"{r['val_pass_count']}/{r['shapes_fitted']}",
                     f"{r['test_pass_count']}/{r['shapes_fitted']}"])
    L += _table(["family", "tag", "shapes", "mean val RMS", "mean test RMS", "mean test max", "mean normal°",
                 "mean zlib B", "mean CPU µs/pt", "mean fit s", "val pass", "test pass"], rows)
    A("")
    A("### Hybrid vs base ablation")
    A("")
    rows = [[h["hybrid"], h["base_config"], _f(h["base_mean_test_rms"]), _f(h["hybrid_mean_test_rms"]),
             _i(h["base_mean_zlib_bytes"]), _i(h["hybrid_mean_zlib_bytes"]), h["base_test_pass"], h["hybrid_test_pass"]]
            for h in abl["hybrid_base_vs_hybrid"]]
    L += _table(["hybrid", "base config", "base mean test RMS", "hybrid mean test RMS", "base mean B", "hybrid mean B",
                 "base test pass", "hybrid test pass"], rows)
    A("")
    A("### Adaptive planner k ablation")
    A("")
    rows = [[a["tag"], a["k"], _f(a["mean_val_rms"]), _f(a["mean_test_rms"]), _i(a["mean_zlib_bytes"]),
             a["val_pass_count"], a["test_pass_count"], _f(a["mean_cpu_us"], 2), str(a["selection_counts"]),
             f"{a['target_met_regions']}/{a['regions_total']}"] for a in abl["adaptive_planner_k_ablation"]]
    L += _table(["tag", "k", "mean val RMS", "mean test RMS", "mean zlib B", "val pass", "test pass",
                 "mean CPU µs/pt", "selection counts", "regions meeting target"], rows)
    A("")
    A("### Patch, structural, sparse and local-Hermite configuration ablations")
    A("")
    for key, label in (("patch_config_ablation", "Patch"), ("structural_config_ablation", "Structural"),
                       ("sparse_depth_ablation", "Sparse octree"), ("local_hermite_ablation", "Local Hermite")):
        A(f"**{label}:**")
        A("")
        rows = [[r["tag"], _f(r["val_surface_rms_mean"]), _f(r["test_surface_rms_mean"]), _f(r["test_surface_max_mean"]),
                 _i(r["zlib_bytes_mean"]), _f(r["cpu_eval_us_mean"], 2), f"{r['val_pass_count']}/{r['shapes_fitted']}",
                 f"{r['test_pass_count']}/{r['shapes_fitted']}"] for r in abl[key]]
        L += _table(["tag", "mean val RMS", "mean test RMS", "mean test max", "mean zlib B", "mean CPU µs/pt",
                     "val pass", "test pass"], rows)
        A("")

    # Prompt 11 integration
    ri = results["research_intelligence_integration"]
    A("## 17. Research-intelligence integration (Prompt 11 framework)")
    A("")
    A(f"- **Prompt 11 artifact read:** `{ri.get('prompt11_artifact')}`")
    A(f"- **Isolation:** {ri['isolation']}")
    A(f"- **Registry handoff:** {ri['representation_registry_handoff']}")
    A("- **Ranking constraints:** " + "; ".join(ri["ranking_constraints"]))
    A(f"- **Candidate-discovery extension:** {ri['candidate_discovery_extension']}")
    A("")
    rows = [[x["family"], x["role"], x.get("capabilities", ""), x.get("caveat")] for x in ri["recommended_prompt11_catalogue_entries"]]
    L += _table(["family", "role", "capabilities", "caveat"], rows)
    A("")

    # Recommendations
    A("## 18. Evidence-based production recommendations")
    A("")
    for i, r in enumerate(results.get("recommendations", []), 1):
        A(f"{i}. **{r['recommendation']}**")
        A(f"   - evidence: `{r.get('evidence')}`")
    A("")

    # Limitations
    A("## 19. Limitations and negative results")
    A("")
    for x in results.get("limitations", []):
        A(f"- {x}")
    A("")

    # Reproducibility
    A("## 20. Reproduction")
    A("")
    A("```bash")
    A("PYTHONDONTWRITEBYTECODE=1 python3 tools/report_prototypes/universal_geometry/run_universal_geometry.py \\")
    A("  --out assets/prototypes/universal_geometry_results.json \\")
    A("  --results-md tools/report_prototypes/universal_geometry/RESULTS.md \\")
    A("  --figures-dir docs/report/figures/prototypes")
    A("```")
    A("")
    A(f"- Run wall time: `{_f(results.get('wall_sec'), 1)} s`; fit wall `{_f(results.get('fit_summary', {}).get('wall_sec'), 1)} s`; "
      f"GPU suite `{_f(results.get('gpu_suite_wall_sec'), 1)} s`; LOD `{_f(results.get('lod_wall_sec'), 1)} s`; "
      f"joint `{_f(results.get('joint_wall_sec'), 1)} s`.")
    A(f"- Failed fits recorded: `{len(results.get('fit_summary', {}).get('failed_fits', []))}`.")
    A("- Raw JSON: `assets/prototypes/universal_geometry_results.json`")
    A("- Figures: `docs/report/figures/prototypes/universal_geometry_*.png`")
    A("- Standalone report: `docs/report/universal_geometric_representation_discovery.tex` (PDF built by `scripts/build_individual_reports.sh`)")
    A("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")
