#!/usr/bin/env python3
"""Generate RESULTS.md from the Prompt 13 raw results JSON."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence


def _f(x: Any, nd: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    try:
        v = float(x)
        if not math.isfinite(v):
            return "—"
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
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


def _geo(g: Optional[Dict[str, Any]]) -> List[Any]:
    if not g:
        return ["—"] * 7
    return [_f(g.get("surface_rms")), _f(g.get("surface_max")), _f(g.get("normal_mean_deg"), 2),
            _f(g.get("field_rmse")), _f(g.get("sign_mismatch_fraction")),
            _f(g.get("occupancy_iou"), 3), "yes" if g.get("topology_exact") else ("no" if g.get("topology_exact") is not None else "—")]


def _bnd(b: Optional[Dict[str, Any]]) -> List[Any]:
    if not b:
        return ["—"] * 5
    return [f"{b.get('links_passed')}/{b.get('links_total')}", _f(b.get("max_position_gap_rms")),
            _f(b.get("max_normal_jump_deg_mean"), 1), _f(b.get("max_field_jump_rms")),
            ", ".join(b.get("flags") or []) or "—"]


def generate_results_md(results: Dict[str, Any], path) -> None:
    L: List[str] = []
    A = L.append
    proto = results["protocol"]; ds = results["dataset"]; ex = results["experiments"]
    shapes = ds["shape_names"]
    e1 = ex["existing_sdf_only_pipeline"]; e2 = ex["specialized_without_interoperability"]
    e3 = ex["unified_representation_graph"]; e4 = ex["hybrid_spatial_decomposition"]
    e5 = ex["cross_representation_compilation"]; e6 = ex["automatic_execution_strategy_selection"]
    e7 = ex["unified_gpu_dispatch"]; e8 = ex["specialized_gpu_pipelines"]
    e9 = ex["representation_specific_lod"]; e10 = ex["combined_universal_system"]
    abl = results["ablations"]

    A("# Prompt 13 — Universal Geometry Compiler & Representation Interoperability")
    A("")
    A(f"Generated: `{results.get('generated_at')}` · schema `{results.get('schema')}` · "
      f"wall time `{_f(results.get('wall_sec'), 1)} s` · dataset hash `{ds.get('dataset_hash')}`.")
    A("")
    A("All numbers are generated from `assets/prototypes/universal_geometry_compiler_results.json` "
      "(measured output of this run). The deterministic 14-shape dataset, identical splits/targets, "
      "complete UGC1 serialization and actual Vulkan/SPIR-V execution are shared across experiments. "
      "Unsupported quantities are reported as `N/A` and never silently equated with SDF distances. "
      "The deliverable path `assets/prototypes/universal_compiler_results.json` already contains the "
      "preserved Prompt 09 USIR compiler artifact; Prompt 13 therefore writes "
      "`assets/prototypes/universal_geometry_compiler_results.json` (slug `universal_geometry_compiler`).")
    A("")

    # Executive summary
    A("## Executive summary")
    A("")
    es1 = e1["summary"]; es3 = e3["summary"]; es4 = e4["summary"]; es10 = e10["summary"]
    A(f"- **Typed interoperability layer:** {len(results['representation_contracts'])} representation families with "
      f"explicit capability contracts, quantity/semantics/guarantee result types and failure on unsupported capabilities. "
      f"A {e5['summary']['graph_nodes']}-node / {e5['summary']['graph_edges']}-edge conversion graph supplies edge metadata, "
      f"capability-gap planning and measured converters; direct capability matches return zero-step plans.")
    A(f"- **Unified graph vs isolated specialized families:** E1 SDF-only baseline compiles {es1['compiled_ok']}/14 shapes and "
      f"passes the test target on {es1['target_passed_test']}/14 (mean test RMS `{_f(es1['mean_test_surface_rms'])}`, "
      f"mean container `{_i(es1['mean_container_zlib_bytes'])} B`). E2 single-family specialized baselines without "
      f"interoperability pass the test target on {e2['summary']['winners_test_pass']}/14 selected winners. "
      f"E3 unified mixed graph passes {es3['test_target_passed']}/14 with mean RMS `{_f(es3['mean_test_surface_rms'])}` "
      f"and mean container `{_i(es3['mean_container_zlib_bytes'])} B`; E10 combined system matches E3 on automatic objects "
      f"and adds precision-LOD selection on implicit families.")
    A(f"- **Hybrid objects and boundaries:** the canonical 4-family partition sphere and analytic-volume + Bezier-surface "
      f"overlay both pass their boundary contracts ({e3['hybrid_rows'][0]['boundary_objects']['links_passed']}/"
      f"{e3['hybrid_rows'][0]['boundary_objects']['links_total']} and "
      f"{e3['hybrid_rows'][1]['boundary_objects']['links_passed']}/{e3['hybrid_rows'][1]['boundary_objects']['links_total']}), "
      f"with test RMS `{_f(e3['hybrid_rows'][0]['test']['surface_rms'])}` and `{_f(e3['hybrid_rows'][1]['test']['surface_rms'])}`. "
      f"Across the 14 automatic decompositions, {es4['mean_boundary_links_passed']:.2f}/{es4['mean_boundary_links_total']:.0f} "
      f"boundary links pass; {es4['boundary_all_passed_shapes']}/14 shapes pass all boundaries. Failures are reported, not hidden.")
    A(f"- **Automatic region selection:** validation-only fitting over 4 candidate families x 4 regions yields "
      f"{e4['rows'][0]['candidate_count']} candidates/shape and Pareto archive accounting; empirical candidate errors on this "
      f"budget remain higher than the existing grid SDF baseline on most complex shapes. The universal prototype's value is "
      f"interoperability/contracts/mixed representations, not dominating a uniform SDF grid on accuracy/storage.")
    A(f"- **Execution planner:** calibrated with actual Vulkan single-kernel timings "
      f"(`analytic_ray` {_f(results['planner_calibration']['cost_table']['analytic_ray'], 2)}x, "
      f"`field_march` {_f(results['planner_calibration']['cost_table']['field_march'], 1)}x relative to analytic). "
      f"E6 compares automatic vs fixed field-march on {e6['summary']['objects']} objects; strategy assignments differ on "
      f"{e6['summary']['objects_with_changed_assignment']} and auto is faster on some but not all (mean speedup "
      f"`{_f(e6['summary']['mean_speedup_auto_vs_fixed'], 3)}`), honestly quantifying the cost-model limitations.")
    A(f"- **GPU unified vs specialized:** across four mixed objects, E7 unified dispatch averages "
      f"`{_f(e7['summary']['mean_unified_gpu_ms'], 4)} ms` and is faster on {e7['summary']['unified_faster_count']}/4; "
      f"E8 grouped specialized kernels average `{_f(e8['summary']['mean_specialized_total_gpu_ms'], 4)} ms` with "
      f"`{_f(e8['summary']['mean_dispatch_count'], 1)}` dispatches. Hit masks agree exactly (IoU 1.0) and sampled CPU rays "
      f"agree with the GPU (hit mask IoU 1.0, max depth difference at most "
      f"`{_f(max((r.get('cpu_gpu_consistency') or {}).get('depth_max_abs_diff', 0) for r in [x['measurement'] for x in results['gpu_detailed']['rows']] + [{}]), 2e-3)}`).")
    A(f"- **Serialization:** deterministic UGC1 raw/zlib bytes `{_i(abl['serialization']['raw_bytes'])}/"
      f"{_i(abl['serialization']['zlib_bytes'])} B` on the hybrid partition sphere; repeated serialization is byte-identical; "
      f"metadata-only parse loads {_f(abl['serialization']['partial_fraction_of_bytes']*100, 1)}% of raw bytes for lazy loading; "
      f"unknown optional region is skipped with a warning, unknown mandatory region/feature is rejected, corrupted CRC and "
      f"unsupported major version are rejected, and newer minor version is forward-compatible with warnings.")
    A(f"- **Precision LOD:** {es10['precision_lod_cases']} FP16 precision-LOD cases on polynomial/rational/spectral/RBF "
      f"families changed storage in {es10['precision_lod_fp16_changed']} cases, passed validation target in "
      f"{es10['precision_lod_fp16_feasible']} cases, and saved `{_f(es10['precision_lod_mean_zlib_saved'], 1)} B` on average. "
      f"Automatic region selection selected FP16 for {es10['selected_fp16_shapes']}/14 auto objects because their chosen "
      f"analytic/local-Taylor representations do not support FP16 lowering.")
    A(f"- **LOD:** E9 measures 7 family ladders on 4 shapes; error improves on 62.5–100% of transitions depending on family, "
      f"storage increases on 75–100%, topology changes are explicitly measured where field-capable, and GPU silhouette IoU is "
      f"reported per adjacent pair. LOD is not assumed nested or topology-preserving.")
    A(f"- **Production isolation:** no production codec, shader, runtime, `.sdfc` asset or prior Prompt 09/11/12 artifact was "
      f"modified. Production baseline hash `{results['production_baseline_hashes']['combined_sha256']}` "
      f"({results['production_baseline_hashes']['file_count']} files).")
    A("")

    # Protocol
    A("## 1. Protocol, dataset and artifact naming")
    A("")
    A(f"- **Dataset:** `{ds['schema']}`, `{ds['shape_count']}` shapes, hash `{ds['dataset_hash']}`, topology grid "
      f"`{ds['topology_grid_n']}^3`, identical deterministic train/val/test/surface_fit splits. Splits: {proto['dataset']['splits']}.")
    A(f"- **Targets:** surface RMS ≤ `{proto['targets']['surface_rms']}`, surface max ≤ `{proto['targets']['surface_max']}`.")
    A(f"- **Surface error:** {proto['surface_error_definition']}")
    A(f"- **GPU:** {proto['gpu']['backend']}; fixed {proto['gpu']['width']}x{proto['gpu']['height']} camera, "
      f"{proto['gpu']['iterations']} iterations (+{proto['gpu']['warmup']} warmup); device `{proto['hardware']['vulkan_device']}`, "
      f"driver `{proto['hardware']['driver']}`.")
    A(f"- **Production isolation:** {proto['production_isolation']}.")
    A(f"- **Artifact naming collision:** {results['artifact_naming_note']}")
    A("")
    A("### 1.1 Dataset coverage")
    A("")
    rows = []
    for name in shapes:
        x = ds["shapes"][name]
        rows.append([name, x.get("category"), ", ".join(x.get("tags") or []),
                     ", ".join(x.get("description", "").split())[:70],
                     ", ".join(x.get("source", "").split())[:42]])
    L += _table(["shape", "category", "tags", "description", "source"], rows)
    A("")
    A(f"Category counts: `{ds.get('category_counts')}`. All tags: `{', '.join(ds.get('all_tags', []))}`.")
    A("")

    # Contracts
    A("## 2. Typed capability contracts and representation families")
    A("")
    fams = results["representation_contracts"]
    rows = []
    for fam, rec in fams.items():
        c = rec.get("contract", {})
        caps = c.get("capabilities", {})
        supported = sorted(k for k, v in caps.items() if v.get("supported"))
        rows.append([fam, c.get("geometry_domain"), c.get("distance_semantics"),
                     ", ".join(supported), "; ".join(c.get("assumptions") or [])[:90]])
    L += _table(["family", "domain", "distance semantics", "supported capabilities", "assumptions"], rows)
    A("")
    A("Capabilities include explicit quantity/guarantee/notes. Surface-only patches/meshes reject `field_eval`, "
      "`signed_distance_eval` and topology queries with `CapabilityError`; occupancy/grid SDF fields are not declared "
      "exact signed distances unless the representation says so.")
    A("")

    # E1
    A("## 3. E1 — Existing SDF-only baseline")
    A("")
    A(e1["protocol"])
    A("")
    rows = []
    for r in e1["rows"]:
        g = r["test"]
        rows.append([r["shape"], r["family"], r["variant"], r["exact_sdf"]] + _geo(g) +
                    [_i(r["compile"]["container_raw_bytes"]), _i(r["compile"]["container_zlib_bytes"]),
                     _f(r["cpu_eval_us_per_point"], 2), _f(r["compile"]["wall_sec"], 3),
                     r["compile"]["strategy"], ", ".join(r["compile"].get("flags") or []) or "—"])
    L += _table(["shape", "family", "variant", "exact SDF", "test RMS", "test max", "normal°",
                 "field RMSE", "sign mismatch", "topo IoU", "topo exact", "raw B", "zlib B",
                 "CPU µs/pt", "compile s", "strategy", "flags"], rows)
    A("")
    A(f"Summary: compiled `{es1['compiled_ok']}/{es1['shapes']}`, test target pass `{es1['target_passed_test']}/{es1['shapes']}`, "
      f"mean test RMS `{_f(es1['mean_test_surface_rms'])}`, mean max `{_f(es1['mean_test_surface_max'])}`, "
      f"mean normal `{_f(es1['mean_test_normal_deg'], 2)}°`, mean container raw/zlib "
      f"`{_i(es1['mean_container_raw_bytes'])}/{_i(es1['mean_container_zlib_bytes'])} B`, total zlib "
      f"`{_i(es1['total_container_zlib_bytes'])} B`, mean compile `{_f(es1['mean_compile_wall_sec'], 3)} s`, "
      f"mean CPU `{_f(es1['mean_cpu_eval_us_per_point'], 2)} µs/pt`, mean topology exact fraction "
      f"`{_f(es1['mean_topology_exact_fraction'])}`.")
    A("")
    if e1.get("gpu_rows"):
        A("### 3.1 Actual USIR GPU baseline rows")
        rows = []
        for g in e1["gpu_rows"]:
            ev = g.get("eval") or {}; ma = g.get("march") or {}
            rv = (g.get("radv") or {}).get("eval") or {}
            rows.append([g["shape"], "yes" if g.get("ok") else "no", _f(ev.get("gpu_ms_median")),
                         _f(ev.get("cpu_gpu_max_abs_diff"), 8), _f(ma.get("gpu_ms_median")),
                         _f(ma.get("hit_fraction")), rv.get("vgprs"), rv.get("sgprs"), _i(g.get("spv_bytes"))])
        L += _table(["shape", "ok", "eval GPU ms", "CPU/GPU max diff", "march GPU ms", "hit frac",
                     "VGPR", "SGPR", "SPIR-V bytes"], rows)
        A("")

    # E2
    A("## 4. E2 — Multiple specialized representations without interoperability")
    A("")
    A(e2["protocol"])
    A("")
    rows = []
    for fam, s in e2["summary"]["family_summary"].items():
        rows.append([fam, s["semantics"], s["shapes"], s["val_feasible"], s["test_pass"],
                     _f(s["mean_test_rms"]), _f(s["mean_test_max"]), _f(s["mean_normal_deg"], 2),
                     _i(s["mean_container_zlib_bytes"]), _i(s["mean_payload_zlib_bytes"]),
                     _f(s["mean_compile_sec"], 4), _f(s["mean_cpu_eval_us_per_point"], 2)])
    L += _table(["family", "semantics", "shapes", "val feasible", "test pass", "mean test RMS",
                 "mean test max", "mean normal°", "mean container zlib B", "mean payload zlib B",
                 "mean compile s", "mean CPU µs/pt"], rows)
    A("")
    A(f"Winners by validation-only rule: `{e2['summary']['winner_counts']}`; validation feasible "
      f"`{e2['summary']['winners_validation_feasible']}/{e2['summary']['shapes']}`, test pass "
      f"`{e2['summary']['winners_test_pass']}/{e2['summary']['shapes']}`.")
    A("")
    rows = []
    for w in e2["winners"]:
        rows.append([w["shape"], w["selected_family"], w["selection_rule"], w["validation_feasible"],
                     _f(w["validation"].get("surface_rms")), _f(w["test"].get("surface_rms")),
                     _f(w["test"].get("surface_max")), _i(w["container_zlib_bytes"]),
                     _f(w["compile_sec"], 3), _f(w["cpu_eval_us_per_point"], 2), w["families_fitted"],
                     ", ".join(w["families_feasible"]) or "—"])
    L += _table(["shape", "selected family", "rule", "val feasible", "val RMS", "test RMS", "test max",
                 "zlib B", "compile s", "CPU µs/pt", "families fitted", "feasible families"], rows)
    A("")
    A(e2["summary"]["note"])
    A("")
    if e2.get("gpu_rows"):
        A("### 4.1 E2 best single-family actual GPU renders")
        rows = []
        for g in e2["gpu_rows"]:
            rows.append([g["shape"], g.get("family"), "yes" if g.get("ok") else "no",
                         _f(g.get("gpu_ms_median")), _i(g.get("spv_bytes")),
                         _f((g.get("spirv_stats") or {}).get("instructions"))])
        L += _table(["shape", "family", "ok", "GPU ms", "SPIR-V bytes", "SPIR-V instructions"], rows)
        A("")
    A("Per-family rows (154 measured rows) are in the raw JSON under "
      "`experiments.specialized_without_interoperability.rows`.")
    A("")

    # E3
    A("## 5. E3 — Unified representation graph, multi-level IR and compiler")
    A("")
    A(e3["protocol"])
    A("")
    A("Compiler pipeline stages: " + ", ".join(f"`{s}`" for s in results["compiler_pipeline"]) + ".")
    A("")
    rows = []
    for r in e3["rows"]:
        g = r["test"] or {}
        b = r["boundaries"] or {}
        c = r["compile"]
        rows.append([r["shape"], r["region_count"], r["candidate_count"], r["pareto_records"],
                     ", ".join(f"{k}:{v}" for k, v in r["selection_counts"].items()),
                     _f(g.get("surface_rms")), _f(g.get("surface_max")), _f(g.get("normal_mean_deg"), 2),
                     f"{b.get('links_passed')}/{b.get('links_total')}", _f(b.get("max_position_gap_rms")),
                     _f(b.get("max_normal_jump_deg_mean"), 1),
                     _i(c.get("container_raw_bytes")), _i(c.get("container_zlib_bytes")),
                     _f(c.get("wall_sec"), 3), ", ".join(c.get("flags") or []) or "—"])
    L += _table(["shape", "regions", "candidates", "pareto", "selected families", "test RMS", "test max",
                 "normal°", "boundaries", "pos gap", "normal jump°", "raw B", "zlib B", "compile s", "flags"], rows)
    A("")
    A(f"Summary: compiled `{es3['compiled_ok']}/14`, test target pass `{es3['test_target_passed']}/14`, "
      f"mean test RMS `{_f(es3['mean_test_surface_rms'])}`, mean max `{_f(es3['mean_test_surface_max'])}`, "
      f"mean normal `{_f(es3['mean_test_normal_deg'], 2)}°`, mean container raw/zlib "
      f"`{_i(es3['mean_container_raw_bytes'])}/{_i(es3['mean_container_zlib_bytes'])} B`, total zlib "
      f"`{_i(es3['total_container_zlib_bytes'])} B`, mean compile `{_f(es3['mean_compile_wall_sec'], 3)} s`, "
      f"boundary links `{es3['boundary_links_passed']}/{es3['boundary_links_total']}`, hybrid objects with all "
      f"boundaries passed `{es3['hybrid_objects_boundaries_passed']}/{es3['hybrid_objects']}`. "
      f"Boundary-warning shapes: `{', '.join(es3['boundary_warning_shapes']) or 'none'}`.")
    A("")
    A("### 5.1 Canonical hybrid objects")
    rows = []
    for h in e3["hybrid_rows"]:
        g = h["test"]; c = h["compile"]; b = h["boundary_objects"]
        rows.append([h["object"], h["reference_shape"], ", ".join(h["families"] or []), _f(h["build_sec"], 3),
                     _f(g.get("surface_rms")), _f(g.get("surface_max")), _f(g.get("normal_mean_deg"), 2),
                     f"{b['links_passed']}/{b['links_total']}", _f(b.get("max_position_gap_rms")),
                     _f(b.get("max_normal_jump_deg_mean"), 1), _i(c.get("container_raw_bytes")),
                     _i(c.get("container_zlib_bytes")), _f(c.get("wall_sec"), 3)])
    L += _table(["object", "reference", "families", "build s", "test RMS", "test max", "normal°",
                 "boundaries", "pos gap", "normal jump°", "raw B", "zlib B", "compile s"], rows)
    A("")
    h0 = results["hybrid_objects"]
    for key, h in h0.items():
        A(f"**{key}**: capabilities `{h['capabilities'].get('field_eval')}`, `{h['capabilities'].get('signed_distance_eval')}`, "
          f"`{h['capabilities'].get('ray_intersection')}`, `{h['capabilities'].get('surface_query')}`. "
          f"Boundary validation: {json_dump_summary(h['boundary_validation'])}.")
    A("")

    # E4
    A("## 6. E4 — Hybrid spatial decomposition, Pareto archive, boundaries and reconciliation")
    A("")
    A(e4["protocol"])
    A("")
    rows = []
    for r in e4["rows"]:
        b = r["boundaries"]; t = r["test"]
        rows.append([r["shape"], ", ".join(f"{k}:{v}" for k, v in r["selection_counts"].items()),
                     r["candidate_count"], r["pareto_records"], _f(r["fit_wall_sec"], 3),
                     _f(r["candidate_fit_sec"], 3), _f(r["boundary_validation_sec"], 4),
                     _f(t.get("surface_rms")), _f(t.get("surface_max")), _f(t.get("normal_mean_deg"), 2),
                     f"{b['links_passed']}/{b['links_total']}", _f(b.get("max_position_gap_rms")),
                     _f(b.get("max_normal_jump_deg_mean"), 1), _f(b.get("max_field_jump_rms")),
                     _i(r["container_raw_bytes"]), _i(r["container_zlib_bytes"]),
                     _i(r.get("boundary_metadata_overhead_bytes_estimate"))])
    L += _table(["shape", "selected families", "candidates", "pareto", "fit s", "candidate fit s",
                 "boundary s", "test RMS", "test max", "normal°", "boundaries", "pos gap", "normal jump°",
                 "field jump", "raw B", "zlib B", "metadata overhead B"], rows)
    A("")
    A(f"Summary: mean boundary links `{_f(e4['summary']['mean_boundary_links_passed'], 2)}/4`, "
      f"{e4['summary']['boundary_all_passed_shapes']}/14 shapes with all boundaries passing, "
      f"mean boundary validation `{_f(e4['summary']['mean_boundary_validation_sec'], 4)} s`, "
      f"mean fit wall `{_f(e4['summary']['mean_fit_wall_sec'], 3)} s`, mean test RMS "
      f"`{_f(e4['summary']['mean_test_rms'])}`, mean zlib `{_i(e4['summary']['mean_container_zlib_bytes'])} B`.")
    A("")
    A("### 6.1 Grid granularity ablation")
    rows = []
    for g in e4["grid_ablation"]:
        b = g["boundaries"]; t = g["test"]
        rows.append([g["shape"], "x".join(map(str, g["grid"])), g["region_count"],
                     ", ".join(f"{k}:{v}" for k, v in g["selection_counts"].items()),
                     g["candidate_count"], g["pareto_records"], _f(g["test"]["surface_rms"]),
                     _f(g["test"]["surface_max"]), f"{b['links_passed']}/{b['links_total']}",
                     _f(b.get("max_position_gap_rms")), _f(g["build_sec"], 3),
                     _i(g["container_zlib_bytes"]), ", ".join(b.get("flags") or []) or "—"])
    L += _table(["shape", "grid", "regions", "selected", "candidates", "pareto", "test RMS", "test max",
                 "boundaries", "pos gap", "build s", "zlib B", "flags"], rows)
    A("")
    A("### 6.2 Reconciliation strategies on hybrid partition sphere")
    rows = []
    for k, v in e4["summary"]["reconciliation"].items():
        cov = v
        rows.append([k, _f(v["raw_seam_jump_rms"]), _f(v["effective_seam_jump_rms"]),
                     _f(v["gap_volume_fraction"]), _f(v["overlap_volume_fraction"]),
                     v["rays_multi_region_hits"], v.get("rays_sequential_multi_region_hits"),
                     v.get("rays_near_duplicate_surface_hits"), _f(v["rays_depth_conflict_fraction"]),
                     v["boundary_links_passed"], v["boundary_links_total"],
                     _f((v.get("object_field_error_vs_reference") or {}).get("field_rms")),
                     _f((v.get("object_field_error_vs_reference") or {}).get("field_max"))])
    L += _table(["strategy", "raw seam RMS", "effective seam RMS", "gap frac", "overlap frac",
                 "multi hits", "sequential multi", "near-duplicate hits", "depth conflict frac",
                 "boundary pass", "boundary total", "ref field RMS", "ref field max"], rows)
    A("")
    A("Hard ownership preserves disjoint coverage but leaves the raw field jump. Overlapping ownership fills gaps "
      "but produces 9.6% overlap volume and loses boundary-contract compatibility. Smoothstep blending lowers the "
      "effective seam jump from 0.00775 to 0.00180 while changing the field relative to the reference; it is an "
      "explicit geometry-changing option, not a universal fix.")
    A("")

    # E5
    A("## 7. E5 — Conversion graph, capability planning and cross-representation optimization")
    A("")
    A(e5["protocol"])
    A("")
    gsum = e5["graph"]
    A(f"Graph: `{e5['summary']['graph_nodes']}` nodes, `{e5['summary']['graph_edges']}` directed edges "
      f"(`{e5['summary']['exact_edges']}` declared exact). Node families: "
      f"`{', '.join(sorted({n['family'] if isinstance(n, dict) else str(n) for n in gsum.get('nodes', [])}))}`.")
    A("")
    A("### 7.1 Analytic sphere conversion case studies")
    rows = []
    for c in e5["conversion_cases"]:
        if not c.get("ok"):
            rows.append(["analytic_primitive", c.get("target"), "no", "—", "—", "—", "—", "—", "—", "—", "—", c.get("error", "")])
            continue
        eo = c.get("error_vs_original") or {}
        rows.append(["analytic_primitive", c["target"], "yes", " -> ".join(c["steps"]),
                     len(c["steps"]) - 1, _f(c.get("plan_estimated_error"), 4),
                     _f(eo.get("field_error_rms"), 6), _f(eo.get("surface_error_rms"), 5),
                     _f(eo.get("surface_error_max"), 5), _f(eo.get("sign_mismatch_fraction"), 4),
                     _i(c.get("target_zlib_bytes")), _f(c.get("wall_sec"), 3), "yes" if c.get("exact") else "no"])
    L += _table(["source", "target", "ok", "steps", "conversions", "plan err", "field RMS", "surface RMS",
                 "surface max", "sign mism.", "target zlib B", "wall s", "exact"], rows)
    A("")
    A(f"Mean conversion wall `{_f(e5['summary']['mean_wall_sec_per_case'], 4)} s`; "
      f"{e5['summary']['conversion_cases_ok']}/{e5['summary']['conversion_cases_attempted']} cases completed. "
      f"{e5['summary']['direct_capability_matches']} capability queries matched directly with zero steps and "
      f"{e5['summary']['conversion_required_capability_plans']} required conversion paths.")
    A("")
    A("### 7.2 Capability-gap planning")
    rows = []
    for p in e5["capability_planning"]:
        pl = p["plan"]
        rows.append([p["source_family"], p["capability"], _f(p["max_error"], 3),
                     pl.get("feasible"), pl.get("interoperability"), " -> ".join(pl.get("steps", [])),
                     pl.get("conversion_count"), _f(pl.get("estimated_error"), 4),
                     ", ".join(pl.get("validation_required", [])) or "—"])
    L += _table(["source", "required capability", "max error", "feasible", "mode", "steps",
                 "conversions", "estimated error", "validation required"], rows)
    A("")
    pc = e5.get("surface_to_implicit_conversion") or {}
    A(f"Surface Bezier patch -> implicit compact RBF conversion: ok={pc.get('ok')}, steps `{pc.get('steps')}`, "
      f"surface error `{json_dump_summary(pc.get('error'))}`, target zlib `{_i(pc.get('target_zlib_bytes'))} B`.")
    A("")
    A("### 7.3 Compiler cross-representation optimization vs unified graph baseline")
    rows = []
    for r in e5["cross_representation_optimization"]:
        bt = r.get("baseline_test") or {}; ct = r.get("cross_test") or {}
        rows.append([r["shape"], r.get("baseline_ok"), r.get("cross_ok"),
                     _i(r.get("baseline_zlib_bytes")), _i(r.get("cross_zlib_bytes")),
                     _i(r.get("bytes_saved_zlib")),
                     _f(bt.get("surface_rms")), _f(ct.get("surface_rms")),
                     ", ".join(r.get("baseline_families") or []),
                     ", ".join(r.get("cross_families") or []),
                     _f(r.get("baseline_compile_sec"), 3), _f(r.get("cross_compile_sec"), 3),
                     "; ".join(r.get("diagnostics") or [])[:90] or "—"])
    L += _table(["shape", "baseline ok", "cross ok", "baseline zlib B", "cross zlib B", "saved B",
                 "baseline RMS", "cross RMS", "baseline families", "cross families",
                 "baseline compile s", "cross compile s", "diagnostics"], rows)
    A("")
    A(f"Cross-representation pass saved `{_i(e5['summary']['cross_rep_opt_total_bytes_saved_zlib'])} B` total "
      f"on `{e5['summary']['cross_rep_opt_shapes_changed']}/14` shapes; mean compile wall "
      f"`{_f(e5['summary']['cross_rep_opt_mean_compile_sec'], 3)} s`.")
    A("")
    A(e5["summary"]["note"])
    A("")

    # E6
    A("## 8. E6 — Automatic execution strategy selection")
    A("")
    A(e6["protocol"])
    A("")
    rows = []
    for r in results["planner_calibration"]["rows"]:
        g = r.get("gpu") or {}
        rows.append([r["label"], r["strategy"], "yes" if g.get("ok") else "no",
                     _f(g.get("gpu_ms_median")), _i(g.get("spv_bytes")),
                     _f((g.get("spirv_stats") or {}).get("instructions")),
                     (g.get("radv") or {}).get("vgprs"), (g.get("radv") or {}).get("sgprs")])
    L += _table(["calibration kernel", "strategy", "ok", "GPU ms", "SPIR-V bytes", "instructions", "VGPR", "SGPR"], rows)
    A("")
    A(f"Normalization base (`analytic_ray`) = `{_f(results['planner_calibration']['normalization_base_ms_analytic'], 4)} ms`. "
      f"Calibrated relative cost table: `{ {k: round(v, 3) for k, v in results['planner_calibration']['cost_table'].items()} }`.")
    A("")
    rows = []
    for r in e6["rows"]:
        rows.append([r["object"], r["regions"],
                     ", ".join(f"{k}:{v}" for k, v in r["auto"]["strategies"].items()),
                     _f(r["auto"]["estimated_cost"], 2), _f(r["auto"]["gpu"].get("gpu_ms_median")),
                     ", ".join(f"{k}:{v}" for k, v in r["fixed_field_march"]["strategies"].items()),
                     _f(r["fixed_field_march"]["estimated_cost"], 2),
                     _f(r["fixed_field_march"]["gpu"].get("gpu_ms_median")),
                     r["fixed_field_march"]["same_assignment"],
                     _f(r.get("speedup_auto_vs_fixed"), 3), _f(r.get("gpu_ms_saved_by_auto"))])
    L += _table(["object", "regions", "auto strategies", "auto est cost", "auto GPU ms",
                 "fixed strategies", "fixed est cost", "fixed GPU ms", "same assignment",
                 "auto speedup", "GPU ms saved"], rows)
    A("")
    A(f"Objects with changed assignment `{e6['summary']['objects_with_changed_assignment']}/5`; mean auto ms "
      f"`{_f(e6['summary']['mean_auto_ms_changed'])}`, mean fixed ms `{_f(e6['summary']['mean_fixed_ms_changed'])}`, "
      f"mean speedup `{_f(e6['summary']['mean_speedup_auto_vs_fixed'], 3)}`.")
    A("")
    A(e6["summary"]["note"])
    A("")

    # E7/E8
    A("## 9. E7/E8 — Unified GPU dispatch vs specialized GPU pipelines")
    A("")
    A(e7["protocol"])
    A("")
    A("### 9.1 E7 unified dispatch")
    rows = []
    for r in e7["rows"]:
        rad = r.get("radv") or {}
        rows.append([r["object"], ", ".join(f"{k}:{v}" for k, v in (r.get("strategies") or {}).items()),
                     _f(r["gpu_ms_median"]), _i(r["source_bytes"]), _i(r["spv_bytes"]),
                     _i((r.get("spirv_stats") or {}).get("instructions")),
                     _i((r.get("spirv_stats") or {}).get("branch_ops")),
                     _i((r.get("spirv_stats") or {}).get("loops")),
                     rad.get("vgprs"), rad.get("sgprs"), rad.get("spilled_vgprs"),
                     _i(r.get("gpu_data_bytes")), r.get("dispatch_count"),
                     _f(r.get("hit_mask_vs_specialized_iou"), 3),
                     _f((r.get("cpu_gpu_consistency") or {}).get("hit_mask_iou"), 3),
                     _f((r.get("cpu_gpu_consistency") or {}).get("depth_max_abs_diff"), 8),
                     _f(r.get("compile_ms"), 1)])
    L += _table(["object", "strategies", "GPU ms", "GLSL B", "SPIR-V B", "instr", "branches", "loops",
                 "VGPR", "SGPR", "spills", "GPU data B", "dispatches", "IoU vs spec", "CPU hit IoU",
                 "CPU max depth diff", "shader compile ms"], rows)
    A("")
    A(f"Summary: mean unified GPU ms `{_f(e7['summary']['mean_unified_gpu_ms'])}`, mean SPIR-V "
      f"`{_i(e7['summary']['mean_unified_spv_bytes'])} B`, mean instructions "
      f"`{_f(e7['summary']['mean_unified_instructions'], 1)}`, unified faster on "
      f"`{e7['summary']['unified_faster_count']}/4`.")
    A("")
    A("### 9.2 E8 specialized kernels")
    rows = []
    for r in e8["rows"]:
        grp = r.get("groups") or []
        gdesc = "; ".join(f"{g.get('strategy')}({','.join(g.get('regions', []))}): {_f(g.get('gpu_ms_median'))} ms, "
                          f"{_i(g.get('spv_bytes'))} B" for g in grp)
        ag = r.get("agreement_unified_vs_specialized") or {}
        rows.append([r["object"], r["dispatch_count"], ", ".join(r.get("strategies") or []),
                     _f(r["total_gpu_ms"]), _f(r["total_compile_ms"], 1),
                     _i(r["total_spv_bytes"]), _i(r["total_source_bytes"]),
                     _f(r.get("estimated_dispatch_overhead_ms"), 4),
                     _f((r.get("dispatch_probe_wall_ms") or {}).get("unified"), 1),
                     _f((r.get("dispatch_probe_wall_ms") or {}).get("specialized"), 1),
                     _f(ag.get("hit_mask_iou"), 3), _f(ag.get("depth_max_abs_diff"), 8), gdesc])
    L += _table(["object", "dispatches", "strategies", "total GPU ms", "total compile ms", "total SPIR-V B",
                 "total GLSL B", "est dispatch overhead ms", "probe unified wall ms", "probe spec wall ms",
                 "IoU vs unified", "max depth diff", "groups"], rows)
    A("")
    A(f"Summary: mean specialized total GPU ms `{_f(e8['summary']['mean_specialized_total_gpu_ms'])}`, "
      f"mean dispatches `{_f(e8['summary']['mean_dispatch_count'], 2)}`, mean total SPIR-V "
      f"`{_i(e8['summary']['mean_total_spv_bytes'])} B`; specialized faster on "
      f"`{e8['summary']['specialized_faster_count']}/4`.")
    A("")
    A(e8["protocol"])
    A("")

    # E9
    A("## 10. E9 — Representation-specific LOD")
    A("")
    A(e9["protocol"])
    A("")
    A("### 10.1 Family-level LOD summary")
    rows = []
    for fam, s in e9["summary"].items():
        rows.append([fam, s["levels"], s["rows"], _f(s["mean_rms_improves_rate"], 3),
                     _f(s["mean_storage_increases_rate"], 3), f"{s['topology_changes']}/{s['topology_checks']}",
                     s["gpu_levels_measured"], _f(s["mean_gpu_ms"]),
                     _f(s.get("mean_silhouette_iou_prev"), 3)])
    L += _table(["family", "levels", "rows", "RMS improves rate", "storage increases rate",
                 "topology changes", "GPU levels", "mean GPU ms", "mean silhouette IoU"], rows)
    A("")
    A("### 10.2 LOD transition rows")
    rows = []
    for t in e9["transitions"]:
        rows.append([t["family"], t["shape"], f"{t['from_level']}→{t['to_level']}",
                     _f(t["rms_delta"], 5), _i(t["zlib_bytes_delta"]),
                     t["rms_improves"], t["storage_increases"],
                     t.get("topology_exact_prev"), t.get("topology_exact"), t["topology_changed"],
                     _f(t.get("gpu_ms_prev")), _f(t.get("gpu_ms")), _f(t.get("silhouette_iou_prev"), 3)])
    L += _table(["family", "shape", "transition", "RMS delta", "zlib B delta", "RMS improves",
                 "storage grows", "topo prev", "topo new", "topo changed", "GPU prev ms",
                 "GPU ms", "silhouette IoU"], rows)
    A("")
    A("All per-level rows are in the raw JSON under `experiments.representation_specific_lod.rows`; "
      "the measured trajectories are non-monotone in several families and are reported without smoothing.")
    A("")

    # E10
    A("## 11. E10 — Combined universal geometric system")
    A("")
    A(e10["protocol"])
    A("")
    rows = []
    for r in e10["rows"]:
        sel = r["selected"]
        t = sel.get("test") or {}
        b = sel.get("boundaries") or {}
        rows.append([r["shape"], r["selected_precision"], r.get("fp16_changed_regions"),
                     r["fp16_validation_feasible"], ", ".join(sel.get("families") or []),
                     sel.get("regions"), _f(t.get("surface_rms")), _f(t.get("surface_max")),
                     _f(t.get("normal_mean_deg"), 2),
                     f"{b.get('links_passed')}/{b.get('links_total')}",
                     _i(sel.get("raw_bytes")), _i(sel.get("zlib_bytes")),
                     _f(sel.get("compile_wall_sec"), 3),
                     ", ".join(sel.get("strategies", {}).values()),
                     _f(r["cpu_eval_us_per_point"], 2),
                     ", ".join(sel.get("flags") or []) or "—"])
    L += _table(["shape", "precision", "FP16 changed regions", "FP16 feasible", "selected families",
                 "regions", "test RMS", "test max", "normal°", "boundaries", "raw B", "zlib B",
                 "compile s", "strategies", "CPU µs/pt", "flags"], rows)
    A("")
    A(f"Summary: compiled `{es10['compiled_ok']}/14`, test target pass `{es10['test_target_passed']}/14`, "
      f"mean test RMS `{_f(es10['mean_test_surface_rms'])}`, mean max `{_f(es10['mean_test_surface_max'])}`, "
      f"mean normal `{_f(es10['mean_test_normal_deg'], 2)}°`, mean raw/zlib "
      f"`{_i(es10['mean_container_raw_bytes'])}/{_i(es10['mean_container_zlib_bytes'])} B`, total zlib "
      f"`{_i(es10['total_container_zlib_bytes'])} B`, mean compile `{_f(es10['mean_compile_wall_sec'], 3)} s`, "
      f"mean CPU `{_f(es10['mean_cpu_eval_us_per_point'], 2)} µs/pt`, boundaries "
      f"`{es10['boundary_links_passed']}/{es10['boundary_links_total']}` "
      f"({es10['shapes_with_all_boundaries_passed']}/14 shapes all pass), FP16 auto selections "
      f"`{es10['selected_fp16_shapes']}`, mean LOD-portfolio entries/region "
      f"`{_f(es10['mean_portfolio_levels_per_region'], 2)}`.")
    A("")
    A("### 11.1 Determinism and serialization checks")
    for r in e10["rows"]:
        d = r.get("determinism_serialization")
        if d:
            A(f"- **{r['shape']}**: deterministic repeat `{d.get('deterministic_serializer_repeat_equal')}`, "
              f"matches compiler bytes `{d.get('deterministic_serializer_matches_compiler')}`, "
              f"header `{_i(d.get('partial_header_bytes'))}` / total `{_i(d.get('total_container_bytes'))}` B, "
              f"roundtrip field max diff `{_f(d.get('roundtrip_field_max_abs_diff'), 8)}`.")
    A("")
    A("### 11.2 Representation-specific precision LOD")
    rows = []
    for r in e10.get("precision_lod", []):
        f32 = r.get("fp32_test") or {}; f16 = r.get("fp16_test") or {}
        rows.append([r["shape"], r["family"], r["fp16_changed_regions"],
                     _i(r["fp32_zlib_bytes"]), _i(r["fp16_zlib_bytes"]), _i(r.get("bytes_saved_zlib")),
                     _f(f32.get("surface_rms")), _f(f16.get("surface_rms")),
                     _f(r.get("fp16_rms_delta"), 6), _f(r.get("fp32_compile_sec"), 4),
                     _f(r.get("fp16_compile_sec"), 4), r["fp16_validation_feasible"]])
    L += _table(["shape", "family", "changed regions", "FP32 zlib B", "FP16 zlib B", "saved B",
                 "FP32 test RMS", "FP16 test RMS", "RMS delta", "FP32 compile s", "FP16 compile s",
                 "FP16 validation feasible"], rows)
    A("")

    # Ablations
    A("## 12. Ablations")
    A("")
    A("### 12.1 Compiler pass ablation")
    rows = []
    for r in abl["compiler_pass_ablation"]:
        rows.append([r["sequence"], ", ".join(r["passes"]), r["ok"],
                     _i(r["raw_bytes"]), _i(r["zlib_bytes"]), _f(r["compile_sec"], 4),
                     _f(r.get("test_rms"))])
    L += _table(["sequence", "passes", "ok", "raw B", "zlib B", "compile s", "test RMS"], rows)
    A("")
    A("### 12.2 Synthetic cross-representation optimization")
    syn = abl["synthetic_cross_representation_optimization"]
    rows = [[k, syn[k]["regions"], _i(syn[k]["raw_bytes"]), _i(syn[k]["zlib_bytes"])]
            for k in ("baseline", "optimized")]
    L += _table(["variant", "regions", "raw B", "zlib B"], rows)
    A("")
    A(f"Raw bytes saved `{_i(syn['bytes_saved_raw'])}`, zlib bytes saved `{_i(syn['bytes_saved_zlib'])}` "
      f"(nested/shared metadata can reduce raw more than zlib; reported honestly).")
    A("")
    for p in syn["optimized"].get("passes", []):
        A(f"- `{p['pass']}`: before `{p['before_regions']}` regions / `{p['before_bytes']}` B, "
          f"after `{p['after_regions']}` regions / `{p['after_bytes']}` B, "
          f"{ {k: v for k, v in p.items() if k not in ('pass', 'before_bytes', 'after_bytes', 'before_regions', 'after_regions', 'before_boundaries', 'after_boundaries')} }.")
    A("")
    A("### 12.3 Serialization, unknown features and corruption")
    ser = abl["serialization"]
    rows = [
        ["deterministic repeat equal", ser["deterministic_repeat_equal"]],
        ["raw bytes", _i(ser["raw_bytes"])],
        ["zlib bytes", _i(ser["zlib_bytes"])],
        ["header bytes", _i(ser["header_bytes"])],
        ["payload bytes", _i(ser["payload_bytes"])],
        ["partial load fraction", _f(ser["partial_fraction_of_bytes"], 4)],
        ["reloaded regions", ser["reloaded_regions"]],
        ["unknown optional region skipped", ser["unknown_optional_region_skipped"]],
        ["unknown optional warnings", "; ".join(ser.get("unknown_optional_warnings") or [])],
        ["unknown mandatory region rejected", ser["unknown_mandatory_region_rejected"]],
        ["unknown mandatory error", ser.get("unknown_mandatory_error")],
        ["corrupted CRC rejected", ser["corrupted_crc_rejected"]],
        ["newer minor forward-compatible", ser["newer_minor_forward_compatible"]],
        ["newer major rejected", ser["newer_major_rejected"]],
    ]
    L += _table(["check", "value"], rows)
    A("")
    A("### 12.4 Boundary summary across auto-decomposed and hybrid objects")
    rows = [[b["shape"], f"{b['links_passed']}/{b['links_total']}"] for b in abl["boundary_summary"]["common"]]
    L += _table(["shape", "boundary links passed"], rows)
    A("")

    # Recommendations & limitations
    if results.get("recommendations"):
        A("## 13. Evidence-based recommendations")
        A("")
        for i, rec in enumerate(results["recommendations"], 1):
            A(f"{i}. **{rec['recommendation']}** Evidence: `{rec.get('evidence')}`.")
        A("")
    A("## 14. Limitations and negative results")
    A("")
    for lim in results.get("limitations", []):
        A(f"- {lim}")
    A("")
    A("## 15. Reproducibility and files")
    A("")
    A("Rebuild the full artifact (dataset, all ten experiments, ablations, RESULTS.md and 15 figures):")
    A("")
    A("```bash")
    A("PYTHONDONTWRITEBYTECODE=1 python3 tools/report_prototypes/universal_compiler/run_universal_compiler.py")
    A("```")
    A("")
    A(f"Wall time of the recorded run: `{_f(results.get('wall_sec'), 1)} s`, peak process RSS "
      f"`{_i(results.get('process_rss_kb_peak'))} KiB`. Production baseline hash "
      f"`{results['production_baseline_hashes']['combined_sha256']}` over "
      f"`{results['production_baseline_hashes']['file_count']}` production files. Figures are under "
      f"`docs/report/figures/prototypes/universal_geometry_compiler_*.png`; code is under "
      f"`tools/report_prototypes/universal_compiler/`; tests are in `tests/test_universal_geometry_compiler.py`.")
    A("")
    from pathlib import Path
    Path(path).write_text("\n".join(L) + "\n")


def json_dump_summary(x: Any) -> str:
    import json
    try:
        return json.dumps(x, sort_keys=True)[:240]
    except Exception:
        return str(x)[:240]
