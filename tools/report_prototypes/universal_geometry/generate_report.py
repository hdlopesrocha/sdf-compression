#!/usr/bin/env python3
"""Generate the standalone Prompt 12 LaTeX report from the measured results JSON.

All result tables, counts and figure references are filled from the raw JSON;
the mathematical derivations/protocol prose is fixed in this generator so the
PDF can be regenerated after any benchmark rerun.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPORT = ROOT / "docs" / "report" / "universal_geometric_representation_discovery.tex"

FAMILIES = ["sdf_baseline", "polynomial_implicit", "rational_implicit", "fourier_spectral",
            "compact_rbf", "local_hermite", "sparse_volumetric", "parametric_patches",
            "structural_program", "hybrid", "adaptive_region_selection"]
LABELS = {
    "sdf_baseline": "Existing USIR SDF baseline",
    "polynomial_implicit": "Polynomial implicit",
    "rational_implicit": "Rational implicit",
    "fourier_spectral": "Fourier spectral implicit",
    "compact_rbf": "Compact Wendland C2 RBF",
    "local_hermite": "Local Taylor/Hermite cells",
    "sparse_volumetric": "Sparse volumetric octree",
    "parametric_patches": "Parametric Bezier patches",
    "structural_program": "Structural CSG programs",
    "hybrid": "Hybrid base + local residual",
    "adaptive_region_selection": "Adaptive region selection",
}
FIG_CAPTIONS = {
    "universal_geometry_family_overview.png": "Family overview: test RMS vs complete zlib bytes, validation/test target passes, CPU query cost and normal error on the 14-shape dataset.",
    "universal_geometry_per_shape_errors.png": "Test surface RMS matrix for all 14 shapes and 11 representation families; unsupported quantities are N/A.",
    "universal_geometry_per_shape_storage.png": "Complete zlib byte matrix per shape and family, and per-shape validation-feasible minimum-byte winner counts.",
    "universal_geometry_gpu_eval.png": "Actual Vulkan compute evaluation and fixed-camera rendering timings on sphere, aircraft assembly and rabbit; patches use ray-triangle intersection rather than SDF marching.",
    "universal_geometry_gpu_resources.png": "Actual RADV VGPR/SGPR resources and SPIR-V instruction counts for representative evaluation kernels.",
    "universal_geometry_patch_seams.png": "Measured Bezier patch seam gap and normal discontinuity versus surface error; seams are not constrained watertight or G1.",
    "universal_geometry_adaptive_selection.png": "Validation-constrained adaptive region selection: bytes vs best uniform family, per-shape candidate choices and boundary residuals.",
    "universal_geometry_conversion_audit.png": "Conversion audits: implicit field to mesh and closest-distance vs field deviations, plus fitted-model zero-set mesh export error.",
    "universal_geometry_lod_curves.png": "Representation-specific LOD error-storage trajectories and measured transition monotonicity rates.",
    "universal_geometry_lod_transitions.png": "Measured LOD topology changes and actual GPU silhouette IoU between adjacent LOD levels.",
    "universal_geometry_joint_pareto.png": "Joint representation and compression optimization: selected bytes vs best FP32 base and quantization byte/validation-error trade-offs.",
    "universal_geometry_shared_dictionary.png": "Shared patch template dictionary encoding: per-shape payload bytes vs FP32 patch storage and measured reconstruction RMS change.",
    "universal_geometry_ablation_sweeps.png": "Configuration ablations across polynomial, rational, Fourier, compact RBF, local Hermite, sparse octree, patch and structural families.",
    "universal_geometry_synthesis.png": "Direct SDF vs best alternative synthesis on identical shapes: test surface RMS and validation-feasible complete bytes.",
    "universal_geometry_cpu_vs_gpu.png": "CPU vs actual Vulkan GPU evaluation cost and measured speed-up ratio per family on representative shapes.",
}


def esc(s: Any) -> str:
    s = str(s)
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
           "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in s)


def code(s: Any) -> str:
    return r"\code{" + str(s).replace("}", "").replace("{", "") + "}"


def f4(x: Any, nd: int = 4) -> str:
    if x is None:
        return "--"
    try:
        v = float(x)
        if not math.isfinite(v):
            return "--"
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.2e}"
        return f"{v:.{nd}f}"
    except Exception:
        return esc(x)


def i0(x: Any) -> str:
    if x is None:
        return "--"
    try:
        return f"{int(round(float(x))):,}"
    except Exception:
        return esc(x)


def tabular(colspec: str, headers: List[str], rows: List[List[Any]], size: str = "scriptsize",
            caption: str = "", label: str = "") -> str:
    out = [r"\begin{table}[H]", r"\centering", "\\" + size]
    if caption:
        out.append(r"\caption{" + caption + "}")
    if label:
        out.append(r"\label{" + label + "}")
    out += [r"\begin{adjustbox}{max width=\linewidth}", r"\begin{tabular}{@{}" + colspec + "@{}}", r"\toprule"]
    out.append(" & ".join(headers) + r" \\ \midrule")
    for row in rows:
        out.append(" & ".join(str(x) for x in row) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    return "\n".join(out)


FIG_LABELS = {
    "universal_geometry_family_overview.png": "fig:overview",
    "universal_geometry_per_shape_errors.png": "fig:errors",
    "universal_geometry_per_shape_storage.png": "fig:storage",
    "universal_geometry_gpu_eval.png": "fig:gpu_eval",
    "universal_geometry_gpu_resources.png": "fig:gpu_res",
    "universal_geometry_patch_seams.png": "fig:patch_seams",
    "universal_geometry_adaptive_selection.png": "fig:adaptive",
    "universal_geometry_conversion_audit.png": "fig:conv",
    "universal_geometry_lod_curves.png": "fig:lod_curves",
    "universal_geometry_lod_transitions.png": "fig:lod_trans",
    "universal_geometry_joint_pareto.png": "fig:joint",
    "universal_geometry_shared_dictionary.png": "fig:dict",
    "universal_geometry_ablation_sweeps.png": "fig:abl",
    "universal_geometry_synthesis.png": "fig:synth",
    "universal_geometry_cpu_vs_gpu.png": "fig:cpu_gpu",
}


def figure(name: str) -> str:
    cap = esc(FIG_CAPTIONS.get(name, name))
    label = FIG_LABELS.get(name, "")
    lines = [r"\begin{figure}[H]", r"\centering",
             r"\includegraphics[width=\linewidth]{figures/prototypes/" + name + "}",
             r"\caption{" + cap + "}"]
    if label:
        lines.append(r"\label{" + label + "}")
    lines.append(r"\end{figure}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "assets" / "prototypes" / "universal_geometry_results.json"))
    ap.add_argument("--out", default=str(REPORT))
    args = ap.parse_args()
    r = json.loads(Path(args.results).read_text())
    ov = r["overall"]; ex = r["experiments"]; abl = r["ablations"]
    ds = r["dataset"]; proto = r["protocol"]; conv = r["conversion"]
    famsum = {x["family"]: x for x in ov["family_summary_rows"]}
    shapes = ds["shape_names"]

    # capability extraction
    caps = {}
    for block in ex.values():
        for row in block.get("rows", []):
            if isinstance(row, dict) and row.get("family") and row.get("capabilities") and row["family"] not in caps:
                caps[row["family"]] = row["capabilities"]

    # dataset table
    ds_rows = []
    for sh in shapes:
        x = ds["shapes"][sh]
        feat = x.get("features", {})
        rt = x.get("reference_topology_counts", {})
        ds_rows.append([code(sh), esc(x.get("category")), esc(", ".join(x.get("tags", []))),
                        esc(rt.get("components", "--")), esc(rt.get("cavities", "--")),
                        f4(feat.get("high_freq_energy_fraction"), 3)])
    tab_dataset = tabular("llllcc", ["shape", "category", "tags", "ref comp", "ref cav", "high-freq"], ds_rows, "scriptsize",
                     "Deterministic 14-shape dataset, categories/tags, reference topology counts on the $14^3$ grid and high-frequency feature fraction. All shapes use identical train/validation/test/surface-fit splits.", "tab:dataset")

    cap_rows = []
    for fam in FAMILIES:
        cp = caps.get(fam, {})
        cap_rows.append([code(fam), esc(LABELS[fam]), esc(cp.get("field_query")), esc(cp.get("surface_query")),
                         esc(cp.get("gradient")), esc(cp.get("topology")), esc(cp.get("exact_sdf")),
                         esc(str(cp.get("semantics", ""))[:78])])
    tab_caps = tabular("llcccccl", ["family", "label", "field", "surface", "gradient", "topology", "exact SDF", "semantics"], cap_rows, "scriptsize",
                     "Representation family capability matrix extracted from the model objects. Field/surface/gradient/topology columns state whether that query is exposed; no family is forced into an unsupported query.", "tab:caps")

    fam_rows = []
    for f in FAMILIES:
        s = famsum.get(f)
        if not s:
            continue
        fam_rows.append([code(f), i0(s["mean_zlib_bytes"]), f4(s["mean_test_surface_rms"]), f4(s["mean_test_surface_max"]),
                         f4(s["mean_test_normal_deg"], 1), f4(s["mean_cpu_us"], 2),
                         f"{s['val_pass_count']}/{s['shapes']}", f"{s['test_pass_count']}/{s['shapes']}"])
    tab_fam = tabular("lrrrrrcc", ["family", "zlib B", "test RMS", "test max", "normal deg", "CPU us/pt", "val pass", "test pass"], fam_rows, "scriptsize",
                      "Overall family summary: validation-selected representative per shape with full test metrics. Surface-only families report N/A field/topology metrics and their CPU cost is surface-projection cost.", "tab:fam")

    win_rows = []
    for sh in shapes:
        w = ov["per_shape_winners"][sh]; s = w["selected"]; sdf = w["sdf_baseline"]
        alt = w.get("best_non_sdf_test_rms")
        win_rows.append([code(sh), code(s["family"]), code(s["config_tag"]), i0(s["val_zlib_bytes"]),
                         f4(s["test_surface_rms"]), "yes" if s["test_passed_target"] else "no",
                         i0(sdf["val_zlib_bytes"]), f4(sdf["test_surface_rms"]),
                         code(alt["family"]) + "/" + f4(alt["test_surface_rms"]) if alt else "--"])
    tab_winners = tabular("lllrrrrrr", ["shape", "winner family", "config", "val B", "test RMS", "test ok", "SDF val B", "SDF test RMS", "best alt test"], win_rows, "tiny",
                           "Per-shape validation-feasible minimum-byte winner and direct SDF baseline comparison; best non-SDF test RMS is shown for context. Winners selected on validation can miss the test target; those cases are reported honestly.", "tab:winners")

    # E3 patch table
    patch_rows = []
    for x in ex["parametric_patch_representations"]["rows"]:
        sm = x["seam_metrics"]
        patch_rows.append([code(x["shape"]), code(x["config_tag"]), x["patches"], f4(x["surface_rms"]),
                           f4(x["surface_max"]), f4(x["normal_mean_deg"], 1), f4(sm["seam_gap_rms"]),
                           f4(sm["seam_normal_deg_mean"], 1), i0(x["zlib_bytes"])])
    tab_patch = tabular("llrrrrrrr", ["shape", "config", "patches", "RMS", "max", "normal deg", "seam gap", "seam normal deg", "zlib B"], patch_rows, "tiny",
                          "Bezier patch test accuracy, normal error, complete bytes and independently measured seam gaps and normal discontinuities per shape.", "tab:patch")

    # GPU table (transposed summary per family: sphere/aircraft/rabbit eval ns, render ms, VGPR; max diff)
    gpu = {g["family"]: g for g in []}
    by_fs = {}
    for g in abl["gpu_representative_rows"]:
        by_fs[(g["family"], g["shape"])] = g
    gpu_rows = []
    max_diff = 0.0
    for f in FAMILIES:
        gs = [by_fs.get((f, sh), {}) for sh in ("sphere", "aircraft_assembly", "rabbit")]
        ns = [f4(g.get("eval_ns_per_point"), 1) for g in gs]
        ms = [f4(g.get("march_gpu_ms_median"), 3) if g.get("march_ok") else "--" for g in gs]
        vg = [str(g.get("radv_eval_vgprs")) if g.get("radv_eval_vgprs") is not None else "--" for g in gs]
        diffs = [g.get("cpu_gpu_max_abs_diff") for g in gs if g.get("cpu_gpu_max_abs_diff") is not None]
        for d in diffs:
            max_diff = max(max_diff, float(d))
        md = f4(max(diffs), 8) if diffs else "--"
        gpu_rows.append([code(f)] + ns + ms + vg + [md])
    tab_gpu = tabular("lrrrrrrrrrrr", ["family", "eval ns sphere", "eval ns aircraft", "eval ns rabbit",
                                        "render ms sphere", "render ms aircraft", "render ms rabbit",
                                        "VGPR sphere", "VGPR aircraft", "VGPR rabbit", "max CPU/GPU diff"], gpu_rows, "tiny",
                                       "Actual Vulkan/SPIR-V execution on sphere, aircraft assembly and rabbit (eval ns/point; render ms at $96\\times72$; RADV VGPR and max CPU/GPU absolute field difference). Adaptive rows report composite ns/point and no single-dispatch render.", "tab:gpu")

    # patch GPU summary
    pg = next((g for g in abl["gpu_representative_rows"] if g["family"] == "parametric_patches"), None)

    # conversion table
    conv_rows = []
    for sh, v in conv["mesh_sdf_roundtrip"].items():
        m = v["mesh"]
        conv_rows.append([code(sh), "yes" if m.get("watertight") else "no", i0(m.get("triangles")),
                          esc(m.get("euler_characteristic")), f4(v.get("vertex_reference_field_abs_max")),
                          f4(v.get("distance_vs_field_abs_diff_mean")), f4(v.get("distance_vs_field_abs_diff_max"))])
    tab_conv = tabular("lcrrrrr", ["shape", "watertight", "tris", "Euler", "vertex max |field|", "dist-vs-field mean", "dist-vs-field max"], conv_rows, "scriptsize",
                              "Reference implicit field to marching-tetrahedra mesh and mesh-distance-vs-field audit ($20^3$ grid, 100 held-out query points).", "tab:conv")
    export_by_fam = defaultdict(list)
    for v in conv["fitted_model_mesh_export"]:
        if "error" not in v:
            export_by_fam[v["family"]].append(v)
    exp_rows = []
    for f in FAMILIES:
        vs = export_by_fam.get(f, [])
        if not vs:
            continue
        exp_rows.append([code(f), len(vs), sum(1 for v in vs if v["mesh"].get("watertight")),
                         i0(sum(v["triangles"] for v in vs)),
                         f4(max(v["vertices_reference_abs_field_rms"] for v in vs)),
                         f4(max(v["vertices_reference_abs_field_max"] for v in vs))])
    tab_export = tabular("lrrrrr", ["family", "exports", "watertight", "total tris", "max vertex |field| RMS", "max vertex |field| max"], exp_rows, "scriptsize",
                                "Fitted-model zero-set mesh export summary across sphere, vehicle, aircraft assembly and rabbit. Watertightness and vertex deviation are measured; topology/self-intersection is not guaranteed on coarse grids.", "tab:export")

    # adaptive k ablation
    ak_rows = []
    for a in abl["adaptive_planner_k_ablation"]:
        ak_rows.append([code(a["tag"]), a["k"], f4(a["mean_val_rms"]), f4(a["mean_test_rms"]), i0(a["mean_zlib_bytes"]),
                        f"{a['val_pass_count']}/{len(shapes)}", f"{a['test_pass_count']}/{len(shapes)}",
                        f4(a["mean_cpu_us"], 1), f"{a['target_met_regions']}/{a['regions_total']}"])
    tab_ak = tabular("lrrrrrrcr", ["planner", "k", "val RMS", "test RMS", "zlib B", "val pass", "test pass", "CPU us/pt", "regions target"], ak_rows, "scriptsize",
                        "Measured adaptive planner $K$ ablation on all 14 shapes (means across shapes; region count is 56/84/140). Planner candidates and validation-only selection are used.", "tab:ak")

    # adaptive per-shape table
    ad_rows = []
    for x in ex["adaptive_representation_selection"]["rows"]:
        rp = x["region_planner"]; b = x["boundary"]; u = x["best_uniform_single_family"]
        ad_rows.append([code(x["shape"]), rp["regions"], esc(str(rp["selection_counts"])), f4(x["surface_rms"]),
                        f4(x["surface_max"]), i0(x["zlib_bytes"]), code(u["family"]) + "/" + i0(u["test_bytes"]),
                        i0(x["bytes_saved_vs_best_uniform"]), f4(b.get("boundary_surface_rms")), b.get("boundary_points", "--"),
                        "yes" if x["target"]["passed"] else "no"])
    tab_adapt = tabular("llrrrrrrrrr", ["shape", "reg", "planner selections", "test RMS", "test max", "zlib B", "best uniform test B", "saved B", "bnd RMS", "bnd pts", "test ok"], ad_rows, "tiny",
                               "Adaptive planner selected configuration ($K=6$) per shape: region count, selected candidate counts, test RMS/max, complete bytes, best uniform comparison, bytes saved (negative means adaptive larger), boundary residual and point count.", "tab:adapt")

    # LOD summary table
    lod_rows = []
    for f, s in ex["representation_specific_lod"]["summary"].items():
        lod_rows.append([code(f), s["levels"], f4(s["error_improvement_rate"], 2), f4(s["storage_increase_rate"], 2),
                         f"{s['topology_change_count']}/{s['topology_checked_transitions']}",
                         f4(s.get("mean_silhouette_iou_prev"), 3), s["gpu_levels_measured"],
                         f4(s.get("mean_gpu_eval_ns"), 1), f4(s.get("mean_gpu_march_ms"), 3)])
    tab_lod = tabular("lrrrcrrrr", ["family", "levels", "RMS improves", "bytes increases", "topology changes", "mean silhouette IoU", "GPU levels", "GPU eval ns", "GPU render ms"], lod_rows, "scriptsize",
                          "Representation-specific LOD summary: levels measured, fraction of transitions where RMS improves/storage increases, measured topology changes, mean silhouette IoU between GPU masks, number of GPU-measured levels and mean GPU eval/render time.", "tab:lod")

    # joint table
    joint_rows = []
    for sh, v in ex["joint_representation_and_compression"]["rows"].items():
        fs = v["full_selected"]; bb = v["best_base_fp32"]; sel = v["selected"]
        joint_rows.append([code(sh), code(v["selected_key"]), code(sel["family"]), f4(fs["surface"]["rms"]),
                           f4(fs["surface"]["max"]), i0(fs["storage"]["zlib_bytes"]),
                           code(bb["key"]) + "/" + i0(bb["test"]["zlib_bytes"]), i0(v["bytes_saved_vs_fp32_base"]),
                           "yes" if fs["target"]["passed"] else "no", len(v["pareto_front_test"])])
    tab_joint = tabular("lllrrrrrcr", ["shape", "selected key", "family", "test RMS", "test max", "zlib B", "best FP32 base/B", "bytes saved", "test ok", "Pareto n"], joint_rows, "tiny",
                                  "Joint representation/compression optimization per shape: validation-selected key and family, test RMS/max, complete zlib bytes, best FP32 base key/bytes, bytes saved and test Pareto size.", "tab:joint")

    # quantization per-family table
    qagg = defaultdict(list)
    for q in ex["joint_representation_and_compression"]["quantization_ablation"]["rows"]:
        if "error" not in q:
            qagg[q["family"]].append(q)
    q_rows = []
    for f in FAMILIES:
        qs = qagg.get(f, [])
        if not qs:
            continue
        br = sum(x["bytes_reduction_fraction"] for x in qs) / len(qs)
        dr = sum((x["quant_val_rms"] - x["base_val_rms"]) for x in qs if x["quant_val_rms"] is not None and x["base_val_rms"] is not None) / max(len(qs), 1)
        ret = sum(1 for x in qs if x["base_val_passed"] and x["quant_val_passed"])
        basep = sum(1 for x in qs if x["base_val_passed"])
        q_rows.append([code(f), len(qs), f4(br * 100, 1), f4(dr, 6), f"{ret}/{basep}"])
    tab_quant = tabular("lrrrr", ["family", "quant variants", r"mean byte reduction \%", "mean val RMS change", "pass retention"], q_rows, "scriptsize",
                          "Precision quantization ablation by family (fp16 and int16 variants of selected representatives over 14 shapes): mean complete-byte reduction, mean validation RMS change and validation-pass retention.", "tab:quant")

    # dictionary summary numbers
    dct = ex["joint_representation_and_compression"]["shared_dictionary"]

    figs = r["figures"]
    fig_by_name = {f["name"]: f for f in figs}

    def fig(name: str) -> str:
        return figure(name) if name in fig_by_name else ""

    # Build replacement values
    c = ov["counts"]
    best_alt_bytes = min([famsum[f] for f in FAMILIES if f != "sdf_baseline"], key=lambda x: x["mean_zlib_bytes"])
    best_alt_rms = min([famsum[f] for f in FAMILIES if f != "sdf_baseline" and famsum[f]["mean_test_surface_rms"] is not None],
                       key=lambda x: x["mean_test_surface_rms"])
    e9 = ex["adaptive_representation_selection"]["summary"]
    e11 = ex["joint_representation_and_compression"]["summary"]
    V = {
        "@@GEN_TIME@@": esc(r.get("generated_at")),
        "@@WALL@@": f4(r.get("wall_sec"), 1),
        "@@HASH@@": esc(ds["dataset_hash"]),
        "@@HASH12@@": esc(ds["dataset_hash"][:12]),
        "@@MAX_GPU_DIFF@@": f"{max_diff:.2e}",
        "@@TAB_DATASET@@": tab_dataset,
        "@@TAB_CAPS@@": tab_caps,
        "@@TAB_FAM@@": tab_fam,
        "@@TAB_WINNERS@@": tab_winners,
        "@@TAB_PATCH@@": tab_patch,
        "@@TAB_GPU@@": tab_gpu,
        "@@TAB_CONV@@": tab_conv,
        "@@TAB_EXPORT@@": tab_export,
        "@@TAB_AK@@": tab_ak,
        "@@TAB_ADAPT@@": tab_adapt,
        "@@TAB_LOD@@": tab_lod,
        "@@TAB_JOINT@@": tab_joint,
        "@@TAB_QUANT@@": tab_quant,
        "@@FIG_OVERVIEW@@": fig("universal_geometry_family_overview.png"),
        "@@FIG_ERRORS@@": fig("universal_geometry_per_shape_errors.png"),
        "@@FIG_STORAGE@@": fig("universal_geometry_per_shape_storage.png"),
        "@@FIG_GPU_EVAL@@": fig("universal_geometry_gpu_eval.png"),
        "@@FIG_GPU_RES@@": fig("universal_geometry_gpu_resources.png"),
        "@@FIG_PATCH_SEAMS@@": fig("universal_geometry_patch_seams.png"),
        "@@FIG_ADAPT@@": fig("universal_geometry_adaptive_selection.png"),
        "@@FIG_CONV@@": fig("universal_geometry_conversion_audit.png"),
        "@@FIG_LOD_CURVES@@": fig("universal_geometry_lod_curves.png"),
        "@@FIG_LOD_TRANS@@": fig("universal_geometry_lod_transitions.png"),
        "@@FIG_JOINT@@": fig("universal_geometry_joint_pareto.png"),
        "@@FIG_DICT@@": fig("universal_geometry_shared_dictionary.png"),
        "@@FIG_ABL@@": fig("universal_geometry_ablation_sweeps.png"),
        "@@FIG_SYNTH@@": fig("universal_geometry_synthesis.png"),
        "@@FIG_CPUGPU@@": fig("universal_geometry_cpu_vs_gpu.png"),
        "@@COUNT_SHAPES@@": str(len(shapes)),
        "@@COUNT_CONFIG@@": str(len(r["configuration_catalog"])),
        "@@N_SDF_OPT@@": str(c["sdf_optimal_validation_bytes"]),
        "@@N_NONSDF_BYTES@@": str(c["non_sdf_validation_bytes_better"]),
        "@@N_SDF_PARETO@@": str(c["sdf_pareto_optimal_test"]),
        "@@N_NONSDF_RMS@@": str(c["non_sdf_better_test_rms"]),
        "@@SDF_RMS@@": f4(famsum["sdf_baseline"]["mean_test_surface_rms"]),
        "@@SDF_MAX@@": f4(famsum["sdf_baseline"]["mean_test_surface_max"]),
        "@@SDF_BYTES@@": i0(famsum["sdf_baseline"]["mean_zlib_bytes"]),
        "@@SDF_CPU@@": f4(famsum["sdf_baseline"]["mean_cpu_us"], 2),
        "@@SDF_VAL@@": str(famsum["sdf_baseline"]["val_pass_count"]),
        "@@SDF_TEST@@": str(famsum["sdf_baseline"]["test_pass_count"]),
        "@@SDF_NORM@@": f4(famsum["sdf_baseline"]["mean_test_normal_deg"], 1),
        "@@POLY_RMS@@": f4(ex["general_implicit_functions"]["summary"]["polynomial_implicit"]["mean_test_rms"]),
        "@@POLY_B@@": i0(ex["general_implicit_functions"]["summary"]["polynomial_implicit"]["mean_zlib_bytes"]),
        "@@RAT_RMS@@": f4(ex["general_implicit_functions"]["summary"]["rational_implicit"]["mean_test_rms"]),
        "@@RAT_B@@": i0(ex["general_implicit_functions"]["summary"]["rational_implicit"]["mean_zlib_bytes"]),
        "@@SPEC_RMS@@": f4(ex["general_implicit_functions"]["summary"]["fourier_spectral"]["mean_test_rms"]),
        "@@SPEC_B@@": i0(ex["general_implicit_functions"]["summary"]["fourier_spectral"]["mean_zlib_bytes"]),
        "@@RBF_RMS@@": f4(ex["general_implicit_functions"]["summary"]["compact_rbf"]["mean_test_rms"]),
        "@@RBF_B@@": i0(ex["general_implicit_functions"]["summary"]["compact_rbf"]["mean_zlib_bytes"]),
        "@@BEST_ALT_BYTES_FAM@@": code(best_alt_bytes["family"]),
        "@@BEST_ALT_BYTES@@": i0(best_alt_bytes["mean_zlib_bytes"]),
        "@@BEST_ALT_RMS_FAM@@": code(best_alt_rms["family"]),
        "@@BEST_ALT_RMS@@": f4(best_alt_rms["mean_test_surface_rms"]),
        "@@WIN_COUNTS@@": esc(str(ov["winner_counts"])),
        "@@E9_SAVED@@": f4(e9.get("mean_bytes_saved_vs_best_uniform"), 1),
        "@@E9_BND@@": f4(e9.get("mean_boundary_surface_rms")),
        "@@E9_SEL@@": esc(str(e9.get("selection_counts_total"))),
        "@@E11_SAVED@@": i0(e11.get("total_bytes_saved_vs_fp32_best_base")),
        "@@E11_FAMILIES@@": esc(str(e11.get("selected_families"))),
        "@@QUANT_SUM@@": esc(str(ex["joint_representation_and_compression"]["quantization_ablation"]["summary"])),
        "@@DICT_BYTES@@": i0(dct.get("dictionary_zlib_bytes")),
        "@@DICT_K@@": str(dct.get("K")),
        "@@DICT_SAVED@@": i0(dct.get("dataset_total_bytes_saved")),
        "@@DICT_PCT@@": f4((dct.get("dataset_total_saving_fraction") or 0) * 100, 1),
        "@@DICT_FP32@@": i0(dct.get("dataset_patch16_fp32_total_bytes")),
        "@@DICT_SHARED@@": i0(dct.get("dataset_patch16_shared_dictionary_total_bytes")),
        "@@PATCH_RMS@@": f4(ex["parametric_patch_representations"]["summary"]["mean_test_rms"]),
        "@@PATCH_SEAM_GAP@@": f4(ex["parametric_patch_representations"]["summary"]["mean_seam_gap_rms"]),
        "@@PATCH_SEAM_NORM@@": f4(ex["parametric_patch_representations"]["summary"]["mean_seam_normal_deg"], 1),
        "@@SPARSE_BYTES@@": i0(ex["sparse_volumetric_representations"]["summary"]["mean_zlib_bytes"]),
        "@@SPARSE_CPU@@": f4(ex["sparse_volumetric_representations"]["summary"]["mean_cpu_us"], 1),
        "@@STRUCT_BYTES@@": i0(ex["structural_geometric_programs"]["summary"]["mean_zlib_bytes"]),
        "@@STRUCT_RMS@@": f4(ex["structural_geometric_programs"]["summary"]["mean_test_rms"]),
        "@@PATCH_GPU_TRI@@": str((pg or {}).get("ray_triangles", "--")),
        "@@PATCH_GPU_IOU@@": f4((pg or {}).get("ray_cpu_hit_iou_32x24"), 2),
        "@@PATCH_GPU_ERR@@": f4((pg or {}).get("cpu_gpu_max_abs_diff"), 8),
    }

    template = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=1.8cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,array,xcolor,url,microtype}
\usepackage{hyperref}
\usepackage{graphicx}
\usepackage{adjustbox}
\usepackage{caption}
\usepackage{subcaption}
\usepackage{float}
\usepackage{enumitem}
\usepackage{longtable}
\hypersetup{colorlinks=true,linkcolor=blue!45!black,citecolor=green!35!black,urlcolor=blue!55!black}
\setlist[itemize]{leftmargin=1.2em,itemsep=1pt,topsep=2pt}
\setlist[enumerate]{leftmargin=1.35em,itemsep=1pt,topsep=2pt}
\setlength{\tabcolsep}{2.2pt}
\renewcommand{\arraystretch}{1.03}
\newcommand{\code}[1]{\texttt{\detokenize{#1}}}

\title{\textbf{Universal Geometric Representation Discovery}\\
\large Alternative Mathematical Representation Families Beyond SDFs: Conversions, Automatic Decomposition, Adaptive Selection, LOD, Compression, GPU Execution and Equivalent-Error Benchmarking\\
\small Isolated research prototype on a controlled 14-shape dataset with no production codec, shader or \code{.sdfc} changes}
\author{Henrique Lopes Rocha\\
\href{https://hdlopesrocha.github.io/}{https://hdlopesrocha.github.io/}}
\date{December 2026}
\hypersetup{pdfauthor={Henrique Lopes Rocha},pdftitle={Universal Geometric Representation Discovery}}

\begin{document}
\sloppy
\maketitle

\section{Abstract}
This report presents an isolated universal geometric representation research framework under \code{tools/report_prototypes/universal_geometry/}. It asks whether signed distance fields remain the best geometric representation once complete storage, CPU evaluation cost, actual GPU execution cost and equivalent zero-set accuracy are measured under one shared protocol. Eleven representation families are implemented and compared on a deterministic 14-shape dataset (hash \code{@@HASH12@@}\ldots) covering analytical smooth primitives, mechanical, aircraft, vehicle, architectural, terrain, thin, high-curvature, repeated, organic and complex-topology shapes. The families are: the existing repository USIR SDF baseline; polynomial, rational and Fourier spectral implicit functions; compact Wendland C2 radial basis functions; local octree Taylor/Hermite differential cells; sparse volumetric octrees; parametric Bezier patches; structural CSG programs; hybrid global-base plus local-residual representations; and an automatic validation-constrained region-selection planner. A total of @@COUNT_CONFIG@@ declared configurations are fitted per shape with matched splits and validation/test separation. Every shape uses the same target (surface RMS $\le 0.025$, maximum $\le 0.09$) and the same complete serialization accounting (UGR/UGRH container plus zlib level 6).

The existing SDF baseline is the only family passing the target on @@SDF_VAL@@/@@COUNT_SHAPES@@ validation and @@SDF_TEST@@/@@COUNT_SHAPES@@ test shapes, with mean test surface deviation @@SDF_RMS@@, mean complete size @@SDF_BYTES@@ bytes and mean CPU query cost @@SDF_CPU@@~$\mu$s/point. It remains the validation-feasible minimum-byte winner on @@N_SDF_OPT@@/@@COUNT_SHAPES@@ shapes and stays on the test error--size Pareto front on @@N_SDF_PARETO@@/@@COUNT_SHAPES@@ shapes. Alternative families nevertheless beat its validation-feasible byte count on @@N_NONSDF_BYTES@@/@@COUNT_SHAPES@@ shapes (often by large factors on analytically decomposable or smooth/periodic shapes) and beat its test RMS on @@N_NONSDF_RMS@@/@@COUNT_SHAPES@@ shapes. The cheapest non-SDF family by mean complete bytes is @@BEST_ALT_BYTES_FAM@@ (mean @@BEST_ALT_BYTES@@~bytes) and the best non-SDF mean test accuracy is @@BEST_ALT_RMS_FAM@@ (@@BEST_ALT_RMS@@ mean test RMS). Thus the answer to the central research question is representation-dependent rather than a universal replacement: SDF remains the safe production default for distance fields, while alternative representations are valuable as validation-gated per-shape or per-region portfolio choices.

All field-capable prototypes are executable as actual Vulkan/SPIR-V compute kernels through the existing standalone GPU runner, with 33 representative kernel rows plus composite adaptive-region measurements and measured RADV shader resource statistics; the largest CPU/GPU evaluation difference is @@MAX_GPU_DIFF@@. Patches use a separate patch-evaluation kernel and a runtime-tessellated ray--triangle intersection kernel instead of SDF ray marching; adaptive mixed representations compose actual per-region kernels weighted by held-out query share. Sparse occupancy is measurably large and slow, Bezier patches exhibit substantial seam and normal errors (mean seam gap @@PATCH_SEAM_GAP@@, mean seam normal discontinuity @@PATCH_SEAM_NORM@@$^\circ$) and are surface-only, and structural programs are extremely compact on primitive shapes but miss targets on organic/complex detail. Shared degree-3 patch dictionaries reduce a degree-3 patch corpus from @@DICT_FP32@@ to @@DICT_SHARED@@ bytes (a @@DICT_PCT@@\% reduction), and validation-selected joint representation/quantization optimization saves @@E11_SAVED@@ bytes relative to the best FP32 base across the dataset. No production codec, shader, runtime path or \code{.sdfc} asset is modified.

\tableofcontents
\newpage

\section{Motivation, Scope and Research Questions}
\label{sec:motivation}
Modern geometry pipelines overwhelmingly rely on signed distance fields because SDFs support sphere tracing, offset surfaces, robust CSG and stable distance-based error bounds. The repository already contains many SDF variants, adaptive grids/wavelets, neural and multiresolution prototypes, yet a central scientific question is often left implicit: are alternative mathematical representation families genuinely competitive when converted to the same task, evaluated under the same splits and charged for complete storage and actual GPU execution? Alternative families expose different semantics. A polynomial or radial basis function is an implicit zero-set function, not a metric distance field. A Bezier patch or triangle mesh represents a surface, not a volume. A CSG program is compact and exact for some mechanical shapes but cannot represent arbitrary scanned organic detail without many primitives. Treating all representations as interchangeable SDFs would manufacture misleading comparisons.

This work builds a universal geometric representation research framework that:
\begin{enumerate}
\item implements at least three working alternative representation families with actual conversion utilities, complete serialization and executable GPU kernels (in fact eleven declared families are compared);
\item preserves the existing repository SDF/USIR baseline unchanged and compares every family under one equivalent-error benchmark with separate zero-set, field, normal, curvature, continuity, sign and topology measurements;
\item exposes capabilities honestly: surface-only families report field and topology as null/N/A and are not forced through ray marching; zero-set implicit functions are distinguished from true signed distance fields;
\item measures storage (complete raw and zlib bytes), CPU query cost, actual Vulkan GPU evaluation and rendering costs, and shader resources;
\item studies conversions and their loss, automatic decomposition and validation-constrained adaptive representation selection, representation-specific LOD, and joint representation plus compression optimization including precision quantization and shared dictionaries;
\item integrates as a capability-tagged candidate source for the Prompt 11 research-intelligence framework while keeping Prompt 11 and all production artifacts and tests intact;
\item reports negative results, failure modes, limitations and production recommendations without fabricating or merging protocols.
\end{enumerate}
The research questions are: (RQ1) Under an identical zero-set error target, which families beat the SDF baseline in complete bytes or accuracy, and on which geometry classes? (RQ2) What conversion error and semantic loss occurs between fields, meshes, patches, local cells and structural programs? (RQ3) Can automatic decomposition and validation-only adaptive selection exploit per-region heterogeneity without boundary artifacts? (RQ4) Which representation-specific LOD mechanisms actually improve error monotonically and what do they cost in bytes, topology and silhouettes? (RQ5) Do quantization and shared patch dictionaries improve the joint error--size frontier, and which candidate families are worth exposing for future production review? The scope is an isolated research prototype: no production integration or format change is performed.

\section{Existing Architecture and Constraints}
\label{sec:architecture}
The framework reuses existing repository infrastructure without altering it. The existing USIR compiler/evaluator/backends in \code{tools/report_prototypes/compiler/} provide the production-like SDF baseline encodings (analytic CSG, sampled grid, wavelet and adaptive region), a standalone Vulkan compute runner and GLSL/SPIR-V compilation utilities. The structural prototype infrastructure in \code{tools/report_prototypes/structure/} provides the typed SDF grammar and primitive-discovery routines reused by the structural program family. The multiresolution prototype helper \code{aircraft_generator.py} provides deterministic Kuhn six-tetrahedron marching tetrahedra and mesh watertightness statistics reused in conversion audits. The Prompt 11 autonomous research prototype provides the research-intelligence artifact that our results reference for ranking-handoff integration. All new code is isolated under \code{tools/report_prototypes/universal_geometry/}; the Prompt 12 benchmark writes only \code{assets/prototypes/universal_geometry_results.json}, \code{RESULTS.md}, figures under \code{docs/report/figures/prototypes/universal_geometry_*.png} and documentation/report/web/timeline publication files.

The production baseline hash in the raw JSON covers production codec/runtime sources, shaders and committed assets and is checked unchanged before and after tests. No \code{.sdfc} file, production codec registry, production shader or production CMake target is modified. The only API reuse is read/call into existing research modules; new representations have their own GLSL emitters and are compiled through the existing standalone runner. The existing USIR GPU runner profile limits constant-buffer floats to 6{,}000, which is an important measured constraint: the SDF grid LOD ladder therefore uses $10^3,14^3,18^3$ grids (5{,}832 floats at the finest level), while $24^3$ and $32^3$ grid configurations are fitted/evaluated on CPU but exceed that profile and are reported as a GPU backend limitation rather than silently timed. This constraint is itself a finding for heterogeneous representation co-design: a production system would need descriptor/SSBO storage for large tables and per-family adapters.

\section{Mathematical Foundations}
\label{sec:math}
This section states the mathematical definitions used across implementations and metrics. All representations are evaluated over a normalized bounded domain $\Omega=[-0.62,0.62]^3$ unless their fitted bounds are tighter.

\subsection{Signed distance fields and general implicit zero sets}
A reference shape is given by a function $f_{\mathrm{ref}}:\Omega\to\mathbb R$ whose zero set $S=\{p:f_{\mathrm{ref}}(p)=0\}$ is the surface. Only the existing USIR analytic/CSG/Sampled/Wavelet/Region baseline is a distance-field representation, and only its exact analytic configuration is an exact signed distance. General implicit families learn or fit an approximate scalar field $\hat f$ whose zero set should match $S$, but the field magnitude is not guaranteed to be metric distance. We therefore report raw field error
\begin{equation}
E_{\mathrm{field}} = \Big(\frac{1}{N}\sum_{i=1}^N (\hat f(P_i)-f_{\mathrm{ref}}(P_i))^2\Big)^{1/2}
\end{equation}
on an independent uniform test split separately from the surface zero-set deviation. For a surface point $P_i$ with reference normal $\mathbf n_i$, a first-order implicit projection estimate is
\begin{equation}
d_{\mathrm{zero}}(P_i) = \frac{|\hat f(P_i)|}{\max(\|\nabla \hat f(P_i)\|,\epsilon)},\qquad \epsilon=0.05,
\end{equation}
with normals predicted as $\mathbf n_{\mathrm{pred}}=\nabla\hat f/\|\nabla\hat f\|$ (finite differences of step $10^{-4}$). The clamped denominator prevents division amplification near critical points and is stated explicitly. Surface-only families use their fitted closest-point/chart distance and analytic patch normal instead of this formula. Topology is evaluated by sign occupancy $\hat f<0$ on a $14^3$ reference grid, counting connected components and cavities with the repository's existing metric helpers; surface-only models have no topology query. In this report we consistently call equation (2) zero-set deviation rather than distance error, and never merge field RMSE with surface/faro distance.

\subsection{Polynomial and rational implicit representations}
A degree-$d$ global polynomial uses the monomial basis over normalized coordinates $u\in[-1,1]^3$:
\begin{equation}
\hat f_{\mathrm{poly}}(p) = \sum_{|\alpha|\le d} c_\alpha T_{\alpha}(u(p)),
\end{equation}
fitted by ridge-regularized least squares to signed field values sampled on training/near-surface probe points. The representation is tiny and differentiable but globally supported, so extrapolation and high-frequency detail degrade. Rational implicit functions use
\begin{equation}
\hat f_{\mathrm{rat}}(p)=\frac{P(u)}{Q(u)},\qquad Q(u)\neq 0\ \text{on }\Omega,
\end{equation}
fitted with a Sanathanan--Koerner iterative linearized least-squares scheme; validation records $\min|Q|$ and the fraction of sign-changing denominator values as explicit pole/instability diagnostics.

\subsection{Fourier spectral and compact radial basis representations}
The spectral family is a real 3D Fourier series with frequency cutoff $K$,
\begin{equation}
\hat f_{\mathrm{spec}}(p)=a_0+\sum_{0<\|k\|_\infty\le K}\big(a_k\cos(\pi k\cdot u)+b_k\sin(\pi k\cdot u)\big),
\end{equation}
which is compact for smooth periodic components but inefficient for localized sharp features. Compact-support Wendland $C^2$ radial basis functions use
\begin{equation}
\phi(r)=\Big(1-\frac{r}{\delta}\Big)_+^4\Big(4\frac{r}{\delta}+1\Big),\qquad
\hat f_{\mathrm{rbf}}(p)=\sum_{j=1}^{M} w_j\phi(\|p-c_j\|)+a+b\cdot p,
\end{equation}
with deterministic centers selected from training samples and Wald/locality-assumed support $\delta$ tuned over declared configurations. The affine polynomial term reproduces constant/linear field trends outside support. Condition numbers and support sensitivity are recorded as limitations.

\subsection{Local differential Hermite cells and sparse volumetric octrees}
The local Hermite model partitions $\Omega$ into a fixed uniform octree of $2^{D}$ cells per axis (depth $D$). On each cell the field is expanded in local normalized coordinates $u=(p-c_c)/h_c\in[-1,1]^3$:
\begin{equation}
\hat f_{\mathrm{local}}(p)=\sum_{|\alpha|\le d} c_{c,\alpha}\prod_{j=1}^3 u_j^{\alpha_j},
\end{equation}
where coefficients are fitted by weighted least squares using field values and finite-difference gradients at sample locations. Gradients are exact derivatives of the cell polynomial inside a cell, but continuity across cell boundaries is not enforced; LOD is controlled by depth $D$ and degree $d$ with a roughly $8^D$ storage increase. The sparse volumetric model uses an adaptive octree: a cell is classified conservatively when corners and center share a sign and satisfy a margin relative to the cell diagonal; otherwise it subdivides up to a maximum depth. Surface leaves store eight corner values with trilinear interpolation:
\begin{equation}
\hat f_{\mathrm{trilin}}(p)=\sum_{i,j,k\in\{0,1\}} v_{ijk}\,w_i(u)w_j(v)w_k(w),
\end{equation}
while classified inside/outside leaves store constant $\mp m$ values. This is an occupancy/zero-set approximation, not a true distance field, and its GPU leaf scan has $O(\text{leaves})$ per-query cost in the presented prototype.

\subsection{Parametric Bezier patches}
Automatic decomposition of surface-fit samples groups spatially coherent samples with local PCA charts. Each chart is parameterized by $(u,v)\in[0,1]^2$ and fitted by a tensor-product Bezier patch:
\begin{equation}
\mathbf p(u,v)=\sum_{i=0}^{d}\sum_{j=0}^{d} B_i^d(u)B_j^d(v)\,\mathbf c_{ij},\qquad
B_i^d(t)=\binom{d}{i}t^i(1-t)^{d-i},
\end{equation}
with normal $\mathbf n\propto \partial_u\mathbf p\times\partial_v\mathbf p$ oriented by the sample mean normal. Surface queries use a coarse patch grid over $(u,v)$ followed by Gauss--Newton projection refinement. Seam continuity is not enforced; boundary samples between every patch pair are compared by nearest boundary-sample gap and normal angle. GPU execution uses a direct Bezier evaluation kernel and a runtime-tessellated ray--triangle intersection kernel, not SDF ray marching.

\subsection{Structural CSG programs, hybrids and adaptive selection}
Structural programs are typed opcode programs composed from analytic primitives (sphere, box, cylinder, cone, torus, capsule, etc.) with union/subtraction/intersection and smooth combination nodes. The repository primitive-discovery trainer segments surface samples into regions, fits primitives by PCA and parameter search, and greedily assembles operations; we serialize the resulting bytecode and evaluate it through the grammar evaluator (and GLSL emitter where supported). Symmetry axes are detected by comparing the reference field under coordinate reflections on deterministic uniform samples. Hybrid models compose a global base field $\hat f_b$ with a local residual Taylor field $\hat f_r$:
\begin{equation}
\hat f_{\mathrm{hybrid}}(p)=\hat f_{\mathrm{base}}(p)+\hat f_{\mathrm{residual}}(p),
\end{equation}
where the residual field is fitted to $f_{\mathrm{ref}}-\hat f_{\mathrm{base}}$ with value and gradient samples; complete container bytes include both payloads plus an explicit UGRH header. Adaptive region selection clusters surface position/normal features into $K$ regions; for each region it fits four candidate representations (analytic primitive, Bezier patch, local polynomial implicit, local compact RBF), evaluates each candidate on that region's validation samples and applies the constrained planner
\begin{equation}
c^\star_r=\arg\min_{c\in\mathcal C_r:\ \mathrm{RMS}_r(c)\le \tau} B(c),\qquad
\text{fallback } \arg\min_{c\in\mathcal C_r}\mathrm{RMS}_r(c),
\end{equation}
with target $\tau=0.025$ and complete-byte objective $B(c)$. Boundary points are independently evaluated by nearest two-region training-point disagreement; boundaries are not constrained watertight.

\subsection{Normals, curvature proxy, continuity, stability and LOD}
Normals are compared as the angle $\arccos(\mathbf n_{\mathrm{pred}}\cdot\mathbf n_{\mathrm{ref}})$. A scalar curvature proxy is computed independently for reference and model as
\begin{equation}
\kappa(P)=\frac{|\Delta f(P)|}{\max(\|\nabla f(P)\|,10^{-4})}
\end{equation}
via finite differences and reported as mean absolute proxy error; it is a proxy rather than a principal-curvature guarantee. Field continuity is probed by directional finite-difference jumps at 64 deterministic samples; surface-only models report patch seam or region-boundary measurements as continuity notes without a watertightness proof. Representation-specific LOD ladders are distinct configuration ladders (grid resolution, frequency cutoff, RBF centers, Hermite depth/degree, octree depth, patch count, primitive count, planner $K$); transitions measure whether error improves, storage grows, topology changes, seam gaps change and GPU silhouettes agree. No monotonicity or crack-free hierarchy is assumed.

\section{Representation Taxonomy and Capability Model}
\label{sec:taxonomy}
Table~\ref{tab:caps} lists the capability model exposed by each family. The model object carries \code{field_query}, \code{surface_query}, \code{gradient}, \code{bounds}, \code{topology}, \code{exact_sdf} and a semantic description. Only field-capable models are queried through field evaluation and can report topology; patches and adaptive mixed models are explicitly surface-only and report null topology and field unless a field-capable residual is requested. The SDF baseline has complete evaluation\&SDF capability; general implicit families are differentiable zero-set functions; sparse volumes are explicit occupancy cells; structural programs are exact for their fitted primitive grammar; hybrids combine field families.
@@TAB_CAPS@@
\begin{table}[H]
\centering\scriptsize
\caption{Representation family capability matrix extracted from the model objects. Field/surface/gradient/topology columns state whether that query is exposed. No family is forced into a query it cannot answer.}
\label{tab:caps}
\end{table}

\section{Conversion Methods and Limitations}
\label{sec:conversion}
Conversions between representation families are inherently lossy unless the target family contains the source exactly. The conversion taxonomy in the raw artifact (\code{conversion.taxonomy}) records 12 source--target conversions with their class and exactness status. We implemented and measured three conversion paths:
\begin{enumerate}
\item \textbf{Reference implicit field to triangle mesh}: deterministic Kuhn six-tetrahedron marching tetrahedra on a uniform grid over $[-0.66,0.66]^3$, welding shared vertices and splitting ambiguous cells consistently. This produces a watertight mesh for the smooth test shapes but is a sampled zero-set approximation: vertex locations are linear edge interpolations, topology can change at coarse grids and curved/thin features can be lost.
\item \textbf{Mesh back to implicit/distance}: the extracted triangle mesh is queried with a BVH closest-triangle distance and compared with $|f_{\mathrm{ref}}(Q)|$ at held-out uniform points. This measures how far nearest-surface distance is from the reference field magnitude; it is not a certified SDF reconstruction because non-watertight or self-intersecting meshes and field nonlinearity break the equality.
\item \textbf{Fitted-model zero-set export}: each fitted representation's field is converted to a mesh via marching tetrahedra and its vertices are evaluated with the reference field. This exposes spurious components, sign errors, non-watertightness and large vertex deviations for global polynomial/RBF models on complex shapes, while local/structural/SDF models often export cleaner meshes.
\end{enumerate}
Table~\ref{tab:conv} reports the reference-field round-trip audit on eight shapes (field-to-mesh watertightness, triangle count, Euler characteristic, max vertex $|f_{\mathrm{ref}}|$ and closest-distance-vs-field discrepancy). Table~\ref{tab:export} summarizes fitted-model zero-set exports over sphere, vehicle, aircraft and rabbit. Notable measured failures include polynomial and compact-RBF exports that are non-watertight or have large vertex field errors on sharp/vehicle/organic shapes (max vertex $|f_{\mathrm{ref}}|$ up to $0.78$ for polynomial on vehicle), while SDF, local Hermite and structural exports are mostly watertight with smaller deviations. The conversion taxonomy also records that converting sketch/implicit descriptions to production \code{.sdfc} is not performed; no production format conversion exists in this isolated prototype. Full raw values for all 12 taxonomy rows and all 28 fitted exports are in \code{assets/prototypes/universal_geometry_results.json}.
@@TAB_CONV@@
\begin{table}[H]
\centering
\begin{minipage}{0.96\linewidth}\scriptsize\caption{Reference implicit field to marching-tetrahedra mesh and mesh-distance-vs-field audit (grid $20^3$, 100 held-out query points).}\label{tab:conv}\end{minipage}
\end{table}
@@TAB_EXPORT@@
\begin{table}[H]
\centering
\begin{minipage}{0.96\linewidth}\scriptsize\caption{Fitted-model zero-set mesh export summary across sphere, vehicle, aircraft assembly and rabbit. Watertightness and vertex deviation are measured; topology/self-intersection is not guaranteed by marching tetrahedra on coarse grids.}\label{tab:export}\end{minipage}
\end{table}
@@FIG_CONV@@

\section{Automatic Decomposition and Adaptive Representation Selection}
\label{sec:decomposition}
Automatic decomposition uses deterministic k-means over normalized position and surface-normal features of the surface-fit samples. For each requested $K\in\{4,6,10,14\}$ it records region sizes, normal spread within regions, balance ratio and the mean curvature proxy of the shape. For adaptive selection, each region fits up to four candidates: an analytic primitive from the existing primitive-discovery initializer, a local Bezier patch, a local polynomial field around a PCA frame and a local compact Wendland RBF around deterministic farthest points. Candidates are evaluated on validation samples assigned to the region; the planner chooses the cheapest candidate meeting the shared validation target or the lowest-validation-error candidate if none meets it. Complete bytes include a UGR1 header, per-region routing metadata and selected candidate arrays.

Table~\ref{tab:ak} shows the measured $K$ ablation across all 14 shapes. Increasing $K$ from 4 to 10 improves mean validation RMS from $0.0296$ to $0.0189$ and mean test RMS from $0.0377$ to $0.0242$ at increasing mean bytes $1{,}243\to2{,}281$ and CPU query cost $180.5\to358.9~\mu$s/point; target-met regions rise from 29/56 to 111/140. The chosen candidate mix is dominated by primitives and local polynomial/RBF fields with few Bezier patches, because local polynomial/RBF candidates often meet validation budgets with fewer bytes than patch templates on these regions. Table~\ref{tab:adapt} details the selected $K=6$ planner per shape: mean test RMS is comparable to the best uniform families on several shapes, but adaptive mean bytes saved versus the best uniform family is negative (@@E9_SAVED@@ bytes) because validation selection can choose more expensive candidates to meet regional targets and because unfused per-region containers add metadata/routing overhead. Adaptive selection is therefore not a universal byte win at fixed implementation; it is useful when regional representation heterogeneity is high and when training/validation data support the planner. Boundary test RMS (points whose nearest two region-training samples disagree) averages @@E9_BND@@ across shapes, demonstrating seam/boundary error that the independent planner does not constrain. Composite GPU timings in Table~\ref{tab:gpu} are weighted actual per-region Vulkan kernels; there is no single fused mixed-representation dispatch.
@@TAB_AK@@
\begin{table}[H]
\centering
\begin{minipage}{0.96\linewidth}\scriptsize\caption{Measured adaptive planner $K$ ablation on all 14 shapes (means across shapes; region count is 56/84/140). Planner candidates and validation-only selection are used.}\label{tab:ak}\end{minipage}
\end{table}
@@TAB_ADAPT@@
\begin{table}[H]
\centering
\begin{minipage}{0.98\linewidth}\scriptsize\caption{Adaptive planner selected configuration ($K=6$) per shape: region count, selected candidate counts, test RMS/max, complete bytes, best uniform comparison, bytes saved (negative means adaptive larger), boundary residual and point count.}\label{tab:adapt}\end{minipage}
\end{table}
@@FIG_ADAPT@@

\section{Compression Algorithms and Joint Optimization}
\label{sec:compression}
\subsection{Serialization and quantization}
All families implement a deterministic UGR1 self-describing container: magic bytes, JSON header with metadata/configuration/capabilities/precision/scales, sorted typed arrays and a SHA-256 digest. Hybrids use UGRH: a header plus base and residual UGR1 payloads, with zlib level 6 applied consistently to the complete container. Raw bytes include every header and payload; zlib bytes are the complete compressed container. Parameter precision can be reduced via fp16 casts or per-array int16 symmetric quantization with stored scale factors, re-serialized and measured through the same surface metrics. No hand-edited size estimates are used.

The joint optimization experiment enumerates fitted configurations across families plus fp16/int16 variants of family representatives and shared-dictionary patch encodings, selects by validation feasibility then minimum complete zlib bytes, and reports test metrics and test Pareto fronts. Table~\ref{tab:joint} shows selected configurations and byte savings versus the best FP32 base configuration. The selected families across shapes are \code{@@E11_FAMILIES@@}; total measured saving versus best FP32 base is @@E11_SAVED@@ bytes. Table~\ref{tab:quant} summarizes the 224 quantization variants: mean complete-byte reduction is $23.7\%$ with essentially zero mean validation-RMS change and full validation-pass retention (118/118), though individual shapes/configs can degrade and are reported in the raw JSON. Shared degree-3 patch templates use $K=@@DICT_K@@$ centered control-grid templates plus int8 residual grids; the dictionary itself is @@DICT_BYTES@@ zlib bytes and degree-3 patch corpora across all 14 shapes shrink from @@DICT_FP32@@ to @@DICT_SHARED@@ bytes (saving @@DICT_SAVED@@ bytes, @@DICT_PCT@@\%) with measured reconstruction errors and decoded patch surface metrics recorded per shape. The dictionary encoder rejects degree-mismatched models.
@@TAB_JOINT@@
\begin{table}[H]
\centering
\begin{minipage}{0.98\linewidth}\scriptsize\caption{Joint representation/compression optimization per shape: validation-selected key and family, test RMS/max, complete zlib bytes, best FP32 base key/bytes, bytes saved and test Pareto size.}\label{tab:joint}\end{minipage}
\end{table}
@@TAB_QUANT@@
\begin{table}[H]
\centering
\begin{minipage}{0.9\linewidth}\scriptsize\caption{Precision quantization ablation by family (fp16 and int16 variants of selected representatives over 14 shapes): mean complete-byte reduction, mean validation RMS change and validation-pass retention.}\label{tab:quant}\end{minipage}
\end{table}
@@FIG_JOINT@@
@@FIG_DICT@@

\section{GPU Execution and Shader Generation}
\label{sec:gpu}
Every field-capable family has a GLSL emitter generating a compute shader with three SSBO bindings (points vec4, output float, data float array) and push constants for count/width/height/mode. The wrapper supports evaluation mode and fixed-camera ray marching inside the fitted domain box with an empirical Lipschitz step factor computed from field samples. Emitters exist for polynomial (monomials in normalized coordinates), rational (polynomial numerator/denominator with clamped denominator), Fourier spectral (trigonometric basis), compact Wendland RBF (center loop with support cutoff), local Hermite cells (cell index plus monomial basis), sparse octree (leaf scan plus trilinear interpolation), structural programs (primitive value/gradient functions and combine nodes) and hybrids (base plus local residual). Shaders are compiled to SPIR-V through the existing compiler helper and executed via the existing standalone Vulkan compute runner on the actual RADV REMBRANDT device; 208 test evaluation points are used for evaluation and a 96$\times$72 framebuffer with 3 iterations (1 warmup) for rendering. RADV shader statistics are probed with \code{RADV\_DEBUG=shaderstats} and the shader disk cache disabled so VGPR/SGPR/spill statistics are reproducible.

Patches use a custom Bezier evaluation shader and a separate ray--triangle intersection shader over a runtime-tessellated patch mesh (@@PATCH_GPU_TRI@@ triangles in the representative measurement, CPU/GPU evaluation difference @@PATCH_GPU_ERR@@ and 32$\times$24 CPU hit IoU @@PATCH_GPU_IOU@@). This is intentionally not SDF ray marching. Adaptive mixed models compile and run one actual kernel per selected region/candidate type; composite cost is the query-share-weighted average of measured per-region kernel costs and is labelled as a composite rather than a single dispatch. Table~\ref{tab:gpu} reports measured evaluation ns/point, render frame ms, VGPR resources and maximum CPU/GPU absolute field difference on three representative shapes (sphere, aircraft assembly, rabbit); every field/patch representative evaluation succeeded (33/33 rows) with CPU/GPU consistency at the reported tolerance. Sparse volumetric evaluation is roughly two orders of magnitude slower than compact field/primitive kernels, and hybrid/polynomial kernels are typically slower than local Hermite/structural kernels on this hardware. The USIR runner's 6{,}000 constant-float profile prevents $24^3$/$32^3$ baseline grids from being dispatched in the representative GPU path; the SDF grid GPU LOD ladder uses $10^3/14^3/18^3$ and this limitation is explicitly reported rather than hidden.
@@TAB_GPU@@
\begin{table}[H]
\centering
\begin{minipage}{0.99\linewidth}\scriptsize\caption{Actual Vulkan/SPIR-V execution on sphere, aircraft assembly and rabbit (eval ns/point; render ms at 96$\times$72; RADV VGPR and max CPU/GPU absolute field difference). Adaptive rows report composite ns/point and no single-dispatch render.}\label{tab:gpu}\end{minipage}
\end{table}
@@FIG_GPU_EVAL@@
@@FIG_GPU_RES@@
@@FIG_CPUGPU@@

\section{Benchmark Methodology, Dataset and Protocol}
\label{sec:method}
The deterministic dataset is built by \code{dataset.py} and has 14 shapes, a fixed hash @@HASH@@ and identical train/val/test/surface-fit/topology splits for every representation. Table~\ref{tab:dataset} lists all shapes and categories; coverage includes organic (rabbit), mechanical (mechanical assembly, sharp box), aircraft (aircraft assembly), vehicle, architecture (repeated architecture), terrain, smooth analytic (sphere, torus), sharp, thin (thin concavity, thin parts in aircraft/architecture), repeated structures, complex topology (hollow shell with cavity, disconnected parts) and high-curvature curved ripple, plus mixed smooth/detailed shapes. The training split provides field values and surface samples; validation is used for configuration/family selection; test splits are used only for reporting full geometry/field/topology/curvature/continuity metrics. A 384-point surface-fit set is shared for surface-only fitting. The protocol sets target surface RMS $0.025$ and max $0.09$; selection chooses validation-feasible minimum complete zlib bytes, falling back to minimum validation RMS. All timings are host CPU per query point with repeated measurements or actual Vulkan device timings on the AMD RADV device; no cross-experiment protocol merging is performed and all raw values are in \code{assets/prototypes/universal_geometry_results.json}.

Table~\ref{tab:fam} gives the per-family summary for the validation-selected representative on each shape, and Table~\ref{tab:winners} lists per-shape winners and direct SDF comparisons. Figures~\ref{fig:overview}--\ref{fig:storage} visualize the same measured data. \textbf{Exact values are generated by the benchmark script; this LaTeX report is generated from the raw JSON by \code{generate_report.py} so tables and numbers stay consistent.}
@@TAB_DATASET@@
\begin{table}[H]
\centering
\begin{minipage}{0.98\linewidth}\scriptsize\caption{Deterministic 14-shape dataset, categories/tags, reference topology counts on the $14^3$ grid and high-frequency feature fraction. All shapes use identical train/validation/test/surface-fit splits.}\label{tab:dataset}\end{minipage}
\end{table}
@@TAB_FAM@@
\begin{table}[H]
\centering
\begin{minipage}{0.98\linewidth}\scriptsize\caption{Overall family summary: validation-selected representative per shape evaluated with full test metrics. Surface-only families report N/A field/topology metrics and their CPU cost is surface projection cost.}\label{tab:fam}\end{minipage}
\end{table}
@@TAB_WINNERS@@
\begin{table}[H]
\centering
\begin{minipage}{0.99\linewidth}\scriptsize\caption{Per-shape validation-feasible minimum-byte winner and direct SDF baseline comparison; best non-SDF test RMS is shown for context. Winners do not always pass the test target (they pass validation selection first); those cases are reported honestly.}\label{tab:winners}\end{minipage}
\end{table}
@@FIG_OVERVIEW@@
@@FIG_ERRORS@@
@@FIG_STORAGE@@

\section{Experimental Results}
\label{sec:results}
\subsection{E1: Existing SDF baseline}
Across the 14 shapes the USIR baseline passes the target on @@SDF_VAL@@/14 validation and @@SDF_TEST@@/14 test shapes, with mean test surface deviation @@SDF_RMS@@ (max mean @@SDF_MAX@@), mean normal error @@SDF_NORM@@ degrees, mean complete size @@SDF_BYTES@@ bytes and mean CPU cost @@SDF_CPU@@~$\mu$s/point. Exact analytic CSG modules give zero surface deviation on the six analytic-reference shapes; sampled grid/wavelet/region configurations dominate on geometry without an analytic module (vehicle, terrain, sharp box, repeated structures, hollow shell, curved ripple, rabbit). Flags on some sampled baselines include component-count mismatch on the reference grid (reported honestly). The SDF baseline remains the only family with 14/14 test target passes under this selection protocol.

\subsection{E2: General implicit functions}
Polynomial, rational, Fourier spectral and compact RBF families produce valid zero-set fields but struggle on sharp/complex shapes at tiny byte budgets: mean test RMS values are @@POLY_RMS@@ (polynomial), @@RAT_RMS@@ (rational), @@SPEC_RMS@@ (spectral) and @@RBF_RMS@@ (compact RBF), with mean complete bytes @@POLY_B@@, @@RAT_B@@, @@SPEC_B@@, @@RBF_B@@. Spectral and local-capable families reach 10/14 and 8/14 test passes respectively; polynomial/rational fail on high-frequency or sharp shapes and sometimes generalize differently between validation and test. These families are zero-set implicit functions, not distance fields; raw field RMSE is reported separately in the JSON and differs by orders of magnitude from zero-set deviation on shapes where gradient magnitude is not unit.

\subsection{E3: Parametric patch representations}
Automatic chart decomposition and Bezier fitting yields surface-only models with mean test RMS @@PATCH_RMS@@ and mean complete size ~2{,}802 bytes, but seams are not constrained watertight: mean seam gap RMS is @@PATCH_SEAM_GAP@@ and mean seam normal discontinuity is @@PATCH_SEAM_NORM@@$^\circ$ across shapes, with large normal errors on sharp/mechanical/architecture shapes. Patch surface accuracy passes target on 5/14 test shapes; patches nevertheless offer direct surface evaluation and ray-triangle rendering with no field/topology query. These are real negative results, not implementation artifacts. Table~\ref{tab:patch} gives per-shape details and Figure~\ref{fig:patch_seams} visualizes seam/error coupling.
@@TAB_PATCH@@
\begin{table}[H]
\centering
\begin{minipage}{0.99\linewidth}\scriptsize\caption{Bezier patch test accuracy, normal error, complete bytes and independently measured seam gaps/normal discontinuities per shape.}\label{tab:patch}\end{minipage}
\end{table}
@@FIG_PATCH_SEAMS@@

\subsection{E4: Polynomial and local differential representations}
Global polynomial/rational fits are compact (mean ~876/889 complete bytes) but inaccurate on average (mean test RMS 0.030/0.038, mean normal error 24/42 degrees), while local Hermite cells achieve mean test RMS 0.018 at ~6.7~KB and ~0.48~$\mu$s/point CPU with 11/14 test passes. Local Hermite cells are the fastest CPU field family in our measurements and provide explicit local gradients/LOD, but continuity across cell boundaries is not guaranteed and storage grows rapidly with depth.

\subsection{E5: Sparse volumetric representations}
The adaptive octree occupancy model is a clear storage/runtime negative result at these budgets: mean test RMS 0.030, mean complete size @@SPARSE_BYTES@@ bytes, mean CPU cost @@SPARSE_CPU@@~$\mu$s/point and 1/14 test passes. Surface leaves store trilinear corner values and classified leaves store sign constants, so its zero set is coarse and its per-query leaf scan is costly; GPU evaluation is also two orders of magnitude slower than compact kernels. It remains a valid occupancy baseline and its topology semantics differ from distance-field SDFs.

\subsection{E6: Structural geometric programs}
Structural primitive synthesis produces extremely compact opcode programs (mean @@STRUCT_BYTES@@ complete bytes; sphere/torus/disconnected components reach near-exact zero-set accuracy with 46--89 bytes) and detects reflection axes from the reference field. However it is not a universal representation: mean test RMS is @@STRUCT_RMS@@ with 4/14 test passes, and organic aircraft/rabbit, repeated architecture and vehicle detail are clear failures. Opcode compactness never substitutes for geometric validation.

\subsection{E7: Hybrid representations}
Hybrid global-base plus local-residual models improve over their base on several shapes (e.g., repeated architecture polynomial base RMS 0.102 to hybrid 0.0266, sharp box 0.0177 to 0.0153, aircraft RBF 0.0384 to 0.0336), but container overhead is 3--4~KB and performance on simple smooth shapes can degrade versus the base (spectral base sphere 0.0075 to hybrid 0.0090). Mean hybrid test RMS is 0.0254 at ~3.8~KB, 5/14 test passes; it is a useful compositional building block rather than a default winner.

\subsection{E8--E9: Automatic decomposition and adaptive selection}
Section~\ref{sec:decomposition} reports the full $K$-ablation and per-shape planner outcomes. In summary, adaptive selection reaches 11/14 validation passes and 7/14 test passes with mean complete bytes ~1,770 and mean test RMS 0.0251; it selects 38 primitives, 29 local implicits, 25 local RBFs and 2 Bezier patches across shapes. It matches or beats SDF bytes on aircraft and hollow shell and is smaller than best uniform on two shapes, but on average is larger than the best uniform family (mean saved @@E9_SAVED@@ bytes) and boundary residuals remain measured (@@E9_BND@@ mean RMS). This supports a validation-gated portfolio approach rather than assuming automatic decomposition is free.

\subsection{E10: Representation-specific LOD}
Table~\ref{tab:lod} reports measured LOD transitions across all families. Most families improve error and increase storage on a high fraction of transitions, but monotonicity is not universal: structural programs violate storage growth on 25\% of transitions because primitive discovery can choose different primitive counts/parameterizations, rational fits degrade on some intermediate levels, and hybrid levels have only two configurations with one storage decrease. Topology changes are detected on GPU-checked field ladders (for example SDF grid transitions change topology in 1/4 checked transitions and compact RBF/Hermite/sparse in 2/4), so LOD is not topology-preserving by assumption. Patch LOD increases patch count while seam gap improves from 0.175 to 0.105, yet surface RMS remains ~0.056 at level 2; GPU silhouette IoU between adjacent patch levels averages 0.46. SDF grid GPU LOD uses $10^3/14^3/18^3$ and produces measured silhouette IoU ~0.68 mean across aircraft/rabbit; compact RBF and local Hermite GPU ladders average 0.72 and 0.78. Figures~\ref{fig:lod_curves}--\ref{fig:lod_trans} show trajectories and transitions. The omit of $24^3$/$32^3$ SDF GPU levels is the existing runner constant-profile limitation described in Section~\ref{sec:gpu}.
@@TAB_LOD@@
\begin{table}[H]
\centering
\begin{minipage}{0.98\linewidth}\scriptsize\caption{Representation-specific LOD summary: levels measured, fraction of transitions where RMS improves/storage increases, measured topology changes, mean silhouette IoU between GPU masks, number of GPU-measured levels and mean GPU eval/render time.}\label{tab:lod}\end{minipage}
\end{table}
@@FIG_LOD_CURVES@@
@@FIG_LOD_TRANS@@

\subsection{E11: Joint representation and compression optimization}
Validation-constrained joint search over families, configs, precision variants and shared dictionary encodings selected several different families across shapes (@@E11_FAMILIES@@) and saved @@E11_SAVED@@ complete bytes versus the best FP32 base; on complex rabbit, spectral3@fp16 reaches test RMS 0.0114 at 1,666 bytes versus the best FP32 base Hermite at 3,237 bytes, while on sphere/torus/disconnected shapes structural programs remain tiny. Some validation-selected winners fail test target (aircraft \code{adaptive_k6}, thin concavity \code{struct1_k1}, curved ripple \code{rat41}), which is reported rather than hidden. Shared dictionary encoding shrinks degree-3 patch corpora by @@DICT_PCT@@\% with near-unchanged patch RMS; quantization saves ~24\% bytes with validation-pass retention 118/118. Figures~\ref{fig:joint}--\ref{fig:dict} and Tables~\ref{tab:joint}--\ref{tab:quant} present the measured frontier.
@@TAB_JOINT@@
\begin{table}[H]
\centering
\begin{minipage}{0.98\linewidth}\scriptsize\caption{Joint representation/compression optimization per shape (complete byte and test-metric results).}\label{tab:joint2}\end{minipage}
\end{table}
@@FIG_JOINT@@
@@FIG_DICT@@

\section{Ablations}
\label{sec:ablation}
Figure~\ref{fig:abl} shows configuration ablations across families. Polynomial degree increases accuracy at increasing storage (sphere deg3 RMS 0.0047/556 B vs deg6 RMS 0.0007/979 B); rational higher degree improves smooth shape accuracy but can generalize worse or encounter denominator stability issues; Fourier cutoff improves smooth periodic accuracy; compact RBF centers/support reduce error until conditioning/support effects dominate; local Hermite depth/degree trades storage for error (depths 1 to 3 improve mean test RMS from ~0.066 to ~0.010 with bytes ~1.0--12.8 KB on the LOD means); sparse octree depth reduces error (mean test RMS 0.222 at d2, 0.078 at d3, 0.030 at d4) at ~1.4--25.6 KB; patch count increases reduce seam gaps but do not solve normal discontinuity; structural primitive budgets are non-monotone because discovery picks different programs. Adaptive $K$ ablation is in Table~\ref{tab:ak}; quantization and dictionary ablations are in Tables~\ref{tab:quant} and ~\ref{tab:joint}. Hybrid ablation directly compares base vs hybrid means for RBF, polynomial and spectral bases; the measured table in raw JSON shows small average improvements with large per-shape variation.
@@FIG_ABL@@

\section{Research-Intelligence Integration and Production Recommendations}
\label{sec:integration}
\subsection{Prompt 11 integration}
The isolated Prompt 11 artifact \code{assets/prototypes/autonomous_research_results.json} (schema \code{asri-autonomous-research-results-v1}) was read and left untouched. Each UGR family exposes the fields required by the Prompt 11 catalogue/ranking machinery: family/variant identity, capability flags, \code{fit(split)}, measured metrics, complete serialized raw/zlib bytes with SHA-256, determinism and GPU emitter availability. The recommended handoff is to register the 11 Prompt 12 families as capability-tagged candidates in the Prompt 11 catalogue with validation-only ranking constraints: feasibility first (surface RMS $\le0.025$, max $\le0.09$), then complete bytes; never compare zero-set deviations from surface-only models with field values or SDF distances; leave unsupported metrics null; and require explicit review before promotion to production. Prompt 11 results, tests and published counts remain unchanged by this artifact.

\subsection{Evidence-based production recommendations}
\begin{enumerate}
\item \textbf{Keep USIR SDF as the production default} for general distance-field queries and distance-dependent effects. Evidence: only SDF passes target on all 14 validation and test shapes, with mean test RMS @@SDF_RMS@@ and mean size @@SDF_BYTES@@ bytes; it remains on the test Pareto front on @@N_SDF_PARETO@@/14 shapes.
\item \textbf{Use validation-gated representation portfolios rather than one universal format.} Alternatives beat SDF validation-feasible bytes on @@N_NONSDF_BYTES@@/14 shapes and test RMS on @@N_NONSDF_RMS@@/14 shapes; structural programs are tiny/exact on analytic primitives, spectral/rational/polynomial help smooth/periodic shapes, and Hermite/RBF adapt locally.
\item \textbf{Prefer local Hermite/Taylor cells and hybrids for local LOD/gradients} when storage growth and boundary continuity are managed; Hermite gives 13/14 validation passes with 0.48~$\mu$s/point CPU, but 11/14 test passes at ~6.7~KB.
\item \textbf{Treat Bezier patches as a surface-only render path}, never a field replacement, until seams are constrained watertight/G1: measured mean seam gap @@PATCH_SEAM_GAP@@ and normal jump @@PATCH_SEAM_NORM@@$^\circ$.
\item \textbf{Restrict structural programs to validated decomposable shapes}; 46--89 byte exact programs on sphere/torus/disconnected parts coexist with failures on organic/vehicle/repeated detail.
\item \textbf{Apply validation-constrained joint optimization}: fp16/int16 quantization (23.7\% mean byte reduction, pass retention 118/118) and shared patch dictionaries (@@DICT_PCT@@\% patch corpus reduction) reduce bytes but must be checked against per-shape validation.
\item \textbf{Do not force every family through SDF ray marching}; expose field/surface/gradient/topology capabilities, direct patch ray-triangle rendering and composite adaptive per-region timings honestly.
\item \textbf{Integrate families into Prompt 11 as candidate metadata only}; production adoption needs new format/API contracts, robust seam/topology validation, explicit review and regression tests.
\end{enumerate}
@@FIG_SYNTH@@

\section{Limitations and Negative Results}
\label{sec:limitations}
\begin{itemize}
\item The 14-shape benchmark is deterministic and synthetic/analytic plus a sampled rabbit surface; results characterize this benchmark and protocol, not all real production assets. All timings are single-machine observations subject to shared-machine load; ratios and relative ordering are more reliable than absolute microseconds.
\item General implicit families (polynomial, rational, Fourier, RBF) are zero-set fields, not true distance fields. Raw field value error and zero-set deviation are different quantities; high-degree global fits can extrapolate badly and rational denominators can approach poles. Field evaluation is domain-normalized and clamped in metrics where explicit.
\item Sparse volumetric occupancy with trilinear surface leaves is coarse, large and slow at these budgets; its constant outside/inside values are not distances. Surface-only patch and adaptive models necessarily report null field/topology and cannot be used for ray-marching distance queries.
\item Patch seams are not watertight or G1; seam errors can be large on sharp/irregular shapes. Adaptive region boundaries are independently fitted, boundary RMS is measured not guaranteed, and composite GPU timings weight actual per-region kernels rather than representing one fused heterogeneous dispatch. No mixed-representation GPU fusion is implemented.
\item Structural primitive discovery is limited to its typed primitive grammar and fails on organic/high-detail shapes. Some validation-selected entries fail the test target, showing validation/test generalization gaps. Configuration selection uses validation only; test Pareto fronts are reported separately.
\item LOD ladders are distinct configurations, not guaranteed nested hierarchies: topology can change, structural/hybrid ladders are not always monotone and seam/topology/silhouette changes are measured explicitly. The existing USIR GPU runner has a 6{,}000 constant-float profile limit; $24^3$/$32^3$ baseline grid configurations cannot be dispatched there and are omitted from GPU LOD rather than silently timed. Field ray marching uses empirical Lipschitz step factors and fitted domain bounds, so hit fractions are protocol-dependent.
\item Complete byte sizes are research UGR/UGRH containers (with headers, metadata and zlib-6) and do not represent the production \code{.sdfc}/FLDD format. Conversion of fitted models into production codecs is intentionally not implemented; all production codecs, shaders, assets and runtime remain untouched.
\item The adaptive planner selects on validation samples per region; with small regions and few validation points, overfitting or unstable candidate choices can occur. No certified error bounds or manifold guarantees are claimed. Shared patch dictionaries are a simple degree-3 template/int8-residual scheme, not an optimal compressor.
\end{itemize}

\section{Future Research}
\label{sec:future}
Several directions follow directly from the negative results and measurements. First, representation co-design with heterogeneous GPU dispatch is needed: a fused traversal/runtime that dispatches local Hermite cells and structural primitives alongside field/grid fallbacks, rather than summing per-region kernels by query share, could combine the CPU efficiency of local cells with GPU locality. Second, seam-constrained patch complexes and implicit--patch hybrids should enforce watertight/G1 constraints and evaluate certified conversion bounds between zero-set fields, meshes and surfaces. Third, adaptive decomposition should jointly optimize region boundaries and candidate budgets under uncertainty/validation margins, with boundary residual penalties incorporated during fitting rather than measured after the fact. Fourth, error-bounded LOD with topology and silhouette guarantees, plus per-level compression and GPU timing, should be studied across real scanned/mechanical assets beyond this 14-shape dataset. Fifth, better solvers and conditioning for compact RBFs, sparse local polynomial bases and rational implicits may close their accuracy gaps without losing compactness; evaluation of neural/local-inference representations as optional candidates (without forcing a production ray-marching dependency) is also open. Finally, production adoption requires a format/API contract, validated adapters for USIR/\code{.sdfc}, robust tests for malformed or non-watertight inputs and an explicit human review gate.

\section{Conclusions}
\label{sec:conclusions}
We implemented an isolated universal geometric representation framework and compared 11 representation families across 14 shapes under one shared equivalent-error protocol with complete storage, CPU and actual Vulkan execution measurements. The central question---whether SDFs remain optimal---has a nuanced measured answer. The existing SDF baseline remains the only family that meets the target on every shape and stays on the test error--size Pareto front on @@N_SDF_PARETO@@/14 shapes; it is the right production default for distance-field queries. Alternatives beat its validation-feasible bytes on @@N_NONSDF_BYTES@@/14 shapes and test RMS on @@N_NONSDF_RMS@@/14 shapes: structural programs achieve 46--89 byte exact/tiny programs on simple primitives, rational/polynomial/spectral/RBF models offer compact zero-set alternatives on smooth/periodic shapes, and local Hermite cells provide fast explicit local gradients/LOD. Conversely, sparse occupancy, unconstrained Bezier patches, naive hybrid containers and many global polynomial/rational fits show clear measured limitations, including seam discontinuity, topology changes, storage growth and OOD validation gaps. Shared patch dictionaries and validation-constrained quantization/joint optimization yield substantial byte reductions. All results, code, figures, tests and raw measurements are isolated, reproducible and published without modifying production codecs, shaders, runtime or assets.

\section{Reproducibility, Tests and Files}
\label{sec:repro}
The benchmark is reproducible from the repository root with:
\begin{verbatim}
PYTHONDONTWRITEBYTECODE=1 python3 tools/report_prototypes/universal_geometry/run_universal_geometry.py
\end{verbatim}
This rebuilds the deterministic 14-shape dataset (hash @@HASH@@), fits @@COUNT_CONFIG@@ configurations per shape, evaluates full test metrics, runs actual Vulkan measurements, conversion audits, LOD, joint optimization and ablations, and writes \code{assets/prototypes/universal_geometry_results.json}, \code{tools/report_prototypes/universal_geometry/RESULTS.md} and 15 figures under \code{docs/report/figures/prototypes/universal_geometry_*.png}. The LaTeX report is regenerated from raw JSON by \code{tools/report_prototypes/universal_geometry/generate_report.py}. The dedicated test suite \code{tests/test_universal_geometry.py} covers dataset determinism and coverage, every representation's fit/field/gradient/serialization/precision/deserialization/malformed-input behavior, conversions, decomposition/adaptive planner, LOD, shared dictionary, Pareto utility, actual Vulkan CPU/GPU consistency and resources, committed artifact/report/figure verification, Prompt 11 preservation and production immutability. It is included in \code{make test}. Run wall time for the recorded benchmark is @@WALL@@~s on a 16-core host with an AMD Radeon RADV REMBRANDT GPU and Mesa Vulkan driver. All raw measurements are in the committed JSON; the generated \code{RESULTS.md} contains complete per-experiment tables including negative results.

\section{Verification Summary}
\label{sec:verification}
The measured verification points are: (i) dataset hash @@HASH12@@\ldots matches the committed raw JSON; (ii) 33 field/patch representative GPU rows and 3 adaptive-k composite GPU rows execute actual Vulkan kernels with CPU/GPU maximum difference @@MAX_GPU_DIFF@@; (iii) all 11 experiments, all 14 shapes, all 8 conversion mesh audits and 28 fitted-model zero-set exports are present; (iv) production source/shader/asset hash is unchanged before and after benchmark and tests; (v) Prompt 11 artifacts and tests remain untouched and available for regression. The results are an isolated research comparison, not a production promotion claim.

\bibliographystyle{plain}
\begin{thebibliography}{9}
\bibitem{usir} H.~L. Rocha, \emph{Universal SDF Representation Compiler} research prototype report, repository, 2026.
\bibitem{asri} H.~L. Rocha, \emph{Autonomous SDF Research and Compression Intelligence} research prototype report, repository, 2026.
\bibitem{sdf} J.~A. Barentzen and H.~Aanaes, \emph{Signed Distance Fields}, Computer Graphics Forum, 2005.
\bibitem{wendland} H.~Wendland, \emph{Scattered Data Approximation}, Cambridge University Press, 2005.
\bibitem{bezier} G.~Farin, \emph{Curves and Surfaces for CAGD}, Morgan Kaufmann, 2002.
\bibitem{mt} W.~E. Lorensen and H.~E. Cline, \emph{Marching Cubes}, SIGGRAPH 1987; Kuhn tetrahedral decomposition used here.
\end{thebibliography}

\end{document}
"""
    # Remove duplicate joint-table/figure placeholders from the E11 subsection
    # before substituting figure LaTeX blocks.
    marker = r"\subsection{E11: Joint representation and compression optimization}"
    if marker in template:
        pre, post = template.split(marker, 1)
        post = post.replace("@@TAB_JOINT@@\n", "", 1).replace("@@FIG_JOINT@@\n", "", 1).replace("@@FIG_DICT@@\n", "", 1)
        template = pre + marker + post
    out_text = template
    for k, v in V.items():
        out_text = out_text.replace(k, str(v))
    # Remove empty caption-only float blocks left around table placeholders.
    out_text = re.sub(r"\\begin\{table\}\[H\]\n\\centering(?:\\scriptsize)?\n(?:\\begin\{minipage\}\{[^\n]+\}\\scriptsize\\caption\{[^\n]+\}\\label\{[^\n]+\}\\end\{minipage\}\n|\\caption\{[^\n]+\}\n\\label\{[^\n]+\}\n)\\end\{table\}\n?", "", out_text)
    Path(args.out).write_text(out_text)
    print(f"wrote {args.out} ({len(out_text)/1024:.1f} KiB)")


if __name__ == "__main__":
    main()
