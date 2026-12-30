#!/usr/bin/env python3
"""Publication-quality figures generated only from Prompt 13 measured results."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2",
          "#9d755d", "#eeca3b", "#ff9da6", "#79706e", "#bab0ac"]
PREFIX = "universal_geometry_compiler_"


def _num(x: Any) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def generate_all(results: Dict[str, Any], fig_dir: Path) -> List[Dict[str, str]]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.2, "axes.grid": True, "grid.alpha": 0.25,
                         "figure.dpi": 150, "savefig.bbox": "tight",
                         "axes.spines.top": False, "axes.spines.right": False})
    figs: List[Dict[str, str]] = []
    ex = results["experiments"]
    abl = results["ablations"]
    ds = results["dataset"]
    shapes = ds["shape_names"]
    e1 = ex["existing_sdf_only_pipeline"]
    e2 = ex["specialized_without_interoperability"]
    e3 = ex["unified_representation_graph"]
    e4 = ex["hybrid_spatial_decomposition"]
    e5 = ex["cross_representation_compilation"]
    e6 = ex["automatic_execution_strategy_selection"]
    e7 = ex["unified_gpu_dispatch"]
    e8 = ex["specialized_gpu_pipelines"]
    e9 = ex["representation_specific_lod"]
    e10 = ex["combined_universal_system"]

    def save(fig, slug: str, caption: str):
        name = PREFIX + slug + ".png"
        path = fig_dir / name
        fig.savefig(path)
        plt.close(fig)
        figs.append({"name": name, "path": f"docs/report/figures/prototypes/{name}", "caption": caption})
        print(f"  figure {path.name}")

    # ---------------------------------------------------------------- 1 overview
    fig, axs = plt.subplots(2, 2, figsize=(12.4, 8.2))
    ax = axs[0, 0]
    e1m = {r["shape"]: r for r in e1["rows"]}
    e3m = {r["shape"]: r for r in e3["rows"]}
    idx = np.arange(len(shapes))
    w = 0.27
    ax.bar(idx - w, [_num(e1m[s]["test"]["surface_rms"]) for s in shapes], width=w,
           color="#4c78a8", label="E1 SDF-only")
    ax.bar(idx, [_num(e3m[s]["test"]["surface_rms"]) for s in shapes], width=w,
           color="#54a24b", label="E3/E10 auto unified")
    ax.bar(idx + w, [_num(e1m[s]["test"]["surface_max"]) for s in shapes], width=w,
           color="#f58518", alpha=0.75, label="E1 max")
    ax.axhline(results["protocol"]["targets"]["surface_rms"], color="#444", ls="--", lw=1)
    ax.set_xticks(idx); ax.set_xticklabels(shapes, rotation=55, ha="right", fontsize=6)
    ax.set_ylabel("test surface deviation")
    ax.set_title("Per-shape accuracy: SDF-only baseline vs unified system", fontsize=9)
    ax.legend(fontsize=6.2, ncol=2)
    ax = axs[0, 1]
    ax.bar(idx - w, [_num(e1m[s]["compile"]["container_zlib_bytes"]) for s in shapes], width=w,
           color="#4c78a8", label="E1 SDF-only")
    ax.bar(idx, [_num(e3m[s]["compile"]["container_zlib_bytes"]) for s in shapes], width=w,
           color="#54a24b", label="E3/E10 auto unified")
    ax.set_yscale("log")
    ax.set_xticks(idx); ax.set_xticklabels(shapes, rotation=55, ha="right", fontsize=6)
    ax.set_ylabel("UGC1 zlib-6 bytes (log)")
    ax.set_title("Per-shape complete container size", fontsize=9); ax.legend(fontsize=6.2)
    ax = axs[1, 0]
    labels = ["E1\nSDF-only", "E2\nbest single", "E3\nunified graph", "E10\ncombined"]
    rms = [e1["summary"]["mean_test_surface_rms"],
           float(np.mean([w_["test"]["surface_rms"] for w_ in e2["winners"] if w_["test"]["surface_rms"] is not None])),
           e3["summary"]["mean_test_surface_rms"], e10["summary"]["mean_test_surface_rms"]]
    ax.bar(range(len(labels)), rms, color=["#4c78a8", "#f58518", "#54a24b", "#e45756"])
    ax.axhline(results["protocol"]["targets"]["surface_rms"], color="#444", ls="--", lw=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("mean test surface RMS")
    ax.set_title("Experiment mean test error (same 14-shape protocol)", fontsize=9)
    for i, v in enumerate(rms):
        ax.text(i, v + 0.0008, f"{v:.4f}", ha="center", fontsize=6.5)
    ax = axs[1, 1]
    zb = [e1["summary"]["mean_container_zlib_bytes"],
          float(np.mean([w_["container_zlib_bytes"] for w_ in e2["winners"] if w_["container_zlib_bytes"]])),
          e3["summary"]["mean_container_zlib_bytes"], e10["summary"]["mean_container_zlib_bytes"]]
    ax.bar(range(len(labels)), zb, color=["#4c78a8", "#f58518", "#54a24b", "#e45756"])
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("mean complete zlib bytes")
    ax.set_title("Experiment mean container bytes", fontsize=9)
    for i, v in enumerate(zb):
        ax.text(i, v + 120, f"{v:,.0f}", ha="center", fontsize=6.5)
    fig.tight_layout()
    save(fig, "overview", "E1/E2/E3/E10 overview: per-shape test surface error and complete UGC1 zlib bytes plus mean comparisons on the same 14-shape dataset.")

    # ---------------------------------------------------------------- 2 E2 family comparison
    fig, axs = plt.subplots(2, 2, figsize=(12.2, 8.2))
    fams = list(e2["summary"]["family_summary"].keys())
    fsum = e2["summary"]["family_summary"]
    ax = axs[0, 0]
    for i, f in enumerate(fams):
        s = fsum[f]
        ax.scatter(_num(s["mean_container_zlib_bytes"]), _num(s["mean_test_rms"]),
                   s=55, color=COLORS[i % len(COLORS)], label=f, zorder=3)
        ax.annotate(f.replace("_implicit", "").replace("_spectral", "").replace("_", " "),
                    (_num(s["mean_container_zlib_bytes"]), _num(s["mean_test_rms"])),
                    xytext=(3, 3), textcoords="offset points", fontsize=5.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axhline(results["protocol"]["targets"]["surface_rms"], color="#444", ls="--", lw=1)
    ax.set_xlabel("mean UGC1 zlib bytes (log)"); ax.set_ylabel("mean test surface RMS (log)")
    ax.set_title("E2: isolated specialized families (no interoperability)", fontsize=9)
    ax = axs[0, 1]
    x = np.arange(len(fams))
    ax.bar(x - 0.2, [fsum[f]["val_feasible"] for f in fams], width=0.4, color="#4c78a8", label="validation feasible")
    ax.bar(x + 0.2, [fsum[f]["test_pass"] for f in fams], width=0.4, color="#f58518", label="test pass")
    ax.set_xticks(x); ax.set_xticklabels([f.replace("_", "\n") for f in fams], fontsize=5.8)
    ax.set_ylabel(f"shapes (of {len(shapes)})"); ax.set_ylim(0, len(shapes) + 1)
    ax.set_title("E2 target feasibility per family", fontsize=9); ax.legend(fontsize=6.3)
    ax = axs[1, 0]
    counts = e2["summary"]["winner_counts"]
    if counts:
        ax.barh(range(len(counts)), list(counts.values()), color=[COLORS[i % len(COLORS)] for i in range(len(counts))])
        ax.set_yticks(range(len(counts))); ax.set_yticklabels(list(counts.keys()), fontsize=6.5)
        ax.invert_yaxis(); ax.set_xlabel("shapes selected by validation-only rule")
    ax.set_title("E2 best single-family winners", fontsize=9)
    ax = axs[1, 1]
    ax.bar(x, [fsum[f]["mean_cpu_eval_us_per_point"] for f in fams],
           color=[COLORS[i % len(COLORS)] for i in range(len(fams))])
    ax.set_yscale("log"); ax.set_xticks(x)
    ax.set_xticklabels([f.replace("_", "\n") for f in fams], fontsize=5.8)
    ax.set_ylabel("mean CPU query µs/point (log)")
    ax.set_title("E2 CPU query cost", fontsize=9)
    fig.tight_layout()
    save(fig, "family_comparison", "E2 specialized families without interoperability: validation/test feasibility, mean test RMS vs complete bytes, winners selected using validation only, and CPU query cost.")

    # ---------------------------------------------------------------- 3 hybrid objects & reconciliation
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 3.8))
    hrows = e3["hybrid_rows"]
    names = [h["object"] for h in hrows]
    x = np.arange(len(names))
    ax = axs[0]
    ax.bar(x - 0.2, [h["test"]["surface_rms"] for h in hrows], width=0.4, color="#4c78a8", label="surface RMS")
    ax.bar(x + 0.2, [h["test"]["surface_max"] for h in hrows], width=0.4, color="#f58518", label="surface max")
    ax.axhline(results["protocol"]["targets"]["surface_rms"], color="#444", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, fontsize=6.5)
    ax.set_ylabel("deviation"); ax.set_title("Canonical hybrid sphere objects", fontsize=9); ax.legend(fontsize=6.2)
    ax = axs[1]
    bfrac = [h["boundary_objects"]["links_passed"] / max(1, h["boundary_objects"]["links_total"]) for h in hrows]
    ax.bar(x, bfrac, color="#54a24b")
    ax.set_ylim(0, 1.05); ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, fontsize=6.5)
    ax.set_ylabel("boundary links passed fraction")
    ax.set_title("Cross-family boundary contracts", fontsize=9)
    for i, h in enumerate(hrows):
        b = h["boundary_objects"]
        ax.text(i, bfrac[i] + 0.02, f"{b['links_passed']}/{b['links_total']}", ha="center", fontsize=6.5)
    ax = axs[2]
    rec = e4["summary"]["reconciliation"]
    rnames = list(rec.keys())
    xr = np.arange(len(rnames))
    ax.bar(xr - 0.2, [rec[k]["raw_seam_jump_rms"] or 0 for k in rnames], width=0.4, color="#e45756", label="raw seam jump")
    ax.bar(xr + 0.2, [rec[k]["effective_seam_jump_rms"] or 0 for k in rnames], width=0.4, color="#72b7b2", label="effective seam jump")
    ax.set_xticks(xr); ax.set_xticklabels(rnames); ax.set_ylabel("RMS field jump")
    ax.set_title("Reconciliation strategies (partition sphere)", fontsize=9); ax.legend(fontsize=6.2)
    fig.tight_layout()
    save(fig, "hybrid_boundaries", "Canonical mixed-representation sphere objects, boundary contract pass fractions, and hard/overlap/smoothstep reconciliation measured on the partition sphere.")

    # ---------------------------------------------------------------- 4 region selection / Pareto
    fig, axs = plt.subplots(2, 2, figsize=(12.4, 8.0))
    ax = axs[0, 0]
    sel_counts = [sum(r["selection_counts"].values()) for r in e4["rows"]]
    ax.bar(idx, sel_counts, color="#4c78a8")
    ax.set_xticks(idx); ax.set_xticklabels(shapes, rotation=55, ha="right", fontsize=6)
    ax.set_ylabel("regions selected"); ax.set_title("E4 automatic decomposition region count", fontsize=9)
    ax = axs[0, 1]
    fam_names = ["analytic_primitive", "local_taylor_field", "compact_rbf"]
    bottom = np.zeros(len(shapes))
    for k, fam in enumerate(fam_names):
        vals = np.array([r["selection_counts"].get(fam, 0) for r in e4["rows"]])
        ax.bar(idx, vals, bottom=bottom, color=COLORS[k], label=fam)
        bottom += vals
    ax.set_xticks(idx); ax.set_xticklabels(shapes, rotation=55, ha="right", fontsize=6)
    ax.set_ylabel("regions"); ax.set_title("Selected family per shape (validation-constrained)", fontsize=9)
    ax.legend(fontsize=6.2)
    ax = axs[1, 0]
    ax.scatter([r["candidate_count"] for r in e4["rows"]], [r["pareto_records"] for r in e4["rows"]],
               s=42, color="#54a24b")
    for r in e4["rows"]:
        ax.annotate(r["shape"], (r["candidate_count"], r["pareto_records"]), fontsize=5.4,
                    xytext=(2, 2), textcoords="offset points")
    ax.set_xlabel("candidate evaluations (4 regions)"); ax.set_ylabel("non-dominated archive records")
    ax.set_title("E4 candidate archive and Pareto fronts (4 candidates/region)", fontsize=9)
    ax = axs[1, 1]
    # plot validation scores of candidate archive per region across shapes, by family candidate
    allc: Dict[str, List[float]] = {}
    for r in e4["rows"]:
        for reg in r["region_records"]:
            for cname, c in reg["candidates"].items():
                if c.get("val_score") is not None:
                    allc.setdefault(cname, []).append(float(c["val_score"]))
    cnames = sorted(allc)
    data = [allc[c] for c in cnames]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(cnames) + 1))
    ax.set_xticklabels([c.replace("_", "\n") for c in cnames], fontsize=5.8)
    ax.set_ylabel("validation score"); ax.set_title("E4 candidate validation-score distributions", fontsize=9)
    fig.tight_layout()
    save(fig, "region_selection", "Automatic spatial decomposition, validation-constrained family selection, Pareto archive sizes and candidate validation-score distributions across the 14 shapes.")

    # ---------------------------------------------------------------- 5 boundaries
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.8))
    ax = axs[0]
    pass_frac = [(r["boundaries"]["links_passed"] / max(1, r["boundaries"]["links_total"])) for r in e4["rows"]]
    ax.bar(idx, pass_frac, color=["#54a24b" if p >= 0.999 else "#f58518" if p > 0 else "#e45756" for p in pass_frac])
    ax.set_xticks(idx); ax.set_xticklabels(shapes, rotation=55, ha="right", fontsize=6)
    ax.set_ylim(0, 1.05); ax.set_ylabel("fraction boundary links passed")
    ax.set_title("E4 boundary contract pass fraction", fontsize=9)
    ax = axs[1]
    for r in e4["rows"]:
        gx = r["boundaries"].get("max_position_gap_rms")
        gy = r["boundaries"].get("max_normal_jump_deg_mean")
        if gx is not None and gy is not None:
            ax.scatter(gx, gy, s=38, color="#4c78a8")
            ax.annotate(r["shape"], (gx, gy), fontsize=5.2, xytext=(2, 2), textcoords="offset points")
    ax.axhline(18, color="#e45756", ls="--", lw=1, label="normal tolerance 18°")
    ax.axvline(0.025, color="#f58518", ls="--", lw=1, label="position tolerance 0.025")
    ax.set_xlabel("max position gap RMS"); ax.set_ylabel("max normal jump mean (deg)")
    ax.set_title("Boundary residuals vs contract tolerances", fontsize=9); ax.legend(fontsize=5.8)
    ax = axs[2]
    grid_rows = e4["grid_ablation"]
    gshapes = sorted({g["shape"] for g in grid_rows})
    xg = np.arange(len(gshapes)); w = 0.25
    for k, grid in enumerate([(1, 1, 1), (2, 1, 2), (2, 2, 2)]):
        vals = []
        for sh in gshapes:
            m = [g for g in grid_rows if g["shape"] == sh and tuple(g["grid"]) == grid]
            vals.append(m[0]["test"]["surface_rms"] if m else float("nan"))
        ax.bar(xg + (k - 1) * w, vals, width=w, color=COLORS[k], label=f"grid {grid}")
    ax.set_xticks(xg); ax.set_xticklabels(gshapes, rotation=20, ha="right", fontsize=6)
    ax.set_ylabel("test surface RMS"); ax.set_title("Grid granularity ablation", fontsize=9); ax.legend(fontsize=5.8)
    fig.tight_layout()
    save(fig, "boundaries", "Measured boundary continuity per auto-decomposed shape, position/normal residuals against contract tolerances, and grid granularity ablation.")

    # ---------------------------------------------------------------- 6 conversions
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.9))
    cases = [c for c in e5["conversion_cases"] if c.get("ok")]
    xc = np.arange(len(cases))
    ax = axs[0]
    errs = []
    for c in cases:
        eo = c.get("error_vs_original") or {}
        errs.append(eo.get("surface_error_rms"))
    ax.bar(xc, [e if e is not None else 0 for e in errs],
           color=["#54a24b" if c.get("exact") else "#4c78a8" for c in cases])
    ax.set_xticks(xc); ax.set_xticklabels([c["target"].replace("_", "\n") for c in cases], fontsize=5.5)
    ax.set_ylabel("surface error RMS vs original"); ax.set_title("E5 sphere → target conversion loss", fontsize=9)
    ax = axs[1]
    ax.bar(xc - 0.2, [c["source_payload_bytes"] for c in cases], width=0.4, color="#79706e", label="source payload")
    ax.bar(xc + 0.2, [c["target_zlib_bytes"] for c in cases], width=0.4, color="#54a24b", label="target zlib bytes")
    ax.set_yscale("log"); ax.set_xticks(xc)
    ax.set_xticklabels([c["target"].replace("_", "\n") for c in cases], fontsize=5.5)
    ax.set_ylabel("bytes (log)"); ax.set_title("E5 conversion storage trade-off", fontsize=9); ax.legend(fontsize=6)
    ax = axs[2]
    opt = e5["cross_representation_optimization"]
    ax.bar(idx - 0.2, [r["baseline_zlib_bytes"] or 0 for r in opt], width=0.4, color="#4c78a8", label="unified graph")
    ax.bar(idx + 0.2, [r["cross_zlib_bytes"] or 0 for r in opt], width=0.4, color="#54a24b", label="cross-rep optimizer")
    ax.set_xticks(idx); ax.set_xticklabels(shapes, rotation=55, ha="right", fontsize=6)
    ax.set_ylabel("UGC1 zlib bytes"); ax.set_title("E5 cross-representation optimization", fontsize=9); ax.legend(fontsize=6)
    fig.tight_layout()
    save(fig, "conversions", "Cross-representation conversion graph case studies from analytic sphere to 11 target families and compiler cross-representation byte optimization on all 14 auto-decomposed objects.")

    # ---------------------------------------------------------------- 7 planner
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.8))
    cal = results["planner_calibration"]
    crows = cal["rows"]
    xcal = np.arange(len(crows))
    ax = axs[0]
    ax.bar(xcal, [r["gpu"].get("gpu_ms_median", 0) if r.get("gpu", {}).get("ok") else 0 for r in crows],
           color=["#4c78a8" if r["strategy"] == "analytic_ray" else "#f58518" if "patch" in r["strategy"] else "#54a24b" for r in crows])
    ax.set_yscale("log"); ax.set_xticks(xcal)
    ax.set_xticklabels([r["label"].replace("_", "\n") for r in crows], fontsize=5.8)
    ax.set_ylabel("measured single-kernel GPU ms (log)")
    ax.set_title("Planner calibration from Vulkan timings", fontsize=9)
    ax = axs[1]
    erows = e6["rows"]
    xe = np.arange(len(erows)); w = 0.35
    auto_ms = [r["auto"]["gpu"].get("gpu_ms_median") or 0 for r in erows]
    fixed_ms = [r["fixed_field_march"]["gpu"].get("gpu_ms_median") or 0 for r in erows]
    ax.bar(xe - w / 2, auto_ms, width=w, color="#54a24b", label="auto planner")
    ax.bar(xe + w / 2, fixed_ms, width=w, color="#e45756", label="fixed field-march")
    ax.set_xticks(xe); ax.set_xticklabels([r["object"].replace("auto_", "") for r in erows], rotation=25, ha="right", fontsize=5.7)
    ax.set_ylabel("measured GPU ms"); ax.set_title("E6 auto vs fixed execution strategy", fontsize=9); ax.legend(fontsize=6)
    ax = axs[2]
    # strategy usage counts over E3/E10
    strat_counts = Counter()
    for r in e3["rows"]:
        for st in r["compile"].get("strategies", {}).values():
            strat_counts[st] += 1
    if strat_counts:
        ax.barh(range(len(strat_counts)), list(strat_counts.values()), color=COLORS[:len(strat_counts)])
        ax.set_yticks(range(len(strat_counts))); ax.set_yticklabels(list(strat_counts.keys()), fontsize=6.5)
        ax.invert_yaxis(); ax.set_xlabel("regions selected")
    ax.set_title("Execution strategies selected in E3", fontsize=9)
    fig.tight_layout()
    save(fig, "planner", "Measured per-strategy GPU calibration costs, E6 automatic vs fixed field-march execution timings, and strategy usage across the 14 auto-decomposed objects.")

    # ---------------------------------------------------------------- 8 GPU unified vs specialized
    fig, axs = plt.subplots(2, 2, figsize=(12.4, 8.0))
    grows = results["gpu_detailed"]["rows"]
    gn = [r["object"].replace("auto_", "") for r in grows]
    xg = np.arange(len(gn))
    ax = axs[0, 0]
    ax.bar(xg, [r["measurement"].get("unified_gpu_ms") or 0 for r in grows], color="#4c78a8", label="unified dispatch")
    ax.bar(xg, [r["measurement"].get("specialized_total_gpu_ms") or 0 for r in grows],
           color="#f58518", alpha=0.55, label="specialized sum")
    ax.set_xticks(xg); ax.set_xticklabels(gn, rotation=15, fontsize=6.5)
    ax.set_ylabel("actual Vulkan GPU ms"); ax.set_title("E7/E8 unified vs specialized GPU time", fontsize=9); ax.legend(fontsize=6.2)
    ax = axs[0, 1]
    ax.bar(xg - 0.2, [r["measurement"].get("dispatch_count_specialized", 1) for r in grows], width=0.4,
           color="#f58518", label="specialized dispatches")
    ax.bar(xg + 0.2, [1 for _ in grows], width=0.4, color="#4c78a8", label="unified dispatches")
    ax.set_xticks(xg); ax.set_xticklabels(gn, rotation=15, fontsize=6.5)
    ax.set_ylabel("dispatches per frame"); ax.set_title("Dispatch count", fontsize=9); ax.legend(fontsize=6.2)
    ax = axs[1, 0]
    ax.bar(xg - 0.2, [r.get("unified_spv_bytes") or 0 for r in grows], width=0.4, color="#72b7b2", label="unified SPIR-V")
    ax.bar(xg + 0.2, [r["measurement"].get("specialized_total_spv_bytes") or 0 for r in grows], width=0.4,
           color="#b279a2", label="specialized total SPIR-V")
    ax.set_xticks(xg); ax.set_xticklabels(gn, rotation=15, fontsize=6.5)
    ax.set_ylabel("SPIR-V bytes"); ax.set_title("Shader code size", fontsize=9); ax.legend(fontsize=6.2)
    ax = axs[1, 1]
    for i, r in enumerate(grows):
        m = r["measurement"]
        ax.plot([i - 0.15, i + 0.15], [m.get("unified_gpu_ms") or 0, m.get("specialized_total_gpu_ms") or 0],
                color="#79706e", lw=1)
        ax.scatter(i - 0.15, m.get("unified_gpu_ms") or 0, color="#4c78a8", s=32, zorder=3)
        ax.scatter(i + 0.15, m.get("specialized_total_gpu_ms") or 0, color="#f58518", s=32, zorder=3)
        iou = (m.get("agreement_unified_vs_specialized") or {}).get("hit_mask_iou")
        ax.text(i, max(m.get("unified_gpu_ms") or 0, m.get("specialized_total_gpu_ms") or 0) * 1.05,
                f"IoU {iou:.2f}" if iou is not None else "", ha="center", fontsize=5.8)
    ax.set_xticks(xg); ax.set_xticklabels(gn, rotation=15, fontsize=6.5)
    ax.set_ylabel("ms"); ax.set_title("Paired GPU time and hit-mask IoU", fontsize=9)
    fig.tight_layout()
    save(fig, "gpu_unified_vs_specialized", "Actual Vulkan GPU timings, dispatch counts, SPIR-V code size and hit-mask agreement for unified mixed shaders versus grouped specialized kernels.")

    # ---------------------------------------------------------------- 9 GPU resources & consistency
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.8))
    ax = axs[0]
    vg = [(r["object"], (r.get("unified_radv") or {}).get("vgprs")) for r in grows]
    valid_v = [(i, v) for i, (_, v) in enumerate([(r["object"], (r.get("unified_radv") or {}).get("vgprs")) for r in grows]) if v is not None]
    if valid_v:
        ax.bar([i for i, _ in valid_v], [v for _, v in valid_v], color="#4c78a8")
        ax.set_xticks([i for i, _ in valid_v])
        ax.set_xticklabels([gn[i] for i, _ in valid_v], rotation=18, ha="right", fontsize=6)
    ax.set_ylabel("RADV VGPRs"); ax.set_title("Unified shader register usage", fontsize=9)
    ax = axs[1]
    cons = [r for r in grows if r.get("cpu_gpu_consistency")]
    xn = np.arange(len(cons))
    ax.bar(xn - 0.2, [r["cpu_gpu_consistency"]["hit_mask_iou"] for r in cons], width=0.4, color="#54a24b", label="hit IoU")
    ax.bar(xn + 0.2, [r["cpu_gpu_consistency"].get("hit_mask_agreement", 0) for r in cons], width=0.4, color="#72b7b2", label="mask agreement")
    ax.set_ylim(0, 1.05); ax.set_xticks(xn)
    ax.set_xticklabels([r["object"].replace("auto_", "") for r in cons], rotation=18, ha="right", fontsize=6)
    ax.set_ylabel("agreement vs CPU sampled rays"); ax.set_title("GPU↔CPU sampled-ray consistency", fontsize=9)
    ax.legend(fontsize=5.8)
    ax = axs[2]
    ax.bar(xn, [r["cpu_gpu_consistency"].get("depth_max_abs_diff", 0) for r in cons], color="#e45756")
    ax.set_yscale("log"); ax.set_xticks(xn)
    ax.set_xticklabels([r["object"].replace("auto_", "") for r in cons], rotation=18, ha="right", fontsize=6)
    ax.set_ylabel("max |depth difference| (log)"); ax.set_title("GPU↔CPU depth difference (common hits)", fontsize=9)
    fig.tight_layout()
    save(fig, "gpu_consistency", "Unified shader RADV register counts, CPU/GPU sampled hit-mask agreement and depth differences.")

    # ---------------------------------------------------------------- 10 LOD curves
    fig, axs = plt.subplots(2, 2, figsize=(12.4, 8.0))
    lrows = [r for r in e9["rows"] if "error" not in r]
    lfams = list(e9["summary"].keys())
    ax = axs[0, 0]
    for i, fam in enumerate(lfams):
        fr = [r for r in lrows if r["family"] == fam and r["shape"] in ("sphere", "rabbit")]
        for sh, ls in (("sphere", "-"), ("rabbit", "--")):
            rs = sorted([r for r in fr if r["shape"] == sh], key=lambda r: r["level"])
            if rs:
                ax.plot([r["level"] for r in rs], [r["test"]["surface_rms"] for r in rs],
                        ls=ls, marker="o", ms=3, color=COLORS[i % len(COLORS)], label=f"{fam} {sh}" if sh == "sphere" else None)
    ax.set_yscale("log"); ax.set_xlabel("LOD level"); ax.set_ylabel("test surface RMS (log)")
    ax.set_title("E9 representation-specific LOD error trajectories", fontsize=9)
    ax.legend(fontsize=5.4, ncol=2)
    ax = axs[0, 1]
    for i, fam in enumerate(lfams):
        fr = [r for r in lrows if r["family"] == fam and r["shape"] == "sphere"]
        rs = sorted(fr, key=lambda r: r["level"])
        if rs:
            ax.plot([r["container_zlib_bytes"] for r in rs], [r["test"]["surface_rms"] for r in rs],
                    marker="o", ms=3, color=COLORS[i % len(COLORS)], label=fam)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("UGC1 zlib bytes (log)"); ax.set_ylabel("test surface RMS (log)")
    ax.set_title("E9 sphere LOD storage vs error", fontsize=9); ax.legend(fontsize=5.5)
    ax = axs[1, 0]
    gfams = [f for f in lfams if e9["summary"][f].get("gpu_levels_measured", 0) > 0]
    for i, fam in enumerate(gfams):
        gr = [g for g in e9["gpu_rows"] if g["family"] == fam and g["shape"] == "sphere"]
        gr = sorted(gr, key=lambda g: g["level"])
        if gr:
            ax.plot([g["level"] for g in gr], [g.get("march_gpu_ms", g.get("gpu_ms_median")) for g in gr],
                    marker="o", ms=3, color=COLORS[i % len(COLORS)], label=fam)
    ax.set_yscale("log"); ax.set_xlabel("LOD level"); ax.set_ylabel("actual GPU render ms (log)")
    ax.set_title("E9 GPU LOD timing (sphere)", fontsize=9); ax.legend(fontsize=5.5)
    ax = axs[1, 1]
    rms_rates = [e9["summary"][f]["mean_rms_improves_rate"] for f in lfams if e9["summary"][f]["mean_rms_improves_rate"] is not None]
    stor_rates = [e9["summary"][f]["mean_storage_increases_rate"] for f in lfams if e9["summary"][f]["mean_storage_increases_rate"] is not None]
    ax.bar(np.arange(len(lfams)) - 0.2, [e9["summary"][f]["mean_rms_improves_rate"] or 0 for f in lfams],
           width=0.4, color="#54a24b", label="RMS improves")
    ax.bar(np.arange(len(lfams)) + 0.2, [e9["summary"][f]["mean_storage_increases_rate"] or 0 for f in lfams],
           width=0.4, color="#4c78a8", label="storage increases")
    ax.set_xticks(range(len(lfams))); ax.set_xticklabels([f.replace("_", "\n") for f in lfams], fontsize=5.8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("fraction of transitions")
    ax.set_title("E9 transition monotonicity (measured)", fontsize=9); ax.legend(fontsize=5.8)
    fig.tight_layout()
    save(fig, "lod_curves", "Representation-specific LOD ladders: error and size trajectories for all families, actual GPU LOD timing, and measured transition monotonicity rates.")

    # ---------------------------------------------------------------- 11 LOD transitions & silhouettes
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 3.9))
    ax = axs[0]
    ion = [e9["summary"][f].get("mean_silhouette_iou_prev") for f in lfams]
    valid = [(i, v) for i, v in enumerate(ion) if v is not None]
    if valid:
        ax.bar([i for i, _ in valid], [v for _, v in valid], color="#72b7b2")
        ax.set_xticks([i for i, _ in valid])
        ax.set_xticklabels([lfams[i].replace("_", "\n") for i, _ in valid], fontsize=6)
    ax.set_ylim(0, 1.05); ax.set_ylabel("mean silhouette IoU adjacent levels")
    ax.set_title("E9 GPU silhouette agreement across LOD transitions", fontsize=9)
    ax = axs[1]
    tchanges = [e9["summary"][f]["topology_changes"] for f in lfams]
    tchecks = [e9["summary"][f]["topology_checks"] for f in lfams]
    ax.bar(range(len(lfams)), tchecks, color="#bab0ac", label="checked transitions")
    ax.bar(range(len(lfams)), tchanges, color="#e45756", label="topology changed")
    ax.set_xticks(range(len(lfams))); ax.set_xticklabels([f.replace("_", "\n") for f in lfams], fontsize=5.8)
    ax.set_ylabel("transitions"); ax.set_title("E9 topology changes in LOD ladders", fontsize=9); ax.legend(fontsize=6)
    fig.tight_layout()
    save(fig, "lod_transitions", "Measured GPU silhouette IoU and topology changes between adjacent representation-specific LOD levels.")

    # ---------------------------------------------------------------- 12 precision LOD
    fig, axs = plt.subplots(1, 2, figsize=(11.8, 3.9))
    pl = e10.get("precision_lod", [])
    ax = axs[0]
    for i, fam in enumerate(["polynomial_implicit", "rational_implicit", "fourier_spectral", "compact_rbf"]):
        rs = [r for r in pl if r["family"] == fam]
        if rs:
            ax.scatter([r["fp32_zlib_bytes"] for r in rs], [r["fp16_zlib_bytes"] for r in rs],
                       s=38, color=COLORS[i], label=fam)
    lim = max([1] + [max(r["fp32_zlib_bytes"] or 0, r["fp16_zlib_bytes"] or 0) for r in pl])
    ax.plot([0, lim], [0, lim], color="#444", ls="--", lw=1)
    ax.set_xlabel("FP32 complete zlib bytes"); ax.set_ylabel("FP16 complete zlib bytes")
    ax.set_title("Precision LOD: per-model container size", fontsize=9); ax.legend(fontsize=5.8)
    ax = axs[1]
    xp = np.arange(len(pl))
    feasible = [1 if r["fp16_validation_feasible"] else 0 for r in pl]
    deltas = [r.get("fp16_rms_delta") or 0 for r in pl]
    ax.bar(xp, [-d for d in deltas], color=["#54a24b" if d <= 0 else "#e45756" for d in deltas])
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xticks(xp)
    ax.set_xticklabels([r["shape"][:6] + "\n" + r["family"][:8] for r in pl], rotation=65, ha="right", fontsize=4.8)
    ax.set_ylabel("FP32 RMS − FP16 RMS")
    ax.set_title("Precision LOD error change (green = improved/no change)", fontsize=9)
    fig.tight_layout()
    save(fig, "precision_lod", "Representation-specific precision LOD: FP32 vs FP16 complete bytes and RMS change across implicit families on four shapes.")

    # ---------------------------------------------------------------- 13 serialization
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.8))
    ser = abl["serialization"]
    ax = axs[0]
    ax.bar([0, 1], [ser["raw_bytes"], ser["zlib_bytes"]], color=["#4c78a8", "#54a24b"], width=0.55)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["raw container", "zlib-6"])
    ax.set_ylabel("bytes"); ax.set_title("UGC1 container size (hybrid partition sphere)", fontsize=9)
    for i, v in enumerate([ser["raw_bytes"], ser["zlib_bytes"]]):
        ax.text(i, v + 300, f"{v:,}", ha="center", fontsize=7)
    ax = axs[1]
    pct_head = 100.0 * ser["header_bytes"] / max(ser["raw_bytes"], 1)
    pct_pay = 100.0 * (ser["raw_bytes"] - ser["header_bytes"] - 12) / max(ser["raw_bytes"], 1)
    ax.bar([0, 1], [pct_head, pct_pay], color=["#f58518", "#72b7b2"], width=0.55)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["header metadata", "payload sections"])
    ax.set_axisbelow(True); ax.set_ylabel("% of raw container")
    ax.set_title("Serialization byte breakdown", fontsize=9)
    for i, v in enumerate([pct_head, pct_pay]):
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=7)
    ax = axs[2]
    checks = {
        "deterministic\nrepeat": ser["deterministic_repeat_equal"],
        "partial\nload": ser["partial_fraction_of_bytes"] < 1.0,
        "unknown opt\nskipped": ser["unknown_optional_region_skipped"],
        "unknown mand.\nrejected": ser["unknown_mandatory_region_rejected"],
        "corrupt CRC\nrejected": ser["corrupted_crc_rejected"],
        "newer minor\naccepted": ser["newer_minor_forward_compatible"],
        "newer major\nrejected": ser["newer_major_rejected"],
    }
    ax.bar(range(len(checks)), [1 if v else 0 for v in checks.values()],
           color=["#54a24b" if v else "#e45756" for v in checks.values()])
    ax.set_xticks(range(len(checks))); ax.set_xticklabels(list(checks.keys()), fontsize=5.5)
    ax.set_ylim(0, 1.2); ax.set_yticks([0, 1]); ax.set_title("Versioning / feature / corruption checks", fontsize=9)
    fig.tight_layout()
    save(fig, "serialization", "Deterministic UGC1 serialization size, header/payload byte breakdown, and versioning/unknown-feature/corruption validation outcomes.")

    # ---------------------------------------------------------------- 14 ablations
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.8))
    parows = abl["compiler_pass_ablation"]
    xa = np.arange(len(parows))
    ax = axs[0]
    ax.bar(xa - 0.2, [r["raw_bytes"] for r in parows], width=0.4, color="#4c78a8", label="raw")
    ax.bar(xa + 0.2, [r["zlib_bytes"] for r in parows], width=0.4, color="#54a24b", label="zlib")
    ax.set_xticks(xa); ax.set_xticklabels([r["sequence"].replace("_", "\n") for r in parows], fontsize=5.8)
    ax.set_ylabel("container bytes"); ax.set_title("Compiler pass ablation bytes", fontsize=9); ax.legend(fontsize=6)
    ax = axs[1]
    syn = abl["synthetic_cross_representation_optimization"]
    ax.bar([0, 1], [syn["baseline"]["raw_bytes"], syn["optimized"]["raw_bytes"]], color=["#e45756", "#54a24b"], width=0.55)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["baseline", "after passes"])
    ax.set_ylabel("raw container bytes")
    ax.set_title(f"Synthetic cross-rep optimization\n(-{syn['bytes_saved_raw']} raw bytes, -1 region)", fontsize=9)
    for i, v in enumerate([syn["baseline"]["raw_bytes"], syn["optimized"]["raw_bytes"]]):
        ax.text(i, v + 150, f"{v:,}", ha="center", fontsize=7)
    ax = axs[2]
    ax.bar(xa, [r["compile_sec"] * 1000 for r in parows], color="#f58518")
    ax.set_xticks(xa); ax.set_xticklabels([r["sequence"].replace("_", "\n") for r in parows], fontsize=5.8)
    ax.set_ylabel("compile wall ms"); ax.set_title("Compiler pass ablation overhead", fontsize=9)
    fig.tight_layout()
    save(fig, "ablations", "Compiler pass ablation on the hybrid partition sphere, synthetic cross-representation optimization savings, and compile-time overhead.")

    # ---------------------------------------------------------------- 15 GPU E1 USIR baseline
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 3.8))
    gr = e1["gpu_rows"]
    names = [g["shape"] for g in gr]
    x = np.arange(len(names))
    ax[0].bar(x - 0.2, [g["eval"]["gpu_ms_median"] for g in gr], width=0.4, color="#4c78a8", label="USIR eval")
    ax[0].bar(x + 0.2, [g["march"]["gpu_ms_median"] for g in gr], width=0.4, color="#54a24b", label="USIR march")
    ax[0].set_xticks(x); ax[0].set_xticklabels(names, rotation=15, ha="right", fontsize=6)
    ax[0].set_ylabel("actual Vulkan GPU ms"); ax[0].set_title("E1 USIR SDF baseline GPU execution", fontsize=9)
    ax[0].legend(fontsize=6)
    ax[1].bar(x, [g.get("eval", {}).get("cpu_gpu_max_abs_diff") or 0 for g in gr], color="#e45756")
    ax[1].set_yscale("log"); ax[1].set_xticks(x)
    ax[1].set_xticklabels(names, rotation=15, ha="right", fontsize=6)
    ax[1].set_ylabel("max CPU/GPU field difference (log)")
    ax[1].set_title("E1 USIR CPU↔GPU consistency", fontsize=9)
    fig.tight_layout()
    save(fig, "sdf_baseline_gpu", "Actual Vulkan execution of the existing USIR SDF-only baseline on representative shapes and CPU/GPU field consistency.")

    results["figures"] = figs
    return figs
