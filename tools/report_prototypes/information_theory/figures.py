#!/usr/bin/env python3
"""Publication-quality figures from Prompt 14 measured results."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2",
          "#9d755d", "#eeca3b", "#ff9da6", "#79706e", "#bab0ac"]
PREFIX = "information_theory_"
SHAPES = None


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def generate_all(results: Dict[str, Any], fig_dir: Path) -> List[Dict[str, str]]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.0, "axes.grid": True, "grid.alpha": 0.25,
                         "figure.dpi": 150, "savefig.bbox": "tight",
                         "axes.spines.top": False, "axes.spines.right": False})
    figs = []
    ex = results["experiments"]
    shapes = results["dataset"]["shape_names"]
    def save(fig, slug, caption):
        name = PREFIX + slug + ".png"
        path = fig_dir / name
        fig.savefig(path); plt.close(fig)
        figs.append({"name": name, "path": f"docs/report/figures/prototypes/{name}", "caption": caption})
        print(f"  figure {path.name}")

    # 1 overview of all methods by mean bytes/rms
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.4))
    pts = []
    for key, exp in ex.items():
        for mname, s in (exp.get("summary", {}).get("methods") or {}).items():
            if isinstance(s, dict) and s.get("mean_complete_zlib_bytes") is not None and s.get("mean_surface_rms") is not None:
                pts.append((key, mname, s["mean_complete_zlib_bytes"], s["mean_surface_rms"]))
    ax = axs[0]
    seen = set()
    for i, (key, mname, b, r) in enumerate(pts):
        ax.scatter(b, r, s=22, alpha=0.75, color=COLORS[i % len(COLORS)], label=key if key not in seen else None)
        seen.add(key)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axhline(0.025, color="#444", ls="--", lw=1, label="target RMS 0.025")
    ax.set_xlabel("mean complete zlib bytes (log)"); ax.set_ylabel("mean test surface RMS (log)")
    ax.set_title("All measured coding methods: rate vs distortion", fontsize=9)
    ax.legend(fontsize=5.4, ncol=2)
    ax = axs[1]
    # best methods per experiment (min bytes among target-passing approx)
    exp_names = list(ex.keys())
    best_bytes = []
    used_names = []
    best_rms = []
    for key in exp_names:
        vals = [p for p in pts if p[0] == key]
        if vals:
            feas = [v for v in vals if v[3] <= 0.025]
            best_bytes.append(min((v[2] for v in feas), default=min(v[2] for v in vals)))
            best_rms.append(min(v[3] for v in vals))
            used_names.append(key)
    x = np.arange(len(used_names))
    ax.bar(x, best_bytes, color="#4c78a8")
    ax.set_yscale("log"); ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", "\n") for n in used_names], fontsize=5.8)
    ax.set_ylabel("mean bytes (target-feasible best, log)"); ax.set_title("Best target-feasible mean bytes by experiment", fontsize=9)
    fig.tight_layout()
    save(fig, "overview", "Overview of all measured coding methods and experiments: mean complete zlib bytes versus mean test surface RMS, and target-feasible bytes per experiment.")

    # 2 existing baselines
    e1 = ex["existing_baselines"]["summary"]["methods"]
    names = list(e1.keys())
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 3.9))
    x = np.arange(len(names))
    ax = axs[0]
    ax.bar(x, [e1[n]["mean_complete_zlib_bytes"] for n in names], color=[COLORS[i % len(COLORS)] for i in range(len(names))])
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=5.5)
    ax.set_ylabel("mean complete zlib bytes (log)"); ax.set_title("Existing baselines: mean bytes", fontsize=9)
    ax = axs[1]
    ax.bar(x, [e1[n]["mean_surface_rms"] for n in names], color="#e45756")
    ax.axhline(0.025, color="#444", ls="--", lw=1)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=5.5)
    ax.set_ylabel("mean surface RMS (log)"); ax.set_title("Existing baselines: mean surface RMS", fontsize=9)
    ax = axs[2]
    ax.bar(x, [e1[n]["target_pass_count"] for n in names], color="#54a24b")
    ax.set_xticks(x); ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=5.5)
    ax.set_ylabel("shapes passing target (of 14)"); ax.set_title("Target pass count", fontsize=9)
    fig.tight_layout()
    save(fig, "baselines", "E1 existing compression baselines: mean complete bytes, mean surface RMS and target pass counts across the 14 shapes.")

    # 3 MDL selection
    e2 = ex["mdl_representation_selection"]
    rules = e2["summary"]["rules"]
    rnames = list(rules.keys())
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.0))
    x = np.arange(len(rnames))
    ax = axs[0]
    ax.bar(x, [rules[r]["mean_zlib_bytes"] for r in rnames], color="#4c78a8")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([r.replace("_", "\n") for r in rnames], fontsize=5.4)
    ax.set_ylabel("mean complete zlib bytes (log)"); ax.set_title("E2 MDL rules: mean bytes", fontsize=9)
    ax = axs[1]
    ax.bar(x, [rules[r]["mean_test_rms"] for r in rnames], color="#f58518")
    ax.axhline(0.025, color="#444", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([r.replace("_", "\n") for r in rnames], fontsize=5.4)
    ax.set_ylabel("mean test surface RMS"); ax.set_title("E2 MDL rules: test RMS", fontsize=9)
    ax = axs[2]
    ax.bar(x - 0.2, [rules[r]["val_target_pass_count"] for r in rnames], width=0.4, color="#72b7b2", label="val pass")
    ax.bar(x + 0.2, [rules[r]["test_target_pass_count"] for r in rnames], width=0.4, color="#e45756", label="test pass")
    ax.set_xticks(x); ax.set_xticklabels([r.replace("_", "\n") for r in rnames], fontsize=5.4)
    ax.set_ylabel("shapes (of 14)"); ax.set_title("E2 target pass counts", fontsize=9); ax.legend(fontsize=5.8)
    fig.tight_layout()
    save(fig, "mdl_selection", "MDL representation selection: mean complete bytes, test RMS and validation/test target pass counts for each selection rule.")

    # 4 entropy estimators & conditional coding
    e4 = ex["conditional_spatial_coding"]
    est = e4["entropy_estimates"]
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.9))
    ax = axs[0]
    for i, pred in enumerate(("none", "delta_x", "delta_linear")):
        es = [e for e in est if e["predictor"] == pred]
        ax.scatter([e["H0_bits_per_symbol"] for e in es], [e["H_cond_bits_per_symbol"] for e in es],
                   s=26, color=COLORS[i], label=pred)
    lim = max([_num(e["H0_bits_per_symbol"]) for e in est] + [1])
    ax.plot([0, lim], [0, lim], color="#444", ls="--", lw=1)
    ax.set_xlabel("H0 bits/symbol"); ax.set_ylabel("H(X|context) bits/symbol")
    ax.set_title("E4 conditional entropy reduction", fontsize=9); ax.legend(fontsize=6)
    ax = axs[1]
    ms = e4["summary"]["methods"]
    preds = ["none", "delta_x", "delta_linear"]
    ents = ["zlib", "huffman", "arithmetic", "context_huffman"]
    for j, ent_name in enumerate(ents):
        vals = []
        for pred in preds:
            k = f"q8_{pred}_{ent_name}"
            vals.append(ms[k]["mean_complete_zlib_bytes"] if k in ms else np.nan)
        ax.bar(np.arange(3) + (j - 1.5) * 0.2, vals, width=0.19, color=COLORS[j], label=ent_name)
    ax.set_xticks(range(3)); ax.set_xticklabels(preds, fontsize=7)
    ax.set_yscale("log"); ax.set_ylabel("mean complete zlib bytes (log)")
    ax.set_title("E4 spatial predictor × entropy coder", fontsize=9); ax.legend(fontsize=5.5)
    ax = axs[2]
    ax.scatter([e["predictability_fraction_context"] for e in est if e["predictor"] == "delta_linear"],
               [e["H_cond_bits_per_symbol"] for e in est if e["predictor"] == "delta_linear"], color="#54a24b", s=28)
    ax.set_xlabel("context predictability fraction"); ax.set_ylabel("H(X|C) bits/symbol")
    ax.set_title("E4 predictability of delta_linear residuals", fontsize=9)
    fig.tight_layout()
    save(fig, "entropy_estimators", "E4 entropy estimator behavior: conditional vs unconditional entropy, actual coder sizes across predictors/entropy coders and predictability fractions.")

    # 5 structural entropy + dictionary
    e3 = ex["entropy_structural_compression"]
    sm = e3["summary"]["methods"]
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.9))
    snames = [k for k in sm if k.startswith("structural_payload")]
    x = np.arange(len(snames))
    ax = axs[0]
    ax.bar(x, [sm[k]["mean_complete_zlib_bytes"] for k in snames], color=[COLORS[i % len(COLORS)] for i in range(len(snames))])
    ax.set_xticks(x); ax.set_xticklabels([k.replace("structural_payload_", "") for k in snames])
    ax.set_ylabel("mean complete zlib bytes"); ax.set_title("E3 structural payload entropy coding", fontsize=9)
    ax = axs[1]
    ind = sm["grid_q8_huffman_independent"]["mean_complete_zlib_bytes"]
    dh = sm["grid_q8_dictionary_huffman"]["mean_complete_zlib_bytes"]
    da = sm["grid_q8_dictionary_arithmetic"]["mean_complete_zlib_bytes"]
    ax.bar([0, 1, 2], [ind, dh, da], color=["#4c78a8", "#54a24b", "#f58518"])
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["independent\nHuffman", "dictionary\nHuffman", "dictionary\narithmetic"], fontsize=6.5)
    ax.set_ylabel("mean complete zlib bytes"); ax.set_title("E3 repeated-block dictionaries", fontsize=9)
    ax = axs[2]
    drow = {r["shape"]: r for r in e3["rows"] if r["method"] == "grid_q8_dictionary_huffman"}
    ax.scatter([drow[s]["reuse_fraction"] for s in drow], [drow[s].get("bytes_saved_vs_independent", 0) for s in drow], color="#54a24b", s=30)
    for s in drow:
        ax.annotate(s, (drow[s]["reuse_fraction"], drow[s].get("bytes_saved_vs_independent", 0)), fontsize=4.8, xytext=(2, 2), textcoords="offset points")
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xlabel("dictionary reuse fraction"); ax.set_ylabel("bytes saved vs independent Huffman")
    ax.set_title("E3 reuse vs actual byte saving", fontsize=9)
    fig.tight_layout()
    save(fig, "structural_entropy", "E3 entropy-aware structural compression: structural bytecode container sizes, repeated-block dictionary totals and per-shape reuse versus actual serialized byte savings.")

    # 6 adaptive quantization / bit allocation
    e5 = ex["adaptive_quantization"]["summary"]["methods"]
    e6 = ex["sensitivity_bit_allocation"]["summary"]["methods"]
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.9))
    ax = axs[0]
    for i, prefix in enumerate(["adaptive_bitpack_uniform", "adaptive_feature", "adaptive_sensitivity", "adaptive_error_budget"]):
        ks = sorted(k for k in e5 if k.startswith(prefix))
        if ks:
            ax.plot([e5[k]["mean_complete_zlib_bytes"] for k in ks], [e5[k]["mean_surface_rms"] for k in ks],
                    marker="o", ms=3, color=COLORS[i], label=prefix.replace("adaptive_", ""))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.axhline(0.025, color="#444", ls="--", lw=1)
    ax.set_xlabel("mean complete zlib bytes (log)"); ax.set_ylabel("mean test surface RMS (log)")
    ax.set_title("E5/E6 adaptive quantization frontier", fontsize=9); ax.legend(fontsize=5.6)
    ax = axs[1]
    targets = [4, 5, 6, 7]
    for i, method in enumerate(["uniform", "feature", "sensitivity", "error_budget"]):
        vals = []
        for t in targets:
            k = f"sensalloc_{method}_mean{t}"
            vals.append(e6[k]["mean_surface_rms"] if k in e6 else np.nan)
        ax.plot(targets, vals, marker="o", ms=3, color=COLORS[i], label=method)
    ax.set_xlabel("target mean bits/block coefficient"); ax.set_ylabel("mean test surface RMS")
    ax.set_title("E6 allocation comparison at matched bit budgets", fontsize=9); ax.legend(fontsize=5.8)
    ax = axs[2]
    ps = ex["sensitivity_bit_allocation"]["parameter_sensitivity"]
    keys = list(ps[0]["coefficient_sensitivity"].keys()) + list(ps[0]["scale_sensitivity"].keys())
    vals = []
    for k in keys:
        arr = []
        for p in ps:
            d = p["coefficient_sensitivity"] if k in p["coefficient_sensitivity"] else p["scale_sensitivity"]
            arr.append(d[k]["rms_delta_vs_base"])
        vals.append(float(np.mean(arr)))
    ax.bar(range(len(keys)), vals, color=["#e45756" if v > 0 else "#54a24b" for v in vals])
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([k.replace("_", "\n") for k in keys], fontsize=5.8)
    ax.set_ylabel("mean test RMS delta vs baseline"); ax.set_title("E6 parameter sensitivity ablation", fontsize=9)
    fig.tight_layout()
    save(fig, "adaptive_quantization", "Adaptive quantization and sensitivity-driven bit allocation: rate-distortion frontier, allocation performance at matched bit budgets and coefficient/scale parameter sensitivity.")

    # 7 predictive residual
    e7 = ex["predictive_residual_coding"]
    rs = e7["summary"]["predictor_residual_stats"]
    ms7 = e7["summary"]["methods"]
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.9))
    ax = axs[0]
    preds = list(rs.keys())
    ax.bar(np.arange(len(preds)) - 0.2, [rs[p]["mean_entropy_bits_per_symbol"] for p in preds], width=0.4, color="#4c78a8", label="residual entropy bits/sym")
    ax.bar(np.arange(len(preds)) + 0.2, [rs[p]["mean_zero_fraction"] for p in preds], width=0.4, color="#54a24b", label="zero fraction")
    ax.set_xticks(range(len(preds))); ax.set_xticklabels(preds, rotation=20, ha="right", fontsize=6)
    ax.set_title("E7 residual statistics", fontsize=9); ax.legend(fontsize=5.8)
    ax = axs[1]
    sel7 = [k for k in ms7 if any(k.startswith(p) for p in ("res_none_zlib", "res_delta_x_zlib", "res_delta_linear_zlib",
                                                             "res_delta_linear_huffman", "res_delta_linear_arithmetic",
                                                             "res_delta_linear_zlib_sparse1", "res_delta_linear_zlib_sparse2",
                                                             "res_delta_linear_zlib_sparse3"))]
    ax.scatter([ms7[k]["mean_complete_zlib_bytes"] for k in sel7], [ms7[k]["mean_surface_rms"] for k in sel7], color="#f58518", s=30)
    for k in sel7:
        ax.annotate(k.replace("res_", ""), (ms7[k]["mean_complete_zlib_bytes"], ms7[k]["mean_surface_rms"]), fontsize=4.8, xytext=(2, 2), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("mean complete zlib bytes (log)"); ax.set_ylabel("mean surface RMS")
    ax.set_title("E7 predictor/entropy/sparse methods", fontsize=9)
    ax = axs[2]
    ax.bar(range(len(preds)), [rs[p]["mean_lag1_autocorr"] for p in preds], color="#72b7b2")
    ax.set_xticks(range(len(preds))); ax.set_xticklabels(preds, rotation=20, ha="right", fontsize=6)
    ax.set_ylabel("mean residual lag-1 autocorrelation"); ax.set_title("E7 residual autocorrelation", fontsize=9)
    fig.tight_layout()
    save(fig, "predictive_residual", "E7 predictive residual coding: residual entropy/sparsity, actual bytes vs surface RMS for predictors, entropy coders and sparse thresholds, and residual autocorrelation.")

    # 8 hierarchical
    e8 = ex["hierarchical_entropy_coding"]
    ms8 = e8["summary"]["methods"]
    cs = e8["conditional_entropy"]
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.9))
    ax = axs[0]
    hnames = [k for k in ms8 if k.startswith("independent") or k.startswith("hier_")]
    xs = np.arange(len(hnames))
    ax.bar(xs, [ms8[k]["mean_complete_zlib_bytes"] for k in hnames], color=[COLORS[i % len(COLORS)] for i in range(len(hnames))])
    ax.set_xticks(xs); ax.set_xticklabels([k.replace("hier_", "").replace("independent_q8_", "ind_") for k in hnames], rotation=35, ha="right", fontsize=5.2)
    ax.set_ylabel("mean complete zlib bytes"); ax.set_title("E8 hierarchical vs independent bytes", fontsize=9)
    ax = axs[1]
    ax.scatter([c["H_fine_bits_per_symbol"] for c in cs], [c["H_residual_bits_per_symbol"] for c in cs], color="#4c78a8", s=26, label="fine vs residual")
    ax.scatter([c["H_residual_bits_per_symbol"] for c in cs], [c["H_residual_given_coarse_bits_per_symbol"] for c in cs], color="#54a24b", s=26, label="residual vs |coarse")
    lims = [min([_num(c["H_residual_given_coarse_bits_per_symbol"]) for c in cs] + [0]),
            max([_num(c["H_fine_bits_per_symbol"]) for c in cs] + [1])]
    ax.plot(lims, lims, color="#444", ls="--", lw=1)
    ax.set_xlabel("entropy (bits/symbol)"); ax.set_ylabel("conditional / residual entropy")
    ax.set_title("E8 conditional entropy estimates", fontsize=9); ax.legend(fontsize=5.8)
    ax = axs[2]
    ax.scatter([ms8[k]["mean_decode_sec"] for k in hnames], [ms8[k]["mean_complete_zlib_bytes"] for k in hnames], color="#b279a2", s=30)
    for k in hnames:
        ax.annotate(k.replace("independent_q8_", "ind_").replace("hier_", ""),
                    (ms8[k]["mean_decode_sec"], ms8[k]["mean_complete_zlib_bytes"]), fontsize=4.6, xytext=(2, 2), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("mean decode time (s, log)"); ax.set_ylabel("mean complete zlib bytes")
    ax.set_title("E8 decode cost vs storage", fontsize=9)
    fig.tight_layout()
    save(fig, "hierarchical", "E8 hierarchical multiresolution coding: actual bytes versus independent coding, conditional entropy estimates and decode time trade-off.")

    # 9 joint RD
    e9 = ex["joint_rate_distortion"]
    fig, axs = plt.subplots(1, 2, figsize=(12.2, 4.4))
    ax = axs[0]
    ps = e9["per_shape"]
    for i, s in enumerate(ps[:7]):
        pts = [p for p in e9["rows"] if p["shape"] == s["shape"] and "metrics" in p]
        ax.scatter([p["complete_zlib_bytes"] for p in pts], [p["metrics"]["surface_rms"] for p in pts],
                   s=10, alpha=0.6, color=COLORS[i], label=s["shape"])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.axhline(0.025, color="#444", ls="--", lw=1)
    ax.set_xlabel("complete zlib bytes (log)"); ax.set_ylabel("test surface RMS (log)")
    ax.set_title("E9 RD sweep points (first 7 shapes)", fontsize=9); ax.legend(fontsize=5.2, ncol=2)
    ax = axs[1]
    base = [s["baseline_best_target_bytes"]["bytes"] if s["baseline_best_target_bytes"] else np.nan for s in ps]
    best = [s["target_constrained_min_bytes"]["bytes"] if s["target_constrained_min_bytes"] else np.nan for s in ps]
    x = np.arange(len(ps))
    ax.bar(x - 0.2, base, width=0.4, color="#4c78a8", label="best existing baseline")
    ax.bar(x + 0.2, best, width=0.4, color="#54a24b", label="Prompt 14 RD-optimal")
    ax.set_xticks(x); ax.set_xticklabels([s["shape"] for s in ps], rotation=55, ha="right", fontsize=5.5)
    ax.set_ylabel("complete zlib bytes at target"); ax.set_title("E9 target-feasible minimum bytes", fontsize=9); ax.legend(fontsize=5.8)
    fig.tight_layout()
    save(fig, "rate_distortion", "E9 joint rate-distortion optimization: sweep points across resolutions/bits/predictors, and per-shape target-feasible minimum bytes for existing baseline versus joint RD optimization.")

    # 10 GPU tradeoff
    e10 = ex["joint_storage_gpu_execution"]
    gs = e10["summary"]["formats"]
    formats = list(gs.keys())
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.9))
    x = np.arange(len(formats))
    ax = axs[0]
    ax.bar(x - 0.2, [gs[f]["mean_serialized_zlib_bytes"] for f in formats], width=0.4, color="#4c78a8", label="serialized zlib bytes")
    ax.bar(x + 0.2, [gs[f]["mean_gpu_data_bytes"] for f in formats], width=0.4, color="#72b7b2", label="GPU buffer bytes")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(formats); ax.set_ylabel("bytes (log)")
    ax.set_title("E10 storage and GPU buffer footprint", fontsize=9); ax.legend(fontsize=5.8)
    ax = axs[1]
    ax.bar(x, [gs[f]["mean_gpu_march_ms"] for f in formats], color=[COLORS[i] for i in range(len(formats))])
    ax.set_xticks(x); ax.set_xticklabels(formats); ax.set_ylabel("mean GPU ray-march ms")
    ax.set_title("E10 actual GPU ray-march time", fontsize=9)
    ax = axs[2]
    ax.bar(x, [gs[f]["mean_spv_instructions"] for f in formats], color="#b279a2")
    ax.set_xticks(x); ax.set_xticklabels(formats); ax.set_ylabel("SPIR-V instructions")
    ax.set_title("E10 shader instruction count", fontsize=9)
    fig.tight_layout()
    save(fig, "gpu_tradeoff", "E10 joint storage and GPU execution: serialized versus GPU-buffer bytes, actual Vulkan ray-march time and shader instruction count for fp32/fp16/int8/int4 grid formats.")

    # 11 GPU consistency / per-shape storage-vs-time
    rows10 = e10["rows"]
    fig, axs = plt.subplots(1, 2, figsize=(11.8, 3.9))
    ax = axs[0]
    for i, s in enumerate(e10["summary"]["shapes"]):
        rs = [r for r in rows10 if r["shape"] == s]
        ax.plot([r["serialized_zlib_bytes"] for r in rs], [r["gpu_march_ms"] for r in rs], marker="o", ms=4,
                color=COLORS[i], label=s)
        for r in rs:
            ax.annotate(r["mode"], (r["serialized_zlib_bytes"], r["gpu_march_ms"]), fontsize=4.8, xytext=(2, 2), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("serialized zlib bytes (log)"); ax.set_ylabel("GPU ray-march ms")
    ax.set_title("E10 storage vs GPU ray-march frontier per shape", fontsize=9); ax.legend(fontsize=5.8)
    ax = axs[1]
    for i, mode in enumerate(formats):
        rs = [r for r in rows10 if r["mode"] == mode]
        ax.scatter([r["serialized_zlib_bytes"] for r in rs], [r.get("hit_mask_iou_vs_fp32", 1.0) for r in rs],
                   color=COLORS[i], s=36, label=mode)
    ax.set_xscale("log"); ax.set_xlabel("serialized zlib bytes (log)"); ax.set_ylabel("hit-mask IoU vs fp32")
    ax.set_title("E10 quantization impact on rendered hit mask", fontsize=9); ax.legend(fontsize=5.8)
    fig.tight_layout()
    save(fig, "gpu_storage_quality", "E10 per-shape storage versus GPU ray-march time and quantization impact on hit-mask IoU relative to fp32.")

    # 12 limits estimator
    est = results["practical_estimator"]["rows"]
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.0))
    x = np.arange(len(est))
    ax = axs[0]
    ax.bar(x - 0.25, [r["conditional_lower_bounds"]["strongest_conditional_total_bytes"] for r in est], width=0.25, color="#79706e", label="conditional lower bound")
    ax.bar(x, [r["statistical_estimates"]["entropy_estimated_bytes_no_metadata"] or 0 for r in est], width=0.25, color="#f58518", label="entropy estimate")
    ax.bar(x + 0.25, [r["practical"]["baseline_complete_zlib_bytes"] or 0 for r in est], width=0.25, color="#4c78a8", label="USIR baseline")
    ax.bar(x + 0.5, [r["practical"]["best_target_feasible_bytes"] or 0 for r in est], width=0.25, color="#54a24b", label="best practical")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([r["shape"] for r in est], rotation=55, ha="right", fontsize=5.3)
    ax.set_ylabel("bytes (log)"); ax.set_title("Practical information-limit estimators (bytes, log)", fontsize=9); ax.legend(fontsize=4.8, ncol=2)
    ax = axs[1]
    ax.bar(x - 0.25, [r["practical"]["usir_baseline_bytes_over_conditional_bound"] or 0 for r in est], width=0.25, color="#4c78a8", label="USIR/conditional bound")
    ax.bar(x, [r["practical"]["usir_baseline_bytes_over_best_practical"] or 0 for r in est], width=0.25, color="#e45756", label="USIR/best practical")
    ax.bar(x + 0.25, [r["practical"]["best_practical_bytes_over_conditional_bound"] or 0 for r in est], width=0.25, color="#54a24b", label="best practical/conditional bound")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([r["shape"] for r in est], rotation=55, ha="right", fontsize=5.3)
    ax.set_ylabel("ratio (log)"); ax.set_title("Gap ratios (not optimality proofs)", fontsize=9); ax.legend(fontsize=4.8)
    ax = axs[2]
    ax.scatter([r["statistical_estimates"]["predictability_fraction_context"] or 0 for r in est],
               [r["statistical_estimates"]["structural_reuse_fraction"] or 0 for r in est], color="#72b7b2", s=30)
    for r in est:
        ax.annotate(r["shape"], (r["statistical_estimates"]["predictability_fraction_context"] or 0,
                                  r["statistical_estimates"]["structural_reuse_fraction"] or 0), fontsize=4.5, xytext=(2, 2), textcoords="offset points")
    ax.set_xlabel("context predictability fraction"); ax.set_ylabel("dictionary structural reuse fraction")
    ax.set_title("Predictability and structural reuse", fontsize=9)
    fig.tight_layout()
    save(fig, "limits_estimator", "Practical information-limit estimator per shape: conditional lower bound, statistical entropy estimate, USIR baseline and best practical codec bytes, gap ratios and predictability/reuse indicators.")

    # 13 lower-bound epsilon scaling
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 3.8))
    eps_vals = ["0.01", "0.025", "0.05"]
    ax = axs[0]
    for i, r in enumerate(est[:7]):
        sw = r["conditional_lower_bounds"]["epsilon_sweep"]
        ax.plot([float(e) for e in eps_vals], [sw[e]["strongest_conditional_geometry_bits"] for e in eps_vals],
                marker="o", ms=3, color=COLORS[i], label=r["shape"])
    ax.set_xscale("log"); ax.set_xlabel("tolerance epsilon"); ax.set_ylabel("conditional geometry bound bits")
    ax.set_title("Lower-bound scaling with tolerance (first 7 shapes)", fontsize=9); ax.legend(fontsize=4.8, ncol=2)
    ax = axs[1]
    ax.scatter([r["surface_area"] for r in est], [r["conditional_lower_bounds"]["c0_bump_packing_bits"] for r in est],
               color="#79706e", s=30, label="C0 bump bound")
    ax.scatter([r["surface_area"] for r in est], [r["conditional_lower_bounds"]["c2_bump_packing_bits"] for r in est],
               color="#54a24b", s=30, label="C2 curvature-bounded")
    ax.set_xlabel("surface area"); ax.set_ylabel("conditional bits at epsilon=0.025")
    ax.set_title("Area/curvature dependence of conditional bounds", fontsize=9); ax.legend(fontsize=5.8)
    fig.tight_layout()
    save(fig, "lower_bounds", "Conditional lower-bound scaling with geometric tolerance and surface area/curvature (construction-based, not universal tight bounds).")

    # 14 MDL per-shape and residual ablation
    e2rows = ex["mdl_representation_selection"]["selection_rows"]
    fig, ax = plt.subplots(figsize=(11.8, 3.8))
    rules_plot = ["error_only", "parameter_count", "mdl_model_only_ablation", "mdl_bytes_target", "mdl_decoder_aware"]
    x = np.arange(len(e2rows))
    for j, rule in enumerate(rules_plot):
        ax.bar(x + (j - 2) * 0.16, [s["selections"][rule]["complete_zlib_bytes"] for s in e2rows],
               width=0.16, color=COLORS[j], label=rule)
    ax.set_xticks(x); ax.set_xticklabels([s["shape"] for s in e2rows], rotation=55, ha="right", fontsize=5.6)
    ax.set_yscale("log"); ax.set_ylabel("selected complete zlib bytes (log)")
    ax.set_title("E2 MDL selection per shape", fontsize=9); ax.legend(fontsize=5.4, ncol=3)
    fig.tight_layout()
    save(fig, "mdl_per_shape", "Per-shape MDL selection bytes under error-only, parameter-count, model-only, complete-byte MDL and decoder-aware MDL rules.")

    # 15 experiments summary bytes/rms table-like scatter
    fig, ax = plt.subplots(figsize=(11.4, 3.8))
    selected_methods = [
        ("E1 float32 grid", "existing_baselines", "float32_grid_N24"),
        ("E4 q8 delta_linear zlib", "conditional_spatial_coding", "q8_delta_linear_zlib"),
        ("E5 uniform b4", "adaptive_quantization", "adaptive_bitpack_uniform_b4"),
        ("E5 feature b4", "adaptive_quantization", "adaptive_feature_bits_mean4"),
        ("E5 sensitivity b5", "adaptive_quantization", "adaptive_sensitivity_bits_mean5"),
        ("E6 sensalloc mean5", "sensitivity_bit_allocation", "sensalloc_sensitivity_mean5"),
        ("E7 delta_linear sparse3", "predictive_residual_coding", "res_delta_linear_zlib_sparse3"),
        ("E8 hierarchical 6-12-24", "hierarchical_entropy_coding", "hier_6-12-24_none_zlib"),
        ("E3 dictionary", "entropy_structural_compression", "grid_q8_dictionary_huffman"),
    ]
    vals = []
    for label, key, method in selected_methods:
        s = ex[key]["summary"]["methods"].get(method)
        if s:
            vals.append((label, s["mean_complete_zlib_bytes"], s["mean_surface_rms"]))
    x = np.arange(len(vals))
    ax2 = ax.twinx()
    ax.bar(x - 0.2, [v[1] for v in vals], width=0.4, color="#4c78a8", label="mean bytes")
    ax2.plot(x + 0.2, [v[2] for v in vals], marker="o", color="#e45756", label="mean RMS")
    ax.set_xticks(x); ax.set_xticklabels([v[0] for v in vals], rotation=35, ha="right", fontsize=6)
    ax.set_yscale("log"); ax.set_ylabel("mean complete zlib bytes (log)"); ax2.set_ylabel("mean surface RMS")
    ax.set_title("Selected technique contributions (actual bytes and geometry error)", fontsize=9)
    fig.tight_layout()
    save(fig, "ablation_summary", "Selected technique ablations: mean complete serialized bytes versus mean test surface RMS.")
    return figs
