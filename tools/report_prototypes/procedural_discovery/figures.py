#!/usr/bin/env python3
"""Generate Prompt 15 procedural-discovery result figures from raw JSON."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "docs" / "report" / "figures" / "prototypes"
OUT.mkdir(parents=True, exist_ok=True)

C_BLUE = "#2f6fb3"; C_ORANGE = "#d9822b"; C_GREEN = "#2f9e68"; C_RED = "#c0392b"
C_PURPLE = "#7b5ea7"; C_GRAY = "#777777"; C_TEAL = "#1c9aa8"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "figure.dpi": 130, "savefig.dpi": 140, "axes.grid": True,
    "grid.alpha": 0.28, "grid.linestyle": "--", "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
})


def _save(fig, name: str):
    p = OUT / f"procedural_discovery_{name}.png"
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p.relative_to(ROOT))


def _short(s: str, n: int = 16) -> str:
    return s if len(s) <= n else s[:n - 1] + "…"


def fig_overview(res: Dict[str, Any]):
    ex = res["experiments"]; names = res["dataset"]["shape_names"]
    methods = []
    def add(label, recs, key="asset"):
        rows = [recs[n] for n in names if n in recs]
        if not rows:
            return
        methods.append((label,
                        np.mean([r[key]["asset_zlib_bytes"] for r in rows]),
                        np.mean([r["test"]["surface_rms"] for r in rows]),
                        sum(1 for r in rows if r["test"].get("target_passed"))))
    add("primitive base", {r["shape"]: r for r in ex["E3_primitive_rule_discovery"]["rows"]} |
        {}, key="asset") if False else None
    # build from rows
    e3 = {r["shape"]: {"asset": r["asset"], "test": r["test"]} for r in ex["E3_primitive_rule_discovery"]["rows"]}
    e4 = {r["shape"]: {"asset": r["final_asset"], "test": r["final_test"]} for r in ex["E4_symmetry_repetition"]["rows"]}
    e5 = {r["shape"]: {"asset": r["asset"], "test": r["test"]} for r in ex["E5_symbolic_regression"]["rows"]}
    e6 = {r["shape"]: {"asset": r["asset"], "test": r["test"]} for r in ex["E6_recursive_decomposition"]["rows"]}
    e7 = {r["shape"]: {"asset": r["selected_local_asset"], "test": r["selected_local_test"]} for r in ex["E7_hybrid_residual"]["rows"]}
    add("primitive", e3); add("final folded", e4); add("symbolic", e5)
    add("recursive", e6); add("hybrid local", e7)
    sel = [r["selected_feasible_min_bytes"] for r in ex["E12_representation_selection"]["rows"] if r.get("selected_feasible_min_bytes")]
    if sel:
        methods.append(("selected", np.mean([r["bytes_zlib"] for r in sel]),
                        np.mean([r["test"]["surface_rms"] for r in sel]),
                        sum(1 for r in sel if r["test"].get("target_passed"))))
    ex12 = ex["E12_representation_selection"]["aggregates"]
    methods.append(("best existing", ex12.get("best_existing_mean_zlib_bytes") or 0,
                    ex12.get("best_existing_mean_test_rms") or 0,
                    ex12.get("best_existing_test_passed") or 0))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    ax = axes[0]
    labels = [m[0] for m in methods]; x = np.arange(len(labels))
    ax.bar(x - 0.18, [m[1] for m in methods], width=0.36, color=C_BLUE, label="mean complete zlib bytes")
    ax2 = ax.twinx(); ax2.bar(x + 0.18, [m[2] for m in methods], width=0.36, color=C_ORANGE, label="mean test RMS")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("complete zlib bytes (log)"); ax2.set_ylabel("test surface RMS")
    ax2.grid(False); ax2.spines["top"].set_visible(False)
    ax.set_title("Methods on the shared 25-shape protocol")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left")
    ax = axes[1]
    ax.bar(x, [m[3] for m in methods], color=C_GREEN)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("test target passes"); ax.set_ylim(0, len(names) + 1)
    ax.axhline(len(names), color=C_GRAY, ls=":", lw=1)
    ax.set_title("Test target feasibility")
    _save(fig, "overview")


def fig_dataset(res: Dict[str, Any]):
    ds = res["dataset"]; cats = ds.get("category_counts", {})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    items = sorted(cats.items(), key=lambda kv: (-kv[1], kv[0]))
    ax.barh([k for k, _ in items], [v for _, v in items], color=C_TEAL)
    ax.invert_yaxis(); ax.set_xlabel("shapes"); ax.set_title("Dataset categories")
    ax = axes[1]
    names = ds["shape_names"]
    tr = [ds["shapes"][n]["split_counts"]["train_surface"] for n in names]
    va = [ds["shapes"][n]["split_counts"]["val_surface"] for n in names]
    te = [ds["shapes"][n]["split_counts"]["test_surface"] for n in names]
    idx = np.arange(len(names))
    ax.bar(idx, tr, label="train", color=C_BLUE)
    ax.bar(idx, va, bottom=tr, label="val", color=C_ORANGE)
    ax.bar(idx, te, bottom=np.array(tr) + np.array(va), label="test", color=C_GREEN)
    ax.set_xticks(idx); ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_ylabel("surface points"); ax.set_title("Splits per shape")
    ax.legend(loc="upper right")
    _save(fig, "dataset")


def fig_primitive(res: Dict[str, Any]):
    rows = res["experiments"]["E3_primitive_rule_discovery"]["rows"]
    names = [r["shape"] for r in rows]
    rms = [r["test"]["surface_rms"] for r in rows]
    mx = [r["test"]["surface_max"] for r in rows]
    prim = [r["primitives"] for r in rows]
    bz = [r["asset"]["asset_zlib_bytes"] for r in rows]
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.4), sharex=True)
    x = np.arange(len(names))
    ax = axes[0]
    ax.bar(x, rms, color=[C_GREEN if r["test"].get("target_passed") else C_RED for r in rows], label="test RMS")
    ax.plot(x, mx, "o-", color=C_ORANGE, ms=3, lw=1, label="test max")
    ax.axhline(0.025, color=C_GREEN, ls="--", lw=1, label="RMS target 0.025")
    ax.axhline(0.09, color=C_ORANGE, ls="--", lw=1, label="max target 0.09")
    ax.set_ylabel("surface error"); ax.set_title("Primitive/rule discovery: test error budget")
    ax.legend(ncol=3, loc="upper right")
    ax = axes[1]
    ax.bar(x, bz, color=C_BLUE, label="PDA1 zlib bytes")
    ax.set_ylabel("complete zlib bytes")
    ax2 = ax.twinx(); ax2.plot(x, prim, "s-", color=C_PURPLE, ms=3, lw=1, label="primitives")
    ax2.set_ylabel("selected primitives"); ax2.grid(False)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=75, ha="right", fontsize=7)
    ax.set_title("Program size and selected primitive count")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right")
    _save(fig, "primitive_discovery")


def fig_symbolic(res: Dict[str, Any]):
    rows = res["experiments"]["E5_symbolic_regression"]["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    fams = {"poly": C_BLUE, "fourier": C_ORANGE, "rbf": C_GREEN, "spline": C_PURPLE}
    for fam, color in fams.items():
        pts = [(c["asset_raw_bytes"], c["val_surface_rms"]) for r in rows for c in (r.get("candidates") or []) if c["family"] == fam]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=12, alpha=0.45, color=color, label=fam)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("asset raw bytes (log)"); ax.set_ylabel("validation surface RMS (log)")
    ax.set_title("Symbolic regression candidates: rate vs error")
    ax.legend()
    ax = axes[1]
    names = [r["shape"] for r in rows]
    y = np.arange(len(names))
    fam_sel = [r["family"] for r in rows]
    ax.barh(y, [r["test"]["surface_rms"] for r in rows], color=[fams.get(f, C_GRAY) for f in fam_sel])
    ax.set_yticks(y); ax.set_yticklabels([_short(n, 22) for n in names], fontsize=6.5)
    ax.invert_yaxis(); ax.set_xlabel("test surface RMS")
    ax.axvline(0.025, color=C_RED, ls="--", lw=1)
    ax.set_title("Selected symbolic program per shape")
    _save(fig, "symbolic_frontier")


def fig_symmetry_repetition(res: Dict[str, Any]):
    rows = res["experiments"]["E4_symmetry_repetition"]["rows"]
    names = [r["shape"] for r in rows]
    sym_saved = [r["symmetry_folding"].get("asset_bytes_saved", 0) or 0 if r["symmetry_folding"].get("accepted") else 0 for r in rows]
    rep_saved = [r["repetition_folding"].get("asset_bytes_saved", 0) or 0 if r["repetition_folding"].get("accepted") else 0 for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3))
    ax = axes[0]
    x = np.arange(len(names))
    ax.bar(x - 0.2, sym_saved, width=0.4, color=C_BLUE, label="symmetry fold saved bytes")
    ax.bar(x + 0.2, rep_saved, width=0.4, color=C_ORANGE, label="repetition fold saved bytes")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=75, ha="right", fontsize=6.5)
    ax.set_ylabel("asset raw bytes saved by accepted fold")
    ax.set_title("Structural folding savings")
    ax.legend()
    ax = axes[1]
    agg = res["experiments"]["E4_symmetry_repetition"]["aggregates"]
    labels = ["symmetry GT\nmatched", "symmetry GT\nchecked", "repetition GT\nmatched", "repetition GT\nchecked",
              "sym folds\naccepted", "rep folds\naccepted"]
    vals = [agg.get("symmetry_ground_truth_matched", 0), agg.get("symmetry_ground_truth_checked", 0),
            agg.get("repetition_ground_truth_matched", 0), agg.get("repetition_ground_truth_checked", 0),
            agg.get("symmetry_folding_accepted", 0), agg.get("repetition_folding_accepted", 0)]
    ax.bar(np.arange(len(labels)), vals, color=[C_GREEN, C_GRAY, C_GREEN, C_GRAY, C_BLUE, C_ORANGE])
    ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("count"); ax.set_title("Discovery and folding counts")
    _save(fig, "symmetry_repetition")


def fig_decomposition(res: Dict[str, Any]):
    rows = res["experiments"]["E6_recursive_decomposition"]["rows"]
    chosen = sorted(rows, key=lambda r: r["test"]["surface_rms"])[:8]
    if not chosen:
        chosen = rows[:8]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    for r in chosen:
        recs = r.get("records") or []
        if recs:
            ax.plot([x["leaf_count"] for x in recs], [x["val_surface_rms"] for x in recs],
                    "o-", ms=3, lw=1, label=_short(r["shape"], 18))
    ax.set_xlabel("kd-tree leaves (geometric grammar productions)")
    ax.set_ylabel("validation surface RMS")
    ax.set_title("Recursive decomposition error vs grammar size")
    ax.legend(fontsize=6, ncol=2)
    ax = axes[1]
    names = [r["shape"] for r in rows]
    ax.bar(np.arange(len(names)), [r["test"]["surface_rms"] for r in rows],
           color=[C_GREEN if r["test"].get("target_passed") else C_RED for r in rows])
    ax.axhline(0.025, color=C_GRAY, ls="--", lw=1)
    ax.set_xticks(np.arange(len(names))); ax.set_xticklabels(names, rotation=75, ha="right", fontsize=6.5)
    ax.set_ylabel("test surface RMS"); ax.set_title("Recursive decomposition test results")
    _save(fig, "decomposition")


def fig_hybrid(res: Dict[str, Any]):
    rows = res["experiments"]["E7_hybrid_residual"]["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    for r in rows:
        recs = r.get("records") or []
        if recs:
            ax.plot([x["asset_zlib_bytes"] for x in recs], [x["val_surface_rms"] for x in recs],
                    "o-", ms=3, lw=1, label=_short(r["shape"], 17))
    ax.set_xlabel("complete zlib bytes"); ax.set_ylabel("validation surface RMS")
    ax.set_title("Local residual patch sweeps")
    ax.legend(fontsize=5.8, ncol=2)
    ax = axes[1]
    labels = []; vals_base = []; vals_local = []; vals_grid = []
    for r in rows[:12]:
        labels.append(_short(r["shape"], 15))
        vals_base.append(r["base_asset"]["asset_zlib_bytes"])
        vals_local.append(r["selected_local_asset"]["asset_zlib_bytes"])
        gr = [g["zlib_bytes"] for g in r.get("grid_residual", []) if g.get("zlib_bytes")]
        vals_grid.append(min(gr) if gr else 0)
    x = np.arange(len(labels))
    ax.bar(x - 0.27, vals_base, width=0.27, color=C_BLUE, label="base procedural")
    ax.bar(x, vals_local, width=0.27, color=C_GREEN, label="local polynomial residual")
    ax.bar(x + 0.27, vals_grid, width=0.27, color=C_ORANGE, label="grid residual codec")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=6.5)
    ax.set_yscale("log"); ax.set_ylabel("complete zlib bytes (log)")
    ax.set_title("Residual code byte comparison (first 12 shapes)")
    ax.legend(fontsize=7)
    _save(fig, "hybrid_residual")


def fig_optimization(res: Dict[str, Any]):
    rows = res["experiments"]["E8_optimization_egraph"]["rows"]
    names = [r["shape"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    x = np.arange(len(names))
    ax = axes[0]
    ax.bar(x - 0.25, [r["redundant"]["raw_bytes"] for r in rows], width=0.25, color=C_RED, label="redundant input")
    ax.bar(x, [r["linear_only"]["raw_bytes"] for r in rows], width=0.25, color=C_ORANGE, label="linear optimizer")
    ax.bar(x + 0.25, [r["with_egraph"]["raw_bytes"] for r in rows], width=0.25, color=C_GREEN, label="linear + e-graph")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=75, ha="right", fontsize=6)
    ax.set_ylabel("program raw bytes"); ax.set_title("Optimization of redundant equivalent programs")
    ax.legend(fontsize=7)
    ax = axes[1]
    agg = res["experiments"]["E8_optimization_egraph"]["aggregates"]
    labels = ["nodes before", "nodes linear", "nodes e-graph", "raw bytes\nsaved e-graph", "zlib bytes\nsaved e-graph"]
    vals = [agg.get("redundant_nodes_mean"), agg.get("linear_nodes_mean"), agg.get("egraph_nodes_mean"),
            agg.get("egraph_raw_saved_total"), agg.get("egraph_zlib_saved_total")]
    ax.bar(range(len(labels)), vals, color=[C_GRAY, C_ORANGE, C_GREEN, C_BLUE, C_PURPLE])
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7)
    ax.set_title("Aggregate optimizer effect")
    _save(fig, "optimization")


def fig_library(res: Dict[str, Any]):
    e9 = res["experiments"]["E9_cross_object_library"]
    full = e9["full_library"]; held = e9["heldout_split"]; tmpl = e9["primitive_templates"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax = axes[0]
    ax.bar([0, 1], [full["independent_zlib_bytes"], full["library_zlib_bytes"]], color=[C_GRAY, C_GREEN])
    ax.set_xticks([0, 1]); ax.set_xticklabels(["independent PDA1", "shared PDL1 library"])
    ax.set_ylabel("complete zlib bytes"); ax.set_title("Cross-object skeleton library")
    ax.text(0.5, max(full["independent_zlib_bytes"], full["library_zlib_bytes"]) * 0.9,
            f"reuse {full['reuse_fraction']*100:.1f}%\nsaved {full['zlib_bytes_saved']} B", ha="center", fontsize=8)
    ax = axes[1]
    ax.bar([0, 1], [held["heldout_independent_bytes_zlib"], held["heldout_library_container_zlib"]],
           color=[C_GRAY, C_ORANGE])
    ax.set_xticks([0, 1]); ax.set_xticklabels(["held-out\nindependent", "held-out with\nshared library"])
    ax.set_ylabel("complete zlib bytes"); ax.set_title(f"Held-out transfer ({len(held['heldout_shapes'])} shapes)")
    ax.text(0.5, max(held["heldout_independent_bytes_zlib"], held["heldout_library_container_zlib"]) * 0.88,
            f"reuse {held['heldout_reuse_fraction']*100:.1f}%\nverified {held['heldout_verified_reconstruction']}", ha="center", fontsize=7.5)
    ax = axes[2]
    steps = tmpl.get("quant_steps", [])
    if steps:
        xs = [max(s["step"], 1e-4) for s in steps]
        ax.plot(xs, [s["primitive_reuse_fraction"] for s in steps], "o-", color=C_BLUE, label="primitive reuse")
        ax.plot(xs, [s["mean_field_rms_delta"] for s in steps], "s-", color=C_RED, label="mean snap field RMS delta")
        ax.set_xscale("log"); ax.set_xlabel("template quantization step (log)")
        ax.set_title("Primitive template sharing vs snap error")
        ax.legend(fontsize=7)
    _save(fig, "library")


def fig_neural(res: Dict[str, Any]):
    e10 = res["experiments"]["E10_neural_guidance"]
    rows = e10.get("guided_discovery_rows", [])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    hist = e10["model"]["history"]
    ax.plot([h["epoch"] for h in hist], [h["train_accuracy"] for h in hist], "o-", color=C_BLUE, label="train accuracy")
    ax.plot([h["epoch"] for h in hist], [h["train_loss"] for h in hist], "s-", color=C_ORANGE, label="train loss")
    ax.set_xlabel("epoch"); ax.set_title("Offline synthetic guidance training")
    ax.legend()
    ax.text(0.03, 0.05,
            f"synthetic test top1={e10['model']['synthetic_test_top1_accuracy']:.2f}\ntop3={e10['model']['synthetic_test_top3_accuracy']:.2f}\nparams={e10['model']['parameter_count']}\nruntime weights in program: 0",
            transform=ax.transAxes, fontsize=7.5)
    ax = axes[1]
    if rows:
        ax.scatter([r["unguided_test_rms"] for r in rows], [r["test_surface_rms"] for r in rows],
                   s=18, color=C_BLUE, alpha=0.7)
        mx = max(max(r["unguided_test_rms"] for r in rows), max(r["test_surface_rms"] for r in rows), 0.05)
        ax.plot([0, mx], [0, mx], "--", color=C_GRAY, lw=1)
        ax.set_xlabel("unguided test RMS"); ax.set_ylabel("guided test RMS")
        ax.set_title("Guided vs unguided primitive discovery")
        ax.text(0.03, 0.88, f"guide mean time {e10['aggregates'].get('guided_mean_time_sec', 0):.2f}s vs unguided {e10['aggregates'].get('unguided_mean_time_sec', 0):.2f}s",
                transform=ax.transAxes, fontsize=7)
    _save(fig, "neural_guidance")


def fig_gpu(res: Dict[str, Any]):
    e11 = res["experiments"]["E11_vulkan_gpu"]
    rows = e11["rows"]
    if not rows:
        return

    names = [r["shape"] for r in rows]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 1, figsize=(11.8, 6.6), sharex=True)
    ax = axes[0]
    ax.bar(x - 0.2, [r["eval"].get("spv_bytes") or 0 for r in rows], width=0.4, color=C_BLUE, label="eval SPIR-V bytes")
    ax.bar(x + 0.2, [r["march"].get("spv_bytes") or 0 for r in rows], width=0.4, color=C_ORANGE, label="march SPIR-V bytes")
    ax.set_ylabel("SPIR-V bytes"); ax.set_title("Vulkan/SPIR-V compiled procedural programs")
    ax.legend()
    ax = axes[1]
    ax.bar(x - 0.2, [r["eval"].get("gpu_ms_median") or 0 for r in rows], width=0.4, color=C_GREEN, label="eval GPU ms")
    ax.bar(x + 0.2, [r["march"].get("gpu_ms_median") or 0 for r in rows], width=0.4, color=C_PURPLE, label="march GPU ms")
    ax2 = ax.twinx()
    ax2.plot(x, [r["march"].get("hit_mask_iou") or 0 for r in rows], "o-", color=C_RED, ms=3, lw=1, label="hit IoU")
    ax2.set_ylim(0.0, 1.05); ax2.set_ylabel("CPU/GPU hit-mask IoU"); ax2.grid(False)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=75, ha="right", fontsize=6.5)
    ax.set_ylabel("GPU kernel median ms"); ax.set_title("GPU execution timing and CPU/GPU agreement")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7)
    _save(fig, "gpu_execution")


def fig_selection(res: Dict[str, Any]):
    e12 = res["experiments"]["E12_representation_selection"]
    rows = e12["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    ax = axes[0]
    for r in rows:
        for c in r["candidate_summary"]:
            if c.get("error") or c.get("bytes_zlib") is None or c.get("test_rms") is None:
                continue
            col = C_BLUE if c.get("procedural") else C_ORANGE
            ax.scatter(c["bytes_zlib"], c["test_rms"], s=10, color=col, alpha=0.35)
        sel = r.get("selected_feasible_min_bytes")
        if sel:
            ax.scatter(sel["bytes_zlib"], sel["test"]["surface_rms"], s=28, marker="*", color=C_GREEN, zorder=5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axhline(0.025, color=C_RED, ls="--", lw=1)
    ax.set_xlabel("complete zlib bytes (log)"); ax.set_ylabel("test surface RMS (log)")
    ax.set_title("Representation candidates (blue procedural, orange existing, green selected)")
    ax = axes[1]
    names = [r["shape"] for r in rows]
    x = np.arange(len(names))
    sel_b = [r["selected_feasible_min_bytes"]["bytes_zlib"] if r.get("selected_feasible_min_bytes") else 0 for r in rows]
    ext_b = [r["best_existing"]["bytes_zlib"] if r.get("best_existing") else 0 for r in rows]
    ax.bar(x - 0.2, sel_b, width=0.4, color=C_GREEN, label="selected")
    ax.bar(x + 0.2, ext_b, width=0.4, color=C_ORANGE, label="best existing")
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=75, ha="right", fontsize=6.2)
    ax.set_ylabel("complete zlib bytes (log)"); ax.set_title("Selected vs best existing codec")
    ax.legend()
    _save(fig, "selection_frontier")


def fig_ablations(res: Dict[str, Any]):
    ab = res["experiments"]["E13_ablations_multiseed"]["ablations"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    labels = [a["variant"] for a in ab]
    x = np.arange(len(labels))
    ax = axes[0]
    ax.bar(x, [a.get("mean_zlib_bytes") or 0 for a in ab], color=C_BLUE)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=6.5)
    ax.set_ylabel("mean complete zlib bytes"); ax.set_title("Ablation: bytes")
    ax = axes[1]
    ax.bar(x - 0.2, [a.get("mean_test_surface_rms") or 0 for a in ab], width=0.4, color=C_ORANGE, label="mean test RMS")
    ax2 = ax.twinx(); ax2.bar(x + 0.2, [a.get("test_passed") or 0 for a in ab], width=0.4, color=C_GREEN, label="test passes")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=6.5)
    ax.set_ylabel("mean test RMS"); ax2.set_ylabel("test passes"); ax2.grid(False)
    ax.set_title("Ablation: accuracy and feasibility")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
    _save(fig, "ablations")


def fig_confidence_failures(res: Dict[str, Any]):
    e14 = res["experiments"]["E14_confidence_failures"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    rel = e14["calibration"]["reliability"]
    if rel:
        ax.plot([0, 1], [0, 1], "--", color=C_GRAY, lw=1)
        ax.plot([r["mean_confidence"] for r in rel], [r["empirical_pass_rate"] for r in rel],
                "o-", color=C_BLUE, label="observed")
        for r in rel:
            ax.text(r["mean_confidence"], r["empirical_pass_rate"], f"n={r['count']}", fontsize=6, ha="center", va="bottom")
        ax.set_xlabel("predicted confidence"); ax.set_ylabel("empirical test pass rate")
        ax.set_title(f"Confidence calibration (Brier={e14['calibration']['brier_score']:.3f}, ECE={e14['calibration']['ece']:.3f})")
        ax.legend()
    ax = axes[1]
    boot = e14["bootstrap_ci"]
    if boot:
        x = np.arange(len(boot))
        ax.errorbar(x, [b["surface_rms"] for b in boot],
                    yerr=[[b["surface_rms"] - b["ci95_low"] for b in boot], [b["ci95_high"] - b["surface_rms"] for b in boot]],
                    fmt="o", ms=3, color=C_TEAL, ecolor=C_GRAY, elinewidth=1)
        ax.axhline(0.025, color=C_RED, ls="--", lw=1)
        ax.set_xticks(x); ax.set_xticklabels([b["shape"] for b in boot], rotation=75, ha="right", fontsize=6)
        ax.set_ylabel("test surface RMS with bootstrap 95% CI")
        ax.set_title("Test uncertainty and failure cases")
    _save(fig, "confidence_failures")


def fig_organic_mechanical(res: Dict[str, Any]):
    e15 = res["experiments"]["E15_organic_mechanical"]["groups"]
    if not e15:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for ax, gname in zip(axes, sorted(e15.keys())):
        methods = e15[gname]["methods"]
        labels = [m["method"] for m in methods]; x = np.arange(len(labels))
        ax.bar(x - 0.2, [m.get("mean_asset_zlib_bytes") or 0 for m in methods], width=0.4, color=C_BLUE, label="bytes")
        ax2 = ax.twinx()
        ax2.plot(x, [m.get("mean_test_surface_rms") or 0 for m in methods], "o-", color=C_ORANGE, label="test RMS")
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=6.5)
        ax.set_ylabel("mean zlib bytes"); ax2.set_ylabel("mean test RMS"); ax2.grid(False)
        ax.set_title(f"{gname} group ({len(e15[gname]['shapes'])} shapes)")
    _save(fig, "organic_mechanical")


def generate_all(results_path: str | Path) -> List[str]:
    res = json.loads(Path(results_path).read_text())
    figs = [fig_overview, fig_dataset, fig_primitive, fig_symbolic, fig_symmetry_repetition,
            fig_decomposition, fig_hybrid, fig_optimization, fig_library, fig_neural,
            fig_gpu, fig_selection, fig_ablations, fig_confidence_failures, fig_organic_mechanical]
    before = set(OUT.glob("procedural_discovery_*.png"))
    for fn in figs:
        fn(res)
    after = set(OUT.glob("procedural_discovery_*.png"))
    return sorted(str(p.relative_to(ROOT)) for p in after)


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else ROOT / "assets" / "prototypes" / "procedural_discovery_results.json"
    generate_all(p)
