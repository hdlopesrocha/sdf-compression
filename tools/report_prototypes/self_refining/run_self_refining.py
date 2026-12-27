#!/usr/bin/env python3
"""Run the SRHP (Self-Refining Hierarchical Program) prototype on the rabbit grid.

Outputs (all new files; no existing source/report/web files are modified):
  assets/prototypes/self_refining_results.json
  docs/report/figures/prototypes/self_refining_*.png
  tools/report_prototypes/self_refining/RESULTS.md

Usage (from repository root):
  python3 tools/report_prototypes/self_refining/run_self_refining.py
"""
from __future__ import annotations

import hashlib
import json
import platform
import struct
import time
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from sdfc_io import (
    load_external_baselines,
    read_dense_field,
    read_refsurf,
)
from srp_codec import (
    OnDemandCache,
    SurfaceEvaluator,
    block_surface_mask,
    cubic_weight_matrix,
    interp_lattice,
    page_bytes_per_block,
    predict_grid_cubic,
    predict_grid_linear,
    priority_order,
    quantize_residual_blocks,
    reconstruct_grid_from_pages,
    sample_foundation_from_reference,
    serialize_foundation,
    serialize_pages,
    stage_payload_and_metrics,
    world_to_index,
)


REPO = Path(__file__).resolve().parents[3]
FOUNDATION_DIM = 16
BLOCK = 4
QBITS = 8
SLICE_Z = None  # selected automatically as the slice with most occupied samples
BUDGET_FRACTIONS = [0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
STRATEGIES = ["surface_energy", "energy", "raster"]
ONDEMAND_CHECKPOINTS = [256, 1024, 4096, 8192, 12000]


def py(v):
    """Recursively convert numpy scalars/arrays to plain JSON types."""
    if isinstance(v, dict):
        return {str(k): py(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [py(x) for x in v]
    if isinstance(v, np.ndarray):
        return [py(x) for x in v.tolist()]
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def fmt_bytes(n):
    n = float(n)
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MB"
    if n >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n:.0f} B"


def chunked_query_workload(cache, points, checkpoints):
    """Process query points in cumulative chunks and return checkpoint stats."""
    rows = []
    prev = 0
    t0 = time.perf_counter()
    fields_parts = []
    for ck in checkpoints:
        pts = points[prev:ck]
        if len(pts):
            f, st = cache.query(pts)
            fields_parts.append(f)
        elapsed = time.perf_counter() - t0
        rows.append({
            "query_count": int(ck),
            "blocks_generated": int(cache.blocks_generated),
            "blocks_cached_total": int(len(cache.cache)),
            "active_block_fraction": float(len(cache.cache) / (cache.nb ** 3)),
            "block_nodes_generated": int(cache.block_nodes_generated),
            "page_decodes": int(cache.page_decodes),
            "corner_reads": int(8 * ck),
            "elapsed_ms_this_run": float(elapsed * 1000.0),
            "resident_encoded_bytes": int(cache.foundation_raw_bytes + len(cache.cache) * cache.page_bytes_per_block),
            "resident_decoded_cache_bytes": int(
                cache.foundation_raw_bytes + len(cache.cache) * (cache.page_bytes_per_block + cache.block ** 3 * 4)),
        })
        prev = ck
    fields = np.concatenate(fields_parts) if fields_parts else np.zeros(0, dtype=np.float32)
    return rows, fields


def run_ondemand(cache, points, checkpoints, reference_field=None):
    rows, fields = chunked_query_workload(cache, points, checkpoints)
    if reference_field is not None:
        max_diff = float(np.max(np.abs(fields - reference_field))) if len(fields) else 0.0
    else:
        max_diff = None
    final = rows[-1]
    return {
        "workload_checkpoints": rows,
        "final": final,
        "max_abs_field_diff_vs_full_lattice": max_diff,
    }


def make_plots(results, figures_dir: Path):
    figures_dir.mkdir(parents=True, exist_ok=True)
    m = results["metrics"]
    stages_by_strategy = m["staged_refinement"]["strategies"]
    selected_strategy = m["staged_refinement"]["selected_strategy"]
    foundation = m["foundation"]
    baselines = m["prototype_baselines"]
    figure_paths = []

    # ------------------------------------------------------------------
    # Figure 1: refinement frontier (error proxy vs payload bytes)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), constrained_layout=True)
    panels = [
        ("field_rms", "Field RMS on 128$^3$ grid (SDF units)", "log", "log"),
        ("surface_rms", "Surface RMS vs ref grid (12k samples)", "log", "log"),
        ("normal_mean_deg_vs_refgrid", "Normal mean error vs ref-grid gradient (deg)", "log", "log"),
        ("iou", "Occupancy IoU (negative sign)", "log", "linear"),
    ]
    strategy_style = {
        "surface_energy": dict(color="#d62728", marker="o", lw=2.2, ls="-", label="surface-energy priority"),
        "energy": dict(color="#1f77b4", marker="s", lw=1.8, ls="--", label="residual-energy priority"),
        "raster": dict(color="#7f7f7f", marker="^", lw=1.4, ls=":", label="raster block order"),
    }
    for ax, (key, title, xs, ys) in zip(axes.ravel(), panels):
        for strat in STRATEGIES:
            stages = stages_by_strategy[strat]["stages"]
            x = [s["payload"]["payload_zlib_bytes"] / 1024.0 for s in stages]
            y = [s["metrics"][key] for s in stages]
            st = strategy_style[strat]
            ax.plot(x, y, label=st["label"], color=st["color"], marker=st["marker"],
                    markersize=4.5, lw=st["lw"], ls=st["ls"])
        fx = foundation["payload_zlib_bytes"] / 1024.0
        ax.scatter([fx], [foundation["cubic_predictor_metrics"][key]], marker="*", s=190,
                   color="black", zorder=6, label="foundation + cubic predictor")
        ax.scatter([fx], [foundation["linear_predictor_metrics"][key]], marker="v", s=90,
                   color="#9467bd", zorder=6, label="foundation trilinear")
        ux = baselines["uniform16"]["payload_bytes"] / 1024.0
        ax.scatter([ux], [baselines["uniform16"]["metrics"][key]], marker="D", s=70,
                   facecolors="none", edgecolors="#2ca02c", linewidths=2.0, zorder=7,
                   label="uniform16.sdfc (measured here)")
        ax.set_xscale(xs)
        ax.set_yscale(ys)
        ax.set_xlabel("serialized payload bytes (KB; zlib-compressed sections incl. headers)")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.25)
        if key == "iou":
            ax.set_ylim(0.94, 1.003)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(
        "SRHP prototype on rabbit 128$^3$ grid: staged refinement budgets vs accuracy\n"
        "(x = foundation zlib bytes + serialized active-page zlib bytes; full int8 detail ~"
        f"{fmt_bytes(m['full_detail_int8']['payload']['payload_zlib_bytes'])}; dense FP32 = 8192 KB)",
        fontsize=12)
    p = figures_dir / "self_refining_refinement_frontier.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    figure_paths.append({"path": str(p.relative_to(REPO)), "kind": "refinement_frontier"})

    # ------------------------------------------------------------------
    # Figure 2: value slices and 1D profile
    # ------------------------------------------------------------------
    slices = m["slice_data"]
    z_slice = slices["slice_z"]
    y_line = slices["line_y"]
    ref_slice = np.asarray(slices["reference_z_slice"], dtype=np.float32)
    f0lin_slice = np.asarray(slices["foundation_linear_z_slice"], dtype=np.float32)
    f0cub_slice = np.asarray(slices["foundation_cubic_z_slice"], dtype=np.float32)
    selected_slices = slices["strategy_slices"][selected_strategy]
    full_slice = np.asarray(selected_slices[str(BUDGET_FRACTIONS[-1])], dtype=np.float32)
    full_metrics = stages_by_strategy[selected_strategy]["stages"][-1]["metrics"]
    f0lin_metrics = foundation["linear_predictor_metrics"]
    f0cub_metrics = foundation["cubic_predictor_metrics"]

    def stage_entry(frac):
        for s in stages_by_strategy[selected_strategy]["stages"]:
            if abs(s["budget_fraction"] - frac) < 1e-12:
                return s
        raise KeyError(frac)

    show_fracs = [0.01, 0.05, 0.1, 0.35]
    panels_spec = [
        ("Reference (none.sdfc)", ref_slice, "8192 KB field"),
        ("Foundation trilinear", f0lin_slice,
         f"{fmt_bytes(foundation['payload_zlib_bytes'])} | surf {f0lin_metrics['surface_rms']:.2e}"),
        ("Foundation + Catmull-Rom cubic", f0cub_slice,
         f"{fmt_bytes(foundation['payload_zlib_bytes'])} | surf {f0cub_metrics['surface_rms']:.2e}"),
    ]
    for frac in show_fracs:
        s = stage_entry(frac)
        panels_spec.append((
            f"{int(round(frac * 100))}% pages ({s['k_blocks']} blocks)",
            np.asarray(selected_slices[str(frac)], dtype=np.float32),
            f"{fmt_bytes(s['payload']['payload_zlib_bytes'])} | surf {s['metrics']['surface_rms']:.2e}",
        ))
    panels_spec.append((
        "Full int8 detail (100%)",
        full_slice,
        f"{fmt_bytes(full_metrics['payload_zlib_bytes'])} | surf {full_metrics['surface_rms']:.2e}",
    ))

    fig = plt.figure(figsize=(16.5, 18.0), constrained_layout=True)
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 0.9])
    im = None
    for idx, (title, arr, subtitle) in enumerate(panels_spec):
        ax = fig.add_subplot(gs[idx // 4, idx % 4])
        im = ax.imshow(arr, origin="lower", cmap="coolwarm", vmin=-0.15, vmax=0.15,
                       interpolation="nearest", extent=[0, 127, 0, 127])
        ax.set_title(f"{title}\n{subtitle}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    # shared colorbar for SDF slices using a dedicated slim axis
    cax = fig.add_axes([0.995, 0.55, 0.012, 0.35])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("SDF value (clipped to [-0.15, 0.15])")

    # Row 3: absolute error maps for selected stages
    err_specs = [
        ("|err| foundation trilinear", f0lin_slice - ref_slice),
        ("|err| foundation cubic", f0cub_slice - ref_slice),
        ("|err| 10% pages", np.asarray(selected_slices["0.1"], dtype=np.float32) - ref_slice),
        ("|err| full int8 detail", full_slice - ref_slice),
    ]
    err_im = None
    for j, (title, diff) in enumerate(err_specs):
        ax = fig.add_subplot(gs[2, j])
        err_im = ax.imshow(np.abs(diff), origin="lower", cmap="magma",
                           norm=LogNorm(vmin=1e-6, vmax=5e-2), interpolation="nearest",
                           extent=[0, 127, 0, 127])
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    cax2 = fig.add_axes([0.995, 0.28, 0.012, 0.18])
    cb2 = fig.colorbar(err_im, cax=cax2)
    cb2.set_label("|reconstructed - reference| (log)")

    # Row 4: 1D value profile along x through the busiest slice row
    axp = fig.add_subplot(gs[3, :])
    x = np.arange(128)
    prof_specs = [
        ("reference", np.asarray(slices["reference_line"], dtype=np.float32), "black", "-", 2.4),
        ("foundation trilinear", np.asarray(slices["foundation_linear_line"], dtype=np.float32),
         "#9467bd", ":", 1.6),
        ("foundation cubic", np.asarray(slices["foundation_cubic_line"], dtype=np.float32),
         "#2ca02c", "--", 1.8),
        ("10% pages", np.asarray(slices["strategy_lines"][selected_strategy]["0.1"], dtype=np.float32),
         "#ff7f0e", "-", 1.8),
        ("35% pages", np.asarray(slices["strategy_lines"][selected_strategy]["0.35"], dtype=np.float32),
         "#1f77b4", "-", 1.8),
        ("full int8 detail", np.asarray(slices["strategy_lines"][selected_strategy]["1.0"], dtype=np.float32),
         "#d62728", "-", 1.8),
    ]
    for label, y, color, ls, lw in prof_specs:
        axp.plot(x, y, label=label, color=color, ls=ls, lw=lw)
    axp.axhline(0, color="gray", lw=0.8, alpha=0.6)
    occ_line = np.flatnonzero(ref_slice[y_line] < 0)
    if len(occ_line):
        lo = max(0, int(occ_line.min()) - 4)
        hi = min(127, int(occ_line.max()) + 4)
        axp.set_xlim(lo, hi)
    axp.set_xlabel("x lattice index (z=%d, y=%d)" % (z_slice, y_line))
    axp.set_ylabel("SDF value")
    axp.grid(True, alpha=0.25)
    axp.legend(ncol=6, fontsize=9, loc="best")
    axp.set_title("1D value profile through the rabbit (slice z=%d, row y=%d)" % (z_slice, y_line))
    fig.suptitle(
        "Refinement value slices (z=%d, 128x128 lattice; selected strategy: %s)" % (z_slice, selected_strategy),
        fontsize=13)
    p = figures_dir / "self_refining_value_slices.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    figure_paths.append({"path": str(p.relative_to(REPO)), "kind": "value_slices"})

    # ------------------------------------------------------------------
    # Figure 3: on-demand sampled work, memory, payload composition
    # ------------------------------------------------------------------
    od = m["on_demand"]
    mem = m["memory_footprint"]
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.5), constrained_layout=True)
    ax = axes[0, 0]
    for name, color, marker in [("surface_queries", "#d62728", "o"), ("mixed_queries", "#1f77b4", "s")]:
        rows = od[name]["workload_checkpoints"]
        ax.plot([r["query_count"] for r in rows],
                [r["blocks_cached_total"] for r in rows],
                marker=marker, color=color, lw=2, label=name.replace("_", " "))
    total_blocks = m["staged_refinement"]["n_blocks"]
    ax.axhline(total_blocks, color="gray", ls="--", lw=1.2,
               label=f"all {total_blocks} blocks")
    ax.set_xscale("log")
    ax.set_xlabel("query points evaluated")
    ax.set_ylabel("blocks materialized")
    ax.set_title("On-demand lazy block activation")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    mem_items = [
        ("Foundation only (raw)", mem["foundation_only_raw_bytes"], "#2ca02c"),
        ("Surface on-demand: encoded pages", mem["ondemand_surface_encoded_bytes"], "#d62728"),
        ("Surface on-demand: encoded + decoded cache", mem["ondemand_surface_decoded_bytes"], "#ff7f0e"),
        ("Full int8 plan: encoded pages", mem["full_int8_encoded_resident_bytes"], "#9467bd"),
        ("Uniform16 field (raw)", mem["uniform16_field_bytes"], "#1f77b4"),
        ("Dense FP32 grid (raw)", mem["dense_fp32_grid_bytes"], "#7f7f7f"),
    ]
    yy = np.arange(len(mem_items))
    vals = [v for _, v, _ in mem_items]
    ax.barh(yy, vals, color=[c for _, _, c in mem_items], alpha=0.85)
    ax.set_xscale("log")
    ax.set_yticks(yy)
    ax.set_yticklabels([n for n, _, _ in mem_items], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("resident bytes (log scale)")
    ax.set_title("Memory footprint comparison")
    for i, v in enumerate(vals):
        ax.text(v * 1.08, i, fmt_bytes(v), va="center", fontsize=8)
    ax.grid(True, axis="x", which="both", alpha=0.25)
    ax.set_xlim(right=max(vals) * 12)

    ax = axes[0, 2]
    work_items = [
        ("Full lattice node generations", 128 ** 3, "#7f7f7f"),
        ("Surface on-demand node generations", od["surface_queries"]["final"]["block_nodes_generated"], "#d62728"),
        ("Full page decodes", total_blocks, "#9467bd"),
        ("Surface on-demand page decodes", od["surface_queries"]["final"]["page_decodes"], "#ff7f0e"),
        ("Surface corner reads", od["surface_queries"]["final"]["corner_reads"], "#1f77b4"),
        ("Surface query points", od["surface_queries"]["final"]["query_count"], "#2ca02c"),
    ]
    yy = np.arange(len(work_items))
    vals = [v for _, v, _ in work_items]
    ax.barh(yy, vals, color=[c for _, _, c in work_items], alpha=0.85)
    ax.set_xscale("log")
    ax.set_yticks(yy)
    ax.set_yticklabels([n for n, _, _ in work_items], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("work units / counts (log scale)")
    ax.set_title("On-demand sampled work vs full grid work")
    for i, v in enumerate(vals):
        ax.text(v * 1.08, i, f"{int(v):,}", va="center", fontsize=8)
    ax.grid(True, axis="x", which="both", alpha=0.25)
    ax.set_xlim(right=max(vals) * 15)

    ax = axes[1, 0]
    sel_stages = stages_by_strategy[selected_strategy]["stages"]
    budget_labels = ["foundation"] + [
        (f"{s['budget_fraction'] * 100:.2f}%" if s['budget_fraction'] < 0.01
         else f"{s['budget_fraction'] * 100:g}%")
        for s in sel_stages
    ]
    found_bytes = foundation["payload_zlib_bytes"]
    detail_bytes = [0] + [s["payload"]["detail_zlib_bytes"] for s in sel_stages]
    xx = np.arange(len(budget_labels))
    ax.bar(xx - 0.18, [found_bytes] * len(xx), width=0.36, color="#2ca02c", label="foundation (zlib bytes)")
    ax.bar(xx + 0.18, detail_bytes, width=0.36, color="#d62728", label="staged detail (zlib bytes)")
    ax.set_yscale("log")
    ax.set_xticks(xx)
    ax.set_xticklabels(budget_labels, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("payload bytes (log scale)")
    ax.set_title("Partial payload bytes: foundation vs staged detail")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", which="both", alpha=0.25)

    ax = axes[1, 1]
    for name, color, marker in [("surface_queries", "#d62728", "o"), ("mixed_queries", "#1f77b4", "s")]:
        rows = od[name]["workload_checkpoints"]
        ax.plot([r["query_count"] for r in rows],
                [r["elapsed_ms_this_run"] for r in rows],
                marker=marker, color=color, lw=2, label=name.replace("_", " "))
    full_ms = od["full_plan_generation_time_median_sec"] * 1000.0
    ax.axhline(full_ms, color="black", ls="--", lw=1.4,
               label=f"full plan generation (median {full_ms:.1f} ms)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("query points evaluated (cumulative)")
    ax.set_ylabel("CPU wall time (ms, cumulative, log)")
    ax.set_title("Prototype CPU timing (NumPy; not GPU timing)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7)

    ax = axes[1, 2]
    # Max-z projection of blocks touched by 12k surface queries
    nb = m["staged_refinement"]["n_blocks_axis"]
    mask3d = np.zeros((nb, nb, nb), dtype=bool)
    for bid in od["surface_queries"]["final_block_ids"]:
        bz = bid // (nb * nb)
        rem = bid - bz * nb * nb
        by = rem // nb
        bx = rem - by * nb
        mask3d[bz, by, bx] = True
    proj = mask3d.any(axis=0).astype(np.float32)
    ax.imshow(proj, origin="lower", cmap="viridis", vmin=0, vmax=1,
              extent=[0, nb, 0, nb], interpolation="nearest")
    ax.set_xlabel("block x index")
    ax.set_ylabel("block y index")
    ax.set_title("Surface-query touched blocks (max-z projection)\n"
                 f"{len(od['surface_queries']['final_block_ids'])} / {total_blocks} blocks = "
                 f"{100.0 * len(od['surface_queries']['final_block_ids']) / total_blocks:.1f}%")
    p = figures_dir / "self_refining_on_demand.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    figure_paths.append({"path": str(p.relative_to(REPO)), "kind": "on_demand"})

    # ------------------------------------------------------------------
    # Figure 4: contextual comparison against external committed codecs
    # ------------------------------------------------------------------
    ext = m["external_baselines"]["algorithms"]
    full_stage = stages_by_strategy[selected_strategy]["stages"][-1]
    proto_sel = [
        ("Foundation + cubic (0 pages)", foundation["payload_zlib_bytes"], foundation["cubic_predictor_metrics"]),
        ("SRHP 10% pages", stage_entry(0.1)["payload"]["payload_zlib_bytes"], stage_entry(0.1)["metrics"]),
        ("SRHP full int8 detail", full_stage["payload"]["payload_zlib_bytes"], full_stage["metrics"]),
        ("uniform16 measured", baselines["uniform16"]["payload_bytes"], baselines["uniform16"]["metrics"]),
    ]
    ext_sel_names = [
        "uniform16", "deflate16", "narrowband", "wavelet", "block_transform",
        "lifting_wavelet", "tensor_train", "gpu_texture", "predictive", "recursive",
        "self_optimizing", "adaptive", "symbol", "hybrid", "neural_lod_mimic",
        "neural_evolutionary",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.0), constrained_layout=True)
    comp_panels = [
        ("surfaceRms", "surface_rms", "Surface error proxy (log)", "log", "log"),
        ("sdfRms", "field_rms", "Field RMS (log)", "log", "log"),
        ("normalMeanDeg", "normal_mean_deg_vs_refnormals", "Normal mean error (deg, log)", "log", "log"),
        ("iou", "iou", "Occupancy IoU", "log", "linear"),
    ]
    for ax, (ext_key, proto_key, ylabel, xs, ys) in zip(axes.ravel(), comp_panels):
        ex = [a["coreBytes"] / 1024.0 for a in ext if a.get(ext_key) is not None]
        ey = [a[ext_key] for a in ext if a.get(ext_key) is not None]
        ax.scatter(ex, ey, s=42, facecolors="none", edgecolors="#555555", linewidths=1.2,
                   alpha=0.8, label="external codecs (comparison.json)")
        for a in ext:
            if a["name"] in ext_sel_names and a.get(ext_key) is not None:
                ax.annotate(a["name"], (a["coreBytes"] / 1024.0, a[ext_key]),
                            textcoords="offset points", xytext=(4, 3), fontsize=6.2, color="#333333")
        styles = [("#2ca02c", "*", 170), ("#ff7f0e", "P", 110), ("#d62728", "X", 130), ("#1f77b4", "D", 80)]
        for (label, pbytes, pmetrics), (color, marker, size) in zip(proto_sel, styles):
            ax.scatter([pbytes / 1024.0], [pmetrics[proto_key]], marker=marker, s=size,
                       color=color, edgecolors="black", linewidths=0.5, zorder=8, label=label)
        ax.set_xscale(xs)
        ax.set_yscale(ys)
        ax.set_xlabel("payload bytes (KB, log; external = coreBytes, prototype = serialized zlib sections)")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", alpha=0.25)
        if ext_key == "iou":
            ax.set_ylim(0.65, 1.01)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # de-duplicate labels preserving order
    seen = set()
    uh, ul = [], []
    for h, l in zip(handles, labels):
        if l not in seen:
            seen.add(l)
            uh.append(h)
            ul.append(l)
    fig.legend(uh, ul, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(
        "Context only: SRHP prototype points vs committed external codec benchmarks\n"
        "(external metrics = RADV REMBRANDT GPU validation from assets/algorithms/comparison.json; "
        "definitions and pipeline differ — not numerically equivalent)",
        fontsize=11)
    p = figures_dir / "self_refining_external_comparison.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    figure_paths.append({"path": str(p.relative_to(REPO)), "kind": "external_comparison"})
    return figure_paths


def write_results_md(path: Path, results: dict, runtime_sec: float):
    m = results["metrics"]
    foundation = m["foundation"]
    base = m["prototype_baselines"]
    sr = m["staged_refinement"]
    selected = sr["selected_strategy"]
    stages = sr["strategies"][selected]["stages"]
    od = m["on_demand"]
    mem = m["memory_footprint"]
    fig_lines = "\n".join(f"- `{f['path']}` ({f['kind']})" for f in results["figures"])
    inputs = results["notes"]["inputs"]
    lines = []
    lines.append("# Self-Refining Hierarchical Program (SRHP) Prototype — Results\n")
    lines.append("Generated by `tools/report_prototypes/self_refining/run_self_refining.py` "
                 "(NumPy CPU prototype; all numbers below are measured by this run).\n")
    lines.append("## Inputs and method\n")
    lines.append("- Reference grid: dense FP32 rabbit grid decoded from `assets/algorithms/none.sdfc` "
                 f"({inputs['reference']['dim']}^3, bounds {inputs['reference']['bounds']}).")
    lines.append("- Comparison baseline decoded from `assets/algorithms/uniform16.sdfc` (FP16).")
    lines.append(f"- Surface proxy samples: {inputs['surface_samples']['count']} positions + normals "
                 "from `REFSURF` in `assets/algorithms/none.sdfc`.")
    lines.append("- Model: `F(x) = CatmullRom(foundation 16^3 FP16)(x) + Trilinear(active sparse 4^3 INT8 residual pages)(x)`.")
    lines.append("- Foundation is sampled from the reference with trilinear interpolation and stored FP16. "
                 "The Catmull-Rom tricubic predictor is deterministic and adds zero payload bytes.")
    lines.append("- Residual pages hold per-block FP16 scale + 64 INT8 residual samples relative to the predictor; "
                 f"total blocks = {sr['n_blocks']} (axis {sr['n_blocks_axis']}), block = {BLOCK}^3. "
                 "Payload bytes are measured by serializing sections and compressing with zlib level 6; raw bytes are also reported.")
    lines.append("- Priority strategies: `surface_energy` (surface-relevant blocks first, then residual energy), "
                 "`energy` (residual L2 energy), `raster` (block index order).")
    lines.append("- Metrics: full 128^3 grid field RMS/MAE/max; surface RMS/MAE/max vs reference-grid field at the "
                 "12k REFSURF positions; occupancy IoU (sign < 0); normal proxy = angle between normalized central-difference "
                 "gradients of reconstructed and reference grids at the REFSURF positions. `normal_mean_deg_vs_refnormals` "
                 "is also reported against the provided REFSURF mesh normals for context (the reference grid itself gives "
                 f"{base['reference_grid_vs_mesh_normals_deg']:.2f} deg).\n")
    lines.append("## Reproduce\n")
    lines.append("```bash\npython3 tools/report_prototypes/self_refining/run_self_refining.py\n```\n")
    lines.append(f"- Prototype runtime this run: {runtime_sec:.2f} s (Python {platform.python_version()}, NumPy {np.__version__}, "
                 f"Matplotlib {matplotlib.__version__}).")
    lines.append("- Outputs: `assets/prototypes/self_refining_results.json`, "
                 "`docs/report/figures/prototypes/self_refining_*.png`, this file.\n")
    lines.append("## Foundation and full-detail endpoints\n")
    lines.append("| Configuration | Payload (zlib) | Detail bytes | Field RMS | Surface RMS | Normal vs ref grid (deg) | Normal vs REFSURF normals (deg) | IoU |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    rows = [
        ("Foundation trilinear", foundation["payload_zlib_bytes"], 0, foundation["linear_predictor_metrics"]),
        ("Foundation + cubic predictor", foundation["payload_zlib_bytes"], 0, foundation["cubic_predictor_metrics"]),
        ("uniform16.sdfc (measured here)", base["uniform16"]["payload_bytes"], 0, base["uniform16"]["metrics"]),
        ("SRHP full int8 detail (4^3 pages)", m["full_detail_int8"]["payload"]["payload_zlib_bytes"],
         m["full_detail_int8"]["payload"]["detail_zlib_bytes"], m["full_detail_int8"]["metrics"]),
        ("SRHP full int16 detail (variant)", m["full_detail_int16"]["payload"]["payload_zlib_bytes"],
         m["full_detail_int16"]["payload"]["detail_zlib_bytes"], m["full_detail_int16"]["metrics"]),
        ("Dense FP32 (none.sdfc)", base["dense_fp32"]["payload_bytes"], 0, base["dense_fp32"]["metrics"]),
    ]
    for name, pb, db, met in rows:
        lines.append(f"| {name} | {pb:,} B ({pb/1024:.1f} KB) | {db:,} B | {met['field_rms']:.3e} | "
                     f"{met['surface_rms']:.3e} | {met['normal_mean_deg_vs_refgrid']:.3f} | "
                     f"{met['normal_mean_deg_vs_refnormals']:.3f} | {met['iou']:.5f} |")
    lines.append("")
    lines.append("## Staged refinement frontier (selected strategy: `{0}`)\n".format(selected))
    lines.append("| Budget | Blocks | Foundation+zlib | Detail raw | Detail zlib | Total payload zlib | Field RMS | Surface RMS | Normal vs ref grid (deg) | IoU |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in stages:
        p = s["payload"]
        met = s["metrics"]
        lines.append(f"| {s['budget_fraction']*100:.2f}% | {s['k_blocks']} | {p['foundation_zlib_bytes']:,} | "
                     f"{p['detail_raw_bytes']:,} | {p['detail_zlib_bytes']:,} | {p['payload_zlib_bytes']:,} | "
                     f"{met['field_rms']:.3e} | {met['surface_rms']:.3e} | "
                     f"{met['normal_mean_deg_vs_refgrid']:.3f} | {met['iou']:.5f} |")
    lines.append("")
    lines.append("### Priority strategy comparison at 10% budget\n")
    lines.append("| Strategy | Payload zlib | Field RMS | Surface RMS | Normal vs ref grid (deg) | IoU |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for strat in STRATEGIES:
        st = next(s for s in sr["strategies"][strat]["stages"] if abs(s["budget_fraction"] - 0.1) < 1e-12)
        met = st["metrics"]
        lines.append(f"| {strat} | {st['payload']['payload_zlib_bytes']:,} B | {met['field_rms']:.3e} | "
                     f"{met['surface_rms']:.3e} | {met['normal_mean_deg_vs_refgrid']:.3f} | {met['iou']:.5f} |")
    lines.append("")
    lines.append("## On-demand sampled work and memory footprint\n")
    lines.append("Workloads evaluate deterministic query points with a lazy block cache; only blocks containing the 8 trilinear "
                 "corners of each query are generated. `surface_queries` uses the 12k REFSURF positions; `mixed_queries` uses "
                 "6000 REFSURF positions + 6000 deterministic uniform interior points (seed 20261227), shuffled.")
    lines.append("")
    lines.append("| Workload | Queries | Blocks active | Frac blocks | Resident encoded | Encoded+decoded cache | Nodes generated | Page decodes | Corner reads | Elapsed ms | Max diff vs full-grid query |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in ("surface_queries", "mixed_queries"):
        f = od[name]["final"]
        diff = od[name]["max_abs_field_diff_vs_full_lattice"]
        diff_s = "n/a (non-surface points)" if diff is None else f"{diff:.2e}"
        lines.append(f"| {name} | {f['query_count']} | {f['blocks_cached_total']} | {f['active_block_fraction']*100:.2f}% | "
                     f"{f['resident_encoded_bytes']:,} B | {f['resident_decoded_cache_bytes']:,} B | "
                     f"{f['block_nodes_generated']:,} | {f['page_decodes']} | {f['corner_reads']:,} | "
                     f"{f['elapsed_ms_this_run']:.1f} | {diff_s} |")
    lines.append("")
    lines.append("Checkpoint progression (`surface_queries`):\n")
    lines.append("| Queries | Blocks | Frac blocks | Resident encoded B | Nodes generated | Elapsed ms |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for r in od["surface_queries"]["workload_checkpoints"]:
        lines.append(f"| {r['query_count']} | {r['blocks_cached_total']} | {r['active_block_fraction']*100:.2f}% | "
                     f"{r['resident_encoded_bytes']:,} | {r['block_nodes_generated']:,} | {r['elapsed_ms_this_run']:.1f} |")
    lines.append("")
    lines.append("Memory footprint comparison:\n")
    lines.append("| Representation | Bytes | Human |")
    lines.append("|---|---:|---:|")
    for k, label in [
        ("foundation_only_raw_bytes", "Foundation only (raw FP16 grid + header)"),
        ("ondemand_surface_encoded_bytes", "On-demand surface workload: encoded resident pages"),
        ("ondemand_surface_decoded_bytes", "On-demand surface workload: encoded + decoded block cache"),
        ("full_int8_encoded_resident_bytes", "Full int8 plan: all encoded pages resident"),
        ("uniform16_field_bytes", "uniform16.sdfc dense FP16 field payload"),
        ("dense_fp32_grid_bytes", "Dense FP32 grid values (128^3*4)"),
    ]:
        lines.append(f"| {label} | {mem[k]:,} | {fmt_bytes(mem[k])} |")
    lines.append("")
    lines.append(f"- Full plan generation median wall time (CPU NumPy): "
                 f"{od['full_plan_generation_time_median_sec']*1000:.2f} ms; "
                 f"surface workload full query median: {od['surface_full_query_time_median_sec']*1000:.2f} ms. "
                 "These are CPU prototype timings, not GPU measurements.")
    lines.append(f"- Determinism: foundation sha256 `{foundation['serialization_sha256']}`, "
                 f"full stage sha256 `{m['full_detail_int8']['payload']['stage_sha256']}`; "
                 f"repeat serialization equal = {foundation['repeat_serialization_equal']}.")
    lines.append("")
    lines.append("## External committed codecs (context only)\n")
    lines.append("Values below are copied from `assets/algorithms/comparison.json` (GPU RADV REMBRANDT benchmark) for context; "
                 "their validation pipeline and metric definitions differ from this CPU prototype. See the disclaimer in the JSON. "
                 "The `uniform16` row is also measured directly here using the prototype metric definitions.\n")
    lines.append("| Algorithm | coreBytes KB | storedFieldBytes KB | sdfRms | surfaceRms | normalMeanDeg | IoU | finestRayMs |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    sel_ext = {a["name"]: a for a in m["external_baselines"]["algorithms"]}
    for name in ["uniform16", "deflate16", "narrowband", "wavelet", "block_transform", "lifting_wavelet",
                 "tensor_train", "predictive", "recursive", "self_optimizing", "symbol", "adaptive", "hybrid",
                 "neural_lod_mimic", "neural_evolutionary"]:
        a = sel_ext.get(name)
        if not a:
            continue
        lines.append(f"| {name} | {a['coreBytes']/1024:.1f} | {a['storedFieldBytes']/1024:.1f} | "
                     f"{a['sdfRms']:.3e} | {a['surfaceRms']:.3e} | {a['normalMeanDeg']:.2f} | "
                     f"{a['iou']:.4f} | {a['finestRayMs']:.2f} |")
    lines.append("")
    lines.append("## Figures\n")
    lines.append(fig_lines)
    lines.append("")
    lines.append("## Limitations\n")
    for lim in results["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    path.write_text("\n".join(lines))


def main():
    t_start = time.perf_counter()
    assets_dir = REPO / "assets"
    figures_dir = REPO / "docs" / "report" / "figures" / "prototypes"
    out_json = assets_dir / "prototypes" / "self_refining_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("[1/8] Decoding SDFC inputs...")
    ref_info = read_dense_field(assets_dir / "algorithms" / "none.sdfc")
    uni_info = read_dense_field(assets_dir / "algorithms" / "uniform16.sdfc")
    refsurf = read_refsurf(assets_dir / "algorithms" / "none.sdfc")
    external = load_external_baselines(assets_dir / "algorithms" / "comparison.json")
    ref_grid = ref_info["grid"].astype(np.float32)
    uni_grid = uni_info["grid"].astype(np.float32)
    assert ref_grid.shape == uni_grid.shape
    dim = ref_info["dim"]
    grid_min = ref_info["grid_min"].astype(np.float32)
    grid_max = ref_info["grid_max"].astype(np.float32)
    assert dim == 128 and dim % BLOCK == 0
    nb = dim // BLOCK
    n_blocks = nb ** 3
    print(f"  reference {dim}^3, surface samples {refsurf['count']}, blocks {n_blocks}")

    print("[2/8] Building foundation and predictors...")
    t0 = time.perf_counter()
    foundation_half, foundation_coarse = sample_foundation_from_reference(ref_grid, FOUNDATION_DIM)
    foundation_ser = serialize_foundation(foundation_half, dim, grid_min, grid_max)
    # determinism repeat
    foundation_half2, _ = sample_foundation_from_reference(ref_grid, FOUNDATION_DIM)
    foundation_ser2 = serialize_foundation(foundation_half2, dim, grid_min, grid_max)
    repeat_equal = (foundation_ser["sha256"] == foundation_ser2["sha256"])
    W = cubic_weight_matrix(FOUNDATION_DIM, dim)
    linear_grid = predict_grid_linear(foundation_half, dim)
    predictor_cubic = predict_grid_cubic(foundation_half, W)
    residual = ref_grid - predictor_cubic
    quant8 = quantize_residual_blocks(residual, block=BLOCK, qbits=8)
    quant16 = quantize_residual_blocks(residual, block=BLOCK, qbits=16)
    print(f"  foundation raw {foundation_ser['raw_bytes']} B, zlib {foundation_ser['zlib_bytes']} B; "
          f"predictor grid shape {predictor_cubic.shape}")

    surface_eval = SurfaceEvaluator(ref_grid, grid_min, grid_max, refsurf["positions"], refsurf["normals"])
    print(f"  ref-grid normal vs REFSURF normals baseline: {surface_eval.ref_grid_vs_mesh_normal_deg:.2f} deg")

    print("[3/8] Evaluating baselines, foundation and full-detail endpoints...")
    foundation_linear_metrics = surface_eval.evaluate(linear_grid)
    foundation_cubic_metrics = surface_eval.evaluate(predictor_cubic)
    dense_metrics = surface_eval.evaluate(ref_grid)
    uniform16_metrics = surface_eval.evaluate(uni_grid)

    # full int8 endpoint and int16 variant
    full8_payload = serialize_pages(np.ones(n_blocks, dtype=bool), quant8["q"], quant8["scales"],
                                    BLOCK, dim, qbits=8)
    full8_grid, full8_metrics, _ = stage_payload_and_metrics(
        predictor_cubic, surface_eval, quant8, np.arange(n_blocks), n_blocks,
        foundation_ser, BLOCK, dim)
    full8_metrics.update({
        "detail_raw_bytes": full8_payload["raw_bytes"],
        "detail_zlib_bytes": full8_payload["zlib_bytes"],
        "foundation_raw_bytes": foundation_ser["raw_bytes"],
        "foundation_zlib_bytes": foundation_ser["zlib_bytes"],
        "payload_raw_bytes": foundation_ser["raw_bytes"] + full8_payload["raw_bytes"],
        "payload_zlib_bytes": foundation_ser["zlib_bytes"] + full8_payload["zlib_bytes"],
        "total_payload_bytes": foundation_ser["zlib_bytes"] + full8_payload["zlib_bytes"],
        "foundation_payload_bytes": foundation_ser["zlib_bytes"],
        "detail_payload_bytes": full8_payload["zlib_bytes"],
        "resident_encoded_bytes": foundation_ser["raw_bytes"] + n_blocks * page_bytes_per_block(BLOCK, 8),
        "stage_sha256": full8_payload["sha256"],
    })
    full8_bundle = {
        "metrics": full8_metrics,
        "payload": {
            "foundation_raw_bytes": foundation_ser["raw_bytes"],
            "foundation_zlib_bytes": foundation_ser["zlib_bytes"],
            "detail_raw_bytes": full8_payload["raw_bytes"],
            "detail_zlib_bytes": full8_payload["zlib_bytes"],
            "payload_raw_bytes": foundation_ser["raw_bytes"] + full8_payload["raw_bytes"],
            "payload_zlib_bytes": foundation_ser["zlib_bytes"] + full8_payload["zlib_bytes"],
            "stage_sha256": full8_payload["sha256"],
        },
    }
    full16_payload = serialize_pages(np.ones(n_blocks, dtype=bool), quant16["q"], quant16["scales"],
                                     BLOCK, dim, qbits=16)
    full16_grid, full16_metrics, _ = stage_payload_and_metrics(
        predictor_cubic, surface_eval, quant16, np.arange(n_blocks), n_blocks,
        foundation_ser, BLOCK, dim)
    full16_metrics.update({
        "detail_raw_bytes": full16_payload["raw_bytes"],
        "detail_zlib_bytes": full16_payload["zlib_bytes"],
        "payload_raw_bytes": foundation_ser["raw_bytes"] + full16_payload["raw_bytes"],
        "payload_zlib_bytes": foundation_ser["zlib_bytes"] + full16_payload["zlib_bytes"],
        "stage_sha256": full16_payload["sha256"],
    })
    full16_bundle = {
        "metrics": full16_metrics,
        "payload": {
            "foundation_raw_bytes": foundation_ser["raw_bytes"],
            "foundation_zlib_bytes": foundation_ser["zlib_bytes"],
            "detail_raw_bytes": full16_payload["raw_bytes"],
            "detail_zlib_bytes": full16_payload["zlib_bytes"],
            "payload_raw_bytes": foundation_ser["raw_bytes"] + full16_payload["raw_bytes"],
            "payload_zlib_bytes": foundation_ser["zlib_bytes"] + full16_payload["zlib_bytes"],
            "stage_sha256": full16_payload["sha256"],
        },
    }

    print("[4/8] Evaluating staged refinement budgets and priority strategies...")
    surface_mask = block_surface_mask(ref_grid, BLOCK, band=0.02)
    energy = quant8["energy_l2"]
    # slice selection from reference occupancy
    occ = ref_grid < 0
    slice_z = int(np.argmax(occ.sum(axis=(1, 2))))
    row_sums = (ref_grid[slice_z] < 0).sum(axis=1) if False else occ[slice_z].sum(axis=1)
    line_y = int(np.argmax(row_sums))
    slice_fracs = {0.01, 0.05, 0.1, 0.35, 1.0}
    slice_records = {}
    slice_lines = {}
    strategies_out = {}
    for strat in STRATEGIES:
        order = priority_order(nb, energy, surface_mask, strat)
        stages = []
        slice_records[strat] = {}
        slice_lines[strat] = {}
        for frac in BUDGET_FRACTIONS:
            k = max(1, int(round(frac * n_blocks)))
            recon_grid, metrics, payload = stage_payload_and_metrics(
                predictor_cubic, surface_eval, quant8, order, k,
                foundation_ser, BLOCK, dim)
            stages.append({
                "budget_fraction": float(frac),
                "k_blocks": int(k),
                "active_block_fraction": float(k / n_blocks),
                "payload": {
                    "foundation_raw_bytes": metrics["foundation_raw_bytes"],
                    "foundation_zlib_bytes": metrics["foundation_zlib_bytes"],
                    "detail_raw_bytes": metrics["detail_raw_bytes"],
                    "detail_zlib_bytes": metrics["detail_zlib_bytes"],
                    "payload_raw_bytes": metrics["payload_raw_bytes"],
                    "payload_zlib_bytes": metrics["payload_zlib_bytes"],
                    "stage_sha256": payload["sha256"],
                },
                "metrics": metrics,
            })
            if frac in slice_fracs:
                slice_records[strat][str(frac)] = recon_grid[slice_z].astype(np.float32).copy()
                slice_lines[strat][str(frac)] = recon_grid[slice_z, line_y].astype(np.float32).copy()
        strategies_out[strat] = {
            "priority_order_head_block_ids": order[:20].tolist(),
            "stages": stages,
        }
        if strat == "surface_energy":
            print(f"  {strat} budgets done: 10% surf rms {stages[5]['metrics']['surface_rms']:.3e}, "
                  f"full surf rms {stages[-1]['metrics']['surface_rms']:.3e}")
    # select strategy: lowest surface_rms at 10% budget (tie -> field_rms)
    def score(strat):
        st = next(s for s in strategies_out[strat]["stages"] if abs(s["budget_fraction"] - 0.1) < 1e-12)
        return (st["metrics"]["surface_rms"], st["metrics"]["field_rms"])
    selected_strategy = min(STRATEGIES, key=score)
    # full8 metrics computed before; ensure stage 100% equals full8 (should match)
    print(f"  selected strategy: {selected_strategy}")

    print("[5/8] Evaluating on-demand lazy cache workloads...")
    foundation_raw_bytes = foundation_ser["raw_bytes"]
    page_bpb = page_bytes_per_block(BLOCK, 8)
    # Full-plan generation timing (median of 3)
    full_gen_times = []
    for _ in range(3):
        t = time.perf_counter()
        pg = predict_grid_cubic(foundation_half, W)
        fg = reconstruct_grid_from_pages(pg, quant8["recon_blk"], None, BLOCK)
        full_gen_times.append(time.perf_counter() - t)
    full_gen_median = float(np.median(full_gen_times))
    # Reference query values for surface points using full int8 lattice
    idx_surf = world_to_index(refsurf["positions"], grid_min, grid_max, dim)
    ref_surface_queries_full = interp_lattice(full8_grid, idx_surf[:, 0], idx_surf[:, 1], idx_surf[:, 2])

    def make_cache():
        c = OnDemandCache(foundation_half, W, FOUNDATION_DIM,
                          quant8["q"], quant8["scales"], BLOCK, dim, grid_min, grid_max)
        # attach small metadata for reporting
        c.foundation_raw_bytes = foundation_raw_bytes
        c.page_bytes_per_block = page_bpb
        return c

    surface_points = refsurf["positions"].astype(np.float32).copy()
    rng = np.random.default_rng(20261227)
    n_surf_mixed = 6000
    n_uni_mixed = 6000
    uniform_pts = rng.uniform(grid_min.astype(np.float64), grid_max.astype(np.float64),
                              size=(n_uni_mixed, 3)).astype(np.float32)
    mixed = np.concatenate([
        surface_points[:n_surf_mixed],
        uniform_pts,
    ], axis=0)
    perm = rng.permutation(len(mixed))
    mixed = mixed[perm]

    cache_surface = make_cache()
    print("  surface workload lazy queries...")
    od_surface = run_ondemand(cache_surface, surface_points, ONDEMAND_CHECKPOINTS,
                              reference_field=ref_surface_queries_full)
    od_surface["final_block_ids"] = sorted(int(k) for k in cache_surface.cache.keys())
    od_surface["foundation_raw_bytes"] = foundation_raw_bytes
    od_surface["page_bytes_per_block"] = page_bpb
    # repeat timing for full surface workload
    surf_times = []
    for _ in range(3):
        c = make_cache()
        t = time.perf_counter()
        c.query(surface_points)
        surf_times.append(time.perf_counter() - t)
    surf_query_median = float(np.median(surf_times))

    cache_mixed = make_cache()
    print("  mixed workload lazy queries...")
    od_mixed = run_ondemand(cache_mixed, mixed, ONDEMAND_CHECKPOINTS, reference_field=None)
    od_mixed["final_block_ids"] = sorted(int(k) for k in cache_mixed.cache.keys())
    od_mixed["foundation_raw_bytes"] = foundation_raw_bytes
    od_mixed["page_bytes_per_block"] = page_bpb

    # memory footprint numbers
    n_active_surface = od_surface["final"]["blocks_cached_total"]
    memory_footprint = {
        "foundation_only_raw_bytes": int(foundation_raw_bytes),
        "ondemand_surface_encoded_bytes": int(foundation_raw_bytes + n_active_surface * page_bpb),
        "ondemand_surface_decoded_bytes": int(foundation_raw_bytes + n_active_surface * (page_bpb + BLOCK ** 3 * 4)),
        "full_int8_encoded_resident_bytes": int(foundation_raw_bytes + n_blocks * page_bpb),
        "full_int8_plan_payload_zlib_bytes": int(full8_bundle["payload"]["payload_zlib_bytes"]),
        "uniform16_field_bytes": int(dim ** 3 * 2),
        "uniform16_field_payload_bytes": int(uni_info["field_payload_bytes"]),
        "dense_fp32_grid_bytes": int(dim ** 3 * 4),
        "dense_fp32_field_payload_bytes": int(ref_info["field_payload_bytes"]),
        "notes": "Resident bytes are prototype decoder memory: raw foundation + page slots (u16 index+f16 scale+int8 samples) "
                 "and, separately, decoded float32 block cache (64*4 B per active block). External codec GPU memory is in the "
                 "external comparison table, not mixed into these prototype measurements."
    }

    print("[6/8] Packaging results...")
    # validation of lazy query exactness: surface values vs full lattice trilinear
    max_lazy_diff = od_surface["max_abs_field_diff_vs_full_lattice"]
    print(f"  lazy surface query max abs diff vs full lattice trilinear: {max_lazy_diff:.3e}")

    # slice data for plotting
    slice_data = {
        "slice_z": slice_z,
        "line_y": line_y,
        "slice_axis": "z (grid indexed [z,y,x])",
        "reference_z_slice": ref_grid[slice_z].tolist(),
        "foundation_linear_z_slice": linear_grid[slice_z].tolist(),
        "foundation_cubic_z_slice": predictor_cubic[slice_z].tolist(),
        "reference_line": ref_grid[slice_z, line_y].tolist(),
        "foundation_linear_line": linear_grid[slice_z, line_y].tolist(),
        "foundation_cubic_line": predictor_cubic[slice_z, line_y].tolist(),
        "strategy_slices": {k: {kk: vv.tolist() for kk, vv in d.items()} for k, d in slice_records.items()},
        "strategy_lines": {k: {kk: vv.tolist() for kk, vv in d.items()} for k, d in slice_lines.items()},
    }

    inputs = {
        "reference": {
            "path": "assets/algorithms/none.sdfc",
            "dim": dim,
            "bounds": [float(x) for x in grid_min] + [float(x) for x in grid_max],
            "storage": ref_info["storage"],
            "field_payload_bytes": int(ref_info["field_payload_bytes"]),
            "file_bytes": int(ref_info["file_bytes"]),
        },
        "uniform16": {
            "path": "assets/algorithms/uniform16.sdfc",
            "dim": uni_info["dim"],
            "storage": uni_info["storage"],
            "field_payload_bytes": int(uni_info["field_payload_bytes"]),
            "file_bytes": int(uni_info["file_bytes"]),
        },
        "surface_samples": {
            "source": "REFSURF section in assets/algorithms/none.sdfc",
            "count": int(refsurf["count"]),
        },
        "comparison_json": "assets/algorithms/comparison.json",
    }

    metrics = {
        "foundation": {
            "foundation_dim": FOUNDATION_DIM,
            "block_dim": BLOCK,
            "qbits": QBITS,
            "foundation_raw_bytes": int(foundation_ser["raw_bytes"]),
            "foundation_zlib_bytes": int(foundation_ser["zlib_bytes"]),
            "payload_zlib_bytes": int(foundation_ser["zlib_bytes"]),
            "serialization_sha256": foundation_ser["sha256"],
            "repeat_serialization_equal": bool(repeat_equal),
            "linear_predictor_metrics": foundation_linear_metrics,
            "cubic_predictor_metrics": foundation_cubic_metrics,
            "coarse_grid_value_range": [float(foundation_coarse.min()), float(foundation_coarse.max())],
        },
        "prototype_baselines": {
            "reference_grid_vs_mesh_normals_deg": float(surface_eval.ref_grid_vs_mesh_normal_deg),
            "dense_fp32": {
                "payload_bytes": int(dim ** 3 * 4),
                "field_payload_bytes_in_sdfc": int(ref_info["field_payload_bytes"]),
                "metrics": dense_metrics,
            },
            "uniform16": {
                "payload_bytes": int(uni_info["field_payload_bytes"]),
                "raw_grid_values_bytes": int(dim ** 3 * 2),
                "metrics": uniform16_metrics,
            },
        },
        "staged_refinement": {
            "n_blocks": int(n_blocks),
            "n_blocks_axis": int(nb),
            "block_dim": BLOCK,
            "budget_fractions": BUDGET_FRACTIONS,
            "selected_strategy": selected_strategy,
            "selection_rule": "lowest surface_rms at 10% budget (tie-break: lowest field_rms)",
            "strategies": strategies_out,
        },
        "full_detail_int8": full8_bundle,
        "full_detail_int16": full16_bundle,
        "on_demand": {
            "checkpoint_query_counts": ONDEMAND_CHECKPOINTS,
            "surface_queries": od_surface,
            "mixed_queries": od_mixed,
            "full_plan_generation_time_median_sec": full_gen_median,
            "full_plan_generation_time_samples_sec": full_gen_times,
            "surface_full_query_time_median_sec": surf_query_median,
            "surface_full_query_time_samples_sec": surf_times,
            "full_lattice_node_generations": int(dim ** 3),
            "full_plan_pages": int(n_blocks),
            "max_lazy_vs_full_lattice_abs_diff": float(max_lazy_diff),
        },
        "memory_footprint": memory_footprint,
        "slice_data": slice_data,
        "external_baselines": external,
        "determinism": {
            "foundation_sha256": foundation_ser["sha256"],
            "full_stage_sha256": full8_payload["sha256"],
            "repeat_foundation_equal": bool(repeat_equal),
        },
    }

    limitations = [
        "CPU NumPy prototype on a single 128^3 rabbit grid; not a GPU implementation, shader, codec change or serialization format change.",
        "Refinement pages are encoded at compile time from the reference grid and then materialized on demand; this is stored sparse residual pages plus a deterministic functional predictor, not fully procedural/generative detail with zero stored residual information.",
        "Metrics are prototypes: field errors at lattice nodes, surface errors vs the reference grid (not the original mesh) at the 12,000 REFSURF positions, and normal errors from central-difference gradients. Other definitions (e.g. meshes, ray hits, topology components, thin-feature recall) are not evaluated.",
        "No topology certificate, component/cavity check, conservative Lipschitz/omission envelope, or ray-marching safety guarantee is implemented; the module does not run ray marching.",
        "On-demand workloads evaluate sampled query points (REFSURF surface positions and deterministic uniform points), not a rendered camera frame or actual ray requests; surface queries are best-case localized and uniform queries touch many blocks.",
        "Priority orders are computed offline from reference residual energy and surface-band occupancy; no online visibility, multi-view, temporal, or memory-pressure eviction policy is simulated.",
        "CLI timing is Python/NumPy wall time on CPU and includes Python overhead; it is not comparable to external GPU ray-time figures.",
        "External codec values from assets/algorithms/comparison.json use a different validation/rendering pipeline and are contextual comparisons only, not numerically identical measurements.",
        "Payload byte comparisons use zlib level 6 over prototype sections (headers included) vs raw dense values or external stored/core bytes; byte accounting conventions differ slightly.",
        "Per task scope, no existing source, report, or web files were modified and no GitHub Pages publish was performed.",
    ]

    results = {
        "report": "docs/report/self_refining_sdf_architecture.tex",
        "algorithm": {
            "name": "SRHP prototype: foundation + deterministic hierarchical predictor + sparse residual pages",
            "form": "F(x) = CatmullRom3D(foundation_16^3_fp16)(x) + Trilinear(active sparse 4^3 int8 residual pages)(x)",
            "foundation": "16^3 FP16 coarse grid sampled trilinearly from the reference grid, serialized with header",
            "predictor": "deterministic separable Catmull-Rom tricubic interpolation (zero extra payload bytes)",
            "refinement_plan": "4^3-sample residual pages with per-block FP16 scale and 64 INT8 residuals; staged budgets by surface-energy / residual-energy / raster order",
            "on_demand": "lazy block cache: query trilinear corners materialize only touched blocks (foundation predictor + dequantized residual page)",
            "dependency_graph": "implicit RDG: foundation/root -> deterministic predictor -> independent residual pages -> trilinear query",
            "deterministic": True,
        },
        "status": "completed",
        "metrics": metrics,
        "notes": {
            "inputs": inputs,
            "reproduce": "python3 tools/report_prototypes/self_refining/run_self_refining.py",
            "runtime_sec": None,  # filled below after plotting
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "matplotlib": matplotlib.__version__,
                "platform": platform.platform(),
            },
            "commands": {
                "run": "python3 tools/report_prototypes/self_refining/run_self_refining.py",
                "decode_check": "python3 -c \"import sys; sys.path.insert(0,'tools/report_prototypes/self_refining'); from sdfc_io import read_dense_field; print(read_dense_field('assets/algorithms/none.sdfc')['grid'].shape)\"",
            },
            "design_summary": "Compact 16^3 FP16 foundation + deterministic Catmull-Rom predictor + sparse 4^3 INT8 residual pages, with staged budgets and lazy on-demand block materialization; all measurements are real outputs of this run.",
            "web_sync_note": "Task explicitly scoped this work to new files only (tools/report_prototypes/self_refining/, assets/prototypes/, docs/report/figures/prototypes/); existing source/report/web files were not modified.",
        },
        "figures": [],  # filled below
        "limitations": limitations,
    }

    print("[7/8] Rendering figures...")
    results["figures"] = make_plots(results, figures_dir)
    for f in results["figures"]:
        print("  wrote", f["path"])
    # Slice arrays are only needed for plotting; keep the JSON compact.
    sd = metrics["slice_data"]
    metrics["slice_data"] = {
        "slice_z": sd["slice_z"],
        "line_y": sd["line_y"],
        "slice_axis": sd["slice_axis"],
        "note": "Raw 2D slice / 1D profile arrays are used only to render "
                "docs/report/figures/prototypes/self_refining_value_slices.png and are omitted from this JSON.",
    }

    runtime_sec = time.perf_counter() - t_start
    results["notes"]["runtime_sec"] = runtime_sec
    results["metrics"]["runtime_sec"] = runtime_sec

    print("[8/8] Writing JSON and RESULTS.md...")
    out_json.write_text(json.dumps(py(results), indent=2))
    md_path = REPO / "tools" / "report_prototypes" / "self_refining" / "RESULTS.md"
    write_results_md(md_path, py(results), runtime_sec)
    print(f"Done in {runtime_sec:.2f} s")
    print("JSON:", out_json)
    print("MD:", md_path)


if __name__ == "__main__":
    main()
