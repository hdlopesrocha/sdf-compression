#!/usr/bin/env python3
"""Merge advanced trainer benchmark suites and render Markdown + summary figure."""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _fmt(v, d=5):
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v):.{d}f}"
    return "—"


def _fmtint(v):
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{int(round(float(v)))}"
    return "—"


def _read(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_markdown(combined: dict) -> str:
    lines = ["# Neural Evolution Advanced Optimization Benchmark", ""]
    lines.append(f"Generated: {combined.get('generated', '')}")
    lines.append("")
    lines.append("This report aggregates measured trainer runs from the advanced hybrid optimization system. "
                 "All runs use identical normalized inputs, deterministic budgets/seeds per suite and export "
                 "quantization-aware analytical FLDD type-14/NEVS models. Topology and LOD metrics are empirical "
                 "trainer diagnostics; GPU evaluation cost is a structural estimate unless a C++/Vulkan timing is "
                 "explicitly reported separately.")
    lines.append("")
    main = combined.get("main_suite", {})
    lines.append(f"- Main comparison suite (torus, seeds {main.get('seeds')}): {len(main.get('records', []))} runs across {len(main.get('experiments', []))} configurations.")
    lines.append(f"- Controlled-shape suite (all synthetic shapes, baseline vs hybrid advanced): {len(combined.get('synthetic_shapes', {}).get('records', []))} runs.")
    lines.append(f"- Repository asset suite (rabbit.obj + symmetric_blob.obj): {len(combined.get('repository_assets', {}).get('records', []))} runs.")
    lines.append(f"- C++/Vulkan runtime import verification requested: {combined.get('runtime_verification_requested', False)}; "
                 f"successful import checks: {combined.get('runtime_import_ok_count', 0)}/{combined.get('runtime_import_checked_count', 0)}.")
    lines.append("")
    lines.append("## 1. Main comparative suite — torus (medians across seeds; std shown in variability section)")
    lines.append("")
    lines.append("| Category | Experiment | Runs | SDF RMS | Volume RMS | Sign err | Surface max | Normal deg | Primitives | Instructions | Serialized B | FLDD B | LOD weighted | Topology | Wall s | Archive | HV | Candidate evals |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in main.get("aggregated", []):
        m = row.get("metrics", {})
        lines.append(
            f"| {row['category']} | {row['label']} | {row['runs']} | {_fmt(m.get('sdf_rms', {}).get('median'))} | "
            f"{_fmt(m.get('volume_rms', {}).get('median'))} | {_fmt(m.get('sign_mismatch_rate', {}).get('median'), 4)} | "
            f"{_fmt(m.get('surface_max', {}).get('median'))} | {_fmt(m.get('normal_mean_deg', {}).get('median'), 2)} | "
            f"{_fmtint(m.get('primitives', {}).get('median'))} | {_fmtint(m.get('instructions', {}).get('median'))} | "
            f"{_fmtint(m.get('serialized_bytes', {}).get('median'))} | {_fmtint(m.get('fldd_bytes', {}).get('median'))} | "
            f"{_fmt(m.get('lod_weighted_error', {}).get('median'))} | {_fmt(m.get('topology_discrepancy', {}).get('median'), 3)} | "
            f"{_fmt(row.get('wall_time_sec', {}).get('median'), 3)} | {_fmtint(row.get('pareto_archive_size', {}).get('median'))} | "
            f"{_fmt(row.get('hypervolume', {}).get('median'), 3)} | {_fmtint(row.get('candidate_count', {}).get('median'))} |"
        )
    lines.append("")
    lines.append("### Main suite variability across seeds (sample standard deviation)")
    lines.append("")
    lines.append("| Experiment | SDF RMS std | Surface max std | Normal std | Serialized B std | Wall s std |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in main.get("aggregated", []):
        m = row.get("metrics", {})
        lines.append(
            f"| {row['label']} | {_fmt(m.get('sdf_rms', {}).get('std'))} | {_fmt(m.get('surface_max', {}).get('std'))} | "
            f"{_fmt(m.get('normal_mean_deg', {}).get('std'), 2)} | {_fmt(m.get('serialized_bytes', {}).get('std'), 1)} | "
            f"{_fmt(row.get('wall_time_sec', {}).get('std'), 3)} |"
        )
    lines.append("")
    lines.append("Hypervolume values are computed with a fixed reference box and history is monotone with archive improvement; because optional LOD/topology objectives can change objective dimensionality (e.g. 10D hybrid advanced vs 9D baseline), hypervolume magnitudes are not directly comparable across different objective dimensions. Coverage, archive size, transfer metrics and per-run objective vectors are reported alongside the full JSON.")
    lines.append("")
    lines.append("### Note on short-budget results")
    lines.append("")
    lines.append("The main suite deliberately uses a small deterministic budget (population/generation/sample limits) to compare algorithms under identical conditions. "
                 "Some variants do not outperform the NSGA-II baseline on every metric or seed at this budget; the table reports the measured outcomes without selecting favourable runs. "
                 "Differences are compared per metric, and the variability table quantifies seed sensitivity. Longer training runs are expected to change absolute values; the framework's "
                 "continuous optimizers, multi-fidelity stages, archives and active learning loops are all budget-controlled.")
    lines.append("")
    shapes = combined.get("synthetic_shapes")
    if shapes:
        lines.append("## 2. Controlled synthetic-shape suite (baseline vs hybrid advanced)")
        lines.append("")
        lines.append("| Experiment | Shape | Seed | SDF RMS | Volume RMS | Sign err | Surface max | Normal deg | Primitives | Instructions | Serialized B | LOD weighted | Topology | Wall s |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in shapes.get("records", []):
            if r.get("status") != "ok":
                continue
            m = r.get("metrics", {})
            lines.append(
                f"| {r['label']} | {r['shape']} | {r['seed']} | {_fmt(m.get('sdf_rms'))} | {_fmt(m.get('volume_rms'))} | "
                f"{_fmt(m.get('sign_mismatch_rate'), 4)} | {_fmt(m.get('surface_max'))} | "
                f"{_fmt(m.get('normal_mean_deg'), 2)} | {_fmtint(m.get('primitives'))} | {_fmtint(m.get('instructions'))} | "
                f"{_fmtint(m.get('serialized_bytes'))} | {_fmt(m.get('lod_weighted_error'))} | {_fmt(m.get('topology_discrepancy'), 3)} | "
                f"{_fmt(r.get('wall_time_sec'), 3)} |"
            )
        lines.append("")
        lines.append("### Synthetic shapes aggregated (median across seeds and shapes)")
        lines.append("")
        lines.append("| Experiment | Runs | SDF RMS | Volume RMS | Sign err | Surface max | Normal deg | Serialized B | LOD weighted | Topology | Wall s |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in shapes.get("aggregated", []):
            m = row.get("metrics", {})
            lines.append(
                f"| {row['label']} | {row['runs']} | {_fmt(m.get('sdf_rms', {}).get('median'))} | {_fmt(m.get('volume_rms', {}).get('median'))} | "
                f"{_fmt(m.get('sign_mismatch_rate', {}).get('median'), 4)} | {_fmt(m.get('surface_max', {}).get('median'))} | "
                f"{_fmt(m.get('normal_mean_deg', {}).get('median'), 2)} | {_fmtint(m.get('serialized_bytes', {}).get('median'))} | "
                f"{_fmt(m.get('lod_weighted_error', {}).get('median'))} | {_fmt(m.get('topology_discrepancy', {}).get('median'), 3)} | "
                f"{_fmt(row.get('wall_time_sec', {}).get('median'), 3)} |"
            )
        lines.append("")
    assets = combined.get("repository_assets")
    if assets:
        lines.append("## 3. Repository asset suite (rabbit.obj and assets/symmetric_blob.obj)")
        lines.append("")
        lines.append("| Experiment | Shape | Seed | SDF RMS | Volume RMS | Sign err | Surface max | Normal deg | Primitives | Instructions | Serialized B | LOD weighted | Topology | Wall s |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in assets.get("records", []):
            if r.get("status") != "ok":
                continue
            m = r.get("metrics", {})
            lines.append(
                f"| {r['label']} | {r['shape']} | {r['seed']} | {_fmt(m.get('sdf_rms'))} | {_fmt(m.get('volume_rms'))} | "
                f"{_fmt(m.get('sign_mismatch_rate'), 4)} | {_fmt(m.get('surface_max'))} | "
                f"{_fmt(m.get('normal_mean_deg'), 2)} | {_fmtint(m.get('primitives'))} | {_fmtint(m.get('instructions'))} | "
                f"{_fmtint(m.get('serialized_bytes'))} | {_fmt(m.get('lod_weighted_error'))} | {_fmt(m.get('topology_discrepancy'), 3)} | "
                f"{_fmt(r.get('wall_time_sec'), 3)} |"
            )
        lines.append("")
        lines.append("### Repository assets aggregated by experiment")
        lines.append("")
        lines.append("| Experiment | Runs | SDF RMS | Surface max | Normal deg | Serialized B | Wall s |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for row in assets.get("aggregated", []):
            m = row.get("metrics", {})
            lines.append(
                f"| {row['label']} | {row['runs']} | {_fmt(m.get('sdf_rms', {}).get('median'))} | {_fmt(m.get('surface_max', {}).get('median'))} | "
                f"{_fmt(m.get('normal_mean_deg', {}).get('median'), 2)} | {_fmtint(m.get('serialized_bytes', {}).get('median'))} | "
                f"{_fmt(row.get('wall_time_sec', {}).get('median'), 3)} |"
            )
        lines.append("")
    lines.append("## 4. Methodology and limitations")
    lines.append("")
    lines.append("- Evolution, parameter-optimizer, mutation, neural, evaluation/active-learning and diversity comparisons use the same base budget and seeds; each experiment changes only its documented flags.")
    lines.append("- Every exported artifact is FLDD type-14/NEVS checked for structural validity and, when available, imported through the existing C++/Vulkan `sdfc inspect-neural` command.")
    lines.append("- Metrics are computed on the quantized model matching export precision; serialized bytes are exact compiled FLDD + minimal NEVS/node-record sizes.")
    lines.append("- Wall-clock times are CPU trainer times on a shared machine; GPU ray-march timings are not claimed by this Python suite.")
    lines.append("- Volume RMS, interior/exterior RMS and sign/occupancy mismatch metrics are computed from exact-reference signed-distance samples. They verify solid interior/exterior fitting in addition to zero-level surface accuracy.")
    lines.append("- Topology diagnostics are voxelized empirical descriptors, not formal topological certifications; Lipschitz/gradient values are empirical sampled estimates.")
    lines.append("- Controlled synthetic shapes use exact triangle-BVH signed distance references and deterministic sampling; they are research proxies, not a replacement for diverse production meshes.")
    lines.append("")
    return "\n".join(lines) + "\n"


def render_figure(combined: dict, out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"skipping benchmark figure: {exc}")
        return
    main = combined.get("main_suite", {})
    agg = main.get("aggregated", [])
    shapes = combined.get("synthetic_shapes", {})
    assets = combined.get("repository_assets", {})
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 12.0))
    cat_colors = {
        "evolution": "#4c78a8", "parameter_optimizer": "#f58518",
        "mutation": "#54a24b", "neural": "#b279a2", "evaluation": "#e45756",
        "diversity": "#72b7b2",
    }
    # A: main suite SDF RMS
    ax = axes[0][0]
    rows = [r for r in agg if r.get("metrics", {}).get("sdf_rms", {}).get("median") is not None]
    rows_sorted = sorted(rows, key=lambda r: r["metrics"]["sdf_rms"]["median"])
    y = np.arange(len(rows_sorted))
    vals = [r["metrics"]["sdf_rms"]["median"] for r in rows_sorted]
    errs = [r["metrics"]["sdf_rms"].get("std") or 0.0 for r in rows_sorted]
    colors = [cat_colors.get(r["category"], "#888") for r in rows_sorted]
    ax.barh(y, vals, xerr=errs, color=colors, edgecolor="black", linewidth=0.35, capsize=2)
    ax.set_yticks(y); ax.set_yticklabels([r["label"] for r in rows_sorted], fontsize=7)
    ax.set_xlabel("SDF RMS (median across seeds, lower is better)")
    ax.set_title("Main comparative suite (torus): quantized SDF RMS")
    ax.grid(axis="x", alpha=0.25)
    # B: main suite surface max
    ax = axes[0][1]
    rows2 = [r for r in agg if r.get("metrics", {}).get("surface_max", {}).get("median") is not None]
    rows2 = sorted(rows2, key=lambda r: r["metrics"]["surface_max"]["median"])
    y2 = np.arange(len(rows2))
    vals2 = [r["metrics"]["surface_max"]["median"] for r in rows2]
    errs2 = [r["metrics"]["surface_max"].get("std") or 0.0 for r in rows2]
    ax.barh(y2, vals2, xerr=errs2, color=[cat_colors.get(r["category"], "#888") for r in rows2],
            edgecolor="black", linewidth=0.35, capsize=2)
    ax.set_yticks(y2); ax.set_yticklabels([r["label"] for r in rows2], fontsize=7)
    ax.set_xlabel("Surface max (median, lower is better)")
    ax.set_title("Main comparative suite (torus): surface maximum")
    ax.grid(axis="x", alpha=0.25)
    # C: synthetic shapes grouped bars.
    ax = axes[1][0]
    sagg = shapes.get("aggregated", [])
    if sagg:
        labels = [r["label"] for r in sagg]
        x = np.arange(len(labels))
        vals = [r["metrics"]["sdf_rms"]["median"] for r in sagg]
        errs = [r["metrics"]["sdf_rms"].get("std") or 0.0 for r in sagg]
        ax.bar(x, vals, yerr=errs, color=["#4c78a8", "#f58518"][:len(labels)], edgecolor="black", linewidth=0.4, capsize=3)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7, rotation=15)
        ax.set_ylabel("SDF RMS (median across synthetic shapes/seeds)")
        ax.set_title("Controlled synthetic shapes: baseline vs hybrid advanced")
        ax.grid(axis="y", alpha=0.25)
    # D: repository assets grouped bars.
    ax = axes[1][1]
    aagg = assets.get("aggregated", [])
    if aagg:
        labels = [r["label"] for r in aagg]
        x = np.arange(len(labels))
        vals = [r["metrics"]["sdf_rms"]["median"] for r in aagg]
        errs = [r["metrics"]["sdf_rms"].get("std") or 0.0 for r in aagg]
        ax.bar(x, vals, yerr=errs, color="#54a24b", edgecolor="black", linewidth=0.4, capsize=3)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7, rotation=20, ha="right")
        ax.set_ylabel("SDF RMS (median across rabbit/symmetric blob/seeds)")
        ax.set_title("Repository assets: selected configurations")
        ax.grid(axis="y", alpha=0.25)
    plt.tight_layout(pad=0.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    print("wrote", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--torus", default="/tmp/bench_torus_final/advanced_benchmark.json")
    ap.add_argument("--shapes", default="/tmp/bench_shapes_final/advanced_benchmark.json")
    ap.add_argument("--assets", default="/tmp/bench_assets_final/advanced_benchmark.json")
    ap.add_argument("--out-json", default=str(ROOT / "docs" / "neural_evolution_advanced_benchmark.json"))
    ap.add_argument("--out-md", default=str(ROOT / "docs" / "neural_evolution_advanced_benchmark.md"))
    ap.add_argument("--figure", default=str(ROOT / "docs" / "report" / "figures" / "advanced_benchmark_summary.png"))
    args = ap.parse_args()
    torus = _read(Path(args.torus))
    shapes = _read(Path(args.shapes))
    assets = _read(Path(args.assets))
    if torus is None:
        raise SystemExit(f"missing main benchmark JSON: {args.torus}")
    combined = {
        "generated": torus.get("generated", ""),
        "main_suite": torus,
        "synthetic_shapes": shapes,
        "repository_assets": assets,
        "runtime_verification_requested": bool((torus or {}).get("runtime_verification_requested", False)),
    }
    all_records = list(torus.get("records", [])) + list((shapes or {}).get("records", [])) + list((assets or {}).get("records", []))
    checked = [r for r in all_records if r.get("runtime_verification") is not None]
    combined["runtime_import_checked_count"] = len(checked)
    combined["runtime_import_ok_count"] = sum(1 for r in checked if (r.get("runtime_verification") or {}).get("import_ok"))
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, default=str)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(render_markdown(combined))
    render_figure(combined, Path(args.figure))
    print("wrote", args.out_json, args.out_md)


if __name__ == "__main__":
    main()
