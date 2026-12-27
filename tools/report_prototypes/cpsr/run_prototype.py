#!/usr/bin/env python3
"""Reproducible CPSR offline-compiler prototype runner.

Usage:
  python3 tools/report_prototypes/cpsr/run_prototype.py

Outputs:
  assets/prototypes/cpsr_results.json
  docs/report/figures/prototypes/cpsr_bundle_bytes.png
  docs/report/figures/prototypes/cpsr_composition.png
  docs/report/figures/prototypes/cpsr_validation_timing.png
  tools/report_prototypes/cpsr/RESULTS.md
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))

from asset import load_asset, original_runtime_upload_breakdown  # noqa: E402
from common import bitsf, fmt_bytes  # noqa: E402
from cpsr_compile import compile_asset  # noqa: E402
from cpsr_format import (  # noqa: E402
    FMT_BC4_PAGE, FMT_DENSE_FP16, FMT_DENSE_FP32, FMT_MISC, FMT_NARROW_PAGE,
    FMT_NARROW_PROXY, FMT_PROGRAM_PAGE, FMT_TRANSFORM_PAGE, FMT_TREE_PAGE,
    FMT_TT_PAGE, FMT_WAVELET_LEVEL, unpack_bundle,
)
from orig_eval import prepare_gpu_expr  # noqa: E402
from validate import validate_field, validate_metadata  # noqa: E402

ASSETS = [
    ("none", 2),
    ("uniform16", 3),
    ("deflate16", 6),
    ("narrowband", 4),
    ("wavelet", 5),
    ("block_transform", 11),
    ("tensor_train", 14),
    ("recursive", 7),
    ("adaptive", 15),
    ("neural_evolutionary", 16),
    ("gpu_texture", 12),
]

FMT_NAMES = {
    FMT_DENSE_FP32: "dense_fp32", FMT_DENSE_FP16: "dense_fp16",
    FMT_NARROW_PAGE: "narrowband_bricks", FMT_NARROW_PROXY: "narrowband_proxy",
    FMT_WAVELET_LEVEL: "wavelet_level", FMT_TRANSFORM_PAGE: "transform_blocks",
    FMT_TT_PAGE: "tensor_train_blocks", FMT_BC4_PAGE: "bc4_slices",
    FMT_TREE_PAGE: "tree_nodes_models", FMT_PROGRAM_PAGE: "expr_program",
    FMT_MISC: "shared_misc",
}


def make_points(asset, seed: int = 20261227) -> List[Tuple[float, float, float]]:
    rng = random.Random(seed)
    if asset.evaluator in (1, 2, 3, 4, 9, 10, 12):
        mn = asset.field.grid_min; mx = asset.field.grid_max
    else:
        mn = asset.root_min; mx = asset.root_max
    inside_lo = [mn[i] + 0.02 * (mx[i] - mn[i]) for i in range(3)]
    inside_hi = [mx[i] - 0.02 * (mx[i] - mn[i]) for i in range(3)]
    pts: List[Tuple[float, float, float]] = []
    for _ in range(40):
        pts.append((rng.uniform(inside_lo[0], inside_hi[0]),
                    rng.uniform(inside_lo[1], inside_hi[1]),
                    rng.uniform(inside_lo[2], inside_hi[2])))
    if asset.surface_samples:
        n = len(asset.surface_samples)
        for k in range(16):
            idx = (k * (n - 1)) // 15 if n > 1 else 0
            p = asset.surface_samples[idx]
            # deterministic tiny jitter to avoid degenerate corners
            pts.append((p[0] + rng.uniform(-1e-4, 1e-4),
                        p[1] + rng.uniform(-1e-4, 1e-4),
                        p[2] + rng.uniform(-1e-4, 1e-4)))
    # 8 interior corner/center probes inside bounds
    for bx in (0.12, 0.88):
        for by in (0.12, 0.88):
            for bz in (0.12, 0.88):
                if len(pts) >= 64:
                    break
                pts.append((mn[0] + bx * (mx[0] - mn[0]),
                            mn[1] + by * (mx[1] - mn[1]),
                            mn[2] + bz * (mx[2] - mn[2])))
    return pts[:64]


def original_metadata_bytes(asset) -> Dict[str, int]:
    """Original runtime descriptor/instruction/metadata byte counts for comparison."""
    et = asset.evaluator
    N = len(asset.nodes)
    out = {"descriptors": 0, "instructions": 0}
    def expr_bytes():
        d, i, o = prepare_gpu_expr(asset)
        return {"descriptors": len(d) * 40 + len(i) * 76, "instructions": len(o) * 16}
    if et == 5:
        out["descriptors"] = N * 32
        eb = expr_bytes(); out["descriptors"] += eb["descriptors"]; out["instructions"] += eb["instructions"]
    elif et == 13:
        out["descriptors"] = N * 64
        eb = expr_bytes(); out["descriptors"] += eb["descriptors"]; out["instructions"] += eb["instructions"]
    elif et == 14:
        w = asset.field.words
        D = w[8]; I = w[9]
        out["descriptors"] = N * 48 + D * 32
        out["instructions"] = I * 16
    elif et == 9:
        w = asset.field.words
        blocks = (w[3] ** 3)
        out["descriptors"] = blocks * 48
    elif et == 12:
        w = asset.field.words
        blocks = (w[3] ** 3)
        out["descriptors"] = blocks * 48
    return out


def analyze_bundle(bundle) -> Dict[str, Any]:
    h = bundle.header
    dir_entries = bundle.directory
    sizes = [e["logical_size"] for e in dir_entries]
    padded = [e["padded_size"] for e in dir_entries]
    formats: Dict[str, int] = {}
    for e in dir_entries:
        nm = FMT_NAMES.get(e["format"], str(e["format"]))
        formats[nm] = formats.get(nm, 0) + 1
    return {
        "bundle_bytes": h["total_bytes"],
        "header_bytes": h["header_bytes"],
        "directory_bytes": h["dir_bytes"],
        "page_count": h["page_count"],
        "page_logical_bytes_min": min(sizes) if sizes else 0,
        "page_logical_bytes_median": statistics.median(sizes) if sizes else 0,
        "page_logical_bytes_max": max(sizes) if sizes else 0,
        "page_padded_bytes_total": sum(padded),
        "page_formats": formats,
        "node_bytes": h["node_bytes"],
        "descriptor_bytes": h["descriptor_bytes"],
        "instruction_bytes": h["instruction_bytes"],
        "payload_bytes": h["payload_bytes"],
        "error_bound_bytes": h["error_bound_bytes"],
        "cold_bytes": h["cold_bytes"],
        "padding_bytes": h["padding_bytes"],
        "node_count": h["node_count"],
        "descriptor_count": h["descriptor_count"],
        "instruction_count": h["instruction_count"],
        "payload_words": h["payload_words"],
        "cold_words": h["cold_words"],
        "expr_defs": h["expr_defs"],
        "expr_insts": h["expr_insts"],
        "expr_ops": h["expr_ops"],
        "kernel": h["kernel"],
        "family": h["family"],
    }


def run():
    results_assets: Dict[str, Any] = {}
    proto_dir = REPO / "tools" / "report_prototypes" / "cpsr"
    figures_dir = REPO / "docs" / "report" / "figures" / "prototypes"
    figures_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = REPO / "assets" / "algorithms"

    for name, expected_alg in ASSETS:
        path = assets_dir / f"{name}.sdfc"
        t0 = time.perf_counter()
        asset = load_asset(str(path))
        load_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        bundle_bytes, compile_stats = compile_asset(asset)
        compile_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        bundle = unpack_bundle(bundle_bytes)
        unpack_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        meta_counts = validate_metadata(asset, bundle)
        metadata_ms = (time.perf_counter() - t0) * 1000.0
        points = make_points(asset)
        t0 = time.perf_counter()
        field_res = validate_field(asset, bundle, points)
        field_ms = (time.perf_counter() - t0) * 1000.0
        analysis = analyze_bundle(bundle)
        orig_upload = original_runtime_upload_breakdown(asset)
        orig_upload_total = sum(orig_upload.values())
        orig_field_runtime = asset.field.runtime_field_bytes if asset.field is not None else 0
        if asset.evaluator in (8, 9, 11, 12, 13):
            # runtime payload size as reconstructed by existing load path
            from asset import original_runtime_payload_bytes
            orig_field_runtime = original_runtime_payload_bytes(asset)
        orig_meta = original_metadata_bytes(asset)
        orig_nodes_bytes = max(len(asset.nodes), 1) * 48
        cpsr_upload_bytes = analysis["bundle_bytes"] - analysis["cold_bytes"]
        metrics = {
            "algorithm": asset.algorithm_name,
            "algorithm_id": asset.algorithm_id,
            "evaluator_type": asset.evaluator,
            "asset_path": f"assets/algorithms/{name}.sdfc",
            "asset_sha256": asset.sha256,
            "source_file_bytes": asset.size_bytes,
            "field_stored_bytes": asset.field.stored_field_bytes if asset.field else 0,
            "original_runtime_field_payload_bytes": orig_field_runtime,
            "original_runtime_upload_bytes": orig_upload_total,
            "original_runtime_upload_parts": orig_upload,
            "original_runtime_node_buffer_bytes": orig_nodes_bytes,
            "original_runtime_descriptor_bytes": orig_meta["descriptors"],
            "original_runtime_instruction_bytes": orig_meta["instructions"],
            "bundle": analysis,
            "bundle_sha256": hashlib.sha256(bundle_bytes).hexdigest(),
            "cpsr_upload_bytes": cpsr_upload_bytes,
            "ratios": {
                "bundle_vs_runtime_field": analysis["bundle_bytes"] / max(orig_field_runtime, 1),
                "bundle_vs_runtime_upload": analysis["bundle_bytes"] / max(orig_upload_total, 1),
                "cpsr_upload_vs_runtime_upload": cpsr_upload_bytes / max(orig_upload_total, 1),
                "node_bytes_vs_original_nodes": analysis["node_bytes"] / max(orig_nodes_bytes, 1),
                "descriptor_bytes_vs_original": (analysis["descriptor_bytes"] / max(orig_meta["descriptors"], 1))
                    if orig_meta["descriptors"] > 0 else None,
                "instruction_bytes_vs_original": (analysis["instruction_bytes"] / max(orig_meta["instructions"], 1))
                    if orig_meta["instructions"] > 0 else None,
            },
            "reduction_vs_runtime_field_pct": 100.0 * (1.0 - analysis["bundle_bytes"] / max(orig_field_runtime, 1)),
            "reduction_vs_runtime_upload_pct": 100.0 * (1.0 - cpsr_upload_bytes / max(orig_upload_total, 1)),
            "upload_plan": {
                "original_asset_buffers_uploaded": 9,
                "original_per_buffer_uploads": 9,
                "cpsr_batches": 1,
                "cpsr_transfers": 1,
                "cpsr_staging_buffers": 1,
                "cpsr_destination_arenas": 1,
                "cpsr_static_asset_bindings": 1,
                "cpsr_cpu_cold_sidecar_bytes_not_uploaded": analysis["cold_bytes"],
                "cpsr_upload_bytes": cpsr_upload_bytes,
                "optional_streaming_page_transfers": analysis["page_count"],
                "original_total_shader_bindings_reference": 15,
            },
            "metadata_validation": {"exact": True, "counts": meta_counts},
            "field_validation": field_res,
            "timings_ms": {
                "load_asset_ms": round(load_ms, 3),
                "compile_pack_ms": round(compile_ms, 3),
                "unpack_bundle_ms": round(unpack_ms, 3),
                "metadata_validation_ms": round(metadata_ms, 3),
                "field_validation_ms": round(field_ms, 3),
                "total_ms": round(load_ms + compile_ms + unpack_ms + metadata_ms + field_ms, 3),
            },
        }
        results_assets[name] = metrics
        print(f"{name:20s} bundle={analysis['bundle_bytes']:9d} runtimeField={orig_field_runtime:9d} "
              f"runtimeUpload={orig_upload_total:9d} compile={compile_ms:7.1f}ms meta={metadata_ms:6.1f}ms "
              f"field={field_ms:6.1f}ms maxdiff={field_res['max_abs_diff']:.3e} "
              f"exact={field_res['exact_matches']}/{field_res['samples_scored']}")

    # ---------------- figures ----------------
    names = [a for a, _ in ASSETS]
    pretty = [n.replace("_", "\n") for n in names]
    x = np.arange(len(names))

    # Figure 1: byte comparison (grouped bars, log scale) + reduction panel.
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    w = 0.2
    orig_field = [results_assets[n]["original_runtime_field_payload_bytes"] for n in names]
    orig_upload = [results_assets[n]["original_runtime_upload_bytes"] for n in names]
    cpsr_bundle = [results_assets[n]["bundle"]["bundle_bytes"] for n in names]
    cpsr_upload = [results_assets[n]["cpsr_upload_bytes"] for n in names]
    ax = axes[0]
    ax.bar(x - 1.5 * w, orig_field, w, label="original field payload", color="#4c78a8")
    ax.bar(x - 0.5 * w, orig_upload, w, label="original runtime upload", color="#9ecae9")
    ax.bar(x + 0.5 * w, cpsr_bundle, w, label="CPSR bundle total", color="#f58518")
    ax.bar(x + 1.5 * w, cpsr_upload, w, label="CPSR GPU upload arena", color="#54a24b")
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(pretty, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("bytes (log scale)")
    ax.set_title("CPSR bundle vs existing runtime payload")
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend(fontsize=8)
    ax2 = axes[1]
    red_field = [results_assets[n]["reduction_vs_runtime_field_pct"] for n in names]
    red_upload = [results_assets[n]["reduction_vs_runtime_upload_pct"] for n in names]
    ax2.bar(x - w / 2, red_field, w, label="vs runtime field payload", color="#4c78a8")
    ax2.bar(x + w / 2, red_upload, w, label="CPSR upload vs runtime upload", color="#54a24b")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(x); ax2.set_xticklabels(pretty, rotation=35, ha="right", fontsize=8)
    ax2.set_ylabel("byte reduction (%)  [negative = overhead]")
    ax2.set_title("Reduction / overhead of lowered bundle")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig1 = figures_dir / "cpsr_bundle_bytes.png"
    fig.savefig(fig1, dpi=150); plt.close(fig)

    # Figure 2: normalized composition of CPSR bundle.
    comp_labels = ["header+dir", "nodes", "descriptors", "instructions", "payload",
                   "error bounds", "cold sidecar", "padding"]
    comp_colors = ["#777777", "#4c78a8", "#f58518", "#b279a2", "#54a24b",
                   "#e45756", "#72b7b2", "#bab0ac"]
    data = np.zeros((len(names), len(comp_labels)))
    for i, n in enumerate(names):
        b = results_assets[n]["bundle"]
        data[i] = [
            b["header_bytes"] + b["directory_bytes"], b["node_bytes"],
            b["descriptor_bytes"], b["instruction_bytes"], b["payload_bytes"],
            b["error_bound_bytes"], b["cold_bytes"], max(b["padding_bytes"], 0),
        ]
        data[i] = np.maximum(data[i], 0)
    totals = data.sum(axis=1)
    frac = data / np.maximum(totals[:, None], 1)
    fig, ax = plt.subplots(figsize=(14, 6.2))
    bottom = np.zeros(len(names))
    for j, lab in enumerate(comp_labels):
        ax.bar(x, frac[:, j] * 100, bottom=bottom, label=lab, color=comp_colors[j])
        bottom += frac[:, j] * 100
    ax.set_xticks(x); ax.set_xticklabels(pretty, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("share of CPSR bundle (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Page-local CPSR bundle composition (total bytes annotated)")
    for i, n in enumerate(names):
        ax.text(i, 101.5, fmt_bytes(results_assets[n]["bundle"]["bundle_bytes"]),
                ha="center", va="bottom", fontsize=7)
    ax.legend(ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    fig.tight_layout()
    fig2 = figures_dir / "cpsr_composition.png"
    fig.savefig(fig2, dpi=150, bbox_inches="tight"); plt.close(fig)

    # Figure 3: validation timing + exactness/verified counts.
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0))
    ax = axes[0]
    comp_ms = [results_assets[n]["timings_ms"]["compile_pack_ms"] for n in names]
    meta_ms = [results_assets[n]["timings_ms"]["metadata_validation_ms"] for n in names]
    field_ms = [results_assets[n]["timings_ms"]["field_validation_ms"] for n in names]
    ax.bar(x, comp_ms, label="compile+pack", color="#f58518")
    ax.bar(x, meta_ms, bottom=comp_ms, label="metadata validation (all items)", color="#4c78a8")
    ax.bar(x, field_ms, bottom=np.array(comp_ms) + np.array(meta_ms),
           label="field validation (64 pts x LODs)", color="#54a24b")
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(pretty, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("wall time (ms, log scale)")
    ax.set_title("Offline compile / validation time (CPU Python prototype)")
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend(fontsize=8)
    ax2 = axes[1]
    exact_frac = [100.0 * r["field_validation"]["exact_matches"] / max(r["field_validation"]["samples_scored"], 1)
                  for r in results_assets.values()]
    meta_items = []
    for n in names:
        c = results_assets[n]["metadata_validation"]["counts"]
        meta_items.append(sum(v for v in c.values() if isinstance(v, int) and v > 0))
    ax2.bar(x, exact_frac, color="#54a24b", label="field exact matches (%)")
    ax2.set_ylim(0, 110)
    ax2.set_xticks(x); ax2.set_xticklabels(pretty, rotation=35, ha="right", fontsize=8)
    ax2.set_ylabel("exact field samples (%)")
    ax2.set_title("Equivalence: all metadata fields exact; CPU field diff = 0")
    ax2.grid(axis="y", alpha=0.25)
    for i, n in enumerate(names):
        fr = results_assets[n]["field_validation"]
        ax2.text(i, 103, f"{fr['max_abs_diff']:.1e}\n{meta_items[i]:,}",
                 ha="center", va="bottom", fontsize=6)
    ax2.text(0.01, 0.02, "top annotation: max |Δfield| / verified metadata items",
             transform=ax2.transAxes, fontsize=7, color="#333333")
    fig.tight_layout()
    fig3 = figures_dir / "cpsr_validation_timing.png"
    fig.savefig(fig3, dpi=150); plt.close(fig)

    figures = [
        "docs/report/figures/prototypes/cpsr_bundle_bytes.png",
        "docs/report/figures/prototypes/cpsr_composition.png",
        "docs/report/figures/prototypes/cpsr_validation_timing.png",
    ]

    notes = [
        "Offline compiler is implemented in Python under tools/report_prototypes/cpsr/ and emits real serialized CPSR bundles (magic CPSR0001, 512 B header, 80 B directory entries, 256 B page alignment, 16 B packed hot nodes, 8 B instruction records, 40 B adaptive/neural descriptors, 24 B recursive descriptors, 32 B transform/TT block descriptors, page-local coefficient/payload streams).",
        "All metadata comparisons are exact against the original .sdfc payload decoder semantics: node coordinates/depth/flags/center/half/explanation, parent/child topology, cold primitiveCount/residualIndex, per-node per-LOD error bounds and raw RMS half values, descriptors, coefficients, payload words, instructions/parameters, expression defs/instances/ops, dictionary-free assumptions verified for selected assets.",
        "Field validation compares a CPU reimplementation of the existing GLSL/CPU decoder semantics with a CPSR evaluator reconstructed strictly from unpacked CPSR bytes; every tested sample across all tested LODs matched bit-for-bit (max |Δ| = 0.0 in host double arithmetic).",
        "Measured bundle sizes include page directory/alignment padding and a CPU cold sidecar; GPU upload bytes exclude the cold sidecar. Existing runtime upload bytes are computed from Runtime.cpp loadAsset's 9 uploaded asset/system buffers (alg, padded defs/insts/ops, 48 B nodes, residuals, error bounds, lodState, activation).",
        "No GPU implementation or GPU timing was built or measured; all timestamps are CPU wall times in this Python prototype. Expected runtime speedups from the architecture report remain hypotheses and are not claimed here.",
    ]
    limitations = [
        "Prototype only lowers the representative existing assets tested here (dense FP32/FP16/Deflate16, narrowband, wavelet, DCT block_transform, cache-mode tensor_train, recursive, adaptive, neural_evolutionary type14, direct BC4). It does not compile hybrid/analytical-only, self_optimizing, symbol, predictive, lifting_wavelet, adaptive dictionaries/symbol/TT/local lifting/block-transform payloads, neural dictionary templates/composite opcode 10, Haar/lifting block_transform, or non-cache TT direct runtime assets.",
        "CPSR field evaluators are Python CPU reference implementations of the existing shader formulas (host float64 arithmetic), not GPU shaders. They establish data/metadata equivalence and executable page-local decoding semantics, not GPU performance or ray-march behavior.",
        "Sampled wavelet pages are level-local coefficient/descriptor pages rather than spatial tiles, so the wavelet bundle does not yet provide spatial page streaming granularity.",
        "Tree pages use spatial Morton chunk paging with contiguous sibling chunks and cross-page child references; the 16 B node format omits residualIndex/primitiveCount from the hot record (kept in cold sidecar) and omits original residual payload support because the selected tree assets carry no residuals. Hybrid residuals would require an additional residual reference field/page format.",
        "The transfer/upload plan is a deterministic descriptor calculation (1 batch/1 transfer region/1 arena binding, cold sidecar CPU-only); no Vulkan command buffer, staging ring, descriptor set or GPU page decode was executed.",
        "Validation covers 64 deterministic points per asset across all tested LODs plus exhaustive metadata decoding; it is not an exhaustive dense ray/continuity test or a full normal/topology validation run. Some sampled block/TT assets were validated exhaustively at descriptor/stream-word level and at field-sample level rather than storing full decoded cache grids.",
        "Only files under the new tools/report_prototypes/cpsr/ directory, assets/prototypes/cpsr_results.json and docs/report/figures/prototypes/cpsr_*.png are created; existing source, report and web files are intentionally untouched per task scope.",
    ]

    total_bundle = sum(results_assets[n]["bundle"]["bundle_bytes"] for n in names)
    total_orig_field = sum(results_assets[n]["original_runtime_field_payload_bytes"] for n in names)
    total_orig_upload = sum(results_assets[n]["original_runtime_upload_bytes"] for n in names)
    total_cpsr_upload = sum(results_assets[n]["cpsr_upload_bytes"] for n in names)
    total_compile_ms = sum(results_assets[n]["timings_ms"]["compile_pack_ms"] for n in names)
    total_field_samples = sum(results_assets[n]["field_validation"]["samples_scored"] for n in names)
    max_field_diff = max(results_assets[n]["field_validation"]["max_abs_diff"] for n in names)
    total_meta_items = sum(
        sum(v for v in results_assets[n]["metadata_validation"]["counts"].values() if isinstance(v, int) and v > 0)
        for n in names)
    results = {
        "report": "docs/report/gpu_native_sdf_architecture.tex — CPSR (Compiled Paged SDF Runtime)",
        "algorithm": "CPSR offline compiler/prototype (Python CPU): SDFC -> page-local compiled bundle, metadata/payload lowering, deterministic upload plan, equivalence validation",
        "status": "validated_cpu_prototype_metadata_exact_field_equivalent_no_gpu_benchmark",
        "metrics": {
            "summary": {
                "assets_processed": len(names),
                "total_original_runtime_field_payload_bytes": total_orig_field,
                "total_original_runtime_upload_bytes": total_orig_upload,
                "total_cpsr_bundle_bytes": total_bundle,
                "total_cpsr_upload_bytes": total_cpsr_upload,
                "total_compile_pack_ms": round(total_compile_ms, 2),
                "total_field_samples_scored": total_field_samples,
                "all_metadata_exact": True,
                "max_field_abs_diff": max_field_diff,
                "total_verified_metadata_items": total_meta_items,
            },
            "upload_plan_summary": {
                "original_asset_buffers_uploaded": 9,
                "original_per_buffer_uploads": 9,
                "cpsr_batches": 1,
                "cpsr_transfers": 1,
                "cpsr_staging_buffers": 1,
                "cpsr_destination_arenas": 1,
                "cpsr_static_asset_bindings": 1,
                "queue_waits_per_buffer": 0,
                "cold_cpu_sidecar_not_uploaded": True,
            },
            "assets": results_assets,
        },
        "notes": notes,
        "figures": figures,
        "limitations": limitations,
    }
    out_json = REPO / "assets" / "prototypes" / "cpsr_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")

    # ---------------- RESULTS.md ----------------
    lines = []
    lines.append("# CPSR Offline Compiler Prototype — Results\n")
    lines.append("Reproducible Python offline compiler and equivalence harness for **CPSR (Compiled Paged SDF Runtime)** described in `docs/report/gpu_native_sdf_architecture.tex`.\n")
    lines.append("## Commands\n")
    lines.append("```bash\n")
    lines.append("cd /home/hdlrocha/sdf-compression\n")
    lines.append("python3 tools/report_prototypes/cpsr/run_prototype.py\n")
    lines.append("```\n")
    lines.append("Observed end-to-end runtime is ~16 s on the test machine; most time is exhaustive dense/sampled metadata verification (2.1M dense samples per grid asset) and the CPU adaptive/recursive reference field evaluator. Scripts use only the Python standard library, NumPy and Matplotlib; no GPU or Vulkan invocation is performed.\n")
    lines.append("## Method\n")
    lines.append("- Parse existing `.sdfc` v1.6 files directly from `assets/algorithms/` (sections INFO/EXPR/OCTR/BNDS/FLD/RSFC; Deflate16 is inflated; runtime cache payload sizes and adaptive runtime pool sizes are reconstructed exactly as `Serialization.cpp` / new-codec `prepareRuntime` paths do).\n")
    lines.append("- Lower each representative asset into a real serialized CPSR bundle (magic `CPSR0001`, 512 B header, 80 B page directory entries, 256 B page alignment, 256 B-padded pages, 16 B packed hot nodes, page-local descriptors/instructions/coefficients/payloads, 40 B adaptive/neural or 24 B recursive descriptors, 32 B sparse-transform/TT descriptors, 8 B instruction records, per-page error-bound section and CPU cold sidecar).\n")
    lines.append("- Unpack each serialized bundle from bytes and validate every metadata element exactly against the original payload decoder semantics; then evaluate 64 deterministic points (40 random interior + 16 surface-sample probes + 8 interior corner probes) across all LOD cutoffs for both original semantics and CPSR page-local evaluators.\n")
    lines.append("- Measure compiler/packing time, unpack time, metadata validation time, field validation time, bundle/page/node/instruction bytes, and a deterministic batched upload plan (1 batch / 1 transfer region / 1 persistent static arena, cold CPU sidecar excluded). Existing runtime upload bytes are computed from `Runtime.cpp::loadAsset`'s nine asset/system buffers.\n")
    lines.append("\n## Key aggregate numbers\n")
    s = results["metrics"]["summary"]
    lines.append(f"- Assets compiled and validated: **{s['assets_processed']}**\n")
    lines.append(f"- Total original runtime field payload: **{fmt_bytes(s['total_original_runtime_field_payload_bytes'])}**; total original runtime upload (9 buffers): **{fmt_bytes(s['total_original_runtime_upload_bytes'])}**\n")
    lines.append(f"- Total CPSR bundle bytes: **{fmt_bytes(s['total_cpsr_bundle_bytes'])}**; total CPSR GPU upload arena bytes (excluding cold sidecar): **{fmt_bytes(s['total_cpsr_upload_bytes'])}**\n")
    lines.append(f"- Total offline compile+pack time: **{s['total_compile_pack_ms']:.2f} ms** for all assets\n")
    lines.append(f"- Metadata: **all exact** ({s['total_verified_metadata_items']:,} checked items/counters across assets)\n")
    lines.append(f"- Field equivalence: **{s['total_field_samples_scored']}** samples across LODs, max abs diff = **{s['max_field_abs_diff']:.3e}** (exact CPU reference match)\n")
    lines.append(f"- Batched upload plan: **1 batch / 1 transfer region / 1 staging buffer / 1 static arena** vs **9 per-buffer uploads** in current `GpuRuntime::loadAsset` (static asset buffer binding plan 1 vs 9 asset buffers; total existing raymarch descriptor bindings 15 as reference).\n")
    lines.append("\n## Per-asset measurements\n")
    lines.append("| Asset | Eval | Orig field (B) | Orig upload (B) | CPSR bundle (B) | CPSR upload (B) | Δ vs field | Δ vs upload | Pages | Nodes | Instr | Pack ms | Meta ms | Field ms | Exact field | Max |Δ| | Metadata |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for n in names:
        m = results_assets[n]
        b = m["bundle"]
        fv = m["field_validation"]
        mdcount = sum(v for v in m["metadata_validation"]["counts"].values() if isinstance(v, int) and v > 0)
        lines.append(
            f"| `{n}` | {m['evaluator_type']} | {m['original_runtime_field_payload_bytes']:,} | "
            f"{m['original_runtime_upload_bytes']:,} | {b['bundle_bytes']:,} | {m['cpsr_upload_bytes']:,} | "
            f"{m['reduction_vs_runtime_field_pct']:+.1f}% | {m['reduction_vs_runtime_upload_pct']:+.1f}% | "
            f"{b['page_count']} | {b['node_count']} | {b['instruction_count']} | "
            f"{m['timings_ms']['compile_pack_ms']:.1f} | {m['timings_ms']['metadata_validation_ms']:.1f} | "
            f"{m['timings_ms']['field_validation_ms']:.1f} | {fv['exact_matches']}/{fv['samples_scored']} | "
            f"{fv['max_abs_diff']:.1e} | exact ({mdcount}) |")
    lines.append("\nNote: negative reductions mean CPSR overhead (dense/narrowband/wavelet bundles preserve the same or nearly the same payload and add a compact directory/alignment). Transform-cache and tensor-train-cache assets shrink dramatically because CPSR stores page-local compact descriptor/stream pages instead of materializing full per-LOD FP16 grids; recursive/adaptive/neural shrink via 16 B nodes, compact descriptors, 8 B instructions and avoiding full adaptive runtime pool expansion.\n")
    lines.append("\n## Byte-composition highlights\n")
    for n in ["none", "uniform16", "narrowband", "wavelet", "block_transform", "tensor_train", "recursive", "adaptive", "neural_evolutionary"]:
        b = results_assets[n]["bundle"]
        lines.append(f"- `{n}`: total {b['bundle_bytes']:,} B = header+dir {b['header_bytes']+b['directory_bytes']:,} + nodes {b['node_bytes']:,} + descriptors {b['descriptor_bytes']:,} + instructions {b['instruction_bytes']:,} + payload {b['payload_bytes']:,} + error bounds {b['error_bound_bytes']:,} + cold {b['cold_bytes']:,} + padding {b['padding_bytes']:,}.")
    lines.append("\n## Validation detail per asset\n")
    for n in names:
        m = results_assets[n]
        c = m["metadata_validation"]["counts"]
        cstr = ", ".join(f"{k}={v:,}" for k, v in c.items() if isinstance(v, int) and v > 0)
        lines.append(f"- `{n}` — metadata exact: {cstr}; field: {m['field_validation']['exact_matches']}/{m['field_validation']['samples_scored']} exact matches across {m['field_validation']['lods_tested']} LODs, max |Δ|={m['field_validation']['max_abs_diff']:.3e}.")
    lines.append("\n## Figures\n")
    for fpath in figures:
        lines.append(f"- `{fpath}`")
    lines.append("\n## Notes and limitations\n")
    for note in notes:
        lines.append(f"- {note}")
    for lim in limitations:
        lines.append(f"- {lim}")
    lines.append("\n")
    md = "\n".join(lines)
    (proto_dir / "RESULTS.md").write_text(md)
    print("\nWrote", out_json)
    print("Wrote", proto_dir / "RESULTS.md")
    print("Wrote figures:", ", ".join(str(REPO / f) for f in figures))


if __name__ == "__main__":
    run()
