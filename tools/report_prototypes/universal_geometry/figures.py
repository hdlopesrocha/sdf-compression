#!/usr/bin/env python3
"""Publication-quality figures generated only from Prompt 12 measured results."""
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
FAMILIES = ["sdf_baseline", "polynomial_implicit", "rational_implicit", "fourier_spectral",
            "compact_rbf", "local_hermite", "sparse_volumetric", "parametric_patches",
            "structural_program", "hybrid", "adaptive_region_selection"]
SHORT = {"sdf_baseline": "SDF base", "polynomial_implicit": "Polynomial", "rational_implicit": "Rational",
         "fourier_spectral": "Fourier", "compact_rbf": "RBF", "local_hermite": "Hermite",
         "sparse_volumetric": "Sparse octree", "parametric_patches": "Bezier patches",
         "structural_program": "Structural CSG", "hybrid": "Hybrid", "adaptive_region_selection": "Adaptive select"}
FCOL = {f: COLORS[i % len(COLORS)] for i, f in enumerate(FAMILIES)}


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
    ov = results["overall"]; ex = results["experiments"]; abl = results["ablations"]
    shapes = results["dataset"]["shape_names"]

    def save(fig, name: str, caption: str):
        path = fig_dir / name
        fig.savefig(path)
        plt.close(fig)
        figs.append({"name": name, "path": f"docs/report/figures/prototypes/{name}", "caption": caption})

    famrows = {r["family"]: r for r in ov["family_summary_rows"]}
    fam_order = [f for f in FAMILIES if f in famrows]

    # ------------------------------------------------------------------ 1 overview
    fig, axs = plt.subplots(2, 2, figsize=(12.2, 8.0))
    ax = axs[0, 0]
    for f in fam_order:
        r = famrows[f]
        x = _num(r.get("mean_zlib_bytes")); y = _num(r.get("mean_test_surface_rms"))
        if math.isfinite(x) and math.isfinite(y):
            ax.scatter(x, y, s=55, color=FCOL[f], label=SHORT[f], zorder=3)
            ax.annotate(SHORT[f], (x, y), xytext=(4, 4), textcoords="offset points", fontsize=6.2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axhline(_num(results["protocol"]["targets"]["surface_rms"]), color="#444", ls="--", lw=1, label="target RMS")
    ax.set_xlabel("mean complete zlib bytes"); ax.set_ylabel("mean test surface RMS")
    ax.set_title("Accuracy vs storage (family validation representative, 14 shapes)", fontsize=9)
    ax.legend(fontsize=5.7, loc="best", ncol=2)
    ax = axs[0, 1]
    xs = np.arange(len(fam_order))
    val = [famrows[f]["val_pass_count"] for f in fam_order]; tst = [famrows[f]["test_pass_count"] for f in fam_order]
    ax.bar(xs - 0.2, val, width=0.4, color="#4c78a8", label="validation target pass")
    ax.bar(xs + 0.2, tst, width=0.4, color="#f58518", label="test target pass")
    ax.set_xticks(xs); ax.set_xticklabels([SHORT[f] for f in fam_order], rotation=38, ha="right", fontsize=6.6)
    ax.set_ylabel(f"shapes passing target (of {len(shapes)})"); ax.set_ylim(0, len(shapes) + 1)
    ax.set_title("Validation/test target feasibility per family", fontsize=9); ax.legend(fontsize=6.5)
    ax = axs[1, 0]
    ys = [_num(famrows[f]["mean_cpu_us"]) for f in fam_order]
    ax.barh(range(len(fam_order)), ys, color=[FCOL[f] for f in fam_order])
    ax.set_yticks(range(len(fam_order))); ax.set_yticklabels([SHORT[f] for f in fam_order], fontsize=6.8)
    ax.invert_yaxis(); ax.set_xscale("log"); ax.set_xlabel("mean CPU eval µs/point (log scale)")
    ax.set_title("CPU surface/field query cost", fontsize=9)
    ax = axs[1, 1]
    for f in fam_order:
        r = famrows[f]
        x = _num(r.get("mean_test_normal_deg")); y = _num(r.get("mean_test_surface_rms"))
        if math.isfinite(x) and math.isfinite(y):
            ax.scatter(x, y, s=50, color=FCOL[f])
            ax.annotate(SHORT[f], (x, y), xytext=(3, 3), textcoords="offset points", fontsize=6.0)
    ax.set_yscale("log"); ax.set_xlabel("mean test normal error (degrees)")
    ax.set_ylabel("mean test surface RMS")
    ax.set_title("Normal fidelity vs zero-set deviation", fontsize=9)
    tie = f"{results.get('prompt11_artifact', '')}"
    fig.suptitle("Universal geometric representations — family overview (actual measured run)", fontsize=10.5)
    save(fig, "universal_geometry_family_overview.png",
         "Family overview: test RMS vs complete zlib bytes, validation/test target passes, CPU evaluation cost, and normal error (all 14 shapes).")

    # ------------------------------------------------------------------ 2 per-shape error heatmap
    fam_cols = fam_order
    mat = np.full((len(shapes), len(fam_cols)), np.nan)
    for i, sh in enumerate(shapes):
        for j, f in enumerate(fam_cols):
            pr = famrows[f]["per_shape"].get(sh)
            if pr:
                mat[i, j] = _num(pr.get("test_surface_rms"))
    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    im = ax.imshow(np.log10(np.maximum(mat, 1e-6)), aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(fam_cols))); ax.set_xticklabels([SHORT[f] for f in fam_cols], rotation=32, ha="right", fontsize=7)
    ax.set_yticks(range(len(shapes))); ax.set_yticklabels(shapes, fontsize=7)
    for i in range(len(shapes)):
        for j in range(len(fam_cols)):
            v = mat[i, j]
            if math.isfinite(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=5.9,
                        color="white" if v < 0.012 else "black")
            else:
                ax.text(j, i, "N/A", ha="center", va="center", fontsize=5.5, color="#bbb")
    ax.set_title("Test surface RMS per shape and representation family (log colour scale)", fontsize=9.5)
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.015).set_label("log10(test RMS)", fontsize=7)
    save(fig, "universal_geometry_per_shape_errors.png",
         "Test surface RMS matrix for all 14 shapes and 11 representation families; unsupported metrics are marked N/A.")

    # ------------------------------------------------------------------ 3 per-shape storage / winners
    smat = np.full((len(shapes), len(fam_cols)), np.nan)
    for i, sh in enumerate(shapes):
        for j, f in enumerate(fam_cols):
            pr = famrows[f]["per_shape"].get(sh)
            if pr:
                smat[i, j] = _num(pr.get("zlib_bytes"))
    fig = plt.figure(figsize=(12.6, 6.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.1, 1.0], wspace=0.35)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(np.log10(np.maximum(smat, 1.0)), aspect="auto", cmap="magma")
    ax.set_xticks(range(len(fam_cols))); ax.set_xticklabels([SHORT[f] for f in fam_cols], rotation=32, ha="right", fontsize=7)
    ax.set_yticks(range(len(shapes))); ax.set_yticklabels(shapes, fontsize=7)
    for i in range(len(shapes)):
        for j in range(len(fam_cols)):
            v = smat[i, j]
            if math.isfinite(v):
                ax.text(j, i, f"{int(round(v))}", ha="center", va="center", fontsize=5.5,
                        color="white" if v < 3000 else "black")
    ax.set_title("Complete serialized size (zlib bytes) per shape × family", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.015).set_label("log10(zlib bytes)", fontsize=7)
    ax2 = fig.add_subplot(gs[0, 1])
    wc = Counter(ov["winner_counts"])
    names = [f for f in FAMILIES if wc.get(f, 0) > 0]
    ax2.barh(range(len(names)), [wc[n] for n in names], color=[FCOL[n] for n in names])
    ax2.set_yticks(range(len(names))); ax2.set_yticklabels([SHORT[n] for n in names], fontsize=7)
    ax2.invert_yaxis(); ax2.set_xlabel("shapes where validation-feasible min-byte winner", fontsize=7.5)
    ax2.set_title("Selection winners by family", fontsize=9)
    for i, n in enumerate(names):
        ax2.text(wc[n] + 0.05, i, str(wc[n]), va="center", fontsize=7)
    ax2.set_xlim(0, max(wc.values()) + 1.6)
    save(fig, "universal_geometry_per_shape_storage.png",
         "Complete zlib byte matrix per shape × family and the per-shape validation-feasible minimum-byte winner counts.")

    # ------------------------------------------------------------------ 4 GPU eval/march
    gpu = abl.get("gpu_representative_rows", [])
    gpu_shapes = []
    for g in gpu:
        if g["shape"] not in gpu_shapes:
            gpu_shapes.append(g["shape"])
    fig = plt.figure(figsize=(12.6, 7.2))
    gs = fig.add_gridspec(2, 1, hspace=0.42)
    ax = fig.add_subplot(gs[0, 0])
    fams = [f for f in FAMILIES if any(g["family"] == f for g in gpu)]
    x = np.arange(len(fams)); width = 0.8 / max(len(gpu_shapes), 1)
    for si, sh in enumerate(gpu_shapes):
        vals = []
        for f in fams:
            gg = next((g for g in gpu if g["shape"] == sh and g["family"] == f), None)
            vals.append(_num(gg.get("eval_ns_per_point")) if gg else float("nan"))
        ax.bar(x + (si - (len(gpu_shapes) - 1) / 2) * width, vals, width=width, label=sh,
               color=COLORS[si], alpha=0.88)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([SHORT[f] for f in fams], rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("GPU evaluation ns/point")
    ax.set_title("Actual Vulkan evaluation cost per representation family and representative shape", fontsize=9.5)
    ax.legend(fontsize=7, ncol=3)
    ax = fig.add_subplot(gs[1, 0])
    for si, sh in enumerate(gpu_shapes):
        vals = []
        for f in fams:
            gg = next((g for g in gpu if g["shape"] == sh and g["family"] == f), None)
            vals.append(_num(gg.get("march_gpu_ms_median")) if gg else float("nan"))
        ax.bar(x + (si - (len(gpu_shapes) - 1) / 2) * width, vals, width=width, label=sh,
               color=COLORS[si], alpha=0.88)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([SHORT[f] for f in fams], rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("GPU render frame ms (log)")
    ax.set_title("Actual fixed-camera render kernel cost: field ray-march; patches use tessellated ray-triangle intersection; adaptive composite bars omitted where no single fused dispatch", fontsize=8.5)
    save(fig, "universal_geometry_gpu_eval.png",
         "Actual Vulkan compute evaluation and fixed-camera rendering timings per family on representative shapes; patch rendering is ray-triangle, not SDF marching.")

    # ------------------------------------------------------------------ 5 GPU resources
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 4.2))
    for f in fams:
        gs_rows = [g for g in gpu if g["family"] == f]
        vg = [g.get("radv_eval_vgprs") for g in gs_rows if g.get("radv_eval_vgprs") is not None]
        sg = [g.get("radv_eval_sgprs") for g in gs_rows if g.get("radv_eval_sgprs") is not None]
        ins = [g.get("spv_instructions") for g in gs_rows if g.get("spv_instructions") is not None]
        if vg:
            axs[0].bar(SHORT[f], float(np.mean(vg)), color=FCOL[f])
            axs[1].bar(SHORT[f], float(np.mean(sg)), color=FCOL[f])
        if ins:
            axs[2].bar(SHORT[f], float(np.mean(ins)), color=FCOL[f])
    axs[0].set_title("RADV VGPRs (eval shader, mean)", fontsize=8.5)
    axs[1].set_title("RADV SGPRs (eval shader, mean)", fontsize=8.5)
    axs[2].set_title("SPIR-V instructions (eval shader, mean)", fontsize=8.5)
    for a in axs:
        a.tick_params(axis="x", rotation=38, labelsize=6.2)
        a.set_ylabel("count" if a is not axs[2] else "SPIR-V instructions", fontsize=7)
    save(fig, "universal_geometry_gpu_resources.png",
         "Actual RADV shader resource statistics (VGPR/SGPR) and compiled SPIR-V instruction counts for representative GPU kernels.")

    # ------------------------------------------------------------------ 6 patch seams
    e3 = ex["parametric_patch_representations"]["rows"]
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for r in e3:
        sm = r.get("seam_metrics") or {}
        x = _num(sm.get("seam_gap_rms")); y = _num(r.get("surface_rms")); c = _num(sm.get("seam_normal_deg_mean"))
        if math.isfinite(x) and math.isfinite(y):
            sc = axs[0].scatter(x, y, s=42, c=c, cmap="plasma", vmin=0, vmax=90, edgecolor="k", linewidth=0.3)
            axs[0].annotate(r["shape"][:12], (x, y), xytext=(3, 3), textcoords="offset points", fontsize=5.8)
    axs[0].set_xlabel("seam gap RMS"); axs[0].set_ylabel("test surface RMS")
    axs[0].set_title("Bezier patches: seam gap vs surface error", fontsize=9)
    plt.colorbar(sc, ax=axs[0], fraction=0.04, pad=0.02).set_label("seam normal mean°", fontsize=7)
    xs = np.arange(len(e3))
    gaps = [_num((r.get("seam_metrics") or {}).get("seam_gap_rms")) for r in e3]
    nrm = [_num((r.get("seam_metrics") or {}).get("seam_normal_deg_mean")) for r in e3]
    ax = axs[1]
    ax.bar(xs, gaps, color="#4c78a8", label="seam gap RMS")
    ax.set_xticks(xs); ax.set_xticklabels([r["shape"][:13] for r in e3], rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("seam gap RMS", color="#4c78a8")
    ax2 = ax.twinx(); ax2.plot(xs, nrm, "o-", color="#e45756", ms=3.5, label="seam normal mean°")
    ax2.set_ylabel("seam normal mean°", color="#e45756"); ax2.grid(False)
    ax.set_title("Patch seam discontinuity per shape (not watertight)", fontsize=9)
    save(fig, "universal_geometry_patch_seams.png",
         "Measured Bezier patch seam gaps and normal discontinuities vs surface error; seams are not constrained watertight or G1.")

    # ------------------------------------------------------------------ 7 adaptive selection
    e9 = ex["adaptive_representation_selection"]["rows"]
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.8))
    xs = np.arange(len(e9))
    sel_b = [_num(r.get("zlib_bytes")) for r in e9]
    uni_b = [_num((r.get("best_uniform_single_family") or {}).get("test_bytes")) for r in e9]
    axs[0].bar(xs - 0.2, sel_b, width=0.4, color="#54a24b", label="adaptive selected")
    axs[0].bar(xs + 0.2, uni_b, width=0.4, color="#bab0ac", label="best uniform family")
    axs[0].set_xticks(xs); axs[0].set_xticklabels([r["shape"][:13] for r in e9], rotation=45, ha="right", fontsize=6)
    axs[0].set_yscale("log"); axs[0].set_ylabel("zlib bytes (log)")
    axs[0].set_title("Adaptive vs best uniform single-family representation", fontsize=9); axs[0].legend(fontsize=6.5)
    for i, r in enumerate(e9):
        rp = r.get("region_planner") or {}
        counts = rp.get("selection_counts") or {}
        parts = [f"{k[0]}:{v}" for k, v in counts.items()]
        axs[0].text(i, max(sel_b[i], uni_b[i]) * 1.15 if math.isfinite(sel_b[i]) and math.isfinite(uni_b[i]) else 1, ",".join(parts), ha="center", fontsize=4.8, rotation=90)
    ax = axs[1]
    br = [_num((r.get("boundary") or {}).get("boundary_surface_rms")) for r in e9]
    bp = [(r.get("boundary") or {}).get("boundary_points", 0) for r in e9]
    ax.scatter(np.arange(len(e9)), br, s=35, color="#4c78a8")
    ax.set_xticks(xs); ax.set_xticklabels([r["shape"][:13] for r in e9], rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("boundary test RMS", color="#4c78a8")
    ax2 = ax.twinx(); ax2.bar(xs, bp, alpha=0.25, color="#f58518", width=0.5)
    ax2.set_ylabel("boundary point count", color="#f58518"); ax2.grid(False)
    ax.set_title("Residual error on points nearest two different regions", fontsize=9)
    save(fig, "universal_geometry_adaptive_selection.png",
         "Validation-constrained adaptive region selection: selected zlib bytes vs best uniform family, per-shape region candidate choices, and measured boundary residuals.")

    # ------------------------------------------------------------------ 8 conversion audit
    conv = results["conversion"]
    mesh = conv["mesh_sdf_roundtrip"]
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.4))
    names = list(mesh.keys())
    xs = np.arange(len(names))
    dif = [_num(mesh[n].get("distance_vs_field_abs_diff_mean")) for n in names]
    axs[0].bar(xs, dif, color=["#54a24b" if (mesh[n].get("mesh") or {}).get("watertight") else "#e45756" for n in names])
    axs[0].set_xticks(xs); axs[0].set_xticklabels(names, rotation=38, ha="right", fontsize=6.5)
    axs[0].set_ylabel("mean |closest mesh distance - |field||")
    axs[0].set_title("Implicit ↔ mesh round-trip audit (green = watertight extracted mesh)", fontsize=8.8)
    for i, n in enumerate(names):
        m = mesh[n].get("mesh") or {}
        axs[0].text(i, dif[i], f"{m.get('triangles','')} tri", ha="center", va="bottom", fontsize=5.5, rotation=90)
    ax = axs[1]
    fe = conv.get("fitted_model_mesh_export", [])
    for fam in FAMILIES:
        vals = [(v["shape"], _num(v.get("vertices_reference_abs_field_rms")))
                for v in fe if v.get("family") == fam and not v.get("error")]
        vals = [(s, y) for s, y in vals if math.isfinite(y)]
        if vals:
            ax.scatter([s for s, _ in vals], [y for _, y in vals], color=FCOL[fam], label=SHORT[fam], s=38)
    ax.set_yscale("log"); ax.tick_params(axis="x", rotation=25, labelsize=6.5)
    ax.set_ylabel("exported mesh vertex |reference field| RMS")
    ax.set_title("Fitted-model zero-set export deviation (marching tetrahedra)", fontsize=8.8)
    ax.legend(fontsize=5.5, ncol=2)
    save(fig, "universal_geometry_conversion_audit.png",
         "Conversion audits: implicit-field-to-mesh and mesh-distance-vs-field deviations, plus zero-set mesh export errors for fitted family models.")

    # ------------------------------------------------------------------ 9 LOD curves
    lod = ex["representation_specific_lod"]
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.2))
    for f in FAMILIES:
        s = lod["summary"].get(f)
        if not s:
            continue
        xs = [_num(l.get("mean_zlib_bytes")) for l in s["level_summary"]]
        ys = [_num(l.get("mean_test_rms")) for l in s["level_summary"]]
        if any(math.isfinite(v) for v in xs):
            axs[0].plot(xs, ys, "o-", color=FCOL[f], label=SHORT[f], ms=4, lw=1.4)
    axs[0].set_xscale("log"); axs[0].set_yscale("log")
    axs[0].set_xlabel("mean zlib bytes"); axs[0].set_ylabel("mean test surface RMS")
    axs[0].set_title("Representation-specific LOD trajectories", fontsize=9)
    axs[0].legend(fontsize=5.8, ncol=2)
    # transition rates + topology changes
    fl = list(lod["summary"].keys())
    xx = np.arange(len(fl))
    imp = [_num(lod["summary"][f].get("error_improvement_rate")) for f in fl]
    sto = [_num(lod["summary"][f].get("storage_increase_rate")) for f in fl]
    axs[1].bar(xx - 0.2, imp, width=0.4, color="#4c78a8", label="transition RMS improves")
    axs[1].bar(xx + 0.2, sto, width=0.4, color="#f58518", label="transition storage increases")
    axs[1].set_xticks(xx); axs[1].set_xticklabels([SHORT[f] for f in fl], rotation=38, ha="right", fontsize=6.2)
    axs[1].set_ylim(0, 1.05); axs[1].set_ylabel("fraction of measured transitions")
    axs[1].set_title("LOD transition monotonicity (measured, not assumed)", fontsize=9); axs[1].legend(fontsize=6)
    save(fig, "universal_geometry_lod_curves.png",
         "Representation-specific LOD error–storage trajectories and measured transition monotonicity rates across all families.")

    # ------------------------------------------------------------------ 10 LOD transitions topology/silhouette
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.4))
    topo_chg = [_num(lod["summary"][f].get("topology_change_count")) for f in fl]
    topo_tot = [_num(lod["summary"][f].get("topology_checked_transitions")) for f in fl]
    sil = [_num(lod["summary"][f].get("mean_silhouette_iou_prev")) for f in fl]
    axs[0].bar(xx - 0.2, topo_chg, color="#e45756", label="topology changed transitions")
    axs[0].bar(xx + 0.2, topo_tot, color="#bab0ac", label="topology checked transitions")
    axs[0].set_xticks(xx); axs[0].set_xticklabels([SHORT[f] for f in fl], rotation=38, ha="right", fontsize=6.2)
    axs[0].set_ylabel("transition count"); axs[0].set_title("Measured topology transitions across LOD levels", fontsize=9)
    axs[0].legend(fontsize=6)
    ax = axs[1]
    valid_sil = [(f, SHORT[f], sil[i]) for i, f in enumerate(fl) if math.isfinite(sil[i])]
    if valid_sil:
        ax.bar([v[1] for v in valid_sil], [v[2] for v in valid_sil],
               color=[FCOL[v[0]] for v in valid_sil])
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=25, labelsize=6.5)
    ax.set_ylabel("mean silhouette IoU between adjacent LOD GPU masks")
    ax.set_title("Actual GPU silhouette agreement across LOD levels", fontsize=9)
    save(fig, "universal_geometry_lod_transitions.png",
         "Measured LOD topology changes and actual GPU silhouette IoU between adjacent representation-specific LOD levels.")

    # ------------------------------------------------------------------ 11 joint pareto
    e11 = ex["joint_representation_and_compression"]
    rows11 = e11["rows"]
    sn = list(rows11.keys())
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.8))
    xs = np.arange(len(sn))
    sel_b = [_num(rows11[s]["selected"]["val"]["zlib_bytes"]) for s in sn]
    base_b = [_num(rows11[s]["best_base_fp32"]["test"]["zlib_bytes"]) for s in sn]
    axs[0].bar(xs - 0.2, base_b, width=0.4, color="#bab0ac", label="best FP32 base config")
    axs[0].bar(xs + 0.2, sel_b, width=0.4, color="#54a24b", label="joint selected")
    axs[0].set_yscale("log"); axs[0].set_xticks(xs)
    axs[0].set_xticklabels(sn, rotation=45, ha="right", fontsize=6)
    axs[0].set_ylabel("zlib bytes (log)"); axs[0].set_title("Joint selection vs best FP32 base per shape", fontsize=9)
    axs[0].legend(fontsize=6.5)
    for i, s in enumerate(sn):
        axs[0].text(i, max(sel_b[i], base_b[i]) * 1.15, rows11[s]["selected_key"][:14], ha="center", fontsize=4.8, rotation=90)
    ax = axs[1]
    qrows = e11["quantization_ablation"]["rows"]
    fams_q = []
    for r in qrows:
        if "error" in r:
            continue
        fams_q.append(r["family"])
    for f in FAMILIES:
        pts = [(_num(r["bytes_reduction_fraction"]) * 100, _num(r["quant_val_rms"]) - _num(r["base_val_rms"]))
               for r in qrows if r.get("family") == f and "error" not in r]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], color=FCOL[f], label=SHORT[f], s=34, alpha=0.85)
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xlabel("zlib byte reduction from fp16/int16 quantization (%)")
    ax.set_ylabel("change in validation surface RMS")
    ax.set_title("Measured quantization trade-off (all family representatives)", fontsize=9)
    ax.legend(fontsize=5.5, ncol=2)
    save(fig, "universal_geometry_joint_pareto.png",
         "Joint representation/compression optimization: selected bytes vs best FP32 base and measured quantization byte/validation-error trade-offs.")

    # ------------------------------------------------------------------ 12 shared dictionary
    d = e11["shared_dictionary"]
    dvars = d.get("variants", [])
    if dvars:
        fig, axs = plt.subplots(1, 2, figsize=(12.2, 4.2))
        # aggregate by base tag
        for bi, base_tag in enumerate(("patch16_c3", "patch8_c3")):
            vs = [v for v in dvars if v["base_tag"] == base_tag]
            xs = np.arange(len(vs))
            axs[bi].bar(xs - 0.2, [_num(v["fp32_zlib_bytes"]) for v in vs], width=0.4, color="#4c78a8", label="FP32 patches")
            axs[bi].bar(xs + 0.2, [_num(v["dict_shared_zlib_bytes"]) for v in vs], width=0.4, color="#54a24b", label="dictionary shared payload")
            axs[bi].set_xticks(xs); axs[bi].set_xticklabels([v["shape"][:12] for v in vs], rotation=45, ha="right", fontsize=6)
            axs[bi].set_ylabel("zlib bytes"); axs[bi].set_title(f"{base_tag}: shared dictionary encoding", fontsize=9)
            axs[bi].legend(fontsize=6.5)
            # annotate RMS change as text line at top? scatter on twin axis too cluttered; add control error text
            for i, v in enumerate(vs):
                axs[bi].text(i, max(_num(v["fp32_zlib_bytes"]), _num(v["dict_shared_zlib_bytes"])) * 1.06,
                             f"Δrms {_num(v['dict_rms']) - _num(v['fp32_rms']):+.4f}", ha="center", fontsize=4.6, rotation=90)
        save(fig, "universal_geometry_shared_dictionary.png",
             "Shared patch template dictionary encoding: per-shape FP32 patch bytes vs dictionary payload bytes and measured reconstruction RMS change.")

    # ------------------------------------------------------------------ 13 ablation sweeps
    sweep = abl.get("config_sweep_all_tags", [])
    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for r in sweep:
        by_fam.setdefault(r["family"], []).append(r)
    panels = [("polynomial_implicit", "Polynomial degree"), ("rational_implicit", "Rational (p,q)"),
              ("fourier_spectral", "Fourier max frequency"), ("compact_rbf", "Compact RBF centers"),
              ("local_hermite", "Local Hermite depth/degree"), ("sparse_volumetric", "Sparse octree depth"),
              ("parametric_patches", "Bezier patch config"), ("structural_program", "Structural primitives")]
    fig, axs = plt.subplots(2, 4, figsize=(15.0, 7.2))
    for ax, (fam, title) in zip(axs.ravel(), panels):
        rs = by_fam.get(fam, [])
        xs = [_num(r["zlib_bytes_mean"]) for r in rs]
        ys = [_num(r["test_surface_rms_mean"]) for r in rs]
        for r, x, y in zip(rs, xs, ys):
            if math.isfinite(x) and math.isfinite(y):
                ax.scatter(x, y, color=FCOL.get(fam, "#4c78a8"), s=42)
                ax.annotate(r["tag"], (x, y), xytext=(3, 3), textcoords="offset points", fontsize=5.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(title, fontsize=8.6)
        ax.set_xlabel("mean zlib bytes", fontsize=7); ax.set_ylabel("mean test RMS", fontsize=7)
        ax.tick_params(labelsize=6.2)
    save(fig, "universal_geometry_ablation_sweeps.png",
         "Configuration ablations across polynomial, rational, Fourier, compact RBF, local Hermite, sparse octree, patch and structural families (mean over 14 shapes).")

    # ------------------------------------------------------------------ 14 synthesis SDF vs alternatives
    w = ov["per_shape_winners"]
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.8))
    for sh in shapes:
        ww = w[sh]; sdf = ww["sdf_baseline"]
        alt = ww.get("best_non_sdf_test_rms")
        if alt:
            axs[0].scatter(_num(sdf["test_surface_rms"]), _num(alt["test_surface_rms"]), s=42, color="#4c78a8")
            axs[0].annotate(sh[:11], (_num(sdf["test_surface_rms"]), _num(alt["test_surface_rms"])), xytext=(3, 3), textcoords="offset points", fontsize=5.8)
    lo, hi = 1e-6, 0.15
    axs[0].plot([lo, hi], [lo, hi], "k--", lw=0.8); axs[0].set_xscale("log"); axs[0].set_yscale("log")
    axs[0].set_xlabel("SDF baseline test RMS"); axs[0].set_ylabel("best non-SDF test RMS")
    axs[0].set_title("Best alternative vs SDF test surface error (below line = alternative better)", fontsize=8.6)
    for sh in shapes:
        ww = w[sh]; sdf = ww["sdf_baseline"]; alt = ww.get("best_non_sdf_validation_feasible")
        if alt:
            axs[1].scatter(_num(sdf["val_zlib_bytes"]), _num(alt["val_zlib_bytes"]), s=42, color="#54a24b")
            axs[1].annotate(sh[:11], (_num(sdf["val_zlib_bytes"]), _num(alt["val_zlib_bytes"])), xytext=(3, 3), textcoords="offset points", fontsize=5.8)
    axs[1].plot([30, 30000], [30, 30000], "k--", lw=0.8)
    axs[1].set_xscale("log"); axs[1].set_yscale("log")
    axs[1].set_xlabel("SDF baseline validation zlib bytes"); axs[1].set_ylabel("best non-SDF validation-feasible zlib bytes")
    axs[1].set_title("Validation-feasible storage: below line = alternative smaller", fontsize=8.6)
    save(fig, "universal_geometry_synthesis.png",
         "Direct SDF-vs-best-alternative synthesis on the same shapes: test surface RMS comparison and validation-feasible complete serialized bytes.")

    # ------------------------------------------------------------------ 15 CPU vs GPU
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.4))
    for f in fams:
        xs, ys = [], []
        for g in gpu:
            if g["family"] != f:
                continue
            sh = g["shape"]
            pr = famrows[f]["per_shape"].get(sh)
            cpu_us = _num(pr.get("cpu_eval_us_per_point")) if pr else float("nan")
            gns = _num(g.get("eval_ns_per_point"))
            if math.isfinite(cpu_us) and math.isfinite(gns) and gns > 0:
                xs.append(cpu_us * 1000.0); ys.append(gns)
        if xs:
            axs[0].scatter(xs, ys, color=FCOL[f], label=SHORT[f], s=42)
    axs[0].set_xscale("log"); axs[0].set_yscale("log")
    axs[0].set_xlabel("CPU ns/point (representative shape)"); axs[0].set_ylabel("actual GPU ns/point")
    axs[0].set_title("CPU vs actual GPU evaluation cost (lower = faster)", fontsize=9)
    axs[0].legend(fontsize=5.4, ncol=2)
    # speedup per family mean
    speed = []
    for f in fams:
        vals = []
        for g in gpu:
            if g["family"] != f:
                continue
            pr = famrows[f]["per_shape"].get(g["shape"])
            cpu_us = _num(pr.get("cpu_eval_us_per_point")) if pr else float("nan")
            gns = _num(g.get("eval_ns_per_point"))
            if math.isfinite(cpu_us) and math.isfinite(gns) and gns > 0:
                vals.append(cpu_us * 1000.0 / gns)
        speed.append((f, float(np.mean(vals)) if vals else float("nan")))
    axs[1].bar([SHORT[f] for f, _ in speed], [_num(s) for _, s in speed], color=[FCOL[f] for f, _ in speed])
    axs[1].set_yscale("log"); axs[1].set_ylabel("mean CPU/GPU cost ratio (log)")
    axs[1].tick_params(axis="x", rotation=38, labelsize=6.2)
    axs[1].set_title("GPU speed-up vs CPU per family (representative shapes)", fontsize=9)
    save(fig, "universal_geometry_cpu_vs_gpu.png",
         "CPU vs actual Vulkan GPU evaluation cost and speed-up ratio per representation family on representative shapes.")

    return figs
