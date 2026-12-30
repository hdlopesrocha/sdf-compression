#!/usr/bin/env python3
"""Reproducible multi-resolution SDF intelligence experiment.

Runs the audit-related prototype experiment on the common 14-shape dataset
(10 analytic/reference shapes, 3 procedural aircraft complexity levels and the
Stanford bunny), the high-frequency residual basis benchmark, cross-scale
representation comparison A--M, controlled ablations, progressive LOD and
interpolation validation, scale-space analysis, Pareto sweeps, certification
coverage and production-context comparison.  Writes raw JSON, RESULTS.md and
seven figures.
"""
from __future__ import annotations

import copy
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import field_primitives as fp
import aircraft_generator as ag
import geometry_analysis as ga
import scale_space as ss
import multiscale_basis as mb
import residual_decomposition as rd
import multiresolution_optimizer as mo
import multiresolution_validation as mv
import anisotropic_cells as ac

ART = ROOT / "assets" / "prototypes"
FIG = ROOT / "docs" / "report" / "figures" / "prototypes"
OUT_JSON = ART / "multiresolution_results.json"
OUT_MD = HERE / "RESULTS.md"
BIN = ROOT / "build" / "sdfc"
SEED = 20261230
BUDGET = mo.DEFAULT_BUDGET
PARETO_BUDGETS = (512, 1024, 2048)
PARETO_SHAPES = ("aircraft_high", "aircraft_medium", "rabbit")
HFB_SHAPES = ("aircraft_high", "aircraft_medium", "curved_ripple", "rabbit")
METHOD_NAMES = [
    "A_single_analytical", "B_single_quadratic", "C_parent_predicted",
    "D_wavelet_hierarchy", "E_symbol_dictionary", "F_tensor_train",
    "G_xdf_multilevel", "H_structural_plus_residuals", "I_spatial_poly_hierarchy",
    "J_multires_hermite", "K_spectral_multires", "L_anisotropic_multires",
    "M_complete_adaptive",
]
METHOD_DESCRIPTIONS = {
    "A_single_analytical": "Single-scale analytical SDF: PCA-initialised oriented ellipsoid fitted to field samples.",
    "B_single_quadratic": "Single-scale global quadratic polynomial approximation in normalised domain coordinates.",
    "C_parent_predicted": "Existing-style recursive parent-predicted octree: value-only parent prediction plus quadratic residuals (FP16).",
    "D_wavelet_hierarchy": "Sparse 3-D Haar wavelet hierarchy baseline on an 8^3 grid (top-K coefficients under budget).",
    "E_symbol_dictionary": "Shared local 3^3 patch symbol dictionary over a 4^3 block partition.",
    "F_tensor_train": "Global tensor-train (TT-SVD) field on an 8^3 sampled lattice with rank selected under budget.",
    "G_xdf_multilevel": "XDF-style multi-level prediction: full parent value/gradient/curvature transport, adaptive quantization and sparse term masks, Morton-page accounting.",
    "H_structural_plus_residuals": "Discovered structural ellipsoid component base plus local octree quadratic residuals.",
    "I_spatial_poly_hierarchy": "Spatial multi-resolution octree hierarchy storing independent full local quadratic polynomials per leaf.",
    "J_multires_hermite": "Adaptive octree with local cubic Hermite fits using value+gradient rows per cell.",
    "K_spectral_multires": "Adaptive octree with sparse local Chebyshev (total degree <=3) coefficients.",
    "L_anisotropic_multires": "Anisotropic kd-tree subdivision with principal-direction refinement and local full quadratic cells.",
    "M_complete_adaptive": "Complete adaptive cross-scale representation: deterministic bounded portfolio selection over anisotropic/octree partitions, structural-base inheritance, adaptive linear/quadratic/Hermite/Chebyshev bases, sparse term masks, adaptive int8/int16/FP16 quantization, certification-aware precision allocation, shared residual dictionary and progressive LOD layers.",
}


def to_builtin(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): to_builtin(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [to_builtin(v) for v in o]
    if isinstance(o, np.ndarray):
        return [to_builtin(v) for v in o.tolist()]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return o


def json_dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(to_builtin(obj), indent=2, allow_nan=False) + "\n")


def _summary_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"median": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0}
    v = np.asarray(values, dtype=np.float64)
    return {"median": float(np.median(v)), "mean": float(np.mean(v)),
            "min": float(np.min(v)), "max": float(np.max(v))}


def _aggregate_metrics(per_shape: Dict[str, Dict[str, Any]], keys: List[str]) -> Dict[str, Any]:
    agg = {}
    for k in keys:
        vals = [d[k] for d in per_shape.values() if isinstance(d, dict) and k in d and d[k] is not None]
        if vals and all(isinstance(x, (int, float, bool, np.floating, np.integer)) for x in vals):
            agg[k] = _summary_stats([float(x) for x in vals])
    return agg


def _mesh_components(verts: np.ndarray, faces: np.ndarray) -> int:
    parent = list(range(len(verts)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    for f in faces:
        union(int(f[0]), int(f[1])); union(int(f[1]), int(f[2]))
    return len({find(i) for i in range(len(verts))})


def production_context() -> Dict[str, Any]:
    comp = json.loads((ROOT / "assets" / "algorithms" / "comparison.json").read_text())
    names = ["analytical", "recursive", "self_optimizing", "symbol", "wavelet", "block_transform",
             "lifting_wavelet", "tensor_train", "adaptive", "neural_evolutionary", "xdf"]
    out = {"source": "assets/algorithms/comparison.json (single same-experiment rabbit benchmark)",
           "note": "Production context is reported separately; it is not merged into the multi-resolution prototype experiment.",
           "algorithms": {}}
    for a in comp["algorithms"]:
        if a["name"] in names:
            out["algorithms"][a["name"]] = {
                k: a.get(k) for k in ["coreBytes", "fileBytes", "storedFieldBytes", "runtimeFieldBytes",
                                      "surfaceRms", "surfaceMax", "sdfRms", "normalMeanDeg", "iou",
                                      "compressSec", "finestRayMs", "autoRayMs", "glassMs",
                                      "evaluatorType", "lods", "xdfPages", "xdfCells",
                                      "xdfCoeffCount", "xdfHotPayloadBytes", "xdfColdMetadataBytes",
                                      "boundCertified", "transitionSafe"]
            }
    return out


def build_all_methods(shape, data, base_info, budget: int = BUDGET,
                      include_m_complete: bool = True) -> Dict[str, Dict[str, Any]]:
    res = {}
    res["A_single_analytical"] = mo.fit_method_A(shape, data)
    res["B_single_quadratic"] = mo.fit_method_B(shape, data, budget=budget)
    res["D_wavelet_hierarchy"] = mo.fit_method_wavelet(shape, data, budget=budget)
    res["E_symbol_dictionary"] = mo.fit_method_symbol(shape, data, budget=budget)
    res["F_tensor_train"] = mo.fit_method_TT(shape, data, budget=budget)
    cfgs = mo.method_configs()
    for name in ["C_parent_predicted", "G_xdf_multilevel", "H_structural_plus_residuals",
                 "I_spatial_poly_hierarchy", "J_multires_hermite", "K_spectral_multires",
                 "L_anisotropic_multires"]:
        cfg = copy.deepcopy(cfgs[name])
        cfg.budget_bytes = budget
        prims = None; binfo = None
        if name == "H_structural_plus_residuals" and base_info and base_info.get("primitives"):
            prims = base_info["primitives"]; binfo = base_info
        res[name] = mo.fit_method_tree(shape, data, name, cfg, base_primitives=prims, base_info=binfo)
    if include_m_complete:
        mres = mo.fit_complete_portfolio(shape, data, base_info, budget=budget)
        mres["build_stats"]["build_sec"] = float(mres.get("portfolio_selection_sec", 0.0))
        res["M_complete_adaptive"] = mres
    return res


def evaluate_main(shape, data, base_info, budget=BUDGET) -> Dict[str, Any]:
    built = build_all_methods(shape, data, base_info, budget=budget)
    per_method = {}
    for name in METHOD_NAMES:
        if name not in built:
            continue
        r = built[name]
        metrics = mv.evaluate_model(r["model"], data, shape,
                                    bytes_override=r["bytes"], label=name,
                                    include_topology=True, timing_repeats=2)
        metrics["build_sec"] = float(r.get("build_stats", {}).get("build_sec", 0.0))
        metrics["build_stats"] = r.get("build_stats", {})
        if name == "M_complete_adaptive":
            metrics["selected_candidate"] = r.get("selected_candidate")
            metrics["used_structural_base"] = bool(r.get("used_base", False))
            metrics["portfolio_candidates"] = r.get("portfolio_candidates", [])
            metrics["selected_config"] = r.get("selected_config", {})
            metrics["structural_base_summary"] = r.get("structural_base", {})
        if isinstance(r.get("model"), ac.TreeModel):
            metrics["morton_pages"] = int(r["model"].page_count)
            metrics["certified_quant_leaves"] = int(r["build_stats"].get("certified_leaves", 0))
            metrics["total_leaves"] = int(r["build_stats"].get("leaf_count_cert_denominator", 0))
            metrics["unresolved_quant_leaves"] = int(r["build_stats"].get("unresolved_quant_leaves", 0))
            metrics["unresolved_reference_approximation_leaves"] = int(r["build_stats"].get("leaf_count_cert_denominator", 0))
            metrics["quantization_certified_fraction"] = float(
                metrics["certified_quant_leaves"] / max(metrics["total_leaves"], 1))
        else:
            metrics["morton_pages"] = 0
        per_method[name] = metrics
    return {"built": built, "metrics": per_method}


def ablation_main(shape, data, base_info, complete_metrics, complete_result, lod_result) -> Dict[str, Any]:
    out = {}
    # 1 global base only: method A result (already measured) metrics copy
    out["1_global_base_only"] = copy.deepcopy(complete_metrics["_A_metrics"])
    # discover base always for ablation 2/3
    use_base = bool(complete_result.get("used_base", False))
    fam = mo.fit_ablation_family(shape, data, base_info, use_base=use_base, budget=BUDGET)
    # structural base only always available
    bp = mo.BasePrimitiveModel(base_info["primitives"], mo.HEADER_SMALL + len(ac.pack_base_primitives(base_info["primitives"])))
    out["2_base_plus_medium"] = mv.evaluate_model(bp, data, shape, bytes_override=bp.bytes,
                                                   label="2_base_plus_medium", include_topology=True, timing_repeats=1)
    for k, r in fam.items():
        if k == "2_base_plus_medium":
            continue
        m = mv.evaluate_model(r["model"], data, shape, bytes_override=r["bytes"], label=k,
                              include_topology=True, timing_repeats=1)
        m["build_sec"] = float(r.get("build_stats", {}).get("build_sec", 0.0))
        m["build_stats"] = r.get("build_stats", {})
        if isinstance(r.get("model"), ac.TreeModel):
            m["certified_quant_leaves"] = int(r["build_stats"].get("certified_leaves", 0))
            m["total_leaves"] = int(r["build_stats"].get("leaf_count_cert_denominator", 0))
            m["quantization_certified_fraction"] = float(
                m["certified_quant_leaves"] / max(m["total_leaves"], 1))
        out[k] = m
    # 8 progressive activation: use complete M progressive LOD summary as the ablation entry
    m8 = copy.deepcopy(complete_metrics["_M_metrics"])
    if lod_result is not None:
        states = lod_result["states"]
        m8["progressive_states"] = len(states)
        m8["progressive_first_state_bytes"] = int(states[0]["bytes"])
        m8["progressive_first_state_field_rmse"] = float(states[0]["field_rmse"])
        m8["progressive_final_state_bytes"] = int(states[-1]["bytes"])
        m8["progressive_final_state_field_rmse"] = float(states[-1]["field_rmse"])
        m8["progressive_all_interpolations_finite"] = bool(lod_result["all_interpolations_finite"])
        m8["progressive_error_monotone"] = bool(lod_result["error_monotone_non_increasing"])
    out["8_progressive_scale_activation"] = m8
    out["10_complete_adaptive"] = copy.deepcopy(complete_metrics["_M_metrics"])
    return out


def pareto_point(r: Dict[str, Any], data, shape, include_stats=False) -> Dict[str, Any]:
    m = mv.evaluate_model(r["model"], data, shape, bytes_override=r["bytes"], label=r.get("name", ""),
                          include_topology=False, timing_repeats=1, include_stats=include_stats)
    return {k: m[k] for k in ["field_rmse", "field_max", "surface_rmse", "surface_max",
                              "normal_mean_deg", "field_sign_mismatch_rate", "bytes_total",
                              "coefficients", "nonzero_coefficients", "eval_cpu_us_per_point"]}


def run_pareto(shape, data, base_info, main_methods: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for budget in PARETO_BUDGETS:
        if budget == BUDGET:
            out[str(budget)] = {}
            for name, m in main_methods.items():
                out[str(budget)][name] = {k: m[k] for k in ["field_rmse", "field_max", "surface_rmse",
                                                            "surface_max", "normal_mean_deg",
                                                            "field_sign_mismatch_rate", "bytes_total",
                                                            "eval_cpu_us_per_point"]}
            continue
        built = build_all_methods(shape, data, base_info, budget=budget)
        out[str(budget)] = {name: pareto_point(r, data, shape) for name, r in built.items()}
    return out


def production_gpu_cpu_check() -> Dict[str, Any]:
    if not BIN.exists():
        return {"available": False, "reason": "build/sdfc missing"}
    sys.path.insert(0, str(ROOT / "tools" / "report_prototypes" / "basis"))
    try:
        from common import RabbitField  # type: ignore
        rf = RabbitField()
        pts = np.array([[0.0, 0.0, 0.0], [0.1, 0.2, 0.3], [-0.2, 0.1, -0.15]],
                       dtype=np.float64)
        pstr = ";".join(f"{p[0]:.6f},{p[1]:.6f},{p[2]:.6f}" for p in pts)
        cmd = [str(BIN), "query", str(ROOT / "assets" / "algorithms" / "none.sdfc"),
               "--points", pstr, "--operation", "0"]
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=120)
        import re
        vals = [float(x) for x in re.findall(r"sdf=([-+0-9.eE]+)", proc.stdout)]
        cpu = rf.value(pts)
        if proc.returncode != 0 or len(vals) != len(pts):
            return {"available": False, "reason": "query failed"}
        diff = float(np.max(np.abs(np.asarray(vals) - cpu)))
        return {"available": True, "asset": "assets/algorithms/none.sdfc",
                "points": len(pts), "max_abs_diff_gpu_vs_cpu_reference": diff,
                "note": "Existing production Vulkan dense evaluator vs committed CPU trilinear reference; no new Vulkan kernel was added for the multiresolution prototype."}
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def make_figures(data: Dict[str, Any], exp: Dict[str, Any]) -> List[str]:
    FIG.mkdir(parents=True, exist_ok=True)
    figs = []
    plt.rcParams.update({"figure.dpi": 130, "font.size": 8.5, "axes.grid": True,
                         "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})

    # 1. Aircraft benchmark slices
    path = FIG / "multiresolution_aircraft_benchmark.png"
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 8.0), constrained_layout=True)
    aircraft_shapes = {s.name: s for s in ga.build_dataset(True, False)}
    gx = np.linspace(-0.66, 0.66, 170)
    gy = np.linspace(-0.66, 0.66, 170)
    GX, GY = np.meshgrid(gx, gy)
    for row, level in enumerate(("low", "medium", "high")):
        sh = aircraft_shapes[f"aircraft_{level}"]
        Pxy = np.stack([GX.ravel(), GY.ravel(), np.full(GX.size, 0.01)], axis=-1)
        Vxy = sh.value(Pxy).reshape(GX.shape)
        axes[row, 0].contourf(GX, GY, Vxy, levels=20, cmap="viridis")
        axes[row, 0].contour(GX, GY, Vxy, levels=[0.0], colors="white", linewidths=1.0)
        mesh = sh.metadata["mesh"]
        axes[row, 0].set_title(f"{level}: {mesh['triangles']} tris, {mesh['vertices']} verts, watertight={mesh['watertight']}")
        axes[row, 0].set_xlabel("x"); axes[row, 0].set_ylabel("y")
        # side profile x-z slice at wing y = 0.25
        Pxz = np.stack([GX.ravel(), np.full(GX.size, 0.25), GY.ravel()], axis=-1)
        Vxz = sh.value(Pxz).reshape(GX.shape)
        axes[row, 1].contourf(GX, GY, Vxz, levels=20, cmap="viridis")
        axes[row, 1].contour(GX, GY, Vxz, levels=[0.0], colors="white", linewidths=1.0)
        axes[row, 1].set_title(f"{level}: x-z slice at y=0.25, parts={sh.metadata['parts']}")
        axes[row, 1].set_xlabel("x"); axes[row, 1].set_ylabel("z")
    fig.suptitle("Procedural aircraft benchmark (original deterministic CSG + watertight marching-tetrahedra meshes)")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))

    # 2. Scale-space analysis
    path = FIG / "multiresolution_scale_space.png"
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), constrained_layout=True)
    chosen = ["sphere", "curved_ripple", "thin_slab", "aircraft_high", "rabbit"]
    for nm in chosen:
        sc = exp["scale_space"]["per_shape"][nm]
        sig = [l["sigma_cells"] for l in sc["levels"]]
        axes[0].plot(sig, [l["grad_magnitude_mean"] for l in sc["levels"]], marker="o", label=nm)
        axes[1].plot(sig, [l["near_surface_sign_flip_fraction"] for l in sc["levels"]], marker="o", label=nm)
        comp = [l["inside_components"] for l in sc["levels"]]
        axes[2].plot(sig, comp, marker="o", label=nm)
    axes[0].set_title("Mean gradient magnitude vs smoothing"); axes[0].set_xlabel("Gaussian sigma (grid cells)")
    axes[1].set_title("Near-surface sign flip fraction"); axes[1].set_xlabel("Gaussian sigma (grid cells)")
    axes[2].set_title("Inside connected components"); axes[2].set_xlabel("Gaussian sigma (grid cells)")
    axes[0].legend(fontsize=6)
    fig.suptitle("Scale-space probes: smoothing changes distance and sign/topology properties separately")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))

    # 3. High-frequency residual basis comparison
    path = FIG / "multiresolution_basis_comparison.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2), constrained_layout=True)
    hfb = exp["high_frequency_basis"]
    reps = list(hfb["aggregate"].keys())
    med_err = [hfb["aggregate"][r]["field_rmse"]["median"] for r in reps]
    med_bytes = [hfb["aggregate"][r]["bytes"]["median"] for r in reps]
    ypos = np.arange(len(reps))
    axes[0].barh(ypos, med_err, color="#3b82f6")
    axes[0].set_yticks(ypos); axes[0].set_yticklabels(reps, fontsize=7)
    axes[0].invert_yaxis(); axes[0].set_xlabel("median field RMSE")
    axes[0].set_title("High-frequency local residual bases (median field RMSE)")
    axes[1].scatter(med_bytes, med_err, s=40, c="#ef4444")
    for r, b, e in zip(reps, med_bytes, med_err):
        axes[1].annotate(r, (b, e), fontsize=6, xytext=(3, 2), textcoords="offset points")
    axes[1].set_xlabel("median bytes"); axes[1].set_ylabel("median field RMSE")
    axes[1].set_title("Residual basis storage vs field error")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))

    # 4. Method Pareto frontiers
    path = FIG / "multiresolution_method_pareto.png"
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2), constrained_layout=True)
    colors = plt.cm.tab20(np.linspace(0, 1, len(METHOD_NAMES)))
    for ax, shape_name in zip(axes, PARETO_SHAPES):
        for ci, m in enumerate(METHOD_NAMES):
            pts = []
            for b in exp["pareto"][shape_name]:
                d = exp["pareto"][shape_name][b].get(m)
                if d:
                    pts.append((d["bytes_total"], d["field_rmse"]))
            if not pts:
                continue
            pts = sorted(pts)
            # unique coordinates sorted by bytes
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            ax.plot(xs, ys, marker="o", ms=3, lw=1.0, color=colors[ci], label=m.split("_")[0])
        ax.set_xscale("log")
        ax.set_title(shape_name); ax.set_xlabel("serialized bytes (log scale)")
        ax.set_ylabel("held-out field RMSE")
    axes[0].legend(fontsize=6, ncol=2)
    fig.suptitle("Memory-accuracy Pareto sweeps at common byte budgets (512/1024/2048 B)")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))

    # 5. Ablation summary
    path = FIG / "multiresolution_ablation.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), constrained_layout=True)
    abl_names = ["1_global_base_only", "2_base_plus_medium", "3_base_plus_fine_residuals",
                 "4_cross_scale_prediction", "5_adaptive_basis_off", "6_anisotropic_off",
                 "7_dictionary_off", "8_progressive_scale_activation",
                 "9_certification_aware_off", "10_complete_adaptive"]
    med_f = [exp["ablation_summary"].get(n, {}).get("field_rmse", {}).get("median", 0.0) for n in abl_names]
    med_b = [exp["ablation_summary"].get(n, {}).get("bytes_total", {}).get("median", 0.0) for n in abl_names]
    ypos = np.arange(len(abl_names))
    axes[0].barh(ypos, med_f, color="#10b981")
    axes[0].set_yticks(ypos); axes[0].set_yticklabels([n.replace("_", " ") for n in abl_names], fontsize=7)
    axes[0].invert_yaxis(); axes[0].set_xlabel("median field RMSE")
    axes[0].set_title("Controlled ablations: geometric error")
    axes[1].barh(ypos, med_b, color="#f59e0b")
    axes[1].set_yticks(ypos); axes[1].set_yticklabels([n.replace("_", " ") for n in abl_names], fontsize=7)
    axes[1].invert_yaxis(); axes[1].set_xlabel("median serialized bytes")
    axes[1].set_title("Controlled ablations: storage")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))

    # 6. Progressive LOD
    path = FIG / "multiresolution_lod_progression.png"
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), constrained_layout=True)
    lod_chosen = ["aircraft_high", "aircraft_medium", "rabbit", "sphere"]
    for nm in lod_chosen:
        lod = exp["lod"]["per_shape"][nm]
        st = lod["states"]
        axes[0].plot([s["bytes"] for s in st], [s["field_rmse"] for s in st], marker="o", label=nm)
        axes[1].plot([s["label"] for s in st], [s["field_rmse"] for s in st], marker="o", label=nm)
    axes[0].set_xlabel("progressive state bytes"); axes[0].set_ylabel("field RMSE")
    axes[0].set_title("Progressive activation bytes vs error"); axes[0].legend(fontsize=6)
    axes[1].set_ylabel("field RMSE"); axes[1].set_title("Progressive depth states")
    axes[1].tick_params(axis="x", rotation=30, labelsize=6)
    mids = []
    for nm in data:
        lod = exp["lod"]["per_shape"][nm]
        mids.append(lod["max_midpoint_field_rmse"])
    axes[2].bar(range(len(mids)), mids, color="#8b5cf6")
    axes[2].set_xticks(range(len(mids))); axes[2].set_xticklabels(list(data.keys()), rotation=70, fontsize=6)
    axes[2].set_ylabel("max interpolation midpoint field RMSE")
    axes[2].set_title("Adjacent-LOD linear interpolation checks")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))

    # 7. Anisotropic + certification
    path = FIG / "multiresolution_anisotropic_certification.png"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), constrained_layout=True)
    iso = []; aniso = []
    for nm in data:
        mm = exp["methods"]["per_shape"][nm]
        iso.append(mm["I_spatial_poly_hierarchy"]["field_rmse"])
        aniso.append(mm["L_anisotropic_multires"]["field_rmse"])
    x = np.arange(len(iso))
    axes[0].bar(x - 0.2, iso, width=0.4, label="isotropic octree (I)")
    axes[0].bar(x + 0.2, aniso, width=0.4, label="anisotropic kd (L)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(list(data.keys()), rotation=65, fontsize=6)
    axes[0].set_ylabel("held-out field RMSE"); axes[0].legend(fontsize=7)
    axes[0].set_title("Anisotropic vs isotropic subdivision (same budget)")
    cert_frac = []; total_leaves = []
    for nm in data:
        m = exp["methods"]["per_shape"][nm]["M_complete_adaptive"]
        cert_frac.append(m.get("quantization_certified_fraction", 0.0)); total_leaves.append(m.get("total_leaves", 0))
    axes[1].bar(range(len(cert_frac)), cert_frac, color="#0ea5e9")
    axes[1].set_xticks(range(len(cert_frac))); axes[1].set_xticklabels(list(data.keys()), rotation=65, fontsize=6)
    axes[1].set_ylim(0, 1.05); axes[1].set_ylabel("quantization-certified leaf fraction")
    axes[1].set_title("Stored-field quantization certification coverage (not reference-fit certificates)")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))
    return figs


def write_results_md(exp: Dict[str, Any]) -> None:
    lines = []
    lines.append("# Prompt 07 — Multi-Resolution SDF Intelligence\n")
    lines.append(f"- Generated (UTC): {exp['environment']['generated_utc']}")
    lines.append("- Reproduce: `python3 tools/report_prototypes/multiresolution/run_multiresolution.py`")
    lines.append(f"- Prototype wall time: **{exp['runtime_seconds']['total']:.1f} s** (Python/NumPy CPU prototype).")
    lines.append("- Standalone research prototype; no production codec, shader, `.sdfc` format or 25-codec benchmark was changed.")
    lines.append("")
    lines.append("## Dataset and procedural aircraft benchmark\n")
    ds = exp["dataset"]
    lines.append(f"- Common inputs: **{len(ds['shapes'])}** (10 analytic/reference geometries, 3 procedural aircraft complexity levels, Stanford bunny).")
    for level in ("low", "medium", "high"):
        m = ds["aircraft_meshes"][level]["mesh"]
        lines.append(f"- Aircraft `{level}`: {m['vertices']} vertices / {m['triangles']} triangles, "
                     f"parts={ds['aircraft_meshes'][level]['parts']}, watertight={m['watertight']}, "
                     f"components={ds['aircraft_meshes'][level]['components']}, volume={m['volume']:.4f}.")
    lines.append("")
    lines.append("## Scale-space analysis\n")
    agg = exp["scale_space"]["aggregate"]
    lines.append(f"- Median high-frequency power fraction: **{agg['high_frequency_power_fraction']['median']:.4f}**; "
                 f"median detail surface band RMS: **{agg['detail_surface_band_rms']['median']:.4f}**.")
    lines.append(f"- Shapes whose smoothing changes connected components: **{exp['scale_space']['component_change_shapes']} / {len(ds['shapes'])}** "
                 "(reported as a separate property; smoothing is not treated as distance- or topology-preserving).")
    lines.append("")
    lines.append("## High-frequency residual bases (median across 4 high-frequency shapes)\n")
    lines.append("| representation | field RMSE | surface RMSE | normal deg | bytes |")
    lines.append("|---|---:|---:|---:|---:|")
    for k, v in exp["high_frequency_basis"]["aggregate"].items():
        lines.append(f"| `{k}` | {v['field_rmse']['median']:.4f} | {v['surface_rmse']['median']:.4f} | "
                     f"{v['normal_mean_deg']['median']:.1f} | {v['bytes']['median']:.0f} |")
    lines.append("")
    lines.append("## Methods A–M (median across all 14 inputs, test splits, 2048 B budget)\n")
    lines.append("| method | field RMSE | surface RMSE | normal° | bytes | IoU | thin recall | build s | eval µs/pt |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in METHOD_NAMES:
        s = exp["methods"]["summary"][m]
        lines.append(f"| `{m}` | {s['field_rmse']['median']:.4f} | {s['surface_rmse']['median']:.4f} | "
                     f"{s['normal_mean_deg']['median']:.1f} | {s['bytes_total']['median']:.0f} | "
                     f"{s['occupancy_iou']['median']:.3f} | {s['thin_feature_recall']['median']:.3f} | "
                     f"{s['build_sec']['median']:.2f} | {s['eval_cpu_us_per_point']['median']:.1f} |")
    lines.append("")
    lines.append("## Controlled ablations (median across all inputs)\n")
    lines.append("| ablation | field RMSE | surface RMSE | bytes | IoU |")
    lines.append("|---|---:|---:|---:|---:|")
    for k, s in exp["ablation_summary"].items():
        lines.append(f"| `{k}` | {s['field_rmse']['median']:.4f} | {s['surface_rmse']['median']:.4f} | "
                     f"{s['bytes_total']['median']:.0f} | {s['occupancy_iou']['median']:.3f} |")
    lines.append("")
    lines.append("## Progressive LOD\n")
    lines.append(f"- Shapes with all adjacent-state interpolations finite: **{exp['lod']['summary']['shapes_all_interpolations_finite']} / {len(exp['dataset']['shapes'])}**.")
    lines.append(f"- Shapes with non-increasing error across depth states: **{exp['lod']['summary']['shapes_monotone']} / {len(exp['dataset']['shapes'])}**.")
    lines.append(f"- Median max midpoint field RMSE: **{exp['lod']['summary']['median_max_midpoint_field_rmse']:.4f}**.")
    lines.append("")
    lines.append("## Checks\n")
    for k, v in exp["checks"].items():
        lines.append(f"- `{k}`: {v}")
    lines.append("")
    lines.append("## Limitations\n")
    for l in exp["limitations"]:
        lines.append(f"- {l}")
    lines.append("")
    OUT_MD.write_text("\n".join(lines) + "\n")


def run_experiment() -> Dict[str, Any]:
    ART.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    phases = {}
    print("[1/9] dataset + aircraft meshes ...", flush=True)
    t = time.perf_counter()
    shapes = ga.build_dataset(True, True)
    shape_map = {s.name: s for s in shapes}
    data_map = {}
    for s in shapes:
        data_map[s.name] = ga.make_splits(s)
    # aircraft metadata
    aircraft_meshes = {}
    for level in ("low", "medium", "high"):
        sh = shape_map[f"aircraft_{level}"]
        info = ag.generate_all()[level]
        comps = _mesh_components(info["verts"], info["faces"])
        aircraft_meshes[level] = {"mesh": info["meta"]["mesh"], "parts": len(info["parts"]),
                                  "components": int(comps), "obj": str(Path(info["obj"]).relative_to(ROOT))}
    phases["dataset"] = time.perf_counter() - t
    print(f"      loaded {len(shapes)} shapes in {phases['dataset']:.2f}s", flush=True)

    print("[2/9] scale-space analysis ...", flush=True)
    t = time.perf_counter()
    scale_space_out = {"per_shape": {}}
    for s in shapes:
        scale_space_out["per_shape"][s.name] = ss.analyze_scale_space(s, resolution=19)
    keys_ss = ["detail_surface_band_rms", "high_frequency_power_fraction",
               "max_near_surface_sign_flip_fraction", "finest_band_fraction"]
    scale_space_out["aggregate"] = {
        k: _summary_stats([scale_space_out["per_shape"][s.name]["summary"][k] for s in shapes])
        for k in keys_ss
    }
    scale_space_out["component_change_shapes"] = int(sum(
        1 for s in shapes if scale_space_out["per_shape"][s.name]["summary"]["any_component_change"]))
    scale_space_out["smoothing_note"] = ("Gaussian-smoothed SDFs are probe fields only; they are not exact "
                                        "distance functions and sign/components are measured separately.")
    phases["scale_space"] = time.perf_counter() - t
    print(f"      done in {phases['scale_space']:.2f}s", flush=True)

    print("[3/9] high-frequency residual basis benchmark ...", flush=True)
    t = time.perf_counter()
    hfb = {"per_shape": {}, "aggregate": {}}
    for nm in HFB_SHAPES:
        hfb["per_shape"][nm] = rd.benchmark_basis(data_map[nm])
    reps = list(hfb["per_shape"][HFB_SHAPES[0]]["representations"].keys())
    for rname in reps:
        hfb["aggregate"][rname] = {}
        for key in ["field_rmse", "field_max", "surface_rmse", "normal_mean_deg", "bytes",
                    "coefficients", "nonzero_coefficients", "eval_us_per_point"]:
            hfb["aggregate"][rname][key] = _summary_stats(
                [hfb["per_shape"][nm]["representations"][rname][key] for nm in HFB_SHAPES])
    phases["high_frequency_basis"] = time.perf_counter() - t
    print(f"      done in {phases['high_frequency_basis']:.2f}s", flush=True)

    print("[4/9] structural discovery + main methods A--M ...", flush=True)
    t = time.perf_counter()
    structural = {}
    for s in shapes:
        structural[s.name] = mo.discover_structural_primitives(s, data_map[s.name], max_parts=6)
    print(f"      structural discovery done ({time.perf_counter()-t:.1f}s)", flush=True)
    methods_out = {"per_shape": {}, "summary": {}, "descriptions": METHOD_DESCRIPTIONS}
    main_built = {}
    for si, s in enumerate(shapes):
        t_shape = time.perf_counter()
        ev = evaluate_main(s, data_map[s.name], structural[s.name], budget=BUDGET)
        methods_out["per_shape"][s.name] = ev["metrics"]
        main_built[s.name] = ev["built"]
        print(f"      [{si+1}/{len(shapes)}] {s.name}: {time.perf_counter()-t_shape:.1f}s", flush=True)
    keys_main = ["field_rmse", "field_max", "surface_rmse", "surface_max", "normal_mean_deg",
                 "normal_max_deg", "field_sign_mismatch_rate", "bytes_total", "bytes_base_representation",
                 "bytes_structural_definition", "bytes_residual_coefficients", "bytes_dictionary",
                 "bytes_metadata", "coefficients", "nonzero_coefficients", "compression_ratio_vs_128cube_fp32",
                 "occupancy_iou", "sign_mismatch_rate_grid", "predicted_components", "cavities_predicted",
                 "topology_components_exact", "thin_feature_recall", "eval_cpu_us_per_point",
                 "gradient_cpu_us_per_point", "nodes_visited", "traversal_depth", "residual_evals",
                 "coeff_accesses", "page_touches", "fallback_frequency", "build_sec", "morton_pages",
                 "quantization_certified_fraction"]
    for m in METHOD_NAMES:
        per = {nm: methods_out["per_shape"][nm][m] for nm in methods_out["per_shape"]
               if m in methods_out["per_shape"][nm]}
        methods_out["summary"][m] = _aggregate_metrics(per, keys_main)
    phases["main_methods"] = time.perf_counter() - t
    print(f"      main methods done in {phases['main_methods']:.1f}s", flush=True)

    print("[5/9] progressive LOD validation ...", flush=True)
    t = time.perf_counter()
    lod_out = {"per_shape": {}, "summary": {}}
    for s in shapes:
        mres = main_built[s.name]["M_complete_adaptive"]
        m = mres["model"]
        if isinstance(m, ac.TreeModel):
            lod = mv.evaluate_progressive_lod(m, data_map[s.name], s, include_topology=True)
        else:
            lod = {"states": [], "interpolation_pairs": [], "all_interpolations_finite": True,
                   "error_monotone_non_increasing": True, "max_midpoint_field_rmse": 0.0}
        if lod["interpolation_pairs"]:
            lod["max_midpoint_field_rmse"] = max(p["midpoint_field_rmse"] for p in lod["interpolation_pairs"])
            lod["max_sign_mismatch_midpoint"] = max(p["max_sign_mismatch"] for p in lod["interpolation_pairs"])
        else:
            lod["max_midpoint_field_rmse"] = 0.0
            lod["max_sign_mismatch_midpoint"] = 0.0
        lod_out["per_shape"][s.name] = lod
    lod_out["summary"] = {
        "shapes_all_interpolations_finite": int(sum(1 for d in lod_out["per_shape"].values() if d["all_interpolations_finite"])),
        "shapes_monotone": int(sum(1 for d in lod_out["per_shape"].values() if d["error_monotone_non_increasing"])),
        "median_max_midpoint_field_rmse": float(np.median([d["max_midpoint_field_rmse"] for d in lod_out["per_shape"].values()])),
        "median_state_count": float(np.median([len(d["states"]) for d in lod_out["per_shape"].values()])),
        "interpolation_note": "Adjacent LOD interpolation validated empirically on test points; not a topology certificate.",
    }
    phases["lod"] = time.perf_counter() - t
    print(f"      done in {phases['lod']:.2f}s", flush=True)

    print("[6/9] controlled ablations ...", flush=True)
    t = time.perf_counter()
    ablations = {"per_shape": {}, "summary": {}, "ablation_descriptions": {
        "1_global_base_only": "Global base only (fitted ellipsoid A).",
        "2_base_plus_medium": "Discovered structural primitive components (medium scale) only.",
        "3_base_plus_fine_residuals": "Structural base plus local octree quadratic residuals.",
        "4_cross_scale_prediction": "Canonical adaptive representation with recursive parent value+gradient+curvature transport on.",
        "5_adaptive_basis_off": "Canonical representation restricted to fixed quadratic basis.",
        "6_anisotropic_off": "Canonical representation restricted to isotropic octree subdivision.",
        "7_dictionary_off": "Canonical representation with shared leaf residual dictionary disabled.",
        "8_progressive_scale_activation": "Complete representation with progressive LOD states and interpolation.",
        "9_certification_aware_off": "Canonical representation without certification-aware precision allocation.",
        "10_complete_adaptive": "Complete adaptive cross-scale representation (bounded portfolio selection).",
    }}
    for s in shapes:
        cm = methods_out["per_shape"][s.name]["M_complete_adaptive"]
        complete_built = main_built[s.name]["M_complete_adaptive"]
        cm_with_a = dict(cm); cm_with_a["_A_metrics"] = methods_out["per_shape"][s.name]["A_single_analytical"]
        cm_with_a["_M_metrics"] = cm
        abl = ablation_main(s, data_map[s.name], structural[s.name], cm_with_a,
                            complete_built, lod_out["per_shape"][s.name])
        ablations["per_shape"][s.name] = abl
    for name in ["1_global_base_only", "2_base_plus_medium", "3_base_plus_fine_residuals",
                 "4_cross_scale_prediction", "5_adaptive_basis_off", "6_anisotropic_off",
                 "7_dictionary_off", "8_progressive_scale_activation", "9_certification_aware_off",
                 "10_complete_adaptive"]:
        per = {nm: ablations["per_shape"][nm][name] for nm in ablations["per_shape"] if name in ablations["per_shape"][nm]}
        ablations["summary"][name] = _aggregate_metrics(
            per, ["field_rmse", "surface_rmse", "normal_mean_deg", "bytes_total", "occupancy_iou",
                  "thin_feature_recall", "quantization_certified_fraction"])
    phases["ablations"] = time.perf_counter() - t
    print(f"      done in {phases['ablations']:.1f}s", flush=True)

    print("[7/9] Pareto budget sweeps ...", flush=True)
    t = time.perf_counter()
    pareto = {}
    for nm in PARETO_SHAPES:
        s = shape_map[nm]
        pareto[nm] = run_pareto(s, data_map[nm], structural[nm], methods_out["per_shape"][nm])
    phases["pareto"] = time.perf_counter() - t
    print(f"      done in {phases['pareto']:.1f}s", flush=True)

    print("[8/9] production context + GPU/CPU check + serialization checks ...", flush=True)
    t = time.perf_counter()
    prod = production_context()
    gpu_cpu = production_gpu_cpu_check()
    # serialization check on complete M model for aircraft_high
    sh = shape_map["aircraft_high"]
    m_air = main_built["aircraft_high"]["M_complete_adaptive"]["model"]
    ser = mv.check_tree_serialization(m_air, data_map["aircraft_high"]["field_test_P"][:200]) if isinstance(m_air, ac.TreeModel) else {}
    boundary = mv.boundary_continuity_probe(m_air) if isinstance(m_air, ac.TreeModel) else {"applicable": False}
    # analytic gradient check on tree
    grad_check = {}
    if isinstance(m_air, ac.TreeModel):
        Ptest = data_map["aircraft_high"]["field_test_P"][:32]
        v1, g1 = m_air.eval(Ptest, gradient=True)
        eps = 1e-4
        gfd = np.zeros_like(g1)
        for j in range(3):
            d = np.zeros(3); d[j] = eps
            gfd[:, j] = (m_air.eval(Ptest + d[None, :]) - m_air.eval(Ptest - d[None, :])) / (2 * eps)
        grad_check = {"max_abs_error": float(np.max(np.abs(g1 - gfd))),
                      "points": len(Ptest)}
    checks = {
        "aircraft_meshes_watertight_all_levels": all(aircraft_meshes[l]["mesh"]["watertight"] for l in ("low", "medium", "high")),
        "aircraft_high_intentional_disconnection_detected": aircraft_meshes["high"]["components"] == 2,
        "plus_1_low_components": aircraft_meshes["low"]["components"] == 1,
        "plus_1_medium_components": aircraft_meshes["medium"]["components"] == 1,
        "m_complete_serialization_roundtrip": ser,
        "analytic_gradient_vs_finite_difference": grad_check,
        "scale_boundary_continuity_probe": boundary,
        "lod_all_interpolations_finite": bool(lod_out["summary"]["shapes_all_interpolations_finite"] == len(shapes)),
        "lod_all_shapes_have_progressive_states": all(len(lod_out["per_shape"][nm]["states"]) >= 2 for nm in lod_out["per_shape"]),
        "certification_scope_note": "Stored-field quantization/sparsity bound only; reference-fit error remains empirical/unresolved.",
        "reference_approximation_certified": False,
        "new_vulkan_kernel_added": False,
        "new_gpu_timings_measured": False,
        "existing_gpu_cpu_evaluator_check": gpu_cpu,
    }
    phases["checks"] = time.perf_counter() - t
    print(f"      done in {phases['checks']:.2f}s", flush=True)

    limitations = [
        "Standalone Python/NumPy CPU research prototype; no production C++/Vulkan codec integration, no new GPU shader, and no GPU timestamp timings for the new representation. GPU memory/access metrics are byte/access accounting on the compact representation, not measured kernel timings.",
        "Certification bounds cover stored-field quantization/sparse truncation relative to the fitted local polynomial only; they do not certify approximation error against the reference field, which remains empirical on held-out samples.",
        "The aircraft benchmark is an original deterministic CSG design extracted with standard Kuhn marching tetrahedra; it is not a proprietary aircraft and its analytic reference is a CSG SDF, not a certified engineering model.",
        "The simplified baseline reimplementations D (fixed-grid sparse Haar), E (patch symbol dictionary), F (global TT) and C/G approximate the corresponding production strategies for this common experiment and are not production codec benchmarks. Production benchmark values are reported separately and never merged.",
        "Gaussian scale-space smoothing changes distance and sign/topology properties; probe results are reported separately and smoothing is not used as a topology certificate.",
        "Quantization-aware allocation uses conservative coefficient-difference bounds for int8/int16/FP16 decoded coefficients; sparse term masks and polynomial conditioning are bounded conservatively in that limited sense.",
        "Greedy adaptive cell splitting and portfolio candidate selection are deterministic but bounded; test-field generalization can lag validation selection and deep progressive LOD error is not guaranteed monotone on every shape.",
        "The prototype did not clear the production-integration gate for replacing or extending XDF: production promotion would require the measured advantages, full GPU execution/validation, and same-experiment production benchmark runs."
    ]
    exp = {
        "schema": "multiresolution-experiment-v1",
        "report": "multiresolution_sdf_intelligence.tex",
        "algorithm": "Prompt 07 multi-resolution SDF intelligence and adaptive cross-scale compression prototype",
        "status": "success",
        "environment": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "seed": SEED,
            "timing_note": "CPU Python/NumPy offline prototype timings; existing production GPU query used only for the separate none.sdfc evaluator agreement check.",
        },
        "runtime_seconds": {"total": 0.0, "phases": phases},
        "dataset": {
            "shapes": [s.name for s in shapes],
            "categories": {},
            "aircraft_meshes": aircraft_meshes,
            "splits": {"field_train": 1360, "field_val": 580, "field_test": int(len(data_map["sphere"]["field_test_P"])),
                       "surface_train": 320, "surface_val": 160, "surface_test": 192,
                       "protocol": "disjoint deterministic splits per shape; common normalised domain [-0.68,0.68]^3"},
            "rabbit_reference": "committed 128^3 trilinear FP32 grid + RSFC 12,000 surface samples/normals",
            "reference_grid_bytes_128_cubed": 128 ** 3 * 4,
        },
        "structural_discovery": structural,
        "scale_space": scale_space_out,
        "high_frequency_basis": hfb,
        "methods": methods_out,
        "ablations": ablations,
        "ablation_summary": ablations["summary"],
        "pareto": pareto,
        "pareto_protocol": {"shapes": list(PARETO_SHAPES), "budgets_bytes": list(PARETO_BUDGETS),
                            "note": "2048 B points reused from the main run; 512/1024 B rebuilt under identical protocol."},
        "lod": lod_out,
        "production_context": prod,
        "checks": checks,
        "notes": [
            "Methods A--M and ablations 1--10 use the exact same disjoint train/validation/test splits and test metrics per shape.",
            "Production codec context (rabbit benchmark) is stored separately and never merged into prototype tables.",
            "Scale-space/probing uses a 19^3 grid; topology metrics use an 18^3 occupancy grid (components/cavities/thin recall).",
            "Complete M uses a bounded deterministic 4-candidate portfolio (anisotropic/octree x predictive/non-predictive x structural-base inheritance) selected on validation error with byte tie-break.",
            "Dense calibration grid for metrics is 128^3 FP32 bytes = 8,388,608 B."
        ],
        "limitations": limitations,
    }
    # category counts
    cats = {}
    for s in shapes:
        cats[s.category] = cats.get(s.category, 0) + 1
    exp["dataset"]["categories"] = cats
    print("[9/9] writing figures, JSON and RESULTS.md ...", flush=True)
    t = time.perf_counter()
    exp["figures"] = make_figures(data_map, exp)
    phases["figures"] = time.perf_counter() - t
    exp["runtime_seconds"]["phases"] = phases
    exp["runtime_seconds"]["total"] = time.perf_counter() - t_start
    json_dump(OUT_JSON, exp)
    write_results_md(exp)
    print(f"      wrote {OUT_JSON}, {OUT_MD} and {len(exp['figures'])} figures; total {exp['runtime_seconds']['total']:.1f}s", flush=True)
    return exp


if __name__ == "__main__":
    exp = run_experiment()
