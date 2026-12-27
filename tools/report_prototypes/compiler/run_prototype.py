#!/usr/bin/env python3
"""Reproducible MVC prototype runner for the SDF compiler report.

Builds a typed, hash-consed SDF-IR DAG for a representative rabbit-like
analytical/hybrid model, runs real optimization passes + forward-mode
derivative compilation, lowers baseline/optimized IR to an executable linear
program, measures size/error/timing/derivative validation, writes
assets/prototypes/compiler_results.json, PNG figures under
docs/report/figures/prototypes/, and RESULTS.md.

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 tools/report_prototypes/compiler/run_prototype.py
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

from sdf_ir import Graph, serialize_ir  # noqa: E402
from lower import lower_graph  # noqa: E402
from model import build_rabbit_like_model, parse_obj_stats, DOMAIN_MIN, DOMAIN_MAX  # noqa: E402
from passes import run_pass_pipeline  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 20261227
PIPELINE = [
    "validate",
    "constant_fold",
    "algebraic_simplify",
    "canonicalize",
    "constant_fold",
    "algebraic_simplify",
    "canonicalize",
    "cse",
    "dce",
    "derivative_compile",
    "constant_fold",
    "algebraic_simplify",
    "canonicalize",
    "constant_fold",
    "algebraic_simplify",
    "canonicalize",
    "cse",
    "dce",
]


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _bench(fn, repeats: int = 7, warmup: int = 2) -> Dict:
    for _ in range(warmup):
        fn()
    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        times_ms.append((time.perf_counter_ns() - t0) / 1e6)
    arr = np.asarray(times_ms, dtype=float)
    return {
        "repeats": repeats,
        "warmup": warmup,
        "median_ms": float(np.median(arr)),
        "min_ms": float(np.min(arr)),
        "mean_ms": float(np.mean(arr)),
        "max_ms": float(np.max(arr)),
        "samples_ms": [float(x) for x in times_ms],
    }


def _angles_deg(g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
    n1 = np.linalg.norm(g1, axis=-1)
    n2 = np.linalg.norm(g2, axis=-1)
    finite = np.isfinite(n1) & np.isfinite(n2) & np.isfinite(g1).all(axis=-1) & np.isfinite(g2).all(axis=-1)
    valid = finite & (n1 > 1e-9) & (n2 > 1e-9)
    ang = np.full(n1.shape, np.nan, dtype=float)
    if np.any(valid):
        dot = np.sum(g1[valid] * g2[valid], axis=-1)
        cosv = np.clip(dot / (n1[valid] * n2[valid]), -1.0, 1.0)
        ang[valid] = np.degrees(np.arccos(cosv))
    return ang


def _angle_stats(g1: np.ndarray, g2: np.ndarray) -> Dict:
    n1 = np.linalg.norm(g1, axis=-1)
    n2 = np.linalg.norm(g2, axis=-1)
    finite = np.isfinite(n1) & np.isfinite(n2) & np.isfinite(g1).all(axis=-1) & np.isfinite(g2).all(axis=-1)
    valid = finite & (n1 > 1e-9) & (n2 > 1e-9)
    ang_all = _angles_deg(g1, g2)
    ang = ang_all[valid]
    if ang.size == 0:
        return {"valid_count": 0, "nonfinite_count": int((~finite).sum())}
    dot_pos = np.sum(g1[valid] * g2[valid], axis=-1) > 0
    return {
        "valid_count": int(ang.size),
        "nonfinite_count": int((~finite).sum()),
        "mean_deg": float(np.mean(ang)),
        "median_deg": float(np.median(ang)),
        "p95_deg": float(np.percentile(ang, 95)),
        "max_deg": float(np.max(ang)),
        "zero_deg_fraction": float(np.mean(ang < 1e-6)),
        "dot_positive_fraction": float(np.mean(dot_pos)),
    }


def _vector_error_stats(g1: np.ndarray, g2: np.ndarray) -> Dict:
    finite = np.isfinite(g1).all(axis=-1) & np.isfinite(g2).all(axis=-1)
    a, b = g1[finite], g2[finite]
    diff = a - b
    absdiff = np.abs(diff)
    nrm = np.linalg.norm(diff, axis=-1)
    nref = np.maximum(np.linalg.norm(b, axis=-1), 1e-12)
    rel = nrm / nref
    return {
        "valid_count": int(len(a)),
        "nonfinite_count": int((~finite).sum()),
        "component_abs_mean": float(np.mean(absdiff)),
        "component_abs_max": float(np.max(absdiff)),
        "l2_abs_mean": float(np.mean(nrm)),
        "l2_abs_max": float(np.max(nrm)),
        "l2_relative_mean": float(np.mean(rel)),
        "l2_relative_p95": float(np.percentile(rel, 95)),
        "l2_relative_max": float(np.max(rel)),
    }


def _central_gradient(prog, pts: np.ndarray, h: float = 1e-5) -> np.ndarray:
    cols = []
    for i in range(3):
        d = np.zeros((1, 3), dtype=float)
        d[0, i] = h
        cols.append((prog.eval(pts + d) - prog.eval(pts - d)) / (2.0 * h))
    return np.stack(cols, axis=-1)


def _tetra_normals(prog, pts: np.ndarray, e: float = 0.03) -> np.ndarray:
    dirs = np.asarray([[1.0, -1.0, -1.0], [-1.0, -1.0, 1.0],
                       [-1.0, 1.0, -1.0], [1.0, 1.0, 1.0]], dtype=float)
    acc = np.zeros_like(pts, dtype=float)
    for tv in dirs:
        acc += tv[None, :] * prog.eval(pts + tv[None, :] * e)[:, None]
    return acc / (4.0 * e)


def _surface_points(prog, n_rays: int = 512, seed: int = SEED,
                    center=(0.0, -0.05, 0.0), t_max: float = 1.0,
                    n_steps: int = 256, bisect_iters: int = 55) -> Tuple[np.ndarray, Dict]:
    rng = np.random.default_rng(seed + 17)
    dirs = rng.normal(size=(n_rays, 3))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    center = np.asarray(center, dtype=float)
    tgrid = np.linspace(0.0, t_max, n_steps + 1)
    pts_all = center[None, None, :] + tgrid[None, :, None] * dirs[:, None, :]
    f_all = prog.eval(pts_all.reshape(-1, 3)).reshape(n_rays, n_steps + 1)
    inside_start = f_all[:, 0] < 0.0
    pos = f_all > 0.0
    has_pos = np.any(pos, axis=1)
    first_pos = np.argmax(pos, axis=1)
    valid = inside_start & has_pos & (first_pos > 0)
    dirs_v = dirs[valid]
    idx = first_pos[valid]
    t_lo = tgrid[idx - 1].copy()
    t_hi = tgrid[idx].copy()
    for _ in range(bisect_iters):
        t_mid = 0.5 * (t_lo + t_hi)
        p_mid = center[None, :] + t_mid[:, None] * dirs_v
        f_mid = prog.eval(p_mid)
        neg = f_mid < 0.0
        t_lo = np.where(neg, t_mid, t_lo)
        t_hi = np.where(neg, t_hi, t_mid)
    t_star = 0.5 * (t_lo + t_hi)
    pts = center[None, :] + t_star[:, None] * dirs_v
    fstar = prog.eval(pts)
    return pts, {
        "rays_total": int(n_rays),
        "rays_valid": int(pts.shape[0]),
        "center_field": float(prog.eval(center[None, :])[0]),
        "t_max": float(t_max),
        "bisection_iterations": int(bisect_iters),
        "surface_zero_residual_max_abs": float(np.max(np.abs(fstar))),
        "surface_zero_residual_rms": float(np.sqrt(np.mean(fstar * fstar))),
    }


def _make_figures(out_dir: str, history: List[Dict], metrics: Dict,
                  plot_data: Dict) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    figures = []

    # 1. Pipeline node trajectory + field size ratios
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    ax = axes[0]
    labels = [h["pass"].replace("_", "\n") for h in history]
    nodes = [h["nodes_out"] for h in history]
    xs = np.arange(len(history))
    ax.plot(xs, nodes, marker="o", lw=1.8, color="#1f6f78")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("IR nodes (whole module)")
    ax.set_title("IR node count through compiler pass pipeline")
    ax.annotate(f"baseline {nodes[0]}", (xs[0], nodes[0]), textcoords="offset points",
                xytext=(4, 8), fontsize=8)
    ax.annotate(f"final {nodes[-1]}", (xs[-1], nodes[-1]), textcoords="offset points",
                xytext=(-34, 8), fontsize=8)
    if "derivative_compile" in [h["pass"] for h in history]:
        di = [h["pass"] for h in history].index("derivative_compile")
        ax.axvline(di, color="#b5651d", ls="--", lw=1)
        ax.text(di, max(nodes) * 0.88, " derivative\n expansion", color="#b5651d", fontsize=7)

    ax = axes[1]
    field_metrics = [
        ("field nodes", metrics["ir"]["baseline_field_nodes"], metrics["ir"]["optimized_field_nodes"]),
        ("field instructions", metrics["programs"]["baseline_field_instructions"],
         metrics["programs"]["optimized_field_instructions"]),
        ("field IR bytes", metrics["ir"]["baseline_field_ir_bytes"],
         metrics["ir"]["optimized_field_ir_bytes"]),
        ("field program bytes", metrics["programs"]["baseline_field_program_bytes"],
         metrics["programs"]["optimized_field_program_bytes"]),
    ]
    x = np.arange(len(field_metrics))
    base_pct = [100.0] * len(field_metrics)
    opt_pct = [100.0 * o / b for _, b, o in field_metrics]
    ax.bar(x - 0.18, base_pct, width=0.36, label="baseline IR", color="#9aa5a8")
    ax.bar(x + 0.18, opt_pct, width=0.36, label="optimized IR", color="#1f6f78")
    for i, (name, b, o) in enumerate(field_metrics):
        ax.text(i - 0.18, 102, f"{b}", ha="center", va="bottom", fontsize=7)
        ax.text(i + 0.18, opt_pct[i] + 2, f"{o}", ha="center", va="bottom", fontsize=7)
        ax.text(i, -9, f"-{100*(1-o/b):.1f}%", ha="center", va="top", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _, _ in field_metrics], fontsize=7)
    ax.set_ylim(0, 118)
    ax.set_ylabel("% of baseline field program/IR")
    ax.set_title("Field IR/program size: baseline vs optimized")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    path = os.path.join(out_dir, "compiler_pipeline_stats.png")
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    figures.append(path)

    # 2. Equivalence / error figure
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.1))
    ax = axes[0]
    diff = plot_data["field_diff_abs"]
    vals = np.log10(np.maximum(diff, 1e-18))
    ax.hist(vals, bins=50, color="#1f6f78", alpha=0.85)
    ax.set_xlabel("log10(|f_baseline - f_optimized|)")
    ax.set_ylabel("sample count")
    ax.set_title(f"Field equivalence over {len(diff):,} random domain points")
    ax.axvline(np.log10(max(np.mean(diff), 1e-18)), color="#b5651d", ls="--",
               label=f"mean={np.mean(diff):.2e}")
    ax.legend(fontsize=7)
    ax.text(0.02, 0.95, f"max={np.max(diff):.2e}\nrms={np.sqrt(np.mean(diff**2)):.2e}",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    ax = axes[1]
    ang_surface = plot_data["surface_normal_angle_deg"]
    ax.hist(ang_surface, bins=35, color="#7b3f61", alpha=0.85)
    ax.set_xlabel("normal angle baseline 4-tap vs optimized analytic (deg)")
    ax.set_ylabel("surface points")
    ax.set_title(f"Surface normal difference on {len(ang_surface)} ray-found zero-crossing points")
    ax.axvline(np.mean(ang_surface), color="#b5651d", ls="--",
               label=f"mean={np.mean(ang_surface):.2f}°")
    ax.legend(fontsize=7)
    ax.text(0.98, 0.95,
            f"surface field diff max={metrics['equivalence']['surface']['field_diff_max_abs']:.2e}\n"
            f"surface displacement rms={metrics['equivalence']['surface']['displacement_rms']:.2e}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    fig.tight_layout()
    path = os.path.join(out_dir, "compiler_equivalence_error.png")
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    figures.append(path)

    # 3. Derivative validation figure
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    ax = axes[0]
    angles = plot_data["deriv_angles"]
    curves = [
        ("analytic vs central FD (random)", angles["analytic_vs_central_random"], "-", "#1f6f78"),
        ("analytic vs central FD (surface)", angles["analytic_vs_central_surface"], "--", "#1f6f78"),
        ("4-tap vs central FD (random)", angles["4tap_vs_central_random"], "-", "#b5651d"),
        ("4-tap vs central FD (surface)", angles["4tap_vs_central_surface"], "--", "#b5651d"),
    ]
    for label, data, ls, color in curves:
        d = np.sort(data[np.isfinite(data)])
        cdf = np.arange(1, len(d) + 1) / len(d)
        ax.plot(d, cdf, ls=ls, color=color, lw=1.7,
                label=f"{label} (med {np.median(d):.3g}°)")
    ax.set_xscale("log")
    ax.set_xlabel("normal angular error vs central-difference reference (deg, log scale)")
    ax.set_ylabel("empirical CDF")
    ax.set_title("Derivative/normal validation: analytic gradient vs 4-tap FD")
    ax.legend(fontsize=6.5, loc="lower right")

    ax = axes[1]
    groups = [
        ("analytic random", metrics["derivative_validation"]["analytic_vs_central_random"]),
        ("analytic surface", metrics["derivative_validation"]["analytic_vs_central_surface"]),
        ("4-tap random", metrics["derivative_validation"]["four_tap_vs_central_random"]),
        ("4-tap surface", metrics["derivative_validation"]["four_tap_vs_central_surface"]),
    ]
    xpos = np.arange(len(groups))
    width = 0.2
    keys = [("mean_deg", "mean"), ("median_deg", "median"), ("p95_deg", "p95"), ("max_deg", "max")]
    colors = ["#1f6f78", "#439a9e", "#b5651d", "#d89b55"]
    for j, (k, lab) in enumerate(keys):
        vals = [g[1].get(k, np.nan) for g in groups]
        ax.bar(xpos + (j - 1.5) * width, vals, width=width, label=lab, color=colors[j])
    ax.set_yscale("log")
    ax.set_xticks(xpos)
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.5)
    ax.set_ylabel("angular error (deg, log scale)")
    ax.set_title("Angular error summary (central-difference reference)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = os.path.join(out_dir, "compiler_derivative_validation.png")
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    figures.append(path)

    # 4. Timing figure
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    t = metrics["timing"]
    names = ["baseline\nfield", "optimized\nfield", "optimized\nanalytic grad", "4-tap FD\n(4 field evals)"]
    meds = [t["baseline_field"]["median_ms"], t["optimized_field"]["median_ms"],
            t["analytic_gradient"]["median_ms"], t["four_tap_gradient"]["median_ms"]]
    colors = ["#9aa5a8", "#1f6f78", "#7b3f61", "#b5651d"]
    bars = ax.bar(names, meds, color=colors)
    for bar, ms in zip(bars, meds):
        ax.text(bar.get_x() + bar.get_width() / 2, ms * 1.02,
                f"{ms:.2f} ms\n{ms*1000/t['point_count']:.3g} us/pt",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("median evaluation time (ms)")
    ax.set_title(f"Executable evaluator timing ({t['point_count']:,} points, CPU NumPy)")
    ax.set_ylim(0, max(meds) * 1.22)
    ax.text(0.01, 0.96,
            f"field speedup {t['baseline_field']['median_ms']/t['optimized_field']['median_ms']:.2f}x\n"
            f"gradient speedup vs 4-tap {t['four_tap_gradient']['median_ms']/t['analytic_gradient']['median_ms']:.2f}x",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    fig.tight_layout()
    path = os.path.join(out_dir, "compiler_timing.png")
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    figures.append(path)

    # 5. Model slice figure
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    gx = np.linspace(DOMAIN_MIN[0], DOMAIN_MAX[0], 220)
    gy = np.linspace(DOMAIN_MIN[1], DOMAIN_MAX[1], 220)
    xx, yy = np.meshgrid(gx, gy)
    pts = np.stack([xx.ravel(), yy.ravel(), np.zeros_like(xx.ravel())], axis=-1)
    field = plot_data["optimized_field_program"].eval(pts).reshape(xx.shape)
    levels = np.linspace(-0.25, 0.35, 25)
    cf = ax.contourf(xx, yy, field, levels=levels, cmap="viridis", extend="both")
    ax.contour(xx, yy, field, levels=[0.0], colors="white", linewidths=1.8)
    plt.colorbar(cf, ax=ax, label="optimized SDF value")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    ax.set_title("Rabbit-like analytical/hybrid model: z=0 slice\n(white = zero set; calibrated model, not mesh-fitted)")
    fig.tight_layout()
    path = os.path.join(out_dir, "compiler_model_slice.png")
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    figures.append(path)
    return figures


def main() -> None:
    t_start = time.perf_counter()
    json_out = os.path.join(REPO, "assets", "prototypes", "compiler_results.json")
    fig_dir = os.path.join(REPO, "docs", "report", "figures", "prototypes")
    os.makedirs(os.path.dirname(json_out), exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    rabbit_path = os.path.join(REPO, "rabbit.obj")
    rabbit_stats = parse_obj_stats(rabbit_path) if os.path.exists(rabbit_path) else {"missing": True}

    # Build baseline IR
    t0 = time.perf_counter_ns()
    baseline, model_meta = build_rabbit_like_model(intern=False)
    build_ms = (time.perf_counter_ns() - t0) / 1e6
    baseline_val = baseline.validate()
    if not baseline_val["ok"]:
        raise RuntimeError(f"baseline validation failed: {baseline_val['errors'][:5]}")
    baseline_unsaved_bytes = len(serialize_ir(baseline))

    # Pass pipeline
    t0 = time.perf_counter_ns()
    optimized, history = run_pass_pipeline(baseline, PIPELINE, verbose=True)
    pipeline_ms = (time.perf_counter_ns() - t0) / 1e6
    opt_val = optimized.validate(require_no_gradient=True)
    if not opt_val["ok"]:
        raise RuntimeError(f"optimized validation failed: {opt_val['errors'][:5]}")

    # Lower to executable programs
    baseline_field = lower_graph(baseline, "field")
    optimized_field = lower_graph(optimized, "field")
    optimized_grad = lower_graph(optimized, "gradient")
    baseline_grad_ir = serialize_ir(baseline, [baseline.roots["gradient"]])
    optimized_grad_ir = serialize_ir(optimized, [optimized.roots["gradient"]])
    baseline_field_ir = serialize_ir(baseline, [baseline.roots["field"]])
    optimized_field_ir = serialize_ir(optimized, [optimized.roots["field"]])

    baseline_field_nodes = len(baseline.reachable([baseline.roots["field"]]))
    optimized_field_nodes = len(optimized.reachable([optimized.roots["field"]]))
    optimized_grad_nodes = len(optimized.reachable([optimized.roots["gradient"]]))

    # Main field equivalence on random domain points
    rng = np.random.default_rng(SEED)
    domain_min = np.asarray(DOMAIN_MIN)
    domain_max = np.asarray(DOMAIN_MAX)
    pts_eq = rng.uniform(domain_min, domain_max, size=(100_000, 3))
    f_base = baseline_field.eval(pts_eq)
    f_opt = optimized_field.eval(pts_eq)
    diff = np.abs(f_base - f_opt)
    field_eq = {
        "samples": int(len(diff)),
        "seed": int(SEED),
        "max_abs": float(np.max(diff)),
        "rms": float(np.sqrt(np.mean(diff ** 2))),
        "mean_abs": float(np.mean(diff)),
        "nonfinite_count": int((~np.isfinite(f_base)).sum() + (~np.isfinite(f_opt)).sum()),
        "optimized_field_min": float(np.min(f_opt)),
        "optimized_field_max": float(np.max(f_opt)),
        "inside_fraction": float(np.mean(f_opt < 0.0)),
    }

    # Ray-found surface points from optimized field (baseline differs by ~1e-16)
    surf_pts, surf_info = _surface_points(optimized_field, n_rays=512, seed=SEED)
    fb_s = baseline_field.eval(surf_pts)
    fo_s = optimized_field.eval(surf_pts)
    go_s = optimized_grad.eval(surf_pts)
    g4_base_s = _tetra_normals(baseline_field, surf_pts, e=0.03)
    g_fd_s = _central_gradient(optimized_field, surf_pts, h=1e-5)
    surf_norm = np.linalg.norm(go_s, axis=-1)
    displacement = np.abs(fo_s) / np.maximum(surf_norm, 1e-9)
    surf_eq = {
        **surf_info,
        "surface_points": int(len(surf_pts)),
        "field_diff_max_abs": float(np.max(np.abs(fb_s - fo_s))),
        "field_diff_rms": float(np.sqrt(np.mean((fb_s - fo_s) ** 2))),
        "optimized_field_residual_max_abs": float(np.max(np.abs(fo_s))),
        "optimized_field_residual_rms": float(np.sqrt(np.mean(fo_s ** 2))),
        "displacement_mean": float(np.mean(displacement)),
        "displacement_rms": float(np.sqrt(np.mean(displacement ** 2))),
        "displacement_max": float(np.max(displacement)),
        "normal_angle_baseline_4tap_vs_optimized_analytic_deg": _angle_stats(g4_base_s, go_s),
    }

    # Derivative validation on random points + surface points
    rng_d = np.random.default_rng(SEED + 101)
    pts_d = rng_d.uniform(domain_min, domain_max, size=(2048, 3))
    ga_d = optimized_grad.eval(pts_d)
    gfd_d = _central_gradient(optimized_field, pts_d, h=1e-5)
    g4_d = _tetra_normals(optimized_field, pts_d, e=0.03)
    ga_s = go_s
    gfd_s = g_fd_s
    g4_s = _tetra_normals(optimized_field, surf_pts, e=0.03)
    deriv_metrics = {
        "reference": "central finite difference h=1e-5 on optimized field program; 4-tap is shader-matched tetrahedral e=0.03",
        "random_points": int(len(pts_d)),
        "surface_points": int(len(surf_pts)),
        "analytic_vs_central_random": {
            "angle": _angle_stats(ga_d, gfd_d),
            "vector": _vector_error_stats(ga_d, gfd_d),
        },
        "analytic_vs_central_surface": {
            "angle": _angle_stats(ga_s, gfd_s),
            "vector": _vector_error_stats(ga_s, gfd_s),
        },
        "four_tap_vs_central_random": {
            "angle": _angle_stats(g4_d, gfd_d),
            "vector": _vector_error_stats(g4_d, gfd_d),
        },
        "four_tap_vs_central_surface": {
            "angle": _angle_stats(g4_s, gfd_s),
            "vector": _vector_error_stats(g4_s, gfd_s),
        },
        "four_tap_vs_analytic_random": {
            "angle": _angle_stats(g4_d, ga_d),
        },
        "four_tap_vs_analytic_surface": {
            "angle": _angle_stats(g4_s, ga_s),
        },
    }

    # Timing benchmark
    rng_t = np.random.default_rng(SEED + 202)
    n_timing = 100_000
    pts_t = rng_t.uniform(domain_min, domain_max, size=(n_timing, 3))
    t_base = _bench(lambda: baseline_field.eval(pts_t), repeats=7, warmup=2)
    t_opt = _bench(lambda: optimized_field.eval(pts_t), repeats=7, warmup=2)
    t_grad = _bench(lambda: optimized_grad.eval(pts_t), repeats=7, warmup=2)
    t_4tap = _bench(lambda: _tetra_normals(optimized_field, pts_t, e=0.03), repeats=7, warmup=2)
    timing = {
        "point_count": n_timing,
        "seed": int(SEED + 202),
        "baseline_field": t_base,
        "optimized_field": t_opt,
        "analytic_gradient": t_grad,
        "four_tap_gradient": t_4tap,
        "field_speedup": float(t_base["median_ms"] / t_opt["median_ms"]),
        "gradient_speedup_vs_4tap": float(t_4tap["median_ms"] / t_grad["median_ms"]),
    }

    # Compile / IR / program metrics
    ir_metrics = {
        "baseline_module_nodes": len(baseline.nodes),
        "baseline_module_reachable_nodes": baseline_val["reachableNodeCount"],
        "optimized_module_nodes": len(optimized.nodes),
        "optimized_module_reachable_nodes": opt_val["reachableNodeCount"],
        "baseline_field_nodes": baseline_field_nodes,
        "optimized_field_nodes": optimized_field_nodes,
        "baseline_field_ir_bytes": len(baseline_field_ir),
        "optimized_field_ir_bytes": len(optimized_field_ir),
        "baseline_module_ir_bytes": baseline_unsaved_bytes,
        "optimized_module_ir_bytes": len(serialize_ir(optimized)),
        "optimized_gradient_nodes": optimized_grad_nodes,
        "optimized_gradient_ir_bytes": len(optimized_grad_ir),
        "baseline_gradient_node_present": "gradient" in [baseline.nodes[i].op for i in range(len(baseline.nodes))],
        "optimized_unresolved_gradient_nodes": 0 if opt_val["ok"] else 1,
        "baseline_validation": baseline_val,
        "optimized_validation": opt_val,
    }
    programs_metrics = {
        "baseline_field_instructions": baseline_field.instruction_count,
        "optimized_field_instructions": optimized_field.instruction_count,
        "baseline_field_program_bytes": baseline_field.encode_size(),
        "optimized_field_program_bytes": optimized_field.encode_size(),
        "optimized_gradient_instructions": optimized_grad.instruction_count,
        "optimized_gradient_program_bytes": optimized_grad.encode_size(),
        "baseline_field_op_histogram": baseline_field.op_histogram(),
        "optimized_field_op_histogram": optimized_field.op_histogram(),
        "optimized_gradient_op_histogram": optimized_grad.op_histogram(),
        "four_tap_effective_field_instructions": 4 * optimized_field.instruction_count,
        "four_tap_effective_field_program_bytes": 4 * optimized_field.encode_size(),
    }

    pass_summary = []
    for h in history:
        pass_summary.append({
            "pass": h["pass"],
            "duration_ms": h["duration_ms"],
            "nodes_in": h["nodes_in"],
            "nodes_out": h["nodes_out"],
            "stats": {k: v for k, v in h["stats"].items()
                      if k not in ("errors", "opHistogram", "typeCounts")},
        })

    metrics = {
        "source_mesh": {
            "path": "rabbit.obj",
            "stats": rabbit_stats,
            "role": "calibrates normalized domain [-0.5,0.5]^3 and rabbit-like component layout; not fit to mesh",
        },
        "model": model_meta,
        "ir": ir_metrics,
        "programs": programs_metrics,
        "pass_pipeline": pass_summary,
        "equivalence": {"field": field_eq, "surface": surf_eq},
        "derivative_validation": deriv_metrics,
        "timing": timing,
        "compile": {
            "build_model_ms": float(build_ms),
            "pass_pipeline_total_ms": float(pipeline_ms),
            "pass_count": len(history),
            "derivative_compilation_ms": float(sum(h["duration_ms"] for h in history
                                                  if h["pass"] == "derivative_compile")),
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "platform": platform.platform(),
            "cpu_model": _cpu_model(),
            "accelerator": "CPU NumPy only (prototype; no GPU/Vulkan execution)",
        },
    }

    # Plots need some arrays
    plot_data = {
        "field_diff_abs": diff,
        "surface_normal_angle_deg": _angles_deg(g4_base_s, go_s),
        "deriv_angles": {
            "analytic_vs_central_random": _angles_deg(ga_d, gfd_d),
            "analytic_vs_central_surface": _angles_deg(ga_s, gfd_s),
            "4tap_vs_central_random": _angles_deg(g4_d, gfd_d),
            "4tap_vs_central_surface": _angles_deg(g4_s, gfd_s),
        },
        "optimized_field_program": optimized_field,
    }
    figures_abs = _make_figures(fig_dir, history, metrics, plot_data)
    figures_rel = [os.path.relpath(p, REPO).replace(os.sep, "/") for p in figures_abs]

    limitations = [
        "Research prototype scope: Python/NumPy CPU implementation under tools/report_prototypes/compiler/; it does not modify or link the C++/Vulkan runtime and does not emit or read .sdfc v1.6 assets.",
        "The representative model is a rabbit-like analytical/hybrid expression graph calibrated to the normalized rabbit.obj bounding box, not a fitted reconstruction of the Stanford bunny mesh; therefore mesh-surface error is not claimed.",
        "Lowering targets a linear SSA register program with a NumPy vectorized interpreter, not FLDD type-14 bytecode or GLSL/SPIR-V; instruction/byte counts are prototype-specific and not directly comparable to GPU SASS/SPIR-V sizes.",
        "Passes are exact algebraic rewrites except for floating-point reordering in associative add/mul/union canonicalization (measured field max/RMS difference is reported), and derivative rules are subgradient/branch-selected at hard CSG/abs/min/max/fold seams rather than globally differentiable certificates.",
        "No e-graph equality saturation, representation selection/Pareto search, quantization, LOD hierarchy, content-addressed cache, or runtime shader JIT is implemented; the IR subset covers the prototype's analytical/hybrid nodes and derivative rules only.",
        "Timing is CPU NumPy interpreter time on one machine and includes Python/NumPy dispatch overhead; GPU occupancy/register pressure outcomes are not measured and must not be inferred.",
        "Derivative validation is empirical on sampled random and ray-found surface points against central finite differences (h=1e-5); it is not a formal proof, and hard CSG seams/medial axes have pointwise subgradient ambiguity.",
        "The 4-tap reference matches the shader's fixed tetrahedral e=0.03 stencil; its larger angular error reflects the wide stencil on small features and is expected to be geometry/scale-dependent.",
    ]

    notes = {
        "command": "PYTHONDONTWRITEBYTECODE=1 python3 tools/report_prototypes/compiler/run_prototype.py",
        "report": "docs/report/sdf_compiler_architecture.tex (MVC: typed hash-consed IR, pass manager, derivative compilation, lowering)",
        "status_detail": "measured prototype run; no existing source/report/web files modified",
        "ir_semantics": "typed immutable DAG; hash-consing via structural digests; deterministic JSON IR serialization and binary linear-program serialization",
        "passes": "validate, constant_fold, algebraic_simplify, canonicalize, cse/hash-consing, dce, forward-mode derivative/gradient compilation",
        "derivative_formula_notes": "analytic gradients generated as explicit arithmetic/vector IR nodes; hard min/max/union/subtract use active-branch weights; smooth union uses weights h,1-h from the polynomial smin definition; primitives include vectorized ellipsoid approximation gradient",
        "model_note": "rabbit-like analytical/hybrid model with duplicate folds/head transforms, k=0 smooth seam, duplicate/zero polynomial terms, redundant algebra, dead branch and unresolved gradient node as frontend input",
        "timing_note": "median of 7 timed evaluations after 2 warmups on the listed CPU; benchmark uses 100,000 random domain points",
        "surface_extraction": "512 random rays from an interior point, first interior-to-exterior zero crossing refined by 55 bisection iterations",
        "samples": {"equivalence_field_points": 100000, "derivative_random_points": 2048,
                    "surface_points": int(len(surf_pts)), "timing_points": n_timing},
    }

    output = {
        "report": "docs/report/sdf_compiler_architecture.tex",
        "algorithm": "SDF-IR MVC prototype: typed hash-consed DAG, constant folding/algebraic/canonicalization/CSE/DCE passes, forward-mode derivative compilation, linear-program lowering and NumPy evaluator",
        "status": "prototype_measured",
        "metrics": metrics,
        "notes": notes,
        "figures": figures_rel,
        "limitations": limitations,
    }
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, sort_keys=False)
        f.write("\n")

    # RESULTS.md
    md = _render_results_md(metrics, notes, figures_rel, limitations)
    with open(os.path.join(HERE, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write(md)

    runtime = time.perf_counter() - t_start
    # update runtime note in JSON notes without rewriting? add quick patch
    output["notes"]["runtime_sec"] = round(float(runtime), 3)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, sort_keys=False)
        f.write("\n")

    print("\n=== Prototype summary ===")
    print(f"field nodes: {baseline_field_nodes} -> {optimized_field_nodes}; "
          f"field instructions: {baseline_field.instruction_count} -> {optimized_field.instruction_count}; "
          f"field program bytes: {baseline_field.encode_size()} -> {optimized_field.encode_size()}")
    print(f"gradient instructions/bytes: {optimized_grad.instruction_count} / {optimized_grad.encode_size()}")
    print(f"field diff max={field_eq['max_abs']:.3e} rms={field_eq['rms']:.3e}")
    print(f"analytic vs central mean angle random={deriv_metrics['analytic_vs_central_random']['angle']['mean_deg']:.3e} deg, "
          f"surface={deriv_metrics['analytic_vs_central_surface']['angle']['mean_deg']:.3e} deg")
    print(f"4-tap vs central mean angle random={deriv_metrics['four_tap_vs_central_random']['angle']['mean_deg']:.3f} deg, "
          f"surface={deriv_metrics['four_tap_vs_central_surface']['angle']['mean_deg']:.3f} deg")
    print(f"timing: field {t_base['median_ms']:.2f} -> {t_opt['median_ms']:.2f} ms "
          f"({timing['field_speedup']:.2f}x); analytic grad {t_grad['median_ms']:.2f} ms vs "
          f"4-tap {t_4tap['median_ms']:.2f} ms ({timing['gradient_speedup_vs_4tap']:.2f}x)")
    print(f"runtime {runtime:.2f} s; figures: {len(figures_rel)}; JSON: {os.path.relpath(json_out, REPO)}")


def _render_results_md(metrics: Dict, notes: Dict, figures: List[str], limitations: List[str]) -> str:
    ir = metrics["ir"]
    pr = metrics["programs"]
    eqf = metrics["equivalence"]["field"]
    eqs = metrics["equivalence"]["surface"]
    dv = metrics["derivative_validation"]
    tm = metrics["timing"]
    comp = metrics["compile"]
    env = metrics["environment"]

    def ang(d, key="angle"):
        return d[key]

    lines = []
    lines.append("# SDF Compiler MVC Prototype — Results")
    lines.append("")
    lines.append("**Status:** measured research prototype (Python/NumPy CPU). "
                 "**Report:** `docs/report/sdf_compiler_architecture.tex` (MVC).")
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append("This directory contains a self-contained reproducible prototype of the report's minimum viable compiler path:")
    lines.append("")
    lines.append("- `sdf_ir.py`: typed immutable SDF-IR DAG with primitives (sphere, ellipsoid, capsule, plane), "
                 "inverse transforms (`translate`, `rotate_y`, `scale_point`, `fold_x`, `repeat`), hard/smooth CSG, "
                 "scalar/vector arithmetic, local polynomial (`poly`), parent/child `residual`, and `gradient` derivative "
                 "nodes; deterministic structural digests/hash-consing, per-node validity/derivative metadata and validation.")
    lines.append("- `passes.py`: real passes — constant folding, algebraic simplification/identities, canonicalization "
                 "(associative/commutative/idempotent flatten/sort/dedup, smooth-$k=0$ lowering, polynomial term fusion, "
                 "angle normalization), CSE/hash-consing rebuild, DCE, and forward-mode derivative/gradient compilation "
                 "(symbolic dual propagation over the DAG generating explicit vector/arithmetic IR).")
    lines.append("- `model.py`: representative rabbit-like analytical/hybrid model (body/head ellipsoids, rotated body, "
                 "eye sockets smoothed out of head, muzzle/tail spheres, mirrored ear/leg capsules via `fold_x`, cubic "
                 "polynomial residual, redundant transforms/algebra, dead debug branch and gradient node). It is "
                 "calibrated to the normalized bounds of `rabbit.obj` (not a mesh-fitted reconstruction).")
    lines.append("- `lower.py`: lowers IR to a linear SSA instruction program with deterministic binary encoding and a "
                 "vectorized NumPy executable evaluator; also matches the runtime's tetrahedral 4-tap finite-difference "
                 "normal stencil (`e=0.03`) for comparison.")
    lines.append("- `run_prototype.py`: builds baseline and optimized IR, runs passes, validates equivalence, derivative "
                 "accuracy (central finite differences `h=1e-5`), timing, and writes JSON/figures/this file.")
    lines.append("")
    lines.append("### Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("cd /home/hdlrocha/sdf-compression")
    lines.append(notes["command"])
    lines.append("```")
    lines.append("")
    lines.append("Runtime is a few seconds on CPU; outputs are `assets/prototypes/compiler_results.json`, "
                 "`docs/report/figures/prototypes/compiler_*.png` and this `RESULTS.md`.")
    lines.append("")
    lines.append("## Measured Results")
    lines.append("")
    lines.append("### IR / instruction / bytes")
    lines.append("")
    lines.append("| Metric | Baseline IR | Optimized IR | Change |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| Field-reachable IR nodes | {ir['baseline_field_nodes']} | {ir['optimized_field_nodes']} | "
                 f"-{100*(1-ir['optimized_field_nodes']/ir['baseline_field_nodes']):.1f}% |")
    lines.append(f"| Field instructions (lowered SSA) | {pr['baseline_field_instructions']} | "
                 f"{pr['optimized_field_instructions']} | -{100*(1-pr['optimized_field_instructions']/pr['baseline_field_instructions']):.1f}% |")
    lines.append(f"| Field IR serialized bytes | {ir['baseline_field_ir_bytes']} | {ir['optimized_field_ir_bytes']} | "
                 f"-{100*(1-ir['optimized_field_ir_bytes']/ir['baseline_field_ir_bytes']):.1f}% |")
    lines.append(f"| Field program binary bytes | {pr['baseline_field_program_bytes']} | "
                 f"{pr['optimized_field_program_bytes']} | -{100*(1-pr['optimized_field_program_bytes']/pr['baseline_field_program_bytes']):.1f}% |")
    lines.append(f"| Whole-module nodes (incl. dead/gradient) | {ir['baseline_module_nodes']} | "
                 f"{ir['optimized_module_nodes']} | derivative graph expanded explicitly |")
    lines.append(f"| Whole-module IR bytes | {ir['baseline_module_ir_bytes']} | "
                 f"{ir['optimized_module_ir_bytes']} | includes compiled gradient DAG |")
    lines.append("")
    ratio = tm["gradient_speedup_vs_4tap"]
    if ratio >= 1.0:
        timing_phrase = f"giving a measured **{ratio:.2f}x** latency speedup over 4-tap FD on this model/CPU"
    else:
        timing_phrase = (f"measured latency is near parity/slightly slower (**{ratio:.2f}x** vs 4-tap FD) in this "
                         f"CPU NumPy prototype despite much lower derivative error")
    lines.append(f"Derivative compilation replaced the single unresolved `gradient` node with an explicit analytic "
                 f"gradient program: **{pr['optimized_gradient_instructions']} instructions**, "
                 f"**{pr['optimized_gradient_program_bytes']} bytes**, {ir['optimized_gradient_nodes']} IR nodes. "
                 f"A 4-tap finite-difference normal requires 4 field evaluations "
                 f"(`4 x {pr['optimized_field_instructions']} = {pr['four_tap_effective_field_instructions']} field "
                 f"instructions`, `{pr['four_tap_effective_field_program_bytes']}` field-program bytes plus combination ops); "
                 f"the fused analytic gradient program is larger in instruction count but evaluates each primitive once "
                 f"and fuses value+gradient, {timing_phrase}.")
    lines.append("")
    lines.append("### Pass pipeline (selected evidence)")
    lines.append("")
    lines.append("| Pass | Nodes in | Nodes out | Key measured effect |")
    lines.append("|---|---:|---:|---|")
    skipped_noop = 0
    for p in metrics["pass_pipeline"]:
        if p["pass"] == "validate":
            continue
        st = p["stats"]
        bits = []
        for k in ("folded_total", "rewrites_total", "merged_duplicate_nodes",
                  "dead_nodes_removed", "gradient_nodes_replaced", "generated_derivative_nodes"):
            if k in st and st[k]:
                bits.append(f"{k}={st[k]}")
        if st.get("rewrite_breakdown"):
            bits.append("rules=" + ", ".join(f"{k}:{v}" for k, v in st["rewrite_breakdown"].items()))
        lines.append(f"| {p['pass']} | {p['nodes_in']} | {p['nodes_out']} | "
                     f"{'; '.join(bits) if bits else 'no change'} |")
    lines.append("")
    lines.append(f"Total pass pipeline: **{comp['pass_pipeline_total_ms']:.2f} ms** over {comp['pass_count']} passes "
                 f"(derivative compilation {comp['derivative_compilation_ms']:.2f} ms).")
    lines.append("")
    lines.append("### Field / surface equivalence (baseline vs optimized)")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Field samples | {eqf['samples']:,} random domain points (seed {eqf['seed']}) |")
    lines.append(f"| Field max abs difference | {eqf['max_abs']:.3e} |")
    lines.append(f"| Field RMS difference | {eqf['rms']:.3e} |")
    lines.append(f"| Field mean abs difference | {eqf['mean_abs']:.3e} |")
    lines.append(f"| Non-finite evaluations | {eqf['nonfinite_count']} |")
    lines.append(f"| Ray-found surface points | {eqs['surface_points']} / {eqs['rays_total']} rays |")
    lines.append(f"| Surface field diff max / RMS | {eqs['field_diff_max_abs']:.3e} / {eqs['field_diff_rms']:.3e} |")
    lines.append(f"| Surface optimized residual max / RMS | {eqs['optimized_field_residual_max_abs']:.3e} / {eqs['optimized_field_residual_rms']:.3e} |")
    lines.append(f"| Surface displacement estimate mean / RMS / max | {eqs['displacement_mean']:.3e} / {eqs['displacement_rms']:.3e} / {eqs['displacement_max']:.3e} |")
    a = eqs["normal_angle_baseline_4tap_vs_optimized_analytic_deg"]
    lines.append(f"| Normal angle baseline 4-tap vs optimized analytic mean / median / p95 / max | "
                 f"{a.get('mean_deg', float('nan')):.3f}° / {a.get('median_deg', float('nan')):.3f}° / "
                 f"{a.get('p95_deg', float('nan')):.3f}° / {a.get('max_deg', float('nan')):.3f}° |")
    lines.append("")
    lines.append("### Derivative validation vs central finite differences (`h=1e-5`)")
    lines.append("")
    lines.append("| Comparison | Mean ° | Median ° | p95 ° | Max ° | Gradient max abs comp err | Non-finite |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for label, key in [
        ("Analytic vs central FD — random (2048)", "analytic_vs_central_random"),
        ("Analytic vs central FD — surface (512)", "analytic_vs_central_surface"),
        ("4-tap (`e=0.03`) vs central FD — random", "four_tap_vs_central_random"),
        ("4-tap (`e=0.03`) vs central FD — surface", "four_tap_vs_central_surface"),
    ]:
        item = dv[key]
        aa = item["angle"]
        vv = item["vector"]
        lines.append(f"| {label} | {aa.get('mean_deg', float('nan')):.4g} | {aa.get('median_deg', float('nan')):.4g} | "
                     f"{aa.get('p95_deg', float('nan')):.4g} | {aa.get('max_deg', float('nan')):.4g} | "
                     f"{vv['component_abs_max']:.3e} | {aa.get('nonfinite_count', vv['nonfinite_count'])} |")
    lines.append("")
    lines.append("Derivative compilation is validated against high-accuracy central differences and is "
                 "orders of magnitude closer to the reference than the fixed wide 4-tap stencil on this model.")
    lines.append("")
    lines.append("### Evaluation time (CPU NumPy, 100,000 points, median of 7)")
    lines.append("")
    lines.append("| Program | Median ms | µs / point | Speedup |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| Baseline field | {tm['baseline_field']['median_ms']:.3f} | "
                 f"{tm['baseline_field']['median_ms']*1000/tm['point_count']:.3g} | 1.00x |")
    lines.append(f"| Optimized field | {tm['optimized_field']['median_ms']:.3f} | "
                 f"{tm['optimized_field']['median_ms']*1000/tm['point_count']:.3g} | {tm['field_speedup']:.2f}x |")
    lines.append(f"| Optimized analytic gradient | {tm['analytic_gradient']['median_ms']:.3f} | "
                 f"{tm['analytic_gradient']['median_ms']*1000/tm['point_count']:.3g} | "
                 f"{tm['gradient_speedup_vs_4tap']:.2f}x vs 4-tap |")
    lines.append(f"| 4-tap finite-difference gradient | {tm['four_tap_gradient']['median_ms']:.3f} | "
                 f"{tm['four_tap_gradient']['median_ms']*1000/tm['point_count']:.3g} | 1.00x baseline for gradient |")
    lines.append("")
    lines.append(f"Environment: Python {env['python']}, NumPy {env['numpy']}, Matplotlib {env['matplotlib']}, "
                 f"CPU `{env['cpu_model']}`, {env['platform']}. No GPU execution was performed.")
    lines.append("")
    lines.append("## Figures")
    lines.append("")
    for fig in figures:
        lines.append(f"- `{fig}`")
    lines.append("")
    lines.append("## Limitations / prototype scope")
    lines.append("")
    for lim in limitations:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
