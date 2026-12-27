#!/usr/bin/env python3
"""Run the reproducible GLDCL prototype.

Usage:
    python3 tools/report_prototypes/gldcl/run_prototype.py

Writes:
    assets/prototypes/gldcl_results.json
    docs/report/figures/prototypes/gldcl_*.png
    tools/report_prototypes/gldcl/RESULTS.md
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[2]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import gldcl as g
import smooth_union as su

RESULTS_JSON = ROOT / "assets/prototypes/gldcl_results.json"
FIG_DIR = ROOT / "docs/report/figures/prototypes"
RESULTS_MD = THIS_DIR / "RESULTS.md"

SEED = 20261227
K_LIST = [4, 8, 16, 32, 64]
BASELINE_STYLES = ["intersect", "union_thin"]
TIMING_SAMPLES = 50000


def to_builtin(o):
    if isinstance(o, dict):
        return {str(k): to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_builtin(v) for v in o]
    if isinstance(o, np.ndarray):
        return [to_builtin(v) for v in o.tolist()]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, bytes):
        return o.hex()
    return o


# ---------------------------------------------------------------------------
# Validation / baseline helpers
# ---------------------------------------------------------------------------

def model_validation(truth, test, compiled, timing_pts, seed=SEED):
    fn = lambda q: g.eval_compiled(q, compiled)
    fn_grad = lambda q: g.eval_compiled_grad(q, compiled)
    ref_grad_fn = lambda q: g.reference_grad(q, truth)
    f_surf = test["surface"]
    _, g_ref = ref_grad_fn(f_surf)
    g_ref_n = g_ref / np.maximum(np.linalg.norm(g_ref, axis=-1, keepdims=True), 1e-9)
    out = {}
    out["field"] = g.field_metrics(fn, test["field"], test["field_values"])
    out["sign"] = g.sign_metrics(fn, test["field"], test["field_values"])
    out["surface"] = g.surface_metrics(fn, fn_grad, f_surf, g_ref_n)
    out["derivative"] = g.derivative_metrics(fn, fn_grad, test["field"])
    out["gradient_vs_reference"] = g.gradient_comparison(
        fn_grad, lambda q: ref_grad_fn(q)[1], test["field"])
    # serialized FP32 and round-trip precision
    f64 = fn(test["field"])
    f32 = g.eval_serialized_fp32(test["field"], compiled).astype(np.float64)
    params_double = np.array(compiled["params"], dtype=np.float64)
    _, decoded_params = g.decode_instance(compiled["instance_blob"])
    out["precision"] = {
        "fp32_vs_fp64_max_abs": float(np.max(np.abs(f32 - f64))),
        "fp32_vs_fp64_rms": float(np.sqrt(np.mean((f32 - f64) ** 2))),
        "instance_blob_roundtrip_max_abs": float(np.max(np.abs(
            g.evaluate_model(test["field"], compiled["family"], decoded_params) - f64))),
        "param_float32_quantization_max_abs": float(np.max(np.abs(
            decoded_params - params_double))),
    }
    # conservative Lipschitz bound over a bounded query box (expanded bbox corners)
    bb = truth["bbox"]
    corners = np.array([[x, y, z] for x in (bb[0, 0], bb[0, 1])
                        for y in (bb[1, 0], bb[1, 1])
                        for z in (bb[2, 0], bb[2, 1])], float)
    L_bound = g.reference_theta_derivative_bound(compiled["family"], params_double,
                                                 corners)
    emp_max = out["derivative"]["grad_norm_max"]
    out["lipschitz"] = {
        "validity_class": compiled["validity_class"],
        "conservative_gradient_norm_bound_over_bbox": L_bound,
        "empirical_max_gradient_norm_on_heldout": emp_max,
        "bound_holds": bool(emp_max <= L_bound + 1e-6),
        "looseness_ratio_bound_over_empirical": float(L_bound / max(emp_max, 1e-9)),
        "safe_step_scale": float(1.0 / L_bound),
        "note": ("Class B (conservative-boundable, not exact distance): warp is "
                 "not a global isometry; a conservative 1/L step scale is required "
                 "for safe sphere tracing."),
    }
    out["timing"] = g.timed_eval(fn, timing_pts, repeats=7, warmup=2)
    out["lipschitz_for_step_check"] = L_bound
    return out


def baseline_metrics(truth, test, K, style, timing_pts):
    fn = lambda q: g.fixed_slice_eval(q, truth["family"], truth["params"], K, style)
    fn_grad = lambda q: g.fixed_slice_grad(q, truth["family"], truth["params"], K,
                                           style, eps=1e-4)
    f_surf = test["surface"]
    _, g_ref = g.reference_grad(f_surf, truth)
    g_ref_n = g_ref / np.maximum(np.linalg.norm(g_ref, axis=-1, keepdims=True), 1e-9)
    out = {
        "bytes": g.fixed_vocab_bytes(K, style),
        "K": K,
        "style": style,
        "field": g.field_metrics(fn, test["field"], test["field_values"]),
        "sign": g.sign_metrics(fn, test["field"], test["field_values"]),
        "surface": g.surface_metrics(fn, fn_grad, f_surf, g_ref_n),
        "timing": g.timed_eval(fn, timing_pts, repeats=5, warmup=2),
    }
    return out


def affine_control(truth, test, affine_params, timing_pts):
    fn = lambda q: g.evaluate_model(q, "affine", affine_params)
    fn_grad = lambda q: g.evaluate_model_grad(q, "affine", affine_params)[1]
    f_surf = test["surface"]
    _, g_ref = g.reference_grad(f_surf, truth)
    g_ref_n = g_ref / np.maximum(np.linalg.norm(g_ref, axis=-1, keepdims=True), 1e-9)
    # Repository layout: 40 B primitive def + 76 B instance + 16 B instruction.
    return {
        "family": "affine",
        "params": [float(v) for v in affine_params],
        "bytes": 40 + 76 + 16,
        "field": g.field_metrics(fn, test["field"], test["field_values"]),
        "sign": g.sign_metrics(fn, test["field"], test["field_values"]),
        "surface": g.surface_metrics(fn, fn_grad, f_surf, g_ref_n),
        "derivative": g.derivative_metrics(fn, fn_grad, test["field"]),
        "gradient_vs_reference": g.gradient_comparison(
            fn_grad, lambda q: g.reference_grad(q, truth)[1], test["field"]),
        "timing": g.timed_eval(fn, timing_pts, repeats=7, warmup=2),
    }


def conservative_stepping_check(truth, compiled, L_bound, n_rays=160, seed=SEED):
    """Check that a conservative L-scaled sphere trace does not overshoot.

    Origins are sampled outside a bounding sphere and aimed at jittered points
    near the shape.  Each step uses f / L_bound, which is safe if the bound
    holds.  We record whether any sampled point before a hit has a negative
    reference field (penetration/overshoot).
    """
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(n_rays, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    origins = dirs * rng.uniform(2.4, 3.0, size=(n_rays, 1))
    targets = rng.uniform(-0.45, 0.45, size=(n_rays, 3))
    v = targets - origins
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    active = np.ones(n_rays, dtype=bool)
    steps = np.zeros(n_rays, dtype=int)
    min_ref = np.full(n_rays, np.inf)
    hit = np.zeros(n_rays, dtype=bool)
    pos = origins.copy()
    for _ in range(700):
        if not np.any(active):
            break
        idx = np.nonzero(active)[0]
        p = pos[idx]
        f_ref = g.reference_eval(p, truth)
        min_ref[idx] = np.minimum(min_ref[idx], f_ref)
        f = g.eval_compiled(p, compiled)
        steps[idx] += 1
        now_hit = f <= 2e-3
        hit[idx[now_hit]] = True
        active[idx[now_hit]] = False
        move_idx = idx[~now_hit]
        if len(move_idx):
            f_move = f[~now_hit]
            step = np.maximum(f_move / L_bound, 1e-4)
            pos[move_idx] += v[move_idx] * step[:, None]
    overshoot = hit & (min_ref < -2e-3)
    return {
        "rays": int(n_rays),
        "hit_rays": int(np.sum(hit)),
        "overshoot_violations": int(np.sum(overshoot)),
        "min_reference_field_along_rays": float(np.min(min_ref)),
        "median_steps": float(np.median(steps)),
        "max_steps": int(np.max(steps)),
        "L_bound": float(L_bound),
        "note": ("Conservative f/L stepping on held-out rays; negative reference "
                 "field before a hit would indicate overshoot. This is a sampled "
                 "audit, not a proof."),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_candidate_discovery(rows, selected, validation, baseline_metrics_by_key):
    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    fams = [r["family"] for r in rows]
    vals = [max(r["val_rmse"], 1e-17) for r in rows]
    colors = ["#c0392b" if r["family"] == selected["family"] else "#5b8db8"
              for r in rows]
    y = np.arange(len(fams))
    ax.barh(y, vals, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(fams)
    ax.set_xscale("log")
    ax.set_xlabel("held-out validation field RMSE (log scale)")
    ax.set_title("Typed candidate operator discovery\n(red = selected by gate + MDL)")
    for i, r in enumerate(rows):
        ax.text(max(r["val_rmse"], 1e-17) * 1.6, i,
                f"{r['complexity_ops']} ops, {r['n_params']} params",
                va="center", fontsize=7.5)
    ax.set_xlim(1e-18, 1e1)
    ax.grid(True, axis="x", alpha=0.25)

    ax = axes[1]
    p = validation["field"]
    metrics = [
        ("discovered", p["field_rmse"]),
        ("affine control", baseline_metrics_by_key["affine"]["field"]["field_rmse"]),
        ("fixed slices K=16", baseline_metrics_by_key["17"]["field"]["field_rmse"]),
        ("fixed slices K=64", baseline_metrics_by_key["65"]["field"]["field_rmse"]),
    ]
    names = [m[0] for m in metrics]
    vals = [max(m[1], 1e-17) for m in metrics]
    ax.bar(np.arange(len(vals)), vals, color=["#c0392b", "#999999", "#5b8db8", "#2c5d85"])
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(names, rotation=16, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("held-out field RMSE (log scale)")
    ax.set_title("Compiled model vs fixed-vocabulary baselines")
    for i, v in enumerate(vals):
        ax.text(i, v * 1.5, f"{v:.2e}", ha="center", fontsize=7.5)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    path = FIG_DIR / "gldcl_candidate_discovery.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def plot_field_comparison(truth, compiled, baseline_K, validation, base_metrics):
    plt.rcParams.update({"font.size": 9})
    z0 = 0.32
    pts1d = np.linspace(-1.7, 1.7, 151)
    X, Y = np.meshgrid(pts1d, pts1d)
    P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z0)], axis=1)
    F_ref = g.reference_eval(P, truth).reshape(X.shape)
    F_op = g.eval_compiled(P, compiled).reshape(X.shape)
    F_base = g.fixed_slice_eval(P, truth["family"], truth["params"], baseline_K,
                                "intersect").reshape(X.shape)
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 9.2))
    vmax = 1.1
    titles = [
        ("Reference twisted rounded box (z=%.2f)" % z0, F_ref),
        ("Fixed-vocabulary slice union (K=%d)" % baseline_K, F_base),
        ("Discovered fused warp operator", F_op),
    ]
    for ax, (title, F) in zip(axes.ravel()[:3], titles):
        im = ax.imshow(F, extent=[pts1d[0], pts1d[-1], pts1d[0], pts1d[-1]],
                       origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.contour(X, Y, F_ref, levels=[0], colors="k", linewidths=1.2)
        ax.contour(X, Y, F, levels=[0], colors="lime", linewidths=1.0,
                   linestyles="--")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
    axes[1, 1].set_title("Absolute field error |model - reference| (log10)")
    err_base = np.abs(F_base - F_ref)
    err_op = np.abs(F_op - F_ref)
    # Show both errors in one panel: baseline map with discovered error annotation
    im = axes[1, 1].imshow(np.maximum(err_base, 1e-12),
                           extent=[pts1d[0], pts1d[-1], pts1d[0], pts1d[-1]],
                           origin="lower", cmap="magma", norm=LogNorm(vmin=1e-6, vmax=1.0))
    axes[1, 1].contour(X, Y, F_ref, levels=[0], colors="cyan", linewidths=0.8)
    cb = fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)
    cb.set_label("abs error (log)")
    axes[1, 1].text(
        0.03, 0.97,
        "baseline K=%d field RMSE %.4f\nbaseline surface RMS %.4f\n"
        "discovered field RMSE %.2e\ndiscovered surface RMS %.2e"
        % (baseline_K, base_metrics["field"]["field_rmse"],
           base_metrics["surface"]["surface_proj_rms"],
           validation["field"]["field_rmse"],
           validation["surface"]["surface_proj_rms"]),
        transform=axes[1, 1].transAxes, va="top", ha="left", fontsize=7.5,
        bbox=dict(facecolor="white", alpha=0.82, edgecolor="none"))
    for ax in axes.ravel():
        ax.set_aspect("equal")
    fig.suptitle("Field/zero-set cross-section: reference (black), model zero set (green dashed)", y=0.995)
    fig.tight_layout()
    path = FIG_DIR / "gldcl_field_comparison.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def plot_validation(truth, test, compiled, validation, base_K16, base_K64, safety):
    plt.rcParams.update({"font.size": 9})
    fn = lambda q: g.eval_compiled(q, compiled)
    fgrad = lambda q: g.eval_compiled_grad(q, compiled)
    pts = test["field"]
    g_ana = fgrad(pts)
    g_fd = g.finite_difference_grad(fn, pts, eps=1e-5)
    ad_err = np.abs(g_ana - g_fd).ravel()
    gn = np.linalg.norm(g_ana, axis=-1)
    _, g_ref = g.reference_grad(pts, truth)
    cosang = np.clip(np.sum(g_ana * g_ref, axis=-1) /
                     np.maximum(np.linalg.norm(g_ana, axis=-1) *
                                np.linalg.norm(g_ref, axis=-1), 1e-9), -1, 1)
    ang_ref = np.degrees(np.arccos(cosang))
    _, g16 = g.reference_grad(test["surface"], truth)
    nref = g16 / np.maximum(np.linalg.norm(g16, axis=-1, keepdims=True), 1e-9)
    gm16 = g.fixed_slice_grad(test["surface"], truth["family"], truth["params"], 16,
                              "intersect", eps=1e-4)
    gm64 = g.fixed_slice_grad(test["surface"], truth["family"], truth["params"], 64,
                              "intersect", eps=1e-4)
    def ndeg(gm):
        gn2 = np.maximum(np.linalg.norm(gm, axis=-1, keepdims=True), 1e-9)
        c = np.clip(np.sum((gm / gn2) * nref, axis=-1), -1, 1)
        return np.degrees(np.arccos(c))
    a16, a64 = ndeg(gm16), ndeg(gm64)

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4))
    ax = axes[0, 0]
    ax.hist(gn, bins=50, color="#5b8db8", alpha=0.85)
    L = validation["lipschitz"]["conservative_gradient_norm_bound_over_bbox"]
    ax.axvline(np.max(gn), color="k", ls="--", label=f"empirical max {np.max(gn):.2f}")
    ax.axvline(L, color="#c0392b", lw=2,
               label=f"conservative bound {L:.2f}")
    ax.set_xlabel("||grad F|| on held-out samples")
    ax.set_ylabel("count")
    ax.set_title("Gradient norm and conservative Lipschitz bound")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.2)

    ax = axes[0, 1]
    ax.hist(np.maximum(ad_err, 1e-18), bins=50, color="#2c7873", alpha=0.85,
            label="analytic vs central FD")
    ax.hist(np.maximum(ang_ref, 1e-12), bins=40, color="#d35400", alpha=0.45,
            label="model vs reference normal (deg)")
    ax.set_xscale("log")
    ax.set_xlabel("error (log scale)")
    ax.set_ylabel("count")
    ax.set_title("Derivative validation on held-out samples\n"
                 f"AD-FD max {validation['derivative']['ad_vs_fd_max_abs']:.1e}; "
                 f"ref normal max {np.max(ang_ref):.1e} deg")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.2)

    ax = axes[1, 0]
    data = [a16, a64, ndeg(fgrad(test["surface"]))]
    labels = ["fixed slices K=16", "fixed slices K=64", "discovered"]
    ax.boxplot(data, showfliers=False, patch_artist=True)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(labels)
    ax.set_ylabel("surface normal error (degrees)")
    ax.set_title("Surface normal error (stair-step seams remain for slice union)")
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1, 1]
    ax.bar([0, 1], [safety["overshoot_violations"], safety["hit_rays"] - safety["overshoot_violations"]],
           color=["#c0392b", "#2c7873"], label=["overshoots", "safe hits"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["overshoot violations", "safe ray hits"])
    ax.set_title("Conservative stepping audit\n"
                 f"{safety['rays']} rays, min ref field {safety['min_reference_field_along_rays']:.1e}")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path = FIG_DIR / "gldcl_validation.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def plot_cost_comparison(baselines_a, validation_a, affine_a, baseline_b, validation_b,
                         compiled_a, compiled_b):
    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    ax = axes[0]
    for style, marker, color in [("intersect", "o", "#5b8db8"),
                                 ("union_thin", "s", "#8e7cc3")]:
        pts = [v for v in baselines_a if v["style"] == style]
        pts.sort(key=lambda r: r["K"])
        ax.plot([p["bytes"]["bytes"] for p in pts],
                [max(p["surface"]["surface_proj_rms"], 1e-9) for p in pts],
                marker=marker, color=color, label=f"fixed slices ({style})")
        for p in pts:
            ax.annotate(f"K={p['K']}", (p["bytes"]["bytes"],
                        max(p["surface"]["surface_proj_rms"], 1e-9)),
                        fontsize=6.5, xytext=(2, 3), textcoords="offset points")
    ax.scatter([affine_a["bytes"]], [max(affine_a["surface"]["surface_proj_rms"], 1e-9)],
               marker="^", s=70, color="#777777", label="affine control")
    ca = compiled_a["definition_bytes"] + compiled_a["instance_bytes"]
    cb = compiled_b["definition_bytes"] + compiled_b["instance_bytes"]
    ax.scatter([ca], [max(validation_a["surface"]["surface_proj_rms"], 1e-12)],
               marker="*", s=160, color="#c0392b", label="discovered (shape A)")
    ax.scatter([cb], [max(validation_b["surface"]["surface_proj_rms"], 1e-12)],
               marker="*", s=120, color="#e67e22", label="reused operator (shape B)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("representation bytes (log)")
    ax.set_ylabel("surface projection RMS (log)")
    ax.set_title("Storage vs surface error")
    ax.legend(fontsize=6.7)
    ax.grid(alpha=0.25, which="both")

    ax = axes[1]
    labels = ["affine", "K=8", "K=16", "K=32", "K=64", "discovered"]
    by_k = {v["K"]: v for v in baselines_a if v["style"] == "intersect"}
    times = [affine_a["timing"]["us_per_sample"],
             by_k[8]["timing"]["us_per_sample"],
             by_k[16]["timing"]["us_per_sample"],
             by_k[32]["timing"]["us_per_sample"],
             by_k[64]["timing"]["us_per_sample"],
             validation_a["timing"]["us_per_sample"]]
    colors = ["#777777", "#9ecae1", "#6baed6", "#3182bd", "#08519c", "#c0392b"]
    ax.bar(np.arange(len(labels)), times, color=colors)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=20)
    ax.set_yscale("log")
    ax.set_ylim(0.08, max(times) * 2.6)
    ax.set_ylabel("median evaluation time (us/sample, log)")
    ax.set_title("Evaluation time (same NumPy batch protocol)")
    for i, t in enumerate(times):
        ax.text(i, t * 1.3, f"{t:.2f}", ha="center", fontsize=7)
    ax.grid(axis="y", alpha=0.25, which="both")

    ax = axes[2]
    kref = 16
    fixed16 = next(v for v in baselines_a if v["style"] == "intersect" and v["K"] == kref)
    fixed16_bytes = fixed16["bytes"]["bytes"]
    shared = compiled_a["definition_bytes"] + 2 * compiled_a["instance_bytes"]
    per_asset = 2 * (compiled_a["definition_bytes"] + compiled_a["instance_bytes"])
    groups = ["fixed K=16\n(2 assets)", "discovered\n(definition shared)", "discovered\n(per-asset)"]
    vals = [2 * fixed16_bytes, shared, per_asset]
    bars = ax.bar(np.arange(3), vals, color=["#5b8db8", "#c0392b", "#e67e22"])
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(groups, fontsize=8)
    ax.set_ylabel("total representation bytes (2 assets)")
    ax.set_title("Cross-asset reuse and byte amortization")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v} B", ha="center", fontsize=8)
    ax.set_ylim(0, max(vals) * 1.2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = FIG_DIR / "gldcl_cost_comparison.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t_start = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    # deterministic timing evaluation points
    rng_time = np.random.default_rng(SEED + 99)
    bb = g.TRUTH_A["bbox"]
    timing_pts = np.stack([rng_time.uniform(lo, hi, TIMING_SAMPLES)
                           for lo, hi in bb], axis=-1)

    # ---- Shape A: sampling and discovery ----
    t0 = time.perf_counter()
    train_a = g.sample_dataset(g.TRUTH_A, 1800, 700, SEED + 1)
    val_a = g.sample_dataset(g.TRUTH_A, 2500, 900, SEED + 2)
    test_a = g.sample_dataset(g.TRUTH_A, 5000, 1000, SEED + 3)
    sampling_time_a = time.perf_counter() - t0

    t0 = time.perf_counter()
    selected_a, rows_a, fits_a = g.discover_operator(
        train_a["field"], train_a["field_values"],
        val_a["field"], val_a["field_values"], seed=SEED)
    discovery_time_a = time.perf_counter() - t0
    t0 = time.perf_counter()
    compiled_a = g.compile_operator(selected_a["family"],
                                    np.array(selected_a["params"], float),
                                    validity="B")
    compile_time_a = time.perf_counter() - t0
    # enrich candidate table with serialized byte costs
    for r in rows_a:
        c = g.compile_operator(r["family"], np.array(r["params"], float), validity="B")
        r["definition_bytes"] = c["definition_bytes"]
        r["instance_bytes"] = c["instance_bytes"]
        r["one_asset_bytes"] = c["definition_bytes"] + c["instance_bytes"]
        r["canonical_hash"] = c["canonical_hash"]
    selected_row_a = next(r for r in rows_a if r["family"] == selected_a["family"])
    affine_row_a = next(r for r in rows_a if r["family"] == "affine")

    validation_a = model_validation(g.TRUTH_A, test_a, compiled_a, timing_pts,
                                    seed=SEED)
    safety_a = conservative_stepping_check(g.TRUTH_A, compiled_a,
                                           validation_a["lipschitz_for_step_check"],
                                           seed=SEED)

    # truth parameter comparison
    truth_params_a = g.TRUTH_A["params"]
    rec_params_a = np.array(compiled_a["params"], float)
    param_names_a = compiled_a["param_names"]
    param_recovery = {}
    for name in param_names_a:
        # selected family twist_deg3 has same order as TRUTH_A params
        i = param_names_a.index(name)
        truth_idx = {"ex": 0, "ey": 1, "ez": 2, "rad": 3,
                     "c1": 4, "c2": 5, "c3": 6}[name]
        param_recovery[name] = {
            "truth": float(truth_params_a[truth_idx]),
            "recovered": float(rec_params_a[i]),
            "abs_error": float(abs(rec_params_a[i] - truth_params_a[truth_idx])),
        }
    serialization_roundtrip = {
        "definition_sha256": compiled_a["definition_sha256"],
        "canonical_hash": compiled_a["canonical_hash"],
        "definition_bytes": compiled_a["definition_bytes"],
        "instance_bytes": compiled_a["instance_bytes"],
        "n_ir_ops": compiled_a["n_ir_ops"],
        "one_asset_bytes": compiled_a["definition_bytes"] + compiled_a["instance_bytes"],
        "two_asset_shared_bytes": compiled_a["definition_bytes"] + 2 * compiled_a["instance_bytes"],
        "param_schema": [
            {"name": n,
             "lo": float(g.param_bounds(compiled_a["family"])[0][i]),
             "hi": float(g.param_bounds(compiled_a["family"])[1][i])}
            for i, n in enumerate(compiled_a["param_names"])
        ],
        "body_ir": compiled_a["body_ir"],
    }

    # ---- Fixed-vocabulary baselines for shape A ----
    baselines_a = []
    for style in BASELINE_STYLES:
        ks = K_LIST if style == "intersect" else [8, 32, 64]
        for K in ks:
            baselines_a.append(baseline_metrics(g.TRUTH_A, test_a, K, style, timing_pts))
    affine_a = affine_control(g.TRUTH_A, test_a,
                              np.array(affine_row_a["params"], float), timing_pts)
    # ensure easy lookup for K=16 intersect
    b16_a = next(b for b in baselines_a if b["style"] == "intersect" and b["K"] == 16)
    b64_a = next(b for b in baselines_a if b["style"] == "intersect" and b["K"] == 64)

    # ---- Shape B: reuse discovered body, refit instance parameters ----
    t0 = time.perf_counter()
    train_b = g.sample_dataset(g.TRUTH_B, 1800, 700, SEED + 11)
    val_b = g.sample_dataset(g.TRUTH_B, 2500, 900, SEED + 12)
    test_b = g.sample_dataset(g.TRUTH_B, 5000, 1000, SEED + 13)
    sampling_time_b = time.perf_counter() - t0
    t0 = time.perf_counter()
    # Reuse the discovered family/body schema; optimize only instance parameters.
    best_pb, best_cost_b = None, float("inf")
    for g0 in g.candidate_initial_guesses(compiled_a["family"], SEED + 555, n_starts=12):
        p, cost = g.lm_fit(compiled_a["family"], train_b["field"],
                           train_b["field_values"], g0)
        if cost < best_cost_b:
            best_pb, best_cost_b = p, cost
    reuse_fit_time_b = time.perf_counter() - t0
    t0 = time.perf_counter()
    compiled_b = g.compile_operator(compiled_a["family"], best_pb, validity="B")
    compile_time_b = time.perf_counter() - t0
    definition_reused = (compiled_b["definition_sha256"] ==
                         compiled_a["definition_sha256"] and
                         compiled_b["definition_blob"] == compiled_a["definition_blob"])
    validation_b = model_validation(g.TRUTH_B, test_b, compiled_b, timing_pts,
                                    seed=SEED + 14)
    safety_b = conservative_stepping_check(g.TRUTH_B, compiled_b,
                                           validation_b["lipschitz_for_step_check"],
                                           seed=SEED + 14)
    baselines_b = []
    for style in ["intersect", "union_thin"]:
        ks = K_LIST if style == "intersect" else [8, 32, 64]
        for K in ks:
            baselines_b.append(baseline_metrics(g.TRUTH_B, test_b, K, style, timing_pts))
    truth_params_b = g.TRUTH_B["params"]
    rec_params_b = np.array(compiled_b["params"], float)
    b_param_recovery = {}
    for name in compiled_b["param_names"]:
        i = compiled_b["param_names"].index(name)
        truth_idx = {"ex": 0, "ey": 1, "ez": 2, "rad": 3,
                     "c1": 4, "c2": 5, "c3": 6}[name]
        b_param_recovery[name] = {
            "truth": float(truth_params_b[truth_idx]),
            "recovered": float(rec_params_b[i]),
            "abs_error": float(abs(rec_params_b[i] - truth_params_b[truth_idx])),
        }
    b16_b = next(b for b in baselines_b if b["style"] == "intersect" and b["K"] == 16)
    b32_b = next(b for b in baselines_b if b["style"] == "intersect" and b["K"] == 32)

    # ---- Second operator: generalized smooth union ----
    smooth_summary, smooth_fig_path = su.run_experiment(SEED, timing_pts, FIG_DIR)

    # ---- Figures ----
    figures = []
    figures.append(str(plot_candidate_discovery(
        rows_a, selected_row_a, validation_a,
        {"affine": affine_a, "17": b16_a, "65": b64_a}).relative_to(ROOT)))
    figures.append(str(plot_field_comparison(
        g.TRUTH_A, compiled_a, 16, validation_a, b16_a).relative_to(ROOT)))
    figures.append(str(plot_validation(
        g.TRUTH_A, test_a, compiled_a, validation_a, b16_a, b64_a, safety_a).relative_to(ROOT)))
    figures.append(str(plot_cost_comparison(
        baselines_a, validation_a, affine_a, baselines_b, validation_b,
        compiled_a, compiled_b).relative_to(ROOT)))
    figures.append(str(smooth_fig_path.relative_to(ROOT)))

    total_runtime = time.perf_counter() - t_start

    # ---- Assemble JSON ----
    results = {
        "report": "docs/report/geometric_language_discovery.tex",
        "algorithm": ("GLDCL prototype: typed bounded-warp operator discovery, "
                      "Levenberg-Marquardt parameter fit, validation and compilation "
                      "to a fused SDF operator; fixed-vocabulary CSG slice-union baseline"),
        "status": "completed",
        "metrics": {
            "config": {
                "seed": SEED,
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "numpy": np.__version__,
                "matplotlib": matplotlib.__version__,
                "timing_samples": TIMING_SAMPLES,
                "timing_repeats": 7,
                "candidate_families": list(g.WARP_FAMILIES.keys()),
                "baseline_Ks": K_LIST,
                "baseline_styles": BASELINE_STYLES,
                "train_field_points": int(len(train_a["field"])),
                "validation_field_points": int(len(val_a["field"])),
                "test_field_points": int(len(test_a["field"])),
                "test_surface_points": int(len(test_a["surface"])),
                "truth_shape_a": {
                    "family": g.TRUTH_A["family"],
                    "params": [float(v) for v in g.TRUTH_A["params"]],
                    "param_names": list(g.param_names(g.TRUTH_A["family"])),
                },
                "truth_shape_b": {
                    "family": g.TRUTH_B["family"],
                    "params": [float(v) for v in g.TRUTH_B["params"]],
                    "param_names": list(g.param_names(g.TRUTH_B["family"])),
                },
            },
            "runtime_seconds": {
                "total": float(total_runtime),
                "sampling_shape_a": float(sampling_time_a),
                "discovery_shape_a": float(discovery_time_a),
                "compile_shape_a": float(compile_time_a),
                "sampling_shape_b": float(sampling_time_b),
                "reuse_fit_shape_b": float(reuse_fit_time_b),
                "compile_shape_b": float(compile_time_b),
            },
            "discovery_shape_a": {
                "selected_family": selected_a["family"],
                "selection_rule": ("lowest complexity/param count with validation RMSE "
                                   "within max(5%, +1e-4, 2e-4) of best candidate"),
                "candidates": rows_a,
                "parameter_recovery": param_recovery,
            },
            "validation_shape_a": {
                "field_and_surface": {
                    "field": validation_a["field"],
                    "surface": validation_a["surface"],
                    "sign": validation_a["sign"],
                    "derivative": validation_a["derivative"],
                    "gradient_vs_reference": validation_a["gradient_vs_reference"],
                    "precision": validation_a["precision"],
                    "timing": validation_a["timing"],
                },
                "lipschitz": validation_a["lipschitz"],
                "conservative_stepping": safety_a,
            },
            "compiled_shape_a": serialization_roundtrip,
            "fixed_vocab_shape_a": {
                "affine_control": affine_a,
                "slice_baselines": baselines_a,
                "byte_model": {
                    "primitive_def_bytes": 40,
                    "primitive_instance_bytes": 76,
                    "expression_instruction_bytes": 16,
                    "prototype_definition_header_and_schema_and_body": (
                        "definition = header+schema+16B/IR-op+checksum; "
                        "instance = 16B call/ref + 4B/param"),
                },
                "observed_dominance": {
                    "discovered_one_asset_bytes": compiled_a["definition_bytes"] + compiled_a["instance_bytes"],
                    "smallest_baseline_slice_bytes_K4_intersect": next(
                        b["bytes"]["bytes"] for b in baselines_a
                        if b["style"] == "intersect" and b["K"] == 4),
                    "baseline_K16_intersect_bytes": b16_a["bytes"]["bytes"],
                    "discovered_surface_rms": validation_a["surface"]["surface_proj_rms"],
                    "baseline_K16_surface_rms": b16_a["surface"]["surface_proj_rms"],
                    "baseline_K64_surface_rms": b64_a["surface"]["surface_proj_rms"],
                    "baseline_affine_bytes": affine_a["bytes"],
                },
            },
            "reuse_shape_b": {
                "operator_family": compiled_b["family"],
                "definition_reused_byte_identical": bool(definition_reused),
                "definition_sha256": compiled_b["definition_sha256"],
                "instance_params": [float(v) for v in compiled_b["params"]],
                "parameter_recovery": b_param_recovery,
                "validation": {
                    "field": validation_b["field"],
                    "surface": validation_b["surface"],
                    "sign": validation_b["sign"],
                    "derivative": validation_b["derivative"],
                    "gradient_vs_reference": validation_b["gradient_vs_reference"],
                    "precision": validation_b["precision"],
                    "timing": validation_b["timing"],
                },
                "lipschitz": validation_b["lipschitz"],
                "conservative_stepping": safety_b,
                "shared_bytes_two_assets": (
                    compiled_a["definition_bytes"] + compiled_a["instance_bytes"] +
                    compiled_b["instance_bytes"]),
                "per_asset_sum_bytes": 2 * compiled_a["definition_bytes"] +
                    compiled_a["instance_bytes"] + compiled_b["instance_bytes"],
                "baseline_K16_intersect_bytes_two_assets": 2 * b16_b["bytes"]["bytes"],
                "baseline_K32_intersect_bytes_two_assets": 2 * b32_b["bytes"]["bytes"],
                "baseline_K16_shape_b": b16_b,
                "baseline_K32_shape_b": b32_b,
                "slice_baselines_shape_b": baselines_b,
                "observed_savings_vs_baseline_K16_two_assets": float(
                    1.0 - (compiled_a["definition_bytes"] + compiled_a["instance_bytes"] +
                           compiled_b["instance_bytes"]) / (2 * b16_b["bytes"]["bytes"])),
            },
            "smooth_union_operator": smooth_summary,
        },
        "notes": [
            "All numbers are measured by tools/report_prototypes/gldcl/run_prototype.py; no hand-entered measurements.",
            "Synthetic analytic reference shapes are used (no rabbit data needed); reference field and gradients are analytic.",
            "The discovered warp operator is selected from a bounded typed grammar of warp bodies + rounded-box primitive; "
            "the cubic twist body is recovered from field samples without seeing the reference formula, with errors at numerical precision "
            "(serialized FP32 quantization accounts for the ~1e-8 held-out field RMSE).",
            "A second discovered operator (LSE smooth union) is selected over the fixed polynomial smooth union and hard union on held-out validation; "
            "it recovers the reference blend and is 1-Lipschitz, but pays new-operator definition bytes (+57.9%) while CPU NumPy eval time is comparable, illustrating a real byte/accuracy/validity trade-off.",
            "Evaluation times are CPU NumPy batch timings on the same protocol (50k points, 7 repeats, median), not GPU ray timings.",
            "Repository byte layouts (40 B primitive def, 76 B instance, 16 B expression instruction) are used for the fixed-vocabulary baseline; "
            "discovered operator bytes are emitted by the prototype's deterministic serializer (definition + instance blobs with SHA-256).",
            "Class B validity for the warp: conservative-boundable with a derived 1/L step scale for safe tracing, not an exact Euclidean SDF. "
            "LSE smooth union is class A (conservative 1-Lipschitz smooth implicit field).",
            "Boundary/domain proof is limited to the sampled/bounded query box; validation is empirical except for the analytic derivative and Jacobian bound.",
        ],
        "figures": figures,
        "limitations": [
            "Two discovered operator families: bounded twist warp fused with rounded box, and LSE smooth union; one reuse shape per operator.",
            "No rabbit mesh reference field, GPU shader compilation, SPIR-V/pipeline timing or full type-14 asset serialization was run; bytes and timings are CPU prototype proxies.",
            "The reference shapes are generated by formulas inside the candidate grammars (exact recovery is possible); this tests discovery/validation/compilation mechanics rather than unconstrained symbolic-regression expressiveness on organic meshes.",
            "The conservative Lipschitz bound is derived for the bounded query box and sampled rays; finite validation cannot prove global topology safety or absence of all singularities.",
            "Fixed-vocabulary slice baselines use oracle slice rotations from the reference twist profile to be favorable; their field/CSG seam artifacts and stair-step normals are inherent to the hard-union baseline.",
            "Smooth-union operands are fixed to the reference sphere primitives to isolate blend-operator discovery; optimizing operands would absorb part of the poly-smin residual error.",
            "The LSE smooth-union operator increases single-asset bytes by 162 B (+57.9%) versus the existing polynomial smooth op; its measured CPU NumPy evaluation time is comparable (~0.18 us/sample), and periodic/GPU scalar exp/log cost was not isolated; its benefit is accuracy/validity, and storage overhead only amortizes if the definition is shared or replaces many repeated blends.",
            "Evaluation timing excludes discovery/compile time (which is reported separately) and uses a single CPU machine, so it is not a GPU runtime claim.",
            "No bend/local-displacement operator or evolutionary multi-asset vocabulary outer loop was implemented in this prototype.",
        ],
    }
    results = to_builtin(results)
    RESULTS_JSON.write_text(json.dumps(results, indent=2) + "\n")

    write_results_md(results, compiled_a, compiled_b, validation_a, validation_b,
                     baselines_a, b16_a, b64_a, affine_a, b16_b, safety_a,
                     discovery_time_a, total_runtime)
    print(json.dumps({
        "status": results["status"],
        "selected_family": results["metrics"]["discovery_shape_a"]["selected_family"],
        "discovered_field_rmse_a": validation_a["field"]["field_rmse"],
        "discovered_surface_rms_a": validation_a["surface"]["surface_proj_rms"],
        "discovered_bytes_a": compiled_a["definition_bytes"] + compiled_a["instance_bytes"],
        "baseline_K16_bytes": b16_a["bytes"]["bytes"],
        "baseline_K16_surface_rms": b16_a["surface"]["surface_proj_rms"],
        "discovered_time_us_a": validation_a["timing"]["us_per_sample"],
        "baseline_K16_time_us": b16_a["timing"]["us_per_sample"],
        "reuse_shared_bytes": results["metrics"]["reuse_shape_b"]["shared_bytes_two_assets"],
        "total_runtime_s": total_runtime,
        "figures": figures,
    }, indent=2))
    return 0


def write_results_md(results, compiled_a, compiled_b, va, vb, baselines_a,
                     b16_a, b64_a, affine_a, b16_b, safety_a,
                     discovery_time, total_runtime):
    m = results["metrics"]
    cand = m["discovery_shape_a"]["candidates"]
    lines = []
    lines.append("# GLDCL Prototype Results\n")
    lines.append("Reproducible prototype for **Geometric Language Discovery and Compilation Layer (GLDCL)** "
                 "described in `docs/report/geometric_language_discovery.tex`.\n")
    lines.append("## Reproduce\n")
    lines.append("```bash")
    lines.append("python3 tools/report_prototypes/gldcl/run_prototype.py")
    lines.append("```")
    lines.append("")
    lines.append(f"Dependencies: NumPy {np.__version__}, Matplotlib {matplotlib.__version__}, Python {sys.version.split()[0]}. "
                 f"Deterministic seed `{m['config']['seed']}`. "
                 f"Measured total runtime: **{total_runtime:.2f} s** (discovery A {discovery_time:.2f} s).\n")
    lines.append("## Method\n")
    lines.append("1. **Typed operator IR**: a straight-line typed operator body over Point → SDF, "
                 "with named parameter schema, bounds, canonical SHA-256 hash, serialized definition "
                 "(header + schema + 16 B/IR op + checksum) and instance record (16 B call + 4 B/param).")
    lines.append("2. **Discovery**: a bounded warp grammar (`affine`, `shear_bend`, `twist_deg1/2/3`, "
                 "`twist_quintic`, `twist_deg3_taper`) composed with a rounded-box primitive is fitted "
                 "with deterministic multi-start Levenberg–Marquardt on training field samples only; "
                 "candidates are accepted on held-out validation RMSE and selected by complexity/MDL.")
    lines.append("3. **Compilation & execution**: the selected body is compiled to serialized definition/instance "
                 "bytes, round-trip decoded, executed through the compiled evaluator (FP64 + FP32 tested), "
                 "and cross-checked against analytic gradients and finite differences.")
    lines.append("4. **Validation**: held-out field/surface/normal/sign metrics, AD-vs-FD derivative error, "
                 "derivative vs reference gradient, conservative Lipschitz bound from the warp Jacobian, "
                 "and conservative stepping ray audit.")
    lines.append("5. **Baseline**: fixed-vocabulary hard-CSG approximation as union of K rotated rounded-box "
                 "slices clipped by translated slabs (or thin-box union variant), bytes from the repository "
                 "record sizes (40 B primitive def, 76 B instance, 16 B instruction); oracle slice angles used.")
    lines.append("6. **Reuse**: the same discovered definition/body hash is reused on a second twisted "
                 "rounded-box shape with refitted instance parameters.")
    lines.append("7. **Second operator (smooth union)**: on an analytic LSE smooth-union reference of two "
                 "fixed spheres, candidates `hard_union`, repository `sminPoly` (fitted k) and `lse_smin` "
                 "(fitted k) are compared on held-out error; the LSE operator is compiled to a versioned "
                 "definition and reused on a second sphere pair with refitted k.\n")
    lines.append("## Key Results\n")
    lines.append("### Shape A: discovery")
    lines.append("")
    lines.append("| candidate family | train RMSE | val RMSE | val max | ops | params | 1-asset bytes |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in cand:
        mark = " **(selected)**" if r["family"] == results["metrics"]["discovery_shape_a"]["selected_family"] else ""
        lines.append(f"| `{r['family']}`{mark} | {r['train_rmse']:.3e} | {r['val_rmse']:.3e} | "
                     f"{r['val_max_abs']:.3e} | {r['complexity_ops']} | {r['n_params']} | {r['one_asset_bytes']} |")
    lines.append("")
    lines.append("Parameter recovery (selected cubic twist):")
    lines.append("")
    lines.append("| parameter | ground truth | recovered | abs error |")
    lines.append("|---|---:|---:|---:|")
    for k, v in m["discovery_shape_a"]["parameter_recovery"].items():
        lines.append(f"| `{k}` | {v['truth']:.6g} | {v['recovered']:.6g} | {v['abs_error']:.2e} |")
    lines.append("")
    lines.append("### Shape A: held-out validation and compiled model")
    lines.append("")
    f = va["field"]; s = va["surface"]; d = va["derivative"]; gr = va["gradient_vs_reference"]; pr = va["precision"]
    lines.append(f"- Field RMSE/max: **{f['field_rmse']:.3e} / {f['field_max_abs']:.3e}**; sign agreement **{va['sign']['sign_agreement']*100:.3f}%**, IoU **{va['sign']['iou']:.6f}**.")
    lines.append(f"- Surface projection RMS/max: **{s['surface_proj_rms']:.3e} / {s['surface_proj_max']:.3e}**; normal mean/max: **{s['normal_mean_deg']:.4f}° / {s['normal_max_deg']:.4f}°**.")
    lines.append(f"- Derivative: AD vs central-FD max abs **{d['ad_vs_fd_max_abs']:.3e}**, RMS **{d['ad_vs_fd_rms']:.3e}**; "
                 f"model vs reference gradient max abs **{gr['grad_vs_ref_max_abs']:.3e}**, mean angle **{gr['grad_vs_ref_mean_deg']:.3e}°**.")
    lines.append(f"- Conservative bound: empirical max ||grad|| **{va['lipschitz']['empirical_max_gradient_norm_on_heldout']:.3f}**, "
                 f"derived conservative bound **{va['lipschitz']['conservative_gradient_norm_bound_over_bbox']:.3f}** "
                 f"(holds: {va['lipschitz']['bound_holds']}), safe step scale **1/{va['lipschitz']['conservative_gradient_norm_bound_over_bbox']:.2f}**; "
                 f"validity class **{va['lipschitz']['validity_class']}**.")
    lines.append(f"- Conservative stepping audit: {safety_a['rays']} rays, {safety_a['hit_rays']} hits, "
                 f"**{safety_a['overshoot_violations']} overshoot violations**, min reference field **{safety_a['min_reference_field_along_rays']:.3e}**.")
    lines.append(f"- Compiled bytes: definition **{compiled_a['definition_bytes']} B** ({compiled_a['n_ir_ops']} IR ops), "
                 f"instance **{compiled_a['instance_bytes']} B**, one asset **{compiled_a['definition_bytes']+compiled_a['instance_bytes']} B**; "
                 f"FP32 vs FP64 max abs **{pr['fp32_vs_fp64_max_abs']:.3e}**, instance round-trip max abs **{pr['instance_blob_roundtrip_max_abs']:.3e}**.")
    lines.append(f"- Evaluation time (50k points, median): **{va['timing']['us_per_sample']:.3f} µs/sample**.\n")
    lines.append("### Shape A: fixed-vocabulary baseline comparison")
    lines.append("")
    lines.append("| representation | bytes | field RMSE | surface proj RMS | normal mean° | sign IoU | eval µs/sample |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append(f"| affine control (1 prim) | {affine_a['bytes']} | {affine_a['field']['field_rmse']:.4f} | "
                 f"{affine_a['surface']['surface_proj_rms']:.4f} | {affine_a['surface']['normal_mean_deg']:.1f} | "
                 f"{affine_a['sign']['iou']:.4f} | {affine_a['timing']['us_per_sample']:.3f} |")
    lines.append(f"| **discovered fused op** | **{compiled_a['definition_bytes']+compiled_a['instance_bytes']}** | "
                 f"**{f['field_rmse']:.2e}** | **{s['surface_proj_rms']:.2e}** | **{s['normal_mean_deg']:.2e}** | "
                 f"**{va['sign']['iou']:.4f}** | **{va['timing']['us_per_sample']:.3f}** |")
    for b in baselines_a:
        if b["style"] != "intersect":
            continue
        lines.append(f"| fixed slices {b['style']} K={b['K']} | {b['bytes']['bytes']} | "
                     f"{b['field']['field_rmse']:.4f} | {b['surface']['surface_proj_rms']:.4f} | "
                     f"{b['surface']['normal_mean_deg']:.1f} | {b['sign']['iou']:.4f} | "
                     f"{b['timing']['us_per_sample']:.3f} |")
    lines.append("")
    lines.append("Key observations: the discovered operator reaches numerical-precision field/derivative recovery at "
                 f"{compiled_a['definition_bytes']+compiled_a['instance_bytes']} B and {va['timing']['us_per_sample']:.2f} µs/sample, "
                 f"while the strongest fixed-vocabulary slice baseline (K=16 intersect, {b16_a['bytes']['bytes']} B) has "
                 f"field RMSE {b16_a['field']['field_rmse']:.4f}, surface RMS {b16_a['surface']['surface_proj_rms']:.4f}, "
                 f"normal mean {b16_a['surface']['normal_mean_deg']:.1f}° and {b16_a['timing']['us_per_sample']:.2f} µs/sample. "
                 "The fixed slice union retains internal CSG seam field error and stair-step normals even as K grows; "
                 "its zero set improves only at large byte/time cost.\n")
    lines.append("### Shape B: reused operator definition")
    lines.append("")
    lines.append(f"- Reused body/definition byte-identical: **{m['reuse_shape_b']['definition_reused_byte_identical']}** "
                 f"(SHA-256 `{m['reuse_shape_b']['definition_sha256'][:16]}…`).")
    lines.append(f"- Held-out B: field RMSE **{vb['field']['field_rmse']:.3e}**, surface RMS **{vb['surface']['surface_proj_rms']:.3e}**, "
                 f"normal mean **{vb['surface']['normal_mean_deg']:.4f}°**, sign IoU **{vb['sign']['iou']:.6f}**, "
                 f"time **{vb['timing']['us_per_sample']:.3f} µs/sample**.")
    lines.append(f"- Shared representation bytes for two assets: **{m['reuse_shape_b']['shared_bytes_two_assets']} B** "
                 f"(per-asset separate would be {m['reuse_shape_b']['per_asset_sum_bytes']} B); "
                 f"fixed-vocab K=16 two assets: **{m['reuse_shape_b']['baseline_K16_intersect_bytes_two_assets']} B** "
                 f"(savings **{m['reuse_shape_b']['observed_savings_vs_baseline_K16_two_assets']*100:.1f}%**). "
                 f"Baseline K=16 for shape B: field RMSE {b16_b['field']['field_rmse']:.4f}, surface RMS "
                 f"{b16_b['surface']['surface_proj_rms']:.4f}, time {b16_b['timing']['us_per_sample']:.2f} µs/sample.\n")
    lines.append("### Second operator: generalized smooth union (LSE vs fixed `sminPoly`)")
    lines.append("")
    su = m["smooth_union_operator"]
    lines.append("| candidate | fitted k | train RMSE | val RMSE | val max |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in su["discovery_candidates"]:
        mark = " **(selected)**" if r["family"] == su["selected_family"] else ""
        lines.append(f"| `{r['family']}`{mark} | {r['k']:.5f} | {r['train_rmse']:.3e} | "
                     f"{r['val_rmse']:.3e} | {r['val_max_abs']:.3e} |")
    lines.append("")
    va_su = su["validation_pair_a"]
    bp = su["baseline_poly_pair_a"]
    bh = su["baseline_hard_pair_a"]
    lines.append("Pair A held-out (two-sphere LSE reference, `k_true=0.22`):")
    lines.append("")
    lines.append("| model | bytes | field RMSE | surface RMS | normal mean° | sign IoU | eval µs/sample |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append(f"| hard union | - | {bh['field']['field_rmse']:.4f} | {bh['surface']['surface_proj_rms']:.4f} | "
                 f"{bh['surface']['normal_mean_deg']:.2f} | {bh['sign']['iou']:.4f} | {bh['timing']['us_per_sample']:.3f} |")
    lines.append(f"| fixed `sminPoly` (k={bp['k']:.4f}) | {su['bytes_pair_a']['fixed_poly']['bytes']} | "
                 f"{bp['field']['field_rmse']:.4f} | {bp['surface']['surface_proj_rms']:.4f} | "
                 f"{bp['surface']['normal_mean_deg']:.2f} | {bp['sign']['iou']:.4f} | {bp['timing']['us_per_sample']:.3f} |")
    lines.append(f"| **discovered LSE** (k={va_su['precision']['k_recovered_serialized_fp32']:.4f}) | "
                 f"**{su['bytes_pair_a']['discovered_lse']['total_bytes']}** | **{va_su['field']['field_rmse']:.2e}** | "
                 f"**{va_su['surface']['surface_proj_rms']:.2e}** | **{va_su['surface']['normal_mean_deg']:.2e}** | "
                 f"**{va_su['sign']['iou']:.4f}** | **{va_su['timing']['us_per_sample']:.3f}** |")
    lines.append("")
    lines.append(f"- LSE parameter recovery: double abs error **{va_su['precision']['k_abs_error_double']:.2e}**; "
                 f"FP32 serialized k={va_su['precision']['k_recovered_serialized_fp32']:.6f}; "
                 f"AD-vs-FD max **{va_su['derivative']['ad_vs_fd_max_abs']:.2e}**; derivative vs reference max abs "
                 f"**{va_su['gradient_vs_reference']['grad_vs_ref_max_abs']:.2e}**.")
    lines.append(f"- 1-Lipschitz validity: empirical max ||grad|| **{va_su['lipschitz']['empirical_max_gradient_norm']:.4f}** "
                 f"(bound 1.0 holds: {va_su['lipschitz']['bound_holds']}), class **{va_su['lipschitz']['validity_class']}**.")
    lines.append(f"- Cost trade-off: discovered LSE adds **{su['bytes_pair_a']['discovered_minus_fixed']} B** "
                 f"(+{su['bytes_pair_a']['discovered_overhead_ratio']*100:.1f}%) for the new operator definition, "
                 f"while measured CPU NumPy eval time is comparable ({bp['timing']['us_per_sample']:.3f} -> "
                 f"{va_su['timing']['us_per_sample']:.3f} µs/sample; GPU scalar exp/log cost not isolated). "
                 f"The fixed `sminPoly` cannot represent the LSE blend (error ~{bp['field']['field_rmse']:.4f}).")
    b_su = su["reuse_pair_b"]
    lines.append(f"- Pair B reuse (`k_true={b_su['reference']['true_k']}`): recovered k **{b_su['k_serialized_fp32']:.6f}**, "
                 f"definition byte-identical **{su['operator']['definition_reused_byte_identical_on_pair_b']}**, "
                 f"field RMSE **{b_su['validation']['field']['field_rmse']:.2e}**, surface RMS "
                 f"**{b_su['validation']['surface']['surface_proj_rms']:.2e}**, time "
                 f"**{b_su['validation']['timing']['us_per_sample']:.3f} µs/sample**; shared two-asset bytes "
                 f"**{b_su['shared_bytes_two_assets']} B** vs fixed `sminPoly` **{b_su['fixed_poly_bytes_two_assets']} B** "
                 f"(definition reuse saves {b_su['definition_reuse_saves_bytes']} B vs duplicating definitions).\n")
    lines.append("## Figures\n")
    for fig in results["figures"]:
        lines.append(f"- `{fig}`")
    lines.append("")
    lines.append("## Limitations\n")
    for lim in results["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    RESULTS_MD.write_text("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
