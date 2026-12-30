#!/usr/bin/env python3
"""Generate Prompt 16 geometry-evolution figures from raw JSON."""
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
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import ListedColormap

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
    p = OUT / f"geometry_evolution_{name}.png"
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p.relative_to(ROOT))


def _short(s: str, n: int = 22) -> str:
    s = str(s).replace("evolved_", "")
    return s if len(s) <= n else s[:n - 1] + "…"


def _bar_labels(ax, labels, rot=30, size=7):
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=rot, ha="right", fontsize=size)


def fig_overview(res: Dict[str, Any]):
    b = res["experiments"]["E12_final_benchmark"]["algorithms"]
    ev = {k: v for k, v in b.items() if v.get("kind", "").startswith("evolved")}
    ex = {k: v for k, v in b.items() if not v.get("kind", "").startswith("evolved")}
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    ax = axes[0]
    for k, v in ex.items():
        ax.scatter(v["mean_bytes"], v["mean_surface_rms"], s=34, color=C_GRAY, alpha=0.75, label="existing baselines" if k == next(iter(ex)) else None)
    for k, v in ev.items():
        ax.scatter(v["mean_bytes"], v["mean_surface_rms"], s=48, color=C_BLUE, marker="o", alpha=0.9)
    for k, v in sorted(ev.items(), key=lambda kv: kv[1]["mean_bytes"])[:5]:
        ax.annotate(_short(k, 26), (v["mean_bytes"], v["mean_surface_rms"]), fontsize=6.2, xytext=(4, 3), textcoords="offset points")
    ax.axhline(0.025, color=C_RED, ls="--", lw=1, label="RMS target 0.025")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("mean complete serialized bytes (log)")
    ax.set_ylabel("mean test surface RMS (log)")
    ax.set_title("Final benchmark: bytes versus test surface RMS")
    ax.legend(loc="upper right")
    ax = axes[1]
    names = list(ev.keys())[:8]
    x = np.arange(len(names))
    ax.bar(x - 0.2, [ev[n]["target_pass_count"] for n in names], width=0.4, color=C_GREEN, label="test target passes /25")
    ax.bar(x + 0.2, [ev[n]["topology_exact_count"] for n in names], width=0.4, color=C_PURPLE, label="topology exact /25")
    _bar_labels(ax, [_short(n, 24) for n in names], rot=35, size=6.2)
    ax.set_ylim(0, 26); ax.set_ylabel("shapes (of 25)")
    ax.set_title("Evolved finalist target and topology coverage")
    ax.legend(loc="lower right")
    _save(fig, "overview")


def fig_dataset(res: Dict[str, Any]):
    ds = res["dataset"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    doms = list(ds["domain_counts"].keys())
    train = [sum(1 for s in ds["domains"][d] if s in ds["train_shapes"]) for d in doms]
    held = [sum(1 for s in ds["domains"][d] if s in ds["heldout_shapes"]) for d in doms]
    x = np.arange(len(doms))
    axes[0].bar(x, train, color=C_BLUE, label="evolution train")
    axes[0].bar(x, held, bottom=train, color=C_ORANGE, label="held-out")
    _bar_labels(axes[0], [d.replace("_", " ") for d in doms], rot=30, size=6.8)
    axes[0].set_ylabel("shapes")
    axes[0].set_title("25-shape dataset: geometry domains and partition")
    axes[0].legend()
    shapes = ds["shape_names"]
    # sample counts from dataset metadata if available else 1
    meta = ds.get("shapes", {})
    val_n = [int(meta.get(s, {}).get("val_points", meta.get(s, {}).get("n_val", 0)) or 0) for s in shapes] if isinstance(meta, dict) else [0] * len(shapes)
    if not any(val_n):
        val_n = [1] * len(shapes)
    axes[1].bar(np.arange(len(shapes)), val_n, color=C_TEAL)
    _bar_labels(axes[1], shapes, rot=75, size=5.8)
    axes[1].set_ylabel("validation points" if any(v > 1 for v in val_n) else "shape")
    axes[1].set_title("Shapes and deterministic split coverage")
    _save(fig, "dataset")


def fig_architecture(res: Dict[str, Any]):
    e1 = res["experiments"]["E1_audit_contracts_serialization"]
    contracts = e1["contract_checks"]["contracts"]
    kinds = {}
    for op, c in contracts.items():
        kinds.setdefault(c["kind"], []).append(op)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    ax = axes[0]
    ks = list(kinds.keys())
    vals = [len(kinds[k]) for k in ks]
    ax.bar(ks, vals, color=[C_BLUE, C_GREEN, C_PURPLE][:len(ks)])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.15, str(v), ha="center", fontsize=8)
    ax.set_ylabel("registered typed operators")
    ax.set_title(f"Typed operation vocabulary ({e1['contract_checks']['ops_count']} ops, all contract fields={e1['contract_checks']['all_have_contract_fields']})")
    text = "\n".join(f"{k}: {', '.join(v[:4])}{'…' if len(v) > 4 else ''}" for k, v in sorted(kinds.items()))
    ax.text(0.02, 0.97, text, transform=ax.transAxes, fontsize=6.4, va="top", family="monospace",
            bbox=dict(boxstyle="round", fc="#f7f7f7", ec="#cccccc", alpha=0.85))
    ax.set_ylim(0, max(vals) * 2.4)
    # draw best general program DAG
    ax = axes[1]
    best = res["experiments"].get("E5_general_evolution", {}).get("best_by_score") or res["experiments"].get("E5_general_evolution", {}).get("best_by_bytes")
    if best and best.get("genome"):
        nodes = best["genome"]["nodes"]
        node_map = {n["id"]: n for n in nodes}
        depth_cache = {}

        def depth(nid):
            if nid in depth_cache:
                return depth_cache[nid]
            n = node_map[nid]
            d = 0 if not n.get("inputs") else 1 + max(depth(i) for i in n["inputs"])
            depth_cache[nid] = d
            return d
        levels = {}
        for n in nodes:
            levels.setdefault(depth(n["id"]), []).append(n["id"])
        pos = {}
        for d, ids in levels.items():
            for j, nid in enumerate(ids):
                pos[nid] = (d, j - (len(ids) - 1) / 2.0)
        kind_color = {"source": C_BLUE, "transform": C_GREEN, "composition": C_PURPLE, "codec": C_ORANGE}
        for n in nodes:
            x0, y0 = pos[n["id"]]
            kind = contracts.get(n["op"], {}).get("kind", "transform")
            col = kind_color.get(kind, C_GRAY)
            for inp in n.get("inputs", []):
                x1, y1 = pos[inp]
                ax.annotate("", xy=(x0 - 0.17, y0), xytext=(x1 + 0.17, y1),
                            arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.0, shrinkA=0, shrinkB=0))
            box = FancyBboxPatch((x0 - 0.17, y0 - 0.11), 0.34, 0.22, boxstyle="round,pad=0.02,rounding_size=0.04",
                                 fc=col, ec="white", alpha=0.92)
            ax.add_patch(box)
            ax.text(x0, y0, n["op"].replace("source_", "").replace("_", "\n"), ha="center", va="center", fontsize=5.6, color="white", fontweight="bold")
        ax.set_xlim(-0.45, max(levels.keys()) + 0.45)
        ys = [p[1] for p in pos.values()] or [0]
        ax.set_ylim(min(ys) - 0.8, max(ys) + 0.8)
        ax.axis("off")
        evr = best.get("eval", {})
        ax.set_title(f"Best general program: {best.get('signature', '')[:10]} · {evr.get('bytes', 0):.0f} B · RMS {evr.get('surface_rms', 0):.4f}")
    else:
        ax.text(0.5, 0.5, "no evolved program", ha="center", va="center")
        ax.axis("off")
    _save(fig, "architecture")


def fig_search_trace(res: Dict[str, Any]):
    e5 = res["experiments"]["E5_general_evolution"]
    logs = e5.get("generation_logs", [])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    if logs:
        g = [l["generation"] for l in logs]
        ax = axes[0]
        ax.plot(g, [l["candidates_so_far"] for l in logs], "o-", color=C_BLUE, label="evaluated candidates")
        ax.plot(g, [l["pareto_archive_size"] for l in logs], "s-", color=C_GREEN, label="Pareto archive")
        ax.plot(g, [l["novelty_archive_size"] for l in logs], "^-", color=C_PURPLE, label="novelty archive")
        ax.plot(g, [l["qd_bins"] for l in logs], "d--", color=C_ORANGE, label="QD bins")
        ax.set_xlabel("generation"); ax.set_ylabel("count")
        ax.set_title("General evolution: archive growth and budget use")
        ax.legend(loc="best")
        ax = axes[1]
        feas = [l.get("best_feasible_bytes") for l in logs]
        ax.plot(g, [v if v is not None else np.nan for v in feas], "o-", color=C_BLUE, label="best feasible bytes")
        ax.set_xlabel("generation"); ax.set_ylabel("bytes", color=C_BLUE)
        ax2 = ax.twinx()
        ax2.plot(g, [l.get("best_score") for l in logs], "s--", color=C_ORANGE, label="best score")
        ax2.set_ylabel("score", color=C_ORANGE); ax2.grid(False)
        ax.set_title("General evolution: best feasible bytes and score")
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="best")
    _save(fig, "search_trace")


def fig_pareto(res: Dict[str, Any]):
    e5 = res["experiments"]["E5_general_evolution"]
    arch = e5.get("pareto_archive", [])
    fin = res["experiments"]["E12_final_benchmark"]["algorithms"]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    feas = [a for a in arch if a.get("feasible")]
    inf = [a for a in arch if not a.get("feasible")]
    if arch:
        ax.scatter([a["bytes"] for a in arch], [a["surface_rms"] for a in arch], s=16, color=C_GRAY, alpha=0.5, label="search archive")
    if inf:
        ax.scatter([a["bytes"] for a in inf], [a["surface_rms"] for a in inf], s=20, color=C_RED, alpha=0.55, label="infeasible archive")
    if feas:
        ax.scatter([a["bytes"] for a in feas], [a["surface_rms"] for a in feas], s=26, color=C_BLUE, alpha=0.8, label="feasible archive")
    for k, v in fin.items():
        if v.get("kind", "").startswith("evolved"):
            ax.scatter(v["mean_bytes"], v["mean_surface_rms"], s=85, marker="*", color=C_GREEN, zorder=6, edgecolor="black", linewidth=0.4)
    if any(v.get("kind", "").startswith("evolved") for v in fin.values()):
        ax.scatter([], [], s=85, marker="*", color=C_GREEN, edgecolor="black", label="benchmarked finalists")
    ax.axhline(0.025, color=C_RED, ls="--", lw=1, label="RMS 0.025")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("mean complete serialized bytes (log)")
    ax.set_ylabel("mean validation surface RMS (log)")
    ax.set_title(f"Main evolution Pareto archive (size {e5.get('pareto_archive_size')}, feasible {e5.get('feasible_archive_count')})")
    ax.legend(loc="upper right", fontsize=7)
    _save(fig, "pareto")


def fig_gpu_anchors(res: Dict[str, Any]):
    anchors = res["experiments"]["E2_gpu_anchor_calibration"]["anchors"]
    fmts = list(anchors.keys())
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.0))
    ax = axes[0]
    x = np.arange(len(fmts))
    ev = [anchors[f].get("eval_ms") or 0 for f in fmts]
    ma = [anchors[f].get("march_ms") or 0 for f in fmts]
    ax.bar(x - 0.2, ev, width=0.4, color=C_BLUE, label="eval ms")
    ax.bar(x + 0.2, ma, width=0.4, color=C_ORANGE, label="ray-march ms")
    _bar_labels(ax, fmts, rot=0, size=8)
    ax.set_yscale("log")
    ax.set_ylabel("Vulkan median ms (log)")
    ax.set_title("Actual Vulkan anchor calibration by grid format")
    ax2 = ax.twinx()
    ax2.plot(x, [anchors[f].get("data_bytes", 0) / 1024 for f in fmts], "s--", color=C_GREEN, label="stored KB")
    ax2.set_ylabel("stored data KB"); ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7)
    ax = axes[1]
    pairs = res["experiments"]["E13_gpu_calibration"].get("pairs_surrogate_actual_eval_ms", [])
    if pairs:
        xs = [p["surrogate"] for p in pairs]; ys = [p["actual"] for p in pairs]
        ax.scatter(xs, ys, color=C_PURPLE, s=28)
        lim = max(max(xs), max(ys)) * 1.1
        ax.plot([0, lim], [0, lim], "--", color=C_GRAY, lw=1, label="y = x")
        corr = res["experiments"]["E13_gpu_calibration"].get("surrogate_actual_correlation")
        ax.set_title(f"GPU surrogate vs actual Vulkan eval ms (corr={corr:.3f})")
        ax.set_xlabel("calibrated surrogate ms"); ax.set_ylabel("actual Vulkan eval ms")
        ax.legend()
    _save(fig, "gpu_anchors")


def fig_specialization(res: Dict[str, Any]):
    rows = res["experiments"]["E7_specialized_evolution"]["rows"]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    names = [r["domain"].replace("_", " ") for r in rows]
    x = np.arange(len(rows))
    tr_rms = [r["winner"]["surface_rms"] for r in rows]
    ho_rms = [(r.get("winner_heldout") or {}).get("surface_rms", np.nan) for r in rows]
    axes[0].bar(x - 0.2, tr_rms, width=0.4, color=C_BLUE, label="train domain")
    axes[0].bar(x + 0.2, ho_rms, width=0.4, color=C_ORANGE, label="held-out domain")
    axes[0].axhline(0.025, color=C_RED, ls="--", lw=1, label="RMS target")
    _bar_labels(axes[0], names, rot=25, size=6.8)
    axes[0].set_ylabel("surface RMS")
    axes[0].set_title("Geometry-conditioned winners: train vs held-out")
    axes[0].legend(fontsize=6.8)
    tr_b = [r["winner"]["bytes"] for r in rows]
    ho_b = [(r.get("winner_heldout") or {}).get("bytes", np.nan) for r in rows]
    axes[1].bar(x - 0.2, tr_b, width=0.4, color=C_GREEN, label="train domain")
    axes[1].bar(x + 0.2, ho_b, width=0.4, color=C_PURPLE, label="held-out domain")
    _bar_labels(axes[1], names, rot=25, size=6.8)
    axes[1].set_yscale("log"); axes[1].set_ylabel("mean complete bytes (log)")
    axes[1].set_title("Winner storage on train vs held-out shapes")
    axes[1].legend(fontsize=6.8)
    _save(fig, "specialization")


def fig_composition(res: Dict[str, Any]):
    rows = [r for r in res["experiments"]["E6_mathematical_composition"]["rows"] if "error" not in r]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    ax = axes[0]
    cols = [C_GREEN if r["meaningful_advantage"] else (C_ORANGE if r["hybrid_dominates_base"] else C_RED) for r in rows]
    ax.scatter([r["deltas_vs_base"]["bytes_fraction"] for r in rows], [r["deltas_vs_base"]["surface_rms"] for r in rows], c=cols, s=50)
    for r in rows:
        ax.annotate(r["name"], (r["deltas_vs_base"]["bytes_fraction"], r["deltas_vs_base"]["surface_rms"]),
                    fontsize=5.8, xytext=(3, 2), textcoords="offset points")
    ax.axhline(0, color=C_GRAY, lw=0.8); ax.axvline(0, color=C_GRAY, lw=0.8)
    ax.set_xlabel("hybrid bytes fraction change vs base")
    ax.set_ylabel("hybrid surface-RMS change vs base")
    ax.set_title("Mathematical composition: interaction effects")
    ax = axes[1]
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r["deltas_vs_base"]["surface_rms"] for r in rows], width=0.4, color=C_ORANGE, label="Δ RMS")
    ax2 = ax.twinx()
    ax2.plot(x, [r["deltas_vs_base"]["bytes_fraction"] * 100 for r in rows], "o--", color=C_BLUE, label="Δ bytes %")
    _bar_labels(ax, [r["name"] for r in rows], rot=45, size=5.8)
    ax.set_ylabel("Δ surface RMS"); ax2.set_ylabel("Δ bytes (%)"); ax2.grid(False)
    ax.set_title("Composition deltas (rows) and byte overhead (line)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=6.5)
    _save(fig, "composition")


def fig_hypotheses(res: Dict[str, Any]):
    hs = res["experiments"]["E8_hypotheses"]["hypotheses_tested"]
    if not hs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))
    ax = axes[0]
    tags = [h["tag"].replace("_", " ") for h in hs]
    prio = [h.get("priority", 0) for h in hs]
    cols = [C_GREEN if h["status"] == "supported" else (C_RED if h["status"] == "rejected" else C_GRAY) for h in hs]
    y = np.arange(len(hs))
    ax.barh(y, prio, color=cols, alpha=0.85)
    ax.set_yticks(y); ax.set_yticklabels(tags, fontsize=6.6)
    ax.set_xlabel("priority = information gain / cost")
    ax.set_title("Generated hypotheses and test verdicts")
    for i, h in enumerate(hs):
        ax.text(prio[i] + 0.01, i, h["status"], va="center", fontsize=5.8)
    ax = axes[1]
    for h in hs:
        out = h.get("outcome") or {}
        d = out.get("deltas") or {}
        if not d:
            continue
        col = C_GREEN if h["status"] == "supported" else C_RED
        ax.scatter(d.get("bytes_fraction", 0) * 100, d.get("surface_rms", 0), color=col, s=44)
        ax.annotate(h["tag"].split("_")[0], (d.get("bytes_fraction", 0) * 100, d.get("surface_rms", 0)),
                    fontsize=5.8, xytext=(3, 2), textcoords="offset points")
    ax.axhline(0, color=C_GRAY, lw=0.8); ax.axvline(0, color=C_GRAY, lw=0.8)
    ax.set_xlabel("Δ bytes vs baseline (%)")
    ax.set_ylabel("Δ surface RMS vs baseline")
    ax.set_title("Hypothesis experiment outcomes (green supported, red rejected)")
    _save(fig, "hypotheses")


def fig_cegis(res: Dict[str, Any]):
    c = res["experiments"]["E9_cegis"]
    ch = c.get("cegis", {}).get("history", [])
    rh = c.get("random_baseline", {}).get("history", [])
    init = c.get("initial", {})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    xs = [0] + [h["step"] for h in ch]
    rms = [init.get("surface_rms")] + [h["surface_rms"] for h in ch]
    ax.plot(xs, rms, "o-", color=C_BLUE, label="CEGIS refinement")
    rx = [0] + [h["step"] for h in rh]
    rr = [init.get("surface_rms")] + [h["surface_rms"] for h in rh]
    ax.plot(rx, rr, "s--", color=C_ORANGE, label="random mutation baseline")
    ax.axhline(0.025, color=C_RED, ls="--", lw=1, label="RMS target")
    ax.set_xlabel("refinement step"); ax.set_ylabel("validation surface RMS")
    ax.set_title("Counterexample-guided refinement vs random mutation")
    ax.legend(fontsize=7)
    ax = axes[1]
    viol = [init.get("violation")] + [h["violation"] for h in ch]
    ax.plot(xs, viol, "o-", color=C_PURPLE, label="CEGIS violation")
    rviol = [init.get("violation")] + [h["violation"] for h in rh]
    ax.plot(rx, rviol, "s--", color=C_GRAY, label="random violation")
    ax.set_xlabel("refinement step"); ax.set_ylabel("constraint violation")
    ax.set_title("Constraint violation reduction")
    ax.legend(fontsize=7)
    _save(fig, "cegis")


def fig_transfer(res: Dict[str, Any]):
    rows = res["experiments"]["E10_transfer"]["rows"]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    x = np.arange(len(rows)); names = [r["domain"].replace("_", " ") for r in rows]
    nb = [(r["no_transfer"]["best"] or {}).get("bytes", 0) for r in rows]
    tb = [(r["with_transfer"]["best"] or {}).get("bytes", 0) for r in rows]
    axes[0].bar(x - 0.2, nb, width=0.4, color=C_GRAY, label="without transfer")
    axes[0].bar(x + 0.2, tb, width=0.4, color=C_BLUE, label="with transfer")
    _bar_labels(axes[0], names, rot=20, size=7)
    axes[0].set_yscale("log"); axes[0].set_ylabel("best complete bytes (log)")
    axes[0].set_title("Cross-domain transfer: bytes")
    axes[0].legend(fontsize=7)
    nr = [(r["no_transfer"]["best"] or {}).get("surface_rms", np.nan) for r in rows]
    tr = [(r["with_transfer"]["best"] or {}).get("surface_rms", np.nan) for r in rows]
    axes[1].bar(x - 0.2, nr, width=0.4, color=C_ORANGE, label="without transfer")
    axes[1].bar(x + 0.2, tr, width=0.4, color=C_GREEN, label="with transfer")
    _bar_labels(axes[1], names, rot=20, size=7)
    axes[1].set_ylabel("best validation surface RMS")
    axes[1].set_title(f"Transfer templates: {res['experiments']['E10_transfer'].get('transfer_template_count')}")
    axes[1].legend(fontsize=7)
    _save(fig, "transfer")


def fig_ablations(res: Dict[str, Any]):
    rows = [r for r in res["experiments"]["E11_ablations"]["rows"] if "selected_on_common_validation" in r]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    names = [r["variant"].replace("_", " ") for r in rows]
    x = np.arange(len(rows))
    ax = axes[0]
    sc = [r["selected_on_common_validation"] for r in rows]
    ax.bar(x - 0.2, [s["bytes"] for s in sc], width=0.4, color=C_BLUE, label="common-val bytes")
    ax.set_yscale("log"); ax.set_ylabel("selected bytes (log)")
    ax2 = ax.twinx()
    ax2.plot(x, [s["surface_rms"] for s in sc], "o-", color=C_ORANGE, label="common-val RMS")
    ax2.axhline(0.025, color=C_RED, ls="--", lw=1)
    ax2.set_ylabel("surface RMS"); ax2.grid(False)
    _bar_labels(ax, names, rot=40, size=5.8)
    ax.set_title("Ablations: selected candidate on common validation shapes")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=6.3)
    ax = axes[1]
    ax.bar(x - 0.2, [r["search"]["budget"]["used_candidates"] for r in rows], width=0.4, color=C_GREEN, label="candidates")
    ax.bar(x + 0.2, [r["search"]["pareto_size"] for r in rows], width=0.4, color=C_PURPLE, label="Pareto size")
    ax.plot(x, [r["search"]["qd_bins"] for r in rows], "d--", color=C_TEAL, label="QD bins")
    _bar_labels(ax, names, rot=40, size=5.8)
    ax.set_ylabel("count"); ax.set_title("Ablations: search budget and archive coverage")
    ax.legend(fontsize=6.5)
    _save(fig, "ablations")


def fig_benchmark_domains(res: Dict[str, Any]):
    b = res["experiments"]["E12_final_benchmark"]["algorithms"]
    ev = [(k, v) for k, v in b.items() if v.get("kind", "").startswith("evolved")]
    ev = sorted(ev, key=lambda kv: kv[1]["mean_surface_rms"])[:8]
    doms = list(res["dataset"]["domain_counts"].keys())
    mat = np.full((len(ev), len(doms)), np.nan)
    for i, (k, v) in enumerate(ev):
        for j, d in enumerate(doms):
            vals = [s["metrics"].get("surface_rms") for s in v.get("per_shape", [])
                    if s.get("domain") == d and s["metrics"].get("surface_rms") is not None]
            if vals:
                mat[i, j] = float(np.mean(vals))
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    ax = axes[0]
    im = ax.imshow(np.log10(np.maximum(mat, 1e-5)), aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(doms))); ax.set_xticklabels([d.replace("_", " ") for d in doms], rotation=35, ha="right", fontsize=6.3)
    ax.set_yticks(np.arange(len(ev))); ax.set_yticklabels([_short(k, 28) for k, _ in ev], fontsize=6.3)
    for i in range(len(ev)):
        for j in range(len(doms)):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i,j]:.3f}", ha="center", va="center", fontsize=5.4,
                        color="white" if np.log10(max(mat[i, j], 1e-5)) < -1.4 else "black")
    ax.set_title("Evolved finalists: mean test RMS by geometry domain")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="log10 RMS")
    ax = axes[1]
    # best existing baseline per domain vs best evolved overall
    ex = [(k, v) for k, v in b.items() if not v.get("kind", "").startswith("evolved")]
    best_ev = ev[0][1]
    best_ex = min(ex, key=lambda kv: (kv[1]["mean_surface_rms"], kv[1]["mean_bytes"]))
    x = np.arange(len(doms))
    def dom_mean(rec, key):
        out = []
        for d in doms:
            vals = [s[key] for s in rec.get("per_shape", []) if s.get("domain") == d and s.get(key) is not None]
            out.append(float(np.mean(vals)) if vals else 0.0)
        return out
    axes[1].bar(x - 0.2, dom_mean(best_ev, "bytes"), width=0.4, color=C_BLUE, label="best evolved RMS")
    axes[1].bar(x + 0.2, dom_mean(best_ex[1], "bytes"), width=0.4, color=C_GRAY, label=f"best existing: {_short(best_ex[0], 20)}")
    _bar_labels(axes[1], [d.replace("_", " ") for d in doms], rot=35, size=6.3)
    axes[1].set_yscale("log"); axes[1].set_ylabel("mean complete bytes (log)")
    axes[1].set_title("Domain storage: best evolved vs best existing baseline")
    axes[1].legend(fontsize=6.2)
    _save(fig, "benchmark_domains")


def fig_knowledge_library(res: Dict[str, Any]):
    e15 = res["experiments"]["E15_library_knowledge"]
    counts = e15["knowledge_archive"].get("counts", {})
    lib_count = e15["library"].get("algorithm_count", 0)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    labels = ["successful", "failed", "failure\nconditions", "library\nalgorithms", "transfer\ntemplates"]
    vals = [counts.get("successful", 0), counts.get("failed", 0), counts.get("failure_conditions", 0),
            lib_count, e15["knowledge_archive"].get("transfer_template_count", 0)]
    ax.bar(labels, vals, color=[C_GREEN, C_RED, C_ORANGE, C_BLUE, C_PURPLE])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.3, str(v), ha="center", fontsize=7)
    ax.set_ylabel("entries"); ax.set_title("Knowledge archive and reusable library counts")
    # operation frequency across library genomes
    ax = axes[1]
    lib = res["experiments"].get("E12_final_benchmark", {}).get("algorithms", {})
    op_counts: Dict[str, int] = {}
    for k, v in lib.items():
        if v.get("kind", "").startswith("evolved"):
            for op in v.get("ops", []):
                op_counts[op] = op_counts.get(op, 0) + 1
    if op_counts:
        items = sorted(op_counts.items(), key=lambda kv: -kv[1])[:14]
        ax.barh([a[0].replace("_", " ") for a in reversed(items)], [a[1] for a in reversed(items)], color=C_TEAL)
        ax.set_xlabel("finalist algorithms using operation")
        ax.set_title("Operation reuse across benchmarked evolved finalists")
    _save(fig, "knowledge_library")


def fig_promotion_gate(res: Dict[str, Any]):
    gates = res["experiments"]["E14_promotion_gate"].get("gates", [])
    if not gates:
        return
    checks = [c["check"] for c in gates[0]["checks"]]
    mat = np.zeros((len(checks), len(gates)))
    for j, g in enumerate(gates):
        cmap = {c["check"]: c["passed"] for c in g["checks"]}
        for i, name in enumerate(checks):
            mat[i, j] = 1.0 if cmap.get(name) else 0.0
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    im = ax.imshow(mat, aspect="auto", cmap=ListedColormap([C_RED, C_GREEN]), vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(gates)))
    ax.set_xticklabels([f"{g['algorithm_name'].replace('evolved_','')}\n{g['passed']}/{g['total']} {g['promotion_status']}" for g in gates],
                       rotation=18, ha="right", fontsize=6.3)
    ax.set_yticks(np.arange(len(checks))); ax.set_yticklabels([c.replace("_", " ") for c in checks], fontsize=7)
    for i in range(len(checks)):
        for j in range(len(gates)):
            ax.text(j, i, "PASS" if mat[i, j] else "FAIL", ha="center", va="center", fontsize=5.7, color="white", fontweight="bold")
    ax.set_title("Strict promotion gate: automated checks (pending human review even when passing)")
    _save(fig, "promotion_gate")


def generate_all(results_path: str | Path) -> List[str]:
    res = json.loads(Path(results_path).read_text())
    figs = [fig_overview, fig_dataset, fig_architecture, fig_search_trace, fig_pareto,
            fig_gpu_anchors, fig_specialization, fig_composition, fig_hypotheses,
            fig_cegis, fig_transfer, fig_ablations, fig_benchmark_domains,
            fig_knowledge_library, fig_promotion_gate]
    for fn in figs:
        fn(res)
    after = set(OUT.glob("geometry_evolution_*.png"))
    return sorted(str(p.relative_to(ROOT)) for p in after)


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else ROOT / "assets" / "prototypes" / "geometry_evolution_results.json"
    generate_all(p)
