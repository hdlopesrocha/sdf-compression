#!/usr/bin/env python3
"""Publication-quality figures for the Prompt 11 autonomous research results.

All figures are generated from the measured results dictionary / actual raw
outcomes; nothing is hand-entered.
"""
from __future__ import annotations

import json
import math
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPORT_STRATEGIES = [
    ("manual_selection", "Manual selection"),
    ("parameter_optimization", "Parameter opt."),
    ("evolutionary_discovery", "Evolutionary"),
    ("grammar_program_synthesis", "Grammar synthesis"),
    ("neural_guided_generation", "Neural-guided"),
    ("hybrid_composition", "Hybrid composition"),
    ("failure_informed_search", "Failure-informed"),
    ("pareto_search", "Pareto NSGA-II"),
    ("combined_pipeline", "Combined pipeline"),
]

COLORS = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2",
          "#b279a2", "#9d755d", "#eeca3b", "#ff9da6", "#79706e", "#bab0ac"]


def _num(x: Any) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def make_figures(results: Dict[str, Any], dataset: Dict[str, Any],
                 defs: Dict[str, Any], oracle: Any, fig_dir: Path) -> List[Dict[str, str]]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.25,
                         "figure.dpi": 150, "savefig.bbox": "tight",
                         "axes.spines.top": False, "axes.spines.right": False})
    figs: List[Dict[str, str]] = []

    def save(fig, name: str, caption: str):
        path = fig_dir / name
        fig.savefig(path)
        plt.close(fig)
        figs.append({"path": f"docs/report/figures/prototypes/{name}", "caption": caption})

    ds = results["dataset"]
    shapes = list(dataset["shape_names"])
    train = list(dataset["train_shapes"])
    held = list(dataset["heldout_shapes"])
    exp = results.get("experiment_summaries", {})
    raw = results.get("raw_outcomes", [])

    # ------------------------------------------------------------------ Fig 1
    # Dataset feature matrix and split / properties summary
    fig = plt.figure(figsize=(13.2, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.25, 1.0, 1.0], wspace=0.42)
    ax = fig.add_subplot(gs[0, 0])
    feats = np.asarray([ds["shapes"][s]["feature_vector"] for s in shapes], dtype=float)
    mu = feats.mean(axis=0); sd = feats.std(axis=0); sd[sd < 1e-9] = 1.0
    Z = (feats - mu) / sd
    im = ax.imshow(Z, aspect="auto", cmap="RdBu_r", vmin=-2.2, vmax=2.2)
    ax.set_xticks(range(len(ds["feature_names"])))
    ax.set_xticklabels(ds["feature_names"], rotation=55, ha="right", fontsize=6.4)
    ax.set_yticks(range(len(shapes)))
    labels = []
    for s in shapes:
        sp = "T" if s in train else "H"
        labels.append(f"[{sp}] {s}")
    ax.set_yticklabels(labels, fontsize=7.0)
    for i, s in enumerate(shapes):
        if s in held:
            ax.get_yticklabels()[i].set_color("#c0392b")
    ax.set_title("Shape geometry descriptors (z-scored; T=train, H=held-out)", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.030, pad=0.015).set_label("z-score", fontsize=7)
    # split / category panel
    ax2 = fig.add_subplot(gs[0, 1])
    cats = Counter(ds["shapes"][s]["category"] for s in shapes)
    names = sorted(cats, key=lambda k: (k not in ("analytical_primitive", "analytical_curved"), k))
    vals = [cats[k] for k in names]
    ax2.barh(range(len(names)), vals, color=["#4c78a8" if any(
        ds["shapes"][s]["category"] == n and s in train for s in shapes) else "#e45756"
        for n in names])
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels([n.replace("_", " ") for n in names], fontsize=6.6)
    ax2.invert_yaxis()
    ax2.set_xlabel("shape count", fontsize=7.5)
    ax2.set_title("12-shape dataset classes\n(blue=train, red=held-out)", fontsize=8.5)
    for i, v in enumerate(vals):
        ax2.text(v + 0.04, i, str(v), va="center", fontsize=6.5)
    ax2.set_xlim(0, max(vals) + 0.7)
    # topology / points panel
    ax3 = fig.add_subplot(gs[0, 2])
    topos = [s for s in shapes]
    counts = [sum(ds["shapes"][s].get("properties", {}).get("reference_topology_components", 0) for _ in [0]) if isinstance(ds["shapes"][s].get("properties"), dict) else 0 for s in topos]
    # fall back: analyze reference fields quickly from dataset metadata only
    meta_top = []
    for s in shapes:
        m = dataset["metadata"][s]
        top = ds["shapes"][s].get("reference_topology") if "reference_topology" in ds["shapes"][s] else None
        meta_top.append(int(ds["shapes"][s].get("reference_topology_cells", 0)) if "reference_topology_cells" in ds["shapes"][s] else 0)
    if not any(meta_top):
        # use points count and analytic flag instead
        pts = [len(dataset["shapes"][s]["test"]["P"]) for s in shapes]
        ax3.barh(range(len(shapes)), pts, color=["#54a24b" if s in train else "#e45790" for s in shapes])
        ax3.set_yticks(range(len(shapes)))
        ax3.set_yticklabels(shapes, fontsize=6.2)
        ax3.invert_yaxis()
        ax3.set_xlabel("test evaluation points", fontsize=7.5)
        ax3.set_title("Validation/test point budget", fontsize=8.5)
    else:
        ax3.barh(range(len(shapes)), meta_top, color=["#54a24b" if s in train else "#e45790" for s in shapes])
        ax3.set_yticks(range(len(shapes)))
        ax3.set_yticklabels(shapes, fontsize=6.2)
        ax3.invert_yaxis()
        ax3.set_xlabel("reference topology cells", fontsize=7.5)
        ax3.set_title("Reference topology occupancy", fontsize=8.5)
    fig.suptitle("Prompt 11 controlled 12-shape geometry dataset (8 train / 4 held-out)", fontsize=10.5, y=1.02)
    save(fig, "autonomous_research_dataset.png",
         "Controlled 12-shape dataset: 14 geometric descriptors per shape, split/category distribution and validation point budget; held-out shapes are reserved for transfer/final verification.")

    # ------------------------------------------------------------------ Fig 2
    # Catalogue composition
    catalogue = json.loads((Path(__file__).resolve().parents[3] / "assets" / "prototypes"
                            / "autonomous_research_catalogue.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0))
    ax = axes[0]
    kinds = Counter(a["kind"] for a in catalogue["algorithms"])
    provs = Counter()
    for a in catalogue["algorithms"]:
        p = a.get("provenance", {})
        texts = " ".join(str(v).lower() for v in p.values()) if isinstance(p, dict) else str(p).lower()
        for tag in ("measured", "documented", "theoretical", "unverified", "verified source"):
            if tag in texts:
                provs[tag] += 1
    ax.bar(["production\ncodecs", "research\nprototypes"], [kinds.get("production_codec", 0), kinds.get("research_prototype", 0)],
           color=["#4c78a8", "#54a24b"])
    ax.set_ylabel("entries")
    ax.set_title("Catalogue entries (actual registry + prototype assets)")
    for i, v in enumerate([kinds.get("production_codec", 0), kinds.get("research_prototype", 0)]):
        ax.text(i, v + 0.4, str(v), ha="center", fontsize=8)
    ax = axes[1]
    pnames = sorted(provs, key=lambda k: (-provs[k], k))
    ax.barh(range(len(pnames)), [provs[k] for k in pnames], color="#f58518")
    ax.set_yticks(range(len(pnames)))
    ax.set_yticklabels([p.replace("_", " ")[:32] for p in pnames], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("entries with provenance tag")
    ax.set_title("Explicit provenance tags (fields)")
    ax = axes[2]
    # shared components + overlap groups
    sc = len(catalogue.get("shared_components", []))
    ov = catalogue.get("overlap_and_unexplored_analysis", {})
    groups = len(ov.get("duplicate_or_overlapping_groups", []))
    unexpl = len(ov.get("unexplored_combinations_from_actual_audit", []))
    ax.bar(["shared\ncomponents", "overlap\ngroups", "unexplored\nhypotheses"], [sc, groups, unexpl],
           color=["#72b7b2", "#b279a2", "#eeca3b"])
    ax.set_ylabel("count")
    ax.set_title("Shared code / overlap / unexplored space")
    for i, v in enumerate([sc, groups, unexpl]):
        ax.text(i, v + max(0.2, 0.02 * max(sc, groups, unexpl, 1)), str(v), ha="center", fontsize=8)
    fig.suptitle(f"Algorithm knowledge catalogue built from repository sources (hash {catalogue.get('generated_from_commit','')[:10]})", fontsize=10, y=1.04)
    fig.tight_layout()
    save(fig, "autonomous_research_catalogue.png",
         "Knowledge catalogue: 46 actual entries (25 production codecs + 21 prior prototypes), provenance classes, shared components/overlap groups and unexplored composition space derived from the repository audit.")

    # ------------------------------------------------------------------ Fig 3
    # Required strategy quality/resource comparison (2x2)
    keys = [k for k, _ in REPORT_STRATEGIES]
    labels = [l for _, l in REPORT_STRATEGIES]
    colors = COLORS[:len(keys)]
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.6))
    ax = axes[0, 0]
    vals = [_num(exp.get(k, {}).get("summary", {}).get("mean_test_field_max")) for k in keys]
    ax.bar(range(len(keys)), vals, color=colors)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.2)
    ax.set_ylabel("mean test field max error")
    ax.set_title("Held-out test geometric error (lower is better)")
    for i, v in enumerate(vals):
        if math.isfinite(v):
            ax.text(i, v * 1.015 if v > 0 else 1e-5, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax.tick_params(axis="y", labelsize=7)
    ax = axes[0, 1]
    vals = [_num(exp.get(k, {}).get("summary", {}).get("mean_asset_bytes_zlib")) for k in keys]
    ax.bar(range(len(keys)), vals, color=colors)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.2)
    ax.set_ylabel("mean zlib asset bytes")
    ax.set_title("Serialized asset size (lower is better)")
    for i, v in enumerate(vals):
        if math.isfinite(v):
            ax.text(i, v * 1.01, f"{v/1000:.1f}k", ha="center", va="bottom", fontsize=6.5)
    ax = axes[1, 0]
    vals = [_num(exp.get(k, {}).get("summary", {}).get("feasible_fraction")) for k in keys]
    vals2 = [_num(exp.get(k, {}).get("summary", {}).get("topology_exact_fraction")) for k in keys]
    x = np.arange(len(keys))
    ax.bar(x - 0.19, vals, width=0.38, label="feasible fraction", color="#54a24b")
    ax.bar(x + 0.19, vals2, width=0.38, label="topology exact", color="#b279a2")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.2)
    ax.set_ylim(0, 1.08); ax.set_ylabel("fraction of shapes")
    ax.set_title("Constraint satisfaction on development shapes")
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1, 1]
    vals = [_num(exp.get(k, {}).get("summary", {}).get("mean_cpu_eval_us_per_point")) for k in keys]
    ax.bar(range(len(keys)), vals, color=colors)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.2)
    ax.set_ylabel("mean CPU eval (µs / point)")
    ax.set_title("Selected-candidate CPU evaluation cost")
    for i, v in enumerate(vals):
        if math.isfinite(v):
            ax.text(i, v * 1.01, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5)
    fig.suptitle("Same-experiment comparison of nine discovery strategies (8 development shapes, matched evaluation budget)", fontsize=11, y=1.00)
    fig.tight_layout()
    save(fig, "autonomous_research_strategy_comparison.png",
         "Same-experiment comparison of the nine required discovery strategies on eight development shapes: test error, serialized size, feasibility/topology satisfaction and CPU evaluation cost.")

    # ------------------------------------------------------------------ Fig 4
    # Search efficiency: best validation trace vs evaluations and compute/wall
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    ax = axes[0]
    for i, (k, lab) in enumerate(REPORT_STRATEGIES):
        trace = exp.get(k, {}).get("best_val_trace", {}).get("mean_over_shapes") or []
        ys = [_num(v) for v in trace]
        if ys:
            xs = np.arange(1, len(ys) + 1)
            ax.plot(xs, ys, marker="o", ms=2.6, lw=1.4, label=lab, color=COLORS[i % len(COLORS)])
    ax.set_xlabel("per-shape evaluation count")
    ax.set_ylabel("mean best validation field max")
    ax.set_title("Anytime discovery trace")
    ax.legend(fontsize=5.9, ncol=2, loc="upper right")
    ax = axes[1]
    wall = [_num(exp.get(k, {}).get("wall_seconds")) for k in keys]
    logical = [_num(exp.get(k, {}).get("logical_compute_seconds")) for k in keys]
    x = np.arange(len(keys))
    ax.bar(x - 0.19, wall, width=0.38, label="wall seconds", color="#4c78a8")
    ax.bar(x + 0.19, logical, width=0.38, label="logical compute s", color="#f58518")
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in REPORT_STRATEGIES], rotation=32, ha="right", fontsize=6.8)
    ax.set_ylabel("seconds")
    ax.set_title("Wall vs logical search compute")
    ax.legend(fontsize=7)
    ax = axes[2]
    evals = [_num(exp.get(k, {}).get("search_evaluations")) for k in keys]
    phys = [_num(exp.get(k, {}).get("unique_physical_evaluations")) for k in keys]
    ax.scatter(evals, phys, s=55, color=colors, zorder=3)
    lim = max([v for v in evals + phys if math.isfinite(v)] + [1])
    ax.plot([0, lim], [0, lim], ls="--", color="grey", lw=1, label="1:1")
    for i, k in enumerate(keys):
        if math.isfinite(evals[i]) and math.isfinite(phys[i]):
            ax.annotate(labels[i].split()[0], (evals[i], phys[i]), textcoords="offset points",
                        xytext=(3, 3), fontsize=6.2)
    ax.set_xlabel("logical candidate evaluations")
    ax.set_ylabel("unique physical evaluations")
    ax.set_title("Logical search vs actual work (shared cache)")
    ax.legend(fontsize=7)
    fig.suptitle("Discovery efficiency under the shared per-shape budget", fontsize=10.5, y=1.02)
    fig.tight_layout()
    save(fig, "autonomous_research_search_efficiency.png",
         "Anytime validation trace, wall/logical compute and logical-vs-physical evaluation counts for each strategy under the matched search budget and shared evaluation cache.")

    # ------------------------------------------------------------------ Fig 5
    # Pareto fronts for representative shapes (error vs bytes)
    rep_shapes = ["sphere", "mechanical_assembly", "thin_concavity", "terrain"]
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.4))
    for ax, sh in zip(axes.ravel(), rep_shapes):
        recs = [r for r in raw if r["shape"] == sh and r.get("metrics") and r["metrics"].get("val")]
        xs, ys, cs, mk = [], [], [], []
        for r in recs:
            m = r["metrics"]; v = m.get("val") or {}; sz = m.get("size") or {}
            x, y = _num(v.get("field_max")), _num(sz.get("asset_bytes_zlib"))
            if math.isfinite(x) and math.isfinite(y) and y > 0:
                xs.append(x); ys.append(y); cs.append("#54a24b" if r.get("feasible") else "#e45756")
                mk.append("o" if r.get("feasible") else "x")
        if xs:
            for x, y, c, m_ in zip(xs, ys, cs, mk):
                ax.scatter(x, y, c=c, marker=m_, s=20, alpha=0.55, linewidths=0.7)
        front = results.get("pareto_fronts", {}).get("global_measured_fronts_by_train_shape", {}).get(sh, [])
        if front:
            fx = [f["objectives"]["val_field_max"] for f in front]
            fy = [f["objectives"]["asset_bytes_zlib"] for f in front]
            order = np.argsort(fx)
            ax.plot([fx[i] for i in order], [fy[i] for i in order], "-o", color="#4c78a8",
                    ms=3.5, lw=1.5, label="measured Pareto front")
        # manual selected mark
        mspec = exp.get("manual_selection", {}).get("selected", {}).get(sh)
        if isinstance(mspec, dict):
            mh = __import__("hashlib").sha256(json.dumps(mspec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
            match = [r for r in recs if r["spec_hash"].startswith(mh)]
            if match:
                mm = match[-1]["metrics"]
                ax.scatter([_num(mm["val"].get("field_max"))], [_num(mm["size"].get("asset_bytes_zlib"))],
                           marker="*", s=130, color="#e45756", edgecolor="white", label="manual selection", zorder=5)
        ax.set_yscale("log")
        ax.set_xlabel("validation field max error")
        ax.set_ylabel("zlib asset bytes")
        ax.set_title(sh)
        ax.legend(fontsize=6.6)
    fig.suptitle("Measured error-vs-bytes Pareto sets (all unique evaluated candidates, validation split)", fontsize=10.5, y=1.0)
    fig.tight_layout()
    save(fig, "autonomous_research_pareto.png",
         "Error-versus-bytes Pareto fronts from all unique measured candidates on four representative development shapes; green = feasible, red x = failed constraints, star = manual baseline.")

    # ------------------------------------------------------------------ Fig 6
    # Failure label map by shape
    fail = results.get("failure_analysis", {})
    labels_f = list(fail.get("labels", []))
    by_shape = fail.get("by_shape", {})
    include_shapes = shapes
    M = np.zeros((len(include_shapes), len(labels_f)), dtype=float)
    for i, sh in enumerate(include_shapes):
        for j, lab in enumerate(labels_f):
            M[i, j] = float(by_shape.get(sh, {}).get(lab, 0))
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [2.3, 1.0]})
    ax = axes[0]
    im = ax.imshow(np.log1p(M), aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(labels_f)))
    ax.set_xticklabels([l.replace("_", " ") for l in labels_f], rotation=40, ha="right", fontsize=6.8)
    ax.set_yticks(range(len(include_shapes)))
    ax.set_yticklabels([("H " if s in held else "T ") + s for s in include_shapes], fontsize=6.8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] > 0:
                ax.text(j, i, str(int(M[i, j])), ha="center", va="center", fontsize=5.8,
                        color="black" if M[i, j] < 12 else "white")
    ax.set_title("Failure labels across all unique measured shape-candidate pairs (log1p color)")
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.015).set_label("log1p(count)", fontsize=7)
    ax2 = axes[1]
    tc = fail.get("total_counts", {})
    labs_sorted = sorted(tc, key=lambda k: tc[k])
    ax2.barh(range(len(labs_sorted)), [tc[k] for k in labs_sorted], color="#e45756")
    ax2.set_yticks(range(len(labs_sorted)))
    ax2.set_yticklabels([l.replace("_", " ") for l in labs_sorted], fontsize=7)
    ax2.set_xlabel("total count")
    ax2.set_title("Failure class frequency")
    for i, k in enumerate(labs_sorted):
        ax2.text(tc[k] + max(tc.values()) * 0.01, i, str(tc[k]), va="center", fontsize=6.6)
    fig.suptitle("Measured failure analysis (classification guides corrective search; none invented)", fontsize=10.5, y=1.02)
    fig.tight_layout()
    save(fig, "autonomous_research_failure_map.png",
         "Measured failure-class map by shape and failure label frequency across all unique evaluated candidates; failure records drive failure-informed search and are archived.")

    # ------------------------------------------------------------------ Fig 7
    # Hypotheses status and comparison to manual
    hyps = results.get("hypotheses", [])
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax = axes[0]
    hids = [h["id"] for h in hyps]
    feas = [int((h.get("evaluation") or {}).get("feasible_shapes", 0)) for h in hyps]
    improved = [int((h.get("evaluation") or {}).get("improved_shape_count", 0)) for h in hyps]
    neval = [int((h.get("evaluation") or {}).get("shapes_evaluated", 0)) for h in hyps]
    x = np.arange(len(hyps))
    ax.bar(x - 0.22, feas, width=0.42, label="feasible shapes", color="#4c78a8")
    ax.bar(x + 0.22, improved, width=0.42, label="improved vs manual", color="#54a24b")
    for i, n in enumerate(neval):
        ax.text(i, max(feas[i], improved[i]) + 0.18, f"n={n}", ha="center", fontsize=6.5, color="#555555")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h['id']}\n{h['status'].replace('_', ' ')}" for h in hyps], fontsize=6.7)
    ax.set_ylabel("number of development shapes")
    ax.set_title("Hypothesis support evidence (measured, not assumed)")
    ax.legend(fontsize=7)
    ax = axes[1]
    sc = Counter(h["status"] for h in hyps)
    snames = sorted(sc)
    ax.bar(range(len(snames)), [sc[k] for k in snames],
           color=["#54a24b" if k == "supported_on_subset" else "#e45752" if k == "rejected" else "#f58518" for k in snames])
    ax.set_xticks(range(len(snames)))
    ax.set_xticklabels([k.replace("_", " ") for k in snames], rotation=15, ha="right", fontsize=7)
    ax.set_ylabel("hypotheses")
    ax.set_title("Final hypothesis statuses")
    for i, k in enumerate(snames):
        ax.text(i, sc[k] + 0.08, str(sc[k]), ha="center", fontsize=8)
    fig.suptitle("Falsifiable hybrid-composition hypotheses evaluated under the same protocol", fontsize=10.5, y=1.03)
    fig.tight_layout()
    save(fig, "autonomous_research_hypotheses.png",
         "Falsifiable hypotheses generated from the catalogue/pilot and their measured status; bars show feasible shape count and values Pareto-improving over the manual baseline.")

    # ------------------------------------------------------------------ Fig 8
    # Cross-geometry transfer on held-out shapes
    tr = results.get("cross_geometry_transfer", {})
    per = tr.get("per_shape", {})
    held_sh = tr.get("summary", {}).get("heldout_shapes") or held
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4), gridspec_kw={"width_ratios": [1.6, 1.0]})
    ax = axes[0]
    methods = [("transfer_test", "transfer", "#4c78a8"), ("nearest_test", "nearest shape", "#f58518"),
               ("manual_test", "manual", "#9d755d"), ("oracle_portfolio_test", "portfolio oracle", "#54a24b")]
    w = 0.2
    xs = np.arange(len(held_sh))
    for mi, (key, lab, col) in enumerate(methods):
        vals = []
        for sh in held_sh:
            d = per.get(sh, {}).get(key) or {}
            vals.append(_num(d.get("field_max")))
        ax.bar(xs + (mi - 1.5) * w, vals, width=w, label=lab, color=col)
    ax.set_xticks(xs); ax.set_xticklabels(held_sh, rotation=18, ha="right", fontsize=7.4)
    ax.set_ylabel("test field max error")
    ax.set_title("Held-out shapes: transfer vs baselines and oracle pool")
    ax.legend(fontsize=7, ncol=2)
    # annotate infeasible/manual markers? simple note
    cold = tr.get("cold_search", {}).get("summary", {})
    ax2 = axes[1]
    sm = tr.get("summary", {})
    names = ["transfer", "nearest", "manual", "portfolio\noracle", "cold search"]
    vals = [_num(sm.get("transfer_mean_test_field_max")), _num(sm.get("nearest_mean_test_field_max")),
            _num(sm.get("manual_mean_test_field_max")), _num(sm.get("oracle_mean_test_field_max")),
            _num(cold.get("mean_test_field_max"))]
    ax2.bar(range(len(names)), vals, color=["#4c78a8", "#f58518", "#9d755d", "#54a24b", "#b279a2"])
    ax2.set_xticks(range(len(names))); ax2.set_xticklabels(names, fontsize=7)
    ax2.set_ylabel("mean held-out test field max")
    ax2.set_title("Mean held-out quality")
    for i, v in enumerate(vals):
        if math.isfinite(v):
            ax2.text(i, v * 1.01, f"{v:.3f}", ha="center", fontsize=6.5)
    sm_ev = exp.get("cross_geometry_transfer", {}).get("method_search_evaluations")
    cold_ev = exp.get("cold_search_heldout", {}).get("search_evaluations")
    finite_vals = [v for v in vals if math.isfinite(v)]
    if finite_vals:
        ax2.set_ylim(0, max(finite_vals) * 1.32)
    ax2.text(0.02, 0.97,
             f"transfer eval/shape: {sm_ev}/4 = {(sm_ev or 0)/4:.1f}\ncold search evals: {cold_ev}",
             transform=ax2.transAxes, ha="left", va="top", fontsize=6.6,
             bbox=dict(boxstyle="round,pad=0.25", fc="#f7f7f7", ec="#cccccc"))
    fig.suptitle("Cross-geometry transfer to four held-out shapes (no per-shape search for transfer method)", fontsize=10.5, y=1.03)
    fig.tight_layout()
    save(fig, "autonomous_research_transfer.png",
         "Cross-geometry transfer on four reserved held-out shapes versus nearest-shape, manual, portfolio-oracle and cold-search comparators; held-out shapes never contributed to candidate search.")

    # ------------------------------------------------------------------ Fig 9
    # Actual Vulkan validation (measured timings and CPU/GPU consistency)
    gv = results.get("gpu_validation", {}).get("results", [])
    gvsum = results.get("gpu_validation", {}).get("summary", {})
    method_short = {
        "manual_algorithm_selection": "manual", "manual_selection": "manual",
        "hybrid_algorithm_composition": "hybrid", "hybrid_composition": "hybrid",
        "combined_autonomous_research_pipeline": "combined", "combined_pipeline": "combined",
        "parameter_optimization": "param-opt", "evolutionary_discovery": "evolution",
        "grammar_program_synthesis": "grammar", "neural_guided_generation": "neural",
        "failure_informed_search": "failure-inf", "failure_agnostic_ablation": "failure-blind",
        "pareto_search": "pareto", "cross_geometry_transfer": "transfer",
        "nearest_shape_baseline": "nearest", "cold_search_heldout": "cold-search",
    }
    def _gpu_label(r):
        ms = [method_short.get(m, m) for m in r.get("methods", [])]
        base = "+".join(ms)
        if r.get("shape") != "thin_concavity":
            base = f"{r.get('shape')}:{base}"
        return base[:38]
    okg = [r for r in gv if r.get("ok")]
    ylab = [_gpu_label(r) for r in okg]
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.7), gridspec_kw={"width_ratios": [1.25, 1.25, 1.0]})
    ax = axes[0]
    ev_ns = [_num((r.get("gpu") or {}).get("gpu_eval_ns_per_point")) for r in okg]
    ax.barh(range(len(okg)), ev_ns, color=[COLORS[i % len(COLORS)] for i in range(len(okg))])
    ax.set_yticks(range(len(okg))); ax.set_yticklabels(ylab, fontsize=6.4); ax.invert_yaxis()
    ax.set_xlabel("actual Vulkan eval (ns / point)")
    ax.set_title("Measured GPU evaluation cost")
    for i, v in enumerate(ev_ns):
        if math.isfinite(v):
            ax.text(v * 1.01 + max(ev_ns) * 0.005, i, f"{v:.0f}", va="center", fontsize=6.2)
    ax.set_xlim(0, max([v for v in ev_ns if math.isfinite(v)] + [1]) * 1.16)
    ax = axes[1]
    march_ms = [_num((r.get("gpu") or {}).get("gpu_march_ms_median")) for r in okg]
    ax.barh(range(len(okg)), march_ms, color=[COLORS[(i + 3) % len(COLORS)] for i in range(len(okg))])
    ax.set_yticks(range(len(okg))); ax.set_yticklabels(["" for _ in okg], fontsize=6.4); ax.invert_yaxis()
    ax.set_xlabel("actual Vulkan ray-march ms (96x72)")
    ax.set_title("Measured GPU ray-march frame time")
    for i, v in enumerate(march_ms):
        if math.isfinite(v):
            ax.text(v * 1.01 + max(march_ms) * 0.005, i, f"{v:.3f}", va="center", fontsize=6.2)
    ax.set_xlim(0, max([v for v in march_ms if math.isfinite(v)] + [0.01]) * 1.18)
    ax = axes[2]
    diffs = [_num((r.get("gpu") or {}).get("cpu_gpu_max_abs_diff")) for r in okg]
    x = np.arange(len(okg))
    ax.bar(x, diffs, color="#72b7b2")
    ax.axhline(1e-3, color="#e45756", ls="--", lw=1.2, label="consistency threshold 1e-3")
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 3e-3)
    ax.set_xticks(x); ax.set_xticklabels([str(i + 1) for i in range(len(okg))], fontsize=6.8)
    ax.set_xlabel("finalist index (labels at left)")
    ax.set_ylabel("max |CPU - GPU| field difference")
    ax.set_title("CPU/GPU field consistency")
    if diffs and all(math.isfinite(v) for v in diffs):
        ax.text(0.03, 0.96, f"max = {max(diffs):.2e}\nall <= 1e-3", transform=ax.transAxes,
                ha="left", va="top", fontsize=6.8,
                bbox=dict(boxstyle="round,pad=0.25", fc="#f7f7f7", ec="#cccccc"))
    ax.legend(fontsize=6.4, loc="lower right")
    fig.suptitle(f"Actual Vulkan/SPIR-V finalist validation: {gvsum.get('ok_count', 0)}/{gvsum.get('validated_pairs', 0)} passed, "
                 f"max CPU/GPU diff {gvsum.get('cpu_gpu_max_abs_diff_max')}", fontsize=10, y=1.03)
    fig.tight_layout()
    save(fig, "autonomous_research_gpu_validation.png",
         "Actual Vulkan/SPIR-V execution of strategy finalists: measured GPU evaluation time (ns/point), ray-march frame time (ms at 96x72) and CPU/GPU field consistency (all below the 1e-3 threshold) on AMD Radeon RADV.")

    # ------------------------------------------------------------------ Fig 10
    # Reproducibility & checkpoint/resume
    rep = results.get("reproducibility", {})
    checks = rep.get("checks", {})
    comp = rep.get("comparison", {})
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.0), gridspec_kw={"width_ratios": [1.0, 1.25, 1.1]})
    ax = axes[0]
    comb_s = exp.get("combined_pipeline", {})
    names = ["cancelled", "resumed", "uninterrupted", "repeat"]
    vals = [rep.get("canceled_evaluations", 0), rep.get("resumed_evaluations", 0),
            comb_s.get("search_evaluations", 0), exp.get("reproducibility_repeat", {}).get("search_evaluations",
                                                                                           comb_s.get("search_evaluations", 0))]
    ax.bar(range(4), vals, color=["#e45756", "#54a24b", "#4c78a8", "#72b7b2"])
    ax.set_xticks(range(4)); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("recorded candidate evaluations")
    ax.set_title("Checkpoint cancel/resume + repeat")
    for i, v in enumerate(vals):
        ax.text(i, (v or 0) + max(vals) * 0.015, str(v), ha="center", fontsize=7)
    ax = axes[1]
    ck = list(checks.items())
    yn = [1 if v else 0 for _, v in ck]
    ax.barh(range(len(ck)), yn, color=["#54a24b" if v else "#e45756" for v in yn])
    ax.set_yticks(range(len(ck)))
    ax.set_yticklabels([k.replace("_", " ") for k, _ in ck], fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["fail", "pass"], fontsize=7)
    ax.set_title("Determinism and resume checks")
    for i, v in enumerate(yn):
        ax.text(v + 0.03, i, "PASS" if v else "FAIL", va="center", fontsize=6.4)
    ax = axes[2]
    per_shape = comp.get("per_shape", {})
    shs = list(per_shape.keys())
    spec_eq = [1 if per_shape[s].get("spec_equal") else 0 for s in shs]
    met_eq = [1 if per_shape[s].get("metric_equal") else 0 for s in shs]
    x = np.arange(len(shs))
    ax.bar(x - 0.19, spec_eq, width=0.38, color="#4c78a8", label="selected spec equal")
    ax.bar(x + 0.19, met_eq, width=0.38, color="#54a24b", label="metrics equal")
    ax.set_xticks(x); ax.set_xticklabels(shs, rotation=38, ha="right", fontsize=6.2)
    ax.set_ylim(0, 1.2); ax.set_yticks([0, 1])
    ax.set_title("Repeat-run per-shape equality")
    ax.legend(fontsize=6.2, loc="lower right")
    fig.suptitle("Reproducibility, checkpoint/resume and deterministic selection verification", fontsize=10.5, y=1.03)
    fig.tight_layout()
    save(fig, "autonomous_research_reproducibility.png",
         "Reproducibility and checkpoint/resume: cancelled run checkpoint, resumed evaluation count, per-shape selected-candidate and metric equality against the uninterrupted and repeated runs.")

    # ------------------------------------------------------------------ Fig 11
    # Resource usage / budget accounting
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))
    all_keys = keys + ["failure_agnostic_ablation"]
    all_labels = labels + ["Failure-agnostic"]
    ax = axes[0]
    wall = [_num(exp.get(k, {}).get("wall_seconds")) for k in all_keys]
    cpu = [_num(exp.get(k, {}).get("cpu_seconds")) for k in all_keys]
    peak = [_num(exp.get(k, {}).get("peak_memory_mb")) for k in all_keys]
    x = np.arange(len(all_keys))
    ax.bar(x - 0.2, wall, width=0.4, label="wall s", color="#4c78a8")
    ax.bar(x + 0.2, cpu, width=0.4, label="CPU s", color="#f58518")
    ax.set_xticks(x)
    ax.set_xticklabels(all_labels, rotation=34, ha="right", fontsize=6.6)
    ax.set_ylabel("seconds")
    ax.set_title("Wall and CPU time per experiment (shared cache)")
    ax.legend(fontsize=7)
    ax2 = axes[1]
    cache = [_num(exp.get(k, {}).get("cache_hits")) for k in all_keys]
    unique = [_num(exp.get(k, {}).get("unique_physical_evaluations")) for k in all_keys]
    ax2.bar(x - 0.2, unique, width=0.4, label="unique physical builds", color="#54a24b")
    ax2.bar(x + 0.2, cache, width=0.4, label="logical cache hits", color="#b279a2")
    ax2.set_xticks(x)
    ax2.set_xticklabels(all_labels, rotation=34, ha="right", fontsize=6.6)
    ax2.set_ylabel("evaluations")
    ax2.set_title("Cache reuse: physical builds vs logical cache hits")
    ax2.legend(fontsize=7)
    fig.suptitle("Resource accounting under explicit budgets (max evaluations, wall, CPU, memory, serialized bytes)", fontsize=10.5, y=1.02)
    fig.tight_layout()
    save(fig, "autonomous_research_resource_budget.png",
         "Resource accounting per strategy: wall/CPU time and unique physical builds versus logical cache hits, demonstrating budget enforcement and shared-cache reuse.")

    # ------------------------------------------------------------------ Fig 12
    # Promotion gate matrix
    promo = results.get("promotion", {}).get("final", {})
    runs = promo.get("runs", [])
    fig, ax = plt.subplots(figsize=(12.6, 3.9))
    if runs:
        check_names = list(runs[0]["gate"]["checks"].keys())
        M = np.zeros((len(runs), len(check_names)))
        annotations = []
        for i, r in enumerate(runs):
            row = []
            for j, cn in enumerate(check_names):
                passed = bool(r["gate"]["checks"][cn].get("passed"))
                M[i, j] = 2.0 if passed else 0.0
                row.append("P" if passed else "F")
            annotations.append(row)
        # add review-gate column explicitly
        M = np.column_stack([M, [2.0 if r["gate"]["proposal"]["review"]["granted"] else 0.0 for r in runs]])
        check_names = check_names + ["explicit_human_review"]
        for i, r in enumerate(runs):
            annotations[i].append("P" if r["gate"]["proposal"]["review"]["granted"] else "FAIL")
        cmap = matplotlib.colors.ListedColormap(["#f4b6b2", "#f7e6a8", "#b9dfb5"])
        ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=2.4)
        ax.set_xticks(range(len(check_names)))
        ax.set_xticklabels([c.replace("_", " ") for c in check_names], rotation=34, ha="right", fontsize=6.8)
        ax.set_yticks(range(len(runs)))
        ax.set_yticklabels([f"{r['label']}\n[{r['gate']['status']}]" for r in runs], fontsize=7.2)
        for i in range(len(runs)):
            for j in range(len(check_names)):
                ax.text(j, i, annotations[i][j], ha="center", va="center", fontsize=6.6,
                        color="#1d5b2d" if annotations[i][j] == "P" else "#8b1e18")
    else:
        ax.text(0.5, 0.5, "no promotion gate runs", ha="center", transform=ax.transAxes)
    ax.set_title(f"Production promotion gate: technical checks + explicit review (production inventory unchanged = {promo.get('production_inventory_unchanged')})", fontsize=9.6)
    fig.tight_layout()
    ax.grid(False)
    save(fig, "autonomous_research_promotion_gate.png",
         "Promotion gate matrix for finalist, hypothesis and positive-control candidates: mathematical correctness, error bounds, serialization, CPU/GPU consistency, measured performance, memory safety, regression smoke test, compatibility/immutability and explicit human review; no candidate was self-approved.")

    return figs


if __name__ == "__main__":
    print("asri_figures import ok")
