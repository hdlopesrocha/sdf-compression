"""Comparative advanced trainer benchmark runner and report generator."""
from __future__ import annotations

import json
import math
import os
import shutil
import statistics
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .config import ADVANCED_DEFAULTS, PRESETS


BASE_BUDGET: Dict[str, Any] = {
    "population": 4, "generations": 2, "samples": 120, "validation_samples": 48,
    "epochs": 3, "hidden": 8, "max_depth": 2, "max_nodes": 40, "max_lods": 3,
    "max_primitives": 12, "max_dictionary": 8, "max_instructions": 128,
    "time_limit": 60.0, "adaptive_probe_budget": 96, "compute_ablation": False,
    "verbose": False, "refine_pareto_candidates": 2, "optimizer_max_evals": 30,
    "optimizer_population": 6, "optimizer_context_samples": 24,
    "optimizer_promote_fraction": 0.35, "cma_sigma": 0.12, "lbfgs_steps": 4,
    "adam_steps": 4, "active_learning_interval": 1, "active_learning_batch": 8,
    "active_learning_max_total": 16, "topology_grid_res": 8,
    "map_elites_descriptors": ["primitives", "tree_depth", "dictionary_entries", "gpu_eval_cost"],
    "map_elites_resolutions": [3, 3, 3, 3], "novelty_k": 3, "novelty_archive_size": 24,
    "island_count": 4, "island_migration_interval": 2, "island_migration_size": 1,
    "multifidelity_stage1_fraction": 0.25, "multifidelity_promote_fraction": 0.5,
}


EXPERIMENTS: List[Dict[str, Any]] = [
    # Evolution comparison
    {"id": "evo_nsga2", "category": "evolution", "label": "NSGA-II baseline", "overrides": {}},
    {"id": "evo_nsga3", "category": "evolution", "label": "NSGA-III", "overrides": {"evolution_strategy": "nsga3"}},
    {"id": "evo_moead", "category": "evolution", "label": "MOEA/D (Tchebycheff)", "overrides": {"evolution_strategy": "moead"}},
    {"id": "evo_nsga2_mapelites", "category": "evolution", "label": "NSGA-II + MAP-Elites", "overrides": {"evolution_strategy": "nsga2", "diversity_strategy": "map-elites"}},
    {"id": "evo_hybrid_advanced", "category": "evolution", "label": "Hybrid advanced", "overrides": {
        "evolution_strategy": "nsga3", "parameter_optimizer": "hybrid", "mutation_policy": "contextual",
        "diversity_strategy": "islands", "evaluation_strategy": "multi-fidelity", "active_learning": True,
        "topology_loss": True, "optimize_lods": True, "simplify_candidates": True,
    }},
    # Parameter optimizer comparison (fixed structural/settings otherwise)
    {"id": "param_none", "category": "parameter_optimizer", "label": "None (random mutation only)", "overrides": {}},
    {"id": "param_cmaes", "category": "parameter_optimizer", "label": "CMA-ES", "overrides": {"parameter_optimizer": "cmaes"}},
    {"id": "param_de", "category": "parameter_optimizer", "label": "Differential Evolution", "overrides": {"parameter_optimizer": "differential-evolution"}},
    {"id": "param_lbfgs", "category": "parameter_optimizer", "label": "L-BFGS", "overrides": {"parameter_optimizer": "lbfgs"}},
    {"id": "param_hybrid", "category": "parameter_optimizer", "label": "CMA-ES + L-BFGS", "overrides": {"parameter_optimizer": "hybrid"}},
    # Mutation comparison
    {"id": "mut_fixed", "category": "mutation", "label": "Fixed probabilities", "overrides": {"mutation_policy": "fixed"}},
    {"id": "mut_ucb1", "category": "mutation", "label": "UCB1 bandit", "overrides": {"mutation_policy": "ucb1"}},
    {"id": "mut_thompson", "category": "mutation", "label": "Thompson Sampling", "overrides": {"mutation_policy": "thompson"}},
    {"id": "mut_contextual", "category": "mutation", "label": "Contextual LinUCB", "overrides": {"mutation_policy": "contextual"}},
    # Neural architecture comparison
    {"id": "neural_mlp", "category": "neural", "label": "MLP baseline", "overrides": {"neural_architecture": "mlp"}},
    {"id": "neural_siren", "category": "neural", "label": "SIREN", "overrides": {"neural_architecture": "siren", "siren_first_omega": 12.0}},
    {"id": "neural_hash_mlp", "category": "neural", "label": "Hash encoding MLP", "overrides": {"neural_architecture": "hash-mlp", "hash_levels": 3, "hash_features": 3, "hash_table_size": 64}},
    {"id": "neural_ensemble", "category": "neural", "label": "Neural ensemble", "overrides": {"neural_architecture": "ensemble", "ensemble_size": 2}},
    # Evaluation / active learning comparison
    {"id": "eval_single", "category": "evaluation", "label": "Single-fidelity", "overrides": {"evaluation_strategy": "single"}},
    {"id": "eval_multifidelity", "category": "evaluation", "label": "Multi-fidelity", "overrides": {"evaluation_strategy": "multi-fidelity"}},
    {"id": "eval_active_off", "category": "evaluation", "label": "Active learning off", "overrides": {"active_learning": False}},
    {"id": "eval_active_on", "category": "evaluation", "label": "Active learning on", "overrides": {"active_learning": True}},
    # Diversity comparison
    {"id": "div_none", "category": "diversity", "label": "Standard NSGA-II", "overrides": {"diversity_strategy": "none"}},
    {"id": "div_novelty", "category": "diversity", "label": "Novelty search", "overrides": {"diversity_strategy": "novelty"}},
    {"id": "div_mapelites", "category": "diversity", "label": "MAP-Elites", "overrides": {"diversity_strategy": "map-elites"}},
    {"id": "div_islands", "category": "diversity", "label": "Island model", "overrides": {"diversity_strategy": "islands"}},
]

METRICS_KEYS = [
    "sdf_rms", "surface_rms", "surface_max", "volume_rms", "volume_max",
    "interior_rms", "exterior_rms", "sign_mismatch_rate", "interior_sign_error",
    "exterior_sign_error", "volume_sign_accuracy", "normal_mean_deg",
    "primitives", "instructions",
    "dictionary_entries", "serialized_bytes", "fldd_bytes", "core_bytes", "memory_bytes",
    "gpu_eval_cost", "active_path_instructions_max", "lod_weighted_error", "lod_transition_rms",
    "topology_discrepancy", "topology_iou_placeholder", "validation_sdf_rms", "validation_surface_max",
    "validation_normal_deg", "validation_volume_rms", "validation_sign_mismatch_rate",
]


def _run_runtime_verification(nevs_path: str, binary: str = "build/sdfc") -> Dict[str, Any]:
    """Stage-4 runtime verification via the existing C++ inspection command when available."""
    out = {"available": False, "import_ok": False}
    if not (os.path.isfile(binary) and os.access(binary, os.X_OK) and os.path.isfile(nevs_path)):
        return out
    out["available"] = True
    try:
        proc = subprocess.run([binary, "inspect-neural", "--model", nevs_path],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
                              cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
        out["import_ok"] = proc.returncode == 0 and "nodes=" in proc.stdout
        out["output_tail"] = proc.stdout[-1000:]
        out["returncode"] = proc.returncode
    except Exception as exc:
        out["error"] = str(exc)
    return out


def _extract_run_record(res: Dict[str, Any], exp: Dict[str, Any], shape: str, seed: int,
                        elapsed: float, verify_runtime: bool = False) -> Dict[str, Any]:
    summary = res.get("summary", {})
    main = res.get("main_individual")
    m = dict(getattr(main, "metrics", {}) or {})
    adv = summary.get("advanced", {})
    val = m.get("validation", {}) if isinstance(m.get("validation"), dict) else {}
    lod_diag = summary.get("lod_diagnostics", {}) or {}
    rec: Dict[str, Any] = {
        "experiment": exp["id"], "category": exp["category"], "label": exp["label"],
        "shape": shape, "seed": int(seed), "wall_time_sec": float(elapsed),
        "overrides": exp.get("overrides", {}),
        "metrics": {k: m.get(k) for k in METRICS_KEYS if m.get(k) is not None},
        "validation": {k: val.get(k) for k in (
            "sdf_rms", "sdf_max", "surface_rms", "surface_max", "normal_mean_deg",
            "volume_rms", "sign_mismatch_rate", "volume_sign_accuracy") if k in val},
        "candidate_count": int(summary.get("candidates", 0)),
        "generations_completed": int(summary.get("generations_completed", 0)),
        "pareto_archive_size": int(adv.get("archive", {}).get("size", 0)),
        "pareto_archive_coverage": float(adv.get("archive", {}).get("coverage", 0.0)),
        "map_elites_size": int(adv.get("map_elites", {}).get("size", 0)),
        "map_elites_coverage": float(adv.get("map_elites", {}).get("coverage", 0.0)),
        "history_last_hypervolume": float((adv.get("archive_hypervolume_history") or [0.0])[-1]),
        "history": summary.get("history", []),
        "evaluation_stats": adv.get("evaluation_stats", summary.get("evaluation_stats", {})),
        "optimization_stats": adv.get("optimization", summary.get("optimization_stats", {})),
        "mutation_bandit": adv.get("mutation_bandit", summary.get("mutation_bandit", {})),
        "neural_info": {k: v for k, v in res.get("neural_info", {}).items()
                        if k in ("architecture", "backend", "initial_loss", "final_loss", "validation_loss", "hidden")},
        "active_learning_batches": len(adv.get("active_learning_history", [])),
        "active_learning_added": int(sum(h.get("added", 0) for h in adv.get("active_learning_history", []))),
        "lod_metrics": summary.get("lod_metrics", []),
        "lod_diagnostics": lod_diag,
        "archive_stats": adv.get("archive", {}),
        "islands": adv.get("islands", {}),
        "model_file": summary.get("files", {}).get("model_nevs", ""),
        "runtime_verification": None,
    }
    if verify_runtime and rec["model_file"]:
        rec["runtime_verification"] = _run_runtime_verification(rec["model_file"])
    return rec


def summarize_results(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate per-experiment medians and variability across seeds/shapes."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        groups.setdefault(r["experiment"], []).append(r)
    out = []
    for exp_id, rows in groups.items():
        def collect(path: Sequence[str]):
            vals = []
            for r in rows:
                cur: Any = r
                ok = True
                for p in path:
                    if isinstance(cur, dict) and p in cur:
                        cur = cur[p]
                    else:
                        ok = False; break
                if ok and isinstance(cur, (int, float)) and math.isfinite(float(cur)):
                    vals.append(float(cur))
            return vals
        def agg(path):
            vals = collect(path)
            if not vals:
                return {"median": None, "mean": None, "std": None, "min": None, "max": None, "n": 0}
            med = float(statistics.median(vals))
            mean = float(statistics.mean(vals))
            std = float(statistics.stdev(vals)) if len(vals) > 1 else 0.0
            return {"median": med, "mean": mean, "std": std, "min": min(vals), "max": max(vals), "n": len(vals)}
        label = rows[0]["label"]; category = rows[0]["category"]
        metrics = {}
        for k in METRICS_KEYS:
            metrics[k] = agg(("metrics", k))
        for k in ("sdf_rms", "surface_max", "normal_mean_deg", "volume_rms",
                  "sign_mismatch_rate", "volume_sign_accuracy"):
            metrics[f"validation_{k}"] = agg(("validation", k))
        out.extend([])
        out.append({
            "experiment": exp_id, "category": category, "label": label,
            "overrides": rows[0].get("overrides", {}),
            "seeds": sorted(set(r["seed"] for r in rows)),
            "shapes": sorted(set(r["shape"] for r in rows)),
            "runs": len(rows),
            "metrics": metrics,
            "wall_time_sec": agg(("wall_time_sec",)),
            "candidate_count": agg(("candidate_count",)),
            "pareto_archive_size": agg(("pareto_archive_size",)),
            "pareto_archive_coverage": agg(("pareto_archive_coverage",)),
            "map_elites_size": agg(("map_elites_size",)),
            "map_elites_coverage": agg(("map_elites_coverage",)),
            "hypervolume": agg(("history_last_hypervolume",)),
            "evaluation_cache_hits": agg(("evaluation_stats", "cache_hits")),
            "evaluation_stage3": agg(("evaluation_stats", "stage3")),
            "evaluation_early_rejected": agg(("evaluation_stats", "early_rejected")),
            "optimizer_accepted": agg(("optimization_stats", "accepted")),
            "optimizer_attempts": agg(("optimization_stats", "attempts")),
            "optimizer_nfev": agg(("optimization_stats", "total_nfev")),
            "active_learning_added": agg(("active_learning_added",)),
            "runtime_import_ok": all(bool((r.get("runtime_verification") or {}).get("import_ok", False))
                                     for r in rows) if rows and rows[0].get("runtime_verification") is not None else None,
        })
    return out


def write_benchmark_report(summary: Dict[str, Any], json_path: str, md_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    lines = []
    lines.append("# Neural Evolution Advanced Optimization Benchmark\n")
    lines.append(f"Generated: {summary.get('generated', '')}\n")
    lines.append("All numbers are measured trainer outputs from the same normalized inputs, budgets and deterministic seeds. "
                 "Quantization-aware validation evaluates the exported parameter precision; GPU timing is not claimed by this Python benchmark unless a runtime verification section explicitly reports it.\n")
    lines.append(f"- Base budget: `{json.dumps(summary.get('base_budget', {}), sort_keys=True)}`\n")
    lines.append(f"- Seeds: `{summary.get('seeds', [])}` · shapes: `{summary.get('shapes', [])}` · runs: {len(summary.get('records', []))}\n")
    lines.append("## Aggregated comparison (medians across seeds)\n")
    lines.append("| Category | Experiment | Runs | SDF RMS | Surface max | Normal deg | Primitives | Instructions | Serialized B | LSD bytes | LOD weighted | Topology | Wall s | Archive | Hypervolume | Candidate evals |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in summary.get("aggregated", []):
        m = row["metrics"]
        def fmt(key, d=5):
            v = m.get(key, {}).get("median") if key in m else row.get(key, {}).get("median")
            return f"{v:.{d}f}" if isinstance(v, (int, float)) else "—"
        def fmtint(key):
            v = row.get(key, {}).get("median")
            return f"{int(round(v))}" if isinstance(v, (int, float)) else "—"
        lines.append(f"| {row['category']} | {row['label']} | {row['runs']} | {fmt('sdf_rms')} | "
                     f"{fmt('surface_max')} | {fmt('normal_mean_deg', 2)} | {fmtint('primitives')} | "
                     f"{fmtint('instructions')} | {fmtint('serialized_bytes')} | {fmtint('fldd_bytes')} | "
                     f"{fmt('lod_weighted_error')} | {fmt('topology_discrepancy', 3)} | {fmt('wall_time_sec', 3)} | "
                     f"{fmtint('pareto_archive_size')} | {fmt('hypervolume', 3)} | {fmtint('candidate_count')} |")
    lines.append("\n## Variability across seeds (sample standard deviation)\n")
    lines.append("| Experiment | SDF RMS std | Surface max std | Normal std | Serialized bytes std | Wall s std |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in summary.get("aggregated", []):
        m = row["metrics"]
        def fstd(key, d=5):
            v = m.get(key, {}).get("std")
            return f"{v:.{d}f}" if isinstance(v, (int, float)) else "—"
        lines.append(f"| {row['label']} | {fstd('sdf_rms')} | {fstd('surface_max')} | {fstd('normal_mean_deg', 2)} | "
                     f"{fstd('serialized_bytes', 1)} | {row.get('wall_time_sec', {}).get('std', 0.0):.3f} |")
    lines.append("\n## Per-run records (quantized exported model metrics)\n")
    lines.append("| Experiment | Shape | Seed | SDF RMS | Surface max | Normal deg | Primitives | Instructions | Serialized B | FLDD valid | LOD weighted | Topology | Wall s |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for r in summary.get("records", []):
        m = r.get("metrics", {})
        def gm(k, d=5):
            v = m.get(k)
            return f"{float(v):.{d}f}" if isinstance(v, (int, float)) else "—"
        gi = lambda k: str(int(m[k])) if isinstance(m.get(k), (int, float)) else "—"
        lines.append(f"| {r['experiment']} | {r['shape']} | {r['seed']} | {gm('sdf_rms')} | {gm('surface_max')} | "
                     f"{gm('normal_mean_deg', 2)} | {gi('primitives')} | {gi('instructions')} | {gi('serialized_bytes')} | "
                     f"{m.get('fldd_valid', '—')} | {gm('lod_weighted_error')} | {gm('topology_discrepancy', 3)} | "
                     f"{r.get('wall_time_sec', 0.0):.3f} |")
    lines.append("\n## Notes and limitations\n")
    lines.append("- Metrics are CPU trainer measurements on the controlled benchmark budget; shared-machine wall times vary.")
    lines.append("- Topology diagnostics are empirical voxelized descriptors, explicitly not formal topological certificates.")
    lines.append("- LOD weighted error is computed from exported hierarchy cutoffs; standalone LOD sizes are training-side estimates unless separately exported and measured.")
    lines.append("- GPU evaluation cost is a structural instruction/traversal estimate in the Python trainer; actual Vulkan timings require `sdfc compare`/render hardware runs.")
    lines.append("- Single-seed/short-budget benchmark runs are for comparative research diagnostics, not universal performance claims.\n")
    os.makedirs(os.path.dirname(os.path.abspath(md_path)), exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run_benchmark(output_dir: str, shapes: Optional[Sequence[str]] = None,
                  seeds: Optional[Sequence[int]] = None,
                  experiment_ids: Optional[Sequence[str]] = None,
                  budget_overrides: Optional[Dict[str, Any]] = None,
                  verify_runtime: bool = False,
                  json_path: Optional[str] = None,
                  md_path: Optional[str] = None,
                  synthetic_dir: Optional[str] = None,
                  repo_root: Optional[str] = None) -> Dict[str, Any]:
    from ..evolution import TrainConfig, train
    from .synthetic import make_synthetic_shapes
    repo_root = repo_root or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    synthetic_dir = synthetic_dir or os.path.join(tempfile.mkdtemp(prefix="adv_bench_shapes_"), "shapes")
    shape_map = make_synthetic_shapes(synthetic_dir)
    # Add repository assets when present.
    rabbit = os.path.join(repo_root, "rabbit.obj")
    if os.path.isfile(rabbit):
        shape_map["rabbit"] = rabbit
    blob = os.path.join(repo_root, "assets", "symmetric_blob.obj")
    if os.path.isfile(blob):
        shape_map["symmetric_blob"] = blob
    default_shapes = ["torus"]
    shapes = list(shapes or default_shapes)
    missing = [s for s in shapes if s not in shape_map and not os.path.isfile(s)]
    if missing:
        raise ValueError(f"unknown benchmark shapes: {missing}; available: {sorted(shape_map)}")
    seeds = [int(s) for s in (seeds or [11, 23])]
    exps = [e for e in EXPERIMENTS if (experiment_ids is None or e["id"] in set(experiment_ids))]
    if experiment_ids is not None:
        wanted = set(experiment_ids)
        known = {e["id"] for e in EXPERIMENTS}
        unknown = sorted(wanted - known)
        if unknown:
            raise ValueError(f"unknown experiment ids: {unknown}")
    base_budget = dict(BASE_BUDGET)
    if budget_overrides:
        base_budget.update(budget_overrides)
    os.makedirs(output_dir, exist_ok=True)
    records: List[Dict[str, Any]] = []
    t_all = time.perf_counter()
    for shape in shapes:
        shape_path = shape_map.get(shape, shape)
        for exp in exps:
            for seed in seeds:
                run_dir = os.path.join(output_dir, "runs", f"{shape}_{exp['id']}_s{seed}")
                if os.path.isdir(run_dir):
                    shutil.rmtree(run_dir)
                os.makedirs(run_dir, exist_ok=True)
                cfg_kwargs = dict(base_budget)
                cfg_kwargs.update(exp.get("overrides", {}))
                cfg_kwargs.update({"input_path": shape_path, "output_dir": run_dir, "seed": int(seed)})
                cfg = TrainConfig(**cfg_kwargs)
                t0 = time.perf_counter()
                try:
                    res = train(cfg)
                    elapsed = time.perf_counter() - t0
                    rec = _extract_run_record(res, exp, os.path.basename(shape_path), int(seed),
                                              elapsed, verify_runtime=verify_runtime)
                    rec["status"] = "ok"
                except Exception as exc:
                    elapsed = time.perf_counter() - t0
                    rec = {"experiment": exp["id"], "category": exp["category"], "label": exp["label"],
                           "shape": os.path.basename(shape_path), "seed": int(seed),
                           "wall_time_sec": elapsed, "status": "error", "error": str(exc),
                           "overrides": exp.get("overrides", {})}
                records.append(rec)
                print(f"[advanced-benchmark] {exp['id']} shape={os.path.basename(shape_path)} seed={seed} "
                      f"status={rec['status']} wall={rec['wall_time_sec']:.2f}s", flush=True)
    aggregated = summarize_results([r for r in records if r.get("status") == "ok"])
    summary = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_budget": base_budget, "seeds": seeds, "shapes": [os.path.basename(shape_map.get(s, s)) for s in shapes],
        "experiments": [e["id"] for e in exps], "total_wall_time_sec": time.perf_counter() - t_all,
        "records": records, "aggregated": aggregated,
        "runtime_verification_requested": bool(verify_runtime),
        "metrics_note": "CPU trainer metrics; GPU timing requires hardware runtime benchmark; topology/LOD are empirical trainer diagnostics.",
    }
    json_path = json_path or os.path.join(output_dir, "advanced_benchmark.json")
    md_path = md_path or os.path.join(output_dir, "advanced_benchmark.md")
    write_benchmark_report(summary, json_path, md_path)
    print(f"[advanced-benchmark] wrote {json_path} and {md_path} ({len(records)} runs, {summary['total_wall_time_sec']:.1f}s)")
    return summary
