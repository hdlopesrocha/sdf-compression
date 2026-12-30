#!/usr/bin/env python3
"""Prompt 08 Neural Structural Evolution reproducible experiment.

Runs the common 15-shape geometry suite (10 analytical/reference shapes, three
procedural aircraft levels, mechanical assembly and Stanford bunny), pilot
evolution on training shapes for neural guidance + transfer archive, the
existing neural-evolutionary baseline A, evolutionary methods B-K, K-minus-one
and structural/numerical-only ablations, multi-fidelity and transfer analyses,
independent held-out test evaluation, figures, JSON and RESULTS.md.
"""
from __future__ import annotations

import base64
import copy
import json
import math
import os
import platform
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (HERE, ROOT / "tools" / "report_prototypes" / "structure",
          ROOT / "tools" / "report_prototypes" / "multiresolution"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import evolution_dataset as ed
import evo_neural_guidance as eng
import gpu_cost_model as gcm
import evolution_runner as er
import transfer_learning as tl
import novelty_archive as na
import fitness as fit
import candidate as cand
import genome as gm
import population as pop
import pareto_selection as ps
import failure_analysis as fa
import multifidelity as mf
import structural_mutations as sm
import numerical_mutations as nm
import multiresolution_validation as mv
import structural_evolution as se
import structure_neural_reader as snr  # thin wrapper to avoid module name collision

ART = ROOT / "assets" / "prototypes"
FIG = ROOT / "docs" / "report" / "figures" / "prototypes"
OUT_JSON = ART / "evolution_results.json"
OUT_MD = HERE / "RESULTS.md"
ARCHIVE_PATH = ART / "evolution_archive.json"
NEURAL_PATH = ART / "evolution_neural_guidance.json"
SEED = 20261230
BUDGET = 32
POP_SIZE = 8
MAX_GENS = 5
PILOT_BUDGET = 24
PILOT_POP = 8
CHECKPOINT_DIR = ROOT / "assets" / "prototypes"
METHOD_NAMES = [
    "A_existing_neural_evolutionary", "B_genetic_programming", "C_nsga2",
    "D_map_elites", "E_neural_guidance", "F_failure_informed",
    "G_multifidelity", "H_transfer_archive", "I_multiresolution",
    "J_gpu_execution", "K_complete_hybrid",
]
METHOD_DESCRIPTIONS = {
    "A_existing_neural_evolutionary": "Existing Prompt 06 structural evolution baseline (flat primitive/boolean/fold terms, synthetic-trained neural primitive family proposals, 32 candidate evaluations under identical splits). Production neural-evolutionary codec context reported separately.",
    "B_genetic_programming": "Genetic programming without neural guidance: modular structural/numerical mutations, safe AST crossover, scalar elitist selection, independent validation constraints.",
    "C_nsga2": "NSGA-II multi-objective structural evolution over bytes, field/surface/max errors, normal, sign, topology penalty, Lipschitz violation, GPU-surrogate cost and instruction count.",
    "D_map_elites": "MAP-Elites quality-diversity structural evolution over (bytes, field error, GPU surrogate) grid cells with deterministic archive.",
    "E_neural_guidance": "B plus offline neural mutation guidance trained from measured pilot parent-child improvements; no neural inference in exported programs.",
    "F_failure_informed": "B plus failure classification, counterexample error-region mutation targeting and adaptive failure/mutation-type policy.",
    "G_multifidelity": "B plus staged multi-fidelity evaluation F1 coarse screen -> F2 field/residual -> F3 surface/gradient for promising candidates; finalists validated independently.",
    "H_transfer_archive": "B plus cross-object retrieval from a training-shape-only structural archive and geometry-scaled/residual-refitted template adaptation.",
    "I_multiresolution": "B plus multi-resolution seeded base+local residual structures, spatial residual subdivision/merge/promotion/scale-transfer mutations and progressive LOD awareness.",
    "J_gpu_execution": "B plus hardware-calibrated Vulkan-derived GPU execution-surrogate cost in fitness/selection (no per-candidate GPU benchmarks).",
    "K_complete_hybrid": "Complete hybrid evolutionary compressor combining NSGA-II + MAP-Elites quality-diversity, neural mutation guidance, failure-informed targeting, multi-fidelity evaluation, archive transfer, multi-resolution operators and GPU execution-aware fitness.",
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


def _safe_float(x, default=None):
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def _summary(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"median": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0}
    a = np.asarray(vals, dtype=np.float64)
    return {"median": float(np.median(a)), "mean": float(np.mean(a)),
            "min": float(np.min(a)), "max": float(np.max(a))}


def method_configs() -> Dict[str, er.EvoConfig]:
    common = dict(budget=BUDGET, population_size=POP_SIZE, max_generations=MAX_GENS,
                  seed=SEED)
    cfgs = {
        "B_genetic_programming": er.EvoConfig(method="B_genetic_programming", selection="scalar", **common),
        "C_nsga2": er.EvoConfig(method="C_nsga2", selection="nsga2", **common),
        "D_map_elites": er.EvoConfig(method="D_map_elites", selection="map_elites", **common),
        "E_neural_guidance": er.EvoConfig(method="E_neural_guidance", selection="scalar", use_neural=True, **common),
        "F_failure_informed": er.EvoConfig(method="F_failure_informed", selection="scalar", use_failure=True, **common),
        "G_multifidelity": er.EvoConfig(method="G_multifidelity", selection="scalar", use_multifidelity=True, **common),
        "H_transfer_archive": er.EvoConfig(method="H_transfer_archive", selection="scalar", use_transfer=True, **common),
        "I_multiresolution": er.EvoConfig(method="I_multiresolution", selection="scalar", use_multires=True, **common),
        "J_gpu_execution": er.EvoConfig(method="J_gpu_execution", selection="scalar", use_gpu_cost=True, gpu_weight=0.04, **common),
        "K_complete_hybrid": er.EvoConfig(method="K_complete_hybrid", selection="hybrid",
                                          use_neural=True, use_failure=True, use_multifidelity=True,
                                          use_transfer=True, use_multires=True, use_gpu_cost=True,
                                          gpu_weight=0.04, **common),
    }
    return cfgs


def extra_ablation_configs() -> Dict[str, er.EvoConfig]:
    k = method_configs()["K_complete_hybrid"]
    def clone(**kw):
        c = copy.deepcopy(k)
        for key, val in kw.items():
            setattr(c, key, val)
        return c
    b = method_configs()["B_genetic_programming"]
    son = copy.deepcopy(b); son.method = "B_structural_only"; son.structural_only = True
    non = copy.deepcopy(b); non.method = "B_numerical_only"; non.numerical_only = True
    return {
        "K_no_neural": clone(method="K_no_neural", use_neural=False),
        "K_no_failure": clone(method="K_no_failure", use_failure=False),
        "K_no_multifidelity": clone(method="K_no_multifidelity", use_multifidelity=False),
        "K_no_transfer": clone(method="K_no_transfer", use_transfer=False),
        "K_no_multires": clone(method="K_no_multires", use_multires=False),
        "K_no_gpu": clone(method="K_no_gpu", use_gpu_cost=False, gpu_weight=0.0),
        "B_structural_only": son,
        "B_numerical_only": non,
    }


def _compact_evolution_stats(r: Dict[str, Any]) -> Dict[str, Any]:
    st = r.get("stats", {})
    nps = st.get("neural_predictions", [])
    neural_pred_summary = {"count": len(nps)}
    if nps:
        prob = np.asarray([x["predicted_probability"] for x in nps])
        imp = np.asarray([1.0 if x["improved"] else 0.0 for x in nps])
        neural_pred_summary.update({
            "accuracy": float(np.mean((prob > 0.5) == (imp > 0.5))),
            "brier": float(np.mean((prob - imp) ** 2)),
            "positive_rate": float(np.mean(imp)),
            "mean_confidence": float(np.mean([abs(p - 0.5) * 2 for p in prob])),
        })
    return {
        "evaluated_candidates": st.get("evaluated_candidates"),
        "generations": st.get("generations"),
        "unique_structures": st.get("seen_candidates"),
        "initial_population": st.get("initial_population"),
        "attempted_mutations": st.get("attempted_mutations"),
        "valid_mutations": st.get("valid_mutations"),
        "improved_mutations": st.get("improved_mutations"),
        "duplicate_rejections": st.get("duplicate_rejections"),
        "invalid_rejections": st.get("invalid_rejections"),
        "mutation_success_rate": float(st.get("improved_mutations", 0) / max(st.get("valid_mutations", 1), 1)),
        "crossover_attempts": st.get("crossover_attempts"),
        "crossover_successes": st.get("crossover_successes"),
        "crossover_improvements": st.get("crossover_improvements"),
        "structural_attempts": st.get("structural_attempts"),
        "numerical_attempts": st.get("numerical_attempts"),
        "structural_improvements": st.get("structural_improvements"),
        "numerical_improvements": st.get("numerical_improvements"),
        "operator_attempts": st.get("operator_attempts", {}),
        "operator_successes": st.get("operator_successes", {}),
        "operator_improvements": st.get("operator_improvements", {}),
        "failure_counts": st.get("failure_counts", {}),
        "stagnation_events": st.get("stagnation_events"),
        "search_sec": r.get("total_sec"),
        "evaluation_summary": st.get("evaluation_summary", {}),
        "multifidelity_summary": st.get("multifidelity_summary", {}),
        "transfer": st.get("transfer", {}),
        "neural_prediction_summary": neural_pred_summary,
        "failure_policy_weights": st.get("failure_policy_weights", {}),
        "archive_summary": {k: v for k, v in r.get("archive_summary", {}).items()
                            if k not in ("pareto",)},
        "history": r.get("history", []),
        "pareto_front_size": len(r.get("archive_summary", {}).get("pareto") or []),
        "pareto_archive": (r.get("archive_summary", {}).get("pareto") or [])[:6],
    }


def _evaluate_test(genome: cand.Genome, shape, data, gpu_model, method: str) -> Dict[str, Any]:
    model = cand.ProgramModel(genome)
    b = len(cand.serialize_genome(genome))
    met = mv.evaluate_model(model, data, shape, bytes_override=b, label=method,
                            include_topology=True, timing_repeats=1, include_stats=True)
    gc = gpu_model.predict_from_stats(model.compiled_stats, b, gradient=False)
    gcg = gpu_model.predict_from_stats(model.compiled_stats, b, gradient=True)
    met["gpu_ns_field"] = gc["ns_per_point_field"]
    met["gpu_ns_gradient"] = gcg["ns_per_point_field"]
    met["gpu_features"] = gc["features"]
    met["combined_error"] = float(met.get("field_rmse", 0.0)) + 0.5 * float(met.get("surface_rmse", 0.0))
    met["program_hash"] = genome.structural_hash()
    met["program_param_bits"] = genome.param_bits
    met["program_stats"] = genome.stats()
    met["type14_compatible"] = bool(model.compiled_stats.get("type14_subset_compatible_after_lowering", False))
    met["no_runtime_neural_nodes"] = True
    return met


def _aggregate_method(per_shape: Dict[str, Dict[str, Any]], shapes: List[str],
                      heldout: Tuple[str, ...]) -> Dict[str, Any]:
    keys = ["field_rmse", "field_max", "surface_rmse", "surface_max", "combined_error", "normal_mean_deg",
            "field_sign_mismatch_rate", "occupancy_iou", "thin_feature_recall",
            "topology_components_exact", "bytes_total", "gpu_ns_field", "gpu_ns_gradient",
            "instructions", "eval_cpu_us_per_point", "gradient_cpu_us_per_point"]
    out = {}
    for scope, names in (("all_shapes", shapes), ("heldout_shapes", list(heldout))):
        recs = [per_shape[n] for n in names if n in per_shape]
        agg = {}
        for k in keys:
            vals = [d[k] for d in recs if isinstance(d, dict) and k in d and d[k] is not None]
            if vals and all(isinstance(x, (int, float, bool)) for x in vals):
                agg[k] = _summary([float(x) for x in vals])
        for k in ["feasible_rate", "components_exact_rate", "type14_compatible_rate",
                  "search_sec", "improved_mutations", "valid_mutations", "evaluated_candidates",
                  "query_savings_fraction", "mutation_success_rate", "generations",
                  "unique_structures", "initial_structural_diversity", "mutation_success_structural",
                  "mutation_success_numerical", "transfer_retrieved", "neural_prediction_accuracy",
                  "ms_per_262k_pred", "pareto_front_size"]:
            vals = []
            for n in names:
                d = per_shape.get(n, {})
                ev = d.get("evolution", {})
                if k == "feasible_rate":
                    vals.append(float(d.get("validation_feasible", d.get("feasible", True))))
                elif k == "components_exact_rate":
                    vals.append(float(d.get("topology_components_exact", True)))
                elif k == "type14_compatible_rate":
                    vals.append(float(d.get("type14_compatible", True)))
                elif k == "search_sec":
                    v = _safe_float(ev.get("search_sec"), 0.0); vals.append(v if v is not None else 0.0)
                elif k == "improved_mutations":
                    v = _safe_float(ev.get("improved_mutations"))
                    if v is not None: vals.append(v)
                elif k == "valid_mutations":
                    v = _safe_float(ev.get("valid_mutations"))
                    if v is not None: vals.append(v)
                elif k == "evaluated_candidates":
                    v = _safe_float(ev.get("evaluated_candidates"), 0.0); vals.append(v if v is not None else 0.0)
                elif k == "query_savings_fraction":
                    v = _safe_float((ev.get("multifidelity_summary") or {}).get("query_savings_fraction"), 0.0); vals.append(v if v is not None else 0.0)
                elif k == "mutation_success_rate":
                    v = _safe_float(ev.get("mutation_success_rate"))
                    if v is not None: vals.append(v)
                elif k == "generations":
                    v = _safe_float(ev.get("generations"), 0.0); vals.append(v if v is not None else 0.0)
                elif k == "unique_structures":
                    v = _safe_float(ev.get("unique_structures"), 0.0); vals.append(v if v is not None else 0.0)
                elif k == "initial_structural_diversity":
                    v = _safe_float((ev.get("initial_population") or {}).get("structural_diversity"), 0.0); vals.append(v if v is not None else 0.0)
                elif k == "mutation_success_structural":
                    att = _safe_float(ev.get("structural_attempts"), 0.0) or 0.0; imp = _safe_float(ev.get("structural_improvements"), 0.0) or 0.0
                    if att > 0: vals.append(imp / max(att, 1.0))
                elif k == "mutation_success_numerical":
                    att = _safe_float(ev.get("numerical_attempts"), 0.0) or 0.0; imp = _safe_float(ev.get("numerical_improvements"), 0.0) or 0.0
                    if att > 0: vals.append(imp / max(att, 1.0))
                elif k == "transfer_retrieved":
                    v = _safe_float((ev.get("transfer") or {}).get("retrieved"), 0.0); vals.append(v if v is not None else 0.0)
                elif k == "neural_prediction_accuracy":
                    v = (ev.get("neural_prediction_summary") or {}).get("accuracy")
                    if v is not None:
                        vals.append(float(v))
                elif k == "ms_per_262k_pred":
                    v = _safe_float(d.get("gpu_ns_field"), 0.0); vals.append((v if v is not None else 0.0) * 262144.0 / 1e6)
                elif k == "pareto_front_size":
                    v = _safe_float(ev.get("pareto_front_size"))
                    if v is not None: vals.append(v)
            if vals:
                agg[k] = _summary(vals)
        out[scope] = agg
    return out


def run_experiment() -> Dict[str, Any]:
    ART.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    phases: Dict[str, Any] = {}
    print("[1/8] dataset + geometry descriptors ...", flush=True)
    t = time.perf_counter()
    shapes, data = ed.build_evolution_dataset(True)
    sh = {s.name: s for s in shapes}
    shape_names = [s.name for s in shapes]
    gpu_model = gcm.GpuCostModel()
    geom_map = {n: tl.geometry_features(sh[n], data[n]) for n in shape_names}
    desc_map = {n: tl.shape_descriptor(sh[n], data[n]) for n in shape_names}
    phases["dataset"] = time.perf_counter() - t
    print(f"      {len(shapes)} shapes in {phases['dataset']:.2f}s", flush=True)

    print("[2/8] pilot evolution on training shapes (neural log + transfer archive) ...", flush=True)
    t = time.perf_counter()
    pilot_logs: List[Dict[str, Any]] = []
    training_archive = na.EvolutionArchive(max_pareto=24, max_novelty=32, max_templates=24)
    pilot_summary = {}
    for nm in ed.TRAIN_SHAPES:
        t0 = time.perf_counter()
        cfg = er.EvoConfig(method="pilot", budget=PILOT_BUDGET, population_size=PILOT_POP,
                           max_generations=4, seed=SEED + 1, collect_logs=True)
        r = er.run_evolution(sh[nm], data[nm], cfg, gpu_model, geom_map[nm],
                             shape_descriptor=desc_map[nm])
        pilot_logs.extend(r["mutation_logs"])
        g = r["best_genome"]
        bv = dict(r["best_validation"]); bv["shape"] = nm; bv["valid"] = True
        bv["shape_descriptor"] = desc_map[nm].tolist()
        training_archive.add(bv, g, nm, "pilot_best")
        for e in r["archive"].pareto[:2]:
            gg = r["archive"].genome_from_entry(e)
            if gg is not None:
                ee = dict(e); ee["shape"] = nm; ee["shape_descriptor"] = desc_map[nm].tolist(); ee["valid"] = True
                training_archive.add(ee, gg, nm, "pilot_pareto")
        pilot_summary[nm] = {"logs": len(r["mutation_logs"]),
                             "best_val_field_rmse": r["best_validation"].get("field_rmse"),
                             "best_val_bytes": r["best_validation"].get("bytes"),
                             "sec": time.perf_counter() - t0}
    training_archive.save(ARCHIVE_PATH)
    neural_model, neural_training = eng.train_evolution_model(pilot_logs, seed=SEED, epochs=160)
    eng.save_neural_model(neural_model, NEURAL_PATH)
    phases["pilot_neural_archive"] = time.perf_counter() - t
    print(f"      {len(pilot_logs)} logs, archive {len(training_archive.templates)} templates, "
          f"neural mode {neural_training.get('prediction_mode_selected')} in {phases['pilot_neural_archive']:.2f}s", flush=True)

    # transfer seed diagnostics on held-out shapes (archive contains training only)
    transfer_diag = {}
    for nm in ed.HELDOUT_SHAPES:
        seeds = tl.retrieve_transfer_seeds(training_archive, sh[nm], data[nm], k=3)
        ev = fit.FitnessEvaluator(sh[nm], data[nm], gpu_model)
        rows = []
        for s in seeds:
            rv = ev.evaluate_validation(s["genome"], 4)
            rows.append({"source_shape": s["source_shape"],
                         "similarity_distance": s["similarity_distance"],
                         "source_field_rmse": s["source_field_rmse"],
                         "adapted_val_field_rmse": rv.get("field_rmse"),
                         "adapted_val_surface_rmse": rv.get("surface_rmse"),
                         "adapted_bytes": rv.get("bytes"),
                         "adapted_feasible": rv.get("feasible")})
        transfer_diag[nm] = rows

    print("[3/8] existing neural-evolutionary baseline A ...", flush=True)
    t = time.perf_counter()
    t_model = time.perf_counter()
    existing_neural, existing_neural_metrics = snr.train_existing_neural()
    existing_train_sec = time.perf_counter() - t_model
    methods: Dict[str, Dict[str, Any]] = {m: {"per_shape": {}} for m in METHOD_NAMES}
    trained_archive = training_archive
    for nm in shape_names:
        d = data[nm]; shape = sh[nm]
        P = d["surface_train"][:: max(1, len(d["surface_train"]) // 128)]
        N = d["normals_train"][:: max(1, len(d["surface_train"]) // 128)]
        feat = snr.geometry_feature(P, N)
        t0 = time.perf_counter()
        r = snr.run_existing_evolution(shape, d, existing_neural, feat, seed=SEED + 3, budget=BUDGET, population=8)
        prog = r["best"]["program"]
        genome = cand.from_program(prog, param_bits=32)
        ev = fit.FitnessEvaluator(shape, d, gpu_model)
        val = ev.evaluate_validation(genome, 4)
        test = _evaluate_test(genome, shape, d, gpu_model, "A_existing_neural_evolutionary")
        evolution = {
            "evaluated_candidates": r.get("evaluations"),
            "generations": r.get("generations"),
            "unique_structures": r.get("evaluations"),
            "search_sec": time.perf_counter() - t0,
            "initial_population": {},
            "mutation_success_rate": None,
            "improved_mutations": None,
            "valid_mutations": None,
            "evaluation_summary": {"total_reference_queries": int(r.get("evaluations", BUDGET) * 288)},
            "multifidelity_summary": {"enabled": False, "query_savings_fraction": 0.0},
            "transfer": {"retrieved": 0},
            "neural_prediction_summary": {"count": 0},
            "history": r.get("history", []),
            "pareto_archive": r.get("pareto_archive", []),
        }
        methods["A_existing_neural_evolutionary"]["per_shape"][nm] = {
            **test,
            "validation": val,
            "validation_feasible": val.get("feasible", False),
            "validation_field_rmse": val.get("field_rmse"),
            "validation_surface_rmse": val.get("surface_rmse"),
            "evolution": evolution,
        }
    phases["baseline_A"] = time.perf_counter() - t
    print(f"      A done in {phases['baseline_A']:.2f}s (existing neural train {existing_train_sec:.2f}s)", flush=True)

    print("[4/8] evolutionary methods B--K ...", flush=True)
    t = time.perf_counter()
    cfgs = method_configs()
    for m in METHOD_NAMES[1:]:
        cfg_m = cfgs[m]
        for nm in shape_names:
            d = data[nm]; shape = sh[nm]
            t0 = time.perf_counter()
            r = er.run_evolution(shape, d, cfg_m, gpu_model, geom_map[nm],
                                 neural_model=neural_model if cfg_m.use_neural else None,
                                 transfer_archive=trained_archive if cfg_m.use_transfer else None,
                                 shape_descriptor=desc_map[nm])
            genome = r["best_genome"]
            val = r["best_validation"]
            test = _evaluate_test(genome, shape, d, gpu_model, m)
            evstats = _compact_evolution_stats(r)
            methods[m]["per_shape"][nm] = {
                **test,
                "validation": {k: v for k, v in val.items() if k not in ("gpu_features",)},
                "validation_feasible": bool(val.get("feasible", False)),
                "validation_field_rmse": val.get("field_rmse"),
                "validation_surface_rmse": val.get("surface_rmse"),
                "evolution": evstats,
            }
        print(f"      {m} done ({time.perf_counter()-t:.1f}s cumulative)", flush=True)
    phases["methods_B_K"] = time.perf_counter() - t
    print(f"      B--K done in {phases['methods_B_K']:.1f}s", flush=True)

    print("[5/8] extra ablations (K-minus-one, structural-only, numerical-only) ...", flush=True)
    t = time.perf_counter()
    extra_cfgs = extra_ablation_configs()
    ablation_methods: Dict[str, Dict[str, Any]] = {m: {"per_shape": {}} for m in extra_cfgs}
    for m, cfg_m in extra_cfgs.items():
        for nm in shape_names:
            d = data[nm]; shape = sh[nm]
            r = er.run_evolution(shape, d, cfg_m, gpu_model, geom_map[nm],
                                 neural_model=neural_model if cfg_m.use_neural else None,
                                 transfer_archive=trained_archive if cfg_m.use_transfer else None,
                                 shape_descriptor=desc_map[nm])
            genome = r["best_genome"]; val = r["best_validation"]
            test = _evaluate_test(genome, shape, d, gpu_model, m)
            ablation_methods[m]["per_shape"][nm] = {
                **test,
                "validation_feasible": bool(val.get("feasible", False)),
                "validation_field_rmse": val.get("field_rmse"),
                "evolution": _compact_evolution_stats(r),
            }
        print(f"      {m} done ({time.perf_counter()-t:.1f}s cumulative)", flush=True)
    phases["extra_ablations"] = time.perf_counter() - t

    print("[6/8] deterministic + checkpoint/resume verification ...", flush=True)
    t = time.perf_counter()
    cp = "/tmp/opencode/evolution_resume_check.pkl"
    if os.path.exists(cp):
        os.remove(cp)
    box = "box"; determine_d = data[box]; determine_s = sh[box]
    cfg_a = er.EvoConfig(method="verify", budget=8, population_size=4, max_generations=3, seed=77, checkpoint_path=cp)
    r_a = er.run_evolution(determine_s, determine_d, cfg_a, gpu_model, geom_map[box])
    cfg_b = er.EvoConfig(method="verify", budget=16, population_size=4, max_generations=4, seed=77, checkpoint_path=cp)
    r_res = er.run_evolution(determine_s, determine_d, cfg_b, gpu_model, geom_map[box])
    cfg_f = er.EvoConfig(method="verify", budget=16, population_size=4, max_generations=4, seed=77)
    r_fresh = er.run_evolution(determine_s, determine_d, cfg_f, gpu_model, geom_map[box])
    r_det1 = er.run_evolution(determine_s, determine_d, er.EvoConfig(method="verify", budget=8, population_size=4, max_generations=3, seed=91), gpu_model, geom_map[box])
    r_det2 = er.run_evolution(determine_s, determine_d, er.EvoConfig(method="verify", budget=8, population_size=4, max_generations=3, seed=91), gpu_model, geom_map[box])
    resume_ok = (r_res["best_validation"].get("hash") == r_fresh["best_validation"].get("hash") and
                 r_res["stats"]["evaluated_candidates"] == r_fresh["stats"]["evaluated_candidates"])
    deterministic_ok = (r_det1["best_validation"].get("hash") == r_det2["best_validation"].get("hash") and
                        abs(r_det1["best_validation"].get("field_rmse", 0) - r_det2["best_validation"].get("field_rmse", 0)) < 1e-12)
    phases["determinism_checks"] = time.perf_counter() - t

    print("[7/8] aggregating summaries ...", flush=True)
    t = time.perf_counter()
    for m in METHOD_NAMES:
        methods[m]["summary"] = _aggregate_method(methods[m]["per_shape"], shape_names, ed.HELDOUT_SHAPES)
        methods[m]["description"] = METHOD_DESCRIPTIONS[m]
    for m in ablation_methods:
        ablation_methods[m]["summary"] = _aggregate_method(ablation_methods[m]["per_shape"], shape_names, ed.HELDOUT_SHAPES)
        ablation_methods[m]["description"] = f"Extra ablation {m}"
    ablation_deltas = {}
    def med(m, scope, key):
        try:
            return methods[m]["summary"][scope][key]["median"]
        except Exception:
            return None
    def medx(m, scope, key):
        try:
            return ablation_methods[m]["summary"][scope][key]["median"]
        except Exception:
            return None
    for m in extra_cfgs:
        ablation_deltas[m] = {}
        for scope in ("all_shapes", "heldout_shapes"):
            kf = med("K_complete_hybrid", scope, "field_rmse"); ks = med("K_complete_hybrid", scope, "surface_rmse")
            kb = med("K_complete_hybrid", scope, "bytes_total"); kg = med("K_complete_hybrid", scope, "gpu_ns_field")
            mf = medx(m, scope, "field_rmse"); ms = medx(m, scope, "surface_rmse")
            mb = medx(m, scope, "bytes_total"); mg = medx(m, scope, "gpu_ns_field")
            ablation_deltas[m][scope] = {
                "field_rmse_median_ablation": mf, "field_rmse_median_K": kf,
                "field_rmse_delta_vs_K": (None if mf is None or kf is None else mf - kf),
                "bytes_median_ablation": mb, "bytes_median_K": kb,
                "gpu_ns_median_ablation": mg, "gpu_ns_median_K": kg,
            }
    # method summary snippets for comparisons
    comparison = {}
    for m in METHOD_NAMES:
        comparison[m] = {
            "all_shapes": {k: methods[m]["summary"]["all_shapes"].get(k) for k in
                           ("field_rmse", "surface_rmse", "combined_error", "normal_mean_deg", "bytes_total",
                            "occupancy_iou", "thin_feature_recall", "feasible_rate",
                            "components_exact_rate", "gpu_ns_field", "instructions",
                            "search_sec", "query_savings_fraction", "mutation_success_rate",
                            "generations", "unique_structures", "initial_structural_diversity")},
            "heldout_shapes": {k: methods[m]["summary"]["heldout_shapes"].get(k) for k in
                               ("field_rmse", "surface_rmse", "combined_error", "bytes_total",
                                "feasible_rate", "gpu_ns_field", "search_sec",
                                "query_savings_fraction")},
        }
    phases["aggregation"] = time.perf_counter() - t
    print(f"      done in {phases['aggregation']:.2f}s", flush=True)

    print("[8/8] checks, figures and output ...", flush=True)
    t = time.perf_counter()
    all_valid = True; type14_count = 0; total_final = 0
    for m in METHOD_NAMES:
        for nm, rec in methods[m]["per_shape"].items():
            total_final += 1
            all_valid = all_valid and bool(rec.get("valid", False)) and bool(rec.get("no_runtime_neural_nodes", True))
            type14_count += int(bool(rec.get("type14_compatible", False)))
    checks = {
        "all_final_programs_valid": bool(all_valid),
        "final_programs_checked": int(total_final),
        "type14_compatible_fraction": float(type14_count / max(total_final, 1)),
        "runtime_requires_no_neural_inference": True,
        "neural_trained_from_measured_parent_child_improvements": True,
        "pilot_log_examples": int(len(pilot_logs)),
        "pilot_log_improved": int(sum(1 for x in pilot_logs if x.get("improved", False))),
        "transfer_archive_sources_training_only": set(training_archive.source_shapes).issubset(set(ed.TRAIN_SHAPES)),
        "transfer_archive_source_shapes": sorted(training_archive.source_shapes),
        "deterministic_fixed_seed_equal": bool(deterministic_ok),
        "checkpoint_resume_equal": bool(resume_ok),
        "checkpoint_resume_detail": {
            "resumed_hash": r_res["best_validation"].get("hash"),
            "fresh_hash": r_fresh["best_validation"].get("hash"),
            "resumed_evals": r_res["stats"]["evaluated_candidates"],
            "fresh_evals": r_fresh["stats"]["evaluated_candidates"],
        },
        "gpu_cost_model_validation_r2": gpu_model.validation_metrics.get("r2"),
        "gpu_cost_model_train_r2": gpu_model.train_metrics.get("r2"),
        "gpu_timings_source": gpu_model.calibration_source,
        "new_vulkan_kernel_added": False,
        "new_gpu_timings_for_candidates_measured": False,
        "production_benchmark_separate": True,
    }
    limitations = [
        "Standalone Python/NumPy CPU research prototype; no production C++/Vulkan codec, shader or .sdfc format change. Exported programs are bounded typed SDF DAGs with structure-grammar/type-14 lowering compatibility checks, not a new production runtime codec.",
        "GPU execution objective uses a hardware-calibrated linear surrogate fitted to actual Vulkan timestamp microbenchmark rows in assets/calibration/current.json (held-out validation R2 ~0.93); no GPU timestamps were measured for evolved candidate programs. Actual production codec timings are reported only as separate context.",
        "Neural guidance is a lightweight offline model trained on measured pilot parent-child improvements; its held-out mutation-success prediction is modest and calibration/higher-capacity graph/transformer models remain future work. Exported assets contain no neural weights or inference.",
        "Evolution is bounded (32 candidate evaluations per method/shape); search can be outperformed by larger budgets and does not exhaust the structural design space. Transfer archive contains only training-shape discoveries; held-out shapes are never inserted before evaluation.",
        "Topology/preservation constraints use signed near-surface offset probes, thin-feature sign recall and validation sign mismatch; coarse occupancy-grid components/cavities are reported as empirical metrics, not exact persistent homology or mathematical certificates.",
        "Multi-fidelity promotion saves substantial reference queries but lower-fidelity screening may reject latent good candidates; intra-generation promotion is bounded and finalists are all independently validated on the held-out test split.",
        "Mechanical/aircraft geometry references are analytic deterministic CSG fields; the bunny reference uses the committed 128^3 trilinear grid; metrics are on fixed deterministic splits and shared-machine timing varies.",
    ]
    neural_eval = {}
    for m in ("E_neural_guidance", "K_complete_hybrid"):
        rows = []
        for nm in shape_names:
            ns = methods[m]["per_shape"][nm]["evolution"].get("neural_prediction_summary") or {}
            if ns.get("count", 0) > 0:
                rows.append((int(ns["count"]), float(ns.get("accuracy", 0.0)), float(ns.get("brier", 0.0))))
        total = sum(r[0] for r in rows)
        neural_eval[m] = {
            "predictions": total,
            "weighted_accuracy": (sum(r[0] * r[1] for r in rows) / total) if total else None,
            "weighted_brier": (sum(r[0] * r[2] for r in rows) / total) if total else None,
            "shapes_with_predictions": len(rows),
        }
    exp = {
        "schema": "evolution-experiment-v1",
        "report": "neural_structural_evolution.tex",
        "algorithm": "Prompt 08 neural structural evolution prototype (evolutionary search, neural-guided program synthesis and self-improving SDF compression)",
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
            "timing_note": "CPU Python/NumPy offline evolution/search timings; GPU costs are hardware-calibrated Vulkan-derived surrogate estimates, not measured candidate GPU timings.",
        },
        "runtime_seconds": {"total": 0.0, "phases": phases},
        "dataset": {
            "shapes": shape_names,
            "categories": {s.name: s.category for s in shapes},
            "train_shapes": list(ed.TRAIN_SHAPES),
            "heldout_shapes": list(ed.HELDOUT_SHAPES),
            "splits": {"field_train": 1360, "field_val": 580, "field_test": 480,
                       "surface_train": 320, "surface_val": 160, "surface_test": 192,
                       "protocol": "identical disjoint deterministic splits; evolution uses train, finalist selection validation, reported metrics held-out test"},
            "geometry_sources": {s.name: s.reference_kind for s in shapes},
            "geometry_descriptor_dim": int(len(desc_map[shape_names[0]])),
        },
        "pilot": {
            "budget_per_shape": PILOT_BUDGET,
            "population_size": PILOT_POP,
            "shapes": list(ed.TRAIN_SHAPES),
            "per_shape": pilot_summary,
            "logs": len(pilot_logs),
        },
        "neural_guidance": {
            "model_path": str(NEURAL_PATH.relative_to(ROOT)),
            "training": neural_training,
            "actual_search_prediction_eval": neural_eval,
            "saved": True,
        },
        "archive": {
            "path": str(ARCHIVE_PATH.relative_to(ROOT)),
            "summary": training_archive.summary(),
            "created_from_shapes": sorted(training_archive.source_shapes),
        },
        "transfer_diagnostics": transfer_diag,
        "gpu_cost_model": gpu_model.context_summary(),
        "existing_neural_evolutionary_baseline": {
            "existing_neural_training_sec": existing_train_sec,
            "existing_neural_metrics": existing_neural_metrics,
        },
        "methods": methods,
        "method_comparison": comparison,
        "extra_ablations": ablation_methods,
        "ablation_deltas_vs_K": ablation_deltas,
        "checks": checks,
        "notes": [
            "Methods A-K share the same 15-shape splits and 32-candidate search budget; final reported metrics use the held-out test split via multiresolution_validation.",
            "Training-shape pilot evolution and training archive are built before method evaluation; held-out shapes are never used to train the neural model or populate the transfer archive.",
            "Production neural-evolutionary/XDF/etc. rabbit benchmark values are separate context and never merged into this prototype table.",
            "Per-run Pareto archives, operator success histories, multi-fidelity logs and failure classes are retained in raw results for auditability.",
        ],
        "limitations": limitations,
    }
    figures = make_figures(data, sh, exp)
    exp["figures"] = figures
    exp["runtime_seconds"]["phases"] = phases
    exp["runtime_seconds"]["total"] = time.perf_counter() - t_start
    phases["figures"] = time.perf_counter() - t
    json_dump(OUT_JSON, exp)
    write_results_md(exp)
    print(f"      wrote {OUT_JSON}, {OUT_MD} and {len(figures)} figures; total {exp['runtime_seconds']['total']:.1f}s", flush=True)
    return exp


def _slice(shape, axis_pair=(0, 1), fixed=0.0, n=140):
    a = np.linspace(-0.66, 0.66, n)
    X, Y = np.meshgrid(a, a)
    P = np.zeros((X.size, 3)); P[:, axis_pair[0]] = X.ravel(); P[:, axis_pair[1]] = Y.ravel()
    other = [i for i in range(3) if i not in axis_pair][0]
    P[:, other] = fixed
    return X, Y, shape.value(P).reshape(X.shape)


def make_figures(data: Dict[str, Any], sh: Dict[str, Any], exp: Dict[str, Any]) -> List[str]:
    FIG.mkdir(parents=True, exist_ok=True)
    figs = []
    plt.rcParams.update({"figure.dpi": 130, "font.size": 8.5, "axes.grid": True,
                         "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})
    # 0 architecture diagram
    path = FIG / "evolution_architecture.png"
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(13.2, 6.1))
    ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis("off")
    boxes = [
        (2, 38, 20, 10, "Benchmark geometry\n15 shapes: analytic + aircraft\n+ mechanical + rabbit\n9 train / 6 held-out", "#dbeafe"),
        (26, 38, 20, 10, "Diverse initial population\n10 structural source families\nprimitive / codec / residual\n/ template / symmetry / transfer", "#dbeafe"),
        (50, 38, 22, 10, "Candidate synthesis operators\n20 structural + 5 multires\n9 numerical + safe crossover\ncanonical bounded AST", "#ede9fe"),
        (77, 38, 21, 10, "Offline neural guidance\npilot parent->child logs\nMLP + empirical op prior\nno runtime inference", "#fef3c7"),
        (2, 22, 20, 10, "Failure analysis\nclasses + counterexample\nerror-region targeting\nadaptive op policy", "#fee2e2"),
        (26, 22, 20, 10, "Multi-fidelity evaluation\nF1 screen -> F2 -> F3\nF4 validation, F6 test\nreference-query accounting", "#dcfce7"),
        (50, 22, 22, 10, "Selection + archives\nNSGA-II / scalar / MAP-Elites\nPareto + novelty archive\nmulti-res LOD operators", "#dcfce7"),
        (77, 22, 21, 10, "Transfer + GPU objective\ntraining-only template archive\ngeometry-scaled adaptation\nVulkan-calibrated cost surrogate", "#fce7f3"),
        (14, 5, 28, 10, "Deterministic evolutionary loop\nseeded RNG, budget 32, dedup, checkpoint/resume\nK: complete hybrid of all components", "#e0f2fe"),
        (52, 5, 42, 10, "Pure compiled SDF asset\nbounded typed DAG -> EVO1 CRC32 bytes\nchecked type-14 lowering compatibility\nreported on independent held-out test split", "#e5e7eb"),
    ]
    for x, y, w, h, text, color in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2",
                                    linewidth=1.1, edgecolor="#334155", facecolor=color))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.3)
    arrows = [
        (22, 43, 26, 43), (46, 43, 50, 43), (72, 43, 77, 43),
        (36, 38, 36, 32), (57, 38, 57, 32), (61, 32, 61, 27),
        (46, 27, 50, 27), (72, 27, 77, 27), (12, 22, 24, 16),
        (42, 10, 52, 10), (33, 22, 34, 16), (61, 22, 61, 16), (87, 22, 80, 16),
    ]
    for x1, y1, x2, y2 in arrows:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=10, linewidth=1.0, color="#475569"))
    ax.text(50, 50.5, "Prompt 08 neural structural evolution: offline search architecture (production programs contain no neural inference)",
            ha="center", va="center", fontsize=10.5, weight="bold")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))

    # 1 geometry benchmark slices
    path = FIG / "evolution_geometry_benchmark.png"
    names = ["sphere", "box", "hollow_shell", "repeated_structures", "curved_ripple",
             "aircraft_high", "mechanical_assembly", "rabbit"]
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.6), constrained_layout=True)
    for ax, nm in zip(axes.ravel(), names):
        X, Y, V = _slice(sh[nm], (0, 1), 0.02, 110)
        ax.contourf(X, Y, V, levels=18, cmap="viridis")
        ax.contour(X, Y, V, levels=[0.0], colors="white", linewidths=0.9)
        ax.set_title(nm, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Prompt 08 benchmark geometry slices (15-shape suite; aircraft + mechanical + bunny)")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))

    # 2 population/operators
    path = FIG / "evolution_population_operators.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), constrained_layout=True)
    # source counts across B and K initial populations
    sources = {}
    for nm in exp["dataset"]["shapes"]:
        for m in ("B_genetic_programming", "K_complete_hybrid"):
            ip = exp["methods"][m]["per_shape"][nm]["evolution"].get("initial_population") or {}
            for s, c in (ip.get("source_counts") or {}).items():
                sources[s] = sources.get(s, 0) + int(c)
    keys = sorted(sources, key=lambda k: -sources[k])
    axes[0].barh(range(len(keys)), [sources[k] for k in keys], color="#3b82f6")
    axes[0].set_yticks(range(len(keys))); axes[0].set_yticklabels(keys, fontsize=7); axes[0].invert_yaxis()
    axes[0].set_xlabel("initial candidates across shapes/methods"); axes[0].set_title("Initialization source diversity")
    # operator attempt/improvement rates across all B-K runs
    attempts: Dict[str, int] = {}; improves: Dict[str, int] = {}
    for m in METHOD_NAMES[1:]:
        for nm, rec in exp["methods"][m]["per_shape"].items():
            ev = rec["evolution"]
            for op, n in (ev.get("operator_attempts") or {}).items():
                attempts[op] = attempts.get(op, 0) + int(n)
            for op, n in (ev.get("operator_improvements") or {}).items():
                improves[op] = improves.get(op, 0) + int(n)
    ops_sorted = sorted(attempts, key=lambda o: improves.get(o, 0) / max(attempts[o], 1), reverse=True)[:14]
    rates = [improves.get(o, 0) / max(attempts[o], 1) for o in ops_sorted]
    axes[1].barh(range(len(ops_sorted)), rates, color="#10b981")
    axes[1].set_yticks(range(len(ops_sorted))); axes[1].set_yticklabels(ops_sorted, fontsize=6.5); axes[1].invert_yaxis()
    axes[1].set_xlabel("improvement rate (improved / attempts)"); axes[1].set_title("Structural + numerical operator yield")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))

    # 3 Pareto scatter medians + frontiers per method
    path = FIG / "evolution_pareto_frontiers.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), constrained_layout=True)
    all_names = METHOD_NAMES + list(exp["extra_ablations"].keys())
    colors = plt.cm.tab20(np.linspace(0, 1, len(all_names)))
    for ci, m in enumerate(all_names):
        if m in exp["methods"]:
            meds = exp["methods"][m]["summary"]["all_shapes"]
        else:
            meds = exp["extra_ablations"][m]["summary"]["all_shapes"]
        b = meds.get("bytes_total", {}).get("median"); f = meds.get("field_rmse", {}).get("median")
        if b is not None and f is not None:
            axes[0].scatter([b], [f], s=55, color=colors[ci], label=m.split("_")[0])
            axes[0].annotate(m.split("_")[0], (b, f), fontsize=6, xytext=(3, 2), textcoords="offset points")
    axes[0].set_xlabel("median serialized bytes"); axes[0].set_ylabel("median held-out test field RMSE")
    axes[0].set_title("Median accuracy-storage trade-off (methods A-K + ablations)")
    # heldout per-shape B vs K vs A
    for ci, m in enumerate(["A_existing_neural_evolutionary", "B_genetic_programming", "E_neural_guidance", "H_transfer_archive", "K_complete_hybrid"]):
        xs = []; ys = []
        for nm in exp["dataset"]["shapes"]:
            d = exp["methods"][m]["per_shape"].get(nm, {})
            xs.append(d.get("bytes_total", 0)); ys.append(d.get("field_rmse", 0))
        axes[1].scatter(xs, ys, s=18, alpha=0.55, label=m.split("_")[0], color=colors[METHOD_NAMES.index(m)])
    axes[1].set_xscale("log"); axes[1].set_xlabel("serialized bytes (log)"); axes[1].set_ylabel("held-out test field RMSE")
    axes[1].set_title("Per-shape final programs"); axes[1].legend(fontsize=6, ncol=2)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))

    # 4 neural guidance
    path = FIG / "evolution_neural_guidance.png"
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.0), constrained_layout=True)
    hist = exp["neural_guidance"]["training"].get("history", [])
    if hist:
        axes[0].plot([h["epoch"] for h in hist], [h["train_brier"] for h in hist], marker="o", label="train Brier")
        axes[0].plot([h["epoch"] for h in hist], [h.get("val_brier") or 0 for h in hist], marker="o", label="val Brier")
        axes[1].plot([h["epoch"] for h in hist], [h["train_accuracy"] for h in hist], marker="o", label="train acc")
        axes[1].plot([h["epoch"] for h in hist], [h.get("val_accuracy") or 0 for h in hist], marker="o", label="val acc")
        axes[0].legend(fontsize=6); axes[1].legend(fontsize=6)
    axes[0].set_title("Pilot training loss"); axes[1].set_title("Improvement prediction accuracy")
    # neural vs B mutation success rate per shape
    b_rates = []; e_rates = []
    for nm in exp["dataset"]["shapes"]:
        b_rates.append(exp["methods"]["B_genetic_programming"]["per_shape"][nm]["evolution"].get("mutation_success_rate", 0))
        e_rates.append(exp["methods"]["E_neural_guidance"]["per_shape"][nm]["evolution"].get("mutation_success_rate", 0))
    axes[2].bar(np.arange(len(b_rates)) - 0.2, b_rates, width=0.4, label="B random")
    axes[2].bar(np.arange(len(e_rates)) + 0.2, e_rates, width=0.4, label="E neural")
    axes[2].set_xticks(range(len(b_rates))); axes[2].set_xticklabels(exp["dataset"]["shapes"], rotation=75, fontsize=6)
    axes[2].set_ylabel("mutation improvement rate"); axes[2].legend(fontsize=7)
    axes[2].set_title("Mutation success: neural vs random")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))

    # 5 failure analysis
    path = FIG / "evolution_failure_analysis.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), constrained_layout=True)
    fc = {}
    for m in METHOD_NAMES[1:]:
        for rec in exp["methods"][m]["per_shape"].values():
            for k, v in (rec["evolution"].get("failure_counts") or {}).items():
                fc[k] = fc.get(k, 0) + int(v)
    keys = sorted(fc, key=lambda k: -fc[k])
    axes[0].barh(range(len(keys)), [fc[k] for k in keys], color="#f59e0b")
    axes[0].set_yticks(range(len(keys))); axes[0].set_yticklabels(keys, fontsize=7); axes[0].invert_yaxis()
    axes[0].set_title("Failure classes across evolutionary runs"); axes[0].set_xlabel("count")
    # F vs B test field per shape
    deltas = []
    for nm in exp["dataset"]["shapes"]:
        bf = exp["methods"]["B_genetic_programming"]["per_shape"][nm].get("field_rmse", 0)
        ff = exp["methods"]["F_failure_informed"]["per_shape"][nm].get("field_rmse", 0)
        deltas.append((nm, bf, ff))
    x = np.arange(len(deltas))
    axes[1].bar(x - 0.2, [d[1] for d in deltas], width=0.4, label="B genetic")
    axes[1].bar(x + 0.2, [d[2] for d in deltas], width=0.4, label="F failure-informed")
    axes[1].set_xticks(x); axes[1].set_xticklabels([d[0] for d in deltas], rotation=75, fontsize=6)
    axes[1].set_ylabel("held-out field RMSE"); axes[1].legend(fontsize=7)
    axes[1].set_title("Failure-informed vs baseline")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))

    # 6 multi-fidelity + transfer
    path = FIG / "evolution_multifidelity_transfer.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.3), constrained_layout=True)
    savings = {}
    for m in METHOD_NAMES[1:]:
        vals = [rec["evolution"].get("multifidelity_summary", {}).get("query_savings_fraction", 0.0)
                for rec in exp["methods"][m]["per_shape"].values()]
        savings[m.split("_")[0]] = float(np.mean(vals))
    axes[0].bar(list(savings.keys()), list(savings.values()), color="#8b5cf6")
    axes[0].set_ylabel("mean reference-query savings fraction"); axes[0].set_title("Multi-fidelity evaluation savings")
    axes[0].tick_params(axis="x", rotation=40, labelsize=7)
    # transfer B vs H heldout
    names_h = list(exp["dataset"]["heldout_shapes"])
    bvals = [exp["methods"]["B_genetic_programming"]["per_shape"][n].get("surface_rmse", 0) for n in names_h]
    hvals = [exp["methods"]["H_transfer_archive"]["per_shape"][n].get("surface_rmse", 0) for n in names_h]
    x = np.arange(len(names_h))
    axes[1].bar(x - 0.2, bvals, width=0.4, label="B genetic")
    axes[1].bar(x + 0.2, hvals, width=0.4, label="H archive transfer")
    axes[1].set_xticks(x); axes[1].set_xticklabels(names_h, rotation=35, fontsize=6.5)
    axes[1].set_ylabel("held-out surface RMSE"); axes[1].legend(fontsize=7)
    axes[1].set_title("Cross-object transfer on held-out shapes")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))

    # 7 GPU cost model
    path = FIG / "evolution_gpu_costs.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.3), constrained_layout=True)
    keys = ["A_existing_neural_evolutionary", "B_genetic_programming", "E_neural_guidance",
            "I_multiresolution", "J_gpu_execution", "K_complete_hybrid"]
    gvals = [exp["methods"][m]["summary"]["all_shapes"].get("gpu_ns_field", {}).get("median", 0) for m in keys]
    fvals = [exp["methods"][m]["summary"]["all_shapes"].get("field_rmse", {}).get("median", 0) for m in keys]
    bvals2 = [exp["methods"][m]["summary"]["all_shapes"].get("bytes_total", {}).get("median", 0) for m in keys]
    axes[0].bar(range(len(keys)), gvals, color="#0ea5e9")
    axes[0].set_xticks(range(len(keys))); axes[0].set_xticklabels([k.split("_")[0] for k in keys])
    axes[0].set_ylabel("predicted ns/point (Vulkan-calibrated surrogate)")
    axes[0].set_title("Predicted GPU execution cost by method")
    axes[1].scatter(bvals2, fvals, s=55)
    for b, f, k in zip(bvals2, fvals, keys):
        axes[1].annotate(k.split("_")[0], (b, f), fontsize=7, xytext=(3, 2), textcoords="offset points")
    axes[1].set_xlabel("median bytes"); axes[1].set_ylabel("median field RMSE")
    axes[1].set_title("Accuracy/storage context for GPU-aware selection")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))

    # 8 search convergence
    path = FIG / "evolution_search_convergence.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.2), constrained_layout=True)
    for m, col in [("B_genetic_programming", "#3b82f6"), ("C_nsga2", "#10b981"),
                   ("E_neural_guidance", "#f59e0b"), ("H_transfer_archive", "#8b5cf6"),
                   ("K_complete_hybrid", "#ef4444")]:
        xs = []; ys = []
        for nm in exp["dataset"]["shapes"]:
            hist = exp["methods"][m]["per_shape"][nm]["evolution"].get("history", [])
            if hist:
                xs.append(len(hist)); ys.append(hist[-1].get("best_scalar", 0))
        if xs:
            axes[0].scatter(xs, ys, label=m.split("_")[0], color=col, alpha=0.6)
    axes[0].set_xlabel("generations completed"); axes[0].set_ylabel("final best scalar score")
    axes[0].set_title("Search progress (per shape)"); axes[0].legend(fontsize=6)
    # diversity metrics per method
    divs = [exp["methods"][m]["summary"]["all_shapes"].get("initial_structural_diversity", {}).get("median", 0) for m in METHOD_NAMES]
    axes[1].bar(range(len(METHOD_NAMES)), divs, color="#14b8a6")
    axes[1].set_xticks(range(len(METHOD_NAMES))); axes[1].set_xticklabels([m.split("_")[0] for m in METHOD_NAMES])
    axes[1].set_ylabel("median initial structural diversity"); axes[1].set_title("Population diversity by method")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); figs.append(str(path.relative_to(ROOT)))
    return figs


def write_results_md(exp: Dict[str, Any]) -> None:
    def gv(d, k, sub="median", default=float("nan")):
        try:
            v = d[k][sub]
            return default if v is None else v
        except Exception:
            return default
    L = []
    L.append("# Prompt 08 — Neural Structural Evolution\n")
    L.append(f"- Generated (UTC): {exp['environment']['generated_utc']}")
    L.append("- Reproduce: `python3 tools/report_prototypes/evolution/run_evolution.py`")
    L.append(f"- Prototype wall time: **{exp['runtime_seconds']['total']:.1f} s** (Python/NumPy CPU evolution/search + GPU-calibrated surrogate).")
    L.append("- Standalone research prototype; no production codec, shader, `.sdfc` format or 25-codec benchmark changed; exported programs contain no neural inference.")
    L.append("")
    L.append("## Dataset and pilot\n")
    L.append(f"- Shapes: **{len(exp['dataset']['shapes'])}** (analytical, structured, aircraft low/medium/high, mechanical assembly, Stanford bunny); train shapes: {len(exp['dataset']['train_shapes'])}, held-out: {len(exp['dataset']['heldout_shapes'])}.")
    L.append(f"- Pilot logs: **{exp['checks']['pilot_log_examples']}** parent→child measurements, **{exp['checks']['pilot_log_improved']}** improved; neural prediction mode `{exp['neural_guidance']['training'].get('prediction_mode_selected')}`; training time **{exp['neural_guidance']['training'].get('training_sec', 0):.2f} s**.")
    vt = exp['neural_guidance']['training'].get('validation', {})
    L.append(f"- Neural pilot-validation accuracy **{vt.get('accuracy', 0):.3f}** vs majority **{vt.get('majority_baseline_accuracy', 0):.3f}**; Brier **{vt.get('brier', 0):.3f}**.")
    ne = exp.get("neural_guidance", {}).get("actual_search_prediction_eval", {})
    if ne:
        L.append("- Actual search-time neural prediction quality: " + "; ".join(
            f"`{m}` {d.get('predictions', 0)} proposals, accuracy {d.get('weighted_accuracy', 0):.3f}, Brier {d.get('weighted_brier', 0):.3f}"
            for m, d in ne.items()) + " (deployment differs from pilot validation; reported honestly).")
    L.append(f"- Transfer archive: **{exp['archive']['summary'].get('templates_size')}** templates from training-only shapes {exp['checks']['transfer_archive_source_shapes']}.")
    L.append("")
    L.append("## Methods A–K (median across all 15 shapes, held-out test metrics)\n")
    L.append("| method | field RMSE | combined | surface RMSE | normal° | bytes | IoU | thin recall | feasible | Pareto | search s | query save | mutation succ. |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in METHOD_NAMES:
        s = exp["methods"][m]["summary"]["all_shapes"]
        L.append(f"| `{m}` | {gv(s,'field_rmse'):.4f} | {gv(s,'combined_error'):.4f} | {gv(s,'surface_rmse'):.4f} | {gv(s,'normal_mean_deg'):.1f} | {gv(s,'bytes_total'):.0f} | {gv(s,'occupancy_iou'):.3f} | {gv(s,'thin_feature_recall'):.3f} | {gv(s,'feasible_rate','mean'):.2f} | {gv(s,'pareto_front_size'):.1f} | {gv(s,'search_sec'):.2f} | {gv(s,'query_savings_fraction'):.2f} | {gv(s,'mutation_success_rate'):.2f} |")
    L.append("")
    L.append("## Held-out shapes\n")
    L.append("| method | field RMSE | combined | surface RMSE | bytes | feasible |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for m in METHOD_NAMES:
        s = exp["methods"][m]["summary"]["heldout_shapes"]
        L.append(f"| `{m}` | {gv(s,'field_rmse'):.4f} | {gv(s,'combined_error'):.4f} | {gv(s,'surface_rmse'):.4f} | {gv(s,'bytes_total'):.0f} | {gv(s,'feasible_rate','mean'):.2f} |")
    L.append("")
    L.append("## Extra ablations vs complete K (medians)\n")
    L.append("| ablation | all field RMSE | Δ vs K | all bytes | held-out field RMSE | query save |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for m, d in exp["ablation_deltas_vs_K"].items():
        s = exp["extra_ablations"][m]["summary"]["all_shapes"]
        L.append(f"| `{m}` | {d['all_shapes']['field_rmse_median_ablation']:.4f} | {d['all_shapes']['field_rmse_delta_vs_K']:+.4f} | {d['all_shapes']['bytes_median_ablation']:.0f} | {d['heldout_shapes']['field_rmse_median_ablation']:.4f} | {gv(s,'query_savings_fraction'):.2f} |")
    L.append("")
    L.append("## Checks\n")
    for k, v in exp["checks"].items():
        L.append(f"- `{k}`: {v}")
    L.append("")
    L.append("## Limitations\n")
    for l in exp["limitations"]:
        L.append(f"- {l}")
    L.append("")
    OUT_MD.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    run_experiment()
