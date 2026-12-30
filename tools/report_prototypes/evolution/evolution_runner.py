#!/usr/bin/env python3
"""Evolutionary search loop with structural/numerical operators, safe crossover,
multi-objective/MAP-Elites selection, neural guidance, failure-informed search,
multi-fidelity promotion, archive transfer, multi-resolution operators,
GPU-surrogate-aware fitness and deterministic checkpoint/resume."""
from __future__ import annotations

import copy
import math
import pickle
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (HERE, ROOT / "tools" / "report_prototypes" / "structure",
          ROOT / "tools" / "report_prototypes" / "multiresolution"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import candidate as cand
import genome as gm
import structural_mutations as sm
import numerical_mutations as nm
import crossover as cx
import fitness as fit
import gpu_cost_model as gcm
import population as pop
import pareto_selection as ps
import novelty_archive as na
import failure_analysis as fa
import multifidelity as mf
import evo_neural_guidance as ng
import transfer_learning as tl


@dataclass
class EvoConfig:
    method: str = "B_genetic_programming"
    selection: str = "scalar"  # scalar, nsga2, map_elites, hybrid
    use_neural: bool = False
    use_failure: bool = False
    use_multifidelity: bool = False
    use_transfer: bool = False
    use_multires: bool = False
    use_gpu_cost: bool = False
    crossover_rate: float = 0.25
    population_size: int = 8
    budget: int = 32
    max_generations: int = 8
    gpu_weight: float = 0.0
    byte_weight: float = 0.00015
    exploration: float = 0.22
    checkpoint_path: Optional[str] = None
    collect_logs: bool = False
    seed: int = 20261230
    adaptive_stagnation: bool = True
    structural_only: bool = False
    numerical_only: bool = False
    failure_mix: float = 0.38


def available_ops(cfg: EvoConfig) -> List[str]:
    if cfg.numerical_only:
        return list(nm.NUMERICAL_OPS)
    ops = list(sm.STRUCTURAL_OPS)
    if cfg.use_multires:
        ops += list(sm.MULTIRES_OPS)
    if not cfg.structural_only:
        ops += list(nm.NUMERICAL_OPS)
    return ops


def _candidate_record(rec: Dict[str, Any], source: str, shape, geom_vec) -> Dict[str, Any]:
    out = dict(rec)
    out["source"] = source
    out["shape"] = shape.name
    out["geometry_features"] = [float(x) for x in geom_vec]
    out["out_short"] = None
    return out


def _evaluate_once(genome: cand.Genome, cfg: EvoConfig, ev: fit.FitnessEvaluator,
                   fidelity: int) -> Dict[str, Any]:
    rec = ev.evaluate(genome, fidelity=fidelity)
    rec = dict(rec)
    rec["scalar_score"] = ev.scalar_score(rec)
    return rec


def _promote(genome: cand.Genome, rec: Dict[str, Any], target_fidelity: int,
             cfg: EvoConfig, ev: fit.FitnessEvaluator, controller: mf.MultiFidelityController) -> Dict[str, Any]:
    cur = rec
    fid = int(rec.get("fidelity", 1))
    while fid < target_fidelity:
        nxt = fid + 1
        cur = ev.evaluate(genome, fidelity=nxt)
        cur = dict(cur)
        cur["scalar_score"] = ev.scalar_score(cur)
        controller.record(cur, nxt)
        fid = nxt
    return cur


def _checkpoint_state(cfg, rng, evaluator, archive, controller, failure_policy, map_elites,
                      population, seen, evaluated_count, generation, history, logs, stats,
                      failure_counts, best_score):
    ev_state = {
        "cache": evaluator.cache,
        "best": evaluator.best,
        "candidate_evaluations": evaluator.candidate_evaluations,
        "fidelity_evaluations": evaluator.fidelity_evaluations,
        "total_queries": evaluator.total_queries,
        "cache_hits": evaluator.cache_hits,
        "eval_time": evaluator.eval_time,
        "seen": list(evaluator._seen_candidates),
        "per_fidelity_queries": dict(evaluator.per_fidelity_queries),
    }
    pop_state = [(g, rec, source) for g, rec, source in population]
    return {
        "version": 1,
        "method": cfg.method,
        "rng_state": rng.bit_generator.state,
        "evaluator": ev_state,
        "archive_pickle": pickle.dumps(archive),
        "controller": controller,
        "failure_policy": failure_policy,
        "map_elites": map_elites,
        "population": pop_state,
        "seen": list(seen),
        "evaluated_count": evaluated_count,
        "generation": generation,
        "history": history,
        "logs": logs,
        "stats": stats,
        "failure_counts": dict(failure_counts),
        "best_score": best_score,
    }


def _restore_checkpoint(path, cfg, rng, evaluator, population, seen):
    with open(path, "rb") as f:
        state = pickle.load(f)
    if state.get("method") != cfg.method:
        raise ValueError("checkpoint method mismatch")
    rng.bit_generator.state = state["rng_state"]
    es = state["evaluator"]
    evaluator.cache = es["cache"]; evaluator.best = es["best"]
    evaluator.candidate_evaluations = es["candidate_evaluations"]
    evaluator.fidelity_evaluations = es["fidelity_evaluations"]
    evaluator.total_queries = es["total_queries"]
    evaluator.cache_hits = es["cache_hits"]
    evaluator.eval_time = es["eval_time"]
    evaluator._seen_candidates = set(es["seen"])
    evaluator.per_fidelity_queries = es["per_fidelity_queries"]
    population = []
    for g, rec, source in state["population"]:
        population.append((g, rec, source))
    return (state, population, set(state["seen"]), state["evaluated_count"],
            state["generation"], state["history"], state["logs"], state["stats"],
            pickle.loads(state["archive_pickle"]), state["controller"],
            state["failure_policy"], state["map_elites"], Counter(state["failure_counts"]),
            state["best_score"])


def run_evolution(shape, data, cfg: EvoConfig, gpu_model: gcm.GpuCostModel,
                  geom_features: np.ndarray, neural_model: Optional[ng.EvolutionNeuralModel] = None,
                  transfer_archive: Optional[na.EvolutionArchive] = None,
                  shape_descriptor: Optional[np.ndarray] = None) -> Dict[str, Any]:
    t_start = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    evaluator = fit.FitnessEvaluator(shape, data, gpu_model, gpu_weight=cfg.gpu_weight,
                                     byte_weight=cfg.byte_weight)
    archive = na.EvolutionArchive()
    controller = mf.MultiFidelityController(enabled=cfg.use_multifidelity, promote_fraction=0.45)
    ops_available = available_ops(cfg)
    failure_policy = fa.FailurePolicy(ops_available)
    map_elites = ps.MapElitesArchive()
    failure_counts: Counter = Counter()
    mutation_logs: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {
        "attempted_mutations": 0, "valid_mutations": 0, "improved_mutations": 0,
        "operator_attempts": {}, "operator_successes": {}, "operator_improvements": {},
        "crossover_attempts": 0, "crossover_successes": 0, "crossover_improvements": 0,
        "duplicate_rejections": 0, "invalid_rejections": 0,
        "initial_population": None, "promotions": {},
        "stagnation_events": 0, "finalist_validations": 0,
        "structural_attempts": 0, "numerical_attempts": 0,
        "structural_improvements": 0, "numerical_improvements": 0,
        "neural_predictions": [],
    }
    population: List[Tuple[cand.Genome, Dict[str, Any], str]] = []
    seen: set = set()
    evaluated_count = 0
    generation = 0
    best_score = 1e9
    logs: List[Dict[str, Any]] = []
    resumed = False
    if cfg.checkpoint_path and Path(cfg.checkpoint_path).exists():
        (state, population, seen, evaluated_count, generation, history, logs, stats,
         archive, controller, failure_policy, map_elites, failure_counts, best_score) = \
            _restore_checkpoint(cfg.checkpoint_path, cfg, rng, evaluator, population, seen)
        mutation_logs = logs
        resumed = True
        # rebuild map_elites keys as dict; pickled object already valid
    context_base = {
        "geometry_features": geom_features,
        "neural_model": neural_model if cfg.use_neural else None,
        "use_transfer": cfg.use_transfer,
        "use_multires": cfg.use_multires,
        "shape_descriptor": shape_descriptor.tolist() if shape_descriptor is not None else None,
    }
    if cfg.use_transfer and transfer_archive is not None and not resumed:
        seeds = tl.retrieve_transfer_seeds(transfer_archive, shape, data, k=2)
        context_base["transfer_seeds"] = seeds
        stats["transfer"] = tl.augmentation_summary(seeds)
    elif cfg.use_transfer:
        stats["transfer"] = {"retrieved": 0, "sources": []}
    if not resumed:
        pop_list = pop.generate_initial_population(shape, data, rng, cfg.population_size, context_base)
        stats["initial_population"] = pop.initial_population_diversity(pop_list)
        # evaluate initial population
        base_fid = 1 if cfg.use_multifidelity else 3
        for source, genome in pop_list:
            if evaluated_count >= cfg.budget:
                break
            h = genome.structural_hash()
            if h in seen:
                continue
            rec = _evaluate_once(genome, cfg, evaluator, base_fid)
            rec = _candidate_record(rec, source, shape, geom_features)
            rec["mutation_type"] = "initialization"
            rec["family"] = None
            seen.add(h); evaluated_count += 1
            population.append((genome, rec, source))
            map_elites.add(rec)
            archive.add({**rec, "shape_descriptor": context_base["shape_descriptor"]}, genome, shape.name, f"init:{source}")
            if rec.get("valid") and rec.get("scalar_score", 1e9) < best_score:
                best_score = rec["scalar_score"]
        if cfg.use_multifidelity:
            _promote_top(population, cfg, ev=evaluator, controller=controller, archive=archive,
                         shape=shape, context_base=context_base)
    # main generations
    while evaluated_count < cfg.budget and generation < cfg.max_generations:
        generation += 1
        gen_start = time.perf_counter()
        improvement_start = best_score
        # choose parents
        candidates_for_parents = [(g, r, s) for g, r, s in population if r.get("valid")]
        if not candidates_for_parents:
            candidates_for_parents = population
        if cfg.selection == "scalar":
            parents_pool = sorted(candidates_for_parents,
                                  key=lambda x: (not x[1].get("feasible", True), x[1].get("scalar_score", 1e9), x[0].structural_hash()))
            parents = parents_pool[: max(2, cfg.population_size // 2)]
        elif cfg.selection == "nsga2":
            idx = ps.nsga2_select([r for _, r, _ in candidates_for_parents],
                                  max(2, cfg.population_size // 2), rng)
            parents = [candidates_for_parents[i] for i in idx]
        elif cfg.selection == "map_elites":
            elites = map_elites.elites()
            elites_sorted = sorted(elites, key=lambda r: (not r.get("feasible", True), r.get("scalar_score", 1e9), str(r.get("hash", ""))))
            by_hash = {g.structural_hash(): (g, r, s) for g, r, s in candidates_for_parents}
            parents = []
            for r in elites_sorted:
                h = r.get("hash")
                if h in by_hash:
                    parents.append(by_hash[h])
                if len(parents) >= max(2, cfg.population_size // 2):
                    break
            if len(parents) < 2:
                parents = parents_pool[: max(2, cfg.population_size // 2)] if 'parents_pool' in locals() else candidates_for_parents[:2]
        else:  # hybrid
            feasible_parents = [(g, r, sp) for g, r, sp in candidates_for_parents if r.get("feasible", True)]
            parent_pool = feasible_parents if (cfg.use_failure and len(feasible_parents) >= 2) else candidates_for_parents
            idx = ps.nsga2_select([r for _, r, _ in parent_pool],
                                  max(2, cfg.population_size // 2), rng)
            parents = [parent_pool[i] for i in idx]
            # inject best MAP-Elites elite if unique
            if map_elites.cells:
                best_cell = min(map_elites.elites(), key=lambda r: (not r.get("feasible", True), r.get("scalar_score", 1e9)))
                for g, r, s in candidates_for_parents:
                    if g.structural_hash() == best_cell.get("hash"):
                        if all(g.structural_hash() != pg.structural_hash() for pg, _, _ in parents):
                            parents.append((g, r, s))
                        break
        offspring: List[Tuple[cand.Genome, Dict[str, Any], str]] = []
        attempts = 0
        max_attempts = max(8, cfg.population_size * 6)
        stagnation_boost = 0.0
        if cfg.adaptive_stagnation and stats.get("stagnation_events", 0) > 0:
            stagnation_boost = min(0.25, 0.08 * stats["stagnation_events"])
        while evaluated_count < cfg.budget and len(offspring) < cfg.population_size and attempts < max_attempts:
            attempts += 1
            op_for_log = None
            family_for_log = None
            neural_meta = None
            source_label = "mutation"
            child = None
            parent_genome, parent_rec, parent_source = parents[int(rng.integers(0, len(parents)))]
            if rng.random() < cfg.crossover_rate and len(parents) >= 2:
                stats["crossover_attempts"] += 1
                other = parents[int(rng.integers(0, len(parents)))][0]
                prefer = "residual" if (cfg.use_multires and rng.random() < 0.4) else None
                child = cx.crossover(parent_genome, other, rng, prefer=prefer)
                if child is not None:
                    stats["crossover_successes"] += 1
                    source_label = "crossover"
                    op_for_log = "crossover"
            if child is None:
                ctx = {
                    "geometry_features": geom_features,
                    "neural_model": neural_model if cfg.use_neural else None,
                    "error_indices": parent_rec.get("worst_field_idx"),
                    "_last_family": None,
                }
                failure_turn = bool(cfg.use_failure) and (
                    not (cfg.use_neural and neural_model is not None and parent_rec.get("valid", False))
                    or float(rng.random()) < float(cfg.failure_mix))
                if failure_turn:
                    targeted = fa.targeted_ops_for_record(parent_rec, ops_available)
                    op = failure_policy.sample(rng, targeted if targeted else ops_available, failure_counts)
                elif cfg.use_neural and neural_model is not None and parent_rec.get("valid", False):
                    op, meta = neural_model.propose_mutation(geom_features, parent_rec,
                                                             ops_available, rng,
                                                             exploration=min(0.55, cfg.exploration + stagnation_boost))
                    op = str(op)
                    neural_meta = meta
                else:
                    if stagnation_boost > 0 and rng.random() < stagnation_boost:
                        op = str(ops_available[int(rng.integers(0, len(ops_available)))])
                    else:
                        op = str(ops_available[int(rng.integers(0, len(ops_available)))])
                if op in sm.OP_FUNCS:
                    child = sm.apply_structural_op(op, parent_genome, rng, shape, data, ctx)
                elif op in nm.OP_FUNCS:
                    child = nm.apply_numerical_op(op, parent_genome, rng, shape, data, ctx)
                else:
                    child = None
                op_for_log = op
                family_for_log = ctx.get("_last_family")
                stats["attempted_mutations"] += 1
                stats["operator_attempts"][op] = stats["operator_attempts"].get(op, 0) + 1
                if op in sm.OP_FUNCS:
                    stats["structural_attempts"] += 1
                elif op in nm.OP_FUNCS:
                    stats["numerical_attempts"] += 1
            if child is None:
                stats["invalid_rejections"] += 1
                continue
            h = child.structural_hash()
            if h in seen:
                stats["duplicate_rejections"] += 1
                continue
            rec = _evaluate_once(child, cfg, evaluator, 1 if cfg.use_multifidelity else 3)
            rec = _candidate_record(rec, source_label, shape, geom_features)
            rec["mutation_type"] = op_for_log or source_label
            rec["family"] = family_for_log
            rec["parent_hash"] = parent_genome.structural_hash()
            rec["parent_score"] = parent_rec.get("scalar_score")
            seen.add(h)
            evaluated_count += 1
            if rec.get("valid"):
                stats["valid_mutations"] += 1
                parent_score = float(parent_rec.get("scalar_score", 1e9))
                child_score = float(rec.get("scalar_score", 1e9))
                improved = bool(rec.get("valid") and child_score < parent_score - 1e-4)
                rel_imp = float((parent_score - child_score) / max(parent_score, 1e-9)) if improved else 0.0
                rec["relative_improvement"] = rel_imp
                if improved:
                    stats["improved_mutations"] += 1
                    if source_label == "crossover":
                        stats["crossover_improvements"] += 1
                    if op_for_log:
                        stats["operator_successes"][op_for_log] = stats["operator_successes"].get(op_for_log, 0) + 1
                        stats["operator_improvements"][op_for_log] = stats["operator_improvements"].get(op_for_log, 0) + 1
                        if op_for_log in sm.OP_FUNCS:
                            stats["structural_improvements"] += 1
                        elif op_for_log in nm.OP_FUNCS:
                            stats["numerical_improvements"] += 1
                if neural_meta is not None and len(stats["neural_predictions"]) < 300:
                    stats["neural_predictions"].append({
                        "shape": shape.name, "op": op_for_log,
                        "predicted_probability": float(neural_meta.get("predicted_probability", 0.5)),
                        "predicted_delta": float(neural_meta.get("predicted_delta", 0.0)),
                        "confidence": float(neural_meta.get("confidence", 0.0)),
                        "improved": bool(improved), "relative_improvement": float(rel_imp),
                    })
            else:
                improved = False; rel_imp = 0.0
            fail_classes = fa.classify_failures(rec) if not improved else []
            if fail_classes:
                for fc in fail_classes:
                    failure_counts[fc] += 1
                archive.failure_history.append({"mutation": op_for_log, "classes": fail_classes,
                                                "hash": rec.get("hash")})
            if cfg.use_failure and op_for_log:
                failure_policy.update(op_for_log, improved, fail_classes, rel_imp)
            if parent_rec.get("valid", False):
                archive.record_mutation(op_for_log or source_label, improved, rel_imp, fail_classes)
            if cfg.collect_logs and op_for_log and op_for_log != "crossover" and parent_rec.get("valid", False):
                mutation_logs.append({
                    "shape": shape.name,
                    "geometry_features": [float(x) for x in geom_features],
                    "parent_record": {k: v for k, v in parent_rec.items()
                                      if k not in ("geometry_features", "topology")},
                    "mutation_type": op_for_log,
                    "family": family_for_log,
                    "improved": improved,
                    "relative_improvement": rel_imp,
                    "child_score": float(rec.get("scalar_score", 1e9)),
                    "parent_score": float(parent_rec.get("scalar_score", 1e9)),
                    "child_hash": rec.get("hash"),
                })
            offspring.append((child, rec, source_label))
            archive.add({**rec, "shape_descriptor": context_base["shape_descriptor"]}, child, shape.name, f"{cfg.method}:{source_label}")
            map_elites.add(rec)
            if rec.get("scalar_score", 1e9) < best_score and rec.get("valid"):
                best_score = rec["scalar_score"]
        combined = population + offspring
        # promote multi-fidelity candidates after each generation
        if cfg.use_multifidelity and combined:
            _promote_top(combined, cfg, ev=evaluator, controller=controller, archive=archive,
                         shape=shape, context_base=context_base, population_for_feedback=None)
            # update population/offspring records with promoted versions from evaluator cache
            combined = [_refresh_record(g, r, s, evaluator, cfg) for g, r, s in combined]
        # deduplicate by hash keeping lowest scalar / highest fidelity
        by_hash = {}
        for g, r, s in combined:
            h = g.structural_hash()
            if h not in by_hash or (r.get("fidelity", 0) > by_hash[h][1].get("fidelity", 0)) or \
               (r.get("fidelity", 0) == by_hash[h][1].get("fidelity", 0) and r.get("scalar_score", 1e9) < by_hash[h][1].get("scalar_score", 1e9)):
                by_hash[h] = (g, r, s)
        combined = list(by_hash.values())
        if cfg.selection == "scalar":
            combined.sort(key=lambda x: (not x[1].get("feasible", True), x[1].get("scalar_score", 1e9), x[0].structural_hash()))
            new_pop = combined[: cfg.population_size]
        elif cfg.selection == "nsga2":
            idx = ps.nsga2_select([r for _, r, _ in combined], cfg.population_size, rng)
            new_pop = [combined[i] for i in idx]
        elif cfg.selection == "map_elites":
            for g, r, s in combined:
                map_elites.add(r)
            elite_by_hash = {r.get("hash"): r for r in map_elites.elites()}
            ranked = sorted(combined, key=lambda x: (not x[1].get("feasible", True), x[1].get("scalar_score", 1e9), x[0].structural_hash()))
            new_pop = []
            used = set()
            for g, r, s in ranked:
                eh = r.get("hash")
                if eh in elite_by_hash and eh not in used:
                    new_pop.append((g, r, s)); used.add(eh)
                if len(new_pop) >= cfg.population_size:
                    break
            for item in ranked:
                if len(new_pop) >= cfg.population_size:
                    break
                if item[0].structural_hash() not in {x[0].structural_hash() for x in new_pop}:
                    new_pop.append(item)
        else:  # hybrid
            idx = ps.nsga2_select([r for _, r, _ in combined], cfg.population_size, rng)
            ns = [combined[i] for i in idx]
            for g, r, s in combined:
                map_elites.add(r)
            new_pop = list(ns)
            used = {g.structural_hash() for g, _, _ in new_pop}
            elites_sorted = sorted(map_elites.elites(), key=lambda r: (not r.get("feasible", True), r.get("scalar_score", 1e9), str(r.get("hash", ""))))
            for r in elites_sorted:
                if len(new_pop) >= cfg.population_size:
                    break
                h = r.get("hash")
                if h in used:
                    continue
                match = next(((g, rr, ss) for g, rr, ss in combined if g.structural_hash() == h), None)
                if match:
                    new_pop.append(match); used.add(h)
        population = new_pop[: cfg.population_size]
        # record generation
        div = ps.diversity_metrics([r for _, r, _ in population])
        best_rec = min((r for _, r, _ in population if r.get("valid", False)),
                       key=lambda r: (not r.get("feasible", True), r.get("scalar_score", 1e9)), default=None)
        best_now = best_rec.get("scalar_score", 1e9) if best_rec else 1e9
        no_progress = (improvement_start - best_now) < 0.008 * max(abs(improvement_start), 1e-6)
        if no_progress:
            stats["stagnation_events"] = stats.get("stagnation_events", 0) + 1
        if generation >= 2 and no_progress:
            pass
        gen_entry = {
            "generation": generation,
            "evaluated_candidates": evaluated_count,
            "best_scalar": float(best_now),
            "best_field_rmse": float(best_rec.get("field_rmse")) if best_rec and best_rec.get("field_rmse") is not None else None,
            "best_surface_rmse": float(best_rec.get("surface_rmse")) if best_rec and best_rec.get("surface_rmse") is not None else None,
            "best_bytes": int(best_rec.get("bytes")) if best_rec and best_rec.get("bytes") is not None else None,
            "generation_sec": float(time.perf_counter() - gen_start),
            **div,
            "stagnation_events": stats.get("stagnation_events", 0),
        }
        history.append(gen_entry)
        archive.add_generation(gen_entry)
        logs = mutation_logs
        if cfg.checkpoint_path:
            state = _checkpoint_state(cfg, rng, evaluator, archive, controller, failure_policy,
                                      map_elites, population, seen, evaluated_count, generation,
                                      history, mutation_logs, stats, failure_counts, best_score)
            Path(cfg.checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            with open(cfg.checkpoint_path, "wb") as f:
                pickle.dump(state, f, protocol=4)
    # final validation selection on independent validation split
    finalist_pool = []
    for g, r, s in population:
        finalist_pool.append((g, r, s))
    for entry in archive.pareto[:6]:
        g = archive.genome_from_entry(entry)
        if g is not None:
            finalist_pool.append((g, entry, entry.get("source", "archive")))
    unique = {}
    for g, r, s in finalist_pool:
        h = g.structural_hash()
        if h not in unique or r.get("scalar_score", 1e9) < unique[h][1].get("scalar_score", 1e9):
            unique[h] = (g, r, s)
    finalists = sorted(unique.values(),
                       key=lambda x: (not x[1].get("feasible", True),
                                      x[1].get("fidelity", 3) < 3,
                                      x[1].get("scalar_score", 1e9), x[0].structural_hash()))[:5]
    best_final = None
    for g, r, s in finalists:
        val = evaluator.evaluate_validation(g, fidelity=4)
        stats["finalist_validations"] += 1
        if val.get("valid"):
            val["hash"] = g.structural_hash()
            score = evaluator.scalar_score(val)
            val["validation_scalar_score"] = float(score)
            val["search_source"] = s
            val["search_fidelity"] = int(r.get("fidelity", 3))
            val["search_bytes"] = int(r.get("bytes", val.get("bytes", 0)))
            val["search_primitives"] = int(r.get("primitives", 0))
            if best_final is None or (
                (not val.get("feasible", True), float(score), g.structural_hash()) <
                (not best_final[1].get("feasible", True), float(best_final[1].get("validation_scalar_score", 1e9)),
                 best_final[0].structural_hash())
            ):
                best_final = (g, val)
    if best_final is None:
        # deterministic fallback simple sphere program
        gb = cand.Genome(cand.prim("sphere", (0, 0, 0, 0.35)), 16)
        val = evaluator.evaluate_validation(gb, fidelity=4)
        val["validation_scalar_score"] = evaluator.scalar_score(val)
        best_final = (gb, val)
    best_g, best_val = best_final
    total_sec = time.perf_counter() - t_start
    # search stats and summaries
    baseline_queries = cfg.budget * 344  # nominal F3 queries per candidate
    ev_sum = evaluator.summary(baseline_queries)
    controller_summary = controller.summary(evaluator.total_queries, baseline_queries, evaluated_count)
    stats["total_sec"] = float(total_sec)
    stats["evaluated_candidates"] = int(evaluated_count)
    stats["generations"] = int(generation)
    stats["seen_candidates"] = len(seen)
    stats["unique_evaluated_valid"] = int(sum(1 for r in evaluator.cache.values() if r.get("valid")))
    stats["best_search_scalar"] = float(best_score)
    stats["resumed"] = bool(resumed)
    stats["failure_counts"] = dict(failure_counts)
    stats["failure_policy_weights"] = {k: float(v) for k, v in failure_policy.weights.items()}
    stats["final_validation"] = best_val
    stats["archive_summary"] = archive.summary()
    stats["evaluation_summary"] = ev_sum
    stats["multifidelity_summary"] = controller_summary
    stats["initial_population"] = stats.get("initial_population") or {}
    return {
        "method": cfg.method,
        "config": {k: v for k, v in cfg.__dict__.items() if k != "checkpoint_path"},
        "best_genome": best_g,
        "best_validation": best_val,
        "history": history,
        "mutation_logs": mutation_logs,
        "archive": archive,
        "archive_summary": stats["archive_summary"],
        "stats": stats,
        "total_sec": total_sec,
    }


def _refresh_record(genome, rec, source, evaluator, cfg):
    # choose highest-fidelity cached result for this candidate
    h = genome.structural_hash()
    best = rec
    for f in (5, 4, 3, 2, 1):
        r = evaluator.cache.get((h, f))
        if r is not None and r.get("valid"):
            if int(r.get("fidelity", 1)) >= int(best.get("fidelity", 1)):
                best = dict(r)
                best["scalar_score"] = evaluator.scalar_score(best)
                best["source"] = best.get("source", source)
                best["shape"] = best.get("shape", rec.get("shape"))
                best["geometry_features"] = rec.get("geometry_features", best.get("geometry_features"))
                best["mutation_type"] = rec.get("mutation_type")
                best["family"] = rec.get("family")
                break
    return genome, best, source


def _promote_top(combined, cfg, ev, controller, archive, shape, context_base, population_for_feedback=None):
    """Promote a bounded number of promising candidates through F2 -> F3.
    Final validation F4/F5 is performed separately for all methods."""
    if not cfg.use_multifidelity or not combined:
        return
    valid = [(g, r, s) for g, r, s in combined if r.get("valid_", r.get("valid", False)) and r.get("fidelity", 1) == 1]
    valid.sort(key=lambda x: (not x[1].get("feasible", True), x[1].get("scalar_score", 1e9), x[0].structural_hash()))
    n2 = min(len(valid), max(2, cfg.population_size // 4))
    for g, r, s in valid[:n2]:
        r2 = ev.evaluate(g, fidelity=2)
        r2 = dict(r2); r2["scalar_score"] = ev.scalar_score(r2)
        controller.record(r2, None)
        controller.promotions["F1->F2"] = controller.promotions.get("F1->F2", 0) + 1
        # replace in combined
        for i, (gg, rr, ss) in enumerate(combined):
            if gg.structural_hash() == g.structural_hash():
                combined[i] = (gg, _candidate_record(r2, ss, shape, context_base["geometry_features"]), ss)
                break
        archive.add({**r2, "shape_descriptor": context_base.get("shape_descriptor")}, g, shape.name, "promoted:F2")
    # promote top 1 to F3
    valid2 = [(g, r, s) for g, r, s in combined if r.get("valid", False) and r.get("fidelity", 1) == 2]
    valid2.sort(key=lambda x: (not x[1].get("feasible", True), x[1].get("scalar_score", 1e9), x[0].structural_hash()))
    for g, r, s in valid2[:1]:
        r3 = ev.evaluate(g, fidelity=3)
        r3 = dict(r3); r3["scalar_score"] = ev.scalar_score(r3)
        controller.record(r3, None)
        controller.promotions["F2->F3"] = controller.promotions.get("F2->F3", 0) + 1
        for i, (gg, rr, ss) in enumerate(combined):
            if gg.structural_hash() == g.structural_hash():
                combined[i] = (gg, _candidate_record(r3, ss, shape, context_base["geometry_features"]), ss)
                break
        archive.add({**r3, "shape_descriptor": context_base.get("shape_descriptor")}, g, shape.name, "promoted:F3")
