#!/usr/bin/env python3
"""Discovery strategies compared in Prompt 11.

All strategies operate through the same isolated ExperimentRunner/Oracle and
the same per-shape evaluation budget.  State is JSON-serializable so the
runner can checkpoint/resume every strategy after each candidate evaluation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import components as comp
import experiment_engine as ee
import oracle as orc
import runner as rnr
import search as srch


def _get_shapes(ctx: orc.StrategyContext) -> List[str]:
    shapes = ctx.experiment_spec.get("benchmark_parameters", {}).get("shapes")
    if shapes:
        return list(shapes)
    return list(ctx.dataset["train_shapes"])


def _get_budget_per_shape(ctx: orc.StrategyContext, default: int = 8) -> int:
    b = ctx.experiment_spec.get("benchmark_parameters", {}).get("search_budget_per_shape", default)
    return max(1, int(b))


def _shape_meta(dataset: Dict[str, Any], shape: str) -> Dict[str, Any]:
    m = dataset["metadata"][shape]
    return {"name": shape, "analytic_csg": bool(m["analytic_csg"]),
            "category": m["category"], "tags": list(m["tags"])}


def _shape_feature(dataset: Dict[str, Any], shape: str) -> np.ndarray:
    return np.asarray(dataset["metadata"][shape]["feature_vector"], dtype=np.float64)


def _outcome_for(ctx: orc.StrategyContext, shape: str, spec_hash: str) -> Optional[Dict[str, Any]]:
    key = f"{shape}:{spec_hash}"
    if key in ctx.oracle.cache:
        return ctx.oracle.cache[key]
    for h in reversed(ctx.history):
        if h.get("shape") == shape and h.get("spec_hash") == spec_hash:
            return {"ok": h.get("ok"), "feasible": h.get("feasible"),
                    "failure_labels": list(h.get("failure_labels", [])),
                    "metrics": h.get("metrics"), "shape": shape,
                    "spec_hash": spec_hash}
    return None


def _compact_from_outcome(out: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if out is None:
        return None
    if "metrics" in out:
        if out.get("metrics") and "size" in out.get("metrics", {}) and "test" in out.get("metrics", {}):
            return orc.compact_outcome(out)
        return out.get("metrics")
    # already a compact metrics dictionary (e.g. reconstructed from history)
    if "size" in out and "test" in out:
        return out
    return None


def selection_summary(selected: Dict[str, Dict[str, Any]], ctx: orc.StrategyContext) -> Dict[str, Any]:
    per_shape: Dict[str, Any] = {}
    vals = []
    for shape, spec in selected.items():
        sh = comp.spec_hash(spec)
        out = _outcome_for(ctx, shape, sh)
        compact = _compact_from_outcome(out)
        m = compact or {}
        test = m.get("test") or {}
        val = m.get("val") or {}
        size = m.get("size") or {}
        cpu = m.get("cpu") or {}
        per_shape[shape] = {
            "spec": spec, "spec_hash": sh,
            "feasible": bool(out.get("feasible", False)) if out else False,
            "failure_labels": list(m.get("failure_labels", [])) if False else (list(out.get("failure_labels", [])) if out else ["not_evaluated"]),
            "val": val, "test": test,
            "bound_satisfied_test": m.get("bound_satisfied_test"),
            "asset_bytes_zlib": size.get("asset_bytes_zlib"),
            "serialized_bytes_raw": size.get("serialized_bytes_raw"),
            "compression_ratio_vs_dense64": size.get("compression_ratio_vs_dense64"),
            "cpu_eval_us_per_point": cpu.get("eval_us_per_point"),
            "cpu_eval_timing_cv": cpu.get("eval_timing_cv"),
            "build_sec": cpu.get("build_sec"),
            "lod": m.get("lod"),
            "metrics_compact": m,
        }
        vals.append(per_shape[shape])
    n = max(len(vals), 1)
    def mean(path_seq):
        arr = []
        for x in vals:
            cur = x
            ok = True
            for p in path_seq:
                if isinstance(cur, dict) and p in cur and cur[p] is not None:
                    cur = cur[p]
                else:
                    ok = False; break
            if ok and isinstance(cur, (int, float)) and math.isfinite(float(cur)):
                arr.append(float(cur))
        return float(np.mean(arr)) if arr else None
    summary = {
        "shapes": len(per_shape),
        "per_shape": per_shape,
        "mean_test_field_max": mean(["test", "field_max"]),
        "mean_test_field_rmse": mean(["test", "field_rmse"]),
        "mean_test_sign_error": mean(["test", "sign_error"]),
        "mean_test_occupancy_iou": mean(["test", "occupancy_iou"]),
        "mean_test_thin_recall": mean(["test", "thin_feature_recall"]),
        "topology_exact_fraction": (float(np.mean([bool(x["test"].get("topology_exact", False)) for x in vals])) if vals else 0.0),
        "feasible_fraction": (float(np.mean([bool(x["feasible"]) for x in vals])) if vals else 0.0),
        "mean_asset_bytes_zlib": mean(["asset_bytes_zlib"]),
        "mean_cpu_eval_us_per_point": mean(["cpu_eval_us_per_point"]),
        "mean_build_sec": mean(["build_sec"]),
    }
    return summary


class _BaseStrategy(rnr.Strategy):
    version = "1.0"
    def finalize(self, state: Dict[str, Any], ctx: orc.StrategyContext) -> Dict[str, Any]:
        selected = state.get("selected", {})
        summary = selection_summary(selected, ctx)
        return {
            "valid": bool(len(selected) > 0),
            "selected": selected,
            "summary": summary,
            "strategy_notes": state.get("notes", {}),
            "stop_reason": state.get("stop_reason", "completed"),
        }


class TaskListStrategy(_BaseStrategy):
    """Evaluate an explicit ordered list of (shape, spec, kind) tasks with
    checkpointing/resume and archive records (used for the pilot study)."""
    def __init__(self, tasks: Sequence[Dict[str, Any]], name: str = "task_list", version: str = "1.0"):
        self.tasks = [{"shape": t["shape"], "spec": comp.canonical_spec(t["spec"]),
                       "kind": t.get("kind", "task")} for t in tasks]
        self.name = name; self.version = version

    def init_state(self, ctx):
        return {"tasks": copy.deepcopy(self.tasks), "idx": 0, "evals": 0,
                "selected": {}, "notes": {"search_evaluations": 0, "task_count": len(self.tasks)}}

    def step(self, state, ctx):
        i = int(state["idx"])
        if i >= len(state["tasks"]):
            return state, True
        t = state["tasks"][i]
        out = ctx.evaluate(t["shape"], t["spec"], {"strategy": self.name, "kind": t.get("kind", "task")})
        state["idx"] = i + 1
        state["evals"] = int(state["evals"]) + 1
        state["notes"]["search_evaluations"] = int(state["evals"])
        return state, state["idx"] >= len(state["tasks"])

    def finalize(self, state, ctx):
        return {"valid": True, "selected": state.get("selected", {}), "tasks_completed": int(state["evals"]),
                "task_count": len(state["tasks"]), "strategy_notes": state["notes"], "stop_reason": "completed"}


class ManualSelectionStrategy(_BaseStrategy):
    name = "manual_algorithm_selection"

    def init_state(self, ctx):
        shapes = _get_shapes(ctx)
        specs = {}
        for sh in shapes:
            specs[sh] = srch.manual_spec_for_shape(_shape_meta(ctx.dataset, sh))
        return {"shapes": shapes, "queue": specs, "idx": 0, "selected": {},
                "evals": 0, "notes": {"search_evaluations": 0,
                                      "rule": "analytic shapes -> optimized analytic_csg; terrain/organic -> grid16fp16; high-frequency -> wavelet16; thin/topology -> region quadratic"}}

    def step(self, state, ctx):
        idx = int(state["idx"]); shapes = state["shapes"]
        if idx >= len(shapes):
            return state, True
        sh = shapes[idx]
        spec = state["queue"][sh]
        out = ctx.evaluate(sh, spec, {"strategy": self.name, "idx": idx})
        state["selected"][sh] = spec
        state["idx"] = idx + 1
        state["evals"] = int(state["evals"]) + 1
        return state, state["idx"] >= len(shapes)

    def finalize(self, state, ctx):
        res = super().finalize(state, ctx)
        res["strategy_notes"]["final_validation_evaluations"] = int(state.get("evals", 0))
        return res


PARAM_OPT_REGION_CONFIGS = [
    {"budget": 0.04, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
    {"budget": 0.02, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
    {"budget": 0.08, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
    {"budget": 0.04, "max_depth": 3, "min_depth": 1, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
    {"budget": 0.02, "max_depth": 1, "min_depth": 0, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
    {"budget": 0.03, "max_depth": 2, "min_depth": 0, "basis": 1, "bits": 16, "n_lattice": 4, "adapt": True},
    {"budget": 0.04, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 32, "n_lattice": 4, "adapt": True},
    {"budget": 0.015, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
]


class ParameterOptimizationStrategy(_BaseStrategy):
    name = "automated_parameter_optimization"

    def init_state(self, ctx):
        shapes = _get_shapes(ctx)
        return {"shapes": shapes, "shape_idx": 0, "cfg_idx": 0, "selected": {},
                "best": {}, "evals": 0, "budget_per_shape": _get_budget_per_shape(ctx),
                "configs": copy.deepcopy(PARAM_OPT_REGION_CONFIGS),
                "notes": {"search_family": "region_polynomial single-family parameter sweep",
                          "search_evaluations": 0, "configurations_tested_per_shape": 0}}

    def step(self, state, ctx):
        si = int(state["shape_idx"]); shapes = state["shapes"]
        if si >= len(shapes):
            return state, True
        sh = shapes[si]; meta = _shape_meta(ctx.dataset, sh)
        B = int(state["budget_per_shape"]); configs = state["configs"]
        ci = int(state["cfg_idx"])
        if ci >= min(B, len(configs)):
            # finalize shape selection and move on
            best = state["best"].get(sh)
            if best:
                state["selected"][sh] = best["spec"]
            state["shape_idx"] = si + 1
            state["cfg_idx"] = 0
            state["notes"]["configurations_tested_per_shape"] = ci
            return state, state["shape_idx"] >= len(shapes)
        params = configs[ci]
        spec = srch.make_spec("region", params, None, None, [])
        out = ctx.evaluate(sh, spec, {"strategy": self.name, "cfg_idx": ci})
        key = list(srch.selection_key(out))
        cur = state["best"].get(sh)
        if cur is None or tuple(key) < tuple(cur["key"]):
            state["best"][sh] = {"spec": spec, "key": key}
        state["cfg_idx"] = ci + 1
        state["evals"] = int(state["evals"]) + 1
        state["notes"]["search_evaluations"] = int(state["evals"])
        if state["cfg_idx"] >= min(B, len(configs)):
            state["selected"][sh] = state["best"][sh]["spec"]
            state["shape_idx"] = si + 1
            state["cfg_idx"] = 0
        return state, state["shape_idx"] >= len(shapes)


class EvolutionaryStrategy(_BaseStrategy):
    name = "evolutionary_algorithm_discovery"
    version = "1.1"

    def init_state(self, ctx):
        shapes = _get_shapes(ctx)
        return {
            "shapes": shapes, "shape_idx": 0, "pop": [], "pop_keys": [], "seen": [],
            "evals_shape": 0, "selected": {}, "rng_state": int(ctx.seed) & 0xFFFFFFFFFFFFFFFF,
            "budget_per_shape": _get_budget_per_shape(ctx),
            "pop_size": int(min(int(ctx.monitor.budget.max_population),
                                max(2, int(ctx.experiment_spec.get("benchmark_parameters", {}).get("population_size", 4))))),
            "evals": 0, "generation": 0,
            "notes": {"search_evaluations": 0, "population_size": 4, "mutation_operators": ["op_replace", "param_mutate", "residual_toggle", "crossover", "pass_mutate"], "crossover_uses": 0, "mutation_uses": 0},
        }

    def _new_shape_state(self, state, ctx, sh):
        state["pop"] = []; state["pop_keys"] = []; state["seen"] = []
        state["evals_shape"] = 0; state["generation"] = 0

    def step(self, state, ctx):
        si = int(state["shape_idx"]); shapes = state["shapes"]
        if si >= len(shapes):
            return state, True
        sh = shapes[si]; meta = _shape_meta(ctx.dataset, sh)
        B = int(state["budget_per_shape"]); pop_size = int(state["pop_size"])
        rng = srch.RNG.from_state(state["rng_state"])
        e = int(state["evals_shape"])
        if e >= B:
            # select best from population
            if state["pop"]:
                best_i = min(range(len(state["pop_keys"])), key=lambda i: tuple(state["pop_keys"][i]))
                state["selected"][sh] = state["pop"][best_i]
            state["shape_idx"] = si + 1
            self._new_shape_state(state, ctx, sh)
            state["rng_state"] = rng.state_dict()
            return state, state["shape_idx"] >= len(shapes)
        # propose candidate
        seen = set(state["seen"])
        cand = None
        for _try in range(100):
            if len(state["pop"]) < min(pop_size, B):
                c = srch.sample_spec(rng, meta)
            elif rng.random() < 0.22 and len(state["pop"]) >= 2:
                idxs = rng.sample_unique(list(range(len(state["pop"]))), 2)
                c = srch.crossover_specs(rng, state["pop"][idxs[0]], state["pop"][idxs[1]], meta)
                state["notes"]["crossover_uses"] = int(state["notes"].get("crossover_uses", 0)) + 1
            else:
                # tournament selection from current population
                cand_idxs = rng.sample_unique(list(range(len(state["pop"]))), min(2, len(state["pop"])))
                parent_i = min(cand_idxs, key=lambda i: tuple(state["pop_keys"][i]))
                c = srch.mutate_spec(rng, state["pop"][parent_i], meta, strength=1)
                state["notes"]["mutation_uses"] = int(state["notes"].get("mutation_uses", 0)) + 1
            h = comp.spec_hash(c)
            if h not in seen:
                cand = c; break
        if cand is None:
            cand = srch.sample_spec(rng, meta)
        out = ctx.evaluate(sh, cand, {"strategy": self.name, "generation": int(state["generation"]), "eval_in_shape": e})
        h = comp.spec_hash(cand)
        key = list(srch.selection_key(out))
        state["seen"].append(h)
        if len(state["pop"]) < pop_size and len(state["pop"]) < B:
            state["pop"].append(cand); state["pop_keys"].append(key)
        else:
            # steady-state replacement of worst if child improves
            worst_i = max(range(len(state["pop_keys"])), key=lambda i: tuple(state["pop_keys"][i]))
            if tuple(key) < tuple(state["pop_keys"][worst_i]):
                state["pop"][worst_i] = cand; state["pop_keys"][worst_i] = key
            state["generation"] = int(state["generation"]) + 1
        state["evals_shape"] = e + 1
        state["evals"] = int(state["evals"]) + 1
        state["notes"]["search_evaluations"] = int(state["evals"])
        state["rng_state"] = rng.state_dict()
        if state["evals_shape"] >= B:
            best_i = min(range(len(state["pop_keys"])), key=lambda i: tuple(state["pop_keys"][i]))
            state["selected"][sh] = state["pop"][best_i]
            state["shape_idx"] = si + 1
            self._new_shape_state(state, ctx, sh)
        return state, state["shape_idx"] >= len(shapes)


class GrammarSynthesisStrategy(_BaseStrategy):
    name = "grammar_based_program_synthesis"
    version = "1.1"

    def init_state(self, ctx):
        shapes = _get_shapes(ctx)
        first = shapes[0] if shapes else None
        cands = srch.grammar_candidates(_shape_meta(ctx.dataset, first), 256) if first else []
        return {
            "shapes": shapes, "shape_idx": 0, "cursor": 0, "candidates": cands,
            "best": {}, "selected": {}, "evals": 0, "evals_shape": 0,
            "budget_per_shape": _get_budget_per_shape(ctx),
            "rule_counts": {}, "notes": {"search_evaluations": 0, "grammar_rules": ["Pipeline -> Base Residual Passes", "Base -> analytic_csg|grid|wavelet|symbol|tensor|rbf|region", "Residual -> none|region|wavelet|symbol|grid|rbf", "Passes -> none|light|structural"], "grammar_depth_limit": int(ctx.monitor.budget.max_search_depth)},
        }

    def step(self, state, ctx):
        si = int(state["shape_idx"]); shapes = state["shapes"]
        if si >= len(shapes):
            return state, True
        sh = shapes[si]; meta = _shape_meta(ctx.dataset, sh)
        B = int(state["budget_per_shape"])
        if int(state["evals_shape"]) >= B or int(state["cursor"]) >= len(state["candidates"]):
            best = state["best"].get(sh)
            if best:
                state["selected"][sh] = best["spec"]
            state["shape_idx"] = si + 1; state["cursor"] = 0; state["evals_shape"] = 0
            state["candidates"] = (srch.grammar_candidates(_shape_meta(ctx.dataset, shapes[si + 1]), 256)
                                   if si + 1 < len(shapes) else [])
            return state, state["shape_idx"] >= len(shapes)
        spec = state["candidates"][int(state["cursor"])]
        state["cursor"] = int(state["cursor"]) + 1
        out = ctx.evaluate(sh, spec, {"strategy": self.name, "derivation_index": int(state["cursor"]) - 1})
        key = list(srch.selection_key(out))
        bop = spec["base"]["op"]; rop = spec["residual"]["op"] if spec["residual"] else "none"
        rule = f"Base->{bop};Residual->{rop};Passes->{len(spec['passes'])}"
        state["rule_counts"][rule] = int(state["rule_counts"].get(rule, 0)) + 1
        cur = state["best"].get(sh)
        if cur is None or tuple(key) < tuple(cur["key"]):
            state["best"][sh] = {"spec": spec, "key": key}
        state["evals"] = int(state["evals"]) + 1
        state["evals_shape"] = int(state["evals_shape"]) + 1
        state["notes"]["search_evaluations"] = int(state["evals"])
        state["notes"]["rule_counts"] = dict(sorted(state["rule_counts"].items()))
        if int(state["evals_shape"]) >= B:
            state["selected"][sh] = state["best"][sh]["spec"]
            state["shape_idx"] = si + 1; state["cursor"] = 0; state["evals_shape"] = 0
            state["candidates"] = (srch.grammar_candidates(_shape_meta(ctx.dataset, shapes[si + 1]), 256)
                                   if si + 1 < len(shapes) else [])
        return state, state["shape_idx"] >= len(shapes)


def _pilot_rows_for_training(ctx: orc.StrategyContext, exclude_shape: Optional[str] = None):
    rows = []
    for rec in ctx.shared.get("pilot_outcomes", []):
        if exclude_shape is not None and rec.get("shape") == exclude_shape:
            continue
        spec = rec.get("spec"); sh = rec.get("shape")
        if spec is None or sh not in ctx.dataset["metadata"]:
            continue
        m = rec.get("metrics") or {}
        # pilot records have compact metrics
        ok = bool(rec.get("ok", False))
        feas = bool(rec.get("feasible", False))
        X = np.concatenate([_shape_feature(ctx.dataset, sh), comp.candidate_feature_vector(spec)])
        if ok and m.get("val"):
            v = m["val"]
            size = m.get("size", {})
            Y = np.array([math.log1p(max(float(v.get("field_max", 1.0)), 1e-5)),
                          math.log(max(float(size.get("asset_bytes_zlib", 1e7)), 1.0)),
                          1.0 if feas else 0.0])
        else:
            Y = np.array([math.log1p(1.0), math.log(1e7), 0.0])
        rows.append((X, Y, rec))
    return rows


class NeuralGuidedStrategy(_BaseStrategy):
    name = "neural_guided_candidate_generation"
    version = "1.1"

    def init_state(self, ctx):
        shapes = _get_shapes(ctx)
        t0 = time.perf_counter()
        pilot = ctx.shared.get("pilot_outcomes", [])
        B = _get_budget_per_shape(ctx)
        proposals: Dict[str, List[Dict[str, Any]]] = {}
        model_info = {}
        for si, sh in enumerate(shapes):
            meta = _shape_meta(ctx.dataset, sh)
            rows = _pilot_rows_for_training(ctx, exclude_shape=sh)
            if len(rows) < 8:
                rows = _pilot_rows_for_training(ctx, exclude_shape=None)
            X = np.stack([r[0] for r in rows]) if rows else np.zeros((0, ctx.dataset and len(_shape_feature(ctx.dataset, sh)) + len(comp.candidate_feature_vector(srch.manual_spec_for_shape(meta)))))
            Y = np.stack([r[1] for r in rows]) if rows else np.zeros((0, 3))
            n_in = X.shape[1] if X.ndim == 2 and X.shape[1] > 0 else len(_shape_feature(ctx.dataset, sh)) + len(comp.candidate_feature_vector(srch.manual_spec_for_shape(meta)))
            model = srch.MLPUtilityModel(n_in=n_in, hidden=12, n_out=3, seed=(int(ctx.seed) + 97 * (si + 1)) & 0x7FFFFFFF)
            tfit = time.perf_counter()
            if len(X) >= 8:
                fit_info = model.fit(X, Y, epochs=110, lr=0.04)
            else:
                fit_info = {"rows": int(len(X)), "epochs": 0, "mse": None, "hidden": 12}
            fit_sec = time.perf_counter() - tfit
            # candidate proposal pool: deterministic grammar sample + random grammar specs
            rng = srch.RNG((int(ctx.seed) + 131 * (si + 1)) & 0xFFFFFFFFFFFFFFFF)
            all_cands = srch.grammar_candidates(meta, 180)
            # add random samples too
            for _ in range(80):
                all_cands.append(srch.sample_spec(rng, meta))
            seen_pilot = {comp.spec_hash(r.get("spec")) for r in pilot if r.get("shape") == sh and r.get("spec") is not None}
            uniq = []
            seen_h = set(seen_pilot)
            for sp in all_cands:
                h = comp.spec_hash(sp)
                if h in seen_h:
                    continue
                if not comp.validate_candidate_spec(sp, meta)["valid"]:
                    continue
                seen_h.add(h); uniq.append(sp)
            if len(uniq) < B:
                for _ in range(400):
                    sp = srch.sample_spec(rng, meta)
                    h = comp.spec_hash(sp)
                    if h not in seen_h and comp.validate_candidate_spec(sp, meta)["valid"]:
                        seen_h.add(h); uniq.append(sp)
                    if len(uniq) >= B:
                        break
            # rank by predicted utility (lower better) using MLP if trained, otherwise heuristic
            sf = _shape_feature(ctx.dataset, sh)
            scored = []
            for idx, sp in enumerate(uniq):
                cf = comp.candidate_feature_vector(sp)
                x = np.concatenate([sf, cf])[None, :]
                if fit_info["epochs"] > 0:
                    pred = model.predict(x)[0]
                    util = srch.predicted_utility(pred) + 1e-4 * idx
                else:
                    util = float(np.sum(cf)) + 1e-4 * idx
                scored.append((util, idx, sp))
            scored.sort(key=lambda t: (t[0], t[1]))
            top = [t[2] for t in scored[:B]]
            proposals[sh] = top
            model_info[sh] = {"training_rows": int(len(X)), "training_shapes_excluded": sh,
                              "fit_sec": round(fit_sec, 5), "mse": fit_info.get("mse"),
                              "epochs": fit_info.get("epochs"), "pool_size": len(uniq)}
        total_init = time.perf_counter() - t0
        return {
            "shapes": shapes, "shape_idx": 0, "proposal_idx": 0, "proposals": proposals,
            "selected": {}, "best": {}, "evals": 0, "evals_shape": 0,
            "budget_per_shape": B, "model_info": model_info,
            "notes": {"search_evaluations": 0, "training_seconds": round(total_init, 5),
                      "model": "tiny NumPy tanh MLP (12 hidden units, 110 epochs, offline training only; no neural code in candidates)",
                      "targets": ["log(field_max+1)", "log(zlib_bytes)", "feasible"],
                      "model_info": model_info},
        }

    def step(self, state, ctx):
        si = int(state["shape_idx"]); shapes = state["shapes"]
        if si >= len(shapes):
            return state, True
        sh = shapes[si]; B = int(state["budget_per_shape"])
        props = state["proposals"].get(sh, [])
        ei = int(state["evals_shape"])
        if ei >= B or ei >= len(props):
            if sh in state["best"]:
                state["selected"][sh] = state["best"][sh]["spec"]
            state["shape_idx"] = si + 1; state["evals_shape"] = 0; state["proposal_idx"] = 0
            return state, state["shape_idx"] >= len(shapes)
        spec = props[int(state["proposal_idx"])]
        state["proposal_idx"] = int(state["proposal_idx"]) + 1
        out = ctx.evaluate(sh, spec, {"strategy": self.name, "proposal_rank": int(state["proposal_idx"]) - 1})
        key = list(srch.selection_key(out))
        cur = state["best"].get(sh)
        if cur is None or tuple(key) < tuple(cur["key"]):
            state["best"][sh] = {"spec": spec, "key": key}
        state["evals"] = int(state["evals"]) + 1
        state["evals_shape"] = ei + 1
        state["notes"]["search_evaluations"] = int(state["evals"])
        if int(state["evals_shape"]) >= B or int(state["proposal_idx"]) >= len(props):
            if sh in state["best"]:
                state["selected"][sh] = state["best"][sh]["spec"]
            state["shape_idx"] = si + 1
            state["evals_shape"] = 0; state["proposal_idx"] = 0
        return state, state["shape_idx"] >= len(shapes)


class HybridCompositionStrategy(_BaseStrategy):
    name = "hybrid_algorithm_composition"
    version = "1.0"
    def init_state(self, ctx):
        shapes = _get_shapes(ctx)
        hyps = ctx.shared.get("hypotheses", [])
        specs = []
        seen = set()
        for h in hyps:
            sp = h.get("candidate_spec")
            if sp is None:
                continue
            hsh = comp.spec_hash(sp)
            if hsh not in seen:
                seen.add(hsh); specs.append(sp)
        return {"shapes": shapes, "shape_idx": 0, "spec_idx": 0, "hyps": hyps,
                "candidate_specs": specs, "selected": {}, "best": {}, "evals": 0,
                "budget_per_shape": _get_budget_per_shape(ctx),
                "notes": {"search_evaluations": 0,
                          "hypotheses_tested": len(specs),
                          "budget_note": "one fixed evaluation per curated hybrid hypothesis per shape (within shared per-shape search budget)"}}

    def step(self, state, ctx):
        si = int(state["shape_idx"]); shapes = state["shapes"]
        if si >= len(shapes):
            return state, True
        sh = shapes[si]; meta = _shape_meta(ctx.dataset, sh)
        B = int(state["budget_per_shape"])
        specs = [sp for sp in state["candidate_specs"] if comp.validate_candidate_spec(sp, meta)["valid"]]
        idx = int(state["spec_idx"])
        if idx >= len(specs) or idx >= B:
            if sh in state["best"]:
                state["selected"][sh] = state["best"][sh]["spec"]
            state["shape_idx"] = si + 1; state["spec_idx"] = 0
            return state, state["shape_idx"] >= len(shapes)
        spec = specs[idx]
        out = ctx.evaluate(sh, spec, {"strategy": self.name, "hypothesis_index": idx})
        key = list(srch.selection_key(out))
        cur = state["best"].get(sh)
        if cur is None or tuple(key) < tuple(cur["key"]):
            state["best"][sh] = {"spec": spec, "key": key}
        state["spec_idx"] = idx + 1
        state["evals"] = int(state["evals"]) + 1
        state["notes"]["search_evaluations"] = int(state["evals"])
        if int(state["spec_idx"]) >= len(specs) or int(state["spec_idx"]) >= B:
            if sh in state["best"]:
                state["selected"][sh] = state["best"][sh]["spec"]
            state["shape_idx"] = si + 1; state["spec_idx"] = 0
        return state, state["shape_idx"] >= len(shapes)


class FailureInformedStrategy(_BaseStrategy):
    name = "failure_informed_search"
    version = "1.1"
    def __init__(self, use_failure_policy: bool = True):
        self.use_failure_policy = bool(use_failure_policy)
        if not use_failure_policy:
            self.name = "failure_agnostic_search_ablation"
            self.version = "1.0"

    def init_state(self, ctx):
        shapes = _get_shapes(ctx)
        pilot_fail = {}
        for rec in ctx.shared.get("pilot_outcomes", []):
            if not rec.get("feasible", False) and rec.get("shape"):
                pilot_fail.setdefault(rec["shape"], set()).add(rec.get("spec_hash"))
        return {
            "shapes": shapes, "shape_idx": 0, "selected": {}, "best": {},
            "evals": 0, "evals_shape": 0, "seen": [], "rng_state": int(ctx.seed) & 0xFFFFFFFFFFFFFFFF,
            "budget_per_shape": _get_budget_per_shape(ctx),
            "last_failure": None, "last_spec": None, "last_labels": [],
            "pilot_failed_hashes": {k: sorted(v) for k, v in pilot_fail.items()},
            "failure_memory_counts": {}, "policy_adjustments": 0, "avoided_known_failed": 0,
            "resampled_duplicates": 0,
            "notes": {"search_evaluations": 0, "policy": ("failure-driven corrective mutation + known-failed avoidance" if self.use_failure_policy else "failure-agnostic random grammar sampling ablation")},
        }

    def step(self, state, ctx):
        si = int(state["shape_idx"]); shapes = state["shapes"]
        if si >= len(shapes):
            return state, True
        sh = shapes[si]; meta = _shape_meta(ctx.dataset, sh)
        B = int(state["budget_per_shape"]); e = int(state["evals_shape"])
        if e >= B:
            if sh in state["best"]:
                state["selected"][sh] = state["best"][sh]["spec"]
            state["shape_idx"] = si + 1; state["evals_shape"] = 0
            state["seen"] = []; state["last_failure"] = None; state["last_spec"] = None; state["last_labels"] = []
            return state, state["shape_idx"] >= len(shapes)
        rng = srch.RNG.from_state(state["rng_state"])
        seen = set(state["seen"])
        pilot_failed = set(state.get("pilot_failed_hashes", {}).get(sh, []))
        cand = None
        hint = state.get("last_failure") if self.use_failure_policy else None
        for _try in range(100):
            if self.use_failure_policy and hint and state.get("last_spec") is not None:
                c = srch.mutate_spec(rng, state["last_spec"], meta, strength=1, failure_hint=hint)
                state["policy_adjustments"] = int(state["policy_adjustments"]) + 1
            else:
                c = srch.sample_spec(rng, meta)
            h = comp.spec_hash(c)
            if h in seen:
                state["resampled_duplicates"] = int(state.get("resampled_duplicates", 0)) + 1
                continue
            if self.use_failure_policy and h in pilot_failed:
                state["avoided_known_failed"] = int(state.get("avoided_known_failed", 0)) + 1
                continue
            if comp.validate_candidate_spec(c, meta)["valid"]:
                cand = c; break
        if cand is None:
            cand = srch.sample_spec(rng, meta)
        out = ctx.evaluate(sh, cand, {"strategy": self.name, "hint": hint})
        h = comp.spec_hash(cand)
        state["seen"].append(h)
        key = list(srch.selection_key(out))
        cur = state["best"].get(sh)
        if cur is None or tuple(key) < tuple(cur["key"]):
            state["best"][sh] = {"spec": cand, "key": key}
        labels = list(out.get("failure_labels", []))
        prim = srch.primary_failure_label(labels) if labels else None
        state["last_spec"] = cand
        state["last_labels"] = labels
        state["last_failure"] = prim
        for lab in labels:
            state["failure_memory_counts"][lab] = int(state["failure_memory_counts"].get(lab, 0)) + 1
        state["evals_shape"] = e + 1
        state["evals"] = int(state["evals"]) + 1
        state["notes"]["search_evaluations"] = int(state["evals"])
        state["notes"]["failure_memory_counts"] = dict(sorted(state["failure_memory_counts"].items()))
        state["notes"]["policy_adjustments"] = int(state["policy_adjustments"])
        state["notes"]["avoided_known_failed"] = int(state.get("avoided_known_failed", 0))
        state["rng_state"] = rng.state_dict()
        if int(state["evals_shape"]) >= B:
            if sh in state["best"]:
                state["selected"][sh] = state["best"][sh]["spec"]
            state["shape_idx"] = si + 1; state["evals_shape"] = 0
            state["seen"] = []; state["last_failure"] = None; state["last_spec"] = None; state["last_labels"] = []
        return state, state["shape_idx"] >= len(shapes)


class ParetoSearchStrategy(_BaseStrategy):
    name = "multi_objective_pareto_search"
    version = "1.1"

    def init_state(self, ctx):
        shapes = _get_shapes(ctx)
        return {
            "shapes": shapes, "shape_idx": 0, "pop": [], "pop_objs": [], "seen": [],
            "evals_shape": 0, "selected": {}, "selected_balanced": {},
            "rng_state": int(ctx.seed) & 0xFFFFFFFFFFFFFFFF,
            "budget_per_shape": _get_budget_per_shape(ctx),
            "pop_size": int(min(int(ctx.monitor.budget.max_population),
                                max(2, int(ctx.experiment_spec.get("benchmark_parameters", {}).get("population_size", 4))))),
            "evals": 0, "notes": {"search_evaluations": 0, "objectives": srch.OBJECTIVE_NAMES,
                                  "algorithm": "steady-state NSGA-II non-dominated sorting + crowding replacement"},
        }

    def step(self, state, ctx):
        si = int(state["shape_idx"]); shapes = state["shapes"]
        if si >= len(shapes):
            return state, True
        sh = shapes[si]; meta = _shape_meta(ctx.dataset, sh)
        B = int(state["budget_per_shape"]); e = int(state["evals_shape"]); pop_size = int(state["pop_size"])
        rng = srch.RNG.from_state(state["rng_state"])
        if e >= B:
            # select best quality candidate and balanced compromise from all evaluated for this shape
            evals = [h for h in ctx.history if h.get("shape") == sh]
            if evals:
                best_q = min(evals, key=lambda h: srch.selection_key({"metrics": h.get("metrics"), "feasible": h.get("feasible")}))
                state["selected"][sh] = best_q.get("spec")
            state["shape_idx"] = si + 1; state["evals_shape"] = 0; state["pop"] = []; state["pop_objs"] = []; state["seen"] = []
            state["rng_state"] = rng.state_dict()
            return state, state["shape_idx"] >= len(shapes)
        seen = set(state["seen"])
        cand = None
        for _try in range(100):
            if len(state["pop"]) < min(pop_size, B):
                c = srch.sample_spec(rng, meta)
            elif len(state["pop"]) >= 2 and rng.random() < 0.3:
                idxs = rng.sample_unique(list(range(len(state["pop"]))), 2)
                c = srch.crossover_specs(rng, state["pop"][idxs[0]], state["pop"][idxs[1]], meta)
            else:
                parent = rng.choice(state["pop"])
                c = srch.mutate_spec(rng, parent, meta, strength=1)
            h = comp.spec_hash(c)
            if h not in seen:
                cand = c; break
        if cand is None:
            cand = srch.sample_spec(rng, meta)
        out = ctx.evaluate(sh, cand, {"strategy": self.name, "eval_in_shape": e})
        h = comp.spec_hash(cand); state["seen"].append(h)
        vec = srch.objective_vector(out, part="val")
        state["pop"].append(cand); state["pop_objs"].append(vec.tolist())
        if len(state["pop"]) > pop_size:
            recs = [{"spec": s, "outcome": {"metrics": {"val": {
                "ok": True, "field_max": o[0], "sign_error": o[1],
                "thin_feature_recall": 1.0 - o[2], "topology_exact": o[3] <= 0.5,
                "occupancy_iou": 1.0 if o[3] <= 0.5 else 0.0},
                "size": {"asset_bytes_zlib": o[4]}, "module": {"reachable_nodes": o[5]}},
                "feasible": True}} for s, o in zip(state["pop"], state["pop_objs"])]
            keep = srch.nsga2_select_indices(recs, pop_size, part="val")
            state["pop"] = [state["pop"][i] for i in keep]
            state["pop_objs"] = [state["pop_objs"][i] for i in keep]
        state["evals_shape"] = e + 1
        state["evals"] = int(state["evals"]) + 1
        state["notes"]["search_evaluations"] = int(state["evals"])
        state["rng_state"] = rng.state_dict()
        if int(state["evals_shape"]) >= B:
            evals = [h for h in ctx.history if h.get("shape") == sh]
            if evals:
                # selection uses validation objectives; metrics key supports full/compact
                def skey(h):
                    return srch.selection_key({"metrics": h.get("metrics"), "feasible": h.get("feasible")})
                best_q = min(evals, key=skey)
                state["selected"][sh] = best_q.get("spec")
            state["shape_idx"] = si + 1; state["evals_shape"] = 0; state["pop"] = []; state["pop_objs"] = []; state["seen"] = []
        return state, state["shape_idx"] >= len(shapes)

    def finalize(self, state, ctx):
        res = super().finalize(state, ctx)
        # compute per-shape Pareto fronts from all strategy history outcomes
        fronts = {}
        for sh in state["shapes"]:
            records = []
            seen = set()
            for h in ctx.history:
                if h.get("shape") != sh:
                    continue
                sp = h.get("spec")
                if sp is None:
                    continue
                hsh = comp.spec_hash(sp)
                if hsh in seen:
                    continue
                seen.add(hsh)
                out = _outcome_for(ctx, sh, hsh)
                if out is not None:
                    records.append({"shape": sh, "spec": sp, "spec_hash": hsh, "outcome": out})
            front = srch.pareto_front(records, part="val")
            fronts[sh] = front
        res["pareto_fronts"] = fronts
        res["pareto_front_sizes"] = {sh: len(f) for sh, f in fronts.items()}
        res["objective_names"] = list(srch.OBJECTIVE_NAMES)
        return res


class CombinedAutonomousPipelineStrategy(_BaseStrategy):
    name = "combined_autonomous_research_pipeline"
    version = "1.2"

    def init_state(self, ctx):
        shapes = _get_shapes(ctx)
        hyps = copy.deepcopy(ctx.shared.get("hypotheses", []))
        hyp_specs = []
        for h in hyps:
            if h.get("candidate_spec") is not None:
                hyp_specs.append((h["id"], h["candidate_spec"]))
        return {
            "shapes": shapes, "shape_idx": 0, "selected": {}, "best": {},
            "evals": 0, "evals_shape": 0, "seen_by_shape": {}, "rng_state": int(ctx.seed) & 0xFFFFFFFFFFFFFFFF,
            "budget_per_shape": _get_budget_per_shape(ctx),
            "hypotheses": hyps, "hypothesis_specs": hyp_specs,
            "hypothesis_links": [], "last_spec": None, "last_failure": None,
            "failure_counts": {}, "policy_adjustments": 0, "model_refits": 0,
            "pareto_evaluated": {}, "stop_reason": "running",
            "notes": {"search_evaluations": 0,
                      "loop": "inspect catalogue/weakness -> hypotheses -> failure-informed/grammar/evolution proposals -> ridge utility+novelty prioritization -> multi-objective evaluation -> archive/update -> next experiment proposals",
                      "model": "online standardized ridge surrogate over shape+candidate features"},
        }

    def _build_training_data(self, ctx):
        rows = []
        for rec in ctx.shared.get("pilot_outcomes", []):
            spec = rec.get("spec"); sh = rec.get("shape")
            if spec is None or sh not in ctx.dataset["metadata"]:
                continue
            m = rec.get("metrics") or {}
            X = np.concatenate([_shape_feature(ctx.dataset, sh), comp.candidate_feature_vector(spec)])
            if rec.get("ok") and m.get("val"):
                v = m["val"]; size = m.get("size", {})
                Y = [math.log1p(max(float(v.get("field_max", 1.0)), 1e-5)),
                     math.log(max(float(size.get("asset_bytes_zlib", 1e7)), 1.0)),
                     1.0 if rec.get("feasible", False) else 0.0]
            else:
                Y = [math.log1p(1.0), math.log(1e7), 0.0]
            rows.append((X, np.asarray(Y, dtype=np.float64)))
        # include outcomes from this experiment's own history
        for h in ctx.history:
            spec = h.get("spec"); sh = h.get("shape")
            if spec is None or sh not in ctx.dataset["metadata"]:
                continue
            m = h.get("metrics") or {}
            X = np.concatenate([_shape_feature(ctx.dataset, sh), comp.candidate_feature_vector(spec)])
            val = m.get("val") or {}
            size = m.get("size") or {}
            if h.get("ok") and val.get("ok", True):
                Y = [math.log1p(max(float(val.get("field_max", 1.0)), 1e-5)),
                     math.log(max(float(size.get("asset_bytes_zlib", 1e7)), 1.0)),
                     1.0 if h.get("feasible", False) else 0.0]
            else:
                Y = [math.log1p(1.0), math.log(1e7), 0.0]
            rows.append((X, np.asarray(Y, dtype=np.float64)))
        return rows

    def _acquisition(self, ctx, state, sh, meta):
        rng = srch.RNG.from_state(state["rng_state"])
        seed_state = rng.state_dict()
        rows = self._build_training_data(ctx)
        model = None
        if len(rows) >= 8:
            X = np.stack([r[0] for r in rows]); Y = np.stack([r[1] for r in rows])
            model = srch.fit_ridge(X, Y, lam=1.0)
            state["model_refits"] = int(state.get("model_refits", 0)) + 1
        sf = _shape_feature(ctx.dataset, sh)
        seen = set(state["seen_by_shape"].get(sh, []))
        # Candidate pool: catalogue manual prior + grammar + hypotheses + failure-corrected mutations + random.
        # Shared pilot outcomes inform the surrogate model; the prior candidate is still evaluated
        # and charged against this experiment's logical budget (cache hits preserve physical cost).
        pool: List[Dict[str, Any]] = []
        manual_sp = srch.manual_spec_for_shape(meta)
        manual_hash = comp.spec_hash(manual_sp)
        pool.append(manual_sp)
        # grammar subset deterministic (avoid huge per-step pool; take every k-th up to 90)
        gc = srch.grammar_candidates(meta, 240)
        step = max(1, len(gc) // 90)
        pool.extend(gc[::step][:90])
        for hid, hspec in state.get("hypothesis_specs", []):
            if comp.validate_candidate_spec(hspec, meta)["valid"]:
                pool.append(hspec)
        if state.get("last_spec") is not None and state.get("last_failure"):
            for _ in range(6):
                pool.append(srch.mutate_spec(rng, state["last_spec"], meta, strength=1,
                                             failure_hint=state.get("last_failure")))
        for _ in range(25):
            pool.append(srch.sample_spec(rng, meta))
        # novelty reference features: previously seen specs on any shape
        seen_feats = []
        for h in ctx.history[-80:]:
            if h.get("spec") is not None:
                seen_feats.append(comp.candidate_feature_vector(h["spec"]))
        if seen_feats:
            seen_feats = np.stack(seen_feats)
        # dedup valid unseen specs
        uniq: List[Tuple[Dict[str, Any], np.ndarray, Optional[str]]] = []
        h_to_hyp = {comp.spec_hash(sp): hid for hid, sp in state.get("hypothesis_specs", [])}
        h_to_hyp.setdefault(manual_hash, "catalogue_manual_baseline")
        added = set()
        for sp in pool:
            h = comp.spec_hash(sp)
            if h in seen or h in added:
                continue
            if not comp.validate_candidate_spec(sp, meta)["valid"]:
                continue
            added.add(h)
            uniq.append((sp, comp.candidate_feature_vector(sp), h_to_hyp.get(h)))
        scored = []
        for idx, (sp, cf, hid) in enumerate(uniq):
            if model is not None:
                pred = srch.predict_ridge(model, np.concatenate([sf, cf])[None, :])[0]
                util = srch.predicted_utility(pred)
            else:
                util = float(np.sum(cf))
            novelty = 0.0
            if seen_feats is not None and len(seen_feats):
                dist = np.min(np.linalg.norm(seen_feats - cf[None, :], axis=1))
                novelty = float(min(dist, 10.0))
            hyp_bonus = -0.08 if hid is not None else 0.0
            if h_to_hyp and comp.spec_hash(sp) == manual_hash:
                hyp_bonus = min(hyp_bonus, -0.50)
            score = util - 0.03 * novelty + hyp_bonus + 1e-5 * idx
            scored.append((score, idx, sp, hid))
        if not scored:
            rng.state = seed_state
            return None, None, rng
        scored.sort(key=lambda t: (t[0], t[1]))
        rng.state = seed_state
        return scored[0][2], scored[0][3], rng

    def step(self, state, ctx):
        si = int(state["shape_idx"]); shapes = state["shapes"]
        if si >= len(shapes):
            state["stop_reason"] = state.get("stop_reason") or "all_shapes_completed"
            return state, True
        sh = shapes[si]; meta = _shape_meta(ctx.dataset, sh)
        B = int(state["budget_per_shape"]); e = int(state["evals_shape"])
        if e >= B:
            if sh in state["best"]:
                state["selected"][sh] = state["best"][sh]["spec"]
            state["shape_idx"] = si + 1; state["evals_shape"] = 0
            state["last_spec"] = None; state["last_failure"] = None
            if state["shape_idx"] >= len(shapes):
                state["stop_reason"] = "per_shape_search_budget_reached"
            return state, state["shape_idx"] >= len(shapes)
        cand, hid, rng = self._acquisition(ctx, state, sh, meta)
        if cand is None:
            state["stop_reason"] = "no_useful_candidate_remains"
            return state, True
        out = ctx.evaluate(sh, cand, {"strategy": self.name, "hypothesis_id": hid})
        h = comp.spec_hash(cand)
        state["seen_by_shape"].setdefault(sh, []).append(h)
        state["last_spec"] = cand
        labels = list(out.get("failure_labels", []))
        prim = srch.primary_failure_label(labels) if labels else None
        state["last_failure"] = prim
        if prim:
            state["failure_counts"][prim] = int(state["failure_counts"].get(prim, 0)) + 1
            state["policy_adjustments"] = int(state.get("policy_adjustments", 0)) + 1
        if hid is not None:
            state["hypothesis_links"].append({"shape": sh, "spec_hash": h, "hypothesis_id": hid})
        key = list(srch.selection_key(out))
        cur = state["best"].get(sh)
        if cur is None or tuple(key) < tuple(cur["key"]):
            state["best"][sh] = {"spec": cand, "key": key}
        state["evals_shape"] = e + 1
        state["evals"] = int(state["evals"]) + 1
        state["rng_state"] = rng.state_dict()
        state["notes"]["search_evaluations"] = int(state["evals"])
        state["notes"]["model_refits"] = int(state.get("model_refits", 0))
        state["notes"]["policy_adjustments"] = int(state.get("policy_adjustments", 0))
        if int(state["evals_shape"]) >= B:
            if sh in state["best"]:
                state["selected"][sh] = state["best"][sh]["spec"]
            state["shape_idx"] = si + 1; state["evals_shape"] = 0
            state["last_spec"] = None; state["last_failure"] = None
            if state["shape_idx"] >= len(shapes):
                state["stop_reason"] = "per_shape_search_budget_reached"
        return state, state["shape_idx"] >= len(shapes)

    def finalize(self, state, ctx):
        res = super().finalize(state, ctx)
        # Pareto front from all unique outcomes evaluated by this pipeline
        fronts = {}
        records = {}
        for h in ctx.history:
            sh = h.get("shape"); sp = h.get("spec")
            if sh is None or sp is None:
                continue
            hsh = comp.spec_hash(sp)
            if (sh, hsh) in records:
                continue
            out = _outcome_for(ctx, sh, hsh)
            if out is not None:
                records[(sh, hsh)] = {"shape": sh, "spec": sp, "spec_hash": hsh, "outcome": out}
        for sh in state["shapes"]:
            recs = [r for (ssh, _), r in records.items() if ssh == sh]
            fronts[sh] = srch.pareto_front(recs, part="val")
        # next experiment proposals
        next_exps = []
        unverified = [h for h in state.get("hypotheses", []) if h.get("status", "unverified") in ("unverified", "inconclusive")]
        for h in unverified[:5]:
            next_exps.append({"hypothesis_id": h.get("id"), "reason": "unverified hypothesis remains",
                              "falsification": h.get("falsification_experiment")})
        for sh in state["shapes"]:
            sel = res["summary"]["per_shape"].get(sh, {})
            fails = sel.get("failure_labels") or []
            if fails:
                next_exps.append({"shape": sh, "failure_labels": fails,
                                  "reason": "selected candidate still exhibits failures; refine representation or search budget",
                                  "suggested_direction": ("increase lattice/residual budget or switch base" if any(f in fails for f in ("excessive_geometric_error", "incorrect_sign")) else "topology-preserving local refinement/verification")})
        res["pareto_fronts"] = fronts
        res["pareto_front_sizes"] = {sh: len(f) for sh, f in fronts.items()}
        res["next_experiments"] = next_exps[:12]
        res["stop_reason"] = state.get("stop_reason", "completed")
        res["hypothesis_links"] = state.get("hypothesis_links", [])
        res["failure_counts"] = dict(sorted(state.get("failure_counts", {}).items()))
        return res


class CrossGeometryTransferStrategy(_BaseStrategy):
    name = "cross_geometry_transfer"
    version = "1.2"

    def init_state(self, ctx):
        shapes = _get_shapes(ctx)  # heldout shapes for this experiment
        pilot = ctx.shared.get("pilot_outcomes", [])
        train_shapes = list(ctx.shared.get("train_shapes", list(ctx.dataset["train_shapes"])))
        # unique candidate portfolio from pilot on training shapes
        portfolio: List[Dict[str, Any]] = []
        seen_spec = set()
        for rec in pilot:
            sp = rec.get("spec")
            if sp is None:
                continue
            h = comp.spec_hash(sp)
            if h not in seen_spec:
                seen_spec.add(h); portfolio.append(sp)
        train_records = [r for r in pilot if r.get("shape") in train_shapes]
        # fit ridge transfer model on all training-shape pilot outcomes
        Xs, Ys = [], []
        for r in train_records:
            sp = r.get("spec"); sh = r.get("shape")
            if sp is None or sh is None:
                continue
            m = r.get("metrics") or {}
            X = np.concatenate([_shape_feature(ctx.dataset, sh), comp.candidate_feature_vector(sp)])
            val = m.get("val") or {}
            size = m.get("size") or {}
            if r.get("ok") and val:
                Y = [math.log1p(max(float(val.get("field_max", 1.0)), 1e-5)),
                     math.log(max(float(size.get("asset_bytes_zlib", 1e7)), 1.0)),
                     1.0 if r.get("feasible", False) else 0.0]
            else:
                Y = [math.log1p(1.0), math.log(1e7), 0.0]
            Xs.append(X); Ys.append(Y)
        model = srch.fit_ridge(np.stack(Xs), np.stack(Ys), lam=1.5) if len(Xs) >= 8 else None

        def valid_for(sp, sh):
            return comp.validate_candidate_spec(sp, _shape_meta(ctx.dataset, sh))["valid"]

        def rkey(r):
            return srch.selection_key({"metrics": r.get("metrics") or {}, "feasible": r.get("feasible", False)})

        train_feats = np.stack([_shape_feature(ctx.dataset, s) for s in train_shapes])
        mu = train_feats.mean(axis=0); sd = train_feats.std(axis=0); sd[sd < 1e-9] = 1.0
        train_recs_by_shape = {}
        best_compatible_by_shape = {}
        for ts in train_shapes:
            recs = [r for r in train_records if r.get("shape") == ts and r.get("spec") is not None]
            train_recs_by_shape[ts] = recs
            best = None
            for r in sorted(recs, key=rkey):
                if valid_for(r["spec"], ts):
                    best = r["spec"]; break
            best_compatible_by_shape[ts] = best

        recommendations = {}
        nearest_recs = {}
        for sh in shapes:
            manual_sp = srch.manual_spec_for_shape(_shape_meta(ctx.dataset, sh))
            valid_pool = [sp for sp in portfolio if valid_for(sp, sh)]
            rec = None
            if model is not None and valid_pool:
                scored = []
                sf = _shape_feature(ctx.dataset, sh)
                for idx, sp in enumerate(valid_pool):
                    pred = srch.predict_ridge(model, np.concatenate([sf, comp.candidate_feature_vector(sp)])[None, :])[0]
                    scored.append((srch.predicted_utility(pred), idx, sp))
                scored.sort(key=lambda t: (t[0], t[1]))
                rec = scored[0][2]
            recommendations[sh] = rec or manual_sp
            sf = _shape_feature(ctx.dataset, sh)
            if len(train_shapes):
                dists = [float(np.linalg.norm((sf - train_feats[i]) / sd)) for i in range(len(train_shapes))]
                ni = int(np.argmin(dists))
                nts = train_shapes[ni]
                near = None
                for r in sorted(train_recs_by_shape.get(nts, []), key=rkey):
                    if valid_for(r["spec"], sh):
                        near = r["spec"]; break
                nearest_recs[sh] = near or manual_sp
            else:
                nearest_recs[sh] = manual_sp

        # LOO cross-validation inside training shapes for model diagnostics
        loo = []
        if len(train_shapes) >= 3:
            for ts in train_shapes:
                Xtr, Ytr = [], []
                for r in train_records:
                    if r.get("shape") == ts:
                        continue
                    sp = r.get("spec"); sh = r.get("shape")
                    if sp is None or sh is None:
                        continue
                    m = r.get("metrics") or {}
                    X = np.concatenate([_shape_feature(ctx.dataset, sh), comp.candidate_feature_vector(sp)])
                    val = m.get("val") or {}; size = m.get("size") or {}
                    if r.get("ok") and val:
                        Y = [math.log1p(max(float(val.get("field_max", 1.0)), 1e-5)),
                             math.log(max(float(size.get("asset_bytes_zlib", 1e7)), 1.0)),
                             1.0 if r.get("feasible", False) else 0.0]
                    else:
                        Y = [math.log1p(1.0), math.log(1e7), 0.0]
                    Xtr.append(X); Ytr.append(Y)
                if len(Xtr) < 8:
                    continue
                m2 = srch.fit_ridge(np.stack(Xtr), np.stack(Ytr), lam=1.5)
                recs = [r for r in train_recs_by_shape.get(ts, []) if valid_for(r["spec"], ts)]
                if not recs:
                    continue
                sf = _shape_feature(ctx.dataset, ts)
                scored = []
                for idx, r in enumerate(recs):
                    pred = srch.predict_ridge(m2, np.concatenate([sf, comp.candidate_feature_vector(r["spec"])])[None, :])[0]
                    scored.append((srch.predicted_utility(pred), idx, r))
                scored.sort(key=lambda t: (t[0], t[1]))
                chosen = scored[0][2]
                oracle_best = min(recs, key=rkey)
                loo.append({
                    "shape": ts, "chosen_spec_hash": comp.spec_hash(chosen["spec"]),
                    "chosen_test_field_max": (chosen.get("metrics") or {}).get("test", {}).get("field_max"),
                    "oracle_spec_hash": comp.spec_hash(oracle_best["spec"]),
                    "oracle_test_field_max": (oracle_best.get("metrics") or {}).get("test", {}).get("field_max"),
                    "top1_matches_oracle": comp.spec_hash(chosen["spec"]) == comp.spec_hash(oracle_best["spec"]),
                    "oracle_key": list(rkey(oracle_best)), "chosen_key": list(rkey(chosen)),
                })
        # evaluation tasks: full compatible portfolio + manual baseline + transfer/nearest recommendations
        tasks = []
        for sh in shapes:
            manual_sp = srch.manual_spec_for_shape(_shape_meta(ctx.dataset, sh))
            for sp in portfolio:
                if valid_for(sp, sh):
                    tasks.append({"kind": "oracle_pool", "shape": sh, "spec": sp})
            for kind, sp in (("manual_baseline", manual_sp),
                             ("transfer_recommendation", recommendations[sh]),
                             ("nearest_shape_baseline", nearest_recs[sh])):
                tasks.append({"kind": kind, "shape": sh, "spec": sp})
        return {
            "shapes": shapes, "portfolio": portfolio, "recommendations": recommendations,
            "nearest_recommendations": nearest_recs, "tasks": tasks, "task_idx": 0,
            "selected": recommendations, "selected_nearest": nearest_recs, "evals": 0,
            "loo": loo, "model_rows": int(len(Xs)), "model_fitted": bool(model is not None),
            "notes": {"search_evaluations": 0,
                      "training_shapes": train_shapes, "heldout_shapes": shapes,
                      "portfolio_size": len(portfolio),
                      "method": "standardized ridge transfer model over shape+candidate features; compatible nearest-shape baseline; validation-ranked compatible portfolio oracle analysis",
                      "compatibility_rule": "candidate operations are validated against each held-out shape (e.g. analytic_csg excluded for non-analytic held-out geometry) before recommendation or oracle scoring",
                      "analysis_note": "All portfolio evaluations on held-out shapes are reported as oracle/reference analysis separately from transfer recommendation cost (1 validation per held-out shape)."},
        }

    def step(self, state, ctx):
        tasks = state["tasks"]; ti = int(state["task_idx"])
        if ti >= len(tasks):
            return state, True
        t = tasks[ti]
        out = ctx.evaluate(t["shape"], t["spec"], {"strategy": self.name, "task_kind": t["kind"]})
        state["task_idx"] = ti + 1
        state["evals"] = int(state["evals"]) + 1
        if t["kind"] == "transfer_recommendation":
            state["notes"]["search_evaluations"] = int(state["notes"].get("search_evaluations", 0)) + 1
        return state, state["task_idx"] >= len(tasks)

    def finalize(self, state, ctx):
        shapes = state["shapes"]
        portfolio = state["portfolio"]
        per_shape = {}
        for sh in shapes:
            meta = _shape_meta(ctx.dataset, sh)
            recs = []
            for sp in portfolio:
                if not comp.validate_candidate_spec(sp, meta)["valid"]:
                    continue
                h = comp.spec_hash(sp)
                out = _outcome_for(ctx, sh, h)
                if out is not None:
                    recs.append({"spec": sp, "spec_hash": h, "outcome": out})
            manual_sp = srch.manual_spec_for_shape(meta)
            manual_out = _outcome_for(ctx, sh, comp.spec_hash(manual_sp))
            rec_sp = state["recommendations"][sh]; rec_out = _outcome_for(ctx, sh, comp.spec_hash(rec_sp))
            near_sp = state["nearest_recommendations"][sh]; near_out = _outcome_for(ctx, sh, comp.spec_hash(near_sp))
            oracle_best = min(recs, key=lambda r: srch.selection_key(r["outcome"], part="val")) if recs else None

            def detail(out):
                if out is None:
                    return None
                c = _compact_from_outcome(out) or {}
                return {"test": c.get("test"), "val": c.get("val"),
                        "asset_bytes_zlib": (c.get("size") or {}).get("asset_bytes_zlib"),
                        "feasible": bool(out.get("feasible", False)),
                        "failure_labels": list(out.get("failure_labels", []))}
            td = detail(rec_out) or {}; nd = detail(near_out) or {}; md = detail(manual_out) or {}
            od = detail(oracle_best["outcome"]) if oracle_best else {}
            per_shape[sh] = {
                "transfer_spec": rec_sp, "transfer_spec_hash": comp.spec_hash(rec_sp),
                "transfer_test": td.get("test"), "transfer_val": td.get("val"),
                "transfer_feasible": td.get("feasible"), "transfer_failure_labels": td.get("failure_labels", []),
                "nearest_spec": near_sp, "nearest_spec_hash": comp.spec_hash(near_sp),
                "nearest_test": nd.get("test"), "nearest_feasible": nd.get("feasible"),
                "nearest_failure_labels": nd.get("failure_labels", []),
                "manual_spec_hash": comp.spec_hash(manual_sp),
                "manual_test": md.get("test"), "manual_feasible": md.get("feasible"),
                "manual_failure_labels": md.get("failure_labels", []),
                "oracle_portfolio_spec_hash": oracle_best["spec_hash"] if oracle_best else None,
                "oracle_portfolio_test": od.get("test"), "oracle_portfolio_feasible": od.get("feasible"),
                "portfolio_size": len(recs),
                "nearest_train_shape": None,
                "transfer_asset_bytes_zlib": td.get("asset_bytes_zlib"),
                "nearest_asset_bytes_zlib": nd.get("asset_bytes_zlib"),
                "manual_asset_bytes_zlib": md.get("asset_bytes_zlib"),
                "oracle_asset_bytes_zlib": od.get("asset_bytes_zlib"),
            }

        def mean_metric(key, field):
            arr = []
            for sh in shapes:
                v = per_shape[sh].get(key)
                x = v.get(field) if isinstance(v, dict) else None
                if isinstance(x, (int, float)) and math.isfinite(float(x)):
                    arr.append(float(x))
            return float(np.mean(arr)) if arr else None

        def mean_flat(key):
            arr = []
            for sh in shapes:
                x = per_shape[sh].get(key)
                if isinstance(x, (int, float)) and math.isfinite(float(x)):
                    arr.append(float(x))
            return float(np.mean(arr)) if arr else None

        def frac_true(key):
            vals = [bool(per_shape[sh].get(key)) for sh in shapes]
            return float(np.mean(vals)) if vals else None

        tr_mean = mean_metric("transfer_test", "field_max")
        or_mean = mean_metric("oracle_portfolio_test", "field_max")
        summary = {
            "heldout_shapes": shapes,
            "transfer_mean_test_field_max": tr_mean,
            "nearest_mean_test_field_max": mean_metric("nearest_test", "field_max"),
            "manual_mean_test_field_max": mean_metric("manual_test", "field_max"),
            "oracle_mean_test_field_max": or_mean,
            "transfer_mean_test_bytes": mean_flat("transfer_asset_bytes_zlib"),
            "nearest_mean_test_bytes": mean_flat("nearest_asset_bytes_zlib"),
            "manual_mean_test_bytes": mean_flat("manual_asset_bytes_zlib"),
            "oracle_mean_test_bytes": mean_flat("oracle_asset_bytes_zlib"),
            "transfer_feasible_fraction": frac_true("transfer_feasible"),
            "nearest_feasible_fraction": frac_true("nearest_feasible"),
            "manual_feasible_fraction": frac_true("manual_feasible"),
            "oracle_feasible_fraction": frac_true("oracle_portfolio_feasible"),
            "transfer_oracle_gap_field_max": (tr_mean - or_mean) if (tr_mean is not None and or_mean is not None) else None,
            "loo": state.get("loo", []),
            "loo_top1_matches_oracle": int(sum(1 for r in state.get("loo", []) if r.get("top1_matches_oracle"))),
            "loo_shapes": len(state.get("loo", [])),
            "model_rows": state.get("model_rows"),
            "model_fitted": state.get("model_fitted"),
        }
        return {"valid": True, "selected": state["recommendations"],
                "selected_nearest": state["nearest_recommendations"],
                "summary": summary, "per_shape": per_shape,
                "strategy_notes": state["notes"], "stop_reason": "completed"}
