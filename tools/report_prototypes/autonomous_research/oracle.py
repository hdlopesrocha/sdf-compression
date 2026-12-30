#!/usr/bin/env python3
"""Evaluation oracle, cache, budget accounting and compact raw measurement
records for the Prompt 11 experiment engine.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

import components as comp
import experiment_engine as ee


def compact_outcome(out: Dict[str, Any]) -> Dict[str, Any]:
    """Raw objective measurements retained per evaluation (no score collapse)."""
    base = {
        "shape": out.get("shape"), "spec_hash": out.get("spec_hash"),
        "ok": bool(out.get("ok", False)), "feasible": bool(out.get("feasible", False)),
        "failure_labels": list(out.get("failure_labels", [])),
        "errors": list(out.get("errors", [])),
        "total_sec": round(float(out.get("total_sec", 0.0)), 6),
        "compute_sec": round(float(out.get("compute_sec", 0.0)), 6),
    }
    m = out.get("metrics")
    if not m:
        return base
    base["declared"] = {k: m.get("declared", {}).get(k) for k in
                        ("semantics", "distance", "zero_set", "error_bound", "error_class",
                         "lipschitz", "precision", "lods", "gradient")}
    base["bound_satisfied_test"] = m.get("bound_satisfied_test")
    base["bound_ratio"] = m.get("bound_ratio")
    base["size"] = m.get("size", {})
    base["cpu"] = {
        "build_sec": round(float(m.get("cpu", {}).get("build_sec", 0.0)), 6),
        "serialization_sec": round(float(m.get("cpu", {}).get("serialization_sec", 0.0)), 6),
        "eval_us_per_point": m.get("cpu", {}).get("eval_us_per_point"),
        "eval_timing_cv": m.get("cpu", {}).get("eval_timing_cv"),
    }
    base["module"] = {
        "nodes": m.get("module", {}).get("nodes"),
        "reachable_nodes": m.get("module", {}).get("reachable_nodes"),
        "estimated_registers_ir": m.get("module", {}).get("estimated_registers_ir"),
        "estimated_gpu_eval_ns_per_point": m.get("module", {}).get("estimated_gpu_eval_ns_per_point"),
        "estimated_gpu_march_ms_160x120": m.get("module", {}).get("estimated_gpu_march_ms_160x120"),
    }
    base["lod"] = m.get("lod", {})
    for part in ("train", "val", "test"):
        p = m.get(part, {})
        keys = ["ok", "field_max", "field_mean", "field_rmse", "surface_max", "surface_rms",
                "sign_error", "sign_error_all", "normal_mean_deg", "normal_p95_deg", "normal_max_deg",
                "gradient_max_norm", "occupancy_iou", "thin_feature_recall", "components_pred",
                "components_ref", "cavities_pred", "cavities_ref", "topology_exact"]
        base[part] = {k: p.get(k) for k in keys if k in p}
        if p.get("error"):
            base[part]["error"] = p["error"]
    return base


class EvaluationOracle:
    """Caches actual candidate evaluations and enforces dataset/size budgets."""
    def __init__(self, dataset: Dict[str, Any], defs: Dict[str, Dict[str, Any]],
                 guard: ee.PathGuard, budget: Optional[ee.ResourceBudget] = None):
        self.dataset = dataset
        self.defs = defs
        self.guard = guard
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.gpu_cache: Dict[str, Dict[str, Any]] = {}
        self.physical_evaluations = 0
        self.physical_build_sec = 0.0
        self.gpu_validations = 0
        if budget is not None:
            max_pts = max(len(s[part]["P"]) + len(s[part]["surface_P"])
                          for s in dataset["shapes"].values() for part in ("train", "val", "test"))
            if max_pts > budget.max_dataset_points:
                raise ee.ResourceBudgetExceeded(
                    f"shape split has {max_pts} points > max_dataset_points={budget.max_dataset_points}",
                    "dataset_points")

    def key(self, shape: str, spec_hash: str) -> str:
        return f"{shape}:{spec_hash}"

    def get_cached(self, shape: str, spec_hash: str) -> Optional[Dict[str, Any]]:
        return self.cache.get(self.key(shape, spec_hash))

    def evaluate(self, shape: str, spec: Dict[str, Any], budget: Optional[ee.ResourceMonitor] = None,
                 monitor: Optional[ee.ResourceMonitor] = None) -> Dict[str, Any]:
        mon = monitor or budget
        if mon is not None:
            mon.check(upcoming_eval=True)
        if shape not in self.dataset["shapes"]:
            return {"ok": False, "feasible": False, "shape": shape,
                    "spec_hash": comp.spec_hash(spec) if isinstance(spec, dict) else None,
                    "failure_labels": ["malformed_candidate"], "errors": [f"unknown shape {shape}"],
                    "metrics": None, "total_sec": 0.0, "compute_sec": 0.0, "cache_hit": False}
        try:
            sh = comp.spec_hash(spec)
        except Exception:
            sh = "invalid"
        k = self.key(shape, sh)
        if k in self.cache:
            out = copy.deepcopy(self.cache[k])
            out["cache_hit"] = True
            # preserve raw charged compute cost for fair resource accounting across strategies
            if mon is not None:
                mon.record_eval(float(out.get("compute_sec", 0.0)), unique_physical=False,
                                serialized_bytes=int(out.get("metrics", {}).get("size", {}).get("serialized_bytes_raw", 0))
                                if out.get("metrics") else 0)
            return out
        # actual isolated evaluation
        split = self.dataset["shapes"][shape]
        fn = self.defs[shape]["fn"]
        try:
            out = comp.evaluate_candidate(shape, split, fn, spec)
        except Exception as exc:
            out = {"ok": False, "feasible": False, "shape": shape, "spec_hash": sh,
                   "failure_labels": ["numerical_instability"], "errors": [f"{type(exc).__name__}: {exc}"],
                   "metrics": None, "total_sec": 0.0, "compute_sec": 0.0}
        out["shape"] = shape
        out.setdefault("spec_hash", sh)
        out["cache_hit"] = False
        out.setdefault("compute_sec", out.get("total_sec", 0.0))
        if mon is not None:
            max_ser = mon.budget.max_serialized_bytes
            sb = int(out.get("metrics", {}).get("size", {}).get("serialized_bytes_raw", 0)) if out.get("metrics") else 0
            if out.get("ok") and sb > max_ser:
                out["ok"] = False
                out["feasible"] = False
                out["failure_labels"] = sorted(set(out.get("failure_labels", []) + ["serialized_limit_exceeded"]))
                out["errors"] = list(out.get("errors", [])) + [f"serialized bytes {sb} > limit {max_ser}"]
            mon.check()  # memory/time check before accepting
            mon.record_eval(float(out.get("compute_sec", 0.0)), unique_physical=True, serialized_bytes=sb)
        self.cache[k] = copy.deepcopy(out)
        self.physical_evaluations += 1
        self.physical_build_sec += float(out.get("compute_sec", 0.0))
        return out

    def validate_gpu(self, shape: str, spec: Dict[str, Any], monitor: ee.ResourceMonitor,
                     tag: str = "gpu") -> Dict[str, Any]:
        sh = comp.spec_hash(spec)
        k = self.key(shape, sh)
        if k in self.gpu_cache:
            return copy.deepcopy(self.gpu_cache[k])
        monitor.check(upcoming_gpu=True)
        split = self.dataset["shapes"][shape]
        fn = self.defs[shape]["fn"]
        shape_meta = {"name": shape, "analytic_csg": split["analytic_csg"],
                      "category": split["category"], "tags": split["tags"]}
        bi = comp.build_candidate_module(shape_meta, fn, spec, split["train"]["P"])
        if not bi.get("ok"):
            res = {"ok": False, "reason": "; ".join(bi.get("errors", ["build failed"])),
                   "failure_labels": bi.get("failure_labels", ["malformed_candidate"])}
        else:
            gpu_ws = self.guard.root / "gpu_artifacts"
            res = comp.actual_gpu_validate(bi["module"], split, gpu_ws, tag=f"{tag}_{shape}_{sh}")
        monitor.record_gpu_compile()
        self.gpu_cache[k] = copy.deepcopy(res)
        self.gpu_validations += 1
        return res


class StrategyContext:
    """Context passed to strategies: dataset, oracle, budget, history and helpers."""
    def __init__(self, experiment_spec: Dict[str, Any], dataset: Dict[str, Any],
                 oracle: EvaluationOracle, monitor: ee.ResourceMonitor,
                 cancel_token: Optional[ee.CancelToken], history: List[Dict[str, Any]],
                 resume: bool = False):
        self.experiment_spec = experiment_spec
        self.dataset = dataset
        self.oracle = oracle
        self.monitor = monitor
        self.cancel_token = cancel_token or ee.CancelToken()
        self.history = history
        self.resume = resume
        self.seed = int(experiment_spec["seed"])
        self.last_step: Optional[Dict[str, Any]] = None

    def check_cancel(self):
        self.cancel_token.check()

    def evaluate(self, shape: str, spec: Dict[str, Any], step_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.check_cancel()
        out = self.oracle.evaluate(shape, spec, monitor=self.monitor)
        rec = {
            "shape": shape, "spec": comp.canonical_spec(spec) if isinstance(spec, dict) else None,
            "spec_hash": out.get("spec_hash"), "ok": out.get("ok"),
            "feasible": out.get("feasible"), "failure_labels": list(out.get("failure_labels", [])),
            "cache_hit": bool(out.get("cache_hit", False)),
            "compute_sec": float(out.get("compute_sec", 0.0)),
            "metrics": compact_outcome(out),
            "step_meta": step_meta or {},
        }
        self.history.append(rec)
        self.last_step = rec
        return out
