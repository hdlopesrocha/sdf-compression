#!/usr/bin/env python3
"""Sequential, checkpointable experiment runner with archive records."""
from __future__ import annotations

import copy
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import components as comp
import experiment_engine as ee
import oracle as orc

RUNNER_VERSION = "asri-runner-v1"


class Strategy:
    """Base interface for resumable sequential strategies.

    State is JSON-serializable and checkpointed after every step.  A strategy
    must not rely on hidden mutable attributes that are not in ``state``.
    """
    name = "strategy"
    version = "1"

    def init_state(self, ctx: orc.StrategyContext) -> Dict[str, Any]:
        raise NotImplementedError

    def step(self, state: Dict[str, Any], ctx: orc.StrategyContext) -> Tuple[Dict[str, Any], bool]:
        raise NotImplementedError

    def finalize(self, state: Dict[str, Any], ctx: orc.StrategyContext) -> Dict[str, Any]:
        return {"valid": True, "selected": state.get("selected", {})}


def _gpu_env_string() -> str:
    try:
        d = json.loads((ee.ROOT / "assets" / "algorithms" / "comparison.json").read_text())
        return str(d.get("gpu", "unknown"))
    except Exception:
        return "unknown"


class ExperimentRunner:
    def __init__(self, dataset: Dict[str, Any], defs: Dict[str, Dict[str, Any]],
                 guard: ee.PathGuard, archive: ee.Archive,
                 oracle: Optional[orc.EvaluationOracle] = None,
                 shared_resources: Optional[Dict[str, Any]] = None):
        self.dataset = dataset
        self.defs = defs
        self.guard = guard
        self.archive = archive
        self.oracle = oracle or orc.EvaluationOracle(dataset, defs, guard)
        self.shared_resources = shared_resources or {}
        self.checkpoints = ee.CheckpointStore(guard)

    def _failure_summary(self, history: List[Dict[str, Any]]) -> Dict[str, int]:
        c = Counter()
        for h in history:
            for lab in h.get("failure_labels", []):
                c[lab] += 1
        return dict(sorted(c.items()))

    def build_record(self, exp_spec: Dict[str, Any], strategy_name: str, strategy_version: str,
                     status: str, final: Dict[str, Any], history: List[Dict[str, Any]],
                     monitor: ee.ResourceMonitor, started_utc: str, error: Optional[str] = None,
                     artifacts: Optional[List[Dict[str, Any]]] = None,
                     validation: Optional[Dict[str, Any]] = None,
                     extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        env = ee.describe_environment()
        env["started_utc"] = started_utc
        env["finished_utc"] = ee.utc_now()
        dataset_hashes = {m["name"]: m["split_hash"] for m in self.dataset["metadata"].values()}
        record = {
            "base_id": exp_spec["experiment_id"],
            "strategy": strategy_name, "strategy_version": strategy_version,
            "status": status,
            "source_commit": env.get("source_commit", "unavailable"),
            "algorithm_versions": {
                "candidate_spec_schema": comp.SPEC_VERSION,
                "usir_schema": "usir-prototype/1",
                "experiment_engine": ee.ENGINE_VERSION,
                "runner": RUNNER_VERSION,
                "strategy": f"{strategy_name}@{strategy_version}",
            },
            "config": exp_spec,
            "dataset_ids": [self.dataset["schema"], self.dataset["dataset_hash"],
                             exp_spec["dataset_id"]] + list(self.dataset["shape_names"]),
            "dataset_hashes": {"overall": self.dataset["dataset_hash"], "shapes": dataset_hashes},
            "hardware": {
                "cpu_model": env.get("cpu_model"), "cpu_count": env.get("cpu_count"),
                "gpu_benchmark_device": _gpu_env_string(),
                "gpu_validation_scope": "actual Vulkan validation only on recorded finalists/GpuExperiment",
            },
            "compiler": {
                "g++": env.get("g++"), "glslc": env.get("glslc"),
                "spirv_val": env.get("spirv_val"), "python": env.get("python"),
                "numpy": env.get("numpy"),
            },
            "environment": env,
            "random_seed": int(exp_spec["seed"]),
            "raw_measurements": {
                "evaluations": history,
                "final": final,
                "oracle_unique_physical_evaluations": self.oracle.physical_evaluations,
                "physical_build_sec_total": round(self.oracle.physical_build_sec, 4),
            },
            "artifacts": artifacts or [],
            "validation": validation or {"passed": status == "success", "checks": {}},
            "resource_usage": monitor.snapshot(),
            "failure_summary": self._failure_summary(history),
            "error": error,
            "started_utc": started_utc, "finished_utc": env["finished_utc"],
        }
        if extra:
            record.update(extra)
        return record

    def _write_artifact(self, exp_id: str, name: str, obj: Any) -> Dict[str, Any]:
        rel = f"artifacts/{exp_id}/{name}"
        p = self.guard.write_json(rel, obj)
        data = p.read_bytes()
        return {"path": rel, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                "inline": obj if len(data) <= 30000 else None}

    def run_search(self, exp_spec: Dict[str, Any], strategy: Strategy,
                   resume: bool = False, cancel_token: Optional[ee.CancelToken] = None,
                   allow_revision: bool = True,
                   cancel_after_evaluations: Optional[int] = None) -> Dict[str, Any]:
        v = ee.validate_experiment_spec(exp_spec)
        if not v["valid"]:
            raise ee.MalformedExperimentError("invalid experiment spec: " + "; ".join(v["errors"]))
        exp_id = exp_spec["experiment_id"]
        exp_hash = ee.sha256_json(exp_spec)
        budget = ee.ResourceBudget.from_dict(exp_spec["resource_budget"])
        monitor = ee.ResourceMonitor(budget)
        # dataset point limit is checked by oracle when constructed with budget; check here for fresh/resume too
        max_pts = max(len(s[part]["P"]) + len(s[part]["surface_P"])
                      for s in self.dataset["shapes"].values() for part in ("train", "val", "test"))
        started = ee.utc_now()
        ckpt_path = None
        try:
            if max_pts > budget.max_dataset_points:
                raise ee.ResourceBudgetExceeded(
                    f"dataset has {max_pts} points per split > max_dataset_points={budget.max_dataset_points}",
                    "dataset_points")
            ck = self.checkpoints.load(exp_id) if resume else None
            if ck is not None:
                if ck.get("experiment_spec_hash") != exp_hash:
                    raise ee.MalformedExperimentError("checkpoint experiment spec hash mismatch")
                state = ck["state"]
                history = ck.get("history", [])
                monitor.restore(ck.get("monitor_snapshot", {}))
                started = ck.get("started_utc", started)
                resume_count = int(ck.get("resume_count", 0)) + 1
                ctx_resume = True
            else:
                state = None
                history = []
                resume_count = 0
                ctx_resume = False
            ctx = orc.StrategyContext(exp_spec, self.dataset, self.oracle, monitor,
                                      cancel_token, history, resume=ctx_resume)
            ctx.shared = self.shared_resources
            ctx.resume_count = resume_count
            if state is None:
                state = strategy.init_state(ctx)
                state = ee._jsonable(state)
            # initial checkpoint
            ckpt_path = self.checkpoints.save(exp_id, {
                "experiment_id": exp_id, "experiment_spec_hash": exp_hash,
                "strategy": strategy.name, "started_utc": started,
                "state": state, "history": history, "monitor_snapshot": monitor.snapshot(),
                "resume_count": resume_count, "done": False,
            })
            max_iters = max(1000, budget.max_candidate_evaluations * 16 + 500)
            done = False
            status = "running"
            err = None
            for _it in range(max_iters):
                try:
                    if cancel_after_evaluations is not None and monitor.candidate_evaluations >= int(cancel_after_evaluations):
                        ctx.cancel_token.cancel(f"cancel_after_{cancel_after_evaluations}_evaluations")
                    ctx.check_cancel()
                    monitor.check()
                    state, done = strategy.step(state, ctx)
                    state = ee._jsonable(state)
                except ee.ExperimentCancelled as exc:
                    status = "cancelled"; err = str(exc); break
                except ee.ResourceBudgetExceeded as exc:
                    status = "budget_exhausted"; err = str(exc); break
                except Exception as exc:
                    status = "failed"; err = f"{type(exc).__name__}: {exc}"; break
                ckpt_path = self.checkpoints.save(exp_id, {
                    "experiment_id": exp_id, "experiment_spec_hash": exp_hash,
                    "strategy": strategy.name, "started_utc": started,
                    "state": state, "history": history, "monitor_snapshot": monitor.snapshot(),
                    "resume_count": resume_count, "done": bool(done),
                })
                if done:
                    status = "success"; break
            else:
                status = "failed"; err = "runner step limit exceeded (possible non-terminating strategy)"
            if status == "success":
                try:
                    final = strategy.finalize(state, ctx)
                    final = ee._jsonable(final)
                except Exception as exc:
                    status = "failed"; err = f"finalize failed: {type(exc).__name__}: {exc}"; final = {}
            else:
                try:
                    final = {"partial_state": state, "done": done}
                except Exception:
                    final = {}
            self.checkpoints.save(exp_id, {
                "experiment_id": exp_id, "experiment_spec_hash": exp_hash,
                "strategy": strategy.name, "started_utc": started,
                "state": state, "history": history, "monitor_snapshot": monitor.snapshot(),
                "resume_count": resume_count, "done": bool(done), "status": status,
            })
            artifacts = []
            if status == "success":
                artifacts.append(self._write_artifact(exp_id, "final_selection.json", final))
            val = {"passed": status == "success", "checks": {"no_exception": err is None,
                                                             "status": status}}
            record = self.build_record(exp_spec, strategy.name, strategy.version, status, final,
                                       history, monitor, started, error=err, artifacts=artifacts,
                                       validation=val,
                                       extra={"resume_count": resume_count, "checkpoint": str(ckpt_path)})
            try:
                stored_id, duplicate = self.archive.store(record, allow_revision=allow_revision)
            except Exception as exc:
                stored_id, duplicate = exp_id, False
                record["archive_error"] = str(exc)
            return {
                "experiment_id": stored_id, "base_id": exp_id, "duplicate_archive": duplicate,
                "status": status, "error": err, "final": final, "history": history,
                "resource_usage": monitor.snapshot(), "record": record,
                "checkpoint_path": str(ckpt_path), "failure_summary": self._failure_summary(history),
            }
        except ee.ResourceBudgetExceeded as exc:
            # e.g. dataset point check before any work
            record = self.build_record(exp_spec, strategy.name, strategy.version, "budget_exhausted",
                                       {"partial_state": {}}, [], monitor, started, error=str(exc))
            try:
                stored_id, duplicate = self.archive.store(record, allow_revision=allow_revision)
            except Exception:
                stored_id, duplicate = exp_id, False
            return {"experiment_id": stored_id, "base_id": exp_id, "duplicate_archive": duplicate,
                    "status": "budget_exhausted", "error": str(exc), "final": {},
                    "history": [], "resource_usage": monitor.snapshot(), "record": record,
                    "checkpoint_path": None, "failure_summary": {}}
        except Exception as exc:
            record = self.build_record(exp_spec, strategy.name, strategy.version, "failed",
                                       {}, [], monitor, started, error=f"{type(exc).__name__}: {exc}")
            try:
                stored_id, duplicate = self.archive.store(record, allow_revision=allow_revision)
            except Exception:
                stored_id, duplicate = exp_id, False
            return {"experiment_id": stored_id, "base_id": exp_id, "duplicate_archive": duplicate,
                    "status": "failed", "error": f"{type(exc).__name__}: {exc}", "final": {},
                    "history": [], "resource_usage": monitor.snapshot(), "record": record,
                    "checkpoint_path": None, "failure_summary": {}}


if __name__ == "__main__":
    print("runner module import ok")
