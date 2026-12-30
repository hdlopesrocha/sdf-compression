#!/usr/bin/env python3
"""Automatic representation selection, compilation cache and reproducible planner."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import universal_ir as uir
import universal_eval as ue
import universal_backends as ub
import universal_metrics as um
import universal_cost_model as cm
from universal_cost_model import CostModel, to_builtin, extract_features


def cache_key(module: uir.Module, target: str, profile: Dict[str, Any],
              options: Optional[Dict[str, Any]] = None, error_budget: Optional[float] = None,
              precision: Optional[str] = None, lod: Optional[int] = None,
              compiler_version: str = ub.COMPILER_VERSION) -> str:
    h = hashlib.sha256()
    h.update(compiler_version.encode())
    h.update(module.structural_hash().encode())
    h.update(target.encode())
    h.update(json.dumps(to_builtin(profile), sort_keys=True, separators=(",", ":")).encode())
    h.update(json.dumps(to_builtin(options or {}), sort_keys=True, separators=(",", ":")).encode())
    h.update(json.dumps({"error_budget": error_budget, "precision": precision, "lod": lod}, sort_keys=True).encode())
    return h.hexdigest()


class CompilationCache:
    """Deterministic content-addressed compilation cache.

    Key includes source representation hash, compiler version, target, profile,
    options, error budget, precision configuration and LOD configuration.
    """
    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta_dir = self.root / "meta"
        self.data_dir = self.root / "data"
        self.meta_dir.mkdir(exist_ok=True); self.data_dir.mkdir(exist_ok=True)
        self.hits = 0; self.misses = 0
        self.invalidated = 0

    def path_for(self, key: str) -> Path:
        return self.meta_dir / f"{key}.json"

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        p = self.path_for(key)
        if not p.exists():
            self.misses += 1
            return None
        try:
            rec = json.loads(p.read_text())
            if rec.get("key") != key or rec.get("compiler_version") != ub.COMPILER_VERSION:
                self.invalidated += 1
                return None
            payload = self.data_dir / f"{key}.bin"
            if rec.get("payload_sha256") and payload.exists():
                if hashlib.sha256(payload.read_bytes()).hexdigest() != rec["payload_sha256"]:
                    self.invalidated += 1
                    return None
            if rec.get("march_sha256"):
                mp = self.data_dir / f"{key}.march.bin"
                if not mp.exists() or hashlib.sha256(mp.read_bytes()).hexdigest() != rec["march_sha256"]:
                    self.invalidated += 1
                    return None
            if rec.get("data_sha256"):
                dp = self.data_dir / f"{key}.data"
                if not dp.exists() or hashlib.sha256(dp.read_bytes()).hexdigest() != rec["data_sha256"]:
                    self.invalidated += 1
                    return None
            out = dict(rec["result"])
            out["cache_hit"] = True
            out["cache_key"] = key
            if rec.get("payload_sha256"):
                out["eval_spv_path_cached"] = str(self.data_dir / f"{key}.bin")
            if rec.get("march_sha256"):
                out["march_spv_path_cached"] = str(self.data_dir / f"{key}.march.bin")
            if rec.get("data_sha256"):
                out["data_path_cached"] = str(self.data_dir / f"{key}.data")
            self.hits += 1
            return out
        except Exception:
            self.invalidated += 1
            return None

    def put(self, key: str, result: Dict[str, Any]) -> None:
        # copy SPIR-V payloads for GPU results and strip non-serializable objects
        rec = {"key": key, "compiler_version": ub.COMPILER_VERSION, "result": {}}
        if result.get("eval") and isinstance(result["eval"], dict):
            out = dict(result)
            ev = dict(result["eval"]); mr = dict(result.get("march", {}))
            spv_path = ev.get("spv_path")
            if spv_path and Path(spv_path).exists():
                dst = self.data_dir / f"{key}.bin"
                shutil.copyfile(spv_path, dst)
                ev["spv_path"] = str(dst)
                rec["payload_sha256"] = hashlib.sha256(dst.read_bytes()).hexdigest()
                out["eval"] = ev
                rec["result"] = {k: to_builtin(v) for k, v in out.items() if k not in ("asset_container",)}
            msp = mr.get("spv_path")
            if msp and Path(msp).exists():
                dstm = self.data_dir / f"{key}.march.bin"
                shutil.copyfile(msp, dstm)
                mr["spv_path"] = str(dstm)
                rec["march_sha256"] = hashlib.sha256(dstm.read_bytes()).hexdigest()
                rec["result"]["march"] = mr
            dpath = result.get("data_path")
            if dpath and Path(dpath).exists():
                ddst = self.data_dir / f"{key}.data"
                shutil.copyfile(dpath, ddst)
                rec["data_sha256"] = hashlib.sha256(ddst.read_bytes()).hexdigest()
                rec["result"]["data_path"] = str(ddst)
        else:
            rec["result"] = {k: to_builtin(v) for k, v in result.items() if k != "program"}
        self.path_for(key).write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")

    def stats(self) -> Dict[str, Any]:
        return {"root": str(self.root), "hits": self.hits, "misses": self.misses,
                "invalidated": self.invalidated,
                "entries": len(list(self.meta_dir.glob("*.json")))}


def compile_cached(module: uir.Module, target: str = "vulkan_glsl",
                   profile: Optional[Dict[str, Any]] = None,
                   cache: Optional[CompilationCache] = None,
                   options: Optional[Dict[str, Any]] = None,
                   error_budget: Optional[float] = None, precision: Optional[str] = None,
                   lod: Optional[int] = None, root: str = "field") -> Dict[str, Any]:
    profile = dict(profile or ub.profile_of(target))
    if lod is not None:
        profile["lod"] = int(lod)
    if cache is None:
        return ub.compile_target(module, target=target, root=root, profile=profile)
    key = cache_key(module, target, profile, options=options, error_budget=error_budget,
                    precision=precision, lod=lod)
    hit = cache.get(key)
    if hit is not None:
        # ensure spv paths point to valid files
        if hit.get("eval") and hit.get("eval_spv_path_cached"):
            hit["eval"] = dict(hit["eval"]); hit["eval"]["spv_path"] = hit["eval_spv_path_cached"]
        if hit.get("march") and hit.get("march_spv_path_cached"):
            hit["march"] = dict(hit["march"]); hit["march"]["spv_path"] = hit["march_spv_path_cached"]
        if hit.get("data_path_cached"):
            hit["data_path"] = hit["data_path_cached"]
        return hit
    res = ub.compile_target(module, target=target, root=root, profile=profile)
    res["cache_key"] = key; res["cache_hit"] = False
    if res.get("supported") and target != "cpu_reference":
        cache.put(key, res)
    elif res.get("supported"):
        cache.put(key, res)
    return res


def pareto_front(records: Sequence[Dict[str, Any]],
                 objectives: Sequence[Tuple[str, str]]) -> List[int]:
    """Return indices of non-dominated rows minimizing each named objective."""
    vals = []
    for r in records:
        v = []
        for path, direction in objectives:
            cur = r
            for part in path.split("."):
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    cur = None; break
            if cur is None or not isinstance(cur, (int, float)) or not math.isfinite(float(cur)):
                v.append(float("inf"))
            else:
                v.append(float(cur) * (1.0 if direction == "min" else -1.0))
        vals.append(v)
    vals = np.asarray(vals, dtype=np.float64)
    front = []
    feasible_mask = [bool(r.get("error_budget_ok", True)) for r in records]
    for i in range(len(records)):
        if not feasible_mask[i]:
            continue
        dom = False
        for j in range(len(records)):
            if i == j or not feasible_mask[j]:
                continue
            if np.all(vals[j] <= vals[i] + 1e-12) and np.any(vals[j] < vals[i] - 1e-12):
                dom = True; break
        if not dom:
            front.append(i)
    return front


def _norm_val(v, arr):
    if v is None or not math.isfinite(float(v)):
        return 1.0
    vals = [x for x in arr if x is not None and math.isfinite(float(x))]
    if not vals:
        return 0.0
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-15:
        return 0.0
    return (float(v) - lo) / (hi - lo)


class UniversalPlanner:
    """Bounded multi-objective representation planner with measured validation."""
    def __init__(self, target: str = "vulkan_glsl", profile: Optional[Dict[str, Any]] = None,
                 cost_model: Optional[CostModel] = None,
                 cache: Optional[CompilationCache] = None,
                 gpu_measure_points: int = 65536, march_width: int = 160, march_height: int = 120,
                 gpu_iters: int = 5, measure_gpu: bool = True,
                 measure_ray_metrics: bool = False, ray_width: int = 64, ray_height: int = 48):
        self.target = target
        self.profile = profile or ub.profile_of(target)
        self.cost_model = cost_model or CostModel()
        self.cache = cache
        self.gpu_measure_points = int(gpu_measure_points)
        self.march_width = int(march_width); self.march_height = int(march_height)
        self.gpu_iters = int(gpu_iters)
        self.measure_gpu = bool(measure_gpu)
        self.measure_ray_metrics = bool(measure_ray_metrics)
        self.ray_width = int(ray_width); self.ray_height = int(ray_height)
        self._gpu_measure_cache: Dict[str, Dict[str, Any]] = {}
        self.decisions: List[Dict[str, Any]] = []

    def plan(self, object_name: str, candidates: Dict[str, uir.Module],
             error_budget: float, validation_split: Dict[str, np.ndarray],
             objective: str = "balanced", root: str = "field",
             allow_unsupported: bool = False,
             allow_empirical_downgrade: bool = False) -> Dict[str, Any]:
        t_plan = time.perf_counter()
        P = validation_split["field_P"]
        fn = self.cost_model  # alias
        records: List[Dict[str, Any]] = []
        gpu_points = np.random.default_rng(4242).uniform(-0.62, 0.62, (self.gpu_measure_points, 3)).astype(np.float32)
        for name, module in sorted(candidates.items()):
            rec: Dict[str, Any] = {"name": name, "source_family": module.source_family,
                                   "module_hash": module.structural_hash(),
                                   "node_count": len(module.nodes),
                                   "reachable_nodes": len(module.reachable())}
            v = module.validate()
            rec["valid"] = bool(v["valid"])
            if not rec["valid"]:
                rec["errors"] = v["errors"][:3]
                records.append(rec); continue
            # compile CPU
            cpu_res = compile_cached(module, target="cpu_reference", profile=ub.profile_of("cpu_reference"),
                                     cache=self.cache, error_budget=error_budget,
                                     precision=None, lod=None, root=root)
            rec["cpu_compile_ms"] = cpu_res.get("compile_ms", 0.0)
            rec["cpu_asset_bytes"] = cpu_res.get("asset_bytes", 0)
            rec["cpu_instructions"] = cpu_res.get("instructions", 0)
            rec["cpu_estimated_registers"] = cpu_res.get("estimated_registers", 0)
            # CPU evaluation timing on validation points (median of 3)
            times = []
            try:
                for _ in range(3):
                    t0 = time.perf_counter(); ue.evaluate(module, P, root=root)
                    times.append(time.perf_counter() - t0)
                rec["cpu_us_per_point"] = float(np.median(times) * 1e6 / max(len(P), 1))
            except Exception as exc:
                rec["valid"] = False; rec["errors"] = [f"cpu eval failed: {exc}"]
                records.append(rec); continue
            # geometric metrics on validation split (independent from test)
            gm = um.geometric_metrics(module, object_name, validation_split, root=root)
            rec["metrics"] = gm
            rec["valid"] = rec["valid"] and bool(gm.get("valid", False))
            if not rec["valid"]:
                rec["errors"] = [gm.get("error", "invalid")]; records.append(rec); continue
            rec["lod"] = um.lod_metrics(module, object_name, validation_split, root=root)
            rec["declared_error_bound"] = gm.get("declared_error_bound")
            rec["declared_error_class"] = gm.get("declared_error_class")
            rec["bound_satisfied"] = gm.get("bound_satisfied")
            rec["semantics"] = gm.get("declared_semantics")
            rec["error_class"] = gm.get("declared_error_class")
            rec["zero_set"] = gm.get("declared_zero_set")
            rec["distance"] = gm.get("declared_distance")
            rec["precision"] = gm.get("declared_precision")
            rec["error_budget"] = float(error_budget)
            rec["error_budget_ok"] = bool(gm["field_max"] <= error_budget + 1e-12)
            rec["field_max"] = gm["field_max"]
            rec["field_rmse"] = gm["field_rmse"]
            rec["surface_rmse"] = gm["surface_rmse"]
            rec["sign_mismatch"] = gm["sign_mismatch"]
            rec["thin_feature_recall"] = gm["thin_feature_recall"]
            # GPU compile and measurement
            if self.target.startswith("vulkan") or "gpu" in self.target:
                gpu_res = compile_cached(module, target=self.target, profile=self.profile,
                                         cache=self.cache, error_budget=error_budget,
                                         precision=rec["precision"], lod=None, root=root)
                rec["gpu_supported"] = bool(gpu_res.get("supported", False))
                rec["gpu_compile_ms"] = gpu_res.get("compile_ms", 0.0)
                rec["gpu_instructions"] = gpu_res.get("eval_instructions", 0)
                rec["gpu_march_instructions"] = gpu_res.get("march_instructions", 0)
                rec["gpu_registers_estimate"] = gpu_res.get("estimated_registers", 0)
                rec["spv_bytes"] = gpu_res.get("spv_bytes", 0)
                rec["gpu_asset_bytes"] = gpu_res.get("asset_bytes", 0)
                rec["asset_bytes"] = gpu_res.get("asset_bytes", rec["cpu_asset_bytes"])
                rec["payload_bytes"] = int(gpu_res.get("eval_spv_bytes", 0) + gpu_res.get("data_bytes", 0)) or gpu_res.get("spv_bytes", rec["cpu_asset_bytes"])
                rec["gpu_memory_bytes_estimate"] = gpu_res.get("gpu_memory_bytes_estimate", 0)
                rec["gpu_reason"] = gpu_res.get("reason", "")
                rec["gpu_cache_hit"] = bool(gpu_res.get("cache_hit", False))
                if rec["gpu_supported"]:
                    feats = extract_features(module, root, gpu_res)
                    rec["features"] = feats
                    rec["predicted_eval_ns_per_point"] = fn.predict_eval_ns_per_point(module, root, gpu_res)
                    rec["predicted_march_ms"] = fn.predict_march_ms(module, root, gpu_res,
                                                                    self.march_width, self.march_height)
                    # actual GPU measurements cached by module hash + profile
                    key = (module.structural_hash() + "|" + json.dumps(to_builtin(self.profile), sort_keys=True)
                           + f"|{self.gpu_measure_points}|{self.march_width}x{self.march_height}|{self.gpu_iters}")
                    if key in self._gpu_measure_cache and self.measure_gpu:
                        meas = self._gpu_measure_cache[key]
                    elif self.measure_gpu and gpu_res.get("eval") and gpu_res.get("march"):
                        ev = ub.run_gpu_eval(gpu_res["eval"]["spv_path"], gpu_points,
                                             iters=self.gpu_iters, tmp_tag=f"{object_name}_{name}_ev",
                                             data_path=gpu_res.get("data_path"))
                        mr = ub.run_gpu_march(gpu_res["march"]["spv_path"], self.march_width,
                                              self.march_height, iters=self.gpu_iters,
                                              tmp_tag=f"{object_name}_{name}_mr",
                                              data_path=gpu_res.get("data_path"))
                        meas = {"eval_ok": ev.get("ok"), "march_ok": mr.get("ok")}
                        if ev.get("ok"):
                            # GPU vs CPU differential check on a representative subset
                            dpts = gpu_points[:min(1024, len(gpu_points))].astype(np.float64)
                            cpu_vals = ue.evaluate(module, dpts, root=root)
                            meas["gpu_eval_diff_points"] = int(len(dpts))
                            meas["gpu_eval_values_diff_max"] = float(np.max(np.abs(ev["values"][:len(dpts)] - cpu_vals)))
                            meas["gpu_eval_ms_median"] = float(ev["gpu_ms_median"])
                            meas["gpu_eval_ns_per_point"] = float(ev["gpu_ns_per_item"])
                            meas["gpu_eval_ms_samples_count"] = len(ev.get("gpu_ms_samples", []))
                            meas["gpu_eval_points"] = int(self.gpu_measure_points)
                            meas["gpu_eval_iters"] = int(self.gpu_iters)
                            meas["device"] = ev.get("device"); meas["driver"] = ev.get("driver")
                        if mr.get("ok"):
                            meas["gpu_march_ms_median"] = float(mr["gpu_ms_median"])
                            meas["gpu_march_samples_count"] = len(mr.get("gpu_ms_samples", []))
                            meas["gpu_march_hit_fraction"] = float(np.mean(mr["values"] >= 0))
                            meas["gpu_march_width"] = int(self.march_width)
                            meas["gpu_march_height"] = int(self.march_height)
                            meas["gpu_march_iters"] = int(self.gpu_iters)
                        self._gpu_measure_cache[key] = meas
                    else:
                        meas = {"eval_ok": False, "march_ok": False}
                    rec["gpu_measurement"] = meas
                else:
                    rec["asset_bytes"] = rec["cpu_asset_bytes"]
                    rec["payload_bytes"] = rec["cpu_asset_bytes"]
                    rec["features"] = extract_features(module, root, None)
                    rec["predicted_eval_ns_per_point"] = fn.predict_eval_ns_per_point(module, root, None)
                    rec["predicted_march_ms"] = fn.predict_march_ms(module, root, None,
                                                                    self.march_width, self.march_height)
            else:
                rec["gpu_supported"] = None
                rec["asset_bytes"] = rec["cpu_asset_bytes"]
                rec["payload_bytes"] = rec["cpu_asset_bytes"]
                rec["features"] = extract_features(module, root, None)
                rec["predicted_eval_ns_per_point"] = fn.predict_eval_ns_per_point(module, root, None)
                rec["predicted_march_ms"] = fn.predict_march_ms(module, root, None,
                                                                self.march_width, self.march_height)
            # CPU ray metrics for selected/all when requested
            if self.measure_ray_metrics:
                try:
                    step_factor = 1.0 / max(float(module.nodes[module.roots[root]].meta.get("lipschitz", 1.0)), 1.0)
                    rm = um.ray_metrics(lambda X: ue.evaluate(module, X, root=root),
                                        __import__("universal_frontends").ref_fn(object_name),
                                        self.ray_width, self.ray_height, step_factor=step_factor,
                                        ref_step_factor=1.0)
                    rec["ray_metrics"] = rm
                except Exception as exc:
                    rec["ray_metrics"] = {"error": str(exc)}
            if self.measure_ray_metrics and rec.get("gpu_measurement", {}).get("march_ok"):
                pass
            records.append(rec)

        # Pareto objectives: payload bytes, validation error, predicted march time
        objectives = [("asset_bytes", "min"), ("metrics.field_max", "min"),
                      ("predicted_march_ms", "min")]
        front = pareto_front(records, objectives)
        # budget-satisfying pool; GPU-required unless allow_unsupported
        def eligible(r):
            if not r.get("valid", False): return False
            if not r.get("error_budget_ok", False): return False
            if self.target.startswith("vulkan") and not r.get("gpu_supported", False):
                return False
            return True
        candidate_pool = [r for r in records if eligible(r)]
        formal_classes = ("exact", "zero_set_exact", "conservative")
        formal_pool = [r for r in candidate_pool if r.get("error_class") in formal_classes]
        contract_filtered = bool(formal_pool and not allow_empirical_downgrade)
        if contract_filtered:
            pool = formal_pool
            contract_mode = "formal_contract_preferred"
        else:
            pool = candidate_pool
            contract_mode = ("empirical_downgrade_override" if formal_pool and allow_empirical_downgrade
                             else ("no_formal_candidate" if not formal_pool else "formal_candidate_failed_constraints"))
        for r in records:
            r["contract_compatible"] = bool((not formal_pool) or allow_empirical_downgrade or
                                            r.get("error_class") in formal_classes)
        budget_met = len(pool) > 0
        if not pool:
            # choose minimum field_max valid record (and report failure honestly)
            valid_recs = [r for r in records if r.get("valid", False)]
            if contract_filtered and formal_pool:
                valid_recs = formal_pool or valid_recs
            if valid_recs:
                pool = sorted(valid_recs, key=lambda r: (r.get("field_max", 1e9), r.get("asset_bytes", 1e9)))[:1]
            else:
                pool = records[:1]
        # score by requested objective
        bytes_arr = [r.get("asset_bytes") for r in pool]
        error_arr = [r.get("metrics", {}).get("field_max") for r in pool]
        pred_arr = [r.get("predicted_march_ms") for r in pool]
        gpu_arr = [r.get("gpu_measurement", {}).get("gpu_march_ms_median")
                   if r.get("gpu_measurement", {}).get("march_ok") else None for r in pool]
        comp_arr = [r.get("gpu_compile_ms", r.get("cpu_compile_ms", 0.0)) for r in pool]
        for r in records:
            # mark pareto membership
            r["pareto_optimal"] = records.index(r) in front
        def score(r):
            if objective == "min_bytes":
                return (r.get("asset_bytes", 1e9), r.get("predicted_march_ms", 1e9))
            if objective == "min_gpu" or objective == "min_predicted_gpu":
                return (r.get("predicted_march_ms", 1e18), r.get("asset_bytes", 1e18))
            if objective == "min_error":
                return (r.get("metrics", {}).get("field_max", 1e18), r.get("asset_bytes", 1e18))
            if objective == "min_measured_gpu":
                m = r.get("gpu_measurement", {}).get("gpu_march_ms_median")
                return (m if m is not None else 1e18, r.get("asset_bytes", 1e18))
            if objective == "min_compile":
                return (r.get("gpu_compile_ms", r.get("cpu_compile_ms", 1e18)), r.get("asset_bytes", 1e18))
            # balanced: normalized predicted GPU + bytes + error
            return (_norm_val(r.get("predicted_march_ms"), pred_arr) +
                    0.35 * _norm_val(r.get("asset_bytes"), bytes_arr) +
                    0.20 * _norm_val(r.get("metrics", {}).get("field_max"), error_arr) +
                    0.05 * _norm_val(r.get("gpu_compile_ms", r.get("cpu_compile_ms")), comp_arr),
                    r.get("asset_bytes", 1e9))
        selected = min(pool, key=score)
        selected_name = selected["name"]
        # rationale
        rationale = []
        rationale.append(f"objective={objective}; error_budget={error_budget:.6g}; "
                         f"validation max field error constraint {'met' if budget_met else 'NOT met'}")
        rationale.append(f"contract_mode={contract_mode} (allow_empirical_downgrade={allow_empirical_downgrade}); "
                         f"evaluated {len(records)} candidates, {len(pool)} eligible, "
                         f"Pareto front={[records[i]['name'] for i in front]}")
        rationale.append(f"selected={selected_name} because asset_bytes={selected.get('asset_bytes')} B, "
                         f"validation max error={selected.get('metrics', {}).get('field_max'):.5g}, "
                         f"predicted march={selected.get('predicted_march_ms'):.4g} ms, "
                         f"measured march=" +
                         (f"{selected.get('gpu_measurement', {}).get('gpu_march_ms_median'):.4g} ms"
                          if selected.get("gpu_measurement", {}).get("march_ok") else "unavailable"))
        decision = {
            "object": object_name, "objective": objective, "error_budget": float(error_budget),
            "budget_met": bool(budget_met), "selected": selected_name,
            "selected_module": selected.get("module_hash"),
            "rationale": rationale,
            "pareto_front": [records[i]["name"] for i in front],
            "candidates": records,
            "planning_sec": time.perf_counter() - t_plan,
            "target": self.target, "profile": self.profile,
            "contract_mode": contract_mode,
            "allow_empirical_downgrade": bool(allow_empirical_downgrade),
            "contract_filtered": contract_filtered,
            "cost_model_calibrated": bool(getattr(self.cost_model, "calibrated", False)),
            "compiler_version": ub.COMPILER_VERSION,
            "cache_stats": self.cache.stats() if self.cache else None,
        }
        self.decisions.append({k: v for k, v in decision.items() if k != "candidates"})
        return decision
