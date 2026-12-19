"""Quantization-aware evaluation, exact compiled payload sizing and multi-fidelity evaluation."""
from __future__ import annotations

import copy
import hashlib
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..model import (
    PrimitiveNode, DictRefNode, LocalPolyDictNode, PolyNode, OperatorNode, ExprTree,
    NodeRecord, SDFModel,
)
from .topology import topology_diagnostics


def quantize_scalar(value: float, bits: int = 16) -> float:
    if int(bits) == 32:
        return float(np.float32(value))
    return float(np.float16(np.clip(float(value), -65504.0, 65504.0)))


def quantize_node(node: Any, bits: int = 16) -> Any:
    """Return a copy of a node with continuous parameters rounded as FLDD export does."""
    n = node.copy()
    if isinstance(n, (PrimitiveNode, DictRefNode)):
        n.center = np.asarray([quantize_scalar(v, bits) for v in n.center], dtype=np.float64)
        n.quat = np.asarray([quantize_scalar(v, bits) for v in n.quat], dtype=np.float64)
        n.scale = np.asarray([quantize_scalar(v, bits) for v in n.scale], dtype=np.float64)
        if isinstance(n, PrimitiveNode):
            n.shape = np.asarray([quantize_scalar(v, bits) for v in n.shape], dtype=np.float64)
        n.amp = quantize_scalar(n.amp, bits)
        n.bias = quantize_scalar(n.bias, bits)
        n.fold_params = np.asarray([quantize_scalar(v, bits) for v in n.fold_params], dtype=np.float64)
    elif isinstance(n, PolyNode):
        n.coeffs = np.asarray([quantize_scalar(v, bits) for v in n.coeffs], dtype=np.float64)
    elif isinstance(n, LocalPolyDictNode):
        # OP_POLY_DICT stores scale/bias as raw float32 bits in the instruction, not half pool.
        n.scale = float(np.float32(n.scale)); n.bias = float(np.float32(n.bias))
    elif isinstance(n, OperatorNode):
        n.k = quantize_scalar(n.k, bits) if int(n.op) in (5, 6, 7) else float(n.k)
        n.left = quantize_node(n.left, bits)
        n.right = quantize_node(n.right, bits)
    return n


def quantized_copy(model: SDFModel, bits: Optional[int] = None) -> SDFModel:
    bits = int(model.quant_bits if bits is None else bits)
    out = model.copy()
    out.quant_bits = bits
    for nd in out.nodes:
        if nd.tree is not None:
            nd.tree = ExprTree(quantize_node(nd.tree.root, bits))
    for ent in out.dicts:
        if ent.get("tree") is not None:
            ent["tree"] = ExprTree(quantize_node(ent["tree"].root, bits))
    return out


def quantized_individual_copy(ind: Any, bits: int = 16) -> Any:
    out = ind.copy()
    out.tree = ExprTree(quantize_node(ind.tree.root, bits))
    for ent in out.dicts:
        if ent.get("tree") is not None:
            ent["tree"] = ExprTree(quantize_node(ent["tree"].root, bits))
    for nd in out.nodes:
        if nd.tree is not None:
            nd.tree = ExprTree(quantize_node(nd.tree.root, bits))
    return out


def exact_model_sizes(model: SDFModel) -> Dict[str, Any]:
    """Measure exact compiled FLDD/NEVS sizes for the current model representation."""
    import json
    try:
        words = model.compile_fldd()
        ok, msg = model.validate_fldd(words)
    except Exception as exc:
        return {"fldd_bytes": 0, "nevs_bytes": 0, "flld_valid": False, "flld_error": str(exc),
                "fldd_words": 0, "pool_words": 0, "node_record_bytes": 0,
                "serialized_bytes": 0, "memory_bytes": 0}
    meta = dict(model.metadata or {})
    meta.setdefault("coordinate_system", "normalized-y-up")
    meta.setdefault("model_format", "NEVS v1 / FLDD evaluator 14")
    # Exact header metadata JSON size for the current metadata; callers measuring pure
    # model payload should keep metadata minimal.  We also report the minimal size.
    json_bytes = len(json.dumps(meta, separators=(",", ":")).encode("utf-8"))
    minimal_meta = {"coordinate_system": "normalized-y-up", "model_format": "NEVS v1 / FLDD evaluator 14"}
    min_json_bytes = len(json.dumps(minimal_meta, separators=(",", ":")).encode("utf-8"))
    max_lods = max(1, int(model.max_lods))
    node_record_bytes = len(model.nodes) * (56 + 8 * max_lods)
    fldd_bytes = len(words) * 4
    nevs_bytes = 96 + json_bytes + fldd_bytes + node_record_bytes
    min_nevs_bytes = 96 + min_json_bytes + fldd_bytes + node_record_bytes
    # C++ core payload excludes optional metadata/validation samples; FLDD + compact
    # octree/bounds is the nearest exact compiled representation size.
    core_bytes = fldd_bytes + len(model.nodes) * (32 + 4 + 4 + max_lods * 8)  # octree+bounds approximation
    return {
        "fldd_words": int(len(words)),
        "fldd_bytes": int(fldd_bytes),
        "pool_words": int(words[12]) if len(words) > 12 else 0,
        "node_record_bytes": int(node_record_bytes),
        "nevs_bytes": int(nevs_bytes),
        "min_nevs_bytes": int(min_nevs_bytes),
        "serialized_bytes": int(min_nevs_bytes),
        "core_bytes": int(core_bytes),
        "memory_bytes": int(min_nevs_bytes),
        "flld_valid": bool(ok), "flld_error": str(msg),
    }


def candidate_eval_key(ind: Any, dataset: Dict[str, Any], stage: int, cfg: Any,
                       include_normal: bool, include_topology: bool, include_lods: bool) -> str:
    h = hashlib.sha256()
    try:
        h.update(repr(ind.tree.to_dict()).encode("utf-8"))
        h.update(repr([(e.get("kind", 0), e.get("tree").to_dict() if e.get("tree") is not None else None)
                       for e in getattr(ind, "dicts", [])]).encode("utf-8"))
        h.update(repr([n.to_dict() for n in getattr(ind, "nodes", [])]).encode("utf-8"))
    except Exception:
        h.update(repr(id(ind)).encode("utf-8"))
    h.update(str(dataset.get("dataset_hash", dataset.get("seed", 0))).encode("utf-8"))
    h.update(f"|{stage}|{int(getattr(cfg, 'quant_bits', 16))}|{int(bool(getattr(cfg, 'quantization_aware', True)))}|"
             f"{int(include_normal)}|{int(include_topology)}|{int(include_lods)}|"
             f"{float(getattr(cfg, 'error_target', 0.0))}".encode("utf-8"))
    return h.hexdigest()


def subset_dataset(dataset: Dict[str, Any], fraction: float, seed: int = 0,
                   min_points: int = 16) -> Dict[str, Any]:
    """Deterministic stratified subset that always retains surface/near/thin extremes."""
    N = len(dataset["pos"])
    if N <= min_points or fraction >= 1.0:
        return dataset
    take = max(min_points, min(N, int(round(N * float(fraction)))))
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    prox = np.asarray(dataset.get("proximity", np.abs(ref)), dtype=np.float64)
    strat = np.asarray(dataset.get("strategy", np.zeros(N)), dtype=np.int64)
    rng = np.random.default_rng(int(seed) * 131 + 7)
    chosen = set()
    # Preserve extremes and one sample from each strategy/direction.
    near_order = np.argsort(prox)
    for i in near_order[:max(4, take // 4)]:
        chosen.add(int(i))
    # Include surface / thin / cavity representatives.
    for s in np.unique(strat):
        idx = np.where(strat == s)[0]
        for i in idx[:max(2, take // (4 * max(1, len(np.unique(strat)))))]:
            chosen.add(int(i))
    # Interior/exterior extremes by reference signed value.
    for i in np.argsort(ref)[:2]:
        chosen.add(int(i))
    for i in np.argsort(-ref)[:2]:
        chosen.add(int(i))
    remaining = [i for i in range(N) if i not in chosen]
    need = max(0, take - len(chosen))
    if need > 0 and remaining:
        picks = rng.choice(remaining, size=min(need, len(remaining)), replace=False)
        chosen.update(int(i) for i in picks)
    idx = np.asarray(sorted(chosen)[:take], dtype=np.int64)
    out = {}
    for k, v in dataset.items():
        if hasattr(v, "shape") and isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == N:
            out[k] = v[idx]
        else:
            out[k] = v
    return out


class MultiFidelityEvaluator:
    """Staged candidate evaluation with promotion, early rejection and cache reuse."""

    def __init__(self, cfg: Any, dataset: Dict[str, Any],
                 stage1_fraction: Optional[float] = None,
                 stage2_fraction: float = 0.35,
                 promote_fraction: Optional[float] = None,
                 cache_size: int = 512):
        self.cfg = cfg
        self.dataset = dataset
        self.stage1_fraction = float(stage1_fraction if stage1_fraction is not None
                                     else getattr(cfg, "multifidelity_stage1_fraction", 0.18))
        self.stage2_fraction = float(stage2_fraction)
        self.promote_fraction = float(promote_fraction if promote_fraction is not None
                                      else getattr(cfg, "multifidelity_promote_fraction", 0.45))
        self.cache_size = max(8, int(cache_size))
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.cache_order: List[str] = []
        self.stats = {"evaluations": 0, "cache_hits": 0, "stage1": 0, "stage2": 0,
                      "stage3": 0, "promoted_stage2": 0, "promoted_stage3": 0,
                      "early_rejected": 0, "reference_queries": 0, "wall_time_sec": 0.0}
        self.stage_datasets = {
            1: subset_dataset(dataset, self.stage1_fraction, getattr(cfg, "seed", 0), min_points=24),
            2: subset_dataset(dataset, self.stage2_fraction, getattr(cfg, "seed", 0) + 101, min_points=48),
            3: dataset,
        }
        self._q_cache: Dict[str, Any] = {}

    def _cache_get(self, key: str) -> Optional[Dict[str, Any]]:
        if key in self.cache:
            self.stats["cache_hits"] += 1
            return copy.deepcopy(self.cache[key])
        return None

    def _cache_put(self, key: str, value: Dict[str, Any]) -> None:
        self.cache[key] = copy.deepcopy(value)
        self.cache_order.append(key)
        while len(self.cache_order) > self.cache_size:
            old = self.cache_order.pop(0)
            self.cache.pop(old, None)

    def _solid_combined_error(self, metrics: Dict[str, Any]) -> float:
        root_half = float(getattr(self.cfg, "root_half", 0.62))
        rms = float(metrics.get("sdf_rms", 1e9))
        vol = float(metrics.get("volume_rms", rms))
        sign_err = float(metrics.get("sign_mismatch_rate", 0.0))
        return rms + 0.30 * vol + 0.22 * max(root_half, 0.1) * sign_err

    def _should_promote_stage2(self, metrics: Dict[str, Any]) -> bool:
        rms = float(metrics.get("sdf_rms", 1e9))
        vol = float(metrics.get("volume_rms", rms))
        sign_err = float(metrics.get("sign_mismatch_rate", 0.0))
        maxe = float(metrics.get("surface_max", metrics.get("sdf_max", 1e9)))
        target = max(float(getattr(self.cfg, "error_target", 0.01)), 1e-5)
        # Reject candidates that only fit the visible shell while badly corrupting solid volume.
        if sign_err > 0.18 and rms > target * 2.5:
            return False
        if vol > max(0.18, target * 8.0) and rms > target * 2.0:
            return False
        combined = self._solid_combined_error(metrics)
        # Promotion uses generous confidence margins plus compressibility/primitive simplicity
        # so unusually compact candidates are not unfairly eliminated by cheap proxies.
        if combined <= target * 3.2 or (maxe <= target * 4.0 and sign_err <= 0.05):
            return True
        generous = max(0.12, target * 8.0)
        if int(metrics.get("primitives", 999)) <= 4 and combined <= generous and sign_err <= 0.10:
            return True
        if int(metrics.get("serialized_bytes", 10 ** 12)) <= 2048 and combined <= generous and sign_err <= 0.10:
            return True
        return combined <= max(0.08, target * 6.0) and sign_err <= 0.12

    def _should_promote_stage3(self, metrics: Dict[str, Any]) -> bool:
        rms = float(metrics.get("sdf_rms", 1e9))
        vol = float(metrics.get("volume_rms", rms))
        sign_err = float(metrics.get("sign_mismatch_rate", 0.0))
        target = max(float(getattr(self.cfg, "error_target", 0.01)), 1e-5)
        if sign_err > 0.12 and rms > target * 1.5:
            return False
        combined = self._solid_combined_error(metrics)
        if combined <= max(target * 2.2, 0.06):
            return True
        if int(metrics.get("primitives", 999)) <= 3 and combined <= max(0.15, target * 6.0) and sign_err <= 0.08:
            return True
        return False

    def evaluate_stage(self, ind: Any, stage: int, compute_normal: Optional[bool] = None,
                       topology: Optional[bool] = None, lods: Optional[bool] = None,
                       force: bool = False) -> Dict[str, Any]:
        from ..evolution import evaluate_metrics, model_stats, compute_objectives, weighted_fitness
        from .lod import evaluate_lods
        stage = int(stage)
        ds = self.stage_datasets.get(stage, self.dataset)
        do_normal = bool(compute_normal) if compute_normal is not None else (stage >= 2)
        do_topo = bool(topology) if topology is not None else (stage >= 3 and bool(getattr(self.cfg, "topology_loss", False)))
        do_lods = bool(lods) if lods is not None else (stage >= 3 and bool(getattr(self.cfg, "optimize_lods", False)))
        key = candidate_eval_key(ind, ds, stage, self.cfg, do_normal, do_topo, do_lods)
        if not force:
            cached = self._cache_get(key)
            if cached is not None:
                cached["evaluation_stage"] = stage
                cached["from_cache"] = True
                return cached
        t0 = time.perf_counter()
        model = ind.to_model(self.cfg)
        raw_metrics = evaluate_metrics(model, ds, terms=2, compute_normal=do_normal)
        q_model = None
        q_metrics = raw_metrics
        if bool(getattr(self.cfg, "quantization_aware", True)):
            from .evaluation import quantized_copy as _qcopy
            q_model = _qcopy(model, int(getattr(self.cfg, "quant_bits", 16)))
            q_metrics = evaluate_metrics(q_model, ds, terms=2, compute_normal=do_normal)
        chosen = q_metrics if q_model is not None else raw_metrics
        metrics: Dict[str, Any] = {**chosen}
        metrics["sdf_rms_unquantized"] = float(raw_metrics["sdf_rms"])
        metrics["surface_rms_unquantized"] = float(raw_metrics["surface_rms"])
        if q_model is not None:
            metrics["quantization_sdf_error"] = float(abs(chosen["sdf_rms"] - raw_metrics["sdf_rms"]))
            metrics["quantization_max_pred_delta"] = float(np.max(np.abs(
                np.asarray(q_model.evaluate(np.asarray(ds["pos"][:min(96, len(ds["pos"]))], dtype=np.float64), terms=2), dtype=np.float64) -
                np.asarray(model.evaluate(np.asarray(ds["pos"][:min(96, len(ds["pos"]))], dtype=np.float64), terms=2), dtype=np.float64))))
        else:
            metrics["quantization_sdf_error"] = 0.0
            metrics["quantization_max_pred_delta"] = 0.0
        # Exact compiled serialized bytes on the evaluated (possibly quantized) model.
        target_model = q_model if q_model is not None else model
        sizes = exact_model_sizes(target_model)
        stats = model_stats(target_model)
        # Override estimated sizes with exact compiled measurements.
        stats.update({"serialized_bytes": int(sizes["min_nevs_bytes"]),
                      "memory_bytes": int(sizes["min_nevs_bytes"]),
                      "fldd_bytes": int(sizes["fldd_bytes"]),
                      "fldd_words": int(sizes["fldd_words"]),
                      "core_bytes": int(sizes["core_bytes"]),
                      "flld_valid": bool(sizes["flld_valid"]),
                      "flld_error": sizes["flld_error"]})
        if do_topo:
            try:
                topo = topology_diagnostics(target_model, ds, root_half=float(getattr(self.cfg, "root_half", 0.62)),
                                             grid_res=int(getattr(self.cfg, "topology_grid_res", 12)))
                metrics.update({f"topology_{k}": v for k, v in topo.items() if k not in ("certified",)})
                metrics["topology_discrepancy"] = float(topo.get("topology_discrepancy", 0.0))
                metrics["topology_proxy"] = float(topo.get("topology_discrepancy", 0.0))
            except Exception as exc:
                metrics["topology_error"] = str(exc)
        if do_lods:
            try:
                lods_info = evaluate_lods(target_model, ds, getattr(self.cfg, "max_lods", 5),
                                          weights=getattr(self.cfg, "lod_weights", None),
                                          compute_normal=do_normal)
                metrics["lod_metrics"] = lods_info["lods"]
                metrics["lod_weighted_error"] = float(lods_info["weighted_error"])
                metrics["lod_transition_rms"] = float(lods_info["transition_rms"])
                metrics["lod_bytes"] = lods_info["bytes_per_lod"]
            except Exception as exc:
                metrics["lod_error"] = str(exc)
        # Objective vector + scalar fitness must be recomputed against the exact stats.
        raw_obj, norm_obj = compute_objectives(metrics, stats, self.cfg)
        metrics.update({k: v for k, v in stats.items() if k not in metrics})
        result = {"metrics": metrics, "stats": stats, "objectives_raw": raw_obj,
                  "objectives": norm_obj, "evaluation_stage": stage,
                  "promoted": stage >= 3, "from_cache": False,
                  "wall_time_sec": time.perf_counter() - t0,
                  "reference_queries": int(len(ds["pos"])) * (3 if do_normal else 1)}
        self.stats["evaluations"] += 1
        self.stats[f"stage{stage}"] += 1
        self.stats["reference_queries"] += result["reference_queries"]
        self.stats["wall_time_sec"] += result["wall_time_sec"]
        if not force:
            self._cache_put(key, result)
        return result

    def evaluate(self, ind: Any, compute_normal: Optional[bool] = None,
                 topology: Optional[bool] = None, lods: Optional[bool] = None,
                 force_stage: Optional[int] = None) -> Dict[str, Any]:
        if force_stage is not None:
            return self.evaluate_stage(ind, int(force_stage), compute_normal, topology, lods, force=True)
        s1 = self.evaluate_stage(ind, 1, compute_normal=False, topology=False, lods=False)
        if not self._should_promote_stage2(s1["metrics"]):
            self.stats["early_rejected"] += 1
            s1["promoted"] = False
            s1["final_stage"] = 1
            return s1
        self.stats["promoted_stage2"] += 1
        s2 = self.evaluate_stage(ind, 2, compute_normal=compute_normal, topology=False, lods=False)
        if not self._should_promote_stage3(s2["metrics"]):
            self.stats["early_rejected"] += 1
            s2["promoted"] = False
            s2["final_stage"] = 2
            return s2
        self.stats["promoted_stage3"] += 1
        s3 = self.evaluate_stage(ind, 3, compute_normal=compute_normal, topology=topology, lods=lods)
        s3["promoted"] = True
        s3["final_stage"] = 3
        return s3

    def evaluate_population(self, pop: Sequence[Any]) -> None:
        """Staged population evaluation: cheap screen, promotion, exact evaluation."""
        if not pop:
            return
        n = len(pop)
        stage1 = [self.evaluate_stage(ind, 1, compute_normal=False, topology=False, lods=False) for ind in pop]
        for ind, res in zip(pop, stage1):
            self._apply_result(ind, res)
        # Promote a quality fraction plus Pareto-wide extremes (accuracy, size, cost, simplicity)
        # so compact or low-cost candidates are not discarded by an accuracy-only threshold.
        k = max(1, int(math.ceil(self.promote_fraction * n)))
        promoted = set(range(min(k, n)))
        order_acc = sorted(range(n), key=lambda i: stage1[i]["metrics"].get("sdf_rms", 1e9))
        order_size = sorted(range(n), key=lambda i: stage1[i]["metrics"].get("serialized_bytes", 1e18))
        order_cost = sorted(range(n), key=lambda i: stage1[i]["metrics"].get("gpu_eval_cost", 1e18))
        order_simple = sorted(range(n), key=lambda i: stage1[i]["metrics"].get("primitives", 1e9))
        for order in (order_acc, order_size, order_cost, order_simple):
            promoted.update(order[:max(1, k // 2)])
        for i, ind in enumerate(pop):
            if i not in promoted and not self._should_promote_stage2(stage1[i]["metrics"]):
                self.stats["early_rejected"] += 1
                ind.metrics["multifidelity_stage"] = 1
                continue
            self.stats["promoted_stage2"] += 1
            r2 = self.evaluate_stage(ind, 2, compute_normal=False, topology=False, lods=False)
            if not ind.objectives.size or r2["metrics"].get("sdf_rms", 1e9) < float(ind.metrics.get("sdf_rms", 1e9)) * 1.2:
                self._apply_result(ind, r2)
            ind.metrics["multifidelity_stage"] = 2
        # Stage 3: promote top half by stage-2 error plus smallest/cost-effective candidates.
        order_acc2 = sorted(range(n), key=lambda i: pop[i].metrics.get("sdf_rms", 1e9))
        order_size2 = sorted(range(n), key=lambda i: pop[i].metrics.get("serialized_bytes", 1e18))
        order_cost2 = sorted(range(n), key=lambda i: pop[i].metrics.get("gpu_eval_cost", 1e18))
        k3 = max(1, int(math.ceil(min(0.5, self.promote_fraction) * n)))
        finalists = set(order_acc2[:k3]) | set(order_size2[:max(1, k3 // 2)]) | set(order_cost2[:max(1, k3 // 2)])
        for i in finalists:
            ind = pop[i]
            r3 = self.evaluate_stage(ind, 3, compute_normal=True,
                                     topology=bool(getattr(self.cfg, "topology_loss", False)),
                                     lods=bool(getattr(self.cfg, "optimize_lods", False)))
            self.stats["promoted_stage3"] += 1
            self._apply_result(ind, r3)
            ind.metrics["multifidelity_stage"] = 3
            ind.metrics["promoted"] = True

    def _apply_result(self, ind: Any, res: Dict[str, Any]) -> None:
        from ..evolution import weighted_fitness
        metrics = res["metrics"]
        # Carry forward existing non-evaluator metadata keys (candidate counts etc.) if any.
        preserve = {k: v for k, v in ind.metrics.items() if k in (
            "candidate_count", "population_size", "generations_completed", "training_time_sec",
            "neural_guidance_delta", "error_map_max", "uid", "parent_uids", "mutation")}
        ind.metrics = {**preserve, **metrics}
        ind.objectives_raw = np.asarray(res["objectives_raw"], dtype=np.float64)
        ind.objectives = np.asarray(res["objectives"], dtype=np.float64)
        ind.scalar_fitness = weighted_fitness(ind, self.cfg)
        ind.metrics["evaluation_stage"] = int(res.get("evaluation_stage", 1))
