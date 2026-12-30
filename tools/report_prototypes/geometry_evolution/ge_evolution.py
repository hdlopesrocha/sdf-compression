#!/usr/bin/env python3
"""Resource-bounded multiobjective evolutionary algorithm discovery engine
(NSGA-II-style constrained Pareto selection, novelty/QD archives, knowledge
transfer, counterexample-guided mutation, offline neural proposals and
explicit resource accounting) for Prompt 16."""
from __future__ import annotations

import copy
import hashlib
import math
import resource
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import ge_operations as ops
import ge_genome as gg

OBJECTIVE_NAMES = ("bytes", "error_rms", "decode_ms", "gpu_ms", "memory_bytes", "complexity")
REFERENCE_RAW_GRID_BYTES = 24 ** 3 * 4  # 55,296 bytes: raw float32 N=24 grid payload


@dataclass
class SearchBudget:
    max_candidates: int = 160
    max_generations: int = 8
    max_wall_sec: float = 90.0
    max_population: int = 18
    max_nodes: int = 14
    max_shape_evals: int = 2400
    used_candidates: int = 0
    used_generations: int = 0
    used_shape_evals: int = 0
    elapsed_sec: float = 0.0
    start_time: float = 0.0

    def start(self):
        self.start_time = time.perf_counter()
        self.used_candidates = 0; self.used_generations = 0; self.used_shape_evals = 0; self.elapsed_sec = 0.0

    def tick(self):
        self.elapsed_sec = time.perf_counter() - self.start_time

    def can_continue(self) -> bool:
        self.tick()
        return (self.used_candidates < self.max_candidates and
                self.elapsed_sec < self.max_wall_sec and
                self.used_shape_evals < self.max_shape_evals)

    def as_dict(self) -> Dict[str, Any]:
        self.tick()
        return {"max_candidates": self.max_candidates, "max_generations": self.max_generations,
                "max_wall_sec": self.max_wall_sec, "max_population": self.max_population,
                "max_shape_evals": self.max_shape_evals, "used_candidates": self.used_candidates,
                "used_generations": self.used_generations, "used_shape_evals": self.used_shape_evals,
                "elapsed_sec": self.elapsed_sec,
                "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0}


def compact_full_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    keys = ["surface_rms", "surface_max", "surface_mean", "surface_p95", "coverage_fraction",
            "normal_mean_deg", "normal_p95_deg", "normal_max_deg",
            "curvature_proxy_mean_abs_error", "curvature_proxy_ref_mean",
            "field_rmse", "field_max", "field_mae", "sign_mismatch_fraction",
            "sign_mismatch_all", "occupancy_iou", "components", "components_ref",
            "components_match", "cavities", "cavities_ref", "cavities_match",
            "topology_exact", "thin_feature_recall", "cpu_eval_us_per_point",
            "target_rms", "target_max", "target_passed", "passed_rms", "passed_max",
            "nonfinite_surface_points"]
    out = {k: m.get(k) for k in keys if k in m}
    try:
        out["distortions"] = ops.me.distortion_vector(m)
    except Exception:
        pass
    return out


def _gpu_units(model: ops.BaseModel) -> float:
    if isinstance(model, ops.GridModel):
        enc = model.layout.get("encoding", "fp32")
        if enc == "fp32":
            fmt = 1.0
        elif enc == "fp16":
            fmt = 0.9
        elif enc == "bits":
            b = int(model.layout.get("bits", 8))
            fmt = {4: 4.5, 6: 2.7, 8: 1.9, 12: 1.45, 16: 1.15}.get(b, 1.9)
        elif enc == "adaptive":
            fmt = 2.2
        else:
            fmt = 1.2
        nfac = (model.N / 24.0) ** 1.2
        return float(fmt * nfac)
    if isinstance(model, ops.VectorModel):
        if model.kind == "poly":
            return 0.28 + 0.012 * len(model.values)
        if model.kind == "fourier":
            return 0.45 + 0.018 * len(model.values)
        if model.kind == "rbf":
            return 0.32 + 0.045 * int(model.kind_meta.get("n", 1))
        if model.kind == "local_taylor":
            cells = int(model.kind_meta.get("cells", 2))
            return 0.42 + 0.16 * cells ** 3
        return 0.5
    if isinstance(model, ops.ProceduralModel):
        return 0.65 + 0.18 * max(len(model.prog.nodes), 1)
    if isinstance(model, ops.ResidualGridModel):
        return _gpu_units(model.child) + _gpu_units(model.residual)
    if isinstance(model, ops.ResidualSparseModel):
        return _gpu_units(model.child) + 0.9 * (model.N / 24.0) ** 1.2 + 0.002 * len(model.indices)
    if isinstance(model, ops.HierarchicalDetailModel):
        return _gpu_units(model.child) + sum(_gpu_units(lv) for lv in model.levels)
    if isinstance(model, ops.LocalResidualPolyModel):
        return _gpu_units(model.child) + 0.55 + 0.05 * model.cells ** 3
    if isinstance(model, ops.DictionaryModel):
        return 2.8 * (model.N / 24.0) ** 1.2
    if isinstance(model, ops.EntropyModel):
        return _gpu_units(model.child) * 0.98
    if isinstance(model, ops.BlendModel):
        return _gpu_units(model.a) + _gpu_units(model.b)
    return 1.0


class EvaluationEngine:
    """Cached candidate evaluation producing the six objectives and constraints."""
    def __init__(self, ctx: ops.GEContext, gpu_anchor_ms: Optional[Dict[str, float]] = None):
        self.ctx = ctx
        self.metric_cache: Dict[Tuple[str, str, str, bool], Dict[str, Any]] = {}
        self.serial_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.query_cache: Dict[Tuple[str, str], float] = {}
        self.eval_cache: Dict[Tuple[str, Tuple[str, ...], str, bool], Dict[str, Any]] = {}
        self.gpu_anchor_ms = dict(gpu_anchor_ms or {"fp32": 0.0853, "fp16": 0.0719, "int8": 0.1645, "int4": 0.4477})
        self.gpu_unit_ms = float(self.gpu_anchor_ms.get("fp32", 0.0853))
        self.total_compiles = 0
        self.total_metric_calls = 0

    def model_gpu_ms(self, model: ops.BaseModel) -> float:
        return float(_gpu_units(model) * self.gpu_unit_ms)

    def _shape_model_data(self, shape: str, model: ops.BaseModel, part: str, fast: bool) -> Dict[str, Any]:
        split = self.ctx.get_split(shape)
        mk = model.structure_key()
        skey = (shape, mk)
        if skey in self.serial_cache:
            ser = self.serial_cache[skey]
        else:
            ser_raw = ops.serialize_container(model, shape, "candidate")
            t0 = time.perf_counter()
            hdr, dec = ops.decode_container(ser_raw["raw"])
            dec_sec = time.perf_counter() - t0
            P = np.random.default_rng(55).uniform(-0.5, 0.5, size=(24, 3))
            f0 = model.field(P); f1 = dec.field(P)
            diff = float(np.max(np.abs(f0 - f1))) if np.all(np.isfinite(f1)) else float("inf")
            ser = {"raw_bytes": ser_raw["raw_bytes"], "zlib_bytes": ser_raw["zlib_bytes"],
                   "header_bytes": ser_raw["header_bytes"], "payload_bytes": ser_raw["payload_bytes"],
                   "model_header_bytes": ser_raw.get("model_header_bytes", 0),
                   "decode_ms": dec_sec * 1000.0, "decode_max_abs_diff": diff,
                   "sha256": ser_raw["sha256"], "memory_bytes": model.memory_bytes(),
                   "complexity": model.complexity(), "gpu_ms": self.model_gpu_ms(model)}
            self.serial_cache[skey] = ser
        qkey = (shape, mk)
        if qkey in self.query_cache:
            query_us = self.query_cache[qkey]
        else:
            sp = split[part]
            P = np.asarray(sp["P"], dtype=np.float64)[:96]
            if len(P) < 8:
                P = np.asarray(sp["surface_P"], dtype=np.float64)[:64]
            model.field(P[:2])
            ts = []
            for _ in range(3):
                t0 = time.perf_counter(); model.field(P); ts.append((time.perf_counter() - t0) * 1e6 / max(len(P), 1))
            query_us = float(np.median(ts))
            self.query_cache[qkey] = query_us
        mkey = (shape, mk, part, fast)
        if mkey in self.metric_cache:
            met = self.metric_cache[mkey]
        else:
            self.total_metric_calls += 1
            if fast:
                met = ops.fast_metrics(model, split, part=part, sample=64)
            else:
                raw_m = ops.me.evaluate_field_fn(model.field, split, part=part, full=True, timing=True)
                met = compact_full_metrics(raw_m)
            self.metric_cache[mkey] = met
        return {"shape": shape, "serialized": {k: v for k, v in ser.items()},
                "metrics": met, "cpu_query_us_per_point": query_us,
                "memory_bytes": model.memory_bytes(), "complexity": model.complexity(),
                "gpu_ms": self.model_gpu_ms(model), "decode_ms": ser["decode_ms"]}

    def evaluate(self, genome: gg.Genome, shapes: Sequence[str], part: str = "val",
                 fast: bool = True, budget: Optional[SearchBudget] = None) -> Dict[str, Any]:
        genome.validate()
        sig = genome.signature()
        ck = (sig, tuple(shapes), part, fast)
        if ck in self.eval_cache:
            return self.eval_cache[ck]
        per_shape = []
        for sh in shapes:
            model = gg.compile_genome(self.ctx, genome, sh)
            self.total_compiles += 1
            per_shape.append(self._shape_model_data(sh, model, part, fast))
        if budget is not None:
            budget.used_candidates += 1
            budget.used_shape_evals += len(shapes)
        n = max(len(per_shape), 1)
        def avg(key_fn):
            return float(np.mean([key_fn(x) for x in per_shape]))
        if fast:
            rms = avg(lambda x: x["metrics"]["surface_rms"])
            smax = avg(lambda x: x["metrics"]["surface_max"])
            sign = avg(lambda x: x["metrics"]["sign_mismatch"])
            topo_ok = None; thin = None; normal = None
            field_rmse = avg(lambda x: x["metrics"]["field_rmse"])
        else:
            rms = avg(lambda x: x["metrics"]["surface_rms"] if x["metrics"].get("surface_rms") is not None else 1.0)
            smax = avg(lambda x: x["metrics"]["surface_max"] if x["metrics"].get("surface_max") is not None else 1.0)
            sign = avg(lambda x: x["metrics"].get("sign_mismatch_fraction", 0.0) or 0.0)
            topo_ok = float(np.mean([1.0 if x["metrics"].get("topology_exact") else 0.0 for x in per_shape]))
            thin = avg(lambda x: x["metrics"].get("thin_feature_recall", 1.0) if x["metrics"].get("thin_feature_recall") is not None else 1.0)
            normal = avg(lambda x: x["metrics"].get("normal_mean_deg", 0.0) or 0.0)
            field_rmse = avg(lambda x: x["metrics"].get("field_rmse", 0.0) or 0.0)
        mean_bytes = avg(lambda x: x["serialized"]["raw_bytes"])
        mean_decode = avg(lambda x: x["decode_ms"])
        mean_query = avg(lambda x: x["cpu_query_us_per_point"])
        mean_gpu = avg(lambda x: x["gpu_ms"])
        mean_memory = avg(lambda x: x["memory_bytes"])
        mean_complexity = avg(lambda x: x["complexity"])
        # objective tuple order fixed by OBJECTIVE_NAMES
        objectives = [mean_bytes, rms, mean_decode, mean_gpu, mean_memory, mean_complexity]
        # constraints for search: aggregate geometric error/sign acceptance
        rms_limit, max_limit, sign_limit = 0.025, 0.09, 0.02
        violation = (max(0.0, rms - rms_limit) / rms_limit +
                     max(0.0, smax - max_limit) / max_limit +
                     max(0.0, sign - sign_limit) / sign_limit)
        feasible = bool(violation <= 1e-12)
        max_abs_decode_diff = max([x["serialized"]["decode_max_abs_diff"] for x in per_shape] + [0.0])
        out = {
            "genome_signature": sig, "shapes": list(shapes), "part": part, "fast": fast,
            "per_shape": per_shape,
            "objectives": objectives,
            "objectives_named": dict(zip(OBJECTIVE_NAMES, objectives)),
            "bytes": mean_bytes, "zlib_bytes": avg(lambda x: x["serialized"]["zlib_bytes"]),
            "compression_ratio": mean_bytes / REFERENCE_RAW_GRID_BYTES,
            "surface_rms": rms, "surface_max": smax, "sign_mismatch": sign,
            "field_rmse": field_rmse, "topology_exact_fraction": topo_ok,
            "thin_feature_recall": thin, "normal_mean_deg": normal,
            "decode_ms": mean_decode, "cpu_query_us_per_point": mean_query,
            "gpu_ms_surrogate": mean_gpu, "memory_bytes": mean_memory, "complexity": mean_complexity,
            "decode_max_abs_diff": max_abs_decode_diff,
            "feasible": feasible, "violation": float(violation),
            "rms_limit": rms_limit, "max_limit": max_limit, "sign_limit": sign_limit,
        }
        self.eval_cache[ck] = out
        return out


def fast_nondominated_sort(population: List[Dict[str, Any]], objectives: Callable[[Dict[str, Any]], np.ndarray]) -> List[List[int]]:
    n = len(population)
    obj = [np.asarray(objectives(ind), dtype=float) for ind in population]
    def dominates(i: int, j: int) -> bool:
        pi, pj = population[i], population[j]
        fi, fj = pi.get("feasible", True), pj.get("feasible", True)
        if fi != fj:
            return fi and not fj
        if not fi and not fj:
            return pi.get("violation", 0.0) < pj.get("violation", 0.0) - 1e-12
        oi, oj = obj[i], obj[j]
        not_worse = np.all(oi <= oj + 1e-12)
        strictly = np.any(oi < oj - 1e-12)
        return bool(not_worse and strictly)
    S = [[] for _ in range(n)]
    n_dom = [0] * n
    fronts = [[]]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if dominates(i, j):
                S[i].append(j)
            elif dominates(j, i):
                n_dom[i] += 1
        if n_dom[i] == 0:
            fronts[0].append(i)
    k = 0
    while k < len(fronts) and fronts[k]:
        next_front = []
        for i in fronts[k]:
            for j in S[i]:
                n_dom[j] -= 1
                if n_dom[j] == 0:
                    next_front.append(j)
        k += 1
        if next_front:
            fronts.append(next_front)
    return [f for f in fronts if f]


def crowding_distances(population: List[Dict[str, Any]], front: List[int],
                       objectives: Callable[[Dict[str, Any]], np.ndarray]) -> Dict[int, float]:
    if not front:
        return {}
    obj = {i: np.asarray(objectives(population[i]), dtype=float) for i in front}
    m = len(next(iter(obj.values())))
    dist = {i: 0.0 for i in front}
    for k in range(m):
        order = sorted(front, key=lambda i: obj[i][k])
        lo = obj[order[0]][k]; hi = obj[order[-1]][k]
        if hi - lo < 1e-12:
            continue
        dist[order[0]] = float("inf"); dist[order[-1]] = float("inf")
        for idx in range(1, len(order) - 1):
            dist[order[idx]] += (obj[order[idx + 1]][k] - obj[order[idx - 1]][k]) / (hi - lo)
    return dist


def approximate_hypervolume(population: List[Dict[str, Any]], ref: Sequence[float], seed: int = 42,
                            samples: int = 4000) -> float:
    """Monte Carlo normalized hypervolume (fraction of reference box dominated)
    over feasible (or least-violating) objective vectors."""
    if not population:
        return 0.0
    obj = np.array([p["objectives"] for p in population], dtype=float)
    ref = np.asarray(ref, dtype=float)
    # normalize objectives to [0,1] relative to [0, ref]; clip
    norm = np.clip(obj / np.maximum(ref, 1e-12), 0.0, 1.0)
    rng = np.random.default_rng(seed)
    pts = rng.random((samples, len(ref)))
    dominated = np.zeros(samples, dtype=bool)
    for v in norm:
        dominated |= np.all(pts >= v, axis=1)
    return float(np.mean(dominated))


class NeuralProposalModel:
    """Small NumPy MLP regressor trained offline on evaluated candidates to
    rank candidate proposals; never serialized into algorithms or runtime."""
    def __init__(self, n_in: int, n_hidden: int = 16, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(scale=math.sqrt(2.0 / max(n_in, 1)), size=(n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(scale=math.sqrt(2.0 / n_hidden), size=(n_hidden, 1))
        self.b2 = np.zeros(1)
        self.mean = np.zeros(n_in); self.std = np.ones(n_in)

    def _norm(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean[None, :]) / self.std[None, :]

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        z = np.maximum(self._norm(X) @ self.W1 + self.b1, 0.0)
        return (z @ self.W2 + self.b2).reshape(-1)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 120, lr: float = 0.03, seed: int = 0) -> None:
        X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.float64).reshape(-1)
        self.mean = X.mean(axis=0); self.std = X.std(axis=0); self.std[self.std < 1e-6] = 1.0
        Xn = self._norm(X)
        y = (y - y.mean()) / max(y.std(), 1e-6)
        n = len(y)
        rng = np.random.default_rng(seed)
        for ep in range(epochs):
            idx = rng.permutation(n)
            for start in range(0, n, 16):
                bi = idx[start:start + 16]; xb = Xn[bi]; yb = y[bi]
                z = np.maximum(xb @ self.W1 + self.b1, 0.0)
                pred = (z @ self.W2 + self.b2).reshape(-1)
                diff = (pred - yb) / max(len(bi), 1)
                gW2 = z.T @ diff[:, None]; gb2 = np.array([diff.sum()])
                dz = (diff[:, None] @ self.W2.T) * (z > 0.0)
                gW1 = xb.T @ dz; gb1 = dz.sum(axis=0)
                self.W1 -= lr * gW1; self.b1 -= lr * gb1
                self.W2 -= lr * gW2; self.b2 -= lr * gb2


def train_neural_guide(records: Sequence[Dict[str, Any]], seed: int = 123) -> Dict[str, Any]:
    """Train offline proposal scorer from evaluated pilot genomes."""
    if len(records) < 12:
        return {"ok": False, "reason": "too few pilot records", "train_size": len(records)}
    X = np.stack([gg.structural_features(r["genome"]) for r in records])
    # quality score to minimize: normalized bytes + weighted error/violation
    y = np.array([r["score"] for r in records], dtype=np.float64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(records))
    ntr = max(8, int(0.75 * len(records)))
    tr, te = perm[:ntr], perm[ntr:]
    model = NeuralProposalModel(X.shape[1], n_hidden=16, seed=seed + 1)
    model.fit(X[tr], y[tr], epochs=160, lr=0.03, seed=seed + 2)
    pred_tr = model.predict(X[tr]); pred_te = model.predict(X[te])
    def corr(a, b):
        if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])
    # top-k selection improvement: lower predicted k half vs random
    k = max(1, len(te) // 2)
    pred_order = np.argsort(pred_te)[:k]
    true_order = np.argsort(y[te])[:k]
    pred_mean = float(np.mean(y[te][pred_order]))
    random_mean = float(np.mean(y[te]))
    oracle_mean = float(np.mean(y[te][true_order]))
    return {
        "ok": True, "model": model, "train_size": int(len(tr)), "test_size": int(len(te)),
        "corr_train": corr(pred_tr, y[tr]), "corr_test": corr(pred_te, y[te]),
        "test_pred_topk_mean": pred_mean, "test_random_mean": random_mean,
        "test_oracle_topk_mean": oracle_mean,
        "selection_gain": float((random_mean - pred_mean) / max(abs(random_mean), 1e-12)),
        "params": int(model.W1.size + model.b1.size + model.W2.size + model.b2.size),
    }


def candidate_score(eval_res: Dict[str, Any]) -> float:
    return float(math.log(max(eval_res["bytes"], 1.0) / REFERENCE_RAW_GRID_BYTES)
                 + 6.0 * eval_res["surface_rms"] + 2.0 * eval_res["surface_max"]
                 + 0.25 * eval_res["sign_mismatch"] + 0.8 * eval_res["violation"])


def diagnose_failure(eval_res: Dict[str, Any]) -> List[str]:
    modes = []
    if eval_res.get("decode_max_abs_diff", 0.0) > 1e-4 or any(x["metrics"].get("nonfinite", 0) for x in eval_res.get("per_shape", [])):
        modes.append("nonfinite_or_decode_mismatch")
    if eval_res.get("violation", 0.0) > 0.0:
        if eval_res.get("surface_rms", 0.0) > eval_res.get("rms_limit", 0.025):
            modes.append("geometric_rms")
        if eval_res.get("surface_max", 0.0) > eval_res.get("max_limit", 0.09):
            modes.append("geometric_max")
        if eval_res.get("sign_mismatch", 0.0) > eval_res.get("sign_limit", 0.02):
            modes.append("sign_mismatch")
        if eval_res.get("topology_exact_fraction") is not None and eval_res["topology_exact_fraction"] < 1.0:
            modes.append("topology")
        if eval_res.get("thin_feature_recall") is not None and eval_res["thin_feature_recall"] < 0.95:
            modes.append("thin_feature")
        if eval_res.get("normal_mean_deg") is not None and eval_res["normal_mean_deg"] > 20.0:
            modes.append("normal_instability")
    if eval_res.get("bytes", 0.0) > 25000:
        modes.append("large_serialization")
    if eval_res.get("gpu_ms_surrogate", 0.0) > 0.25:
        modes.append("gpu_cost")
    if not modes:
        modes.append("feasible_or_minor_degradation")
    return modes


def counterexample_mutation(genome: gg.Genome, eval_res: Dict[str, Any], rng: np.random.Generator,
                            allowed_ops: Optional[Sequence[str]] = None) -> Optional[gg.Genome]:
    """CEGIS-style targeted mutation using diagnosed failure modes."""
    modes = diagnose_failure(eval_res)
    g = genome.clone().prune_renumber()
    nm = g.node_map(); types = g.types()
    def can(op: str) -> bool:
        return allowed_ops is None or op in allowed_ops
    try:
        if any(m in modes for m in ("geometric_rms", "geometric_max", "sign_mismatch", "topology", "thin_feature", "normal_instability", "nonfinite_or_decode_mismatch")):
            # strengthen correction: add or increase residual/local polynomial/grid resolution
            res_nodes = [n for n in g.nodes if n.op in ("residual_grid", "residual_sparse", "local_residual_poly", "hierarchical_detail")]
            if res_nodes and rng.random() < 0.6:
                node = res_nodes[int(rng.integers(0, len(res_nodes)))]
                cs = gg.param_combos(node.op)
                # pick higher budget/lower threshold/bigger bits where possible
                def quality(p):
                    q = 0.0
                    for k in ("N", "bits", "min_bits", "max_bits", "fine", "coarse", "cells"):
                        if k in p: q += float(p[k])
                    if "threshold" in p: q -= float(p["threshold"]) * 1000
                    return q
                best = max(cs, key=quality)
                if rng.random() < 0.5:
                    node.params = dict(best)
                else:
                    alt = [p for p in cs if quality(p) >= quality(node.params) and p != node.params]
                    if alt:
                        node.params = dict(alt[int(rng.integers(0, len(alt)))])
                g.meta["cegis_mode"] = "+".join(modes)
                g = g.prune_renumber(); g.validate(); return g
            # add residual op compatible with root type
            root_t = types[g.root]
            cands = []
            if can("residual_grid"):
                cands.append(("residual_grid", {"N": 16, "bits": 8, "block": 4}))
            if can("local_residual_poly"):
                cands.append(("local_residual_poly", {"cells": 2, "degree": 2, "bits": 8}))
            if can("hierarchical_detail"):
                cands.append(("hierarchical_detail", {"coarse": 8, "fine": 16, "bits": 8}))
            if cands:
                op, p = cands[int(rng.integers(0, len(cands)))]
                nid = max(n.id for n in g.nodes) + 1
                g.nodes.append(gg.GNode(nid, op, [g.root], p))
                g.root = nid
                g.meta["cegis_mode"] = "+".join(modes)
                g = g.prune_renumber(); g.validate(); return g
        if "large_serialization" in modes:
            root_t = types[g.root]
            if root_t == "grid" and can("quantize_grid"):
                nid = max(n.id for n in g.nodes) + 1
                g.nodes.append(gg.GNode(nid, "quantize_grid", [g.root], {"bits": 8, "block": 4}))
                g.root = nid
                g.meta["cegis_mode"] = "+".join(modes)
                g = g.prune_renumber(); g.validate(); return g
            if can("entropy_codec"):
                nid = max(n.id for n in g.nodes) + 1
                g.nodes.append(gg.GNode(nid, "entropy_codec", [g.root], {"method": "zlib"}))
                g.root = nid
                g.meta["cegis_mode"] = "+".join(modes)
                g = g.prune_renumber(); g.validate(); return g
        if "gpu_cost" in modes:
            # switch expensive structures/layouts to lower GPU-cost formats
            if can("gpu_pack"):
                gp = [n for n in g.nodes if n.op == "gpu_pack"]
                if gp:
                    gp[0].params = {"format": "fp16"}
                    g.meta["cegis_mode"] = "+".join(modes)
                    g = g.prune_renumber(); g.validate(); return g
            root_t = types[g.root]
            if root_t == "grid" and can("gpu_pack"):
                nid = max(n.id for n in g.nodes) + 1
                g.nodes.append(gg.GNode(nid, "gpu_pack", [g.root], {"format": "fp16"}))
                g.root = nid
                g.meta["cegis_mode"] = "+".join(modes)
                g = g.prune_renumber(); g.validate(); return g
        return None
    except Exception:
        return None


@dataclass
class EvolutionConfig:
    name: str = "evolution"
    population_size: int = 16
    generations: int = 7
    seed: int = 20261230
    eval_shapes: List[str] = field(default_factory=lambda: ["sphere", "rabbit", "aircraft_assembly", "repeated_architecture", "rotational_ring6", "high_curvature_ripple"])
    max_candidates: int = 150
    max_wall_sec: float = 60.0
    max_nodes: int = 14
    use_novelty: bool = True
    use_transfer: bool = True
    use_composition: bool = True
    use_cegis: bool = True
    use_neural: bool = True
    objective_mode: str = "multi"  # multi | bytes | weighted
    adaptive_budget: bool = False
    random_search: bool = False
    allowed_ops: Optional[List[str]] = None
    max_full_shapes: int = 6


def _genome_from_records_stub(g: gg.Genome) -> Dict[str, Any]:
    return g.to_dict()


def run_evolution(engine: EvaluationEngine, config: EvolutionConfig,
                  initial_genomes: Optional[Sequence[gg.Genome]] = None,
                  transfer_genomes: Optional[Sequence[gg.Genome]] = None,
                  neural_guide: Optional[Dict[str, Any]] = None,
                  log: Optional[Callable[[str], None]] = None,
                  budget_override: Optional[SearchBudget] = None) -> Dict[str, Any]:
    log = log or (lambda s: None)
    rng = np.random.default_rng(config.seed)
    budget = budget_override or SearchBudget(max_candidates=config.max_candidates,
                                             max_generations=config.generations,
                                             max_wall_sec=config.max_wall_sec,
                                             max_population=config.population_size,
                                             max_nodes=config.max_nodes,
                                             max_shape_evals=config.max_candidates * max(len(config.eval_shapes), 1) * 2)
    budget.start()
    allowed_ops = config.allowed_ops
    # population structure: list of dicts {"genome","eval","score","novelty","features","origin","generation"}
    population: List[Dict[str, Any]] = []
    seen_signatures = set()
    eval_cache = engine.eval_cache

    def score_of(ev: Dict[str, Any]) -> float:
        return candidate_score(ev)

    def add_candidate(genome: gg.Genome, origin: str, generation: int, ev: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        if genome is None:
            return None
        try:
            genome.validate()
        except Exception:
            return None
        if allowed_ops is not None and any(n.op not in allowed_ops for n in genome.nodes):
            return None
        if len(genome.nodes) > config.max_nodes:
            return None
        sig = genome.signature()
        if sig in seen_signatures:
            return None
        if budget.used_candidates >= budget.max_candidates or budget.elapsed_sec >= budget.max_wall_sec:
            return None
        # adaptive multi-fidelity: screen on subset first, full only if promising
        shapes_eval = config.eval_shapes
        if config.adaptive_budget and len(shapes_eval) > 2:
            screen = shapes_eval[:2]
            ev_screen = engine.evaluate(genome, screen, part="val", fast=True, budget=budget)
            # cheap screen accept if not catastrophically worse than loose reference
            if ev_screen["bytes"] > 90000 or ev_screen["surface_rms"] > 0.35 or ev_screen["violation"] > 8.0:
                ev = ev_screen
                ev["screened_out"] = True
            else:
                ev = engine.evaluate(genome, shapes_eval, part="val", fast=True, budget=budget)
                ev["screened_out"] = False
        else:
            ev = ev if ev is not None else engine.evaluate(genome, shapes_eval, part="val", fast=True, budget=budget)
            ev["screened_out"] = False
        if ev.get("screened_out", False):
            return None
        seen_signatures.add(sig)
        ind = {"genome": genome, "eval": ev, "score": score_of(ev), "features": gg.novelty_features(genome, ev),
               "novelty": 0.0, "origin": origin, "generation": generation, "feasible": ev["feasible"],
               "violation": ev["violation"], "objectives": list(ev["objectives"])}
        return ind

    # initial seeds
    seeds: List[Tuple[gg.Genome, str]] = []
    if config.random_search:
        pass
    else:
        if initial_genomes:
            for g in initial_genomes:
                seeds.append((g, "seed_initial"))
        else:
            for g in gg.seed_genomes(rng):
                seeds.append((g, "seed_standard"))
    # transfer injection from external knowledge archive (ablation can disable)
    n_transfer = 0
    transfer_seeds: List[Tuple[gg.Genome, str]] = []
    if not config.random_search and config.use_transfer and transfer_genomes:
        for g in transfer_genomes:
            transfer_seeds.append((g, "transfer_seed"))
    # initial random genomes fill
    max_init = config.population_size if not config.random_search else min(config.population_size, 12)
    for g, origin in seeds[:3]:
        if len(population) >= max_init:
            break
        ind = add_candidate(g, origin, 0)
        if ind:
            population.append(ind)
    for g, origin in transfer_seeds:
        if len(population) >= max_init:
            break
        ind = add_candidate(g, origin, 0)
        if ind:
            n_transfer += 1
            population.append(ind)
    for g, origin in seeds[3:]:
        if len(population) >= max_init:
            break
        ind = add_candidate(g, origin, 0)
        if ind:
            population.append(ind)
    attempts = 0
    while len(population) < max_init and attempts < max_init * 8 and budget.can_continue():
        attempts += 1
        g = gg.random_genome(rng, max_len=min(4, config.max_nodes), allowed_ops=allowed_ops,
                             use_composition=config.use_composition)
        ind = add_candidate(g, "random_init" if config.random_search else "init_random", 0)
        if ind:
            population.append(ind)
    if not population:
        # fallback single source seed
        g = gg.Genome([gg.GNode(0, "source_grid", [], {"N": 24})], 0)
        population.append(add_candidate(g, "fallback", 0))

    # archives
    pareto_archive: List[Dict[str, Any]] = []
    novelty_archive: List[np.ndarray] = []
    novelty_records: List[Dict[str, Any]] = []
    qd_archive: Dict[str, Dict[str, Any]] = {}
    all_evaluated: List[Dict[str, Any]] = []

    def obj_vec(ind: Dict[str, Any]) -> np.ndarray:
        v = list(ind["objectives"])
        if config.objective_mode == "bytes":
            return np.array([ind["eval"]["bytes"] + 1e6 * ind["violation"]])
        if config.objective_mode == "weighted":
            return np.array([math.log1p(ind["eval"]["bytes"]) + 8.0 * ind["eval"]["surface_rms"] + 4.0 * ind["violation"]])
        if config.use_novelty:
            v.append(-float(ind.get("novelty", 0.0)))
        return np.asarray(v, dtype=float)

    def update_archives(new_inds: List[Dict[str, Any]]):
        nonlocal pareto_archive
        combined = pareto_archive + new_inds
        # dedupe by signature
        uniq = {}
        for ind in combined:
            uniq[ind["genome"].signature()] = ind
        pool = list(uniq.values())
        if config.objective_mode == "multi":
            fronts = fast_nondominated_sort(pool, obj_vec)
            front = fronts[0] if fronts else []
            pareto_archive = [pool[i] for i in front]
            if len(pareto_archive) > 48:
                # retain widest spread
                cd = crowding_distances(pool, front, obj_vec)
                pareto_archive = [pool[i] for i in sorted(front, key=lambda i: cd.get(i, 0.0), reverse=True)[:48]]
        else:
            # scalar archive: best 20 by scalar objective
            pool.sort(key=lambda ind: float(obj_vec(ind)[0]))
            pareto_archive = pool[:20]
        # QD archive
        for ind in new_inds:
            g = ind["genome"]
            src_tag = next((n.op for n in g.nodes if len(n.inputs) == 0), "none")
            has_res = any(n.op in ("residual_grid", "residual_sparse", "hierarchical_detail", "local_residual_poly", "blend_hybrid") for n in g.nodes)
            b = ind["eval"]["bytes"]
            e = ind["eval"]["surface_rms"]
            bb = int(np.clip(math.floor(math.log2(max(b, 1.0))), 0, 18))
            eb = int(np.clip(math.floor(math.log10(max(e, 1e-5)) * 2 + 12), 0, 20))
            key = f"{src_tag}|{'hyb' if has_res else 'single'}|{bb}|{eb}"
            if key not in qd_archive or ind["score"] < qd_archive[key]["score"]:
                qd_archive[key] = ind
        # novelty archive
        if config.use_novelty:
            for ind in new_inds:
                feat = ind["features"]
                if len(novelty_archive) >= 64:
                    # replace least novel archive member optionally
                    continue
                novelty_archive.append(feat.copy())
                novelty_records.append(ind)

    def compute_novelty(inds: List[Dict[str, Any]]) -> None:
        if not config.use_novelty:
            for ind in inds:
                ind["novelty"] = 0.0
            return
        if not novelty_archive:
            # novelty from population spread
            feats = np.stack([ind["features"] for ind in inds])
            for i, ind in enumerate(inds):
                d = np.linalg.norm(feats - feats[i][None, :], axis=1)
                d = np.sort(d)[1:6] if len(d) > 1 else np.array([0.0])
                ind["novelty"] = float(np.mean(d))
            return
        arch = np.stack(novelty_archive)
        for ind in inds:
            d = np.linalg.norm(arch - ind["features"][None, :], axis=1)
            k = min(5, len(d))
            ind["novelty"] = float(np.mean(np.sort(d)[:k])) if k else 0.0

    compute_novelty(population)
    update_archives(population)
    all_evaluated.extend(population)
    for ind in population:
        ind["score"] = score_of(ind["eval"])

    def select_parents(pop: List[Dict[str, Any]], n_sel: int) -> List[Dict[str, Any]]:
        if not pop:
            return []
        if config.objective_mode == "multi":
            fronts = fast_nondominated_sort(pop, obj_vec)
            rank = {}
            crowd = {}
            for r, fr in enumerate(fronts):
                cd = crowding_distances(pop, fr, obj_vec)
                for i in fr:
                    rank[i] = r; crowd[i] = cd.get(i, 0.0)
            def better(i, j):
                if rank.get(i, 999) != rank.get(j, 999):
                    return rank.get(i, 999) < rank.get(j, 999)
                if config.use_novelty:
                    if abs(pop[i]["novelty"] - pop[j]["novelty"]) > 1e-9:
                        return pop[i]["novelty"] > pop[j]["novelty"]
                return crowd.get(i, 0.0) > crowd.get(j, 0.0)
        else:
            order = sorted(range(len(pop)), key=lambda i: float(obj_vec(pop[i])[0]))
            rank = {i: idx for idx, i in enumerate(order)}
            crowd = {i: 0.0 for i in range(len(pop))}
            def better(i, j):
                return rank[i] < rank[j]
        parents = []
        for _ in range(n_sel):
            a = int(rng.integers(0, len(pop))); b = int(rng.integers(0, len(pop)))
            parents.append(pop[a] if better(a, b) else pop[b])
        return parents

    generation_logs = []
    # main loop
    for gen in range(1, config.generations + 1):
        budget.tick()
        if not budget.can_continue():
            break
        budget.used_generations = gen
        # elitism: keep current population (NSGA style (mu+lambda) selection later)
        offspring: List[Dict[str, Any]] = []
        n_children = max(4, int(config.population_size * 0.75))
        attempts = 0
        while len(offspring) < n_children and attempts < n_children * 12 and budget.can_continue():
            attempts += 1
            if config.random_search:
                g = gg.random_genome(rng, max_len=min(4, config.max_nodes), allowed_ops=allowed_ops,
                                     use_composition=config.use_composition)
                ind = add_candidate(g, f"random_g{gen}", gen)
                if ind:
                    offspring.append(ind)
                continue
            parents = select_parents(population, 2)
            p1, p2 = parents[0], parents[1]
            child = None
            # choose operator
            if config.use_cegis and rng.random() < 0.25:
                # pick a failing individual from population/archive
                fails = [x for x in population + pareto_archive if not x["feasible"]]
                src = fails[int(rng.integers(0, len(fails)))] if fails else p1
                child = counterexample_mutation(src["genome"], src["eval"], rng, allowed_ops=allowed_ops)
            if child is None and rng.random() < 0.35:
                child = gg.crossover(p1["genome"], p2["genome"], rng, use_blend=config.use_composition)
                if child is not None and allowed_ops is not None and any(n.op not in allowed_ops for n in child.nodes):
                    child = None
            if child is None and config.use_neural and neural_guide and neural_guide.get("ok"):
                # generate proposals and rank by neural predicted score
                proposals = []
                for _k in range(4):
                    c = gg.mutate(p1["genome"], rng, use_composition=config.use_composition, allowed_ops=allowed_ops)
                    if c is not None:
                        try:
                            c.validate()
                            if allowed_ops is None or all(n.op in allowed_ops for n in c.nodes):
                                proposals.append(c)
                        except Exception:
                            pass
                if proposals:
                    X = np.stack([gg.structural_features(c) for c in proposals])
                    preds = neural_guide["model"].predict(X)
                    child = proposals[int(np.argmin(preds))]
            if child is None:
                child = gg.mutate(p1["genome"], rng, use_composition=config.use_composition, allowed_ops=allowed_ops)
            ind = add_candidate(child, f"offspring_g{gen}", gen)
            if ind:
                ind["parent_signatures"] = [p1["genome"].signature(), p2["genome"].signature()]
                offspring.append(ind)
        if not offspring:
            break
        compute_novelty(offspring)
        combined = population + offspring
        # environmental selection
        if config.objective_mode == "multi":
            fronts = fast_nondominated_sort(combined, obj_vec)
            next_pop = []
            for fr in fronts:
                if len(next_pop) + len(fr) <= config.population_size:
                    next_pop.extend(combined[i] for i in fr)
                else:
                    cd = crowding_distances(combined, fr, obj_vec)
                    keep = sorted(fr, key=lambda i: cd.get(i, 0.0), reverse=True)
                    next_pop.extend(combined[i] for i in keep[:config.population_size - len(next_pop)])
                    break
            population = next_pop
        else:
            combined.sort(key=lambda ind: float(obj_vec(ind)[0]))
            population = combined[:config.population_size]
        compute_novelty(population)
        for ind in offspring:
            ind["score"] = score_of(ind["eval"])
        update_archives(offspring)
        all_evaluated.extend(offspring)
        # archive metrics
        best_feas = min([x for x in population + pareto_archive if x["feasible"]],
                        key=lambda x: x["eval"]["bytes"], default=None)
        best_any = min(population, key=lambda x: x["score"])
        gen_log = {
            "generation": gen, "candidates_so_far": budget.used_candidates,
            "shape_evals_so_far": budget.used_shape_evals, "population": len(population),
            "offspring": len(offspring), "pareto_archive_size": len(pareto_archive),
            "novelty_archive_size": len(novelty_archive), "qd_bins": len(qd_archive),
            "best_feasible_bytes": best_feas["eval"]["bytes"] if best_feas else None,
            "best_feasible_rms": best_feas["eval"]["surface_rms"] if best_feas else None,
            "best_score": best_any["score"],
            "mean_novelty": float(np.mean([x["novelty"] for x in population])),
            "elapsed_sec": budget.elapsed_sec,
        }
        generation_logs.append(gen_log)
        log(f"  {config.name} gen={gen} cand={budget.used_candidates} pareto={len(pareto_archive)} qd={len(qd_archive)} best={gen_log['best_score']:.4f} feas={sum(1 for x in population if x['feasible'])}")
        if budget.used_candidates >= budget.max_candidates or budget.elapsed_sec >= budget.max_wall_sec:
            break
    budget.tick()
    # choose final representative algorithms
    eligible = [x for x in pareto_archive + population if not x["eval"].get("screened_out", False)]
    feas = [x for x in eligible if x["feasible"]]
    pool = feas if feas else eligible
    if pool:
        best_bytes = min(pool, key=lambda x: x["eval"]["bytes"])
        best_error = min(pool, key=lambda x: x["eval"]["surface_rms"])
        best_score = min(pool, key=lambda x: x["score"])
    else:
        best_bytes = best_error = best_score = None
    return {
        "config": config.__dict__.copy(),
        "budget": budget.as_dict(),
        "pareto_archive": pareto_archive,
        "novelty_records": novelty_records,
        "novelty_archive_size": len(novelty_archive),
        "qd_archive": qd_archive,
        "population": population,
        "all_evaluated_count": len(all_evaluated),
        "generation_logs": generation_logs,
        "best_by_bytes": best_bytes,
        "best_by_error": best_error,
        "best_by_score": best_score,
        "feasible_archive_count": len(feas),
        "pareto_archive_size": len(pareto_archive),
        "transfer_seeds_used": int(n_transfer),
    }


def summarize_run(run: Dict[str, Any]) -> Dict[str, Any]:
    """Compact JSON-serializable summary of an evolution run."""
    def ind_summary(ind: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if ind is None:
            return None
        ev = ind["eval"]
        return {
            "signature": ind["genome"].signature(),
            "genome": ind["genome"].to_dict(),
            "ops": [n.op for n in ind["genome"].nodes],
            "bytes": ev["bytes"], "zlib_bytes": ev["zlib_bytes"],
            "compression_ratio": ev["compression_ratio"],
            "surface_rms": ev["surface_rms"], "surface_max": ev["surface_max"],
            "sign_mismatch": ev["sign_mismatch"], "decode_ms": ev["decode_ms"],
            "cpu_query_us_per_point": ev["cpu_query_us_per_point"],
            "gpu_ms_surrogate": ev["gpu_ms_surrogate"],
            "memory_bytes": ev["memory_bytes"], "complexity": ev["complexity"],
            "objectives": ev["objectives"], "feasible": ev["feasible"], "violation": ev["violation"],
            "score": ind["score"], "novelty": ind["novelty"],
            "origin": ind.get("origin"), "generation": ind.get("generation"),
        }
    pa = [ind_summary(ind) for ind in run["pareto_archive"]]
    pa.sort(key=lambda x: (x["bytes"] if x else 1e18))
    return {
        "config": run["config"], "budget": run["budget"],
        "pareto_archive_size": run["pareto_archive_size"],
        "feasible_archive_count": run["feasible_archive_count"],
        "novelty_archive_size": run["novelty_archive_size"],
        "qd_bins_filled": len(run["qd_archive"]),
        "generation_logs": run["generation_logs"],
        "pareto_archive": pa[:20],
        "best_by_bytes": ind_summary(run["best_by_bytes"]),
        "best_by_error": ind_summary(run["best_by_error"]),
        "best_by_score": ind_summary(run["best_by_score"]),
        "all_evaluated_count": run["all_evaluated_count"],
        "transfer_seeds_used": run.get("transfer_seeds_used", 0),
    }
