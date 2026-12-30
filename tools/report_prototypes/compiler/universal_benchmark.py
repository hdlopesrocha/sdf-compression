#!/usr/bin/env python3
"""Controlled benchmark, ablations, figures and reporting for the Universal
SDF Representation Compiler (USIR) research prototype.

This script performs real CPU and Vulkan compute measurements on generated
shaders through universal_gpu_runner.cpp, writes raw JSON to
assets/prototypes/universal_compiler_results.json (and the calibrated cost
model to universal_compiler_cost_model.json), PNG figures under
docs/report/figures/prototypes/universal_*.png, and RESULTS/UNIVERSAL_RESULTS.md.

Ten controlled experiments:
  A1 representation-family semantic/contract audit
  A2 bounded pass/optimization ablation
  A3 target-specific CPU/GLSL/SPIR-V compilation
  A4 GPU cost-model calibration and held-out validation
  A5 planner error-budget sweep
  A6 data precision optimization under error budget
  A7 geometry/topology/normal/ray-march validation of selected representations
  A8 progressive LOD and error-budget octree trimming
  A9 deterministic serialization, compilation-cache and failure-mode audit
  A10 end-to-end planner and existing-execution-path comparison
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(HERE), str(ROOT / "tools" / "report_prototypes" / "structure"),
          str(ROOT / "tools" / "report_prototypes" / "evolution"),
          str(ROOT / "tools" / "report_prototypes" / "mesp"),
          str(ROOT / "tools" / "report_prototypes" / "gldcl"),
          str(ROOT / "tools" / "report_prototypes" / "basis"),
          str(ROOT / "tools" / "report_prototypes" / "multiresolution")):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import universal_ir as uir
import universal_eval as ue
import universal_frontends as uf
import universal_backends as ub
import universal_passes as up
import universal_metrics as um
import universal_cost_model as cm
import universal_planner as upl
from universal_ir import Module

PROTO_DIR = ROOT / "assets" / "prototypes"
FIG_DIR = ROOT / "docs" / "report" / "figures" / "prototypes"
RESULTS_PATH = PROTO_DIR / "universal_compiler_results.json"
MODEL_PATH = PROTO_DIR / "universal_compiler_cost_model.json"
MD_PATH = HERE / "UNIVERSAL_RESULTS.md"
CACHE_ROOT = Path("/tmp/opencode/usir_universal_benchmark_cache")

SHAPES = ["sphere", "torus", "mechanical_assembly", "aircraft_assembly",
          "repeated_architecture", "thin_concavity", "curved_ripple", "rabbit"]
ANALYTIC_SHAPES = ["sphere", "torus", "mechanical_assembly", "aircraft_assembly",
                   "repeated_architecture", "thin_concavity"]
BUDGET_OBJECTS = ["mechanical_assembly", "thin_concavity", "curved_ripple", "rabbit"]
BUDGETS = [0.03, 0.06, 0.10]
E2E_BUDGET = 0.08
EVAL_FIELD_N, EVAL_SURF_N = 400, 100
VAL_FIELD_N, VAL_SURF_N = 320, 80
TRAIN_POINTS = 650
SEED = 20261230
N_GPU_POINTS = 65536
MARCH_W, MARCH_H = 160, 120
GPU_ITERS = 15
GPU_WARMUP = 20
RAY_W, RAY_H = 96, 72
EXPERIMENT_NAMES = [
    "A1_family_contract_audit",
    "A2_pass_ablation",
    "A3_target_compilation",
    "A4_cost_model_calibration",
    "A5_planner_error_budget_sweep",
    "A6_precision_optimization",
    "A7_geometry_topology_ray_validation",
    "A8_lod_and_error_tree_trimming",
    "A9_cache_serialization_failures",
    "A10_end_to_end_planner_and_existing_paths",
]

_RAY_FIG_DATA: Dict[str, Dict[str, np.ndarray]] = {}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if math.isfinite(v) else str(v)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float):
        return o if math.isfinite(o) else str(o)
    return o


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _cmd_version(cmd: str, args: Sequence[str]) -> str:
    try:
        r = subprocess.run([cmd, *args], capture_output=True, text=True, timeout=20)
        out = (r.stdout or r.stderr).strip().splitlines()
        return out[0][:180] if out else "unknown"
    except Exception as exc:
        return f"unavailable: {exc}"


def _bench_cpu(fn: Callable, repeats: int = 3, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def _predict_from_features(model: cm.CostModel, feats: Dict[str, Any]) -> Tuple[float, float]:
    x = cm._feature_vec(feats)
    if model.calibrated and model.eval_weights is not None:
        pe = float(max(1e-4, np.dot(np.asarray(model.eval_weights), x) + model.eval_intercept))
        pm = float(max(1e-4, np.dot(np.asarray(model.march_weights), x) + model.march_intercept))
    else:
        raw = feats.get("raw", {})
        dyn = max(1.0, float(raw.get("dynamic_ops", 10.0)))
        pe = float(0.02 + 0.008 * dyn + 0.004 * float(raw.get("spirv_instr", 10)))
        pm = float(pe * MARCH_W * MARCH_H * 8.0 / 1.0e6)
    return pe, pm


def _metrics_dict(y_true, y_pred) -> Dict[str, Any]:
    return cm._metrics(np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64))


def _metric_error(y_true, y_pred) -> Dict[str, Any]:
    d = _metrics_dict(y_true, y_pred)
    if len(y_true):
        d["rmse"] = float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))
    return d


# ---------------------------------------------------------------------------
# Runtime with deterministic compile/measure caches
# ---------------------------------------------------------------------------
class BenchRuntime:
    def __init__(self, clear_cache: bool = True):
        if clear_cache:
            shutil.rmtree(CACHE_ROOT, ignore_errors=True)
        self.cache = upl.CompilationCache(CACHE_ROOT)
        self.compile_mem: Dict[Tuple, Dict[str, Any]] = {}
        self.measure_mem: Dict[Tuple, Dict[str, Any]] = {}
        rng = np.random.default_rng(4242)
        self.gpu_points = rng.uniform(-0.62, 0.62, size=(N_GPU_POINTS, 3)).astype(np.float32)
        self._runner_ok, msg = ub.ensure_gpu_runner()
        self.runner_error = "" if self._runner_ok else msg

    def compile(self, module: Module, target: str = "vulkan_glsl",
                profile: Optional[Dict[str, Any]] = None,
                error_budget: float = E2E_BUDGET, precision: Optional[str] = None,
                lod: Optional[int] = None, root: str = "field") -> Dict[str, Any]:
        if profile is None:
            if target in ub.DEFAULT_PROFILES:
                profile = ub.profile_of(target)
            else:
                profile = ub.profile_of("vulkan_glsl")
        if precision is None:
            precision = module.nodes[module.roots[root]].meta.get("precision")
        key = (module.structural_hash(), target,
               json.dumps(cm.to_builtin(profile), sort_keys=True),
               float(error_budget), precision, lod, root)
        if key in self.compile_mem:
            return self.compile_mem[key]
        res = upl.compile_cached(module, target=target, profile=dict(profile), cache=self.cache,
                                 options=None, error_budget=error_budget, precision=precision,
                                 lod=lod, root=root)
        self.compile_mem[key] = res
        return res

    def compile_plain_gpu(self, module: Module, profile: Optional[Dict[str, Any]] = None,
                          root: str = "field") -> Dict[str, Any]:
        # Non-cached direct compile used for unsupported/edge cases and profile experiments.
        t0 = time.perf_counter()
        res = ub.compile_target(module, target=(profile or {}).get("target", "vulkan_glsl"),
                                root=root, profile=profile or ub.profile_of("vulkan_glsl"))
        res["wall_compile_ms"] = (time.perf_counter() - t0) * 1000.0
        return res

    def measure(self, module: Module, comp: Dict[str, Any], tag: str = "m",
                points: Optional[np.ndarray] = None, march_w: int = MARCH_W,
                march_h: int = MARCH_H, iters: int = GPU_ITERS,
                want_values: bool = False) -> Dict[str, Any]:
        if not comp.get("supported") or not comp.get("eval") or not comp.get("march"):
            return {"ok": False, "reason": comp.get("reason", "unsupported")}
        ev_sha = comp["eval"].get("spv_sha256", "")
        mr_sha = comp["march"].get("spv_sha256", "")
        P = self.gpu_points if points is None else np.asarray(points, dtype=np.float32).reshape(-1, 3)
        key = (ev_sha, mr_sha, hashlib.sha256(P.tobytes()).hexdigest()[:16], len(P), march_w, march_h, iters)
        if key in self.measure_mem and not want_values:
            return self.measure_mem[key]
        ev = ub.run_gpu_eval(comp["eval"]["spv_path"], P, iters=iters, warmup=GPU_WARMUP,
                             tmp_tag=f"b_{tag}_{ev_sha[:8]}", data_path=comp.get("data_path"))
        mr = ub.run_gpu_march(comp["march"]["spv_path"], march_w, march_h, iters=iters,
                              warmup=GPU_WARMUP, tmp_tag=f"b_{tag}_{mr_sha[:8]}",
                              data_path=comp.get("data_path"))
        out: Dict[str, Any] = {"ok": bool(ev.get("ok") and mr.get("ok")),
                               "eval": ev, "march": mr}
        if ev.get("ok"):
            ncmp = min(256, len(P))
            try:
                cpu_vals = ue.evaluate(module, P[:ncmp].astype(np.float64))
                out["gpu_cpu_diff_max"] = float(np.max(np.abs(ev["values"][:ncmp] - cpu_vals)))
            except Exception as exc:
                out["gpu_cpu_diff_max"] = None
                out["gpu_cpu_error"] = str(exc)
            out["gpu_eval_ns_per_item"] = float(ev["gpu_ns_per_item"])
            out["gpu_eval_ms_median"] = float(ev["gpu_ms_median"])
            out["gpu_eval_ms_samples"] = list(ev.get("gpu_ms_samples", []))
            out["device"] = ev.get("device", "")
            out["driver"] = ev.get("driver", "")
        if mr.get("ok"):
            out["gpu_march_ms"] = float(mr["gpu_ms_median"])
            out["gpu_march_ms_samples"] = list(mr.get("gpu_ms_samples", []))
            out["gpu_march_hit_fraction"] = float(np.mean(mr["values"] >= 0))
            if want_values:
                out["eval_values"] = ev.get("values")
                out["march_values"] = mr.get("values")
        if not want_values:
            self.measure_mem[key] = out
        return out

    def summary(self, meas: Dict[str, Any]) -> Dict[str, Any]:
        if not meas.get("ok"):
            return {"ok": False, "reason": meas.get("reason", "")}
        return {
            "ok": True,
            "gpu_eval_ns_per_item": meas.get("gpu_eval_ns_per_item"),
            "gpu_eval_ms_median": meas.get("gpu_eval_ms_median"),
            "gpu_eval_samples_ms": meas.get("gpu_eval_ms_samples", []),
            "gpu_march_ms": meas.get("gpu_march_ms"),
            "gpu_march_samples_ms": meas.get("gpu_march_ms_samples", []),
            "gpu_march_hit_fraction": meas.get("gpu_march_hit_fraction"),
            "gpu_cpu_diff_max": meas.get("gpu_cpu_diff_max"),
            "device": meas.get("device", ""),
            "driver": meas.get("driver", ""),
        }


# ---------------------------------------------------------------------------
# Dataset / candidate construction helpers
# ---------------------------------------------------------------------------
def optimize_exact(name: str, stages: Sequence[str] = ("canonicalize", "algebraic", "cse_dce", "structural")) -> Module:
    m = uf.build_analytic_module(name, redundant=False)
    cur = m
    for st in stages:
        cur, _ = up.optimization_pipeline(cur, [st])
    return cur


def _make_region(name: str, fn: Callable, budget: float, tr: np.ndarray, max_depth: int = 3,
                 adapt: bool = True, bits: int = 32) -> Module:
    m, _ = uf.build_region_field_module(f"region_{name}_{'ad' if adapt else 'un'}_d{max_depth}",
                                        fn, budget, max_depth=max_depth, adapt=adapt,
                                        bits=bits, training_points=tr)
    return m


def _make_hybrid(name: str, fn: Callable, budget: float, tr: np.ndarray) -> Module:
    m, _ = uf.build_hybrid_region_module(fn, budget, base_depth=1, max_depth=2,
                                         bits=32, training_points=tr)
    return m


def build_candidate_modules(name: str, budget: float, tr: np.ndarray,
                            families: Sequence[str],
                            fn: Optional[Callable] = None) -> Dict[str, Module]:
    fn = fn or uf.ref_fn(name)
    out: Dict[str, Module] = {}
    for fam in families:
        if fam == "exact":
            if name in ANALYTIC_SHAPES:
                out["exact"] = optimize_exact(name)
        elif fam == "exact_baseline":
            if name in ANALYTIC_SHAPES:
                out["exact_baseline"] = uf.build_analytic_module(name, redundant=True)
        elif fam.startswith("grid"):
            dim = int(fam.replace("grid", ""))
            bits = 32
            m, _ = uf.build_sampled_grid_module(fn, dim=dim, bits=bits, training_points=tr)
            out[fam] = m
        elif fam.startswith("wavelet"):
            dim = int(fam.replace("wavelet", ""))
            m, _ = uf.build_wavelet_field_module(fn, dim=dim, keep_fraction=0.25,
                                                 bits=16, training_points=tr)
            out[fam] = m
        elif fam == "region_d2":
            out[fam] = _make_region(name, fn, budget, tr, max_depth=2, adapt=True)
        elif fam == "region_d3":
            out[fam] = _make_region(name, fn, budget, tr, max_depth=3, adapt=True)
        elif fam == "region_u2":
            out[fam] = _make_region(name, fn, budget, tr, max_depth=2, adapt=False)
        elif fam == "hybrid":
            out[fam] = _make_hybrid(name, fn, budget, tr)
        elif fam.startswith("symbol"):
            dim = int(fam.replace("symbol", ""))
            m, _ = uf.build_symbol_field_module(fn, dim=dim, block_dim=4, n_symbols=12,
                                                bits=16, training_points=tr)
            out[fam] = m
        elif fam.startswith("tensor"):
            dim = int(fam.replace("tensor", ""))
            m, _ = uf.build_tensor_field_module(fn, dim=dim, rank1=3, rank2=4,
                                                training_points=tr)
            out[fam] = m
        elif fam.startswith("rbf"):
            nc = int(fam.replace("rbf", ""))
            m, _ = uf.build_rbf_field_module(fn, n_centers=nc, epsilon=1.35,
                                             training_points=tr)
            out[fam] = m
        elif fam.startswith("neural"):
            hidden = int(fam.replace("neural", "") or 12)
            m, _ = uf.build_neural_compiled_module(fn, hidden=hidden, epochs=250,
                                                   n_samples=300, seed=2026,
                                                   training_points=tr[:300])
            out[fam] = m
        else:
            raise ValueError(fam)
    return out


SWEEP_FAMILIES = ["exact", "grid8", "grid12", "grid16", "wavelet16", "region_d3",
                  "hybrid", "symbol12", "tensor8", "rbf48", "neural12"]
E2E_FAMILIES = ["exact", "grid12", "grid16", "wavelet16", "region_d3", "hybrid",
                "symbol12", "tensor8", "rbf48", "neural12"]


# ---------------------------------------------------------------------------
# A1: Representation-family audit
# ---------------------------------------------------------------------------
def run_family_audit(rt: BenchRuntime) -> Dict[str, Any]:
    tr_curve = uf.make_training_points("curved_ripple", TRAIN_POINTS)
    fn_curve = uf.ref_fn("curved_ripple")
    fn_rabbit = uf.ref_fn("rabbit")
    tr_rabbit = uf.make_training_points("rabbit", TRAIN_POINTS)
    # Existing prototype adapters
    m_mesp, fn_mesp = uf.build_mesp_sphere_module()
    m_gldcl, fn_gldcl = uf.build_gldcl_twisted_module()
    import sdf_grammar as sg
    b = sg.ProgramBuilder()
    c0 = b.primitive("sphere", (0.0, 0.0, 0.0, 0.40))
    c1 = b.primitive("rounded_box", (0.18, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.20, 0.12, 0.10, 0.03))
    root = b.combine("smooth_union", c0, c1, 0.03)
    prog = b.build(root)
    m_grammar = uf.from_sdf_grammar_program(prog)
    # modules from each family
    families = [
        ("analytical_primitive", "analytical", "sphere", uf.build_analytic_module("sphere", redundant=False),
         uf.ref_fn("sphere")),
        ("analytical_csg", "analytical_csg", "mechanical_assembly",
         optimize_exact("mechanical_assembly"), uf.ref_fn("mechanical_assembly")),
        ("repeated_structural", "structural_hierarchy", "repeated_architecture",
         optimize_exact("repeated_architecture"), uf.ref_fn("repeated_architecture")),
        ("mesp_adapter", "mesp", "mesp_sphere_torus", m_mesp, fn_mesp),
        ("gldcl_adapter", "gldcl", "gldcl_twisted_box", m_gldcl, fn_gldcl),
        ("structure_grammar_adapter", "structure_grammar", "structure_program", m_grammar,
         lambda P: np.asarray(prog.eval(np.asarray(P, dtype=np.float64))).reshape(-1)),
        ("polynomial_region", "polynomial_region", "curved_ripple",
         _make_region("curved_ripple", fn_curve, 0.05, tr_curve, max_depth=2, adapt=True),
         fn_curve),
        ("sampled_grid", "sampled_grid", "curved_ripple",
         uf.build_sampled_grid_module(fn_curve, dim=12, bits=32, training_points=tr_curve)[0], fn_curve),
        ("spectral_wavelet", "wavelet_spectral", "curved_ripple",
         uf.build_wavelet_field_module(fn_curve, dim=16, keep_fraction=0.25, bits=16,
                                       training_points=tr_curve)[0], fn_curve),
        ("symbol_dictionary", "symbol_dictionary", "curved_ripple",
         uf.build_symbol_field_module(fn_curve, dim=12, block_dim=4, n_symbols=12, bits=16,
                                      training_points=tr_curve)[0], fn_curve),
        ("tensor_train", "tensor_train", "curved_ripple",
         uf.build_tensor_field_module(fn_curve, dim=8, rank1=3, rank2=4,
                                      training_points=tr_curve)[0], fn_curve),
        ("rbf", "rbf", "curved_ripple",
         uf.build_rbf_field_module(fn_curve, n_centers=48, epsilon=1.35,
                                   training_points=tr_curve)[0], fn_curve),
        ("neural_compiled", "neural_compiled", "spherical_target",
         uf.build_neural_compiled_module(lambda P: uf.fp.sphere(P, (0, 0, 0), 0.42),
                                         hidden=10, epochs=240, n_samples=280, seed=9)[0],
         lambda P: uf.fp.sphere(P, (0, 0, 0), 0.42)),
        ("hybrid_region", "hybrid", "curved_ripple",
         _make_hybrid("curved_ripple", fn_curve, 0.08, tr_curve), fn_curve),
    ]
    audit_P = np.random.default_rng(31337).uniform(-0.62, 0.62, size=(400, 3))
    rows = []
    for name, family, obj, mod, ref_fn in families:
        val = mod.validate()
        h0 = mod.structural_hash()
        body = uir.serialize_module(mod)
        mod2 = uir.deserialize_module(body)
        roundtrip = (mod2.structural_hash() == h0 and uir.serialize_module(mod2) == body and
                     mod2.validate()["valid"])
        comp = rt.compile(mod, error_budget=E2E_BUDGET,
                          precision=mod.nodes[mod.roots["field"]].meta.get("precision"))
        gpu_ok = bool(comp.get("supported") and comp.get("eval") and comp["eval"].get("valid") and comp["march"].get("valid"))
        meas = rt.measure(mod, comp, tag=name) if gpu_ok else {"ok": False, "reason": comp.get("reason", "")}
        try:
            vals = np.asarray(ue.evaluate(mod, audit_P), dtype=np.float64)
            ref = np.asarray(ref_fn(audit_P), dtype=np.float64)
            err = vals - ref
            field_max = float(np.max(np.abs(err)))
            field_rmse = float(np.sqrt(np.mean(err * err)))
        except Exception as exc:
            field_max = None; field_rmse = None; vals = None
        gm = mod.nodes[mod.roots["field"]].meta
        rows.append({
            "name": name, "family": family, "object": obj,
            "module_hash": h0, "node_count": len(mod.nodes),
            "reachable_nodes": len(mod.reachable()),
            "valid": bool(val["valid"]), "validation_errors": val["errors"][:3],
            "usir_roundtrip_hash_stable": bool(roundtrip),
            "usir_bytes": len(body),
            "source_family": mod.source_family,
            "semantics": gm.get("semantics"), "distance": gm.get("distance"),
            "zero_set": gm.get("zero_set"), "error_class": gm.get("error_class"),
            "error_bound": float(gm.get("error_bound", 0.0)),
            "lipschitz": float(gm.get("lipschitz", 1.0)),
            "lipschitz_class": gm.get("lipschitz_class"),
            "precision": gm.get("precision"), "lods": int(gm.get("lods", 1)),
            "preserve": list(gm.get("preserve", [])) if isinstance(gm.get("preserve"), (list, tuple)) else gm.get("preserve"),
            "gpu_supported": gpu_ok, "spirv_valid": bool(gpu_ok),
            "gpu_reason": comp.get("reason", ""),
            "spv_bytes": comp.get("spv_bytes"), "eval_spv_bytes": comp.get("eval_spv_bytes"),
            "march_spv_bytes": comp.get("march_spv_bytes"),
            "asset_bytes": comp.get("asset_bytes"), "data_bytes": comp.get("data_bytes"),
            "eval_instructions": comp.get("eval_instructions"),
            "march_instructions": comp.get("march_instructions"),
            "compile_ms": comp.get("compile_ms"),
            "gpu": rt.summary(meas),
            "gpu_cpu_diff_max": meas.get("gpu_cpu_diff_max") if meas.get("ok") else None,
            "audit_field_max_error": field_max,
            "audit_field_rmse": field_rmse,
            "declared_bound_holds_on_audit": (field_max is not None and field_max <= float(gm.get("error_bound", 0.0)) + 1e-12)
            if gm.get("error_class") not in ("exact", "zero_set_exact") else (field_max is not None and field_max <= 1e-9),
        })
    return {
        "experiment": "A1_family_contract_audit",
        "description": "Source-to-USIR adapters and approximate families: semantic metadata, USIR roundtrip, SPIR-V validity, actual GPU/CPU differential and audit error versus each family reference.",
        "audit_points": 400, "families": rows,
        "summary": {
            "families": len(rows),
            "valid_modules": int(sum(r["valid"] for r in rows)),
            "usir_roundtrip_stable": int(sum(r["usir_roundtrip_hash_stable"] for r in rows)),
            "gpu_supported": int(sum(r["gpu_supported"] for r in rows)),
            "spirv_valid": int(sum(r["spirv_valid"] for r in rows)),
            "gpu_cpu_agreement_1e4": int(sum((r["gpu_cpu_diff_max"] is not None and r["gpu_cpu_diff_max"] < 1e-4) for r in rows)),
            "declared_empirical_bound_holds_on_audit": int(sum(r["declared_bound_holds_on_audit"] for r in rows)),
            "max_gpu_cpu_diff": float(max([r["gpu_cpu_diff_max"] for r in rows if r["gpu_cpu_diff_max"] is not None] or [0.0])),
        },
    }


# ---------------------------------------------------------------------------
# A2: Bounded pass / optimization ablation
# ---------------------------------------------------------------------------
def run_pass_ablation(rt: BenchRuntime) -> Dict[str, Any]:
    name = "repeated_architecture"
    fn = uf.ref_fn(name)
    P_eval = np.random.default_rng(2222).uniform(-0.62, 0.62, size=(8192, 3))
    ref_eval = fn(P_eval)
    baseline = uf.build_analytic_module(name, redundant=True)
    stages = [("baseline", None), ("canonicalize", "canonicalize"), ("algebraic", "algebraic"),
              ("cse_dce", "cse_dce"), ("structural", "structural"), ("egraph", "egraph")]
    rows = []
    cur = baseline
    for label, stage in stages:
        stats = {}
        if stage is not None:
            cur, logs = up.optimization_pipeline(cur, [stage])
            stats = logs[0]["stats"] if logs else {}
        valid = cur.validate()
        vals = np.asarray(ue.evaluate(cur, P_eval), dtype=np.float64)
        maxdiff = float(np.max(np.abs(vals - ref_eval)))
        body = uir.serialize_module(cur)
        t_eval = _bench_cpu(lambda: ue.evaluate(cur, P_eval), repeats=3)
        comp = rt.compile(cur, error_budget=E2E_BUDGET,
                          precision=cur.nodes[cur.roots["field"]].meta.get("precision"))
        meas = rt.measure(cur, comp, tag=f"pass_{label}")
        rows.append({
            "stage": label,
            "nodes_total": len(cur.nodes), "nodes_reachable": len(cur.reachable()),
            "data_blocks": len(cur.data),
            "usir_bytes": len(body), "valid": bool(valid["valid"]),
            "exactness_max_abs_vs_reference": maxdiff,
            "cpu_eval_us_per_point": float(t_eval * 1e6 / len(P_eval)),
            "eval_instructions": comp.get("eval_instructions"),
            "march_instructions": comp.get("march_instructions"),
            "spv_bytes": comp.get("spv_bytes"),
            "asset_bytes": comp.get("asset_bytes"),
            "compile_ms": comp.get("compile_ms"),
            "gpu_eval_ns_per_point": meas.get("gpu_eval_ns_per_item") if meas.get("ok") else None,
            "gpu_march_ms": meas.get("gpu_march_ms") if meas.get("ok") else None,
            "gpu_cpu_diff_max": meas.get("gpu_cpu_diff_max") if meas.get("ok") else None,
            "stats": stats,
        })
    # Broader analytic-only pass summary across the four CSG shapes (CPU statistics + final compilation)
    csg_rows = []
    for nm in ["mechanical_assembly", "aircraft_assembly", "repeated_architecture", "thin_concavity"]:
        base = uf.build_analytic_module(nm, redundant=True)
        cur2 = base
        for st in ["canonicalize", "algebraic", "cse_dce", "structural"]:
            cur2, _ = up.optimization_pipeline(cur2, [st])
        fn2 = uf.ref_fn(nm)
        Pn = np.random.default_rng(2323).uniform(-0.62, 0.62, size=(4096, 3))
        diff = float(np.max(np.abs(ue.evaluate(base, Pn) - fn2(Pn))))
        diff_opt = float(np.max(np.abs(ue.evaluate(cur2, Pn) - fn2(Pn))))
        tb = _bench_cpu(lambda: ue.evaluate(base, Pn), repeats=3)
        to = _bench_cpu(lambda: ue.evaluate(cur2, Pn), repeats=3)
        cb = rt.compile(base, error_budget=E2E_BUDGET,
                        precision=base.nodes[base.roots["field"]].meta.get("precision"))
        co = rt.compile(cur2, error_budget=E2E_BUDGET,
                        precision=cur2.nodes[cur2.roots["field"]].meta.get("precision"))
        mb = rt.measure(base, cb, tag=f"csg_base_{nm}")
        mo = rt.measure(cur2, co, tag=f"csg_opt_{nm}")
        csg_rows.append({
            "object": nm,
            "baseline_nodes": len(base.nodes), "optimized_nodes": len(cur2.nodes),
            "baseline_reachable": len(base.reachable()), "optimized_reachable": len(cur2.reachable()),
            "baseline_usir_bytes": len(uir.serialize_module(base)),
            "optimized_usir_bytes": len(uir.serialize_module(cur2)),
            "baseline_cpu_us_per_point": float(tb * 1e6 / len(Pn)),
            "optimized_cpu_us_per_point": float(to * 1e6 / len(Pn)),
            "baseline_reference_error": diff, "optimized_reference_error": diff_opt,
            "baseline_eval_instructions": cb.get("eval_instructions"),
            "optimized_eval_instructions": co.get("eval_instructions"),
            "baseline_gpu_eval_ns": mb.get("gpu_eval_ns_per_item") if mb.get("ok") else None,
            "optimized_gpu_eval_ns": mo.get("gpu_eval_ns_per_item") if mo.get("ok") else None,
            "baseline_gpu_march_ms": mb.get("gpu_march_ms") if mb.get("ok") else None,
            "optimized_gpu_march_ms": mo.get("gpu_march_ms") if mo.get("ok") else None,
        })
    return {
        "experiment": "A2_pass_ablation",
        "description": "Incremental bounded compiler passes on redundant analytical CSG baseline; exact equivalence, size, CPU timing and actual GPU timings at each stage.",
        "object": name, "stages": rows,
        "csg_summary": csg_rows,
        "summary": {
            "baseline_nodes": rows[0]["nodes_total"], "final_nodes": rows[-1]["nodes_total"],
            "baseline_reachable": rows[0]["nodes_reachable"], "final_reachable": rows[-1]["nodes_reachable"],
            "baseline_usir_bytes": rows[0]["usir_bytes"], "final_usir_bytes": rows[-1]["usir_bytes"],
            "max_equivalence_error": float(max(r["exactness_max_abs_vs_reference"] for r in rows)),
            "baseline_gpu_eval_ns": rows[0]["gpu_eval_ns_per_point"],
            "final_gpu_eval_ns": rows[-1]["gpu_eval_ns_per_point"],
            "baseline_gpu_march_ms": rows[0]["gpu_march_ms"],
            "final_gpu_march_ms": rows[-1]["gpu_march_ms"],
        },
    }


# ---------------------------------------------------------------------------
# A3: Target-specific compilation
# ---------------------------------------------------------------------------
def run_target_compilation(rt: BenchRuntime) -> Dict[str, Any]:
    tr_curve = uf.make_training_points("curved_ripple", TRAIN_POINTS)
    fn_curve = uf.ref_fn("curved_ripple")
    modules = {
        "sphere": uf.build_analytic_module("sphere", redundant=False),
        "mechanical_optimized": optimize_exact("mechanical_assembly"),
        "repeated_structural": optimize_exact("repeated_architecture"),
        "grid12": uf.build_sampled_grid_module(fn_curve, dim=12, bits=32, training_points=tr_curve)[0],
        "region_d3": _make_region("curved_ripple", fn_curve, 0.05, tr_curve, max_depth=3, adapt=True),
        "neural12": uf.build_neural_compiled_module(fn_curve, hidden=12, epochs=250,
                                                    n_samples=300, seed=2026,
                                                    training_points=tr_curve[:300])[0],
    }
    profiles = {
        "vulkan_glsl_O": ub.profile_of("vulkan_glsl"),
        "vulkan_glsl_O0": ub.profile_of("vulkan_glsl_debug"),
        "vulkan_glsl_spirv_opt_O": ub.profile_of("vulkan_glsl", glsl_opt="-O0",
                                                  spirv_opt="spirv-opt-O"),
    }
    rows = []
    for mname, mod in modules.items():
        P = np.random.default_rng(3333).uniform(-0.62, 0.62, size=(1024, 3))
        try:
            cpu_vals = np.asarray(ue.evaluate(mod, P), dtype=np.float64)
            cpu_t = _bench_cpu(lambda: ue.evaluate(mod, P), repeats=3)
            cpu_err = None
        except Exception as exc:
            cpu_vals = None; cpu_t = None; cpu_err = str(exc)
        cpu_res = rt.compile(mod, target="cpu_reference", error_budget=E2E_BUDGET,
                             precision=mod.nodes[mod.roots["field"]].meta.get("precision"))
        mod_row = {
            "module": mname, "module_hash": mod.structural_hash(),
            "cpu": {
                "supported": bool(cpu_res.get("supported")),
                "asset_bytes": cpu_res.get("asset_bytes"), "usir_payload_bytes": cpu_res.get("payload_bytes"),
                "instructions": cpu_res.get("instructions"),
                "estimated_registers": cpu_res.get("estimated_registers"),
                "compile_ms": cpu_res.get("compile_ms"),
                "eval_us_per_point_1024": float(cpu_t * 1e6 / len(P)) if cpu_t is not None else None,
                "eval_error": cpu_err,
            },
            "targets": {},
        }
        for pname, prof in profiles.items():
            comp = rt.compile_plain_gpu(mod, profile=prof)
            supt = bool(comp.get("supported"))
            meas = rt.measure(mod, comp, tag=f"tgt_{mname}_{pname}") if supt else {"ok": False}
            diff = None
            if supt and meas.get("ok") and cpu_vals is not None:
                ncmp = min(256, len(P))
                # measure() compared actual GPU to CPU on first 256 points; use that
                diff = meas.get("gpu_cpu_diff_max")
            mod_row["targets"][pname] = {
                "supported": supt, "valid": bool(comp.get("eval", {}).get("valid", False)) if supt else False,
                "reason": comp.get("reason", ""),
                "compile_ms": comp.get("compile_ms"),
                "eval_compile_ms": comp.get("eval", {}).get("compile_ms"),
                "march_compile_ms": comp.get("march", {}).get("compile_ms"),
                "eval_spv_bytes": comp.get("eval_spv_bytes"),
                "march_spv_bytes": comp.get("march_spv_bytes"),
                "spv_bytes": comp.get("spv_bytes"),
                "eval_instructions": comp.get("eval_instructions"),
                "march_instructions": comp.get("march_instructions"),
                "assets_bytes": comp.get("asset_bytes"), "data_bytes": comp.get("data_bytes"),
                "estimated_registers": comp.get("estimated_registers"),
                "eval_spirv_stats": comp.get("spirv_stats", {}).get("eval", {}),
                "march_spirv_stats": comp.get("spirv_stats", {}).get("march", {}),
                "spirv_valid": bool(comp.get("eval", {}).get("valid", False)) if supt else False,
                "gpu": rt.summary(meas),
                "gpu_cpu_diff_max": diff,
            }
        rows.append(mod_row)
    # Unsupported path tests
    grad_mod = uir.Module("gradient_test", intern=True)
    c = grad_mod.add("coord")
    sp = grad_mod.add("sphere", (c,), (0.4,))
    gr = grad_mod.add("gradient", (sp,), ())
    grad_mod.set_root("gradient", gr)
    grad_res = ub.compile_target(grad_mod, target="vulkan_glsl", profile=ub.profile_of("vulkan_glsl"), root="gradient")
    # Constant budget rejection
    grid_mod = modules["grid12"]
    small_prof = ub.profile_of("vulkan_glsl", max_const_floats=16)
    small_res = ub.compile_target(grid_mod, target="vulkan_glsl", profile=small_prof)
    return {
        "experiment": "A3_target_compilation",
        "description": "CPU reference, GLSL -O, GLSL -O0 and glslc -O0 + spirv-opt -O compilations with SPIR-V validation, resource metadata and actual GPU differential/timings.",
        "modules": rows,
        "unsupported_paths": {
            "gradient_node_vulkan": {"supported": bool(grad_res.get("supported")),
                                     "reason": grad_res.get("reason", ""),
                                     "explicit_rejection": (not grad_res.get("supported")) and ("gradient" in str(grad_res.get("reason", "")).lower())},
            "grid_constant_budget_rejection": {"supported": bool(small_res.get("supported")),
                                               "reason": small_res.get("reason", ""),
                                               "explicit_rejection": (not small_res.get("supported")) and ("max_const_floats" in str(small_res.get("reason", "")) or "reconstruct" in str(small_res.get("reason", "")) or "exceeds" in str(small_res.get("reason", "")))},
        },
        "summary": {
            "modules": len(rows), "target_variants": len(profiles),
            "all_cpu_supported": all(r["cpu"]["supported"] for r in rows),
            "all_vulkan_valid": all(t["valid"] for r in rows for t in r["targets"].values()),
            "max_gpu_cpu_diff": float(max([t["gpu_cpu_diff_max"] for r in rows for t in r["targets"].values()
                                           if t["gpu_cpu_diff_max"] is not None] or [0.0])),
            "gradient_rejected": bool((not grad_res.get("supported"))),
            "constant_budget_rejected": bool((not small_res.get("supported"))),
        },
    }


# ---------------------------------------------------------------------------
# A4: Cost model calibration
# ---------------------------------------------------------------------------
def _calibration_modules() -> List[Tuple[str, str, str, Module]]:
    tr_curve = uf.make_training_points("curved_ripple", TRAIN_POINTS)
    tr_rabbit = uf.make_training_points("rabbit", TRAIN_POINTS)
    fn_curve = uf.ref_fn("curved_ripple"); fn_rabbit = uf.ref_fn("rabbit")
    m_mesp, _ = uf.build_mesp_sphere_module()
    m_gldcl, _ = uf.build_gldcl_twisted_module()
    import sdf_grammar as sg
    b = sg.ProgramBuilder()
    c0 = b.primitive("sphere", (0.0, 0.0, 0.0, 0.40))
    c1 = b.primitive("rounded_box", (0.18, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.20, 0.12, 0.10, 0.03))
    prog = b.build(b.combine("smooth_union", c0, c1, 0.03))
    m_grammar = uf.from_sdf_grammar_program(prog)
    mods: List[Tuple[str, str, str, Module]] = [
        ("sphere_exact", "analytical", "sphere", uf.build_analytic_module("sphere", redundant=False)),
        ("torus_exact", "analytical", "torus", uf.build_analytic_module("torus", redundant=False)),
        ("mesp_adapter", "mesp", "mesp_sphere_torus", m_mesp),
        ("gldcl_adapter", "gldcl", "gldcl_twisted_box", m_gldcl),
        ("grammar_adapter", "structure_grammar", "structure_program", m_grammar),
        ("mech_opt", "analytical_csg", "mechanical_assembly", optimize_exact("mechanical_assembly")),
        ("mech_baseline", "analytical_csg_redundant", "mechanical_assembly", uf.build_analytic_module("mechanical_assembly", redundant=True)),
        ("aircraft_opt", "analytical_csg", "aircraft_assembly", optimize_exact("aircraft_assembly")),
        ("repeated_opt", "structural_hierarchy", "repeated_architecture", optimize_exact("repeated_architecture")),
        ("repeated_baseline", "analytical_csg_redundant", "repeated_architecture", uf.build_analytic_module("repeated_architecture", redundant=True)),
        ("thin_opt", "analytical_csg", "thin_concavity", optimize_exact("thin_concavity")),
        ("grid8_curve", "sampled_grid", "curved_ripple", uf.build_sampled_grid_module(fn_curve, 8, 32, training_points=tr_curve)[0]),
        ("grid12_curve", "sampled_grid", "curved_ripple", uf.build_sampled_grid_module(fn_curve, 12, 32, training_points=tr_curve)[0]),
        ("grid16_curve", "sampled_grid", "curved_ripple", uf.build_sampled_grid_module(fn_curve, 16, 32, training_points=tr_curve)[0]),
        ("wave8_curve", "wavelet_spectral", "curved_ripple", uf.build_wavelet_field_module(fn_curve, 8, 0.25, 16, training_points=tr_curve)[0]),
        ("wave16_curve", "wavelet_spectral", "curved_ripple", uf.build_wavelet_field_module(fn_curve, 16, 0.25, 16, training_points=tr_curve)[0]),
        ("region_d2_curve", "polynomial_region", "curved_ripple", _make_region("curved_ripple", fn_curve, 0.08, tr_curve, max_depth=2)),
        ("region_d3_curve", "polynomial_region", "curved_ripple", _make_region("curved_ripple", fn_curve, 0.08, tr_curve, max_depth=3)),
        ("hybrid_curve", "hybrid", "curved_ripple", _make_hybrid("curved_ripple", fn_curve, 0.08, tr_curve)),
        ("symbol12_curve", "symbol_dictionary", "curved_ripple", uf.build_symbol_field_module(fn_curve, 12, 4, 12, bits=16, training_points=tr_curve)[0]),
        ("tensor8_curve", "tensor_train", "curved_ripple", uf.build_tensor_field_module(fn_curve, 8, 3, 4, training_points=tr_curve)[0]),
        ("rbf32_curve", "rbf", "curved_ripple", uf.build_rbf_field_module(fn_curve, 32, 1.35, training_points=tr_curve)[0]),
        ("rbf48_curve", "rbf", "curved_ripple", uf.build_rbf_field_module(fn_curve, 48, 1.35, training_points=tr_curve)[0]),
        ("neural8_curve", "neural_compiled", "curved_ripple", uf.build_neural_compiled_module(fn_curve, hidden=8, epochs=250, n_samples=300, seed=2026, training_points=tr_curve[:300])[0]),
        ("neural12_curve", "neural_compiled", "curved_ripple", uf.build_neural_compiled_module(fn_curve, hidden=12, epochs=250, n_samples=300, seed=2026, training_points=tr_curve[:300])[0]),
        ("grid12_rabbit", "sampled_grid", "rabbit", uf.build_sampled_grid_module(fn_rabbit, 12, 32, training_points=tr_rabbit)[0]),
        ("region_d3_rabbit", "polynomial_region", "rabbit", _make_region("rabbit", fn_rabbit, 0.08, tr_rabbit, max_depth=3)),
        ("grid8_mech", "sampled_grid", "mechanical_assembly", uf.build_sampled_grid_module(uf.ref_fn("mechanical_assembly"), 8, 32, training_points=uf.make_training_points("mechanical_assembly", TRAIN_POINTS))[0]),
    ]
    return mods


def run_cost_model(rt: BenchRuntime) -> Tuple[Dict[str, Any], cm.CostModel]:
    mods = _calibration_modules()
    P_cpu = np.random.default_rng(4444).uniform(-0.62, 0.62, size=(512, 3))
    rows = []
    seen_hashes = set()
    for rid, family, obj, mod in mods:
        h = mod.structural_hash()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        valid = mod.validate()
        if not valid["valid"]:
            continue
        comp = rt.compile(mod, error_budget=E2E_BUDGET,
                          precision=mod.nodes[mod.roots["field"]].meta.get("precision"))
        if not comp.get("supported"):
            continue
        meas = rt.measure(mod, comp, tag=f"cal_{rid}")
        feats = cm.extract_features(mod, "field", comp)
        cpu_t = _bench_cpu(lambda: ue.evaluate(mod, P_cpu), repeats=3)
        rows.append({
            "id": rid, "family": family, "object": obj, "module_hash": h,
            "features": feats,
            "gpu_eval_ns_per_item": float(meas["gpu_eval_ns_per_item"]) if meas.get("ok") else None,
            "gpu_march_ms": float(meas["gpu_march_ms"]) if meas.get("ok") else None,
            "gpu_eval_ms_median": float(meas["gpu_eval_ms_median"]) if meas.get("ok") else None,
            "gpu_cpu_diff_max": meas.get("gpu_cpu_diff_max") if meas.get("ok") else None,
            "eval_instructions": comp.get("eval_instructions"),
            "march_instructions": comp.get("march_instructions"),
            "spv_bytes": comp.get("spv_bytes"), "data_bytes": comp.get("data_bytes"),
            "eval_spv_bytes": comp.get("eval_spv_bytes"),
            "compile_ms": comp.get("compile_ms"),
            "cpu_eval_us_per_point": float(cpu_t * 1e6 / len(P_cpu)),
            "semantics": mod.nodes[mod.roots["field"]].meta.get("semantics"),
        })
    rows = [r for r in rows if r["gpu_eval_ns_per_item"] is not None and r["gpu_march_ms"] is not None]
    # Deterministic stratified-ish split: sorted by id, every fourth row held out.
    sorted_rows = sorted(rows, key=lambda r: r["id"])
    test_ids = set(r["id"] for r in sorted_rows[2::4])
    train_rows = [r for r in sorted_rows if r["id"] not in test_ids]
    test_rows = [r for r in sorted_rows if r["id"] in test_ids]
    if len(train_rows) < 8:
        idx = np.argsort([r["id"] for r in sorted_rows])
        test_ids = set(sorted_rows[i]["id"] for i in range(2, len(sorted_rows), 5))
        train_rows = [r for r in sorted_rows if r["id"] not in test_ids]
        test_rows = [r for r in sorted_rows if r["id"] in test_ids]
    model = cm.fit_cost_models(train_rows, lam=0.5, march_ref_width=MARCH_W, march_ref_height=MARCH_H)
    model_all_loo = cm.fit_cost_models(sorted_rows, lam=0.5, march_ref_width=MARCH_W, march_ref_height=MARCH_H)

    def preds(rs):
        pe, pm = [], []
        for r in rs:
            e, m = _predict_from_features(model, r["features"])
            pe.append(e); pm.append(m)
        return pe, pm
    pe_tr, pm_tr = preds(train_rows)
    pe_te, pm_te = preds(test_rows)
    tests_metrics = {
        "eval": _metric_error([r["gpu_eval_ns_per_item"] for r in test_rows], pe_te),
        "march": _metric_error([r["gpu_march_ms"] for r in test_rows], pm_te),
        "eval_ns_per_item": {r["id"]: {"measured": r["gpu_eval_ns_per_item"], "predicted": p} for r, p in zip(test_rows, pe_te)},
        "march_ms": {r["id"]: {"measured": r["gpu_march_ms"], "predicted": p} for r, p in zip(test_rows, pm_te)},
    }
    train_metrics = {
        "eval": _metric_error([r["gpu_eval_ns_per_item"] for r in train_rows], pe_tr),
        "march": _metric_error([r["gpu_march_ms"] for r in train_rows], pm_tr),
    }
    # Attach predictions to rows
    for r in rows:
        pe, pm = _predict_from_features(model, r["features"])
        r["predicted_eval_ns_per_item"] = pe
        r["predicted_march_ms"] = pm
        r["split"] = "test" if r["id"] in test_ids else "train"
    calibration = {
        "experiment": "A4_cost_model_calibration",
        "description": "Linear/ridge surrogates on static USIR/SPIR-V/data features fitted to actual Vulkan timestamp timings; held-out rows are never used for the planner model.",
        "protocol": {
            "gpu_eval_points": N_GPU_POINTS, "gpu_march_width": MARCH_W, "gpu_march_height": MARCH_H,
            "gpu_iterations": GPU_ITERS, "gpu_warmup": GPU_WARMUP,
            "target_eval": "gpu_ns_per_item", "target_march": "gpu_march_ms",
            "train_rows": len(train_rows), "heldout_rows": len(test_rows), "all_rows": len(rows),
            "regularization_lambda": 0.5,
        },
        "feature_names": cm.FEATURE_NAMES,
        "model": model.to_dict(),
        "train_metrics": train_metrics,
        "heldout_metrics": {
            "eval": tests_metrics["eval"], "march": tests_metrics["march"],
        },
        "heldout_predictions": {
            "eval_ns_per_item": tests_metrics["eval_ns_per_item"],
            "march_ms": tests_metrics["march_ms"],
        },
        "all_rows_loo": {
            "eval": model_all_loo.eval_loo_metrics, "march": model_all_loo.march_loo_metrics,
        },
        "rows": rows,
        "train_ids": [r["id"] for r in train_rows],
        "heldout_ids": [r["id"] for r in test_rows],
    }
    # Save standalone calibration/model file
    MODEL_PATH.write_text(json.dumps(_jsonable({
        "schema": "usir-cost-model-v1",
        "model": model.to_dict(),
        "protocol": calibration["protocol"],
        "train_metrics": calibration["train_metrics"],
        "heldout_metrics": calibration["heldout_metrics"],
        "heldout_predictions": calibration["heldout_predictions"],
        "all_rows_loo": calibration["all_rows_loo"],
        "train_ids": calibration["train_ids"],
        "heldout_ids": calibration["heldout_ids"],
        "feature_names": cm.FEATURE_NAMES,
        "note": "Observed timings are actual Vulkan timestamps; predictions are surrogate estimates, never substituted for measured values in comparisons.",
    }), indent=2) + "\n")
    return calibration, model


# ---------------------------------------------------------------------------
# Planner decision summarization
# ---------------------------------------------------------------------------
def _summarize_candidate(r: Dict[str, Any]) -> Dict[str, Any]:
    gm = r.get("metrics", {}) or {}
    meas = r.get("gpu_measurement", {}) or {}
    return {
        "name": r.get("name"), "source_family": r.get("source_family"),
        "valid": r.get("valid"), "gpu_supported": r.get("gpu_supported"),
        "gpu_reason": r.get("gpu_reason", ""),
        "error_budget_ok": r.get("error_budget_ok"), "field_max": r.get("field_max"),
        "field_rmse": r.get("field_rmse"), "surface_rmse": r.get("surface_rmse"),
        "sign_mismatch": r.get("sign_mismatch"), "thin_feature_recall": r.get("thin_feature_recall"),
        "occupancy_iou": gm.get("occupancy_iou"), "topology_exact": gm.get("topology_exact"),
        "normal_mean_deg": gm.get("normal_mean_deg"),
        "declared_error_bound": r.get("declared_error_bound"),
        "declared_error_class": r.get("declared_error_class"),
        "bound_satisfied": r.get("bound_satisfied"),
        "semantics": r.get("semantics"), "precision": r.get("precision"),
        "asset_bytes": r.get("asset_bytes"), "payload_bytes": r.get("payload_bytes"),
        "spv_bytes": r.get("spv_bytes"), "data_bytes": r.get("data_bytes"),
        "cpu_asset_bytes": r.get("cpu_asset_bytes"), "cpu_instructions": r.get("cpu_instructions"),
        "cpu_us_per_point": r.get("cpu_us_per_point"),
        "gpu_compile_ms": r.get("gpu_compile_ms"), "gpu_instructions": r.get("gpu_instructions"),
        "gpu_registers_estimate": r.get("gpu_registers_estimate"),
        "predicted_eval_ns_per_point": r.get("predicted_eval_ns_per_point"),
        "predicted_march_ms": r.get("predicted_march_ms"),
        "gpu_eval_ns_per_point": meas.get("gpu_eval_ns_per_point") if meas.get("eval_ok") else None,
        "gpu_eval_ms_median": meas.get("gpu_eval_ms_median") if meas.get("eval_ok") else None,
        "gpu_march_ms_median": meas.get("gpu_march_ms_median") if meas.get("march_ok") else None,
        "gpu_march_hit_fraction": meas.get("gpu_march_hit_fraction") if meas.get("march_ok") else None,
        "gpu_eval_diff_max": meas.get("gpu_eval_values_diff_max") if meas.get("eval_ok") else None,
        "gpu_cache_hit": r.get("gpu_cache_hit"),
        "pareto_optimal": r.get("pareto_optimal"),
        "contract_compatible": r.get("contract_compatible"),
        "declared_lods": gm.get("declared_lods"),
    }


def _summarize_decision(dec: Dict[str, Any], include_candidates: bool = True) -> Dict[str, Any]:
    out = {
        "object": dec["object"], "objective": dec["objective"],
        "error_budget": dec["error_budget"], "budget_met": dec["budget_met"],
        "selected": dec["selected"], "selected_module": dec["selected_module"],
        "pareto_front": dec["pareto_front"], "rationale": dec["rationale"],
        "planning_sec": dec["planning_sec"], "target": dec["target"],
        "profile": dec["profile"], "cost_model_calibrated": dec["cost_model_calibrated"],
        "contract_mode": dec.get("contract_mode"), "contract_filtered": dec.get("contract_filtered"),
        "allow_empirical_downgrade": dec.get("allow_empirical_downgrade"),
        "compiler_version": dec["compiler_version"], "cache_stats": dec.get("cache_stats"),
    }
    if include_candidates:
        out["candidates"] = [_summarize_candidate(r) for r in dec["candidates"]]
    return out


def _prune_decision_for_sweep(dec: Dict[str, Any]) -> Dict[str, Any]:
    # Keep candidate summaries but avoid duplicating huge profile/features.
    out = _summarize_decision(dec, include_candidates=True)
    return out


# ---------------------------------------------------------------------------
# A5: Planner error-budget sweep
# ---------------------------------------------------------------------------
def run_budget_sweep(rt: BenchRuntime, model: cm.CostModel,
                     train_map: Dict[str, np.ndarray],
                     val_splits: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Any]:
    planner = upl.UniversalPlanner(target="vulkan_glsl", profile=ub.profile_of("vulkan_glsl"),
                                   cost_model=model, cache=rt.cache,
                                   gpu_measure_points=N_GPU_POINTS,
                                   march_width=MARCH_W, march_height=MARCH_H,
                                   gpu_iters=GPU_ITERS, measure_gpu=True)
    rows = []
    for obj in BUDGET_OBJECTS:
        tr = train_map[obj]
        for budget in BUDGETS:
            cands = build_candidate_modules(obj, budget, tr, SWEEP_FAMILIES)
            dec = planner.plan(obj, cands, budget, val_splits[obj], objective="balanced")
            row = _prune_decision_for_sweep(dec)
            row["budget"] = budget
            # best actual measured GPU candidate among eligible candidates (oracle diagnostic)
            elig = [r for r in dec["candidates"] if r.get("valid") and r.get("error_budget_ok") and r.get("gpu_supported")]
            if elig:
                bm = min(elig, key=lambda r: (r.get("gpu_measurement", {}).get("gpu_march_ms_median", 1e18)
                                              if r.get("gpu_measurement", {}).get("march_ok") else 1e18))
                row["oracle_measured_best_march_candidate"] = bm["name"]
                row["selected_is_measured_oracle_march"] = bool(bm["name"] == dec["selected"])
            else:
                row["oracle_measured_best_march_candidate"] = None
                row["selected_is_measured_oracle_march"] = None
            rows.append(row)
    feasible = sum(1 for r in rows if r["budget_met"])
    return {
        "experiment": "A5_planner_error_budget_sweep",
        "description": "UniversalPlanner (balanced objective) across objects and field-error budgets with validation-split measured constraints, calibrated GPU cost predictions and measured candidate timings.",
        "objects": BUDGET_OBJECTS, "budgets": BUDGETS,
        "runs": rows,
        "summary": {
            "runs": len(rows), "budget_feasible_runs": feasible,
            "feasible_fraction": feasible / max(len(rows), 1),
            "selected_is_measured_oracle_march_count": int(sum(bool(r["selected_is_measured_oracle_march"]) for r in rows)),
            "cache_stats": rt.cache.stats(),
        },
    }


# ---------------------------------------------------------------------------
# A6: Precision optimization under error budget
# ---------------------------------------------------------------------------
def run_precision_ablation(rt: BenchRuntime,
                           train_map: Dict[str, np.ndarray],
                           test_splits: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Any]:
    fn_curve = uf.ref_fn("curved_ripple"); fn_rabbit = uf.ref_fn("rabbit")
    tr_curve = train_map["curved_ripple"]; tr_rabbit = train_map["rabbit"]
    specs = [
        ("curved_ripple", "grid12", uf.build_sampled_grid_module(fn_curve, 12, 32, training_points=tr_curve)[0]),
        ("curved_ripple", "wavelet16", uf.build_wavelet_field_module(fn_curve, 16, 0.25, bits=32, training_points=tr_curve)[0]),
        ("curved_ripple", "symbol12", uf.build_symbol_field_module(fn_curve, 12, 4, 12, bits=32, training_points=tr_curve)[0]),
        ("curved_ripple", "tensor8", uf.build_tensor_field_module(fn_curve, 8, 3, 4, training_points=tr_curve)[0]),
        ("curved_ripple", "rbf48", uf.build_rbf_field_module(fn_curve, 48, 1.35, bits=32, training_points=tr_curve)[0]),
        ("curved_ripple", "region_d2", _make_region("curved_ripple", fn_curve, 0.05, tr_curve, max_depth=2, bits=32)),
        ("rabbit", "grid12", uf.build_sampled_grid_module(fn_rabbit, 12, 32, training_points=tr_rabbit)[0]),
        ("rabbit", "region_d2", _make_region("rabbit", fn_rabbit, 0.05, tr_rabbit, max_depth=2, bits=32)),
        ("rabbit", "rbf48", uf.build_rbf_field_module(fn_rabbit, 48, 1.35, bits=32, training_points=tr_rabbit)[0]),
    ]
    rows = []
    for obj, label, mod in specs:
        P = test_splits[obj]["field_P"]
        V = test_splits[obj]["field_V"]
        before_vals = np.asarray(ue.evaluate(mod, P), dtype=np.float64)
        before_err = np.abs(before_vals - V)
        comp_b = rt.compile(mod, error_budget=E2E_BUDGET,
                            precision=mod.nodes[mod.roots["field"]].meta.get("precision"))
        meas_b = rt.measure(mod, comp_b, tag=f"prec_b_{obj}_{label}")
        opt, stats = up.precision_optimize(mod, quant_budget=0.01, allowed_bits=(8, 16, 32))
        valid_opt = opt.validate()
        after_vals = np.asarray(ue.evaluate(opt, P), dtype=np.float64)
        after_err = np.abs(after_vals - V)
        comp_a = rt.compile(opt, error_budget=E2E_BUDGET,
                            precision=opt.nodes[opt.roots["field"]].meta.get("precision"))
        meas_a = rt.measure(opt, comp_a, tag=f"prec_a_{obj}_{label}")
        # serialization roundtrip of optimized module
        body = uir.serialize_module(opt)
        try:
            rt_mod = uir.deserialize_module(body)
            rt_ok = rt_mod.validate()["valid"] and rt_mod.structural_hash() == opt.structural_hash()
        except Exception:
            rt_ok = False
        rows.append({
            "object": obj, "family": label,
            "budget_quant": 0.01,
            "before": {
                "bytes_logical": stats["bytes_before"],
                "declared_error_bound": float(mod.nodes[mod.roots["field"]].meta.get("error_bound", 0.0)),
                "precision": mod.nodes[mod.roots["field"]].meta.get("precision"),
                "test_field_max": float(np.max(before_err)),
                "test_field_rmse": float(np.sqrt(np.mean(before_err * before_err))),
                "gpu_eval_ns_per_point": meas_b.get("gpu_eval_ns_per_item") if meas_b.get("ok") else None,
                "gpu_march_ms": meas_b.get("gpu_march_ms") if meas_b.get("ok") else None,
                "data_bytes_gpu_ssbo": comp_b.get("data_bytes"),
                "eval_spv_bytes": comp_b.get("eval_spv_bytes"),
                "eval_instructions": comp_b.get("eval_instructions"),
            },
            "after": {
                "bytes_logical": stats["bytes_after"],
                "declared_error_bound": float(opt.nodes[opt.roots["field"]].meta.get("error_bound", 0.0)),
                "precision": opt.nodes[opt.roots["field"]].meta.get("precision"),
                "test_field_max": float(np.max(after_err)),
                "test_field_rmse": float(np.sqrt(np.mean(after_err * after_err))),
                "gpu_eval_ns_per_point": meas_a.get("gpu_eval_ns_per_item") if meas_a.get("ok") else None,
                "gpu_march_ms": meas_a.get("gpu_march_ms") if meas_a.get("ok") else None,
                "data_bytes_gpu_ssbo": comp_a.get("data_bytes"),
                "eval_spv_bytes": comp_a.get("eval_spv_bytes"),
                "eval_instructions": comp_a.get("eval_instructions"),
            },
            "bits_histogram": stats["bits_histogram"],
            "quant_bound_max": stats["quant_bound_max"],
            "fallbacks": stats["fallbacks"],
            "valid": bool(valid_opt["valid"]),
            "roundtrip_stable": bool(rt_ok),
            "payload_reduction_fraction": (1.0 - stats["bytes_after"] / stats["bytes_before"]) if stats["bytes_before"] > 0 else 0.0,
            "gpu_data_bytes_unchanged": bool(comp_a.get("data_bytes") == comp_b.get("data_bytes")),
            "gpu_eval_time_changed_pct": (100.0 * (meas_a.get("gpu_eval_ns_per_item", 0.0) - meas_b.get("gpu_eval_ns_per_item", 0.0)) /
                                           max(meas_b.get("gpu_eval_ns_per_item", 1e-12), 1e-12)) if meas_a.get("ok") and meas_b.get("ok") else None,
        })
    return {
        "experiment": "A6_precision_optimization",
        "description": "Per-block FP32/FP16/INT8 precision selection under a 0.01 coefficient/field quantization budget; logical payload savings are real, while generated prototype shaders still expose a float32 SSBO.",
        "rows": rows,
        "summary": {
            "rows": len(rows),
            "all_optimized_valid": all(r["valid"] for r in rows),
            "all_roundtrip_stable": all(r["roundtrip_stable"] for r in rows),
            "mean_logical_payload_reduction_fraction": float(np.mean([r["payload_reduction_fraction"] for r in rows])),
            "gpu_data_bytes_unchanged_rows": int(sum(r["gpu_data_bytes_unchanged"] for r in rows)),
            "max_test_error_increase": float(max([r["after"]["test_field_max"] - r["before"]["test_field_max"] for r in rows])),
        },
    }


# ---------------------------------------------------------------------------
# A8: LOD + tree trimming
# ---------------------------------------------------------------------------
def run_lod_experiment(rt: BenchRuntime,
                       train_map: Dict[str, np.ndarray],
                       test_splits: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Any]:
    objs = ["curved_ripple", "rabbit"]
    trim_budgets = [1.0, 0.15, 0.09, 0.06, 0.04, 0.03]
    detail = {}
    for obj in objs:
        fn = uf.ref_fn(obj); tr = train_map[obj]
        P = test_splits[obj]["field_P"]; V = test_splits[obj]["field_V"]
        m, info = uf.build_region_field_module(f"lod_region_{obj}", fn, 0.03, max_depth=3,
                                               adapt=True, training_points=tr)
        trim_rows = []
        seen = set()
        for bud in trim_budgets:
            mt, st = up.trim_region_tree(m, bud)
            nd = mt.nodes[mt.roots["field"]]
            db = mt.data[nd.params[0]]
            nleaves = int(np.sum(np.all(db.arrays["children"] < 0, axis=1)))
            h = mt.structural_hash()
            if h in seen:
                continue
            seen.add(h)
            vals = np.asarray(ue.evaluate(mt, P), dtype=np.float64)
            comp = rt.compile(mt, error_budget=E2E_BUDGET,
                              precision=mt.nodes[mt.roots["field"]].meta.get("precision"))
            meas = rt.measure(mt, comp, tag=f"trim_{obj}_{bud}")
            trim_rows.append({
                "trim_budget": bud,
                "nodes": len(db.arrays["center"]), "active_leaves": nleaves,
                "max_depth": int(db.meta.get("max_depth", 0)),
                "declared_lods": int(nd.meta.get("lods", 1)),
                "declared_error_bound": float(nd.meta.get("error_bound", 0.0)),
                "payload_bytes": float(st["bytes_after"]),
                "test_field_max": float(np.max(np.abs(vals - V))),
                "test_field_rmse": float(np.sqrt(np.mean((vals - V) ** 2))),
                "gpu_eval_ns_per_point": meas.get("gpu_eval_ns_per_item") if meas.get("ok") else None,
                "gpu_march_ms": meas.get("gpu_march_ms") if meas.get("ok") else None,
                "gpu_data_bytes": comp.get("data_bytes"),
                "valid": bool(mt.validate()["valid"]),
                "original_nodes": len(db.arrays["center"]),
            })
        # Progressive LOD cutoff levels through compiler and GPU
        lod_rows = []
        max_depth = int(info["max_depth"])
        for k in range(max_depth + 1):
            prof = ub.profile_of("vulkan_glsl", lod=k)
            comp = rt.compile(m, profile=prof, error_budget=E2E_BUDGET,
                              precision=m.nodes[m.roots["field"]].meta.get("precision"), lod=k)
            meas = rt.measure(m, comp, tag=f"lod_{obj}_{k}")
            vals = np.asarray(ue.evaluate(m, P, lod=k), dtype=np.float64)
            # active boxes at cutoff k as selected by GLSL data plan
            active = 0
            db = m.data[list(m.data)[0]]
            children = db.arrays["children"]; depths = db.arrays["depth"]
            if k is None:
                active = int(np.sum(np.all(children < 0, axis=1)))
            else:
                stack = [0]
                while stack:
                    i = stack.pop()
                    if int(depths[i]) >= int(k) or np.all(children[i] < 0):
                        active += 1
                    else:
                        for ci in children[i]:
                            if ci >= 0: stack.append(int(ci))
            lod_rows.append({
                "level": k, "active_boxes": active,
                "declared_error_bound": float(m.nodes[m.roots["field"]].meta.get("error_bound", 0.0)),
                "test_field_max": float(np.max(np.abs(vals - V))),
                "test_field_rmse": float(np.sqrt(np.mean((vals - V) ** 2))),
                "gpu_eval_ns_per_point": meas.get("gpu_eval_ns_per_item") if meas.get("ok") else None,
                "gpu_march_ms": meas.get("gpu_march_ms") if meas.get("ok") else None,
                "gpu_data_bytes": comp.get("data_bytes"),
                "compile_ms": comp.get("compile_ms"),
                "valid": bool(comp.get("supported")),
            })
        lm = um.lod_metrics(m, obj, test_splits[obj])
        detail[obj] = {
            "base_region": {"nodes": info["nodes"], "leaves": info["leaves"],
                            "max_depth": info["max_depth"],
                            "training_leaf_max_error": info["training_leaf_max_error"]},
            "trimming": trim_rows,
            "progressive_lod_levels": lod_rows,
            "lod_metric_on_test": lm,
        }
    return {
        "experiment": "A8_lod_and_error_tree_trimming",
        "description": "Error-budget octree trimming and progressive LOD cutoff compiled into different GPU data plans; actual test error, declared bounds, payload and Vulkan timings.",
        "objects": objs, "detail": detail,
        "summary": {
            "objects": len(objs),
            "trim_variants_measured": sum(len(detail[o]["trimming"]) for o in objs),
            "lod_levels_measured": sum(len(detail[o]["progressive_lod_levels"]) for o in objs),
            "all_trim_modules_valid": all(r["valid"] for o in objs for r in detail[o]["trimming"]),
            "all_lod_gpu_compiled": all(r["valid"] for o in objs for r in detail[o]["progressive_lod_levels"]),
            "lod_monotone": {o: bool(detail[o]["lod_metric_on_test"].get("lod_monotone")) for o in objs},
        },
    }


# ---------------------------------------------------------------------------
# A9: Serialization / cache / failure audit
# ---------------------------------------------------------------------------
def run_cache_determinism_audit() -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str = ""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    # deterministic module build/serialization
    m1 = uf.build_analytic_module("mechanical_assembly", redundant=True)
    m2 = uf.build_analytic_module("mechanical_assembly", redundant=True)
    s1 = uir.serialize_module(m1); s2 = uir.serialize_module(m2)
    add("deterministic_build_and_usir_bytes", s1 == s2 and m1.structural_hash() == m2.structural_hash(),
        f"sha256={m1.structural_hash()[:16]}, bytes={len(s1)}")
    m3 = uir.deserialize_module(s1)
    add("usir_roundtrip_hash_and_validation", m3.structural_hash() == m1.structural_hash() and m3.validate()["valid"] and uir.serialize_module(m3) == s1)
    # CRC rejection
    bad = bytearray(s1); bad[-1] ^= 0x01
    try:
        uir.deserialize_module(bytes(bad)); ok_crc = False
    except Exception:
        ok_crc = True
    add("usir_corrupt_crc_rejected", ok_crc)
    # parameter validation rejection
    rejected = 0
    try:
        mm = uir.Module("bad"); cc = mm.add("coord"); mm.add("sphere", (cc,), (-1.0,))
    except Exception:
        rejected += 1
    try:
        mm = uir.Module("bad"); cc = mm.add("coord"); mm.add("sphere", (cc,), (float("nan"),))
    except Exception:
        rejected += 1
    try:
        mm = uir.Module("bad"); mm.add("unknown_op")
    except Exception:
        rejected += 1
    add("invalid_parameter_and_operation_rejected", rejected == 3, f"{rejected}/3")
    # missing root validation
    mm = uir.Module("noroot"); cc = mm.add("coord"); mm.add("sphere", (cc,), (0.2,))
    v = mm.validate()
    add("missing_root_validation_failure", not v["valid"])
    # USC1 container CRC and header
    mod_ok = uf.build_analytic_module("sphere", redundant=False)
    comp = ub.compile_gpu(mod_ok, profile=ub.profile_of("vulkan_glsl"))
    asset = comp.get("asset_container", b"")
    hdr = ub.unpack_asset_header(asset) if asset else {}
    add("usc1_container_valid_header_and_magic", bool(asset and hdr.get("magic") == "USC1" and hdr.get("module_sha256") == mod_ok.structural_hash()),
        f"asset_bytes={len(asset)}")
    bad_asset = bytearray(asset); bad_asset[-2] ^= 0x55
    try:
        ub.unpack_asset_header(bytes(bad_asset)); ok_asset_crc = False
    except Exception:
        ok_asset_crc = True
    add("usc1_corrupt_crc_rejected", ok_asset_crc)
    # cache determinism, hits, invalidation
    cache_dir = Path("/tmp/opencode/usir_universal_cache_audit")
    shutil.rmtree(cache_dir, ignore_errors=True)
    cache = upl.CompilationCache(cache_dir)
    grid = uf.build_sampled_grid_module(uf.ref_fn("curved_ripple"), 12, 32,
                                        training_points=uf.make_training_points("curved_ripple", 300))[0]
    key = upl.cache_key(grid, "vulkan_glsl", ub.profile_of("vulkan_glsl"),
                        options={"root": "field"}, error_budget=E2E_BUDGET,
                        precision=grid.nodes[grid.roots["field"]].meta.get("precision"), lod=None)
    t0 = time.perf_counter()
    c1 = upl.compile_cached(grid, target="vulkan_glsl", profile=ub.profile_of("vulkan_glsl"),
                            cache=cache, options={"root": "field"}, error_budget=E2E_BUDGET,
                            precision=grid.nodes[grid.roots["field"]].meta.get("precision"))
    first_wall_ms = (time.perf_counter() - t0) * 1000.0
    sha1 = c1["eval"]["spv_sha256"]
    t0 = time.perf_counter()
    c2 = upl.compile_cached(grid, target="vulkan_glsl", profile=ub.profile_of("vulkan_glsl"),
                            cache=cache, options={"root": "field"}, error_budget=E2E_BUDGET,
                            precision=grid.nodes[grid.roots["field"]].meta.get("precision"))
    hit_wall_ms = (time.perf_counter() - t0) * 1000.0
    sha2 = c2["eval"]["spv_sha256"]
    add("compilation_cache_hit_byte_identical_spirv", bool(c2.get("cache_hit")) and sha1 == sha2 and c1["eval"].get("valid"),
        f"first_wall_ms={first_wall_ms:.1f}, hit_wall_ms={hit_wall_ms:.2f}, sha={sha1[:16]}")
    # different error budget -> new key and miss
    key_b = upl.cache_key(grid, "vulkan_glsl", ub.profile_of("vulkan_glsl"),
                          options={"root": "field"}, error_budget=E2E_BUDGET + 0.01,
                          precision=grid.nodes[grid.roots["field"]].meta.get("precision"), lod=None)
    add("cache_key_sensitive_to_error_budget_precision_lod_target", key != key_b and
        key != upl.cache_key(grid, "vulkan_glsl", ub.profile_of("vulkan_glsl"), options={"root": "field"},
                             error_budget=E2E_BUDGET, precision="fp16", lod=None) and
        key != upl.cache_key(grid, "vulkan_glsl", ub.profile_of("vulkan_glsl"), options={"root": "field"},
                             error_budget=E2E_BUDGET, precision=grid.nodes[grid.roots["field"]].meta.get("precision"), lod=2))
    # corrupt cached payload -> invalidation and recompilation
    payload_file = cache_dir / "data" / f"{key}.bin"
    raw = bytearray(payload_file.read_bytes()); raw[0] ^= 0xFF; payload_file.write_bytes(bytes(raw))
    c3 = upl.compile_cached(grid, target="vulkan_glsl", profile=ub.profile_of("vulkan_glsl"),
                            cache=cache, options={"root": "field"}, error_budget=E2E_BUDGET,
                            precision=grid.nodes[grid.roots["field"]].meta.get("precision"))
    add("cache_corrupt_payload_invalidated_and_recompiled",
        bool(cache.invalidated >= 1 and not c3.get("cache_hit") and c3.get("eval", {}).get("spv_sha256") == sha1),
        f"invalidated={cache.invalidated}, hits={cache.hits}, misses={cache.misses}")
    # unsupported gradient target and constant budget rejection
    gm = uir.Module("gt", intern=True); cc = gm.add("coord"); sp = gm.add("sphere", (cc,), (0.5,)); gnode = gm.add("gradient", (sp,), ()); gm.set_root("gradient", gnode)
    gr = ub.compile_target(gm, target="vulkan_glsl", profile=ub.profile_of("vulkan_glsl"), root="gradient")
    add("gradient_node_graceful_target_rejection", (not gr.get("supported")) and "gradient" in str(gr.get("reason", "")).lower())
    small = ub.compile_target(grid, target="vulkan_glsl", profile=ub.profile_of("vulkan_glsl", max_const_floats=16))
    add("oversized_constant_data_graceful_rejection", (not small.get("supported")) and ("max_const" in str(small.get("reason", "")) or "exceeds" in str(small.get("reason", ""))))
    # SPIR-V validation and disassembly metadata
    add("spirv_val_passes_generated_kernels", bool(c1["eval"].get("valid") and c1["march"].get("valid") and c1["eval"]["spirv_stats"].get("instructions", 0) > 0),
        f"eval_instr={c1['eval']['spirv_stats'].get('instructions')}, march_instr={c1['march']['spirv_stats'].get('instructions')}")
    # GPU runner differential check on cached module
    meas = ub.run_gpu_eval(c1["eval"]["spv_path"], np.random.default_rng(1).uniform(-0.5, 0.5, (512, 3)),
                           iters=3, warmup=1, tmp_tag="audit_grid", data_path=c1.get("data_path"))
    cpu = ue.evaluate(grid, np.random.default_rng(1).uniform(-0.5, 0.5, (512, 3)))
    diff = float(np.max(np.abs(meas["values"] - cpu))) if meas.get("ok") else None
    add("gpu_eval_matches_cpu_within_float32_1e4", bool(meas.get("ok") and diff is not None and diff < 1e-4),
        f"diff={diff}")
    return {
        "experiment": "A9_cache_serialization_failures",
        "description": "Deterministic USIR1/USC1 serialization and CRC rejection, validation failures, content-addressed cache hit/invalidation, SPIR-V validation and explicit unsupported target diagnostics.",
        "checks": checks,
        "cache_stats_audit": cache.stats(),
        "timings": {"first_compile_wall_ms": first_wall_ms, "cache_hit_wall_ms": hit_wall_ms,
                    "speedup": first_wall_ms / max(hit_wall_ms, 1e-6)},
        "summary": {"total_checks": len(checks), "passed": int(sum(c["ok"] for c in checks)),
                    "all_passed": all(c["ok"] for c in checks)},
    }


# ---------------------------------------------------------------------------
# A7 + A10: End-to-end planner, geometry/topology/ray validation and existing paths
# ---------------------------------------------------------------------------
def _ray_compare(hit_pred: np.ndarray, hit_ref: np.ndarray) -> Dict[str, Any]:
    mask_pred = hit_pred >= 0
    mask_ref = hit_ref >= 0
    union = int(np.sum(mask_pred | mask_ref))
    inter = int(np.sum(mask_pred & mask_ref))
    both = mask_pred & mask_ref
    iou = inter / union if union else 1.0
    depth_rmse = float(np.sqrt(np.mean((hit_pred[both] - hit_ref[both]) ** 2))) if np.any(both) else 0.0
    depth_max = float(np.max(np.abs(hit_pred[both] - hit_ref[both]))) if np.any(both) else 0.0
    return {
        "ray_hit_iou": float(iou),
        "ray_depth_rmse": depth_rmse,
        "ray_depth_max": depth_max,
        "ray_hit_fraction_pred": float(np.mean(mask_pred)),
        "ray_hit_fraction_ref": float(np.mean(mask_ref)),
        "ray_agreement": float(np.mean(mask_pred == mask_ref)),
    }


def run_e2e_and_validation(rt: BenchRuntime, model: cm.CostModel,
                           train_map: Dict[str, np.ndarray],
                           val_splits: Dict[str, Dict[str, np.ndarray]],
                           test_splits: Dict[str, Dict[str, np.ndarray]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    planner = upl.UniversalPlanner(target="vulkan_glsl", profile=ub.profile_of("vulkan_glsl"),
                                   cost_model=model, cache=rt.cache,
                                   gpu_measure_points=N_GPU_POINTS,
                                   march_width=MARCH_W, march_height=MARCH_H,
                                   gpu_iters=GPU_ITERS, measure_gpu=True)
    e2e_rows = []
    validation_rows = []
    selected_modules: Dict[str, Module] = {}
    candidates_cache: Dict[str, Dict[str, Module]] = {}
    for obj in SHAPES:
        tr = train_map[obj]
        cands = build_candidate_modules(obj, E2E_BUDGET, tr, E2E_FAMILIES)
        candidates_cache[obj] = cands
        dec = planner.plan(obj, cands, E2E_BUDGET, val_splits[obj], objective="balanced")
        selected = cands[dec["selected"]]
        selected_modules[obj] = selected
        row = _summarize_decision(dec, include_candidates=True)
        # recover measured fields of selected candidate
        sel_rec = None
        for r in dec["candidates"]:
            if r.get("name") == dec["selected"]:
                sel_rec = r; break
        if sel_rec is not None:
            row["selected_details"] = _summarize_candidate(sel_rec)
        row["object"] = obj
        # test-split geometry metrics
        test_metrics = um.geometric_metrics(selected, obj, test_splits[obj], root="field")
        test_lod = um.lod_metrics(selected, obj, test_splits[obj], root="field")
        row["test_metrics"] = test_metrics
        row["test_lod"] = test_lod
        row["validation_vs_test_field_max_gap"] = (
            float(test_metrics.get("field_max", 0.0) - sel_rec.get("field_max", 0.0))
            if sel_rec is not None and test_metrics.get("valid") else None
        )
        # actual GPU ray-march validation at fixed 96x72 camera
        fn = uf.ref_fn(obj)
        hit_ref = ub.cpu_ray_march(fn, RAY_W, RAY_H, step_factor=1.0)
        comp = rt.compile(selected, error_budget=E2E_BUDGET,
                          precision=selected.nodes[selected.roots["field"]].meta.get("precision"))
        mr = ub.run_gpu_march(comp["march"]["spv_path"], RAY_W, RAY_H,
                              iters=GPU_ITERS, warmup=GPU_WARMUP,
                              tmp_tag=f"ray_{obj}", data_path=comp.get("data_path"))
        if mr.get("ok"):
            hit_pred = np.asarray(mr["values"], dtype=np.float64).reshape(RAY_H, RAY_W)
            ray = _ray_compare(hit_pred, hit_ref)
            ray["gpu_march_ms_96x72"] = float(mr["gpu_ms_median"])
            _RAY_FIG_DATA[obj] = {"ref": hit_ref, "pred": hit_pred}
        else:
            ray = {"error": mr.get("reason", "gpu march failed")}
        row["ray_validation"] = ray
        e2e_rows.append(row)
        validation_rows.append({
            "object": obj, "selected": dec["selected"],
            "source_family": selected.source_family,
            "semantics": test_metrics.get("declared_semantics"),
            "error_class": test_metrics.get("declared_error_class"),
            "declared_error_bound": test_metrics.get("declared_error_bound"),
            "bound_satisfied_on_test": test_metrics.get("bound_satisfied"),
            "validation_field_max": sel_rec.get("field_max") if sel_rec else None,
            "test_metrics": test_metrics,
            "test_lod": test_lod,
            "ray_validation": ray,
        })
    # Objective sensitivity on curved_ripple (same candidate set and validation split)
    obj = "curved_ripple"
    objective_rows = []
    for objective in ["min_bytes", "min_error", "min_predicted_gpu", "min_measured_gpu", "balanced"]:
        dec = planner.plan(obj, candidates_cache[obj], E2E_BUDGET, val_splits[obj], objective=objective)
        objective_rows.append({
            "objective": objective, "selected": dec["selected"], "budget_met": dec["budget_met"],
            "pareto_front": dec["pareto_front"],
            "selected_asset_bytes": next((c.get("asset_bytes") for c in dec["candidates"] if c["name"] == dec["selected"]), None),
            "selected_field_max": next((c.get("field_max") for c in dec["candidates"] if c["name"] == dec["selected"]), None),
            "selected_predicted_march_ms": next((c.get("predicted_march_ms") for c in dec["candidates"] if c["name"] == dec["selected"]), None),
            "selected_measured_march_ms": next((c.get("gpu_measurement", {}).get("gpu_march_ms_median") for c in dec["candidates"] if c["name"] == dec["selected"]), None),
            "rationale": dec["rationale"],
        })
    # Semantic contract ablation: allowing empirical downgrade on analytic CSG shapes
    contract_ablation = []
    for obj_c in ["aircraft_assembly", "repeated_architecture"]:
        strict = planner.plan(obj_c, candidates_cache[obj_c], E2E_BUDGET, val_splits[obj_c],
                              objective="balanced", allow_empirical_downgrade=False)
        loose = planner.plan(obj_c, candidates_cache[obj_c], E2E_BUDGET, val_splits[obj_c],
                             objective="balanced", allow_empirical_downgrade=True)
        def sel_metrics(dec):
            mod = candidates_cache[obj_c][dec["selected"]]
            tm = um.geometric_metrics(mod, obj_c, test_splits[obj_c], root="field")
            return {
                "selected": dec["selected"], "contract_mode": dec.get("contract_mode"),
                "validation_field_max": next((c.get("field_max") for c in dec["candidates"] if c["name"] == dec["selected"]), None),
                "test_field_max": tm.get("field_max"), "test_occupancy_iou": tm.get("occupancy_iou"),
                "test_topology_exact": tm.get("topology_exact"),
                "asset_bytes": next((c.get("asset_bytes") for c in dec["candidates"] if c["name"] == dec["selected"]), None),
                "measured_gpu_march_ms": next((c.get("gpu_measurement", {}).get("gpu_march_ms_median") for c in dec["candidates"] if c["name"] == dec["selected"]), None),
            }
        contract_ablation.append({
            "object": obj_c, "budget": E2E_BUDGET,
            "strict_contract": sel_metrics(strict),
            "allow_empirical_downgrade": sel_metrics(loose),
        })
    # Existing execution-path CPU/GPU comparisons
    P_ex = np.random.default_rng(5151).uniform(-0.62, 0.62, size=(4096, 3))
    existing_paths = []
    # analytical CSG direct reference path vs USIR optimized IR
    for nm in ["mechanical_assembly", "aircraft_assembly", "repeated_architecture", "thin_concavity"]:
        fn = uf.ref_fn(nm)
        parts = uf.REFERENCE_DEFS[nm]["parts"]
        mod = optimize_exact(nm)
        direct = lambda: uf.evaluate_parts_reference(parts, P_ex)
        usir = lambda: ue.evaluate(mod, P_ex)
        t_direct = _bench_cpu(direct, repeats=3)
        t_usir = _bench_cpu(usir, repeats=3)
        diff = float(np.max(np.abs(np.asarray(direct()) - np.asarray(usir()))))
        comp = rt.compile(mod, error_budget=E2E_BUDGET,
                          precision=mod.nodes[mod.roots["field"]].meta.get("precision"))
        meas = rt.measure(mod, comp, tag=f"exist_{nm}")
        existing_paths.append({
            "path": "field_primitives.evaluate_parts_reference",
            "object": nm,
            "existing_cpu_us_per_point": float(t_direct * 1e6 / len(P_ex)),
            "usir_cpu_us_per_point": float(t_usir * 1e6 / len(P_ex)),
            "usir_over_existing_cpu_ratio": float(t_usir / max(t_direct, 1e-12)),
            "max_abs_difference": diff,
            "usir_gpu_eval_ns_per_point": meas.get("gpu_eval_ns_per_item") if meas.get("ok") else None,
            "usir_gpu_march_ms": meas.get("gpu_march_ms") if meas.get("ok") else None,
        })
    # MESP / GLDCL / structure existing evaluators
    m_mesp, fn_mesp = uf.build_mesp_sphere_module()
    m_gldcl, fn_gldcl = uf.build_gldcl_twisted_module()
    import sdf_grammar as sg
    bb = sg.ProgramBuilder()
    cc0 = bb.primitive("sphere", (0.0, 0.0, 0.0, 0.40))
    cc1 = bb.primitive("rounded_box", (0.18, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.20, 0.12, 0.10, 0.03))
    prog = bb.build(bb.combine("smooth_union", cc0, cc1, 0.03))
    m_gram = uf.from_sdf_grammar_program(prog)
    for label, source, existing_fn, mod in [
        ("mesp_sphere_torus", "mesp_core.evaluate", fn_mesp, m_mesp),
        ("gldcl_twisted_box", "gldcl warp reference", fn_gldcl, m_gldcl),
        ("structure_program", "sdf_grammar.Program.eval", lambda P: np.asarray(prog.eval(P)).reshape(-1), m_gram),
    ]:
        t_ex = _bench_cpu(lambda: existing_fn(P_ex), repeats=3)
        t_us = _bench_cpu(lambda: ue.evaluate(mod, P_ex), repeats=3)
        diff = float(np.max(np.abs(np.asarray(existing_fn(P_ex)) - np.asarray(ue.evaluate(mod, P_ex)))))
        comp = rt.compile(mod, error_budget=E2E_BUDGET,
                          precision=mod.nodes[mod.roots["field"]].meta.get("precision"))
        meas = rt.measure(mod, comp, tag=f"exist_{label}")
        existing_paths.append({
            "path": source, "object": label,
            "existing_cpu_us_per_point": float(t_ex * 1e6 / len(P_ex)),
            "usir_cpu_us_per_point": float(t_us * 1e6 / len(P_ex)),
            "usir_over_existing_cpu_ratio": float(t_us / max(t_ex, 1e-12)),
            "max_abs_difference": diff,
            "usir_gpu_eval_ns_per_point": meas.get("gpu_eval_ns_per_item") if meas.get("ok") else None,
            "usir_gpu_march_ms": meas.get("gpu_march_ms") if meas.get("ok") else None,
        })
    # Production benchmark context, deliberately separate protocol and never merged
    prod_path = ROOT / "assets" / "algorithms" / "comparison.json"
    prod_ctx: Dict[str, Any] = {}
    if prod_path.exists():
        pd = json.loads(prod_path.read_text())
        prod_ctx = {
            "source": "assets/algorithms/comparison.json",
            "protocol_note": "Production 25-codec rabbit benchmark with its own construction, renderer, image and metrics protocol; included only as context, never merged with USIR campaign rows.",
            "gpu": pd.get("gpu"),
            "uncompressedGridBytes": pd.get("uncompressedGridBytes"),
            "originalMeshBytes": pd.get("originalMeshBytes"),
            "algorithm_count": len(pd.get("algorithms", [])),
            "algorithms": [
                {k: a.get(k) for k in ("name", "coreBytes", "fileBytes", "ratioVsMesh",
                                       "surfaceRms", "finestRayMs", "autoRayMs", "lods")}
                for a in pd.get("algorithms", [])
            ],
        }
    # Old compiler prototype context (also separate)
    old_ctx: Dict[str, Any] = {}
    old_path = PROTO_DIR / "compiler_results.json"
    if old_path.exists():
        od = json.loads(old_path.read_text())
        om = od.get("metrics", {})
        old_ctx = {
            "source": "assets/prototypes/compiler_results.json",
            "protocol_note": "Preceding Prompt-XX minimal SDF-IR MVC prototype on one rabbit-like model; different experiment/protocol and not merged with USIR measurements.",
            "status": od.get("status"),
            "summary": {
                "ir": om.get("ir", {}),
                "programs": {k: om.get("programs", {}).get(k) for k in
                             ("baseline_field_instructions", "optimized_field_instructions",
                              "baseline_field_program_bytes", "optimized_field_program_bytes")},
                "timing": om.get("timing", {}),
            },
        }
    # summary
    sel_recs = [r.get("selected_details", {}) for r in e2e_rows]
    e2e_summary = {
        "objects": len(e2e_rows),
        "budget_met_count": int(sum(r["budget_met"] for r in e2e_rows)),
        "objectives": "balanced",
        "selected_names": {r["object"]: r["selected"] for r in e2e_rows},
        "selected_gpu_eval_ns_median": float(np.median([r.get("gpu_eval_ns_per_point") for r in sel_recs if r.get("gpu_eval_ns_per_point") is not None])),
        "selected_gpu_march_ms_median": float(np.median([r.get("gpu_march_ms_median") for r in sel_recs if r.get("gpu_march_ms_median") is not None])),
        "selected_asset_bytes_median": float(np.median([r.get("asset_bytes") for r in sel_recs if r.get("asset_bytes") is not None])),
        "cache_stats": rt.cache.stats(),
    }
    a7 = {
        "experiment": "A7_geometry_topology_ray_validation",
        "description": "Held-out test-split geometry, normal, sign, occupancy, thin-feature and topology metrics plus actual GPU ray-march comparison for each end-to-end selected representation.",
        "rows": validation_rows,
        "summary": {
            "objects": len(validation_rows),
            "topology_exact_count": int(sum(bool(r["test_metrics"].get("topology_exact")) for r in validation_rows if r["test_metrics"].get("valid"))),
            "mean_occupancy_iou": float(np.mean([r["test_metrics"].get("occupancy_iou", 0.0) for r in validation_rows])),
            "mean_thin_recall": float(np.mean([r["test_metrics"].get("thin_feature_recall", 0.0) for r in validation_rows])),
            "mean_ray_hit_iou": float(np.mean([r["ray_validation"].get("ray_hit_iou", 0.0) for r in validation_rows
                                               if "ray_hit_iou" in r["ray_validation"]])),
            "max_test_field_max": float(max(r["test_metrics"].get("field_max", 0.0) for r in validation_rows
                                            if r["test_metrics"].get("valid"))),
            "empirical_bound_satisfied_on_test": int(sum(bool(r["test_metrics"].get("bound_satisfied")) for r in validation_rows)),
        },
    }
    a10 = {
        "experiment": "A10_end_to_end_planner_and_existing_paths",
        "description": "End-to-end planner decisions across all eight shapes, objective sensitivity, actual selected-kernel GPU measurements, CPU/GPU comparisons with existing execution paths and separate production-protocol context.",
        "budget": E2E_BUDGET, "runs": e2e_rows,
        "objective_sensitivity": {"object": "curved_ripple", "budget": E2E_BUDGET, "rows": objective_rows},
        "semantic_contract_ablation": contract_ablation,
        "existing_paths": existing_paths,
        "production_context": prod_ctx,
        "preceding_compiler_context": old_ctx,
        "summary": e2e_summary,
    }
    return a7, a10


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def make_figures(results: Dict[str, Any]) -> List[Dict[str, str]]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.25,
                         "figure.dpi": 150, "savefig.bbox": "tight"})
    figs: List[Dict[str, str]] = []

    def save(fig, name, caption, close=True):
        path = FIG_DIR / name
        fig.savefig(path)
        if close:
            plt.close(fig)
        figs.append({"path": f"docs/report/figures/prototypes/{name}", "caption": caption})

    # 1 architecture diagram
    fig, ax = plt.subplots(figsize=(11.2, 4.7))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.4); ax.axis("off")
    boxes = [
        (0.25, 3.65, 2.05, 1.15, "#e8f1f5", "Source families\nanalytic • CSG • structural\nMESP/GLDCL • basis/data\nspectral/RBF/TT/neural/hybrid"),
        (2.75, 3.65, 2.05, 1.15, "#dcece6", "USIR typed DAG\nsemantics • error • Lipschitz\nhash-consed params/data\nUSIR1 canonical bytes + CRC"),
        (5.25, 3.65, 2.05, 1.15, "#f5e9d5", "Bounded passes\ncanonical • algebraic • CSE/DCE\nstructural factoring • e-graph\nprecision • error trim"),
        (7.75, 3.65, 2.05, 1.15, "#efe0ee", "Planner + cost model\nvalidation constraints\nPareto • calibrated surrogates\nmeasured GPU verification"),
        (10.15, 3.65, 1.60, 1.15, "#e2e8f7", "Targets / runner\nCPU reference\nGLSL/SPIR-V (glslc)\nactual Vulkan timing"),
    ]
    for x, y, w, h, col, txt in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
                                    fc=col, ec="#35424a", lw=1.0))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.3)
    for x0, x1 in [(2.30, 2.75), (4.80, 5.25), (7.30, 7.75), (9.80, 10.15)]:
        ax.add_patch(FancyArrowPatch((x0, 4.22), (x1, 4.22), arrowstyle="-|>", mutation_scale=10, lw=1.1, color="#35424a"))
    # bottom strip
    ax.add_patch(FancyBboxPatch((0.25, 1.35), 11.50, 1.45, boxstyle="round,pad=0.03,rounding_size=0.08",
                                fc="#f7f7f4", ec="#58656b", lw=0.9))
    ax.text(0.45, 2.48, "Preserved contracts (per node/root): exact SDF • conservative SDF • zero-set-only implicit • approximate field • sampled field; distance/zero-set/sign class; error bound + class; Lipschitz bound + class; gradient availability; precision; LOD count; value bound; provenance; preserve/ray-step flags.",
            fontsize=7.2, va="top")
    ax.text(0.45, 1.93, "A1 family contract audit   A2 bounded pass ablation   A3 target compilation   A4 GPU cost calibration   A5 budget sweep   A6 precision optimization   A7 geometry/topology/ray validation   A8 LOD/trimming   A9 cache/serialization/failures   A10 end-to-end planner + existing paths",
            fontsize=6.8, va="top")
    ax.text(0.25, 0.80, "Deterministic asset container: USC1(header, target/profile, roots+contracts, payload SPIR-V/CPU, data, USIR1 module, CRC32); content-addressed cache key covers module hash, compiler version, target/profile, options, error budget, precision, LOD.",
            fontsize=7.2)
    ax.text(0.25, 0.32, "Research prototype only: production runtime, shaders, 25 codecs and .sdfc/FLDD compatibility remain unchanged.",
            fontsize=7.2, color="#7a3b1d")
    save(fig, "universal_compiler_architecture.png",
         "Universal SDF representation compiler architecture, semantic contract classes and the ten controlled experiments.")

    # 2 pass ablation
    a2 = results["experiments"]["A2_pass_ablation"]
    st = a2["stages"]
    labels = [r["stage"] for r in st]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4))
    axes[0].plot(labels, [r["nodes_total"] for r in st], marker="o", label="nodes total")
    axes[0].plot(labels, [r["nodes_reachable"] for r in st], marker="s", label="reachable")
    axes[0].set_title("IR nodes through bounded passes")
    axes[0].tick_params(axis="x", rotation=35); axes[0].set_ylabel("nodes"); axes[0].legend(fontsize=7)
    axes[1].plot(labels, [r["usir_bytes"] / 1024.0 for r in st], marker="o", label="USIR1 KiB")
    axes[1].plot(labels, [r["eval_instructions"] for r in st], marker="s", label="eval SPIR-V instr")
    axes[1].set_title("Serialized IR and SPIR-V size")
    axes[1].tick_params(axis="x", rotation=35); axes[1].legend(fontsize=7)
    axes[2].plot(labels, [r["gpu_eval_ns_per_point"] for r in st], marker="o", label="GPU eval ns/pt")
    axes[2].plot(labels, [r["gpu_march_ms"] * 1000.0 for r in st], marker="s", label="GPU march µs")
    axes[2].set_yscale("log")
    axes[2].set_title("Actual Vulkan timings (log scale)")
    axes[2].tick_params(axis="x", rotation=35); axes[2].legend(fontsize=7)
    fig.suptitle("A2: optimization ablation on redundant repeated-architecture CSG (exact equivalence max %.2e)" % a2["summary"]["max_equivalence_error"], fontsize=9)
    save(fig, "universal_pass_ablation.png",
         "A2 pass ablation: nodes, serialized bytes, SPIR-V instructions and actual Vulkan timings.")

    # 3 target compilation
    a3 = results["experiments"]["A3_target_compilation"]
    mods = a3["modules"]; profiles = list(mods[0]["targets"].keys())
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.6))
    x = np.arange(len(mods)); w = 0.25
    for j, p in enumerate(profiles):
        axes[0, 0].bar(x + (j - 1) * w, [m["targets"][p]["eval_compile_ms"] or 0 for m in mods], width=w, label=p)
        axes[0, 1].bar(x + (j - 1) * w, [m["targets"][p]["eval_spv_bytes"] or 0 for m in mods], width=w, label=p)
    axes[0, 0].set_title("GLSL+SPIR-V compile time per eval shader"); axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels([m["module"] for m in mods], rotation=25, ha="right")
    axes[0, 0].set_ylabel("ms"); axes[0, 0].legend(fontsize=6.5)
    axes[0, 1].set_title("Eval SPIR-V bytes by target profile"); axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels([m["module"] for m in mods], rotation=25, ha="right")
    axes[0, 1].set_ylabel("bytes"); axes[0, 1].legend(fontsize=6.5)
    for j, p in enumerate(profiles):
        axes[1, 0].bar(x + (j - 1) * w, [m["targets"][p]["gpu"]["gpu_eval_ns_per_item"] if m["targets"][p]["gpu"].get("ok") else np.nan for m in mods], width=w, label=p)
    axes[1, 0].set_title("Actual Vulkan eval ns per sample"); axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels([m["module"] for m in mods], rotation=25, ha="right")
    axes[1, 0].set_ylabel("ns/point"); axes[1, 0].set_yscale("log"); axes[1, 0].legend(fontsize=6.5)
    # CPU vs GPU eval and diff
    cpu_us = [m["cpu"]["eval_us_per_point_1024"] or np.nan for m in mods]
    gpu_ns = [(m["targets"][profiles[0]]["gpu"]["gpu_eval_ns_per_item"] if m["targets"][profiles[0]]["gpu"].get("ok") else np.nan) for m in mods]
    xx = np.arange(len(mods))
    axes[1, 1].bar(xx - 0.16, [v * 1000 for v in cpu_us], width=0.32, label="CPU ref ns/pt (×1000)")
    axes[1, 1].bar(xx + 0.16, gpu_ns, width=0.32, label="GPU O ns/pt")
    axes[1, 1].set_yscale("log"); axes[1, 1].set_xticks(xx); axes[1, 1].set_xticklabels([m["module"] for m in mods], rotation=25, ha="right")
    axes[1, 1].set_title("CPU reference vs actual GPU evaluation"); axes[1, 1].legend(fontsize=6.5)
    fig.suptitle("A3: target-specific CPU / GLSL / SPIR-V compilation and GPU differential validation", fontsize=9)
    save(fig, "universal_target_compilation.png",
         "A3 target compilation: compile time, SPIR-V size, actual GPU eval time and CPU/GPU comparison.")

    # 4 cost model
    a4 = results["experiments"]["A4_cost_model_calibration"]
    rows = a4["rows"]
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.6))
    for split, marker, col in [("train", "o", "#2c6e8f"), ("test", "^", "#c24b2a")]:
        rs = [r for r in rows if r["split"] == split]
        me = [r["gpu_eval_ns_per_item"] for r in rs]; pe = [r["predicted_eval_ns_per_item"] for r in rs]
        mm = [r["gpu_march_ms"] for r in rs]; pm = [r["predicted_march_ms"] for r in rs]
        axes[0, 0].scatter(me, pe, marker=marker, c=col, label=split, s=24, alpha=0.85)
        axes[0, 1].scatter(mm, pm, marker=marker, c=col, label=split, s=24, alpha=0.85)
    for ax, ttl, key in [(axes[0, 0], "Eval ns/sample: predicted vs measured", "eval"),
                         (axes[0, 1], "March ms: predicted vs measured", "march")]:
        lo = min([r["gpu_eval_ns_per_item"] if key == "eval" else r["gpu_march_ms"] for r in rows] +
                 [r["predicted_eval_ns_per_item"] if key == "eval" else r["predicted_march_ms"] for r in rows])
        hi = max([r["gpu_eval_ns_per_item"] if key == "eval" else r["gpu_march_ms"] for r in rows] +
                 [r["predicted_eval_ns_per_item"] if key == "eval" else r["predicted_march_ms"] for r in rows])
        ax.plot([lo * 0.8, hi * 1.25], [lo * 0.8, hi * 1.25], "k--", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("measured"); ax.set_ylabel("predicted")
        ax.set_title(ttl + f" (test R²={a4['heldout_metrics'][key]['r2']:.3f})")
        ax.legend(fontsize=7)
    # residuals test bars
    test_rows = [r for r in rows if r["split"] == "test"]
    ids = [r["id"] for r in test_rows]
    x = np.arange(len(ids))
    axes[1, 0].bar(x - 0.18, [100 * (r["predicted_eval_ns_per_item"] - r["gpu_eval_ns_per_item"]) / max(r["gpu_eval_ns_per_item"], 1e-9) for r in test_rows], width=0.36, label="eval % err")
    axes[1, 0].bar(x + 0.18, [100 * (r["predicted_march_ms"] - r["gpu_march_ms"]) / max(r["gpu_march_ms"], 1e-9) for r in test_rows], width=0.36, label="march % err")
    axes[1, 0].axhline(0, color="k", lw=0.7)
    axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(ids, rotation=40, ha="right", fontsize=6.5)
    axes[1, 0].set_title("Held-out relative prediction error"); axes[1, 0].legend(fontsize=7)
    if a4["model"].get("eval_weights") is not None:
        ew = np.asarray(a4["model"]["eval_weights"])
        mw = np.asarray(a4["model"]["march_weights"])
        y = np.arange(len(cm.FEATURE_NAMES))
        axes[1, 1].barh(y - 0.18, ew, height=0.36, label="eval")
        axes[1, 1].barh(y + 0.18, mw, height=0.36, label="march")
        axes[1, 1].set_yticks(y); axes[1, 1].set_yticklabels(cm.FEATURE_NAMES, fontsize=6.5)
        axes[1, 1].axvline(0, color="k", lw=0.7); axes[1, 1].set_title("Ridge coefficients (raw log features)"); axes[1, 1].legend(fontsize=7)
    fig.suptitle(f"A4: calibrated GPU cost model on {len(rows)} actual Vulkan kernels (train {a4['protocol']['train_rows']}, held-out {a4['protocol']['heldout_rows']})", fontsize=9)
    save(fig, "universal_cost_model.png",
         "A4 GPU cost model: measured vs predicted evaluation/march costs, held-out residuals and ridge coefficients.")

    # 5 representation Pareto per object
    a10 = results["experiments"]["A10_end_to_end_planner_and_existing_paths"]
    runs = a10["runs"]
    show_objs = ["mechanical_assembly", "thin_concavity", "curved_ripple", "rabbit"]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.8))
    fam_colors = {"analytical": "#1f6f78", "analytical_csg": "#1f6f78", "structural_hierarchy": "#1f6f78",
                  "sampled_grid": "#d17a22", "wavelet_spectral": "#6a4c93", "polynomial_region": "#2a9d8f",
                  "hybrid": "#577590", "symbol_dictionary": "#b5651d", "tensor_train": "#8d5fd3",
                  "rbf": "#c43d3d", "neural_compiled": "#555555"}
    for ax, obj in zip(axes.ravel(), show_objs):
        row = next(r for r in runs if r["object"] == obj)
        cs = row["candidates"]
        for r in cs:
            if not r.get("valid"):
                continue
            fam = r.get("source_family") or "other"
            col = fam_colors.get(fam, "#999999")
            x = max(r.get("asset_bytes") or 1, 1)
            y = max(r.get("field_max") or 1e-6, 1e-7)
            g = r.get("gpu_march_ms_median")
            size = 45 if g is None else max(18, min(130, 22 * math.log1p(10 * g)))
            ax.scatter(x, y, c=col, s=size, alpha=0.75, edgecolors="none")
            if r["name"] == row["selected"]:
                ax.scatter(x, y, marker="*", c="#000000", s=180, zorder=5)
                ax.annotate(r["name"], (x, y), textcoords="offset points", xytext=(4, 4), fontsize=6.5)
        ax.axhline(E2E_BUDGET, color="#b22222", ls="--", lw=0.9, label=f"budget {E2E_BUDGET}")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("compiled asset bytes (log)"); ax.set_ylabel("validation max field error (log)")
        ax.set_title(f"{obj}: selected={row['selected']} (budget met={row['budget_met']})", fontsize=8)
        ax.legend(fontsize=6.5)
    fig.suptitle("A10: end-to-end representation portfolio — bytes vs validation error (marker size ~ measured GPU march time; star = balanced planner pick)", fontsize=8.5)
    save(fig, "universal_representation_pareto.png",
         "A10 representation portfolio: asset bytes versus validation field error, measured GPU march size and planner selection.")

    # 6 budget sweep
    a5 = results["experiments"]["A5_planner_error_budget_sweep"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8))
    for obj in a5["objects"]:
        rs = sorted([r for r in a5["runs"] if r["object"] == obj], key=lambda r: r["budget"])
        xs = [r["budget"] for r in rs]
        selmax = [next((c["field_max"] for c in r["candidates"] if c["name"] == r["selected"]), np.nan) for r in rs]
        axes[0].plot(xs, selmax, marker="o", label=obj)
        axes[1].plot(xs, [r["selected_details"]["gpu_march_ms_median"] if r.get("selected_details") else np.nan for r in rs], marker="o", label=obj)
        for r, x, y in zip(rs, xs, selmax):
            axes[0].annotate(r["selected"], (x, y), fontsize=6, xytext=(2, 3), textcoords="offset points")
    axes[0].plot([0.03, 0.1], [0.03, 0.1], "k--", lw=0.8, label="error=budget")
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("error budget"); axes[0].set_ylabel("selected validation max error (log)")
    axes[0].set_title("A5 selected error vs budget"); axes[0].legend(fontsize=6.5)
    axes[1].set_xscale("log"); axes[1].set_xlabel("error budget"); axes[1].set_ylabel("measured GPU march ms (160×120)")
    axes[1].set_title("A5 selected actual GPU march time"); axes[1].legend(fontsize=6.5)
    save(fig, "universal_budget_selection.png",
         "A5 planner budget sweep: selected validation error and actual GPU march time versus error budget.")

    # 7 precision
    a6 = results["experiments"]["A6_precision_optimization"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8))
    labels = [f"{r['object'].replace('_assembly','')}/{r['family']}" for r in a6["rows"]]
    x = np.arange(len(labels))
    axes[0].bar(x - 0.2, [r["before"]["bytes_logical"] / 1024 for r in a6["rows"]], width=0.4, label="before")
    axes[0].bar(x + 0.2, [r["after"]["bytes_logical"] / 1024 for r in a6["rows"]], width=0.4, label="after")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=35, ha="right", fontsize=6.5)
    axes[0].set_ylabel("logical payload KiB"); axes[0].set_title("A6 precision pass: logical payload"); axes[0].legend(fontsize=7)
    axes[1].plot(x, [r["before"]["test_field_max"] for r in a6["rows"]], marker="o", label="test max before")
    axes[1].plot(x, [r["after"]["test_field_max"] for r in a6["rows"]], marker="s", label="test max after")
    axes[1].plot(x, [r["after"]["declared_error_bound"] for r in a6["rows"]], marker="^", ls="--", label="declared after")
    axes[1].set_yscale("log"); axes[1].set_xticks(x); axes[1].set_xticklabels(labels, rotation=35, ha="right", fontsize=6.5)
    axes[1].set_title("A6 test error and declared bound"); axes[1].legend(fontsize=6.5)
    save(fig, "universal_precision.png",
         "A6 precision optimization: logical payload reduction and held-out test error / declared bounds.")

    # 8 geometry/topology validation
    a7 = results["experiments"]["A7_geometry_topology_ray_validation"]
    vr = a7["rows"]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.4))
    objs = [r["object"] for r in vr]; x = np.arange(len(objs))
    axes[0, 0].bar(x - 0.2, [r["test_metrics"].get("field_rmse", 0) for r in vr], width=0.4, label="field RMSE")
    axes[0, 0].bar(x + 0.2, [r["test_metrics"].get("surface_rmse", 0) for r in vr], width=0.4, label="surface RMSE")
    axes[0, 0].set_yscale("log"); axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(objs, rotation=30, ha="right", fontsize=6.5)
    axes[0, 0].set_title("Held-out field/surface error"); axes[0, 0].legend(fontsize=7)
    axes[0, 1].bar(x, [r["test_metrics"].get("normal_mean_deg") or 0 for r in vr], color="#6a4c93")
    axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels(objs, rotation=30, ha="right", fontsize=6.5)
    axes[0, 1].set_ylabel("degrees"); axes[0, 1].set_title("Held-out normal mean angular error")
    axes[1, 0].bar(x - 0.2, [r["test_metrics"].get("occupancy_iou", 0) for r in vr], width=0.4, label="occupancy IoU")
    axes[1, 0].bar(x + 0.2, [r["test_metrics"].get("thin_feature_recall", 0) for r in vr], width=0.4, label="thin recall")
    axes[1, 0].set_ylim(0, 1.05); axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(objs, rotation=30, ha="right", fontsize=6.5)
    axes[1, 0].set_title("Sign/occupancy and thin-feature metrics"); axes[1, 0].legend(fontsize=7)
    axes[1, 1].bar(x - 0.2, [r["ray_validation"].get("ray_hit_iou", 0) for r in vr], width=0.4, label="ray hit IoU")
    axes[1, 1].bar(x + 0.2, [r["ray_validation"].get("ray_agreement", 0) for r in vr], width=0.4, label="ray mask agreement")
    axes[1, 1].set_ylim(0, 1.05); axes[1, 1].set_xticks(x); axes[1, 1].set_xticklabels(objs, rotation=30, ha="right", fontsize=6.5)
    axes[1, 1].set_title("Actual GPU ray-march vs CPU reference"); axes[1, 1].legend(fontsize=7)
    fig.suptitle("A7: geometry, normals, occupancy/topology, thin features and GPU ray-march validation", fontsize=9)
    save(fig, "universal_geometry_topology.png",
         "A7 geometry/topology/ray validation of selected representations on held-out test splits.")

    # 9 ray maps
    fig, axes = plt.subplots(4, 2, figsize=(7.8, 9.0))
    for row_i, obj in enumerate(["mechanical_assembly", "thin_concavity", "curved_ripple", "rabbit"]):
        d = _RAY_FIG_DATA.get(obj)
        if not d:
            axes[row_i, 0].axis("off"); axes[row_i, 1].axis("off"); continue
        for col_i, key, label in [(0, "ref", "CPU reference"), (1, "pred", "GPU selected")]:
            hit = d[key]
            depth = np.where(hit >= 0, hit, np.nan)
            im = axes[row_i, col_i].imshow(depth, origin="upper", cmap="viridis", aspect="auto")
            axes[row_i, col_i].set_title(f"{obj} — {label}", fontsize=7)
            axes[row_i, col_i].axis("off")
            if col_i == 0:
                pass
        plt.colorbar(im, ax=axes[row_i, :], fraction=0.025, pad=0.01)
    fig.suptitle("A7 GPU selected ray-march depth versus CPU reference (96×72 fixed camera)", fontsize=9)
    save(fig, "universal_ray_validation.png",
         "A7 GPU selected ray-march depth maps versus CPU reference for four representative objects.")

    # 10 LOD + trimming + cache
    a8 = results["experiments"]["A8_lod_and_error_tree_trimming"]
    a9 = results["experiments"]["A9_cache_serialization_failures"]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5))
    for obj in a8["objects"]:
        tr = a8["detail"][obj]["trimming"]
        axes[0].plot([r["active_leaves"] for r in tr], [r["test_field_max"] for r in tr], marker="o", label=f"{obj} test max")
        axes[0].plot([r["active_leaves"] for r in tr], [r["declared_error_bound"] for r in tr], ls="--", marker="s", label=f"{obj} declared")
        lod = a8["detail"][obj]["progressive_lod_levels"]
        axes[1].plot([r["level"] for r in lod], [r["test_field_max"] for r in lod], marker="o", label=f"{obj} error")
        ax2 = axes[1].twinx()
        ax2.plot([r["level"] for r in lod], [r["gpu_eval_ns_per_point"] for r in lod], marker="s", ls="--", color="tab:red", label=f"{obj} GPU ns")
        ax2.set_ylabel("GPU eval ns/pt (red)", color="tab:red")
    axes[0].set_xlabel("active leaves"); axes[0].set_ylabel("test max error")
    axes[0].set_title("A8 octree trim: leaves vs error"); axes[0].legend(fontsize=5.8)
    axes[1].set_xlabel("LOD cutoff level"); axes[1].set_ylabel("test max error")
    axes[1].set_title("A8 progressive LOD: error and GPU cost"); axes[1].legend(fontsize=5.8)
    axes[2].bar(["first compile", "cache hit"], [a9["timings"]["first_compile_wall_ms"], a9["timings"]["cache_hit_wall_ms"]], color=["#d17a22", "#2a9d8f"])
    axes[2].set_yscale("log"); axes[2].set_ylabel("wall ms (log)")
    axes[2].set_title(f"A9 cache timing (×{a9['timings']['speedup']:.0f})\nchecks {a9['summary']['passed']}/{a9['summary']['total_checks']} passed")
    fig.suptitle("A8 progressive LOD / error-budget trimming and A9 deterministic compilation cache", fontsize=9)
    save(fig, "universal_lod_cache.png",
         "A8 error-budget tree trimming and progressive LOD GPU costs; A9 cache hit timing and determinism checks.")

    return figs


# ---------------------------------------------------------------------------
# Markdown results summary
# ---------------------------------------------------------------------------
def write_markdown(results: Dict[str, Any]) -> None:
    env = results["environment"]
    ex = results["experiments"]
    lines = [
        "# Universal SDF Representation Compiler — Measured Prototype Results (Prompt 09)",
        "",
        "Research prototype only. Production codecs, shaders, `.sdfc`/FLDD format and the preceding minimal SDF-IR prototype are unchanged.",
        "",
        "## Environment and protocol",
        "",
        f"- CPU: {env.get('cpu_model')}",
        f"- GPU: {env.get('gpu_device')} ({env.get('gpu_driver')}, API {env.get('vulkan_api')}, timestamp period {env.get('timestamp_period_ns')} ns)",
        f"- Tools: `{env.get('glslc_version')}`, `{env.get('spirv_val_version')}`, Python {env.get('python')}, NumPy {env.get('numpy')}",
        f"- GPU measurement protocol: {N_GPU_POINTS} sample points for eval and {MARCH_W}×{MARCH_H} fixed-camera ray march, warmup {GPU_WARMUP}, {GPU_ITERS} Vulkan timestamp iterations; ray validation {RAY_W}×{RAY_H}.",
        f"- Dataset: {len(SHAPES)} reference objects (`{', '.join(SHAPES)}`), {TRAIN_POINTS} deterministic training points, disjoint validation/test splits ({VAL_FIELD_N}+{VAL_SURF_N} / {EVAL_FIELD_N}+{EVAL_SURF_N} points).",
        f"- Total benchmark runtime: {results['runtime_seconds']['total']:.1f} s",
        "",
        "## Curated measurements",
        "",
    ]
    for k, v in results["metrics"].items():
        lines.append(f"- **{k}:** {v}")
    lines += ["", "## Ten controlled experiments", ""]
    a1 = ex["A1_family_contract_audit"]["summary"]
    lines += [
        "### A1 — Representation-family contract audit",
        f"{a1['families']} families: {a1['valid_modules']} valid USIR modules, {a1['usir_roundtrip_stable']} stable USIR1 roundtrips, {a1['gpu_supported']} GPU/SPIR-V supported, max GPU–CPU diff {a1['max_gpu_cpu_diff']:.2e}. Declared empirical bound held on audit points for {a1['declared_empirical_bound_holds_on_audit']}/{a1['families']} families (training-empirical bounds are not guarantees).",
        "",
        "### A2 — Bounded pass ablation",
        f"On redundant `repeated_architecture`: nodes {ex['A2_pass_ablation']['summary']['baseline_nodes']} → {ex['A2_pass_ablation']['summary']['final_nodes']} (reachable {ex['A2_pass_ablation']['summary']['baseline_reachable']} → {ex['A2_pass_ablation']['summary']['final_reachable']}), USIR1 bytes {ex['A2_pass_ablation']['summary']['baseline_usir_bytes']} → {ex['A2_pass_ablation']['summary']['final_usir_bytes']}, max equivalence error {ex['A2_pass_ablation']['summary']['max_equivalence_error']:.2e}; actual GPU eval {ex['A2_pass_ablation']['summary']['baseline_gpu_eval_ns']:.3f} → {ex['A2_pass_ablation']['summary']['final_gpu_eval_ns']:.3f} ns/point, march {ex['A2_pass_ablation']['summary']['baseline_gpu_march_ms']:.4f} → {ex['A2_pass_ablation']['summary']['final_gpu_march_ms']:.4f} ms.",
        "",
        "### A3 — Target-specific compilation",
        f"{ex['A3_target_compilation']['summary']['modules']} modules × {ex['A3_target_compilation']['summary']['target_variants']} Vulkan profiles: all SPIR-V valid={ex['A3_target_compilation']['summary']['all_vulkan_valid']}, max GPU–CPU diff {ex['A3_target_compilation']['summary']['max_gpu_cpu_diff']:.2e}; gradient-node and constant-budget rejections explicit={ex['A3_target_compilation']['summary']['gradient_rejected']}/{ex['A3_target_compilation']['summary']['constant_budget_rejected']}.",
        "",
        "### A4 — GPU cost-model calibration",
        f"{ex['A4_cost_model_calibration']['protocol']['all_rows']} actual Vulkan kernels, {ex['A4_cost_model_calibration']['protocol']['train_rows']} train / {ex['A4_cost_model_calibration']['protocol']['heldout_rows']} held out. Held-out eval R²={ex['A4_cost_model_calibration']['heldout_metrics']['eval']['r2']:.3f}, MAPE={ex['A4_cost_model_calibration']['heldout_metrics']['eval']['mape']:.3f}; march R²={ex['A4_cost_model_calibration']['heldout_metrics']['march']['r2']:.3f}, MAPE={ex['A4_cost_model_calibration']['heldout_metrics']['march']['mape']:.3f}. Observed timings remain the comparison values; predictions are surrogate estimates only.",
        "",
        "### A5 — Planner error-budget sweep",
        f"{ex['A5_planner_error_budget_sweep']['summary']['budget_feasible_runs']}/{ex['A5_planner_error_budget_sweep']['summary']['runs']} runs met the validation error budget; selected matched the measured-march oracle in {ex['A5_planner_error_budget_sweep']['summary']['selected_is_measured_oracle_march_count']} runs.",
        "",
        "### A6 — Precision optimization",
        f"{ex['A6_precision_optimization']['summary']['rows']} data representations at 0.01 quantization budget: mean logical payload reduction {100*ex['A6_precision_optimization']['summary']['mean_logical_payload_reduction_fraction']:.1f}%, all modules valid={ex['A6_precision_optimization']['summary']['all_optimized_valid']}. Generated prototype shaders keep a float32 SSBO ({ex['A6_precision_optimization']['summary']['gpu_data_bytes_unchanged_rows']}/{ex['A6_precision_optimization']['summary']['rows']} rows unchanged GPU data bytes); GPU timings are therefore not claimed to improve. Max test max-error increase {ex['A6_precision_optimization']['summary']['max_test_error_increase']:+.4f}.",
        "",
        "### A7 — Geometry, topology, normals and ray validation",
        f"Selected representations: test topology exact {ex['A7_geometry_topology_ray_validation']['summary']['topology_exact_count']}/{ex['A7_geometry_topology_ray_validation']['summary']['objects']}, mean occupancy IoU {ex['A7_geometry_topology_ray_validation']['summary']['mean_occupancy_iou']:.3f}, mean thin recall {ex['A7_geometry_topology_ray_validation']['summary']['mean_thin_recall']:.3f}, mean GPU ray hit IoU {ex['A7_geometry_topology_ray_validation']['summary']['mean_ray_hit_iou']:.3f}, empirical bounds satisfied on test {ex['A7_geometry_topology_ray_validation']['summary']['empirical_bound_satisfied_on_test']}/{ex['A7_geometry_topology_ray_validation']['summary']['objects']}.",
        "",
        "### A8 — Progressive LOD and error-budget trimming",
        f"{ex['A8_lod_and_error_tree_trimming']['summary']['trim_variants_measured']} trim variants and {ex['A8_lod_and_error_tree_trimming']['summary']['lod_levels_measured']} GPU LOD levels measured; all trim modules valid={ex['A8_lod_and_error_tree_trimming']['summary']['all_trim_modules_valid']}, LOD monotonicity={ex['A8_lod_and_error_tree_trimming']['summary']['lod_monotone']}.",
        "",
        "### A9 — Serialization, cache and failure modes",
        f"{ex['A9_cache_serialization_failures']['summary']['passed']}/{ex['A9_cache_serialization_failures']['summary']['total_checks']} checks passed. First compile wall {ex['A9_cache_serialization_failures']['timings']['first_compile_wall_ms']:.1f} ms vs cache hit {ex['A9_cache_serialization_failures']['timings']['cache_hit_wall_ms']:.2f} ms (×{ex['A9_cache_serialization_failures']['timings']['speedup']:.0f}).",
        "",
        "### A10 — End-to-end planner and existing paths",
        f"{ex['A10_end_to_end_planner_and_existing_paths']['summary']['budget_met_count']}/{ex['A10_end_to_end_planner_and_existing_paths']['summary']['objects']} objects met budget; median selected GPU eval {ex['A10_end_to_end_planner_and_existing_paths']['summary']['selected_gpu_eval_ns_median']:.3f} ns/point and GPU march {ex['A10_end_to_end_planner_and_existing_paths']['summary']['selected_gpu_march_ms_median']:.4f} ms. Selected: `{ex['A10_end_to_end_planner_and_existing_paths']['summary']['selected_names']}`.",
        "",
        "Existing execution-path CPU comparisons and separate production-protocol context are stored in the raw JSON (`existing_paths`, `production_context`, `preceding_compiler_context`).",
        "",
        "## Figures",
        "",
    ]
    for f in results["figures"]:
        rel = os.path.relpath(ROOT / f["path"], HERE).replace(os.sep, "/")
        lines += [f"![{f['caption']}]({rel})", "", f"*{f['caption']}*", ""]
    lines += ["## Notes", ""] + [f"- {n}" for n in results["notes"]]
    lines += ["", "## Limitations", ""] + [f"- {n}" for n in results["limitations"]]
    lines += ["", "Raw measurements: [`assets/prototypes/universal_compiler_results.json`](../../../assets/prototypes/universal_compiler_results.json) · Cost model: [`assets/prototypes/universal_compiler_cost_model.json`](../../../assets/prototypes/universal_compiler_cost_model.json) · Report: [`docs/report/universal_sdf_representation_compiler.tex`](../../../docs/report/universal_sdf_representation_compiler.tex)", ""]
    MD_PATH.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def run_all() -> Dict[str, Any]:
    t_total = time.perf_counter()
    phase_sec: Dict[str, float] = {}
    print("[USIR] preparing deterministic dataset splits...")
    t0 = time.perf_counter()
    train_map = {nm: uf.make_training_points(nm, TRAIN_POINTS) for nm in SHAPES}
    test_splits = {nm: uf.make_eval_split(nm, EVAL_FIELD_N, EVAL_SURF_N) for nm in SHAPES}
    val_splits = {nm: um.make_validation_split(nm, VAL_FIELD_N, VAL_SURF_N) for nm in SHAPES}
    split_checks = {}
    for nm in SHAPES:
        tset = set(map(tuple, test_splits[nm]["field_P"]))
        vset = set(map(tuple, val_splits[nm]["field_P"]))
        trset = set(map(tuple, train_map[nm]))
        split_checks[nm] = {
            "train_points": len(trset), "validation_field_points": len(vset),
            "test_field_points": len(tset),
            "train_test_overlap": len(trset & tset),
            "train_validation_overlap": len(trset & vset),
            "validation_test_overlap": len(vset & tset),
            "disjoint": not (trset & tset) and not (trset & vset) and not (vset & tset),
        }
    phase_sec["dataset"] = time.perf_counter() - t0

    rt = BenchRuntime(clear_cache=True)
    print("[USIR] GPU runner:", rt._runner_ok, rt.runner_error)
    # quick GPU probe for hardware metadata
    probe_mod = uf.build_analytic_module("sphere", redundant=False)
    probe_comp = rt.compile(probe_mod, error_budget=E2E_BUDGET)
    probe_meas = rt.measure(probe_mod, probe_comp, tag="probe")
    device = probe_meas.get("device", "") if probe_meas.get("ok") else ""
    driver = probe_meas.get("driver", "") if probe_meas.get("ok") else ""
    env = {
        "cpu_model": _cpu_model(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "gpu_device": device,
        "gpu_driver": driver,
        "runner_compiled": bool(rt._runner_ok),
        "runner_error": rt.runner_error,
        "glslc_version": _cmd_version("glslc", ["--version"]),
        "spirv_val_version": _cmd_version("spirv-val", ["--version"]),
        "spirv_opt_version": _cmd_version("spirv-opt", ["--version"]),
        "vulkan_api": probe_meas.get("eval", {}).get("api") if isinstance(probe_meas.get("eval"), dict) else None,
        "timestamp_period_ns": probe_meas.get("eval", {}).get("timestamp_period_ns") if isinstance(probe_meas.get("eval"), dict) else None,
        "gpu_validation_protocol": {
            "eval_points": N_GPU_POINTS, "march_width": MARCH_W, "march_height": MARCH_H,
            "iterations": GPU_ITERS, "warmup": GPU_WARMUP,
            "ray_validation_width": RAY_W, "ray_validation_height": RAY_H,
            "timestamp_measurement": "Vulkan timestamp queries in standalone runner universal_gpu_runner.cpp",
        },
    }

    print("[USIR] A1 family contract audit..."); t0 = time.perf_counter()
    a1 = run_family_audit(rt); phase_sec["A1"] = time.perf_counter() - t0
    print("[USIR] A2 pass ablation..."); t0 = time.perf_counter()
    a2 = run_pass_ablation(rt); phase_sec["A2"] = time.perf_counter() - t0
    print("[USIR] A3 target compilation..."); t0 = time.perf_counter()
    a3 = run_target_compilation(rt); phase_sec["A3"] = time.perf_counter() - t0
    print("[USIR] A4 GPU cost-model calibration..."); t0 = time.perf_counter()
    a4, model = run_cost_model(rt); phase_sec["A4"] = time.perf_counter() - t0
    print("[USIR] A5 planner error-budget sweep..."); t0 = time.perf_counter()
    a5 = run_budget_sweep(rt, model, train_map, val_splits); phase_sec["A5"] = time.perf_counter() - t0
    print("[USIR] A6 precision optimization..."); t0 = time.perf_counter()
    a6 = run_precision_ablation(rt, train_map, test_splits); phase_sec["A6"] = time.perf_counter() - t0
    print("[USIR] A10 end-to-end planner + A7 validation..."); t0 = time.perf_counter()
    a7, a10 = run_e2e_and_validation(rt, model, train_map, val_splits, test_splits)
    phase_sec["A10_A7_planner_and_gpu"] = time.perf_counter() - t0
    # A7 also needs validation rows with ray info; separate timing not tracked exactly
    phase_sec["A7_A10"] = phase_sec["A10_A7_planner_and_gpu"]
    print("[USIR] A8 LOD / tree trimming..."); t0 = time.perf_counter()
    a8 = run_lod_experiment(rt, train_map, test_splits); phase_sec["A8"] = time.perf_counter() - t0
    print("[USIR] A9 cache/serialization/failure audit..."); t0 = time.perf_counter()
    a9 = run_cache_determinism_audit(); phase_sec["A9"] = time.perf_counter() - t0

    experiments = {
        "A1_family_contract_audit": a1,
        "A2_pass_ablation": a2,
        "A3_target_compilation": a3,
        "A4_cost_model_calibration": a4,
        "A5_planner_error_budget_sweep": a5,
        "A6_precision_optimization": a6,
        "A7_geometry_topology_ray_validation": a7,
        "A8_lod_and_error_tree_trimming": a8,
        "A9_cache_serialization_failures": a9,
        "A10_end_to_end_planner_and_existing_paths": a10,
    }
    total_sec = time.perf_counter() - t_total
    phase_sec["total"] = total_sec
    # curated headline metrics
    sel_names = a10["summary"]["selected_names"]
    metrics = {
        "Families audited / GPU-supported": f"{a1['summary']['families']} / {a1['summary']['gpu_supported']}",
        "Family audit max GPU–CPU diff": a1["summary"]["max_gpu_cpu_diff"],
        "Pass ablation repeated nodes": f"{a2['summary']['baseline_nodes']} -> {a2['summary']['final_nodes']} ({a2['summary']['baseline_reachable']} -> {a2['summary']['final_reachable']} reachable)",
        "Pass ablation USIR bytes": f"{a2['summary']['baseline_usir_bytes']} -> {a2['summary']['final_usir_bytes']} B",
        "Pass ablation GPU eval ns/pt": f"{a2['summary']['baseline_gpu_eval_ns']:.3f} -> {a2['summary']['final_gpu_eval_ns']:.3f}",
        "Target modules / variants valid": f"{a3['summary']['modules']} / {a3['summary']['target_variants']} (all SPIR-V valid={a3['summary']['all_vulkan_valid']})",
        "Cost-model kernels / held-out": f"{a4['protocol']['all_rows']} / {a4['protocol']['heldout_rows']}",
        "Cost-model held-out R² eval / march": f"{a4['heldout_metrics']['eval']['r2']:.3f} / {a4['heldout_metrics']['march']['r2']:.3f}",
        "Planner budget-feasible runs": f"{a5['summary']['budget_feasible_runs']} / {a5['summary']['runs']}",
        "Precision mean payload reduction (%)": 100.0 * a6["summary"]["mean_logical_payload_reduction_fraction"],
        "Selected test topology exact": f"{a7['summary']['topology_exact_count']} / {a7['summary']['objects']}",
        "Selected mean occupancy IoU / thin recall": f"{a7['summary']['mean_occupancy_iou']:.3f} / {a7['summary']['mean_thin_recall']:.3f}",
        "Selected mean GPU ray hit IoU": a7["summary"]["mean_ray_hit_iou"],
        "LOD trim / GPU LOD levels": f"{a8['summary']['trim_variants_measured']} / {a8['summary']['lod_levels_measured']}",
        "Serialization/cache checks": f"{a9['summary']['passed']} / {a9['summary']['total_checks']} passed",
        "Cache first vs hit wall (ms)": f"{a9['timings']['first_compile_wall_ms']:.1f} vs {a9['timings']['cache_hit_wall_ms']:.2f}",
        "End-to-end budget met": f"{a10['summary']['budget_met_count']} / {a10['summary']['objects']}",
        "Selected median GPU eval / march": f"{a10['summary']['selected_gpu_eval_ns_median']:.3f} ns/pt / {a10['summary']['selected_gpu_march_ms_median']:.4f} ms",
        "Selected names": ", ".join(f"{k}={v}" for k, v in sel_names.items()),
        "Total prototype runtime (s)": total_sec,
    }
    results = {
        "schema": "usir-universal-compiler-results-v1",
        "report": "universal_sdf_representation_compiler.tex",
        "algorithm": "Prompt 09 Universal SDF Representation Compiler (USIR): typed semantics-preserving IR, bounded optimization/e-graph passes, target-aware CPU/GLSL/SPIR-V compilation, calibrated GPU cost model, error-budget planner, deterministic cache and actual Vulkan measurements",
        "status": "success" if a9["summary"]["all_passed"] and a1["summary"]["gpu_supported"] == a1["summary"]["families"] else "partial",
        "description": "Universal multi-family SDF representation compiler with explicit semantic/error/Lipschitz contracts, typed USIR DAG and data-backed families, bounded canonicalization/algebraic/CSE/DCE/factoring/fusion/precision/error-trim/e-graph optimization, CPU and GLSL/SPIR-V target compilation, calibrated GPU cost model, error-budget planner and ten controlled experiments/ablations.",
        "environment": env,
        "protocol": {
            "seed": SEED,
            "train_points_per_shape": TRAIN_POINTS,
            "eval_split_field_plus_surface": [EVAL_FIELD_N, EVAL_SURF_N],
            "validation_split_field_plus_surface": [VAL_FIELD_N, VAL_SURF_N],
            "gpu_eval_points": N_GPU_POINTS,
            "gpu_march_dimensions": [MARCH_W, MARCH_H],
            "gpu_iterations": GPU_ITERS, "gpu_warmup": GPU_WARMUP,
            "ray_validation_dimensions": [RAY_W, RAY_H],
            "candidate_budget_sweep": {"objects": BUDGET_OBJECTS, "budgets": BUDGETS},
            "end_to_end_budget": E2E_BUDGET,
            "experiments": EXPERIMENT_NAMES,
            "production_runtime_modified": False,
            "legacy_sdfc_compatibility_unchanged": True,
        },
        "dataset": {
            "shapes": SHAPES, "analytic_shapes": ANALYTIC_SHAPES,
            "split_checks": split_checks,
            "all_splits_disjoint": all(v["disjoint"] for v in split_checks.values()),
            "reference_definitions": {nm: uf.REFERENCE_DEFS[nm].get("description", "") for nm in SHAPES},
        },
        "runtime_seconds": {"total": total_sec, "phases": phase_sec},
        "metrics": metrics,
        "experiments": experiments,
        "checks": {
            "all_splits_disjoint": all(v["disjoint"] for v in split_checks.values()),
            "all_modules_valid_family_audit": a1["summary"]["valid_modules"] == a1["summary"]["families"],
            "all_family_gpu_supported": a1["summary"]["gpu_supported"] == a1["summary"]["families"],
            "all_family_usir_roundtrip": a1["summary"]["usir_roundtrip_stable"] == a1["summary"]["families"],
            "pass_equivalence_under_1e-9": a2["summary"]["max_equivalence_error"] < 1e-9,
            "all_target_spirv_valid": a3["summary"]["all_vulkan_valid"],
            "all_cache_determinism_checks": a9["summary"]["all_passed"],
            "all_precision_modules_valid": a6["summary"]["all_optimized_valid"],
            "all_trim_modules_valid": a8["summary"]["all_trim_modules_valid"],
            "all_lod_gpu_compiled": a8["summary"]["all_lod_gpu_compiled"],
        },
        "figures": [],
        "notes": [
            "Semantics are explicit and never silently merged: exact SDF, conservative SDF, zero-set-only implicit, approximate field and sampled field; each node/root also records distance/zero-set/sign class, error bound/class, Lipschitz bound/class, precision, LOD count, value bound, provenance and preservation flags.",
            "All GPU numbers come from actual Vulkan timestamp queries of generated SPIR-V kernels on the machine listed above; CPU numbers are separate NumPy/reference timings and never substituted for GPU claims.",
            "Approximate-family declared error bounds in this prototype are empirical training/valuation estimates, not global proofs; held-out test bound satisfaction and violations are reported explicitly.",
            "Precision optimization reduces logical payload bytes; generated prototype shaders currently always read float32 data from the SSBO, so GPU memory/time improvements from lower precision are not claimed.",
            "Existing production codecs, runtime, shaders and .sdfc/FLDD compatibility were not modified; production comparison data is context with a different protocol and is never merged into USIR experiment tables.",
            "The preceding minimal SDF-IR prototype and its compiler_results.json are preserved unchanged; the new prototype lives alongside it as universal_*.py.",
            "Intentional negative/mixed findings are retained: empirical bounds can under-bound on held-out points, GPU pass speedups vary with structural expansion/loops, planner selected candidates do not always match the measured-march oracle, and precision pass may leave GPU time statistically unchanged.",
        ],
        "limitations": [
            "The prototype is a Python/NumPy compiler and standalone Vulkan compute research runner; it is not integrated into the production C++20 runtime or .sdfc format.",
            "Approximate fit bounds are empirical on training/audit points; no global interval/Taylor/Bernstein proof is produced for arbitrary data families in this prompt.",
            "The GLSL backend supports forward evaluation and ray marching only; gradient nodes are rejected explicitly rather than compiled to shader code. Data-family GLSL generation expands reconstructed grids into float32 SSBO data and assumes cubic grids.",
            "Generated shaders use a fixed 160x120/96x72 fixed-camera ray-march validation and a 65,536-point eval batch; results do not model a full renderer, materials, multi-view perception or production upload costs.",
            "Cost-model held-out errors and planner feasibility depend on the finite 29-kernel calibration set and the eight-shape dataset; evaluation used held-out rows/points but is not a proof of generalisation to arbitrary SDFs.",
            "Precision pass does not yet pack half/int formats in shader ABI; actual GPU memory reduction would require additional backend work.",
            "Ray-march validation compares a fixed camera and conservative step factor derived from declared Lipschitz metadata; approximate Lipschitz bounds can make steps small and do not certify image-level visual equivalence.",
            "The e-graph pass uses a bounded deterministic rewrite subset (commutativity, identities, transforms) with explicit node/iteration budgets; it is not a full equality-saturation theorem prover.",
        ],
    }
    print("[USIR] generating figures...")
    t0 = time.perf_counter()
    results["figures"] = make_figures(results)
    phase_sec["figures"] = time.perf_counter() - t0
    results["runtime_seconds"]["total"] = time.perf_counter() - t_total
    phase_sec["total"] = results["runtime_seconds"]["total"]
    results["metrics"]["Total prototype runtime (s)"] = results["runtime_seconds"]["total"]
    print("[USIR] writing JSON/Markdown...")
    RESULTS_PATH.write_text(json.dumps(_jsonable(results), indent=2) + "\n")
    write_markdown(results)
    print(f"[USIR] wrote {RESULTS_PATH} ({RESULTS_PATH.stat().st_size/1024:.0f} KiB), {MODEL_PATH.name}, {MD_PATH.name}, {len(results['figures'])} figures; runtime {results['runtime_seconds']['total']:.1f} s")
    return results


if __name__ == "__main__":
    run_all()
