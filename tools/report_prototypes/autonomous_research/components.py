#!/usr/bin/env python3
"""Declarative representation-composition engine and evaluator for Prompt 11.

Candidates are validated data specifications (no arbitrary code execution) of
the form::

    {"version": "asri-candidate-v1",
     "base": {"op": "symbol", "params": {...}},
     "residual": null | {"op": "region", "params": {...}},
     "passes": ["canonicalize", "algebraic", "cse_dce", "structural"]}

The engine maps known components to the actual USIR encoders from the
repository's Prompt 09 compiler (`universal_frontends.py`), composes residuals
through explicit semantic/error rules, applies bounded USIR passes, serializes
deterministically, and measures actual field/gradient/topology/CPU metrics.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (
    ROOT / "tools" / "report_prototypes" / "compiler",
    ROOT / "tools" / "report_prototypes" / "multiresolution",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import universal_ir as uir
import universal_eval as ue
import universal_frontends as uf
import universal_passes as up
import universal_metrics as um
import universal_backends as ub
import universal_cost_model as ucm

SPEC_VERSION = "asri-candidate-v1"
BASE_OPS = ("analytic_csg", "grid", "wavelet", "symbol", "tensor", "rbf", "region")
RESIDUAL_OPS = ("grid", "wavelet", "symbol", "region", "rbf")
PASS_STAGES = ("canonicalize", "algebraic", "cse_dce", "structural")
PASS_PRESETS = {
    "none": [],
    "light": ["canonicalize", "algebraic", "cse_dce"],
    "structural": ["canonicalize", "algebraic", "cse_dce", "structural"],
}
PARAM_KEYS = {
    "analytic_csg": set(),
    "grid": {"dim", "bits"},
    "wavelet": {"dim", "keep_fraction", "bits"},
    "symbol": {"dim", "block_dim", "n_symbols", "bits"},
    "tensor": {"dim", "rank1", "rank2"},
    "rbf": {"n_centers", "epsilon", "bits", "centers_mode"},
    "region": {"budget", "max_depth", "min_depth", "basis", "bits", "n_lattice", "adapt"},
}
TOP_KEYS = {"version", "base", "residual", "passes"}

DENSE64_BYTES = 64 ** 3 * 4  # reference dense FP32 64^3 grid (1,048,576 B)
DENSE16_FP16_BYTES = 16 ** 3 * 2
MAX_FIELD_ERROR = 0.12
MAX_SIGN_ERROR = 0.03
MIN_OCCUPANCY_IOU = 0.80
MIN_THIN_RECALL = 0.75
POOR_COMPRESSION_BYTES = 4 * DENSE16_FP16_BYTES
EXPENSIVE_EVAL_US_PER_POINT = 80.0
HIGH_REGISTER_ESTIMATE = 128
EXCESSIVE_BUILD_SEC = 1.0
EXCESSIVE_NODES = 400
EXCESSIVE_DATA_FLOATS = 6000

FAILURE_LABELS = [
    "excessive_geometric_error",
    "incorrect_sign",
    "lost_topology",
    "thin_feature_destruction",
    "numerical_instability",
    "gradient_inaccuracy",
    "error_bound_underestimated",
    "excessive_shader_complexity",
    "high_register_pressure",
    "poor_compression",
    "expensive_dictionary_access",
    "unstable_lod_transition",
    "excessive_compilation_time",
    "malformed_candidate",
    "incompatible_composition",
    "gradient_unavailable",
    "lod_evaluation_error",
]


def _is_int(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def _finite_float(v: Any) -> Optional[float]:
    if not _is_num(v):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _clean_param_value(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def canonical_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "version": SPEC_VERSION,
        "base": {"op": spec.get("base", {}).get("op"),
                 "params": {k: _clean_param_value(v) for k, v in sorted((spec.get("base", {}).get("params") or {}).items())}},
        "residual": (None if spec.get("residual") is None else {
            "op": spec.get("residual", {}).get("op"),
            "params": {k: _clean_param_value(v) for k, v in sorted((spec.get("residual", {}).get("params") or {}).items())},
        }),
        "passes": list(spec.get("passes", [])),
    }


def spec_hash(spec: Dict[str, Any]) -> str:
    raw = json.dumps(canonical_spec(spec), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def _validate_component(op: str, params: Any, role: str) -> List[str]:
    errs: List[str] = []
    if not isinstance(op, str) or op not in PARAM_KEYS:
        return [f"{role}: unknown operation {op!r}"]
    if role == "base" and op not in BASE_OPS:
        return [f"base: operation {op!r} not allowed in base role"]
    if role == "residual" and op not in RESIDUAL_OPS:
        return [f"residual: operation {op!r} not allowed in residual role"]
    if not isinstance(params, dict):
        return [f"{role}: params must be object"]
    allowed = PARAM_KEYS[op]
    extra = set(params.keys()) - allowed
    if extra:
        errs.append(f"{role}: unknown params {sorted(extra)} for {op}")
    if op == "analytic_csg":
        if params:
            errs.append("base: analytic_csg takes no parameters")
        return errs
    def geti(key, lo, hi, default=None):
        if key not in params:
            if default is None:
                errs.append(f"{role}: missing parameter {key} for {op}")
                return None
            return default
        v = params[key]
        if not _is_int(v):
            errs.append(f"{role}: {key} must be integer"); return None
        iv = int(v)
        if iv < lo or iv > hi:
            errs.append(f"{role}: {key}={iv} out of [{lo},{hi}]"); return None
        return iv
    def getf(key, lo, hi, default=None):
        if key not in params:
            if default is None:
                errs.append(f"{role}: missing parameter {key} for {op}")
                return None
            return default
        v = _finite_float(params[key])
        if v is None:
            errs.append(f"{role}: {key} must be finite number"); return None
        if v < lo or v > hi:
            errs.append(f"{role}: {key}={v} out of [{lo},{hi}]"); return None
        return v
    if op == "grid":
        geti("dim", 4, 20); bits = geti("bits", 0, 32); geti("bits", 16, 32)
        if "bits" in params and _is_int(params["bits"]) and int(params["bits"]) not in (16, 32):
            errs.append("grid: bits must be 16 or 32")
    elif op == "wavelet":
        dim = geti("dim", 4, 16)
        if dim is not None and (dim & (dim - 1)) != 0:
            errs.append(f"wavelet: dim={dim} must be power of two")
        getf("keep_fraction", 0.01, 0.90)
        if "bits" in params and (not _is_int(params["bits"]) or int(params["bits"]) not in (16, 32)):
            errs.append("wavelet: bits must be 16 or 32")
        else:
            geti("bits", 16, 32)
    elif op == "symbol":
        dim = geti("dim", 8, 16)
        bd = geti("block_dim", 2, 4)
        if dim is not None and bd is not None and dim % bd != 0:
            errs.append(f"symbol: dim {dim} must be divisible by block_dim {bd}")
        ns = geti("n_symbols", 1, 4096)
        if dim is not None and bd is not None and ns is not None and ns > (dim // bd) ** 3:
            errs.append("symbol: n_symbols exceeds number of blocks")
        if "bits" in params and (not _is_int(params["bits"]) or int(params["bits"]) not in (16, 32)):
            errs.append("symbol: bits must be 16 or 32")
        else:
            geti("bits", 16, 32)
    elif op == "tensor":
        dim = geti("dim", 4, 12)
        r1 = geti("rank1", 1, 12)
        r2 = geti("rank2", 1, 12)
        if dim is not None and r1 is not None and r1 > dim:
            errs.append("tensor: rank1 must be <= dim")
        if dim is not None and r2 is not None and r2 > dim:
            errs.append("tensor: rank2 must be <= dim")
    elif op == "rbf":
        geti("n_centers", 4, 64)
        getf("epsilon", 0.2, 4.0)
        if "bits" in params and (not _is_int(params["bits"]) or int(params["bits"]) not in (16, 32)):
            errs.append("rbf: bits must be 16 or 32")
        else:
            geti("bits", 16, 32)
        cm = params.get("centers_mode", "farthest")
        if cm not in ("farthest", "grid"):
            errs.append("rbf: centers_mode must be farthest or grid")
    elif op == "region":
        getf("budget", 0.005, 0.30)
        md = geti("max_depth", 0, 3)
        mind = geti("min_depth", 0, 3, default=0)
        if md is not None and mind is not None and mind > md:
            errs.append("region: min_depth must be <= max_depth")
        b = geti("basis", 0, 2)
        if "bits" in params and (not _is_int(params["bits"]) or int(params["bits"]) not in (16, 32)):
            errs.append("region: bits must be 16 or 32")
        else:
            geti("bits", 16, 32)
        geti("n_lattice", 3, 6, default=4)
        ad = params.get("adapt", True)
        if not isinstance(ad, bool):
            errs.append("region: adapt must be bool")
    return errs


def validate_candidate_spec(spec: Any, shape_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    if not isinstance(spec, dict):
        return {"valid": False, "errors": ["spec must be object"], "warnings": [],
                "failure_labels": ["malformed_candidate"]}
    extra = set(spec.keys()) - TOP_KEYS
    if extra:
        errors.append(f"unknown top-level keys: {sorted(extra)}")
    if spec.get("version") != SPEC_VERSION:
        errors.append(f"version must be {SPEC_VERSION!r}")
    base = spec.get("base")
    if not isinstance(base, dict):
        errors.append("missing base component object")
    else:
        errors.extend(_validate_component(base.get("op"), base.get("params"), "base"))
    residual = spec.get("residual", None)
    if residual is not None:
        if not isinstance(residual, dict):
            errors.append("residual must be null or component object")
        else:
            errors.extend(_validate_component(residual.get("op"), residual.get("params"), "residual"))
            if isinstance(base, dict) and base.get("op") == "analytic_csg":
                errors.append("residual on exact analytic_csg base is incompatible: residual target is identically zero and would destroy exact semantics")
    passes = spec.get("passes", [])
    if not isinstance(passes, list) or not all(isinstance(x, str) for x in passes):
        errors.append("passes must be list of strings")
        passes = []
    if len(passes) > len(PASS_STAGES) or len(set(passes)) != len(passes):
        errors.append("passes contains duplicates or too many stages")
    for st in passes:
        if st not in PASS_STAGES:
            errors.append(f"unknown pass stage {st!r}")
    if shape_meta is not None and isinstance(base, dict):
        if base.get("op") == "analytic_csg" and not shape_meta.get("analytic_csg", False):
            errors.append(f"analytic_csg base unavailable for shape {shape_meta.get('name')}")
    valid = len(errors) == 0
    exact = valid and base.get("op") == "analytic_csg" and residual is None
    warnings = []
    if valid and residual is not None and base.get("op") == "region":
        warnings.append("region+region is an existing hybrid family variant; retained for controlled comparison")
    return {
        "valid": valid, "errors": errors, "warnings": warnings,
        "failure_labels": ["malformed_candidate"] if (not valid and any("unknown" in e or "missing" in e or "must" in e for e in errors)) else ([] if valid else ["incompatible_composition"]),
        "semantics": {
            "declared_exact": bool(exact),
            "requires_residual_for_exactness_check": residual is not None,
            "base_op": base.get("op") if isinstance(base, dict) else None,
            "residual_op": residual.get("op") if isinstance(residual, dict) else None,
        },
    }


def _default_params(op: str) -> Dict[str, Any]:
    return {
        "analytic_csg": {},
        "grid": {"dim": 12, "bits": 16},
        "wavelet": {"dim": 16, "keep_fraction": 0.25, "bits": 16},
        "symbol": {"dim": 12, "block_dim": 4, "n_symbols": 8, "bits": 16},
        "tensor": {"dim": 8, "rank1": 3, "rank2": 4},
        "rbf": {"n_centers": 24, "epsilon": 1.35, "bits": 16, "centers_mode": "farthest"},
        "region": {"budget": 0.04, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 16,
                   "n_lattice": 4, "adapt": True},
    }[op]


def _build_component(fn: Callable[[np.ndarray], np.ndarray], trP: np.ndarray,
                     op: str, params: Dict[str, Any], shape_name: str,
                     module_name: str) -> Tuple[uir.Module, Dict[str, Any]]:
    p = dict(_default_params(op)); p.update(params)
    t0 = time.perf_counter()
    if op == "analytic_csg":
        m = uf.build_analytic_module(shape_name, redundant=False)
        return m, {"build_sec": time.perf_counter() - t0, "op": op}
    if op == "grid":
        m, info = uf.build_sampled_grid_module(fn, dim=int(p["dim"]), bits=int(p["bits"]), training_points=trP)
    elif op == "wavelet":
        m, info = uf.build_wavelet_field_module(fn, dim=int(p["dim"]), keep_fraction=float(p["keep_fraction"]),
                                                bits=int(p["bits"]), training_points=trP)
    elif op == "symbol":
        m, info = uf.build_symbol_field_module(fn, dim=int(p["dim"]), block_dim=int(p["block_dim"]),
                                               n_symbols=int(p["n_symbols"]), bits=int(p["bits"]), training_points=trP)
    elif op == "tensor":
        m, info = uf.build_tensor_field_module(fn, dim=int(p["dim"]), rank1=int(p["rank1"]),
                                               rank2=int(p["rank2"]), training_points=trP)
    elif op == "rbf":
        m, info = uf.build_rbf_field_module(fn, n_centers=int(p["n_centers"]), epsilon=float(p["epsilon"]),
                                            training_points=trP, centers_mode=p.get("centers_mode", "farthest"),
                                            bits=int(p["bits"]))
    elif op == "region":
        m, info = uf.build_region_field_module(module_name, fn, budget=float(p["budget"]),
                                               max_depth=int(p["max_depth"]), min_depth=int(p.get("min_depth", 0)),
                                               basis=int(p["basis"]), bits=int(p["bits"]),
                                               adapt=bool(p.get("adapt", True)), n_lattice=int(p.get("n_lattice", 4)),
                                               training_points=trP)
    else:
        raise ValueError(f"unsupported op {op}")
    info = dict(info or {})
    info["op"] = op
    info["params"] = p
    info["build_sec"] = float(info.get("build_sec", time.perf_counter() - t0))
    return m, info


def _clone_nodes_into(src: uir.Module, dst: uir.Module, root_id: int) -> int:
    memo: Dict[int, int] = {}
    data_map: Dict[str, str] = {}

    def clone(nid: int) -> int:
        if nid in memo:
            return memo[nid]
        nd = src.nodes[nid]
        args = [clone(a) for a in nd.args]
        params = nd.params
        if nd.op in ("rbf_field", "grid_sampled", "wavelet_field", "symbol_field",
                     "tensor_field", "region_field"):
            old_did = nd.params[0]
            if old_did not in data_map:
                db = src.data[old_did]
                arrs = {k: np.array(v, copy=True) for k, v in db.arrays.items()}
                meta = copy.deepcopy(db.meta)
                data_map[old_did] = dst.add_data(arrs, meta=meta)
            params = (data_map[old_did],)
        # copying meta override preserves declared error class/bounds of the source
        new_id = dst.add(nd.op, args, params, meta_override=copy.deepcopy(nd.meta))
        memo[nid] = new_id
        return new_id

    return clone(root_id)


def compose_add_modules(base_mod: uir.Module, res_mod: uir.Module, name: str) -> uir.Module:
    new = uir.Module(source_family=f"composed_{base_mod.source_family}_{res_mod.source_family}",
                     name=name, domain_min=uf.DOMAIN_MIN, domain_max=uf.DOMAIN_MAX, intern=True)
    b = _clone_nodes_into(base_mod, new, base_mod.roots["field"])
    r = _clone_nodes_into(res_mod, new, res_mod.roots["field"])
    root = new.add("add", (b, r), ())
    new.set_root("field", root)
    # clear misleading combined exactness if either component is approximate
    bm = base_mod.nodes[base_mod.roots["field"]].meta
    rm = res_mod.nodes[res_mod.roots["field"]].meta
    if bm.get("error_class") != "exact" or rm.get("error_class") != "exact":
        new.nodes[root].meta["error_class"] = "empirical"
    return new


def apply_passes(module: uir.Module, passes: Sequence[str]) -> Tuple[uir.Module, List[Dict[str, Any]]]:
    stages = [s for s in passes if s]
    if not stages:
        return module, []
    return up.optimization_pipeline(module, stages)


def build_candidate_module(shape_meta: Dict[str, Any], fn: Callable[[np.ndarray], np.ndarray],
                           spec: Dict[str, Any], training_points: np.ndarray,
                           compatibility: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()
    val = validate_candidate_spec(spec, shape_meta if compatibility else None)
    if not val["valid"]:
        return {"ok": False, "errors": val["errors"], "failure_labels": val["failure_labels"],
                "stage": "validation", "build_sec": 0.0}
    cs = canonical_spec(spec)
    try:
        base_mod, base_info = _build_component(fn, training_points, cs["base"]["op"],
                                               cs["base"]["params"], shape_meta["name"], "base")
        base_info["base_op"] = cs["base"]["op"]
        base_meta = copy.deepcopy(base_mod.nodes[base_mod.roots["field"]].meta)
        res_info = None
        module = base_mod
        if cs["residual"] is not None:
            base_eval_cache: Dict[str, Any] = {}
            def base_eval(P: np.ndarray) -> np.ndarray:
                return ue.evaluate(base_mod, P, root="field")
            def residual_fn(P: np.ndarray) -> np.ndarray:
                return np.asarray(fn(P), dtype=np.float64) - base_eval(P)
            res_mod, res_info = _build_component(residual_fn, training_points,
                                                 cs["residual"]["op"], cs["residual"]["params"],
                                                 shape_meta["name"], "residual")
            module = compose_add_modules(base_mod, res_mod, "composed_candidate")
        passes_log = []
        if cs["passes"]:
            module, passes_log = apply_passes(module, cs["passes"])
        vr = module.validate()
        if not vr.get("valid"):
            return {"ok": False, "errors": vr.get("errors", ["module validation failed"]),
                    "failure_labels": ["malformed_candidate"], "stage": "module_validate",
                    "build_sec": time.perf_counter() - t0}
        raw = uir.serialize_module(module)
        zbytes = zlib.compress(raw, 6)
        meta = module.nodes[module.roots["field"]].meta
        info = {
            "ok": True,
            "base": base_info,
            "residual": res_info,
            "base_declared_meta": base_meta,
            "passes": cs["passes"],
            "passes_log": passes_log,
            "module": module,
            "serialized": raw,
            "zlib_bytes": zbytes,
            "module_hash": hashlib.sha256(raw).hexdigest(),
            "spec_hash": spec_hash(cs),
            "declared_meta": copy.deepcopy(meta),
            "node_count": len(module.nodes),
            "reachable_nodes": len(module.reachable()),
            "data_blocks": len(module.data),
            "data_bytes": int(sum(d.nbytes() for d in module.data.values())),
            "data_floats": int(sum(int(np.asarray(a).size) for d in module.data.values() for a in d.arrays.values())),
            "build_sec": time.perf_counter() - t0,
            "semantics": val["semantics"],
            "module_stats": module.stats(),
        }
        return info
    except Exception as exc:
        return {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"],
                "failure_labels": ["numerical_instability"],
                "stage": "build", "build_sec": time.perf_counter() - t0}


def _eval_metrics_for_split(module: uir.Module, split: Dict[str, Any], part: str,
                            ref_topology: Dict[str, Any], compute_topology: bool = True,
                            compute_normals: bool = True) -> Dict[str, Any]:
    fn = split["fn"] if "fn" in split else None  # not stored in cached dataset; use split arrays only
    d = split[part]
    P = d["P"]; V = d["V"]
    t0 = time.perf_counter()
    try:
        vals = np.asarray(ue.evaluate(module, P, root="field"), dtype=np.float64)
        surf = np.asarray(ue.evaluate(module, d["surface_P"], root="field"), dtype=np.float64)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if not (np.all(np.isfinite(vals)) and np.all(np.isfinite(surf))):
        return {"ok": False, "error": "non-finite field value"}
    err = vals - V
    field_max = float(np.max(np.abs(err)))
    field_mean = float(np.mean(np.abs(err)))
    field_rmse = float(np.sqrt(np.mean(err * err)))
    surf_max = float(np.max(np.abs(surf)))
    surf_rms = float(np.sqrt(np.mean(surf * surf)))
    sign_all = ((vals < 0.0) != (V < 0.0))
    sign_error_all = float(np.mean(sign_all))
    confident = np.abs(V) >= 0.02
    sign_error = float(np.mean(sign_all[confident])) if np.any(confident) else 0.0
    out: Dict[str, Any] = {
        "ok": True, "count": int(len(P)),
        "field_max": field_max, "field_mean": field_mean, "field_rmse": field_rmse,
        "surface_max": surf_max, "surface_rms": surf_rms,
        "sign_error": sign_error, "sign_error_all": sign_error_all,
        "sign_confident_points": int(np.sum(confident)),
        "normal_mean_deg": None, "normal_p95_deg": None, "normal_max_deg": None,
        "gradient_max_norm": None, "gradient_rms_error": None,
    }
    if compute_normals:
        try:
            sv, grad = ue.evaluate(module, d["surface_P"], root="field", want_grad=True)
            grad = np.asarray(grad, dtype=np.float64)
            if not np.all(np.isfinite(grad)):
                raise ValueError("non-finite gradient")
            gn = np.linalg.norm(grad, axis=1, keepdims=True)
            pred_n = grad / np.maximum(gn, 1e-12)
            ref_n = d["surface_normal"]
            cosang = np.clip(np.sum(pred_n * ref_n, axis=1), -1.0, 1.0)
            ang = np.degrees(np.arccos(cosang))
            out.update({
                "normal_mean_deg": float(np.mean(ang)),
                "normal_p95_deg": float(np.percentile(ang, 95)),
                "normal_max_deg": float(np.max(ang)),
                "gradient_max_norm": float(np.max(gn)),
                "gradient_rms_error": float(np.sqrt(np.mean(np.sum((grad - _ref_normals_for_part(split, part)) ** 2, axis=1))))
                if "_ref_normals" in d else None,
            })
        except Exception as exc:
            out["normal_error"] = f"{type(exc).__name__}: {exc}"
    if compute_topology:
        try:
            rt = ref_topology
            pred_grid = np.asarray(ue.evaluate(module, rt["P"], root="field"), dtype=np.float64)
            if not np.all(np.isfinite(pred_grid)):
                return {"ok": False, "error": "non-finite topology grid"}
            pred_occ = pred_grid.reshape(rt["occ"].shape) < 0.0
            ref_occ = rt["occ"]
            inter = float(np.sum(pred_occ & ref_occ)); union = float(np.sum(pred_occ | ref_occ))
            iou = inter / max(union, 1.0)
            thin = rt["thin_mask"]
            thin_recall = float(np.mean((pred_occ == ref_occ)[thin])) if np.any(thin) else 1.0
            comp = int(um._components(pred_occ))
            cav = int(um._cavities(pred_occ))
            out.update({
                "occupancy_iou": float(iou),
                "thin_feature_recall": thin_recall,
                "components_pred": comp, "components_ref": int(rt["components"]),
                "cavities_pred": cav, "cavities_ref": int(rt["cavities"]),
                "topology_exact": bool(comp == int(rt["components"]) and cav == int(rt["cavities"])),
            })
        except Exception as exc:
            out["topology_error"] = f"{type(exc).__name__}: {exc}"
    out["eval_sec"] = time.perf_counter() - t0
    return out


def _ref_normals_for_part(split: Dict[str, Any], part: str) -> np.ndarray:
    # Only used for optional gradient RMS if stored; returns zeros otherwise.
    return split[part].get("_ref_normals_cache", np.zeros_like(split[part]["surface_normal"]))


def evaluate_module_metrics(module: uir.Module, split: Dict[str, Any], spec: Dict[str, Any],
                            declared_meta: Dict[str, Any], build_info: Dict[str, Any],
                            build_sec: float, serialization_sec: float = 0.0,
                            serialized_bytes: Optional[int] = None,
                            zlib_bytes: Optional[int] = None,
                            run_normals: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = split["reference_topology"]
    train = _eval_metrics_for_split(module, split, "train", rt, compute_topology=False, compute_normals=False)
    val = _eval_metrics_for_split(module, split, "val", rt, compute_topology=True, compute_normals=True)
    test = _eval_metrics_for_split(module, split, "test", rt, compute_topology=True, compute_normals=run_normals)
    # CPU timing: measure repeated val evaluation on the actual evaluator
    timing_samples = []
    try:
        for _ in range(3):
            t1 = time.perf_counter()
            ue.evaluate(module, split["val"]["P"], root="field")
            timing_samples.append(time.perf_counter() - t1)
    except Exception:
        timing_samples = []
    eval_sec = float(np.median(timing_samples)) if timing_samples else 0.0
    eval_us_per_point = (eval_sec * 1e6 / max(len(split["val"]["P"]), 1)) if timing_samples else None
    timing_cv = float(np.std(timing_samples) / max(np.mean(timing_samples), 1e-12)) if timing_samples else None
    lods_info = {"levels": int(declared_meta.get("lods", 1)), "applicable": False,
                 "monotone": None, "interp_max": None, "nonfinite": False}
    lods_decl = int(declared_meta.get("lods", 1))
    if lods_decl > 1:
        lods_info["applicable"] = True
        lods_info["states"] = []
        try:
            vals_by_lod = []
            for k in range(min(lods_decl, 6)):
                vk = np.asarray(ue.evaluate(module, split["test"]["P"], root="field", lod=k), dtype=np.float64)
                if not np.all(np.isfinite(vk)):
                    lods_info["nonfinite"] = True
                    break
                vals_by_lod.append(vk)
                err = vk - split["test"]["V"]
                lods_info["states"].append({"lod": k, "field_rmse": float(np.sqrt(np.mean(err * err))),
                                            "field_max": float(np.max(np.abs(err)))})
            if vals_by_lod and len(vals_by_lod) >= 2:
                rmses = [s["field_rmse"] for s in lods_info["states"]]
                lods_info["monotone"] = all(rmses[i + 1] <= rmses[i] + 1e-9 for i in range(len(rmses) - 1))
                interp_max = 0.0
                for i in range(len(vals_by_lod) - 1):
                    for alpha in (0.25, 0.5, 0.75):
                        vi = (1 - alpha) * vals_by_lod[i] + alpha * vals_by_lod[i + 1]
                        interp_max = max(interp_max, float(np.max(np.abs(vi - split["test"]["V"]))))
                lods_info["interp_max"] = interp_max
        except Exception as exc:
            lods_info["error"] = f"{type(exc).__name__}: {exc}"
    # Serialized size
    if serialized_bytes is None:
        raw = uir.serialize_module(module)
        serialized_bytes = len(raw)
        zlib_bytes = len(zlib.compress(raw, 6))
    raw = serialized_bytes
    zbytes = int(zlib_bytes if zlib_bytes is not None else serialized_bytes)
    data_bytes = int(sum(d.nbytes() for d in module.data.values()))
    data_floats = int(sum(int(np.asarray(a).size) for d in module.data.values() for a in d.arrays.values()))
    node_count = len(module.nodes); reachable = len(module.reachable())
    declared = {
        "semantics": declared_meta.get("semantics"),
        "distance": declared_meta.get("distance"),
        "zero_set": declared_meta.get("zero_set"),
        "error_bound": float(declared_meta.get("error_bound", 0.0)),
        "error_class": declared_meta.get("error_class"),
        "lipschitz": float(declared_meta.get("lipschitz", 1.0)),
        "lipschitz_class": declared_meta.get("lipschitz_class"),
        "precision": declared_meta.get("precision"),
        "lods": int(declared_meta.get("lods", 1)),
        "gradient": bool(declared_meta.get("gradient", True)),
        "ray_step_safe": bool(declared_meta.get("ray_step_safe", True)),
    }
    bound_ok = None
    if test.get("ok"):
        if declared["error_class"] == "exact":
            bound_ok = bool(test["field_max"] <= 1e-5)
        else:
            bound_ok = bool(test["field_max"] <= max(declared["error_bound"], 0.0) + 1e-6)
    # static GPU/compiler cost estimate using committed Prompt 09 features if available
    try:
        feats = ucm.extract_features(module, "field", None)
        cm_path = ROOT / "assets" / "prototypes" / "universal_compiler_cost_model.json"
        if cm_path.exists() and "_ucm_model" not in globals():
            globals()["_ucm_model"] = ucm.CostModel.from_dict(json.loads(cm_path.read_text())["model"])
        cm = globals().get("_ucm_model")
        gpu_ns_est = cm.predict_eval_ns_per_point(module, "field", None) if cm else None
        gpu_march_est = cm.predict_march_ms(module, "field", None, 160, 120) if cm else None
        raw_feats = feats.get("raw", {})
    except Exception:
        raw_feats = {}
        gpu_ns_est = None; gpu_march_est = None
    live = 0; max_live = 0
    reach = module.reachable()
    uses = {i: 0 for i in reach}
    for nid in reach:
        for a in module.nodes[nid].args:
            uses[a] = uses.get(a, 0) + 1
    for nid in sorted(reach):
        live += 1; max_live = max(max_live, live)
        for a in module.nodes[nid].args:
            uses[a] -= 1
            if uses[a] == 0:
                live -= 1
    est_regs = int(min(255, max_live * 2 + 8))
    metrics = {
        "ok": bool(test.get("ok") and val.get("ok") and train.get("ok")),
        "train": train, "val": val, "test": test,
        "declared": declared,
        "bound_satisfied_test": bound_ok,
        "bound_ratio": (float(test["field_max"] / max(declared["error_bound"], 1e-12))
                        if test.get("ok") and declared["error_bound"] > 0 else None),
        "lod": lods_info,
        "size": {
            "serialized_bytes_raw": int(raw),
            "asset_bytes_zlib": int(zbytes),
            "data_bytes": data_bytes,
            "data_floats": data_floats,
            "dense64_bytes": DENSE64_BYTES,
            "compression_ratio_vs_dense64": float(DENSE64_BYTES / max(zbytes, 1)),
            "dense16_fp16_bytes": DENSE16_FP16_BYTES,
        },
        "module": {
            "nodes": int(node_count), "reachable_nodes": int(reachable),
            "data_blocks": int(len(module.data)),
            "estimated_registers_ir": est_regs,
            "estimated_gpu_eval_ns_per_point": gpu_ns_est,
            "estimated_gpu_march_ms_160x120": gpu_march_est,
            "static_features": raw_feats,
            "gpu_memory_estimate_bytes": int(data_bytes + reachable * 64),
        },
        "cpu": {
            "build_sec": float(build_sec),
            "serialization_sec": float(serialization_sec),
            "eval_sec_val": eval_sec,
            "eval_us_per_point": eval_us_per_point,
            "eval_timing_cv": timing_cv,
            "total_metric_sec": time.perf_counter() - t0,
        },
    }
    return metrics


def classify_failures(metrics: Dict[str, Any], spec_valid: bool = True) -> List[str]:
    labels: List[str] = []
    if not spec_valid:
        labels.append("malformed_candidate")
    if not metrics or not metrics.get("ok", False):
        # distinguish non-finite/evaluation failures
        err_text = ""
        if metrics:
            for part in ("test", "val", "train"):
                p = metrics.get(part, {})
                if isinstance(p, dict) and p.get("error"):
                    err_text += " " + str(p["error"])
        if "non-finite" in err_text.lower() or "nan" in err_text.lower() or "inf" in err_text.lower():
            labels.append("numerical_instability")
        return sorted(set(labels))
    test = metrics["test"]; val = metrics["val"]
    if test.get("field_max", 0.0) > MAX_FIELD_ERROR:
        labels.append("excessive_geometric_error")
    if test.get("sign_error", 0.0) > MAX_SIGN_ERROR:
        labels.append("incorrect_sign")
    if not test.get("topology_exact", False) or test.get("occupancy_iou", 0.0) < MIN_OCCUPANCY_IOU:
        labels.append("lost_topology")
    if test.get("thin_feature_recall", 1.0) < MIN_THIN_RECALL:
        labels.append("thin_feature_destruction")
    if test.get("normal_mean_deg") is None:
        labels.append("gradient_unavailable")
    elif test.get("normal_mean_deg", 0.0) > 40.0:
        labels.append("gradient_inaccuracy")
    if metrics.get("bound_satisfied_test") is False:
        labels.append("error_bound_underestimated")
    if metrics["size"]["asset_bytes_zlib"] > POOR_COMPRESSION_BYTES:
        labels.append("poor_compression")
    uspt = metrics["cpu"].get("eval_us_per_point")
    if uspt is not None and uspt > EXPENSIVE_EVAL_US_PER_POINT:
        labels.append("expensive_dictionary_access")
    if metrics["module"]["reachable_nodes"] > EXCESSIVE_NODES or metrics["size"]["data_floats"] > EXCESSIVE_DATA_FLOATS:
        labels.append("excessive_shader_complexity")
    if metrics["module"]["estimated_registers_ir"] > HIGH_REGISTER_ESTIMATE:
        labels.append("high_register_pressure")
    lod = metrics.get("lod", {})
    if lod.get("applicable"):
        if lod.get("nonfinite") or lod.get("error"):
            labels.append("lod_evaluation_error")
        if lod.get("monotone") is False or (lod.get("interp_max") is not None and lod.get("interp_max") > MAX_FIELD_ERROR):
            labels.append("unstable_lod_transition")
    if metrics["cpu"]["build_sec"] > EXCESSIVE_BUILD_SEC:
        labels.append("excessive_compilation_time")
    return sorted(set(labels))


SEVERE_FAILURES = {
    "excessive_geometric_error", "incorrect_sign", "lost_topology",
    "thin_feature_destruction", "numerical_instability", "malformed_candidate",
    "incompatible_composition", "unstable_lod_transition", "lod_evaluation_error",
}


def is_feasible(metrics: Dict[str, Any], failure_labels: Sequence[str]) -> bool:
    if not metrics.get("ok", False):
        return False
    return not any(f in SEVERE_FAILURES for f in failure_labels)


def evaluate_candidate(shape_name: str, split: Dict[str, Any], fn: Callable,
                       spec: Dict[str, Any], compatibility: bool = True) -> Dict[str, Any]:
    """Build, measure and classify one candidate on one shape (actual work)."""
    t_all = time.perf_counter()
    shape_meta = {"name": shape_name, "analytic_csg": split["analytic_csg"], "category": split["category"],
                  "tags": split["tags"]}
    v = validate_candidate_spec(spec, shape_meta if compatibility else None)
    if not v["valid"]:
        return {"ok": False, "feasible": False,
                "failure_labels": ["malformed_candidate"] if any("unknown" in e or "must" in e or "missing" in e for e in v["errors"]) else ["incompatible_composition"],
                "errors": v["errors"], "spec_hash": spec_hash(spec) if isinstance(spec, dict) else None,
                "shape": shape_name, "metrics": None, "total_sec": time.perf_counter() - t_all}
    bi = build_candidate_module(shape_meta, fn, spec, split["train"]["P"], compatibility=compatibility)
    if not bi.get("ok"):
        return {"ok": False, "feasible": False, "failure_labels": bi.get("failure_labels", ["malformed_candidate"]),
                "errors": bi.get("errors", []), "spec_hash": spec_hash(spec), "shape": shape_name,
                "metrics": None, "total_sec": time.perf_counter() - t_all, "stage": bi.get("stage")}
    t_ser = time.perf_counter()
    raw = bi["serialized"]; zb = bi["zlib_bytes"]; ser_sec = time.perf_counter() - t_ser
    metrics = evaluate_module_metrics(bi["module"], split, spec, bi["declared_meta"], bi,
                                      build_sec=bi["build_sec"], serialization_sec=ser_sec,
                                      serialized_bytes=len(raw), zlib_bytes=len(zb))
    metrics["ok"] = bool(metrics["ok"] and bi.get("ok"))
    labels = classify_failures(metrics, spec_valid=True)
    if not metrics["ok"]:
        labels = sorted(set(labels + ["numerical_instability"])) if not labels else labels
    return {
        "ok": bool(metrics["ok"]),
        "feasible": is_feasible(metrics, labels),
        "failure_labels": labels,
        "errors": [],
        "spec_hash": spec_hash(spec),
        "shape": shape_name,
        "metrics": metrics,
        "build_info": {k: v for k, v in bi.items() if k not in ("module", "serialized", "zlib_bytes")},
        "total_sec": time.perf_counter() - t_all,
        "compute_sec": bi["build_sec"] + metrics["cpu"]["total_metric_sec"],
    }


def candidate_feature_vector(spec: Dict[str, Any]) -> np.ndarray:
    """Fixed numeric feature vector for learned guidance/transfer models."""
    ops = ["analytic_csg", "grid", "wavelet", "symbol", "tensor", "rbf", "region", "none"]
    feats: List[float] = []
    for role in ("base", "residual"):
        comp = spec.get(role)
        op = "none" if comp is None else comp.get("op", "none")
        for o in ops:
            feats.append(1.0 if op == o else 0.0)
    b = canonical_spec(spec)["base"]
    bp = b["params"]; r = canonical_spec(spec)["residual"]
    rp = r["params"] if r else {}
    feats += [
        float(bp.get("dim", 0)) / 20.0,
        float(bp.get("bits", 0)) / 32.0,
        float(bp.get("keep_fraction", 0.0)),
        float(bp.get("n_symbols", 0)) / 32.0,
        float(bp.get("rank1", 0)) / 12.0,
        float(bp.get("n_centers", 0)) / 64.0,
        float(bp.get("epsilon", 0.0)) / 4.0,
        float(bp.get("max_depth", 0)) / 3.0,
        float(bp.get("budget", 0.0)),
        float(bp.get("basis", 0)) / 2.0,
        float(rp.get("dim", 0)) / 20.0,
        float(rp.get("max_depth", 0)) / 3.0,
        float(rp.get("budget", 0.0)),
        float(rp.get("bits", 0)) / 32.0,
        float(len(spec.get("passes", []))) / 4.0,
    ]
    return np.asarray(feats, dtype=np.float64)


def candidate_feature_names() -> List[str]:
    ops = ["analytic_csg", "grid", "wavelet", "symbol", "tensor", "rbf", "region", "none"]
    names = [f"base_is_{o}" for o in ops] + [f"residual_is_{o}" for o in ops]
    names += ["base_dim", "base_bits", "base_keep_fraction", "base_n_symbols", "base_rank1",
              "base_n_centers", "base_epsilon", "base_max_depth", "base_budget", "base_basis",
              "res_dim", "res_max_depth", "res_budget", "res_bits", "pass_count"]
    return names


def actual_gpu_validate(module: uir.Module, split: Dict[str, Any], workspace: Path,
                        tag: str = "gpu", eval_points: int = 512,
                        march_w: int = 96, march_h: int = 72) -> Dict[str, Any]:
    """Compile a candidate module to SPIR-V and execute actual Vulkan eval/march."""
    t0 = time.perf_counter()
    workspace.mkdir(parents=True, exist_ok=True)
    try:
        comp = ub.compile_gpu(module, root="field", profile=ub.profile_of("vulkan_glsl"))
    except Exception as exc:
        return {"ok": False, "reason": f"compile exception: {type(exc).__name__}: {exc}",
                "compile_sec": time.perf_counter() - t0, "failure_labels": ["excessive_shader_complexity"]}
    if not comp.get("supported") or not comp.get("eval", {}).get("valid") or not comp.get("march", {}).get("valid"):
        return {"ok": False, "reason": comp.get("reason", "unsupported/failed SPIR-V"),
                "compile_ms": comp.get("compile_ms"), "failure_labels": ["excessive_shader_complexity"],
                "compile_sec": time.perf_counter() - t0}
    # use a deterministic subset of test points for GPU/CPU agreement
    P = np.asarray(split["test"]["P"][:eval_points], dtype=np.float32)
    data_path = comp.get("data_path")
    try:
        ev = ub.run_gpu_eval(comp["eval"]["spv_path"], P, iters=5, warmup=3,
                             tmp_tag=f"{tag}_eval", data_path=data_path)
        mr = ub.run_gpu_march(comp["march"]["spv_path"], march_w, march_h, iters=5, warmup=3,
                              tmp_tag=f"{tag}_march", data_path=data_path)
    except Exception as exc:
        return {"ok": False, "reason": f"Vulkan run exception: {type(exc).__name__}: {exc}",
                "compile_ms": comp.get("compile_ms"), "failure_labels": ["numerical_instability"],
                "compile_sec": time.perf_counter() - t0}
    if not ev.get("ok") or not mr.get("ok"):
        return {"ok": False, "reason": (ev.get("reason") or mr.get("reason") or "Vulkan runner failed"),
                "compile_ms": comp.get("compile_ms"),
                "failure_labels": ["numerical_instability"], "compile_sec": time.perf_counter() - t0}
    cpu_vals = np.asarray(ue.evaluate(module, P.astype(np.float64), root="field"), dtype=np.float64)
    gpu_vals = np.asarray(ev.get("values", []), dtype=np.float64)
    if len(gpu_vals) != len(cpu_vals):
        diff_max = None; diff_mean = None
    else:
        d = np.abs(gpu_vals - cpu_vals)
        diff_max = float(np.max(d)) if len(d) else 0.0
        diff_mean = float(np.mean(d)) if len(d) else 0.0
    labels = []
    if diff_max is not None and diff_max > 1e-3:
        labels.append("cpu_gpu_inconsistency")
    if comp.get("estimated_registers", 0) > HIGH_REGISTER_ESTIMATE * 2:
        labels.append("high_register_pressure")
    return {
        "ok": True,
        "device": ev.get("device"), "driver": ev.get("driver"),
        "api": ev.get("api"), "timestamp_period_ns": ev.get("timestamp_period_ns"),
        "compile_ms": comp.get("compile_ms"),
        "eval_spv_bytes": comp.get("eval_spv_bytes"),
        "march_spv_bytes": comp.get("march_spv_bytes"),
        "instructions": comp.get("instructions"),
        "eval_instructions": comp.get("eval_instructions"),
        "march_instructions": comp.get("march_instructions"),
        "estimated_registers": comp.get("estimated_registers"),
        "data_bytes": comp.get("data_bytes"),
        "gpu_memory_bytes_estimate": comp.get("gpu_memory_estimate_bytes", None) or (
            (comp.get("eval_spv_bytes") or 0) + (comp.get("march_spv_bytes") or 0) + (comp.get("data_bytes") or 0)),
        "gpu_eval_points": int(len(P)),
        "gpu_eval_ms_median": float(ev.get("gpu_ms_median", 0.0)),
        "gpu_eval_ns_per_point": float(ev.get("gpu_ns_per_item", 0.0)),
        "gpu_march_ms_median": float(mr.get("gpu_ms_median", 0.0)),
        "gpu_march_width": march_w, "gpu_march_height": march_h,
        "cpu_gpu_max_abs_diff": diff_max, "cpu_gpu_mean_abs_diff": diff_mean,
        "failure_labels": labels,
        "total_sec": time.perf_counter() - t0,
        "note": "Actual Vulkan compute execution via standalone universal_gpu_runner; timings are real timestamps, not the search-time CPU estimate.",
    }


if __name__ == "__main__":
    # lightweight self-check
    s = {"version": SPEC_VERSION, "base": {"op": "grid", "params": {"dim": 12, "bits": 16}},
         "residual": None, "passes": []}
    print("valid", validate_candidate_spec(s, {"name": "sphere", "analytic_csg": True}))
    print("feature_dim", len(candidate_feature_vector(s)))
