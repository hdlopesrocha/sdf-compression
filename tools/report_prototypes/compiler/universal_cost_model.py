#!/usr/bin/env python3
"""Static features and GPU-calibrated cost models for the universal compiler.

Static estimates rank candidates cheaply.  Calibrated linear models are fitted
to actual Vulkan timestamp measurements of generated kernels; validation uses
held-out programs and/or leave-one-out diagnostics.  Measured GPU timings are
kept separate from predictions and never replaced by estimates.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import universal_ir as uir
import universal_eval as ue

FEATURE_NAMES = [
    "log1p_ir_nodes",
    "log1p_spirv_instr",
    "log1p_arith_ops",
    "log1p_mem_ops",
    "log1p_branch_loops",
    "log1p_dynamic_ops",
    "log1p_data_floats",
    "log1p_ext_insts",
]

# Approximate static cost weights per operation (used only as a cheap prior).
_STATIC_OP_COST = {
    "coord": 0.0, "const": 0.2, "vconst": 0.3, "vec3": 0.5, "vadd": 2.0, "vsub": 2.0,
    "vmul": 3.0, "vscale": 2.0, "vneg": 1.0, "vdot": 3.0, "vlen": 4.0, "vcomp": 0.5,
    "translate": 2.0, "rotate": 10.0, "scale_point": 3.0, "fold_x": 1.0, "mirror_point": 5.0,
    "repeat_point": 5.0, "warp_twist": 25.0,
    "sphere": 5.0, "ellipsoid": 14.0, "box": 7.0, "rounded_box": 10.0, "capsule": 7.0,
    "cylinder": 12.0, "cone": 18.0, "torus": 12.0, "plane": 3.0,
    "add": 1.0, "sub": 1.0, "mul": 1.5, "div": 8.0, "neg": 0.5, "abs": 1.0, "sqrt": 6.0,
    "exp": 12.0, "tanh": 12.0, "min": 1.0, "max": 1.0, "sign": 1.0, "clamp": 2.0,
    "offset": 1.0, "scale_bias": 2.0, "union": 1.2, "intersect": 1.2, "subtract": 1.5,
    "smooth_union": 8.0, "smooth_intersect": 8.0, "smooth_subtract": 9.0, "residual": 2.0,
    "poly": 12.0, "gradient": 1.0, "repeat_union": 1.5, "symmetry_union": 8.0,
    "rbf_field": 1.0, "grid_sampled": 1.0, "wavelet_field": 1.0, "symbol_field": 1.0,
    "tensor_field": 1.0, "region_field": 1.0,
}


def dynamic_op_estimate(module: uir.Module, root_id: int) -> float:
    """Estimate expanded operations for structural/data fields (not a timing)."""
    memo: Dict[int, float] = {}
    def rec(nid: int) -> float:
        if nid in memo:
            return memo[nid]
        nd = module.nodes[nid]
        op = nd.op
        base_children = sum(rec(a) for a in nd.args)
        if op == "repeat_union":
            c = _STATIC_OP_COST.get(module.nodes[nd.args[0]].op, 1.0)
            val = len(nd.params[0]) * max(rec(nd.args[0]), 1.0)
        elif op == "symmetry_union":
            val = 2.0 * rec(nd.args[0]) + 4.0
        elif op == "region_field":
            db = module.data[nd.params[0]]
            A = db.arrays
            active = int(np.sum(np.all(A["children"] < 0, axis=1)))
            # selector loop checks active boxes, then evaluates quadratic model
            val = float(active) * 12.0 + 30.0
        elif op == "rbf_field":
            db = module.data[nd.params[0]]
            val = float(len(db.arrays["centers"])) * 14.0 + 6.0
        elif op in ("grid_sampled", "wavelet_field", "symbol_field", "tensor_field"):
            val = 45.0  # trilinear interpolation + index math
        elif op == "poly":
            val = float(max(1, len(nd.params[0]))) * 4.0 + 2.0
        else:
            val = base_children + _STATIC_OP_COST.get(op, 2.0)
        memo[nid] = float(val)
        return memo[nid]
    return rec(root_id)


def extract_features(module: uir.Module, root: str, backend_info: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    root_id = module.roots[root]
    reach = module.reachable([root_id])
    ev_stats = {}
    if backend_info and backend_info.get("supported") and backend_info.get("eval"):
        sp = backend_info["eval"].get("spirv_stats", {})
    elif backend_info and backend_info.get("spirv_stats"):
        sp = backend_info["spirv_stats"].get("eval", {})
    else:
        sp = {}
    qb = backend_info.get("eval", {}).get("spirv_stats", sp) if backend_info else sp
    # accept either GPU artifact or plain eval stats
    stats = {}
    if backend_info:
        if "spirv_stats" in backend_info and isinstance(backend_info["spirv_stats"], dict) and "eval" in backend_info["spirv_stats"]:
            stats = backend_info["spirv_stats"]["eval"]
        elif "eval" in backend_info and isinstance(backend_info["eval"], dict):
            stats = backend_info["eval"].get("spirv_stats", {})
        elif "instructions" in backend_info:
            stats = backend_info
    data_floats = 0
    for nid in reach:
        nd = module.nodes[nid]
        if nd.op in ("rbf_field",):
            data_floats += 4 * len(module.data[nd.params[0]].arrays["centers"])
        elif nd.op == "region_field":
            db = module.data[nd.params[0]]
            active = int(np.sum(np.all(db.arrays["children"] < 0, axis=1)))
            data_floats += active * 10 + active * 6
        elif nd.op in ("grid_sampled", "wavelet_field", "symbol_field", "tensor_field"):
            data_floats += int(ue.get_reconstructed_grid(module, nid).size) + 8
    dyn = dynamic_op_estimate(module, root_id)
    # weighted static op score as extra prior but keep fixed feature set
    raw = {
        "ir_nodes": len(reach),
        "spirv_instr": int(stats.get("instructions", len(reach) * 6)),
        "arith_ops": int(stats.get("arithmetic_ops", max(1, len(reach)))),
        "mem_ops": int(stats.get("memory_ops", 0)),
        "branch_loops": int(stats.get("branch_ops", 0) + stats.get("loops", 0)),
        "dynamic_ops": float(dyn),
        "data_floats": float(data_floats),
        "ext_insts": int(stats.get("ext_insts", 0)),
    }
    feats = {}
    feats["raw"] = raw
    for k, v in raw.items():
        feats[f"log1p_{k}"] = float(math.log1p(max(0.0, float(v))))
    feats["raw_static_ops"] = float(sum(_STATIC_OP_COST.get(module.nodes[nid].op, 2.0) for nid in reach))
    return feats


def _feature_vec(feats: Dict[str, Any]) -> np.ndarray:
    return np.array([float(feats.get(k, 0.0)) for k in FEATURE_NAMES], dtype=np.float64)


@dataclass
class CostModel:
    feature_names: List[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    eval_weights: Optional[List[float]] = None
    eval_intercept: float = 0.0
    march_weights: Optional[List[float]] = None
    march_intercept: float = 0.0
    march_ref_width: int = 320
    march_ref_height: int = 240
    eval_train_metrics: Dict[str, Any] = field(default_factory=dict)
    eval_loo_metrics: Dict[str, Any] = field(default_factory=dict)
    march_train_metrics: Dict[str, Any] = field(default_factory=dict)
    march_loo_metrics: Dict[str, Any] = field(default_factory=dict)
    calibration_meta: Dict[str, Any] = field(default_factory=dict)
    calibrated: bool = False

    def _fw(self, w, intercept, feats):
        if not self.calibrated or w is None:
            # static prior fallback: approximate ns/pt and march ms from features
            raw = feats.get("raw", {})
            dyn = max(1.0, float(raw.get("dynamic_ops", 10.0)))
            # conservative static fallback coefficients are rough ranking estimates only
            ns = 0.02 + 0.008 * dyn + 0.004 * float(raw.get("spirv_instr", 10))
            return float(max(0.01, ns))
        x = _feature_vec(feats)
        v = float(np.dot(np.asarray(w, dtype=np.float64), x) + intercept)
        return float(max(1e-4, v))

    def predict_eval_ns_per_point(self, module: uir.Module, root: str, backend_info: Optional[Dict[str, Any]] = None) -> float:
        feats = extract_features(module, root, backend_info)
        return self._fw(self.eval_weights, self.eval_intercept, feats)

    def predict_march_ms(self, module: uir.Module, root: str, backend_info: Optional[Dict[str, Any]] = None,
                         width: int = 320, height: int = 240) -> float:
        feats = extract_features(module, root, backend_info)
        if self.calibrated and self.march_weights is not None:
            base = self._fw(self.march_weights, self.march_intercept, feats)
            # scale linearly with pixel count from the calibration reference frame
            return float(max(1e-4, base * (width * height) / max(1.0, float(self.march_ref_width * self.march_ref_height))))
        # fallback: predicted sample cost * approximate average steps * pixels
        ns_pt = self.predict_eval_ns_per_point(module, root, backend_info)
        return float(max(1e-4, ns_pt * width * height * 8.0 / 1.0e6))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calibrated": self.calibrated, "feature_names": self.feature_names,
            "eval_weights": self.eval_weights, "eval_intercept": self.eval_intercept,
            "march_weights": self.march_weights, "march_intercept": self.march_intercept,
            "march_ref_width": self.march_ref_width, "march_ref_height": self.march_ref_height,
            "eval_train_metrics": self.eval_train_metrics, "eval_loo_metrics": self.eval_loo_metrics,
            "march_train_metrics": self.march_train_metrics, "march_loo_metrics": self.march_loo_metrics,
            "calibration_meta": self.calibration_meta,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CostModel":
        return cls(feature_names=list(d.get("feature_names", FEATURE_NAMES)),
                   eval_weights=d.get("eval_weights"), eval_intercept=float(d.get("eval_intercept", 0.0)),
                   march_weights=d.get("march_weights"), march_intercept=float(d.get("march_intercept", 0.0)),
                   march_ref_width=int(d.get("march_ref_width", 320)), march_ref_height=int(d.get("march_ref_height", 240)),
                   eval_train_metrics=d.get("eval_train_metrics", {}),
                   eval_loo_metrics=d.get("eval_loo_metrics", {}),
                   march_train_metrics=d.get("march_train_metrics", {}),
                   march_loo_metrics=d.get("march_loo_metrics", {}),
                   calibration_meta=d.get("calibration_meta", {}),
                   calibrated=bool(d.get("calibrated", False)))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(to_builtin(self.to_dict()), indent=2) + "\n")

    @classmethod
    def load(cls, path) -> "CostModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


def to_builtin(o):
    if isinstance(o, dict): return {str(k): to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_builtin(v) for v in o]
    if isinstance(o, np.ndarray): return [to_builtin(v) for v in o.tolist()]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, (np.bool_,)): return bool(o)
    return o


def _fit_ridge(X: np.ndarray, y: np.ndarray, lam: float = 1e-3) -> Tuple[np.ndarray, float]:
    """Fit standardized ridge linear model with intercept; return weights in raw feature space."""
    n, d = X.shape
    if n == 0:
        return np.zeros(d), 0.0
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Xs = (X - mu) / sd
    Xa = np.column_stack([np.ones(n), Xs])
    reg = lam * np.eye(d + 1)
    reg[0, 0] = 0.0
    try:
        sol = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ y)
    except Exception:
        sol = np.linalg.lstsq(Xa, y, rcond=None)[0]
    intercept_s = float(sol[0])
    ws = sol[1:]
    # convert to raw space: pred = intercept_s + sum ws_j*(x_j-mu_j)/sd_j
    w_raw = ws / sd
    intercept_raw = intercept_s - float(np.dot(w_raw, mu))
    return w_raw, intercept_raw


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    if len(y_true) == 0:
        return {}
    yt = np.asarray(y_true, dtype=np.float64); yp = np.asarray(y_pred, dtype=np.float64)
    err = yp - yt
    ss_res = float(np.sum(err * err)); ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 1.0
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(yt), 1e-9)))
    try:
        corr = float(np.corrcoef(yt, yp)[0, 1]) if len(yt) > 1 and np.std(yt) > 0 and np.std(yp) > 0 else 0.0
    except Exception:
        corr = 0.0
    return {"rows": int(len(yt)), "r2": float(r2), "mae": mae, "mape": mape,
            "pearson_r": corr, "median_abs_error": float(np.median(np.abs(err)))}


def fit_cost_models(rows: Sequence[Dict[str, Any]], lam: float = 0.05,
                    march_ref_width: int = 160, march_ref_height: int = 120) -> CostModel:
    """Fit eval and march regressions from calibration rows with leave-one-out metrics."""
    if not rows:
        return CostModel(calibrated=False)
    X = np.stack([_feature_vec(r["features"]) for r in rows])
    ye = np.array([float(r.get("gpu_ns_per_item", r.get("gpu_eval_ns_per_item"))) for r in rows])
    ym = np.array([float(r.get("gpu_march_ms", r.get("gpu_eval_march_ms"))) for r in rows])
    we, be = _fit_ridge(X, ye, lam)
    wm, bm = _fit_ridge(X, ym, lam)
    eval_pred = X @ we + be
    march_pred = X @ wm + bm
    # leave-one-out predictions
    loo_e = []; loo_m = []
    if len(rows) >= 4:
        for i in range(len(rows)):
            mask = np.ones(len(rows), dtype=bool); mask[i] = False
            w_i, b_i = _fit_ridge(X[mask], ye[mask], lam)
            loo_e.append(float(X[i] @ w_i + b_i))
            w_j, b_j = _fit_ridge(X[mask], ym[mask], lam)
            loo_m.append(float(X[i] @ w_j + b_j))
    else:
        loo_e = list(eval_pred); loo_m = list(march_pred)
    model = CostModel(
        eval_weights=[float(v) for v in we], eval_intercept=float(be),
        march_weights=[float(v) for v in wm], march_intercept=float(bm),
        eval_train_metrics=_metrics(ye, eval_pred),
        eval_loo_metrics=_metrics(ye, np.array(loo_e)),
        march_train_metrics=_metrics(ym, march_pred),
        march_loo_metrics=_metrics(ym, np.array(loo_m)),
        march_ref_width=int(march_ref_width), march_ref_height=int(march_ref_height),
        calibration_meta={
            "rows": len(rows), "feature_names": list(FEATURE_NAMES),
            "target_eval": "gpu_ns_per_item (Vulkan timestamp, calibration protocol)",
            "target_march": f"gpu_march_ms at {march_ref_width}x{march_ref_height} fixed camera",
            "regularization_lambda": float(lam),
            "note": "Linear surrogate calibrated on actual generated-kernel Vulkan timestamps; LOO diagnostics reported; predictions are estimates, not measurements.",
        }, calibrated=True)
    return model


def static_ranking_score(module: uir.Module, root: str, backend_info: Optional[Dict[str, Any]] = None) -> float:
    feats = extract_features(module, root, backend_info)
    raw = feats["raw"]
    return float(feats["raw_static_ops"] + 0.05 * raw["dynamic_ops"] + 0.02 * raw["data_floats"])
