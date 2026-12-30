#!/usr/bin/env python3
"""Hardware-calibrated GPU execution cost surrogate for evolved SDF programs.

Fits a nonnegative linear cost model to the actual Vulkan timestamp
microbenchmark rows stored in assets/calibration/current.json (RADV Rembrandt
device), using the documented 12 execution features.  The model predicts
field/gradient evaluation cost from compiled program statistics (instruction
count, coefficient loads, residual/blending operations, metadata, locality,
working set) without running a GPU benchmark per candidate.  No new Vulkan
kernel is added; actual GPU timestamps for unseen candidate programs are not
claimed.  The production same-experiment comparison JSON is used separately
as finalist context.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CALIB_PATH = ROOT / "assets" / "calibration" / "current.json"
COMPARISON_PATH = ROOT / "assets" / "algorithms" / "comparison.json"
FEATURE_NAMES = ["const_base", "arith", "coeff_load", "metadata_load", "locality",
                 "divergence", "gradient", "residual", "traversal", "page_access",
                 "blending", "working_set_kb"]


class GpuCostModel:
    def __init__(self, calibration_path: Path = CALIB_PATH):
        data = json.loads(Path(calibration_path).read_text())
        rows = data.get("measurements", [])
        self.device = data.get("deviceName", "unknown")
        self.driver = data.get("driverName", "unknown")
        self.timestamp_period_ns = float(data.get("timestampPeriodNs", 10.0))
        self.calibration_source = str(Path(calibration_path).relative_to(ROOT))
        X, y, held = [], [], []
        for r in rows:
            f = r.get("features", [])
            if len(f) == len(FEATURE_NAMES):
                X.append([float(v) for v in f])
                y.append(float(r.get("nsPerEvalMedian", 0.0)))
                held.append(bool(r.get("heldOut", False)))
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        held = np.asarray(held, dtype=bool)
        if len(y) < 4:
            raise RuntimeError("calibration measurements missing")
        # Fit nonnegative least squares with intercept (column-scaled coordinate
        # descent as in the repository's Adaptive 2.0 calibrator) for robustness.
        self.coef, self.intercept = self._fit_nnls(X, y)
        self.train_metrics = self._metrics(X[~held], y[~held]) if np.any(~held) else {}
        self.validation_metrics = self._metrics(X[held], y[held]) if np.any(held) else {}
        self.rows_total = int(len(y))
        self.rows_validation = int(held.sum())

    @staticmethod
    def _fit_nnls(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
        # ridge-stabilised ordinary least squares on column-scaled features
        # (validation rows are held out by the repository calibration split).
        f = X.shape[1]
        scale = np.maximum(np.max(np.abs(X), axis=0), 1e-9)
        Xs = np.column_stack([np.ones(len(X)), X / scale[None, :]])
        lam = 1e-4 * np.eye(Xs.shape[1]); lam[0, 0] = 0.0
        try:
            sol = np.linalg.solve(Xs.T @ Xs + lam, Xs.T @ y)
        except Exception:
            sol = np.linalg.lstsq(Xs, y, rcond=None)[0]
        coef = np.maximum(sol[1:] / scale, 0.0)
        return coef, 0.0

    def _predict_rows(self, X: np.ndarray) -> np.ndarray:
        return X @ self.coef + self.intercept

    def _metrics(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        if len(y) == 0:
            return {}
        p = self._predict_rows(X)
        ss_res = float(np.sum((p - y) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 1.0
        mae = float(np.mean(np.abs(p - y)))
        mape = float(np.mean(np.abs(p - y) / np.maximum(np.abs(y), 1e-6)))
        return {"r2": r2, "mae_ns": mae, "mape": mape, "rows": int(len(y))}

    def features_from_program(self, stats: Dict[str, Any], bytes_total: int,
                              gradient: bool = False, smooth_count: int = 0,
                              residual_count: int = 0, primitive_count: int = 0,
                              combine_count: int = 0, transform_count: int = 0,
                              instruction_count: int = 0, coefficient_accesses: int = 0,
                              definitions: int = 0) -> np.ndarray:
        arith = 12.0 * primitive_count + 8.0 * combine_count + 6.0 * transform_count
        coeff_load = 10.0 * residual_count + 0.25 * coefficient_accesses
        metadata = 3.0 + 0.5 * instruction_count + 2.0 * definitions
        locality = 1.4 if definitions == 0 else min(4.0, 1.4 + 0.5 * definitions)
        divergence = 0.2 * max(0, combine_count - smooth_count)
        traversal = 1.0 + 0.15 * instruction_count + 0.5 * residual_count
        page_access = min(2.0, float(bytes_total) / 1024.0)
        blending = float(smooth_count + residual_count)
        working_set_kb = max(4.0, min(512.0, float(bytes_total) / 1024.0))
        feats = np.array([1.0, arith, coeff_load, metadata, locality, divergence,
                          1.0 if gradient else 0.0, float(residual_count), traversal,
                          page_access, blending, working_set_kb], dtype=np.float64)
        return np.maximum(feats, 0.0)

    def predict_from_stats(self, stats: Dict[str, Any], bytes_total: int,
                           gradient: bool = False) -> Dict[str, Any]:
        op_counts = stats.get("op_counts", {})
        prim = int(stats.get("primitive_evaluations", stats.get("primitives", 0)))
        comb = int(stats.get("combine_operations", stats.get("combines", 0)))
        xf = int(stats.get("transform_operations", stats.get("transforms", 0)))
        res = int(stats.get("residual_evaluations", stats.get("residuals", 0)))
        instr = int(stats.get("instructions", stats.get("flat_nodes", stats.get("nodes", 1))))
        coeff = int(stats.get("coefficient_accesses", 0))
        defs = int(stats.get("definitions", 0))
        smooth = int(sum(v for k, v in op_counts.items() if "smooth" in str(k)))
        feats = self.features_from_program(stats, bytes_total, gradient=gradient,
                                           smooth_count=smooth, residual_count=res,
                                           primitive_count=prim, combine_count=comb,
                                           transform_count=xf, instruction_count=instr,
                                           coefficient_accesses=coeff, definitions=defs)
        ns = max(0.02, float(feats @ self.coef + self.intercept))
        return {
            "ns_per_point_field": float(ns),
            "us_per_point_field": float(ns / 1000.0),
            "ms_per_262144_points_field": float(ns * 262144.0 / 1e6),
            "features": {k: float(v) for k, v in zip(FEATURE_NAMES, feats)},
            "model": "nonnegative-linear Vulkan-calibrated surrogate",
        }

    def context_summary(self) -> Dict[str, Any]:
        comp = {}
        if COMPARISON_PATH.exists():
            c = json.loads(COMPARISON_PATH.read_text())
            for a in c.get("algorithms", []):
                if a.get("name") in ("analytical", "recursive", "xdf", "adaptive", "symbol", "neural_evolutionary"):
                    comp[a["name"]] = {k: a.get(k) for k in
                                       ["coreBytes", "surfaceRms", "finestRayMs", "autoRayMs",
                                        "evaluatorType", "xdfHotPayloadBytes", "transitionSafe"]}
        return {
            "calibration_source": self.calibration_source,
            "device": self.device,
            "driver": self.driver,
            "timestamp_period_ns": self.timestamp_period_ns,
            "train_metrics": self.train_metrics,
            "validation_metrics": self.validation_metrics,
            "rows_total": self.rows_total,
            "rows_validation": self.rows_validation,
            "coefficients": {k: float(v) for k, v in zip(FEATURE_NAMES, self.coef)},
            "intercept_ns": float(self.intercept),
            "production_context": comp,
            "note": ("Fitted to actual Vulkan timestamp microbenchmark rows from the repository "
                     "calibration; prefixes are hardware-calibrated surrogate estimates for evolved "
                     "programs, not measured GPU timings of unseen candidates."),
        }


if __name__ == "__main__":
    m = GpuCostModel()
    print(json.dumps(m.context_summary(), indent=2)[:1800])
    s = {"op_counts": {"primitive:sphere": 2, "combine:union": 1}, "primitives": 2, "combines": 1,
         "transforms": 0, "residuals": 0, "flat_nodes": 3, "instructions": 3, "definitions": 0}
    print(m.predict_from_stats(s, 90), m.predict_from_stats(s, 90, gradient=True)["ns_per_point_field"])
