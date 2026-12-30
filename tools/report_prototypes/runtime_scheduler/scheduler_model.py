#!/usr/bin/env python3
"""CPU scheduling helpers, priority queues, temporal invalidation rules and
GPU-calibrated cost models for the Prompt 10 runtime scheduler prototype.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

FEATURE_NAMES = [
    "log1p_pixels",
    "log1p_prims",
    "log1p_nodes",
    "log1p_leaves",
    "log1p_leaf_entries",
    "log1p_avg_leaf_prims",
    "log1p_root_radius",
    "log1p_negative_fraction",
    "log_max_lod",
    "enable_shadow",
    "enable_reflection",
    "is_baseline",
    "is_hierarchical",
    "is_adaptive",
    "is_persistent",
    "is_wavefront",
    "is_compact_pass",
]

PLAN_FEATURE_NAMES = [
    "log1p_pixels", "log1p_prims", "log1p_nodes", "log1p_leaves",
    "log1p_leaf_entries", "log1p_avg_leaf_prims", "log1p_root_radius", "log1p_negative_fraction",
    "frac_glass", "frac_metal", "frac_emissive", "frac_stone",
    "frac_terrain", "frac_foliage", "frac_organic", "frac_dark",
    "max_lod_is_0", "max_lod_is_1", "max_lod_is_2",
    "enable_shadow", "enable_reflection", "hysteresis", "target_px",
]


def scene_features(meta: Dict[str, Any]) -> Dict[str, float]:
    neg = float(meta.get("field_samples", {}).get("negative_fraction", 0.0))
    return {
        "pixels": float(meta.get("width", 256) * meta.get("height", 192)),
        "prims": float(meta.get("num_prims", 1)),
        "nodes": float(meta.get("num_nodes", 1)),
        "leaves": float(meta.get("num_leaves", 1)),
        "leaf_entries": float(meta.get("num_leaf_prim_entries", 1)),
        "avg_leaf_prims": float(meta.get("avg_leaf_prims", 1.0)),
        "root_radius": float(meta.get("root_radius", 1.0)),
        "negative_fraction": neg,
    }


def encode_scene(meta: Dict[str, Any]) -> np.ndarray:
    sf = scene_features(meta)
    return np.array([
        math.log1p(sf["pixels"]), math.log1p(sf["prims"]), math.log1p(sf["nodes"]),
        math.log1p(sf["leaves"]), math.log1p(sf["leaf_entries"]), math.log1p(sf["avg_leaf_prims"]),
        math.log1p(sf["root_radius"]), math.log1p(max(0.0, sf["negative_fraction"] * 100.0 + 1.0)),
    ], dtype=np.float64)


def pass_feature_vector(meta: Dict[str, Any], strategy: str, pass_name: str) -> np.ndarray:
    base = encode_scene(meta)
    flags = {
        "max_lod": 2.0 if strategy in ("adaptive_lod", "temporal", "frame_budget", "combined") else 0.0,
        "shadow": 1.0 if strategy != "frame_budget" else 1.0,
        "reflection": 0.0 if "secondary_shadow" == pass_name else (1.0 if strategy in ("baseline", "front_to_back", "hierarchical_pruning", "active_compaction", "persistent_queue", "wavefront", "combined", "adaptive_lod", "temporal") else 0.0),
    }
    inds = [
        float(strategy == "baseline"), float(strategy in ("front_to_back", "hierarchical_pruning", "active_compaction", "wavefront", "combined")),
        float(strategy in ("adaptive_lod", "temporal", "frame_budget", "combined")), float(strategy == "persistent_queue"),
        float(strategy == "wavefront" or pass_name.startswith("secondary_") or pass_name == "wavefront_resolve"),
        float(pass_name in ("compact", "wavefront_primary", "wavefront_resolve", "lod_select") or pass_name.startswith("secondary_")),
    ]
    return np.concatenate([base, [flags["max_lod"], flags["shadow"], flags["reflection"]], np.asarray(inds, dtype=np.float64)])


def plan_feature_vector(meta: Dict[str, Any], plan: Dict[str, Any]) -> np.ndarray:
    base = encode_scene(meta)
    mc = meta.get("material_counts", {}) or {}
    tot = max(float(sum(mc.values())), 1.0)
    fracs = [float(mc.get(k, 0)) / tot for k in
             ("glass", "metal", "emissive", "stone", "terrain", "foliage", "organic", "dark")]
    max_lod = int(plan.get("max_lod", 2))
    return np.concatenate([
        base, fracs,
        [1.0 if max_lod == 0 else 0.0, 1.0 if max_lod == 1 else 0.0, 1.0 if max_lod == 2 else 0.0],
        [float(plan.get("shadow", True)), float(plan.get("reflection", True)),
         float(plan.get("hysteresis", 0.0)), float(plan.get("target_px", 2.0))],
    ]).astype(np.float64)


PLAN_CATALOG: List[Dict[str, Any]] = [
    {"name": "full_lod2_shadow_reflection", "max_lod": 2, "shadow": True, "reflection": True,
     "priority": 100, "description": "mandatory primary+transmission, shadows, medium/fine detail, reflections"},
    {"name": "lod2_shadow_no_reflection", "max_lod": 2, "shadow": True, "reflection": False,
     "priority": 80, "description": "mandatory primary+transmission, shadows, medium/fine detail; reflection deferred"},
    {"name": "lod1_shadow_no_reflection", "max_lod": 1, "shadow": True, "reflection": False,
     "priority": 60, "description": "mandatory primary+transmission, shadows, medium detail; fine detail+reflection deferred"},
    {"name": "lod0_shadow_no_reflection", "max_lod": 0, "shadow": True, "reflection": False,
     "priority": 40, "description": "mandatory primary+transmission, shadows; all optional detail/reflection deferred"},
    {"name": "lod1_no_shadow_no_reflection", "max_lod": 1, "shadow": False, "reflection": False,
     "priority": 20, "description": "mandatory primary+transmission and medium detail; shadows/reflection deferred"},
    {"name": "lod0_no_shadow_no_reflection", "max_lod": 0, "shadow": False, "reflection": False,
     "priority": 0, "description": "mandatory primary+transmission at base detail only"},
]


def plan_runner_args(plan: Dict[str, Any]) -> List[str]:
    return ["--max-lod", str(int(plan["max_lod"])),
            "--skip-shadow", "0" if plan.get("shadow", True) else "1",
            "--skip-reflection", "0" if plan.get("reflection", True) else "1"]


def _ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = 0.5) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    n, d = X.shape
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
    w = sol[1:] / sd
    b = float(sol[0] - np.dot(w, mu))
    return w, b, {"mu": mu.tolist(), "sd": sd.tolist()}


def _metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, Any]:
    err = p - y
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 1.0
    return {
        "rows": int(len(y)),
        "r2": float(r2),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mape": float(np.mean(np.abs(err) / np.maximum(np.abs(y), 1e-9))),
    }


class LinearPassCostModel:
    """Calibrated pass/plan cost model with log-target regression and honest
    leave-one-out / held-out diagnostics. Measured timings are never replaced
    by predictions in result tables."""

    def __init__(self):
        self.pass_w: Optional[List[float]] = None
        self.pass_b: float = 0.0
        self.plan_w: Optional[List[float]] = None
        self.plan_b: float = 0.0
        self.diagnostics: Dict[str, Any] = {}

    def fit(self, pass_rows: Sequence[Dict[str, Any]], plan_rows: Sequence[Dict[str, Any]],
            train_scenes: Sequence[str], test_scenes: Sequence[str], lam: float = 0.5,
            plan_lam: float = 2.0) -> None:
        tr_ps = [r for r in pass_rows if r["scene"] in train_scenes]
        te_ps = [r for r in pass_rows if r["scene"] in test_scenes]
        Xp = np.stack([pass_feature_vector(r["meta"], r["strategy"], r["pass"]) for r in pass_rows])
        yp_log = np.log(np.maximum([r["gpu_ms"] for r in pass_rows], 1e-6))
        # use train split for model; full for diagnostics
        Xp_tr = np.stack([pass_feature_vector(r["meta"], r["strategy"], r["pass"]) for r in tr_ps])
        yp_tr = np.log(np.maximum([r["gpu_ms"] for r in tr_ps], 1e-6))
        w, b, _ = _ridge_fit(Xp_tr, yp_tr, lam)
        self.pass_w, self.pass_b = [float(v) for v in w], float(b)
        pred_tr = np.exp(Xp_tr @ w + b)
        pred_te = np.exp(np.stack([pass_feature_vector(r["meta"], r["strategy"], r["pass"]) for r in te_ps]) @ w + b) if te_ps else np.array([])
        true_tr = np.array([r["gpu_ms"] for r in tr_ps])
        true_te = np.array([r["gpu_ms"] for r in te_ps])
        # LOO on all
        pred_loo = []
        for i in range(len(pass_rows)):
            mask = np.ones(len(pass_rows), dtype=bool); mask[i] = False
            wi, bi, _ = _ridge_fit(Xp[mask], yp_log[mask], lam)
            pred_loo.append(math.exp(float(Xp[i] @ wi + bi)))
        pass_diag = {
            "train": _metrics(true_tr, pred_tr),
            "heldout": _metrics(true_te, pred_te) if len(true_te) else {},
            "loo": _metrics(np.exp(yp_log), np.array(pred_loo)),
        }

        tr_pl = [r for r in plan_rows if r["scene"] in train_scenes]
        te_pl = [r for r in plan_rows if r["scene"] in test_scenes]
        Xq = np.stack([plan_feature_vector(r["meta"], r["plan"]) for r in plan_rows]) if plan_rows else np.zeros((0, len(PLAN_FEATURE_NAMES)))
        yq_log = np.log(np.maximum([r["gpu_ms"] for r in plan_rows], 1e-6))
        if tr_pl:
            Xq_tr = np.stack([plan_feature_vector(r["meta"], r["plan"]) for r in tr_pl])
            yq_tr = np.log(np.maximum([r["gpu_ms"] for r in tr_pl], 1e-6))
            wq, bq, _ = _ridge_fit(Xq_tr, yq_tr, plan_lam)
            self.plan_w, self.plan_b = [float(v) for v in wq], float(bq)
        else:
            self.plan_w, self.plan_b = None, 0.0
        plan_diag = {}
        if self.plan_w is not None and plan_rows:
            p_tr = np.exp(np.stack([plan_feature_vector(r["meta"], r["plan"]) for r in tr_pl]) @ np.asarray(self.plan_w) + self.plan_b)
            p_te = np.exp(np.stack([plan_feature_vector(r["meta"], r["plan"]) for r in te_pl]) @ np.asarray(self.plan_w) + self.plan_b) if te_pl else np.array([])
            plan_diag = {
                "train": _metrics(np.array([r["gpu_ms"] for r in tr_pl]), p_tr),
                "heldout": _metrics(np.array([r["gpu_ms"] for r in te_pl]), p_te) if te_pl else {},
            }
        self.diagnostics = {
            "pass_feature_names": FEATURE_NAMES,
            "plan_feature_names": PLAN_FEATURE_NAMES,
            "pass_coefficients": self.pass_w, "pass_intercept": self.pass_b,
            "plan_coefficients": self.plan_w, "plan_intercept": self.plan_b,
            "pass_metrics": pass_diag, "plan_metrics": plan_diag,
            "train_scenes": list(train_scenes), "heldout_scenes": list(test_scenes),
            "regularization_lambda_pass": lam, "regularization_lambda_plan": plan_lam,
            "target_transform": "log(gpu_ms); predictions exponentiated and clamped to >=1e-4 ms",
            "note": "Calibrated from actual Vulkan timestamp pass timings; predictions are estimates and all result tables keep measured values.",
        }

    def predict_pass_ms(self, meta: Dict[str, Any], strategy: str, pass_name: str) -> float:
        if self.pass_w is None:
            return 1.0
        x = pass_feature_vector(meta, strategy, pass_name)
        return float(max(1e-4, math.exp(float(x @ np.asarray(self.pass_w) + self.pass_b))))

    def predict_plan_ms(self, meta: Dict[str, Any], plan: Dict[str, Any]) -> float:
        if self.plan_w is None:
            return 1.0
        x = plan_feature_vector(meta, plan)
        return float(max(1e-4, math.exp(float(x @ np.asarray(self.plan_w) + self.plan_b))))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "runtime-scheduler-cost-model-v1",
            "pass_weights": self.pass_w, "pass_intercept": self.pass_b,
            "plan_weights": self.plan_w, "plan_intercept": self.plan_b,
            "diagnostics": self.diagnostics,
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")


@dataclass(order=True)
class WorkItem:
    priority: int = 0
    seq: int = 0
    item_id: str = field(compare=False, default="")
    kind: str = field(compare=False, default="primary")
    pixel: int = field(compare=False, default=0)
    estimated_cost_ms: float = field(compare=False, default=0.0)
    required_inputs: Tuple[str, ...] = field(compare=False, default=())
    mandatory: bool = field(compare=False, default=False)


class PriorityWorkQueue:
    """Deterministic priority-ordered work queue with bounded capacity,
    dependency readiness checks and explicit overflow accounting."""

    KINDS = {"primary", "shadow", "reflection", "transmission", "detail_refine", "background"}

    def __init__(self, capacity: int = 1024):
        self.capacity = int(capacity)
        self.items: List[WorkItem] = []
        self.completed_inputs: set = set()
        self.overflow_policy = "defer_lowest_optional"
        self.accepted = 0
        self.deferred = 0
        self.rejected_invalid = 0
        self._seq = 0

    def submit(self, item: Dict[str, Any]) -> str:
        """Submit a work item; returns accepted/deferred/rejected_invalid/blocked."""
        kind = str(item.get("kind", ""))
        item_id = str(item.get("id", "") or "")
        pixel = item.get("pixel", 0)
        priority = item.get("priority", 0)
        try:
            pixel = int(pixel); priority = int(priority)
        except Exception:
            self.rejected_invalid += 1
            return "rejected_invalid"
        if (kind not in self.KINDS or not item_id or pixel < 0 or priority < 0 or
                not math.isfinite(float(item.get("estimated_cost_ms", 0.0))) or
                float(item.get("estimated_cost_ms", 0.0)) < 0.0):
            self.rejected_invalid += 1
            return "rejected_invalid"
        req = tuple(str(x) for x in item.get("required_inputs", ()))
        self._seq += 1
        wi = WorkItem(priority=priority, seq=self._seq, item_id=item_id, kind=kind,
                      pixel=pixel, estimated_cost_ms=float(item.get("estimated_cost_ms", 0.0)),
                      required_inputs=req, mandatory=bool(item.get("mandatory", False)))
        if len(self.items) >= self.capacity:
            # Keep mandatory work; defer the lowest-priority optional item (largest
            # numeric priority, newest on ties) when the incoming item outranks it.
            optional = [x for x in self.items if not x.mandatory]
            if optional:
                lowest = max(optional, key=lambda x: (x.priority, x.seq))
                if lowest.priority > wi.priority or wi.mandatory:
                    self.items.remove(lowest)
                    self.deferred += 1
                    self._push(wi)
                    return "accepted_evicted_optional"
            self.deferred += 1
            return "deferred_overflow"
        self._push(wi)
        return "accepted"

    def _push(self, wi: WorkItem):
        self.items.append(wi)

    def pop(self) -> Optional[WorkItem]:
        """Pop highest priority ready item (lower priority value = higher priority)."""
        # item order: highest priority = smallest priority field; deterministic seq
        ready = [x for x in self.items if all(r in self.completed_inputs for r in x.required_inputs)]
        if not ready:
            return None
        wi = min(ready, key=lambda x: (x.priority, x.seq))
        self.items.remove(wi)
        self.accepted += 1
        self.completed_inputs.add(wi.item_id)
        return wi

    def pending(self) -> List[WorkItem]:
        return sorted(self.items, key=lambda x: (x.priority, x.seq))


class BudgetPlanner:
    def __init__(self, cost_model: LinearPassCostModel,
                 catalog: Optional[List[Dict[str, Any]]] = None):
        self.model = cost_model
        self.catalog = catalog or PLAN_CATALOG

    def mandatory_plan(self) -> Dict[str, Any]:
        return self.catalog[-1]

    def plan(self, meta: Dict[str, Any], budget_ms: float) -> Dict[str, Any]:
        budget_ms = float(budget_ms)
        rows = []
        for plan in self.catalog:
            pred = self.model.predict_plan_ms(meta, plan)
            rows.append({"plan": plan, "predicted_gpu_ms": pred,
                         "fits_budget": pred <= budget_ms})
        chosen = None
        for row in rows:  # catalog ordered highest priority/quality first
            if row["predicted_gpu_ms"] <= budget_ms:
                chosen = row
                break
        exhausted = chosen is None
        if chosen is None:
            chosen = rows[-1]
        return {
            "budget_ms": budget_ms,
            "selected_plan": dict(chosen["plan"]),
            "predicted_gpu_ms": chosen["predicted_gpu_ms"],
            "budget_exhausted": bool(exhausted),
            "mandatory_executed": True,
            "deferred_low_priority": [] if chosen["plan"]["name"].startswith("full") else [
                x for x in ("reflection", "fine_detail", "shadows") if
                (x == "reflection" and not chosen["plan"]["reflection"]) or
                (x == "fine_detail" and chosen["plan"]["max_lod"] < 2) or
                (x == "shadows" and not chosen["plan"]["shadow"])
            ],
            "candidate_predictions": [
                {"name": r["plan"]["name"], "predicted_gpu_ms": r["predicted_gpu_ms"],
                 "fits_budget": r["fits_budget"]} for r in rows
            ],
            "rationale": (
                f"budget {budget_ms:.4g} ms; selected priority-ranked plan {chosen['plan']['name']} "
                f"predicted {chosen['predicted_gpu_ms']:.4g} ms; "
                + ("budget exhausted — mandatory primary/transmission plan still executed and flagged"
                   if exhausted else f"deferred={[] if chosen['plan']['name'].startswith('full') else 'optional low-priority work'}")
            ),
        }


def select_lod_projected(error0: float, error1: float, center: Sequence[float],
                          camera_pos: Sequence[float], radius: float,
                          tan_half_fov: float, image_height: int,
                          target_px: float = 2.0, old_lod: Optional[int] = None,
                          hysteresis: bool = False, max_lod: int = 2) -> int:
    """CPU mirror of the GLSL projected-error LOD selector in lod_select.comp.

    The score is projected pixel error (world-space leaf error multiplied by
    pixelScale from distance plus leaf radius), not distance alone.  Hysteresis
    uses a 1.25x/0.75x dead-band around the projected target and always returns
    a clamped discrete LOD in [0, max_lod].
    """
    c = np.asarray(center, dtype=np.float64)
    cam = np.asarray(camera_pos, dtype=np.float64)
    dist = max(float(np.linalg.norm(c - cam)) - float(radius), 0.04)
    tan_half = max(float(tan_half_fov), 1e-4)
    pixel_scale = 0.5 * float(image_height) / (dist * tan_half)
    e0 = max(float(error0), 0.0) * pixel_scale
    e1 = max(float(error1), 0.0) * pixel_scale
    target = max(float(target_px), 0.05)
    ideal = 0
    if e0 > target:
        ideal = 1
    if e1 > target:
        ideal = 2
    chosen = ideal
    if hysteresis and old_lod is not None and 0 <= int(old_lod) <= 2:
        old = int(old_lod)
        if ideal > old:
            old_err = e0 if old == 0 else e1
            if old_err <= target * 1.25:
                chosen = old
        elif ideal < old:
            ideal_err = e0 if ideal == 0 else (e1 if ideal == 1 else 0.0)
            if not (ideal_err < target * 0.75):
                chosen = old
    chosen = min(chosen, max(0, int(max_lod)))
    return max(0, min(2, int(chosen)))


def temporal_decision(previous_state: Optional[Dict[str, Any]], current_scene_hash: str,
                      current_camera: np.ndarray, current_geometry_hash: Optional[str] = None,
                      current_params_hash: Optional[str] = None,
                      camera_eps: float = 1e-7) -> Dict[str, Any]:
    """Safe temporal reuse rule: a full-frame hit/depth cache is reused only
    when scene identity, moving-geometry identity, parameter/option identity
    and every camera basis scalar are identical within eps; otherwise
    invalidate and retrace.  LOD history may be reused only as a selecting
    hint and is always revalidated against projected error every frame."""
    if previous_state is None:
        return {"reuse_hit_cache": False, "reuse_lod_history": False,
                "reason": "no_previous_state", "invalidated": False}
    if previous_state.get("scene_hash") != current_scene_hash:
        return {"reuse_hit_cache": False, "reuse_lod_history": False,
                "reason": "scene_hash_changed", "invalidated": True}
    prev_geom = previous_state.get("geometry_hash", previous_state.get("scene_hash"))
    if current_geometry_hash is not None and prev_geom != current_geometry_hash:
        return {"reuse_hit_cache": False, "reuse_lod_history": False,
                "reason": "moving_geometry_changed", "invalidated": True}
    if current_params_hash is not None and previous_state.get("params_hash") != current_params_hash:
        return {"reuse_hit_cache": False, "reuse_lod_history": False,
                "reason": "material_or_option_params_changed", "invalidated": True}
    prev_cam = np.asarray(previous_state.get("camera", []), dtype=np.float64)
    cur_cam = np.asarray(current_camera, dtype=np.float64)
    if prev_cam.shape != cur_cam.shape:
        return {"reuse_hit_cache": False, "reuse_lod_history": False,
                "reason": "invalid_previous_camera_shape", "invalidated": True}
    delta = float(np.max(np.abs(prev_cam - cur_cam))) if cur_cam.size else 0.0
    same = delta <= camera_eps
    return {
        "reuse_hit_cache": bool(same),
        "reuse_lod_history": True,
        "reason": "camera_scene_params_unchanged" if same else "camera_changed_invalidate_hit_cache_lod_hint_revalidated",
        "invalidated": not same,
        "camera_delta_max": delta,
    }
