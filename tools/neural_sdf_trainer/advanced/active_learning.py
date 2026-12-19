"""Active learning: model-error/uncertainty/thin-region guided exact dataset augmentation."""
from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def dataset_content_hash(ds: Dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in ("pos", "ref", "normal", "strategy", "weight"):
        if k in ds:
            h.update(np.ascontiguousarray(ds[k], dtype=np.float64).tobytes())
    return h.hexdigest()


class ActiveLearner:
    """Selects informative positions and adds exact BVH reference samples to the training set."""

    def __init__(self, cfg: Any, dataset: Dict[str, Any], bvh: Any):
        self.cfg = cfg
        self.dataset = dataset
        self.bvh = bvh
        self.rounds = 0
        self.total_added = 0
        self.reference_queries = 0
        self.history: List[Dict[str, Any]] = []
        self.rng = np.random.default_rng(int(getattr(cfg, "seed", 42)) + 771)

    def _spatial_undercoverage(self, pos: np.ndarray) -> np.ndarray:
        # Coarse 6^3 occupancy counts; inverse density highlights sparse regions.
        root_half = float(self.dataset.get("root_half", getattr(self.cfg, "root_half", 0.62)))
        bins = 6
        idx = np.clip(((pos + root_half) / (2.0 * root_half) * bins).astype(int), 0, bins - 1)
        counts = np.zeros((bins, bins, bins), dtype=np.float64)
        for x, y, z in idx:
            counts[x, y, z] += 1.0
        inv = 1.0 / (1.0 + counts[idx[:, 0], idx[:, 1], idx[:, 2]])
        return inv / max(float(np.max(inv)), 1e-9)

    def propose(self, model: Any, field: Any = None, max_points: Optional[int] = None,
                add_to_dataset: bool = True) -> Dict[str, Any]:
        max_points = int(max_points or getattr(self.cfg, "active_learning_batch", 24))
        pos = np.asarray(self.dataset["pos"], dtype=np.float64)
        ref = np.asarray(self.dataset["ref"], dtype=np.float64)
        if len(pos) == 0 or self.bvh is None:
            return {"points": np.zeros((0, 3)), "errors": np.zeros(0), "added": 0}
        remaining = int(getattr(self.cfg, "active_learning_max_total", 160)) - int(self.total_added)
        max_points = max(0, min(max_points, remaining))
        if max_points == 0:
            return {"points": np.zeros((0, 3)), "errors": np.zeros(0), "added": 0}
        pred = np.asarray(model.evaluate(pos, terms=2), dtype=np.float64)
        err = np.abs(pred - ref)
        prox = np.asarray(self.dataset.get("proximity", np.abs(ref)), dtype=np.float64)
        strat = np.asarray(self.dataset.get("strategy", np.zeros(len(ref))), dtype=np.int64)
        thick = np.asarray(self.dataset.get("thickness", np.full(len(ref), 1.0)), dtype=np.float64)
        root_half = float(self.dataset.get("root_half", getattr(self.cfg, "root_half", 0.62)))
        near = np.exp(-(prox / max(root_half * 0.12, 1e-3)) ** 2)
        under = self._spatial_undercoverage(pos)
        uncertainty = np.zeros(len(pos), dtype=np.float64)
        if field is not None and hasattr(field, "uncertainty"):
            try:
                if getattr(field, "mlp", None) is not None and getattr(field.mlp, "kind", "") == "ensemble":
                    sub = pos[:min(len(pos), 160)]
                    u = np.asarray(field.uncertainty(sub), dtype=np.float64)
                    uncertainty[:len(u)] = u
            except Exception:
                pass
        # Uncertainty only available on a capped subset for expensive ensembles; normalize.
        u_max = w_u = max(float(np.max(uncertainty)), 1e-9)
        uncertainty = uncertainty / u_max
        thin_weight = float(getattr(self.cfg, "active_learning_thin_weight", 1.2))
        thin_bonus = np.where((strat == 4) | (thick < float(getattr(self.cfg, "thin_feature_threshold", 0.075))),
                              1.0, 0.0)
        score = err * (1.0 + 1.5 * near) + 0.5 * uncertainty * float(getattr(self.cfg, "active_learning_disagreement_weight", 1.5))
        score += 0.25 * thin_weight * thin_bonus + 0.15 * under
        # Avoid duplicates in selection.
        order = np.argsort(score)[::-1]
        select_idx = []
        seen = set()
        for i in order:
            ii = int(i)
            if ii in seen:
                continue
            # Skip points extremely close to an already selected point.
            if select_idx:
                dmin = float(np.min(np.linalg.norm(pos[select_idx] - pos[ii], axis=1)))
                if dmin < root_half * 0.015:
                    continue
            select_idx.append(ii); seen.add(ii)
            if len(select_idx) >= max_points:
                break
        if not select_idx:
            select_idx = [int(order[0])]
        chosen = np.asarray(select_idx, dtype=np.int64)
        n_jitter = max(1, (max_points * 3) // 5)
        n_jitter = min(n_jitter, len(chosen))
        # Generate deterministic perturbations around the worst points and blend with thin probes.
        jitter_scale = max(0.005, 0.035 * root_half)
        base = pos[chosen[:n_jitter]]
        new_pts = [base + self.rng.normal(0.0, jitter_scale, (len(base), 3))]
        # Midpoint / normal-offset probes around chosen high-error points.
        normals = np.asarray(self.dataset.get("normal", np.zeros_like(pos)), dtype=np.float64)
        n_mid = max(0, max_points - n_jitter)
        if n_mid > 0:
            pick = chosen[:min(len(chosen), n_mid)]
            offs = self.rng.uniform(-0.04, 0.04, (len(pick), 1)) * self.rng.choice([-1.0, 1.0], (len(pick), 1))
            mid = pos[pick] + normals[pick] * offs
            if len(mid):
                new_pts.append(mid)
        new_pts = np.concatenate(new_pts, axis=0)
        if len(new_pts) < max_points:
            # Additional thin-surface probes with bounded ray thickness screening.
            n_extra = max_points - len(new_pts)
            sp, sn, st = self.bvh.sample_surface(max(n_extra * 3, 8), self.rng)
            thick_s = self.bvh.surface_thickness(sp, sn, max_dist=max(0.08, float(getattr(self.cfg, "thin_feature_threshold", 0.075)) * 2.0))
            order_t = np.argsort(thick_s)[:n_extra]
            new_pts = np.concatenate([new_pts, sp[order_t]], axis=0)
        new_pts = new_pts[:max_points]
        root_half_domain = float(self.dataset.get("root_half", getattr(self.cfg, "root_half", 0.62)))
        # Exact reference evaluation of proposed positions (bounded batch).
        sd, info = self.bvh.signed_distance(new_pts)
        self.reference_queries += len(new_pts)
        # Append to dataset in-place with consistent metadata fields.
        self._append(new_pts, np.asarray(sd, dtype=np.float64), info, root_half_domain)
        self.rounds += 1
        self.total_added += len(new_pts)
        rec = {"round": self.rounds, "added": int(len(new_pts)), "reference_queries": int(len(new_pts)),
               "error_max_before": float(np.max(err)), "error_mean_before": float(np.mean(err))}
        self.history.append(rec)
        self.dataset["dataset_hash"] = dataset_content_hash(self.dataset)
        return {"points": new_pts, "errors": err[chosen], "added": int(len(new_pts)),
                "new_reference": np.asarray(sd), "history": rec}

    def _append(self, pts: np.ndarray, signed: np.ndarray, info: Dict[str, Any], root_half: float) -> None:
        ds = self.dataset
        n = len(pts)
        ds["pos"] = np.concatenate([np.asarray(ds["pos"]), pts.astype(np.float32)], axis=0)
        ds["ref"] = np.concatenate([np.asarray(ds["ref"]), signed.astype(np.float32)], axis=0)
        normals = np.asarray(info.get("normals", np.zeros((n, 3))), dtype=np.float32)
        ds["normal"] = np.concatenate([np.asarray(ds.get("normal", np.zeros((len(ds["pos"]) - n, 3)))), normals], axis=0)
        prox = np.abs(signed).astype(np.float32)
        ds["proximity"] = np.concatenate([np.asarray(ds.get("proximity", np.abs(ds["ref"][:-n]))), prox], axis=0)
        ds["inside"] = np.concatenate([np.asarray(ds.get("inside", np.zeros(len(ds["pos"]) - n, dtype=np.int8))),
                                       np.asarray(info.get("inside", np.zeros(n)), dtype=np.int8)], axis=0)
        cls = np.where(signed < -1e-7, -1, np.where(signed > 1e-7, 1, 0)).astype(np.int8)
        ds["classification"] = np.concatenate([np.asarray(ds.get("classification", np.zeros(len(ds["pos"]) - n, dtype=np.int8))), cls], axis=0)
        region = np.floor((pts + root_half) / (2.0 * root_half) * 4.0).astype(np.int32)
        region = np.clip(region, 0, 3)
        rid = (region[:, 0] + 4 * (region[:, 1] + 4 * region[:, 2])).astype(np.int32)
        ds["region"] = np.concatenate([np.asarray(ds.get("region", np.zeros(len(ds["pos"]) - n, dtype=np.int32))), rid], axis=0)
        ds["curvature"] = np.concatenate([np.asarray(ds.get("curvature", np.zeros(len(ds["pos"]) - n, dtype=np.float32))),
                                          np.zeros(n, dtype=np.float32)], axis=0)
        ds["thickness"] = np.concatenate([np.asarray(ds.get("thickness", np.ones(len(ds["pos"]) - n, dtype=np.float32))),
                                          np.full(n, 0.08, dtype=np.float32)], axis=0)
        conf = np.asarray(info.get("confidence", np.ones(n)), dtype=np.float32)
        ds["confidence"] = np.concatenate([np.asarray(ds.get("confidence", np.ones(len(ds["pos"]) - n, dtype=np.float32))), conf], axis=0)
        w = (0.5 + 2.0 * np.exp(-(np.abs(signed) / max(0.085, 1e-3)) ** 2) + 0.25).astype(np.float32)
        ds["weight"] = np.concatenate([np.asarray(ds.get("weight", np.ones(len(ds["pos"]) - n, dtype=np.float32))), w], axis=0)
        ds["strategy"] = np.concatenate([np.asarray(ds.get("strategy", np.zeros(len(ds["pos"]) - n, dtype=np.int8)), dtype=np.int8),
                                         np.full(n, 6, dtype=np.int8)], axis=0)
        ds["sample_count"] = np.int32(len(ds["pos"]))
        ds["active_learning_rounds"] = np.int32(self.rounds)

    def state_dict(self) -> Dict[str, Any]:
        return {"rounds": self.rounds, "total_added": self.total_added,
                "reference_queries": self.reference_queries, "history": list(self.history),
                "rng_state": self.rng.bit_generator.state}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.rounds = int(state.get("rounds", 0))
        self.total_added = int(state.get("total_added", 0))
        self.reference_queries = int(state.get("reference_queries", 0))
        self.history = list(state.get("history", []))
        if "rng_state" in state:
            self.rng.bit_generator.state = state["rng_state"]
