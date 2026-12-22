"""Neural LOD Mimic (NLM) — per-octree-LOD neural distillation trainer.

NLM trains one compact neural student per octree LOD level to mimic the original
(high-resolution exact-triangle) signed distance field, minimizing weighted SDF
error with a surface/near-surface emphasis that increases with LOD depth.  The
student ensemble then guides error-driven octree refinement: regions where the
per-LOD students disagree or remain inaccurate receive priority, and every node
is distilled into a compact local quadratic residual evaluated by the existing
FLDD type-14 hierarchical GPU evaluator.  The resulting model is exported as a
standard NEVS v1 / FLDD type-14 artifact and exposed as the separate
``neural_lod_mimic`` algorithm.

Runtime performs no neural inference: all neural students are training-time
teachers/guides; the exported artifact contains only analytical primitive CSG
expressions plus per-node local quadratic residuals.
"""
from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .model import (
    SDFModel, ExprTree, NodeRecord, PrimitiveNode, PolyNode, OperatorNode,
    poly_eval_np, poly_grad_np, NODE_FLAG_LEAF, NODE_FLAG_HAS_RESIDUAL,
    FOLD_LIPSCHITZ_ELLIPSOID, residual_window_np, PRIM_NAMES,
    OP_SMOOTH_UNION, OP_SMOOTH_SUBTRACT, _quat_normalize,
)
from .neural import NumpyMLP, featurize, fit_coupled_interp_heads
from .mesh import load_obj, TriangleBVH, generate_dataset, save_dataset, load_dataset
from .evolution import (
    Individual, ReferenceEvaluator, lod_depth_vector, interp_lod_depth_vector,
    _finalize_lods_and_bounds, _kmeans, _cluster_to_primitive,
)
from .ehsc import (
    EHSCConfig, EHSCGeometryField, generate_ehsc_dataset, greedy_cluster_union,
    simplify_tree, quantize_tree_params, evaluate_model_ehsc, exact_model_sizes,
    adaptive_refine_ehsc, residual_cleanup, prune_to_depth, _safe_json_metadata,
    hard_constraints_satisfied,
)


@dataclass
class LodMimicConfig(EHSCConfig):
    """Configuration for the Neural LOD Mimic trainer."""

    profile: str = "balanced"
    profiles: List[str] = field(default_factory=lambda: ["balanced"])
    max_depth: int = 5
    max_nodes: int = 3600
    max_lods: int = 6
    error_target: float = 0.0012
    adaptive_probe_budget: int = 60000
    refinement_probes_per_child: int = 15
    adaptive_near_probe_fraction: float = 0.30
    refinement_snapshot_interval: int = 0
    surface_fit_weight: float = 4.0
    root_opt_iters: int = 700
    root_clusters: int = 8
    lod_heads: int = 6
    student_hidden: int = 32
    student_epochs: int = 70
    student_lr: float = 0.009
    student_surface_samples: int = 768
    student_near_samples: int = 512
    student_near_fraction: float = 0.6
    warm_start_model: str = ""
    # Normal-aware mode: >0 trains an auxiliary surface-normal head on every
    # per-LOD student and refits leaf quadratic residuals with normal-vector
    # constraints against the original reference SDF.
    normal_loss_weight: float = 0.0
    normal_refit_weight: float = 0.15
    normal_refit_surface_samples: int = 60000
    normal_refit_near_samples: int = 30000
    normal_refit_min_points: int = 6
    normal_refit_ridge: float = 0.005
    normal_refit_guard: float = 1.15
    normal_refit_seed: int = 123
    # Lipschitz-constrained mode (new neural algorithm): student eikonal/1-Lipschitz
    # gradient penalty, conservative 1-Lipschitz ellipsoid root, and Lipschitz-guarded
    # value+normal leaf refits on dense surface/near/domain samples.
    lipschitz_mode: bool = False
    lipschitz_loss_weight: float = 0.0
    lipschitz_eikonal_weight: float = 0.0
    lipschitz_cap: float = 1.0
    normal_unit_weight: float = 0.0
    lipschitz_refit_weight: float = 20.0
    lipschitz_refit_iters: int = 6
    lipschitz_domain_samples: int = 0
    lipschitz_leaf_corners: bool = True
    lipschitz_root_ellipsoid: bool = True
    lipschitz_residual_window: bool = False
    lipschitz_residual_scale: float = 1.0
    lipschitz_linear_blend: bool = False
    # Interpolation-aware Lipschitz mode (new neural codec): besides per-LOD endpoint
    # fitting, jointly minimize adjacent-LOD linear blend errors across the continuous
    # LOD interpolation timeline in student training and in multi-pass residual refits.
    # ``evolutionary_nlm`` applies all NLM techniques (normal-aware per-LOD students,
    # Lipschitz/eikonal regularization, conservative root projection, interpolation-aware
    # multi-pass refit, smoothstep blending and audited descriptor lip) on top of a
    # warm-started Neural Evolutionary hierarchy. ``evolutionary_mixed_nlm`` uses the same
    # all-NLM pipeline but fits the LOD-0 root with all nine basic analytical SDF primitive
    # types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane)
    # including per-primitive non-uniform scale and quaternion rotations.
    evolutionary_nlm: bool = False
    evolutionary_mixed_nlm: bool = False
    evolutionary_skeleton_nlm: bool = False
    mixed_root_surface_samples: int = 1000
    skeleton_root_surface_samples: int = 1000
    skeleton_max_anchor_offset: float = 0.12
    skeleton_anchor_weight: float = 0.015
    interp_mode: bool = False
    interp_weight: float = 0.0
    interp_epochs: int = 0
    interp_lr: float = 0.01
    interp_alphas: int = 5
    interp_refit_weight: float = 0.0
    interp_endpoint_weight: float = 0.0
    interp_refit_passes: int = 1
    interp_eval_alphas: int = 9
    lipschitz_lattice_samples: bool = True
    lipschitz_lattice_radius: float = 0.95
    lipschitz_domain_weight: float = 3.0
    lipschitz_audit_volume_samples: int = 1200
    blend_delta: Optional[float] = None
    enable_pruning: bool = False
    enable_residual_templates: bool = False
    enable_composite_dictionary: bool = False
    enable_structural_mutations: bool = False
    enable_symmetry: bool = False
    enable_quantization_evolution: bool = False
    validate_profiles: bool = False
    verbose: bool = True


class LodMimicStudentEnsemble:
    """Per-LOD neural students trained against the original SDF.

    Each head predicts the original signed distance (world units) from the shared
    16-D coordinate-feature encoding.  Heads use progressively tighter near-surface
    weighting at finer octree LOD depths so every level learns its own surface error
    profile.  At distillation time the ensemble exposes the local disagreement/error
    signal used to prioritize octree splits.
    """

    def __init__(self, heads: List[NumpyMLP], root_half: float,
                 lod_depths: Sequence[int], metrics: Optional[List[dict]] = None):
        self.heads = heads
        self.root_half = float(root_half)
        self.lod_depths = [int(x) for x in lod_depths]
        self.metrics = metrics or []

    def _predict_all(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points, dtype=np.float64)
        single = p.ndim == 1
        pp = p.reshape(1, 3) if single else p
        X = featurize(pp, self.root_half)
        vals = np.stack([h.predict(X)[:, 0] * self.root_half for h in self.heads], axis=0)
        return vals[:, 0] if single else vals

    def predict(self, points: np.ndarray) -> Dict[str, np.ndarray]:
        vals = self._predict_all(points)
        if vals.ndim == 1:
            vals = vals[None, :]
        # Heads are trained on the same original SDF; disagreement indicates regions
        # that need finer octree resolution at some LOD.
        spread = np.std(vals, axis=0)
        subdiv = np.clip(spread / max(0.03 * self.root_half, 1e-4), 0.0, 1.0)
        return {"subdivision_prob": subdiv, "expected_error": spread,
                "sdf_heads": vals}

    def sdf(self, points: np.ndarray, lod: Optional[int] = None) -> np.ndarray:
        vals = self._predict_all(points)
        if lod is None:
            return np.mean(vals, axis=0)
        idx = int(max(0, min(len(self.heads) - 1, lod)))
        return vals[idx]

    def state_dict(self) -> dict:
        return {"heads": [h.state_dict() for h in self.heads],
                "root_half": self.root_half, "lod_depths": list(self.lod_depths),
                "metrics": list(self.metrics)}


def _student_dataset(train_ds: dict, bvh: TriangleBVH, cfg: LodMimicConfig) -> Dict[str, np.ndarray]:
    """Augment the balanced training samples with exact zero-level and near-surface samples.

    Each sample also carries the reference surface-normal target (used by the
    optional normal-aware neural student head) and a validity mask restricting
    normal supervision to the surface/near-surface band.
    """
    pos = np.asarray(train_ds["pos"], dtype=np.float64)
    ref = np.asarray(train_ds["ref"], dtype=np.float64)
    weight = np.asarray(train_ds.get("weight", np.ones(len(ref))), dtype=np.float64)
    prox = np.asarray(train_ds.get("proximity", np.abs(ref)), dtype=np.float64)
    normals = np.asarray(train_ds.get("normal", np.zeros((len(pos), 3))), dtype=np.float64)
    near_thresh = max(0.04, 0.07 * float(cfg.root_half))
    normal_valid = prox <= near_thresh
    rng = np.random.default_rng(int(cfg.seed) + 4101)
    try:
        sp, sn, _ = bvh.sample_surface(int(cfg.student_surface_samples), rng)
        sp = np.asarray(sp, dtype=np.float64)
        sn = np.asarray(sn, dtype=np.float64)
        pos_list = [pos, sp]
        ref_list = [ref, np.zeros(len(sp), dtype=np.float64)]
        weight_list = [weight, np.full(len(sp), 0.75, dtype=np.float64)]
        prox_list = [prox, np.zeros(len(sp), dtype=np.float64)]
        normal_list = [normals, sn]
        nvalid_list = [normal_valid, np.ones(len(sp), dtype=bool)]
        n_near = int(cfg.student_near_samples)
        if n_near > 0 and len(sp) > 0:
            idx = rng.integers(0, len(sp), size=n_near)
            mag = rng.uniform(0.004, 0.045, size=n_near)
            sgn = np.where(rng.random(n_near) < 0.5, -1.0, 1.0)
            q = sp[idx] + sn[idx] * (sgn * mag)[:, None]
            sd, info = bvh.signed_distance(q)
            good = np.isfinite(sd)
            q, sd = q[good], np.asarray(sd, dtype=np.float64)[good]
            qn = np.asarray(info.get("normals", sn[idx]), dtype=np.float64)[good]
            pos_list.append(q)
            ref_list.append(sd)
            weight_list.append(np.full(len(q), float(cfg.student_near_fraction), dtype=np.float64))
            prox_list.append(np.abs(sd))
            normal_list.append(qn)
            nvalid_list.append(np.ones(len(q), dtype=bool))
        pos = np.concatenate(pos_list, axis=0)
        ref = np.concatenate(ref_list, axis=0)
        weight = np.concatenate(weight_list, axis=0)
        prox = np.concatenate(prox_list, axis=0)
        normals = np.concatenate(normal_list, axis=0)
        normal_valid = np.concatenate(nvalid_list, axis=0)
    except Exception:
        pass
    return {"pos": pos, "ref": ref, "weight": np.maximum(weight, 1e-6), "proximity": prox,
            "normal": normals, "normal_valid": normal_valid}


def _eval_student(mlp: NumpyMLP, ds: dict, cfg: LodMimicConfig) -> Dict[str, float]:
    pos = np.asarray(ds["pos"], dtype=np.float64)
    ref = np.asarray(ds["ref"], dtype=np.float64)
    weight = np.asarray(ds.get("weight", np.ones(len(ref))), dtype=np.float64)
    prox = np.asarray(ds.get("proximity", np.abs(ref)), dtype=np.float64)
    pred = mlp.predict(featurize(pos, cfg.root_half))[:, 0] * cfg.root_half
    err = pred - ref
    wsum = max(float(np.sum(weight)), 1e-9)
    sdf_rms = float(np.sqrt(np.sum(weight * err * err) / wsum))
    sdf_max = float(np.max(np.abs(err))) if len(err) else 0.0
    surf_mask = prox <= max(0.03, 0.06 * cfg.root_half)
    if np.count_nonzero(surf_mask) < 8:
        surf_mask = np.ones(len(ref), dtype=bool)
    se = err[surf_mask]
    surface_rms = float(np.sqrt(np.mean(se * se))) if len(se) else sdf_rms
    surface_max = float(np.max(np.abs(se))) if len(se) else sdf_max
    nz = np.abs(ref) > 0.004
    sign_mismatch = float(np.mean((np.sign(pred[nz]) != np.sign(ref[nz])).astype(np.float64))) if np.any(nz) else 0.0
    normal_deg = 0.0
    pn = None
    if int(getattr(mlp, "dims", [0, 0])[-1]) >= 4 and "normal" in ds:
        outp = mlp.predict(featurize(pos, cfg.root_half))
        pn = np.asarray(outp[:, 1:4], dtype=np.float64)
        pn = pn / np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-8)
        mask = prox <= max(0.03, 0.06 * cfg.root_half)
        if np.count_nonzero(mask) >= 4:
            nr = np.asarray(ds["normal"], dtype=np.float64)[mask]
            nr = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-8)
            dots = np.clip(np.abs(np.sum(pn[mask] * nr, axis=1)), 0.0, 1.0)
            normal_deg = float(np.mean(np.degrees(np.arccos(dots))))
    # Analytic SDF input-gradient diagnostics of the neural student.
    grad_max = 1.0; grad_p99 = 1.0; grad_dev = 0.0; lip_violation = 0.0
    try:
        if len(getattr(mlp, "W", [])) == 3:
            X = featurize(pos, cfg.root_half)
            W0, b0, W1, b1, W2, b2 = mlp.W[0], mlp.b[0], mlp.W[1], mlp.b[1], mlp.W[2], mlp.b[2]
            a1 = np.tanh(X @ W0 + b0); a2 = np.tanh(a1 @ W1 + b1)
            t1 = 1.0 - a1 * a1; t2 = 1.0 - a2 * a2
            d2 = t2 * W2[:, 0][None, :]; s1 = d2 @ W1.T; d1 = s1 * t1; gX = d1 @ W0.T
            from .neural import _feature_jacobian_unscaled
            Jf = _feature_jacobian_unscaled(pos / max(float(cfg.root_half), 1e-6))
            G = np.einsum('nf,nfd->nd', gX, Jf) / max(float(cfg.root_half), 1e-6)
            gn = np.linalg.norm(G, axis=1)
            grad_max = float(np.max(gn)) if len(gn) else 1.0
            grad_p99 = float(np.percentile(gn, 99)) if len(gn) else 1.0
            grad_dev = float(np.mean(np.abs(gn - 1.0))) if len(gn) else 0.0
            lip_violation = float(np.mean(gn > 1.05)) if len(gn) else 0.0
        if pn is not None:
            pn_len = np.linalg.norm(np.asarray(mlp.predict(featurize(pos, cfg.root_half))[:, 1:4], dtype=np.float64), axis=1)
    except Exception:
        pass
    return {
        "sdf_rms": sdf_rms, "sdf_max": sdf_max,
        "surface_rms": surface_rms, "surface_max": surface_max,
        "normal_mean_deg": normal_deg,
        "sign_mismatch_rate": sign_mismatch,
        "samples": int(len(pos)),
        "weighted_mse": float(np.sum(weight * err * err) / wsum),
        "grad_max_norm": grad_max, "grad_p99_norm": grad_p99,
        "grad_mean_abs_dev": grad_dev, "lipschitz_violation_frac": lip_violation,
    }



def _interp_alpha_grid(n: int, include_endpoints: bool = False) -> List[float]:
    """Deterministic fractional LOD interpolation samples in [0, 1]."""
    n = max(1, int(n))
    if include_endpoints:
        return [float(x) for x in np.linspace(0.0, 1.0, max(2, n))]
    return [float(x) for x in (np.arange(n, dtype=np.float64) + 1.0) / float(n + 1)]


def _student_interp_metrics(students: LodMimicStudentEnsemble, ds: dict,
                            cfg: LodMimicConfig, eval_alphas: int = 9) -> Dict[str, Any]:
    """Adjacent-LOD linear blend error of the per-LOD neural students on a dataset."""
    pos = np.asarray(ds["pos"], dtype=np.float64)
    ref = np.asarray(ds["ref"], dtype=np.float64)
    weight = np.asarray(ds.get("weight", np.ones(len(ref))), dtype=np.float64)
    prox = np.asarray(ds.get("proximity", np.abs(ref)), dtype=np.float64)
    vals = students._predict_all(pos)
    sm = prox <= max(0.03, 0.06 * float(cfg.root_half))
    if np.count_nonzero(sm) < 8:
        sm = np.ones(len(ref), dtype=bool)
    alphas = _interp_alpha_grid(eval_alphas, include_endpoints=True)
    L = len(students.heads)
    pairs = []
    if L > 1:
        for l in range(L - 1):
            for a in alphas:
                pred = (1.0 - a) * vals[l] + a * vals[l + 1]
                err = pred - ref
                wsum = max(float(np.sum(weight)), 1e-9)
                pairs.append({
                    "lodA": int(l), "lodB": int(l + 1), "alpha": float(a),
                    "sdf_rms": float(np.sqrt(np.mean(err * err))) if len(err) else 0.0,
                    "weighted_sdf_rms": float(np.sqrt(np.sum(weight * err * err) / wsum)),
                    "surface_rms": float(np.sqrt(np.mean(err[sm] ** 2))),
                    "surface_max": float(np.max(np.abs(err[sm]))),
                })
    if not pairs:
        return {"lods": L, "alphas": alphas, "pairs": [], "mean_sdf_rms": 0.0,
                "mean_surface_rms": 0.0, "max_surface_max": 0.0}
    return {
        "lods": int(L), "alphas": alphas, "pairs": _safe_json_metadata(pairs),
        "mean_sdf_rms": float(np.mean([p["sdf_rms"] for p in pairs])),
        "mean_weighted_sdf_rms": float(np.mean([p["weighted_sdf_rms"] for p in pairs])),
        "mean_surface_rms": float(np.mean([p["surface_rms"] for p in pairs])),
        "max_surface_max": float(max(p["surface_max"] for p in pairs)),
    }

def train_lod_students(train_ds: dict, val_ds: dict, bvh: TriangleBVH,
                       cfg: LodMimicConfig) -> Tuple[LodMimicStudentEnsemble, Dict[str, Any]]:
    t0 = time.time()
    ds = _student_dataset(train_ds, bvh, cfg)
    pos = ds["pos"]
    ref = ds["ref"]
    base_w = np.maximum(ds["weight"], 1e-6)
    prox = ds["proximity"]
    X = featurize(pos, cfg.root_half)
    Y = (ref / max(cfg.root_half, 1e-6)).reshape(-1, 1)
    lod_depths = lod_depth_vector(int(cfg.lod_heads), int(cfg.max_depth))
    lipschitz_mode_l = bool(getattr(cfg, "lipschitz_mode", False))
    interp_mode_l = bool(getattr(cfg, "interp_mode", False))
    normal_mode = float(getattr(cfg, "normal_loss_weight", 0.0)) > 0.0 or lipschitz_mode_l
    ntargets = None; nvalid = None; nweights = None
    if normal_mode:
        ntargets = np.asarray(ds["normal"], dtype=np.float64)
        ntargets = ntargets / np.maximum(np.linalg.norm(ntargets, axis=1, keepdims=True), 1e-8)
        nvalid = np.asarray(ds["normal_valid"], dtype=bool)
        nweights = np.where(nvalid, np.maximum(base_w, 0.25), 0.0)
    heads: List[NumpyMLP] = []
    metrics: List[Dict[str, Any]] = []
    histories: List[List[float]] = []
    head_weights: List[np.ndarray] = []
    for l, depth in enumerate(lod_depths):
        # Finer LODs emphasize progressively tighter near-surface bands; every head
        # is supervised by the original SDF and preserves the balanced solid mass.
        scale = max(cfg.root_half / (2.0 ** max(1, depth)), 0.015)
        if depth <= 0:
            near_boost = np.ones(len(pos), dtype=np.float64)
        else:
            near_boost = 1.0 + (1.2 + 0.5 * l) * np.exp(-(prox / scale) ** 2)
        w = (base_w * near_boost)
        w = w / max(float(np.mean(w)), 1e-9)
        head_weights.append(w.reshape(-1, 1).copy())
        mlp = NumpyMLP(16, int(cfg.student_hidden), 4 if normal_mode else 1,
                       seed=int(cfg.seed) + 300 + 17 * l, depth=2)
        if normal_mode:
            lip_kwargs = {}
            if lipschitz_mode_l:
                lip_kwargs = dict(points=pos, root_half=float(cfg.root_half),
                                  lipschitz_weight=float(cfg.lipschitz_loss_weight),
                                  lipschitz_eikonal_weight=float(cfg.lipschitz_eikonal_weight),
                                  lipschitz_cap=float(cfg.lipschitz_cap),
                                  normal_unit_weight=float(cfg.normal_unit_weight))
            hist = mlp.fit(X, Y, weights=w.reshape(-1, 1), epochs=int(cfg.student_epochs),
                           lr=float(cfg.student_lr), l2=1e-5,
                           normal_targets=ntargets, normal_weights=nweights,
                           normal_loss_weight=float(cfg.normal_loss_weight),
                           rng=np.random.default_rng(int(cfg.seed) + 700 + l), **lip_kwargs)
        else:
            hist = mlp.fit(X, Y, weights=w.reshape(-1, 1), epochs=int(cfg.student_epochs),
                           lr=float(cfg.student_lr), l2=1e-5,
                           rng=np.random.default_rng(int(cfg.seed) + 700 + l))
        vm = _eval_student(mlp, val_ds, cfg)
        tm = _eval_student(mlp, train_ds, cfg)
        m = {"lod": l, "depth_cutoff": depth, "near_scale": scale,
             "train_loss_initial": float(hist[0]) if hist else 0.0,
             "train_loss_final": float(hist[-1]) if hist else 0.0,
             "train": _safe_json_metadata(tm), "validation": _safe_json_metadata(vm)}
        metrics.append(m)
        histories.append([float(x) for x in hist])
        heads.append(mlp)
    ens = LodMimicStudentEnsemble(heads, cfg.root_half, lod_depths, metrics)

    # Adjacent-LOD interpolation-aware coupled fine-tuning: every per-LOD student
    # keeps its own SDF/normal/Lipschitz objective, and every adjacent pair is also
    # evaluated at fractional alpha samples against the original SDF.
    interp_student_metrics: Dict[str, Any] = {}
    interp_history: List[float] = []
    interp_alpha_values = _interp_alpha_grid(int(getattr(cfg, "interp_alphas", 5)))
    if interp_mode_l:
        interp_before = _student_interp_metrics(ens, val_ds, cfg,
                                                eval_alphas=max(3, int(getattr(cfg, "interp_eval_alphas", 9))))
        interp_weight = float(getattr(cfg, "interp_weight", 0.0))
        interp_epochs = max(0, int(getattr(cfg, "interp_epochs", 0)))
        if interp_weight > 0.0 and interp_epochs > 0 and len(heads) > 1:
            interp_history = fit_coupled_interp_heads(
                heads, X, Y, head_weights, pos, float(cfg.root_half),
                normal_targets=ntargets, normal_weights=nweights,
                normal_loss_weight=float(cfg.normal_loss_weight) if normal_mode else 0.0,
                normal_unit_weight=float(getattr(cfg, "normal_unit_weight", 0.0)),
                lipschitz_weight=float(getattr(cfg, "lipschitz_loss_weight", 0.0)),
                lipschitz_eikonal_weight=float(getattr(cfg, "lipschitz_eikonal_weight", 0.0)),
                lipschitz_cap=float(getattr(cfg, "lipschitz_cap", 1.0)),
                interp_weight=interp_weight, interp_alphas=interp_alpha_values,
                epochs=interp_epochs, lr=float(getattr(cfg, "interp_lr", cfg.student_lr)), l2=1e-5)
            for l, mlp in enumerate(heads):
                vm = _eval_student(mlp, val_ds, cfg)
                tm = _eval_student(mlp, train_ds, cfg)
                metrics[l]["pre_interp_validation"] = metrics[l]["validation"]
                metrics[l]["validation"] = _safe_json_metadata(vm)
                metrics[l]["train"] = _safe_json_metadata(tm)
                metrics[l]["interp_finetune_loss_initial"] = float(interp_history[0]) if interp_history else 0.0
                metrics[l]["interp_finetune_loss_final"] = float(interp_history[-1]) if interp_history else 0.0
            ens.metrics = metrics
        interp_after = _student_interp_metrics(ens, val_ds, cfg,
                                               eval_alphas=max(3, int(getattr(cfg, "interp_eval_alphas", 9))))
        interp_student_metrics = {
            "before": interp_before, "after": interp_after,
            "surface_rms_improvement": float(interp_before.get("mean_surface_rms", 0.0) - interp_after.get("mean_surface_rms", 0.0)),
            "sdf_rms_improvement": float(interp_before.get("mean_sdf_rms", 0.0) - interp_after.get("mean_sdf_rms", 0.0)),
        }
    info = {
        "backend": "numpy-cpu", "device": "cpu", "input_dim": 16,
        "hidden": int(cfg.student_hidden), "layers": 2, "epochs": int(cfg.student_epochs),
        "learning_rate": float(cfg.student_lr), "seed": int(cfg.seed),
        "student_samples": int(len(pos)), "training_time_sec": float(time.time() - t0),
        "lod_heads": len(heads), "lod_depths": list(lod_depths),
        "lod_metrics": metrics,
        "loss_history": histories,
        "normal_loss_weight": float(getattr(cfg, "normal_loss_weight", 0.0)),
        "output_dim": 4 if (float(getattr(cfg, "normal_loss_weight", 0.0)) > 0.0 or bool(getattr(cfg, "lipschitz_mode", False))) else 1,
        "lipschitz_mode": bool(getattr(cfg, "lipschitz_mode", False)),
        "lipschitz_loss_weight": float(getattr(cfg, "lipschitz_loss_weight", 0.0)),
        "lipschitz_eikonal_weight": float(getattr(cfg, "lipschitz_eikonal_weight", 0.0)),
        "lipschitz_cap": float(getattr(cfg, "lipschitz_cap", 1.0)),
        "normal_unit_weight": float(getattr(cfg, "normal_unit_weight", 0.0)),
        "interp_mode": bool(interp_mode_l),
        "interp_weight": float(getattr(cfg, "interp_weight", 0.0)),
        "interp_epochs": int(getattr(cfg, "interp_epochs", 0)),
        "interp_lr": float(getattr(cfg, "interp_lr", 0.0)),
        "interp_alphas": interp_alpha_values,
        "interp_history": [float(x) for x in interp_history],
        "interp_metrics": _safe_json_metadata(interp_student_metrics) if interp_mode_l else {},
        "loss_objective": ("weighted original-SDF MSE + auxiliary normal-vector MSE + analytic 1-Lipschitz/eikonal input-gradient penalty + adjacent-LOD linear interpolation blend MSE; LOD-specific near-surface/solid weighting"
                           if interp_mode_l else
                           ("weighted original-SDF MSE + auxiliary normal-vector MSE + analytic 1-Lipschitz/eikonal input-gradient penalty; LOD-specific near-surface/solid weighting"
                            if lipschitz_mode_l
                            else ("weighted original-SDF MSE + auxiliary normal-vector MSE; LOD-specific near-surface/solid weighting"
                                  if float(getattr(cfg, "normal_loss_weight", 0.0)) > 0.0
                                  else "weighted original-SDF MSE; LOD-specific near-surface/solid weighting"))),
    }
    return ens, info


def _poly_basis_grad(u: np.ndarray):
    """Quadratic local basis B (N,10) and gradient basis G (N,3,10) wrt u."""
    u = np.asarray(u, dtype=np.float64)
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    B = np.stack([np.ones_like(x), x, y, z, x * x, x * y, x * z,
                  y * y, y * z, z * z], axis=1)
    G = np.zeros((len(u), 3, 10), dtype=np.float64)
    G[:, 0, 1] = 1.0; G[:, 1, 2] = 1.0; G[:, 2, 3] = 1.0
    G[:, 0, 3 + 1] = 2.0 * x
    G[:, 0, 5] = y; G[:, 1, 5] = x
    G[:, 0, 6] = z; G[:, 2, 6] = x
    G[:, 1, 7] = 2.0 * y
    G[:, 1, 8] = z; G[:, 2, 8] = y
    G[:, 2, 9] = 2.0 * z
    return B, G


def _fit_lipschitz_windowed_poly(pts: np.ndarray, y: np.ndarray, w: np.ndarray,
                                 g_target: np.ndarray, g_valid: np.ndarray,
                                 ancestor_grad: np.ndarray,
                                 center: np.ndarray, half: float, delta: float,
                                 gradient_weight: float = 0.2, ridge: float = 0.005,
                                 lip_weight: float = 20.0, lip_cap: float = 1.0,
                                 lip_iters: int = 6,
                                 hinge_pts: Optional[np.ndarray] = None,
                                 hinge_ag: Optional[np.ndarray] = None,
                                 hinge_w: Optional[np.ndarray] = None,
                                 windowed: bool = True,
                                 extra_g2: Optional[np.ndarray] = None,
                                 extra_gt: Optional[np.ndarray] = None) -> np.ndarray:
    """Fit a compact-support, 1-Lipschitz-windowed quadratic residual.

    Value/reference-gradient rows use exact global samples.  Additional dense local
    hinge probes (``hinge_pts``) constrain the total field gradient over the whole
    leaf without requiring expensive reference-SDF queries.  The total gradient
    ``ancestor_grad + grad(windowed poly)`` is bounded by ``lip_cap`` with a convex
    damped-Newton penalty solver.
    """
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    h = max(float(half), 1e-8)
    center = np.asarray(center, dtype=np.float64)
    if n == 0 and (hinge_pts is None or len(hinge_pts) == 0):
        return np.zeros(10, dtype=np.float64)
    if n > 0:
        u = (pts - center) / h
        B0, _ = _poly_basis_grad(u)
        if windowed:
            win0, _ = residual_window_np(u, delta)
        else:
            win0 = np.ones(len(u), dtype=np.float64)
        Bv0 = B0 * win0[:, None]
        yv = np.asarray(y, dtype=np.float64) / h
        sw_full = np.maximum(np.asarray(w, dtype=np.float64).reshape(-1), 1e-6)
        # Do not force a residual polynomial to compensate its own attenuation in the
        # transition band; value/normal rows are weighted by W^2 so the inner core is fit
        # and the transition band tapers to the (accurate) ancestor field.
        sw = sw_full * np.clip(win0, 0.0, 1.0) ** 2
    else:
        Bv0 = np.zeros((0, 10)); yv = np.zeros((0,)); sw = np.zeros((0,)); sw_full = np.zeros((0,))
    # Build all points (global samples + local hinge probes) for the gradient operator.
    if hinge_pts is not None and len(hinge_pts) > 0:
        hp = np.asarray(hinge_pts, dtype=np.float64)
        u_all = np.concatenate([(pts - center) / h if n > 0 else np.zeros((0, 3)), (hp - center) / h], axis=0)
        ag_all = np.concatenate([np.asarray(ancestor_grad, dtype=np.float64), np.asarray(hinge_ag, dtype=np.float64)], axis=0)
        hw = np.ones(len(hp), dtype=np.float64) if hinge_w is None else np.asarray(hinge_w, dtype=np.float64).reshape(-1)
        pen_w = np.concatenate([sw_full, np.maximum(hw, 1e-6)])
    else:
        u_all = (pts - center) / h if n > 0 else np.zeros((0, 3))
        ag_all = np.asarray(ancestor_grad, dtype=np.float64).reshape(-1, 3) if n > 0 else np.zeros((0, 3))
        pen_w = sw_full.copy()
    B_all, Gp_all = _poly_basis_grad(u_all)
    if windowed:
        win_all, dW_all = residual_window_np(u_all, delta)
        Gmat_all = Gp_all * win_all[:, None, None] + B_all[:, None, :] * dW_all[:, :, None]
    else:
        Gmat_all = Gp_all.copy()
    Gmat = Gmat_all[:n]
    # Optional per-point extra linear value rows (used by the interpolation-aware refit):
    # each point accumulates G2 = sum_g w_g a_g^2 and GT = sum_g w_g a_g * target_g over
    # adjacent-LOD endpoint/interpolation constraints whose residual coefficient is a_g.
    if n > 0 and extra_g2 is not None and extra_gt is not None:
        g2 = np.asarray(extra_g2, dtype=np.float64).reshape(-1)
        gt_extra = np.asarray(extra_gt, dtype=np.float64).reshape(-1)
        eff_w = sw * (1.0 + g2)
        eff_rhs = sw * (yv + gt_extra / h)
        A0 = Bv0.T @ (Bv0 * eff_w[:, None])
        rhs0 = Bv0.T @ eff_rhs
    else:
        A0 = Bv0.T @ (Bv0 * sw[:, None]) if n > 0 else np.zeros((10, 10))
        rhs0 = Bv0.T @ (sw * yv) if n > 0 else np.zeros(10)
    gv = np.asarray(g_valid, dtype=bool).reshape(-1)
    if float(gradient_weight) > 0.0 and n > 0 and np.any(gv):
        Gv = Gmat[gv].reshape(-1, 10)
        gt = np.asarray(g_target, dtype=np.float64)[gv]
        valid = np.linalg.norm(gt.reshape(-1, 3), axis=1) > 1e-6
        if np.any(valid):
            Gv = Gv.reshape(-1, 3, 10)[valid].reshape(-1, 10)
            gflat = gt[valid].reshape(-1)
            wg = np.repeat(float(gradient_weight) * sw[gv][valid], 3)
            A0 = A0 + Gv.T @ (Gv * wg[:, None])
            rhs0 = rhs0 + Gv.T @ (wg * gflat)
    A0 = A0 + max(float(ridge), 1e-9) * max(1.0, float(np.sum(sw)) if n > 0 else 1.0) * np.eye(10)
    try:
        c = np.linalg.solve(A0, rhs0)
    except Exception:
        c = np.linalg.lstsq(A0, rhs0, rcond=None)[0]
    if not np.all(np.isfinite(c)):
        c = np.zeros(10, dtype=np.float64)
    if float(lip_weight) > 0.0 and lip_cap > 0.0 and len(u_all) > 0:
        cap = float(lip_cap)
        lam = float(lip_weight)
        def obj_val(cc):
            gn = np.sqrt(np.sum((ag_all + np.einsum('ndk,k->nd', Gmat_all, cc)) ** 2, axis=1) + 1e-12)
            viol = np.maximum(gn - cap, 0.0)
            return float(0.5 * cc.dot(A0 @ cc) - rhs0.dot(cc) + lam * np.sum(pen_w * viol * viol))
        for outer in range(max(1, int(lip_iters))):
            improved_any = False
            for inner in range(18):
                gres = np.einsum('ndk,k->nd', Gmat_all, c)
                total = ag_all + gres
                norms = np.sqrt(np.sum(total * total, axis=1) + 1e-12)
                active = norms > cap + 1e-6
                if not np.any(active):
                    break
                unit = total[active] / norms[active, None]
                Gv = Gmat_all[active]
                e = norms[active] - cap
                wact = pen_w[active]
                J = np.einsum('nd,ndk->nk', unit, Gv)
                grad = A0 @ c - rhs0 + 2.0 * lam * np.sum(J * (wact * e)[:, None], axis=0)
                H = A0 + 2.0 * lam * (J * wact[:, None]).T @ J
                coef = 2.0 * lam * wact * np.maximum(e, 0.0) / np.maximum(norms[active], 1e-8)
                G_flat = Gv
                eye = np.eye(3)[None, :, :]
                proj = eye - unit[:, :, None] * unit[:, None, :]
                Pg = np.einsum('aij,ajk->aik', proj, G_flat)
                Hc = np.einsum('a,aik,ail->kl', coef, Pg, G_flat, optimize=True)
                H = H + Hc
                try:
                    dc = np.linalg.solve(H, -grad)
                except Exception:
                    dc = np.linalg.lstsq(H, -grad, rcond=None)[0]
                if not np.all(np.isfinite(dc)):
                    break
                f0 = obj_val(c)
                slope = float(grad.dot(dc))
                if slope >= -1e-14:
                    break
                step = 1.0
                accepted = False
                for _ls in range(24):
                    cn = c + step * dc
                    if np.all(np.isfinite(cn)) and obj_val(cn) <= f0 + 1e-4 * step * slope:
                        c = cn
                        accepted = True
                        improved_any = True
                        break
                    step *= 0.5
                if not accepted:
                    break
            gres = np.einsum('ndk,k->nd', Gmat_all, c)
            max_viol = float(np.max(np.sqrt(np.sum((ag_all + gres) ** 2, axis=1) + 1e-12)) - cap)
            if max_viol <= 2e-3 or not improved_any:
                break
            lam *= 4.0
    return np.asarray([float(np.float16(v)) for v in c], dtype=np.float64)


def _eval_windowed_poly(coeffs: np.ndarray, pts: np.ndarray, center: np.ndarray,
                        half: float, delta: float):
    h = max(float(half), 1e-8)
    u = (np.asarray(pts, dtype=np.float64) - np.asarray(center, dtype=np.float64)) / h
    B, Gp = _poly_basis_grad(u)
    win, dW = residual_window_np(u, delta)
    pv = B @ np.asarray(coeffs, dtype=np.float64)
    val = h * win * pv
    grad = (np.einsum('ndk,k->nd', Gp, coeffs) * win[:, None]) + pv[:, None] * dW
    return val, grad


def _fit_normal_aware_leaf_poly(pts: np.ndarray, y: np.ndarray, w: np.ndarray,
                                g_target: np.ndarray, g_weight: float,
                                center: np.ndarray, half: float,
                                ridge: float = 0.005, terms: int = 2,
                                root_grad: Optional[np.ndarray] = None,
                                lipschitz_weight: float = 0.0,
                                lipschitz_cap: float = 1.0,
                                lipschitz_iters: int = 4) -> np.ndarray:
    """Weighted value + gradient least-squares fit of one local quadratic residual.

    Values are fitted in local coordinates (``y / half``) while the gradient target
    is expressed in world units; both the analytical gradient of the quadratic
    basis and the reference surface normals are used to minimize normal-vector
    error alongside the SDF error.  When ``lipschitz_weight > 0`` and
    ``root_grad`` is supplied, an iterative Gauss-Newton hinge penalty enforces
    ``||root_grad + grad residual|| <= lipschitz_cap`` (the 1-Lipschitz / SDF
    correctness condition) on the sampled domain.
    """
    pts = np.asarray(pts, dtype=np.float64)
    u = (pts - center) / max(float(half), 1e-8)
    x, yy, z = u[:, 0], u[:, 1], u[:, 2]
    B = np.stack([np.ones_like(x), x, yy, z, x * x, x * yy, x * z,
                  yy * yy, yy * z, z * z], axis=1)
    yv = np.asarray(y, dtype=np.float64) / max(float(half), 1e-8)
    cols = 10 if terms >= 2 else (4 if terms >= 1 else 1)
    Bv = B[:, :cols]
    sw = np.maximum(np.asarray(w, dtype=np.float64), 1e-6)
    A = Bv.T @ (Bv * sw[:, None])
    rhs = Bv.T @ (sw * yv)
    G = np.zeros((len(pts), 3, cols))
    if cols >= 4:
        G[:, 0, 1] = 1.0
        G[:, 1, 2] = 1.0
        G[:, 2, 3] = 1.0
        if cols >= 10:
            G[:, 0, 4] = 2.0 * x; G[:, 0, 5] = yy; G[:, 0, 6] = z
            G[:, 1, 5] = x; G[:, 1, 7] = 2.0 * yy; G[:, 1, 8] = z
            G[:, 2, 6] = x; G[:, 2, 8] = yy; G[:, 2, 9] = 2.0 * z
    if g_weight > 0.0 and g_target is not None:
        gt = np.asarray(g_target, dtype=np.float64)
        valid = np.linalg.norm(gt, axis=1) > 1e-6
        if np.any(valid):
            Gv = G[valid].reshape(-1, cols)
            gflat = gt[valid].reshape(-1)
            wg = np.repeat(np.full(np.count_nonzero(valid), float(g_weight), dtype=np.float64), 3)
            A += Gv.T @ (Gv * wg[:, None])
            rhs += Gv.T @ (wg * gflat)
    A += float(ridge) * max(1.0, float(np.sum(sw))) * np.eye(cols)
    try:
        c0 = np.linalg.solve(A, rhs)
    except Exception:
        c0 = np.linalg.lstsq(A, rhs, rcond=None)[0]
    c = np.zeros(10, dtype=np.float64)
    c[:cols] = c0
    if float(lipschitz_weight) > 0.0 and root_grad is not None and cols >= 4 and len(pts):
        rg = np.asarray(root_grad, dtype=np.float64)
        if rg.shape == (len(pts), 3):
            for _ in range(max(1, int(lipschitz_iters))):
                g_res = np.einsum('ndc,c->nd', G, c[:cols])
                total = rg + g_res
                norms = np.sqrt(np.sum(total * total, axis=1) + 1e-12)
                active = norms > float(lipschitz_cap) + 1e-6
                if not np.any(active):
                    break
                unit = total[active] / norms[active, None]
                J = np.einsum('nd,ndc->nc', unit, G[active])
                h = norms[active] - float(lipschitz_cap)
                wl = sw[active] * float(lipschitz_weight)
                Aeff = A + (J * wl[:, None]).T @ J
                rhseff = rhs + J.T @ (wl * (J @ c[:cols] - h))
                try:
                    cn = np.linalg.solve(Aeff, rhseff)
                except Exception:
                    cn = np.linalg.lstsq(Aeff, rhseff, rcond=None)[0]
                if not np.all(np.isfinite(cn)):
                    break
                c[:cols] = cn
    return np.asarray([float(np.float16(v)) for v in c], dtype=np.float64)


def _scale_tree_value(node, scale: float, stats: Optional[Dict[str, int]] = None) -> None:
    """In-place positive scaling f -> scale*f of an expression tree (preserves zero set)."""
    if scale == 1.0 or node is None:
        return
    if isinstance(node, PrimitiveNode):
        node.amp = float(node.amp) * float(scale)
        node.bias = float(node.bias) * float(scale)
    elif isinstance(node, PolyNode):
        node.coeffs = np.asarray(node.coeffs, dtype=np.float64) * float(scale)
    elif isinstance(node, OperatorNode):
        if node.op in (OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT, OP_SMOOTH_SUBTRACT):
            node.k = float(node.k) * float(scale)
        _scale_tree_value(node.left, scale, stats)
        _scale_tree_value(node.right, scale, stats)
    elif hasattr(node, "amp") and hasattr(node, "bias"):
        node.amp = float(node.amp) * float(scale)
        node.bias = float(node.bias) * float(scale)


def _tree_gradient_stats(tree: ExprTree, dicts, points: np.ndarray, root_half: float,
                         center=None, tree_half=None, h: float = 1e-3) -> Dict[str, float]:
    pts = np.asarray(points, dtype=np.float64)
    c = np.zeros(3) if center is None else np.asarray(center, dtype=np.float64)
    hf = float(root_half if tree_half is None else tree_half)
    g = np.zeros_like(pts)
    for ax in range(3):
        d = np.zeros(3); d[ax] = h
        g[:, ax] = (tree.eval(pts + d, dicts, c, hf, 2) - tree.eval(pts - d, dicts, c, hf, 2)) / (2.0 * h)
    gn = np.linalg.norm(g, axis=1)
    return {
        "samples": int(len(pts)),
        "grad_norm_max": float(np.max(gn)) if len(gn) else 0.0,
        "grad_norm_p99": float(np.percentile(gn, 99)) if len(gn) else 0.0,
        "grad_norm_mean": float(np.mean(gn)) if len(gn) else 0.0,
        "grad_mean_abs_dev": float(np.mean(np.abs(gn - 1.0))) if len(gn) else 0.0,
        "lipschitz_violation_frac": float(np.mean(gn > 1.05)) if len(gn) else 0.0,
    }


MIXED_SHAPE_ROOT_TYPES = (1, 1, 1, 0, 0, 3, 3, 3, 2, 2, 4, 4, 5, 6, 6, 7, 8)
MIXED_SHAPE_ROOT_OPS = (OP_SMOOTH_UNION,) * 16 + (OP_SMOOTH_SUBTRACT,)


def _rotate_quat_axis(q: np.ndarray, angle: float, axis: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
    half = 0.5 * float(angle)
    s = math.sin(half)
    dq = np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(half)], dtype=np.float64)
    x1, y1, z1, w1 = q
    x2, y2, z2, w2 = dq
    qq = np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64)
    return _quat_normalize(qq)


def _mixed_shape_tree(prims: Sequence[PrimitiveNode], k: float) -> ExprTree:
    root = prims[0].copy()
    for p, op in zip(prims[1:], MIXED_SHAPE_ROOT_OPS[1:]):
        root = OperatorNode(op, root, p.copy(), float(k))
    return ExprTree(root)


def fit_mixed_shape_root(dataset: dict, bvh: Optional[TriangleBVH], cfg: LodMimicConfig,
                         rng: Optional[np.random.Generator] = None) -> Tuple[ExprTree, Dict[str, Any]]:
    """Fit a mixed-shape analytical LOD-0 root using all nine basic SDF primitive types.

    The root is a smooth union of 16 closed primitives (ellipsoids, spheres, boxes, rounded
    boxes, capsules, cylinders, cones and a torus) followed by a smooth plane subtraction.
    Every primitive carries a full 3-D non-uniform scale and quaternion rotation; the
    deterministic hill-climb jointly optimizes primitive centers, orientations, scales,
    shape dimensions, amplitudes, biases and the shared smooth-union radius against balanced
    original-SDF samples plus dense exact surface samples.  Classic approximate ellipsoid
    distance is used during fitting (it best matches the field away from the surface); the
    later ``apply_conservative_root_lipschitz`` projection switches ellipsoids to the
    conservative 1-Lipschitz formula and flags their fold bit while preserving their zero
    surface.  All other basic primitive SDFs are 1-Lipschitz in local space and are scaled
    by ``min(scale)``, so the projected mixed root is globally 1-Lipschitz.
    """
    t0 = time.time()
    rng = rng if rng is not None else np.random.default_rng(int(cfg.seed))
    types = list(MIXED_SHAPE_ROOT_TYPES)
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    w = np.asarray(dataset.get("weight", np.ones(len(ref))), dtype=np.float64)
    prox = np.asarray(dataset.get("proximity", np.abs(ref)), dtype=np.float64)
    base = np.vstack([pos[prox < 0.06], pos[ref < 0][::3]])
    if len(base) < max(8, len(types) * 2):
        base = pos
    closed = [i for i, t in enumerate(types) if t != 8]
    labels, _ = _kmeans(base, len(closed), np.random.default_rng(int(cfg.seed) + 42), iterations=15)
    prims: List[Optional[PrimitiveNode]] = [None] * len(types)
    for ci, idx in enumerate(closed):
        pts = base[labels == ci] if np.any(labels == ci) else base
        prims[idx] = _cluster_to_primitive(pts, int(types[idx]), seed=int(idx))
    for idx, typ in enumerate(types):
        if typ == 8:
            shape = np.zeros(8)
            shape[0] = -0.47 * float(cfg.root_half) / 0.62
            prims[idx] = PrimitiveNode(8, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]),
                                       np.ones(3), shape, 1.0, 0.0, 0, np.zeros(4))
    prim_list: List[PrimitiveNode] = [p for p in prims if p is not None]

    n_surf = max(0, int(getattr(cfg, "mixed_root_surface_samples", 1000)))
    parts_p = [pos]
    parts_r = [ref]
    parts_w = [w]
    if bvh is not None and n_surf > 0:
        sp, _sn, _sid = bvh.sample_surface(n_surf, np.random.default_rng(int(cfg.seed) + 555))
        if len(sp) > 0:
            parts_p.append(np.asarray(sp, dtype=np.float64))
            parts_r.append(np.zeros(len(sp), dtype=np.float64))
            parts_w.append(np.full(len(sp), 1.5, dtype=np.float64))
    cpos = np.vstack(parts_p)
    cref = np.concatenate(parts_r)
    cw = np.concatenate(parts_w)
    cw = cw / max(float(np.mean(cw)), 1e-9)
    near_w = 1.0 + 2.5 * np.exp(-(np.abs(cref) / max(0.06, 0.08 * float(cfg.root_half) / 0.62)) ** 2)
    loss_max_w = 0.05

    def evaluate_loss(plist: Sequence[PrimitiveNode], kk: float) -> Tuple[float, ExprTree]:
        tr = _mixed_shape_tree(plist, kk)
        pred = tr.eval(cpos, [], np.zeros(3), float(cfg.root_half), 2)
        if not np.all(np.isfinite(pred)):
            return 1e18, tr
        e = pred - cref
        wt = cw * near_w
        score = float(np.sum(wt * e * e) / max(np.sum(wt), 1e-9)) + loss_max_w * float(np.max(np.abs(e)) ** 2)
        return score, tr

    k = 0.04
    best, tree = evaluate_loss(prim_list, k)
    iters = max(0, int(getattr(cfg, "root_opt_iters", 12000)))
    nsh = [1, 3, 3, 4, 2, 2, 3, 2, 1]
    for it in range(iters):
        cool = max(0.12, 1.0 - it / max(1, iters))
        if rng.random() < 0.025:
            kk = float(np.clip(k + rng.normal(0, 0.02 * cool), 0.004, 0.15))
            l, _tr = evaluate_loss(prim_list, kk)
            if l < best:
                best = l
                k = kk
            continue
        idx = int(rng.integers(0, len(prim_list)))
        p = prim_list[idx].copy()
        u = rng.random()
        if u < 0.25:
            p.center = p.center + rng.normal(0, 0.030 * cool, 3)
        elif u < 0.45:
            ns = nsh[int(p.type)]
            if int(p.type) == 8:
                p.shape[0] += float(rng.normal(0, 0.025 * cool))
            else:
                p.shape[:ns] = np.maximum(np.abs(p.shape[:ns]) * np.exp(rng.normal(0, 0.13 * cool, ns)), 0.008)
                if int(p.type) == 3:
                    p.shape[3] = min(max(p.shape[3], 0.0), 0.9 * float(np.min(p.shape[:3])))
        elif u < 0.63:
            p.scale = np.clip(p.scale * np.exp(rng.normal(0, 0.12 * cool, 3)), 0.25, 3.5)
        elif u < 0.82:
            p.quat = _rotate_quat_axis(p.quat, float(rng.normal(0, 0.18 * cool)), rng.normal(0, 1, 3))
        elif u < 0.92:
            p.amp = float(np.clip(p.amp * math.exp(float(rng.normal(0, 0.08 * cool))), 0.3, 1.0))
        else:
            p.bias = float(p.bias + rng.normal(0, 0.008 * cool))
        cand = list(prim_list)
        cand[idx] = p
        l, tr = evaluate_loss(cand, k)
        if l < best:
            best = l
            prim_list = cand
            tree = tr
    tree = quantize_tree_params(tree, int(cfg.quant_bits), getattr(cfg, "effective_quant_bits", None))
    counts: Dict[str, int] = {}
    for p in prim_list:
        name = PRIM_NAMES[int(p.type)]
        counts[name] = counts.get(name, 0) + 1
    nonuniform_scale = int(sum(1 for p in prim_list
                              if float(np.max(np.abs(np.asarray(p.scale, dtype=np.float64) - 1.0))) > 0.02))
    rotated = int(sum(1 for p in prim_list if abs(abs(float(p.quat[3])) - 1.0) > 0.02))
    info = {
        "method": "mixed_shape_deterministic_hill_climb",
        "primitive_count": int(len(prim_list)),
        "primitive_types": [PRIM_NAMES[int(p.type)] for p in prim_list],
        "primitive_type_counts": counts,
        "all_basic_types_used": bool(set(int(p.type) for p in prim_list) == set(range(9))),
        "uses_scale": True,
        "uses_rotation": True,
        "nonuniform_scale_primitives": nonuniform_scale,
        "rotated_primitives": rotated,
        "k": float(k),
        "loss": float(best),
        "opt_iters": int(iters),
        "surface_samples": int(n_surf),
        "context_samples": int(len(cpos)),
        "fit_time_sec": float(time.time() - t0),
    }
    return tree, info


def fit_skeleton_root(dataset: dict, bvh: Optional[TriangleBVH], cfg: LodMimicConfig,
                      rng: Optional[np.random.Generator] = None
                      ) -> Tuple[ExprTree, Dict[str, Any], Dict[str, Any]]:
    """Fit the rabbit-skeleton-anchored mixed-shape LOD-0 analytical root.

    The initial 25-primitive root is built from the detailed rabbit skeleton in
    ``skeleton.py``: every shape is placed on/around a named bone or joint (19-vertebra
    vertebral column, five rib pairs, skull/jaw/snout, two 3-joint ears, forelimbs,
    hindlimbs, tail and a ground plane) and carries a bone-aligned quaternion rotation.
    The deterministic hill climb keeps each primitive anchored around its skeleton bone
    (bounded center offset plus a soft anchor prior) while jointly optimizing shape
    dimensions, non-uniform scale, quaternion rotation, amplitude, bias and the shared
    smooth-union radius against the original-SDF training samples plus dense exact
    surface samples.  The returned skeleton dictionary is serialized as JSON and as a
    compact overlay for render/video visualization.
    """
    from .skeleton import build_rabbit_skeleton
    t0 = time.time()
    rng = rng if rng is not None else np.random.default_rng(int(cfg.seed))
    skeleton = build_rabbit_skeleton()
    plan = skeleton["shape_plan"]
    prim_list: List[PrimitiveNode] = []
    anchors: List[np.ndarray] = []
    ops: List[int] = []
    for s in plan:
        center = np.asarray(s["center"], dtype=np.float64).copy()
        shape = np.asarray(s["shape"], dtype=np.float64).copy()
        scale = np.asarray(s["scale"], dtype=np.float64).copy()
        if int(s["type"]) == 8:
            # Keep the ground plane tied to the normalized floor of the rabbit domain.
            center = np.zeros(3, dtype=np.float64)
            shape = np.asarray(shape, dtype=np.float64).copy()
            shape[0] = -0.47 * float(cfg.root_half) / 0.62
            scale = np.ones(3, dtype=np.float64)
        prim_list.append(PrimitiveNode(
            int(s["type"]), center, _quat_normalize(s["quat"]), scale, shape,
            float(s["amp"]), float(s["bias"]), 0, np.zeros(4)))
        anchors.append(center.copy())
        ops.append(int(s["op"]))
    plane_indices = {i for i, p in enumerate(prim_list) if int(p.type) == 8}
    opt_indices = [i for i in range(len(prim_list)) if i not in plane_indices]

    def build_tree(plist: Sequence[PrimitiveNode], kk: float) -> ExprTree:
        root = plist[0].copy()
        for p, op in zip(plist[1:], ops[1:]):
            root = OperatorNode(op, root, p.copy(), float(kk))
        return ExprTree(root)

    pos = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    w = np.asarray(dataset.get("weight", np.ones(len(ref))), dtype=np.float64)
    prox = np.asarray(dataset.get("proximity", np.abs(ref)), dtype=np.float64)
    base = np.vstack([pos[prox < 0.06], pos[ref < 0][::3]])
    if len(base) < max(8, len(prim_list) * 2):
        base = pos

    n_surf = max(0, int(getattr(cfg, "skeleton_root_surface_samples", 1000)))
    parts_p = [pos]
    parts_r = [ref]
    parts_w = [w]
    if bvh is not None and n_surf > 0:
        sp, _sn, _sid = bvh.sample_surface(n_surf, np.random.default_rng(int(cfg.seed) + 777))
        if len(sp) > 0:
            parts_p.append(np.asarray(sp, dtype=np.float64))
            parts_r.append(np.zeros(len(sp), dtype=np.float64))
            parts_w.append(np.full(len(sp), 1.5, dtype=np.float64))
    cpos = np.vstack(parts_p)
    cref = np.concatenate(parts_r)
    cw = np.concatenate(parts_w)
    cw = cw / max(float(np.mean(cw)), 1e-9)
    near_w = 1.0 + 2.5 * np.exp(-(np.abs(cref) / max(0.06, 0.08 * float(cfg.root_half) / 0.62)) ** 2)
    loss_max_w = 0.05
    anchor_w = max(0.0, float(getattr(cfg, "skeleton_anchor_weight", 0.015)))
    max_off = max(0.02, float(getattr(cfg, "skeleton_max_anchor_offset", 0.12)))

    def evaluate_loss(plist: Sequence[PrimitiveNode], kk: float) -> Tuple[float, ExprTree]:
        tr = build_tree(plist, kk)
        pred = tr.eval(cpos, [], np.zeros(3), float(cfg.root_half), 2)
        if not np.all(np.isfinite(pred)):
            return 1e18, tr
        e = pred - cref
        wt = cw * near_w
        data_loss = (float(np.sum(wt * e * e) / max(np.sum(wt), 1e-9))
                     + loss_max_w * float(np.max(np.abs(e)) ** 2))
        if anchor_w > 0.0:
            devs = [float(np.sum((plist[i].center - anchors[i]) ** 2)) for i in opt_indices]
            data_loss += anchor_w * (sum(devs) / max(1, len(devs)))
        return data_loss, tr

    k = 0.04
    best, tree = evaluate_loss(prim_list, k)
    initial_loss = float(best)
    iters = max(0, int(getattr(cfg, "root_opt_iters", 12000)))
    nsh = [1, 3, 3, 4, 2, 2, 3, 2, 1]
    for it in range(iters):
        cool = max(0.12, 1.0 - it / max(1, iters))
        if rng.random() < 0.025:
            kk = float(np.clip(k + rng.normal(0, 0.02 * cool), 0.004, 0.15))
            l, _tr = evaluate_loss(prim_list, kk)
            if l < best:
                best = l
                k = kk
            continue
        idx = opt_indices[int(rng.integers(0, len(opt_indices)))]
        p = prim_list[idx].copy()
        u = rng.random()
        if u < 0.25:
            p.center = p.center + rng.normal(0, 0.030 * cool, 3)
            off = p.center - anchors[idx]
            d = float(np.linalg.norm(off))
            if d > max_off:
                p.center = anchors[idx] + off * (max_off / d)
        elif u < 0.45:
            ns = nsh[int(p.type)]
            p.shape[:ns] = np.maximum(np.abs(p.shape[:ns]) * np.exp(rng.normal(0, 0.13 * cool, ns)), 0.008)
            if int(p.type) == 3:
                p.shape[3] = min(max(p.shape[3], 0.0), 0.9 * float(np.min(p.shape[:3])))
        elif u < 0.63:
            p.scale = np.clip(p.scale * np.exp(rng.normal(0, 0.12 * cool, 3)), 0.25, 3.5)
        elif u < 0.82:
            p.quat = _rotate_quat_axis(p.quat, float(rng.normal(0, 0.18 * cool)), rng.normal(0, 1, 3))
        elif u < 0.92:
            p.amp = float(np.clip(p.amp * math.exp(float(rng.normal(0, 0.08 * cool))), 0.3, 1.0))
        else:
            p.bias = float(p.bias + rng.normal(0, 0.008 * cool))
        cand = list(prim_list)
        cand[idx] = p
        l, tr = evaluate_loss(cand, k)
        if l < best:
            best = l
            prim_list = cand
            tree = tr
    tree = quantize_tree_params(tree, int(cfg.quant_bits), getattr(cfg, "effective_quant_bits", None))
    counts: Dict[str, int] = {}
    for p in prim_list:
        name = PRIM_NAMES[int(p.type)]
        counts[name] = counts.get(name, 0) + 1
    nonuniform_scale = int(sum(1 for p in prim_list
                              if float(np.max(np.abs(np.asarray(p.scale, dtype=np.float64) - 1.0))) > 0.02))
    rotated = int(sum(1 for p in prim_list if abs(abs(float(p.quat[3])) - 1.0) > 0.02))
    anchor_devs = [float(np.linalg.norm(prim_list[i].center - anchors[i])) for i in range(len(prim_list))]
    sk_summary = skeleton.get("summary", {})
    info = {
        "method": "skeleton_anchored_mixed_shape_deterministic_hill_climb",
        "skeleton_name": str(skeleton.get("name", "rabbit_detailed_skeleton_v1")),
        "skeleton_joint_count": int(sk_summary.get("joint_count", len(skeleton.get("joints", [])))),
        "skeleton_bone_count": int(sk_summary.get("bone_count", len(skeleton.get("bones", [])))),
        "vertebra_count": int(sk_summary.get("vertebra_count", 0)),
        "rib_pair_count": int(sk_summary.get("rib_pair_count", 0)),
        "ear_bones": int(sk_summary.get("ear_bones", 0)),
        "forelimb_bones": int(sk_summary.get("forelimb_bones", 0)),
        "hindlimb_bones": int(sk_summary.get("hindlimb_bones", 0)),
        "animation_rule_count": int(sk_summary.get("animation_rule_count", len(skeleton.get("animation_rules", [])))),
        "head_rotation_deg": sk_summary.get("head_rotation_deg", skeleton.get("pose", {}).get("head", {})),
        "forelimb_rotations_deg": sk_summary.get("forelimb_rotations_deg", skeleton.get("pose", {}).get("forelimbs", {})),
        "hindlimb_rotations_deg": sk_summary.get("hindlimb_rotations_deg", skeleton.get("pose", {}).get("hindlimbs", {})),
        "primitive_count": int(len(prim_list)),
        "primitive_types": [PRIM_NAMES[int(p.type)] for p in prim_list],
        "primitive_type_counts": counts,
        "primitive_names": [str(s["name"]) for s in plan],
        "primitive_groups": [str(s["group"]) for s in plan],
        "primitive_anchors": [str(s["anchor"]) for s in plan],
        "all_basic_types_used": bool(set(int(p.type) for p in prim_list) == set(range(9))),
        "uses_scale": True,
        "uses_rotation": True,
        "nonuniform_scale_primitives": nonuniform_scale,
        "rotated_primitives": rotated,
        "skeleton_anchored_primitives": int(sum(1 for d in anchor_devs if d <= max_off + 1e-5)),
        "mean_anchor_deviation": float(np.mean(anchor_devs)) if anchor_devs else 0.0,
        "max_anchor_deviation": float(np.max(anchor_devs)) if anchor_devs else 0.0,
        "max_anchor_offset": float(max_off),
        "anchor_weight": float(anchor_w),
        "k": float(k),
        "initial_loss": initial_loss,
        "loss": float(best),
        "opt_iters": int(iters),
        "surface_samples": int(n_surf),
        "context_samples": int(len(cpos)),
        "fit_time_sec": float(time.time() - t0),
    }
    return tree, info, skeleton


def apply_conservative_root_lipschitz(model: SDFModel,
                                      probe_points: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Make the absolute root expression strictly 1-Lipschitz while preserving its zero set.

    Standard ellipsoid primitives use the classic approximate distance whose gradient has
    singular spikes near the centre for anisotropic ellipsoids.  Marking them with
    ``FOLD_LIPSCHITZ_ELLIPSOID`` switches to (||q/r|| - 1) * min(r), which is globally
    1-Lipschitz and has the exact same surface.  Primitive amplitudes are capped to 1;
    CSG union/intersection/subtraction and polynomial smooth-min/max operators are
    1-Lipschitz compositions of 1-Lipschitz operands, so the root becomes a safe SDF base.
    In the mixed-shape root the other basic primitives are exact 1-Lipschitz local SDFs scaled
    by ``min(scale)``; all amplitudes are capped at 1, so the whole root is 1-Lipschitz.
    """
    root = model.nodes[0] if model.nodes else None
    if root is None or root.tree is None or root.kind != 0:
        return {"applied": False, "reason": "root is not an absolute expression"}
    stats = {"ellipsoids": 0, "flagged": 0, "amp_scaled": 0, "other_primitives": 0,
             "max_amp_before": 0.0, "max_amp_after": 0.0, "primitive_counts": {}}
    def visit(n):
        if isinstance(n, PrimitiveNode):
            pname = PRIM_NAMES[int(n.type)] if 0 <= int(n.type) < len(PRIM_NAMES) else str(int(n.type))
            stats["primitive_counts"][pname] = stats["primitive_counts"].get(pname, 0) + 1
            a = abs(float(n.amp))
            stats["max_amp_before"] = max(stats["max_amp_before"], a)
            if a > 1.0:
                n.amp = float(np.sign(n.amp) if n.amp != 0 else 1.0)
                stats["amp_scaled"] += 1
            stats["max_amp_after"] = max(stats["max_amp_after"], abs(float(n.amp)))
            if int(n.type) == 1:
                stats["ellipsoids"] += 1
                if (int(n.fold_flags) & FOLD_LIPSCHITZ_ELLIPSOID) == 0:
                    n.fold_flags = int(n.fold_flags) | FOLD_LIPSCHITZ_ELLIPSOID
                    stats["flagged"] += 1
            else:
                stats["other_primitives"] += 1
        elif isinstance(n, OperatorNode):
            visit(n.left); visit(n.right)
    visit(root.tree.root)
    model.metadata["root_conservative_ellipsoid"] = True
    model.metadata["root_conservative_1_lipschitz"] = True
    out = {"applied": True, **stats}
    if probe_points is not None:
        out["root_gradient"] = _tree_gradient_stats(root.tree, model.dicts, probe_points, model.root_half)
    return out


def evaluate_lipschitz_metrics(model: SDFModel, points: np.ndarray, lod: int = -1,
                               h: float = 1e-3, threshold: float = 1.05) -> Dict[str, float]:
    """Empirical gradient/Lipschitz audit of the distilled FLDD type-14 field."""
    pts = np.asarray(points, dtype=np.float64)
    g = np.zeros_like(pts)
    for ax in range(3):
        d = np.zeros(3); d[ax] = h
        g[:, ax] = (model.evaluate(pts + d, lod=lod, terms=2) - model.evaluate(pts - d, lod=lod, terms=2)) / (2.0 * h)
    gn = np.linalg.norm(g, axis=1)
    return {
        "samples": int(len(pts)),
        "grad_norm_max": float(np.max(gn)) if len(gn) else 0.0,
        "grad_norm_p99": float(np.percentile(gn, 99)) if len(gn) else 0.0,
        "grad_norm_mean": float(np.mean(gn)) if len(gn) else 0.0,
        "grad_mean_abs_dev": float(np.mean(np.abs(gn - 1.0))) if len(gn) else 0.0,
        "lipschitz_condition_satisfied": bool(float(np.max(gn) if len(gn) else 0.0) <= float(threshold)),
        "lipschitz_violation_frac": float(np.mean(gn > threshold)) if len(gn) else 0.0,
    }



def evaluate_interpolation_lipschitz_metrics(model: SDFModel, points: np.ndarray,
                                             alphas: Optional[Sequence[float]] = None,
                                             h: float = 1e-3, threshold: float = 1.05) -> Dict[str, Any]:
    """Empirical Lipschitz audit of interpolated fields across every adjacent LOD pair.

    The runtime temporal blend is linear in the field, so its gradient is the same
    linear blend of the endpoint field gradients.  Endpoint gradients are sampled
    once via central differences; blended gradients are then evaluated exactly
    (up to the same finite-difference error) for every adjacent pair and alpha.
    """
    pts = np.asarray(points, dtype=np.float64)
    L = max(1, int(model.max_lods))
    if alphas is None:
        alphas = _interp_alpha_grid(3, include_endpoints=False)
    alphas = [float(a) for a in alphas]
    grads = []
    for l in range(L):
        g = np.zeros_like(pts)
        for ax in range(3):
            d = np.zeros(3); d[ax] = h
            g[:, ax] = (model.evaluate(pts + d, lod=l, terms=2) - model.evaluate(pts - d, lod=l, terms=2)) / (2.0 * h)
        grads.append(g)
    pair_entries = []
    all_gn = []
    for l in range(L - 1):
        alpha_entries = []
        for a in alphas:
            gb = (1.0 - a) * grads[l] + a * grads[l + 1]
            gn = np.linalg.norm(gb, axis=1)
            all_gn.append(gn)
            alpha_entries.append({
                "alpha": float(a),
                "grad_norm_max": float(np.max(gn)) if len(gn) else 0.0,
                "grad_norm_p99": float(np.percentile(gn, 99)) if len(gn) else 0.0,
                "grad_norm_mean": float(np.mean(gn)) if len(gn) else 0.0,
                "grad_mean_abs_dev": float(np.mean(np.abs(gn - 1.0))) if len(gn) else 0.0,
                "lipschitz_violation_frac": float(np.mean(gn > threshold)) if len(gn) else 0.0,
            })
        if alpha_entries:
            pair_entries.append({
                "lodA": int(l), "lodB": int(l + 1),
                "grad_norm_max": float(max(x["grad_norm_max"] for x in alpha_entries)),
                "grad_norm_p99": float(max(x["grad_norm_p99"] for x in alpha_entries)),
                "grad_mean_abs_dev": float(np.mean([x["grad_mean_abs_dev"] for x in alpha_entries])),
                "lipschitz_violation_frac": float(max(x["lipschitz_violation_frac"] for x in alpha_entries)),
                "alphas": _safe_json_metadata(alpha_entries),
            })
    if all_gn:
        gn_all = np.concatenate(all_gn, axis=0)
        return {
            "samples": int(len(pts)), "lods": int(L), "alphas": alphas,
            "pairs": _safe_json_metadata(pair_entries),
            "grad_norm_max": float(np.max(gn_all)),
            "grad_norm_p99": float(np.percentile(gn_all, 99)),
            "grad_norm_mean": float(np.mean(gn_all)),
            "grad_mean_abs_dev": float(np.mean(np.abs(gn_all - 1.0))),
            "lipschitz_violation_frac": float(np.mean(gn_all > threshold)),
            "lipschitz_condition_satisfied": bool(float(np.max(gn_all)) <= float(threshold)),
        }
    return {"samples": int(len(pts)), "lods": int(L), "alphas": alphas, "pairs": [],
            "grad_norm_max": 1.0, "grad_norm_p99": 1.0, "grad_norm_mean": 1.0,
            "grad_mean_abs_dev": 0.0, "lipschitz_violation_frac": 0.0,
            "lipschitz_condition_satisfied": True}

def lipschitz_refit_leaves(model: SDFModel, bvh: TriangleBVH, cfg: LodMimicConfig,
                            verbose: bool = False) -> Dict[str, Any]:
    """Lipschitz-constrained, windowed normal-aware leaf/internal refit.

    Every quadratic residual node (internal and leaf) is fit against exact dense
    surface samples (zero value + unit normal), near-surface BVH probes, the balanced
    training set and a deterministic 15-point per-node lattice.  Residual corrections
    are multiplied by a C1 compact-support window that is identically zero in the
    octree blending band, so runtime octree blending cannot create gradient spikes.
    Both value/gradient consistency and an iterative 1-Lipschitz hinge
    (``||root_grad + ancestor_grad + leaf_grad|| <= lipschitz_cap``) are enforced.
    """
    t0 = time.time()
    nodes = model.nodes
    if not nodes:
        return {"fitted": 0, "rejected": 0, "skipped": 0, "surface_samples": 0,
                "near_samples": 0, "train_samples": 0, "seconds": 0.0}
    rng = np.random.default_rng(int(getattr(cfg, "normal_refit_seed", 123)))
    delta = max(abs(float(model.blend_delta)), 1e-4)
    n_surf = max(0, int(getattr(cfg, "normal_refit_surface_samples", 60000)))
    sp, sn, _ = bvh.sample_surface(n_surf, rng)
    sp = np.asarray(sp, dtype=np.float64); sn = np.asarray(sn, dtype=np.float64)

    # Baseline empirical Lipschitz audit on a compact representative subset before refit.
    pre_pts = np.concatenate([
        sp[:min(len(sp), 600)],
        rng.uniform(-float(model.root_half), float(model.root_half),
                    size=(max(200, min(800, int(getattr(cfg, "lipschitz_audit_volume_samples", 1200)))) , 3)),
    ], axis=0)
    pre_stats = evaluate_lipschitz_metrics(model, pre_pts, lod=-1, threshold=1.05)

    t_query = time.time()
    n_near = max(0, int(getattr(cfg, "normal_refit_near_samples", 30000)))
    if n_near > 0 and len(sp) > 0:
        idx = rng.integers(0, len(sp), size=n_near)
        mag = rng.uniform(0.004, 0.035, size=n_near)
        sgn = np.where(rng.random(n_near) < 0.5, -1.0, 1.0)
        q = sp[idx] + sn[idx] * (sgn * mag)[:, None]
        sd, info = bvh.signed_distance(q)
        good = np.isfinite(sd)
        q = q[good]; sd = np.asarray(sd, dtype=np.float64)[good]
        qn = np.asarray(info.get("normals", sn[idx]), dtype=np.float64)[good]
    else:
        q = np.zeros((0, 3), dtype=np.float64)
        sd = np.zeros((0,), dtype=np.float64)
        qn = np.zeros((0, 3), dtype=np.float64)
    query_time = time.time() - t_query

    # Deterministic per-node lattice + optional random volume coverage, queried once.
    t_dom = time.time()
    lattice_pts = []
    lattice_nodes = 0
    if bool(getattr(cfg, "lipschitz_lattice_samples", True)):
        r_lat = float(getattr(cfg, "lipschitz_lattice_radius", 0.68))
        local = [np.zeros(3)]
        for ax in range(3):
            for sgn in (-1.0, 1.0):
                v = np.zeros(3); v[ax] = sgn * r_lat; local.append(v)
        for k in range(8):
            local.append(np.array([r_lat if (k & 1) else -r_lat,
                                   r_lat if (k & 2) else -r_lat,
                                   r_lat if (k & 4) else -r_lat]))
        local = np.asarray(local, dtype=np.float64)
        for nd in nodes:
            if nd.kind == 2 and nd.tree is not None:
                lattice_nodes += 1
                lattice_pts.append(np.asarray(nd.center, dtype=np.float64)[None, :] +
                                   local * float(nd.half))
    n_vol = max(0, int(getattr(cfg, "lipschitz_domain_samples", 0)))
    dom_chunks = []
    if lattice_pts:
        dom_chunks.append(np.vstack(lattice_pts))
    if n_vol > 0:
        dom_chunks.append(rng.uniform(-float(model.root_half), float(model.root_half), size=(n_vol, 3)))
    n_lattice = sum(len(x) for x in lattice_pts)
    if dom_chunks:
        dpts = np.vstack(dom_chunks)
        dsd, dinfo = bvh.signed_distance(dpts)
        good = np.isfinite(dsd)
        dpts = dpts[good]; dsd = np.asarray(dsd, dtype=np.float64)[good]
        dnr = np.asarray(dinfo.get("normals", np.zeros_like(dpts)), dtype=np.float64)[good]
        dom_pos, dom_ref, dom_norm = dpts, dsd, dnr
        n_dom = len(dpts)
        n_lattice_eff = min(n_lattice, n_dom)
    else:
        dom_pos = np.zeros((0, 3)); dom_ref = np.zeros((0,)); dom_norm = np.zeros((0, 3))
        n_dom = 0; n_lattice_eff = 0
    domain_query_time = time.time() - t_dom

    train_path = os.path.join(cfg.output_dir, "lod_mimic_dataset.npz")
    tr_pos = np.zeros((0, 3)); tr_ref = np.zeros((0,)); tr_norm = np.zeros((0, 3)); tr_prox = np.zeros((0,))
    if os.path.exists(train_path):
        try:
            td = load_dataset(train_path)
            tr_pos = np.asarray(td["pos"], dtype=np.float64)
            tr_ref = np.asarray(td["ref"], dtype=np.float64)
            tr_norm = np.asarray(td.get("normal", np.zeros_like(tr_pos)), dtype=np.float64)
            tr_prox = np.asarray(td.get("proximity", np.abs(tr_ref)), dtype=np.float64)
        except Exception:
            pass
    P = np.concatenate([sp, q, tr_pos, dom_pos], axis=0)
    R = np.concatenate([np.zeros(len(sp), dtype=np.float64), sd, tr_ref, dom_ref], axis=0)
    G = np.zeros((len(P), 3), dtype=np.float64)
    if len(sp): G[:len(sp)] = sn
    if len(q): G[len(sp):len(sp) + len(q)] = qn
    n_tr = len(tr_pos)
    n_pre = len(sp) + len(q)
    GV = np.zeros(len(P), dtype=bool)
    GV[:n_pre] = True
    if n_tr:
        tr_near = tr_prox <= 0.05
        G[n_pre:n_pre + n_tr][tr_near] = tr_norm[tr_near]
        GV[n_pre:n_pre + n_tr] = tr_near
    if n_dom:
        dom_near = np.abs(dom_ref) <= 0.045
        G[n_pre + n_tr:][dom_near] = dom_norm[dom_near]
        GV[n_pre + n_tr:] = dom_near
    W = np.ones(len(P), dtype=np.float64)
    if len(sp): W[:len(sp)] = 2.0
    if len(q): W[len(sp):len(sp) + len(q)] = 1.5
    if n_dom:
        W[n_pre + n_tr:] = float(getattr(cfg, "lipschitz_domain_weight", 0.85))
    root = nodes[0]
    if root.kind != 0 or root.tree is None:
        return {"fitted": 0, "rejected": 0, "skipped": 1, "reason": "root is not an absolute expression",
                "surface_samples": int(len(sp)), "near_samples": int(len(q)),
                "train_samples": int(len(tr_pos)), "seconds": time.time() - t0}
    h = 1.5e-3
    def eval_root(p):
        return root.tree.eval(p, model.dicts, np.zeros(3), model.root_half, 2)
    t_eval = time.time()
    rv = eval_root(P)
    rg = np.stack([
        (eval_root(P + np.array([h, 0.0, 0.0])) - eval_root(P - np.array([h, 0.0, 0.0]))) / (2.0 * h),
        (eval_root(P + np.array([0.0, h, 0.0])) - eval_root(P - np.array([0.0, h, 0.0]))) / (2.0 * h),
        (eval_root(P + np.array([0.0, 0.0, h])) - eval_root(P - np.array([0.0, 0.0, h]))) / (2.0 * h),
    ], axis=1)
    root_time = time.time() - t_eval

    if bool(getattr(cfg, "lipschitz_residual_window", True)):
        for nd in nodes:
            if nd.kind == 2 and nd.tree is not None and isinstance(nd.tree.root, PolyNode):
                nd.residual_window = True
    grad_weight = float(getattr(cfg, "normal_refit_weight", 0.15))
    ridge = float(getattr(cfg, "normal_refit_ridge", 0.005))
    min_pts = int(getattr(cfg, "normal_refit_min_points", 6))
    guard_scale = float(getattr(cfg, "normal_refit_guard", 1.15))
    lip_weight = float(getattr(cfg, "lipschitz_refit_weight", 20.0))
    lip_cap = float(getattr(cfg, "lipschitz_cap", 1.0))
    lip_iters = int(getattr(cfg, "lipschitz_refit_iters", 6))
    interp_mode = bool(getattr(cfg, "interp_mode", False))
    interp_alphas = _interp_alpha_grid(int(getattr(cfg, "interp_alphas", 5)))
    interp_refit_weight = float(getattr(cfg, "interp_refit_weight", 0.0))
    interp_endpoint_weight = float(getattr(cfg, "interp_endpoint_weight", 0.0))
    interp_passes = max(1, int(getattr(cfg, "interp_refit_passes", 1))) if interp_mode else 1
    L_lods = max(1, int(model.max_lods))
    lod_cutoffs = [int(model.lod_depth[l]) if l < len(model.lod_depth) else int(model.max_depth)
                   for l in range(L_lods)]
    F_cur: Optional[np.ndarray] = None
    stats = {"fitted": 0, "rejected": 0, "skipped": 0}
    pass_stats_list: List[Dict[str, Any]] = []
    final_grad = np.zeros_like(P)
    leaf_points = np.zeros(len(P), dtype=bool)

    def root_grad_at(points: np.ndarray):
        return np.stack([
            (eval_root(points + np.array([h, 0.0, 0.0])) - eval_root(points - np.array([h, 0.0, 0.0]))) / (2.0 * h),
            (eval_root(points + np.array([0.0, h, 0.0])) - eval_root(points - np.array([0.0, h, 0.0]))) / (2.0 * h),
            (eval_root(points + np.array([0.0, 0.0, h])) - eval_root(points - np.array([0.0, 0.0, h]))) / (2.0 * h),
        ], axis=1)

    # Dense local hinge lattice inside each node active cube (no extra reference queries).
    win_levels = np.array([-0.90, -0.77, -0.45, 0.0, 0.45, 0.77, 0.90], dtype=np.float64)
    HINGE_WIN = np.stack(np.meshgrid(win_levels, win_levels, win_levels, indexing='ij'), axis=-1).reshape(-1, 3)
    no_win_levels = np.linspace(-1.0, 1.0, 7)
    HINGE_NOWIN = np.stack(np.meshgrid(no_win_levels, no_win_levels, no_win_levels, indexing='ij'), axis=-1).reshape(-1, 3)
    ancestors: List[Any] = []

    def visit(idx: int, inds: np.ndarray, av: np.ndarray, ag: np.ndarray):
        if len(inds) == 0:
            return
        nd = nodes[idx]
        pushed = False
        if nd.kind == 2 and nd.tree is not None and isinstance(nd.tree.root, PolyNode):
            c_old = np.asarray(nd.tree.root.coeffs, dtype=np.float64)
            if nd.residual_window:
                oldv, oldg = _eval_windowed_poly(c_old, P[inds], nd.center, nd.half, delta)
            else:
                u = (P[inds] - nd.center) / max(nd.half, 1e-8)
                oldv = nd.half * poly_eval_np(c_old, u, 2)
                oldg = poly_grad_np(c_old, u)
            if nd.residual_window:
                uu_g = (P[inds] - nd.center) / max(nd.half, 1e-8)
                win_g, _ = residual_window_np(uu_g, delta)
                core_g = win_g >= 0.15
                if not np.any(core_g):
                    core_g = np.ones(len(inds), dtype=bool)
            else:
                core_g = np.ones(len(inds), dtype=bool)
            oldres = (av + oldv) - R[inds]
            old_max = float(np.max(np.abs(oldres[core_g]))) if len(oldres) else 0.0
            old_mse = float(np.mean(oldres[core_g] ** 2)) if len(oldres) else 0.0
            old_total = ag + oldg
            old_gn = np.linalg.norm(old_total, axis=1)
            old_gmax = float(np.max(old_gn)) if len(old_gn) else 0.0
            use_old = True
            if len(inds) >= min_pts:
                y = R[inds] - av
                gt = np.where(GV[inds, None], G[inds] - ag, 0.0)
                extra_g2 = None
                extra_gt = None
                c_l = None
                if interp_mode and F_cur is not None:
                    d = int(nd.depth)
                    c_l = np.asarray([1.0 if lod_cutoffs[l] >= d else 0.0 for l in range(L_lods)], dtype=np.float64)
                    F_sub = F_cur[:, inds]
                    F_no = F_sub.copy()
                    for l in range(L_lods):
                        if c_l[l] > 0.5:
                            F_no[l] = F_no[l] - oldv
                    if interp_endpoint_weight > 0.0 or interp_refit_weight > 0.0:
                        extra_g2 = np.zeros(len(inds), dtype=np.float64)
                        extra_gt = np.zeros(len(inds), dtype=np.float64)
                        if interp_endpoint_weight > 0.0:
                            fe = float(interp_endpoint_weight)
                            for l in range(L_lods):
                                if c_l[l] > 0.5:
                                    extra_g2 += fe
                                    extra_gt += fe * (R[inds] - F_no[l])
                        if interp_refit_weight > 0.0:
                            fi = float(interp_refit_weight)
                            for l in range(L_lods - 1):
                                c0 = c_l[l]; c1 = c_l[l + 1]
                                if c0 <= 0.5 and c1 <= 0.5:
                                    continue
                                F0 = F_no[l]; F1 = F_no[l + 1]
                                for a in interp_alphas:
                                    bc = (1.0 - a) * c0 + a * c1
                                    if bc <= 1e-9:
                                        continue
                                    target = R[inds] - ((1.0 - a) * F0 + a * F1)
                                    extra_g2 += fi * bc * bc
                                    extra_gt += fi * bc * target
                if lip_weight > 0.0:
                    HL = HINGE_WIN if nd.residual_window else HINGE_NOWIN
                    hp = np.asarray(nd.center, dtype=np.float64)[None, :] + HL * float(nd.half)
                    ag_h = root_grad_at(hp)
                    for (acc_c, acc_center, acc_half, acc_win) in ancestors:
                        if acc_win:
                            _, gg = _eval_windowed_poly(acc_c, hp, acc_center, acc_half, delta)
                        else:
                            gg = poly_grad_np(acc_c, (hp - acc_center) / max(acc_half, 1e-8))
                        ag_h = ag_h + gg
                else:
                    hp = None; ag_h = None
                cnew = _fit_lipschitz_windowed_poly(
                    P[inds], y, W[inds], gt, GV[inds], ag, nd.center, nd.half, delta,
                    gradient_weight=grad_weight, ridge=ridge, lip_weight=lip_weight,
                    lip_cap=float(lip_cap), lip_iters=lip_iters,
                    hinge_pts=hp, hinge_ag=ag_h, windowed=bool(nd.residual_window),
                    extra_g2=extra_g2, extra_gt=extra_gt)
                if nd.residual_window:
                    newv, newg = _eval_windowed_poly(cnew, P[inds], nd.center, nd.half, delta)
                else:
                    uu = (P[inds] - nd.center) / max(nd.half, 1e-8)
                    newv = nd.half * poly_eval_np(cnew, uu, 2)
                    newg = poly_grad_np(cnew, uu)
                newres = (av + newv) - R[inds]
                new_max = float(np.max(np.abs(newres[core_g]))) if len(newres) else 0.0
                new_mse = float(np.mean(newres[core_g] ** 2)) if len(newres) else 0.0
                new_gn = np.linalg.norm(ag + newg, axis=1)
                new_gmax = float(np.max(new_gn)) if len(new_gn) else 0.0
                val_limit = max(old_max * max(guard_scale, 1.45) + 5e-5, 0.0060)
                value_worse = (new_max > val_limit) or (new_mse > old_mse * 1.9 + 1e-9)
                grad_worse = new_gmax > max(old_gmax * 1.02 + 1e-3, lip_cap * 1.02)
                hard_bad = new_max > max(old_max * 2.5 + 1e-4, 0.016)
                reject = hard_bad or (value_worse and grad_worse)
                if reject:
                    stats["rejected"] += 1
                else:
                    nd.tree = ExprTree(PolyNode(cnew))
                    use_old = False
                    stats["fitted"] += 1
                    if interp_mode and F_cur is not None and c_l is not None:
                        dv = newv - oldv
                        for l in range(L_lods):
                            if c_l[l] > 0.5:
                                F_cur[l, inds] += dv
            else:
                stats["skipped"] += 1
            if use_old:
                accepted_c = c_old
                av = av + oldv
                ag = ag + oldg
            else:
                accepted_c = cnew
                av = av + newv
                ag = ag + newg
            ancestors.append((accepted_c, nd.center.copy(), float(nd.half), bool(nd.residual_window)))
            pushed = True
        elif nd.kind == 2 and nd.tree is not None:
            # Generic fallback for non-quadratic residual trees: evaluate with window.
            def eval_win(pts):
                v = nd.tree.eval(pts, model.dicts, nd.center, nd.half, 2)
                if nd.residual_window:
                    u = (pts - np.asarray(nd.center, dtype=np.float64)) / max(float(nd.half), 1e-8)
                    wv, _ = residual_window_np(u, delta)
                    v = v * wv
                return v
            vv = eval_win(P[inds])
            hh = 1.5e-3
            gg = np.stack([
                (eval_win(P[inds] + np.array([hh, 0, 0])) - eval_win(P[inds] - np.array([hh, 0, 0]))) / (2 * hh),
                (eval_win(P[inds] + np.array([0, hh, 0])) - eval_win(P[inds] - np.array([0, hh, 0]))) / (2 * hh),
                (eval_win(P[inds] + np.array([0, 0, hh])) - eval_win(P[inds] - np.array([0, 0, hh]))) / (2 * hh),
            ], axis=1)
            av = av + vv
            ag = ag + gg
        if nd.first_child >= 0:
            rel = P[inds] - nd.center
            base = (np.where(rel[:, 0] >= 0, 1, 0) | np.where(rel[:, 1] >= 0, 2, 0) |
                    np.where(rel[:, 2] >= 0, 4, 0))
            for octv in range(8):
                ci = nd.first_child + octv
                if ci >= len(nodes):
                    break
                m = base == octv
                if not np.any(m):
                    continue
                visit(ci, inds[m], av[m], ag[m])
        else:
            final_grad[inds] = ag
            leaf_points[inds] = True
        if pushed:
            ancestors.pop()

    for pass_i in range(interp_passes):
        ancestors = []
        final_grad = np.zeros_like(P)
        leaf_points = np.zeros(len(P), dtype=bool)
        if interp_mode:
            # Refresh exact continuous LOD field arrays at the start of every pass.
            F_cur = np.stack([model.evaluate(P, lod=l, terms=2) for l in range(L_lods)], axis=0)
        before_fit = int(stats["fitted"]); before_rej = int(stats["rejected"]); before_skip = int(stats["skipped"])
        t_pass = time.time()
        visit(0, np.arange(len(P)), rv, rg)
        pass_stats_list.append({
            "pass": int(pass_i),
            "fitted": int(stats["fitted"] - before_fit),
            "rejected": int(stats["rejected"] - before_rej),
            "skipped": int(stats["skipped"] - before_skip),
            "seconds": float(time.time() - t_pass),
        })
        if verbose and interp_mode:
            ps = pass_stats_list[-1]
            print(f"[NLM+L+I] interpolation refit pass {pass_i + 1}/{interp_passes}: "
                  f"fitted {ps['fitted']}, rejected {ps['rejected']}, skipped {ps['skipped']} "
                  f"({ps['seconds']:.1f}s)", flush=True)
    gn_final = np.linalg.norm(final_grad, axis=1)
    valid_final = leaf_points
    if np.any(valid_final):
        gnv = gn_final[valid_final]
        analytic_stats = {
            "samples": int(np.count_nonzero(valid_final)),
            "grad_norm_max": float(np.max(gnv)),
            "grad_norm_p99": float(np.percentile(gnv, 99)),
            "grad_norm_mean": float(np.mean(gnv)),
            "grad_mean_abs_dev": float(np.mean(np.abs(gnv - 1.0))),
            "lipschitz_violation_frac": float(np.mean(gnv > 1.05)),
        }
    else:
        analytic_stats = {}
    stats.update({
        "surface_samples": int(len(sp)), "near_samples": int(len(q)), "train_samples": int(len(tr_pos)),
        "domain_samples": int(n_dom), "lattice_nodes": int(lattice_nodes),
        "lattice_samples": int(n_lattice_eff), "random_domain_samples": int(n_vol),
        "gradient_weight": grad_weight, "ridge": ridge, "min_points": min_pts,
        "guard_scale": guard_scale, "seed": int(getattr(cfg, "normal_refit_seed", 123)),
        "lipschitz_refit_weight": lip_weight, "lipschitz_cap": lip_cap,
        "lipschitz_refit_iters": lip_iters, "blend_delta": delta,
        "domain_weight": float(getattr(cfg, "lipschitz_domain_weight", 0.85)),
        "lattice_samples_enabled": bool(getattr(cfg, "lipschitz_lattice_samples", True)),
        "lattice_radius": float(getattr(cfg, "lipschitz_lattice_radius", 0.95)),
        "linear_blend": bool(getattr(model, "linear_blend", False)),
        "residual_window": bool(getattr(cfg, "lipschitz_residual_window", True)),
        "near_query_sec": query_time, "root_eval_sec": root_time,
        "domain_query_sec": domain_query_time, "seconds": time.time() - t0,
        "gradient_before": pre_stats,
        "gradient_after_samples": analytic_stats,
        "interp_mode": bool(interp_mode),
        "interp_refit_weight": float(interp_refit_weight),
        "interp_endpoint_weight": float(interp_endpoint_weight),
        "interp_alphas": [float(a) for a in interp_alphas],
        "interp_refit_passes": int(interp_passes),
        "interp_pass_stats": _safe_json_metadata(pass_stats_list),
        "method": (("Interpolation-aware Lipschitz-constrained normal-aware hierarchy refit (value + normal gradients + 1-Lipschitz hinge + adjacent-LOD linear endpoint/interpolation blend errors over " + str(interp_passes) + " passes)")
                   if interp_mode else
                   ("Lipschitz-constrained windowed normal-aware hierarchy refit (value + normal gradients + 1-Lipschitz hinge)"
                    if bool(getattr(cfg, "lipschitz_residual_window", False)) else
                    "Lipschitz-constrained normal-aware hierarchy refit (value + normal gradients + 1-Lipschitz hinge)")),
    })
    if verbose:
        ga = stats["gradient_after_samples"]
        print(f"[NLM+L] Lipschitz-aware hierarchy refit: fitted {stats['fitted']}, rejected {stats['rejected']}, "
              f"skipped {stats['skipped']} ({len(sp)} surface + {len(q)} near + {n_dom} lattice/domain samples, "
              f"{stats['seconds']:.1f}s total); sample grad max {ga.get('grad_norm_max', 0):.4f} "
              f"p99 {ga.get('grad_norm_p99', 0):.4f} viol {ga.get('lipschitz_violation_frac', 0):.4f}", flush=True)
    return stats



def evaluate_interpolation_metrics(model: SDFModel, dataset: dict,
                                   cfg: Optional[LodMimicConfig] = None,
                                   eval_alphas: int = 9,
                                   include_endpoints: bool = False) -> Dict[str, Any]:
    """Measure adjacent-LOD continuous linear field blend errors against the reference SDF.

    The runtime blends adjacent LOD fields as ``(1 - alpha) * F_l(p) + alpha * F_{l+1}(p)``.
    This evaluates that exact linear field blend across every adjacent LOD pair and a
    deterministic grid of fractional alpha samples on the supplied reference dataset.
    """
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    weight = np.asarray(dataset.get("weight", np.ones(len(ref))), dtype=np.float64)
    prox = np.asarray(dataset.get("proximity", np.abs(ref)), dtype=np.float64)
    root_half = float(getattr(cfg, "root_half", model.root_half)) if cfg is not None else float(model.root_half)
    sm = prox <= max(0.03, 0.06 * root_half)
    if np.count_nonzero(sm) < 8:
        sm = np.ones(len(ref), dtype=bool)
    wsum = max(float(np.sum(weight)), 1e-9)
    L = max(1, int(model.max_lods))
    F = [model.evaluate(pos, lod=l, terms=2) for l in range(L)]
    alphas = _interp_alpha_grid(eval_alphas, include_endpoints=include_endpoints)
    pairs_out = []
    all_sdf = []; all_wsdf = []; all_surf = []
    all_surf_max = []
    worst = None
    for l in range(L - 1):
        per_alpha = []
        for a in alphas:
            pred = (1.0 - a) * F[l] + a * F[l + 1]
            err = pred - ref
            sdf_rms = float(np.sqrt(np.mean(err * err))) if len(err) else 0.0
            w_sdf_rms = float(np.sqrt(np.sum(weight * err * err) / wsum)) if len(err) else 0.0
            surface_rms = float(np.sqrt(np.mean(err[sm] ** 2))) if np.any(sm) else sdf_rms
            surface_max = float(np.max(np.abs(err[sm]))) if np.any(sm) else 0.0
            surface_mean = float(np.mean(np.abs(err[sm]))) if np.any(sm) else 0.0
            item = {
                "alpha": float(a), "sdf_rms": sdf_rms, "weighted_sdf_rms": w_sdf_rms,
                "surface_rms": surface_rms, "surface_max": surface_max,
                "surface_mean": surface_mean,
                "sign_mismatch_rate": (float(np.mean((np.sign(pred[np.abs(ref) > 0.004]) !=
                                                      np.sign(ref[np.abs(ref) > 0.004])).astype(np.float64)))
                                       if np.any(np.abs(ref) > 0.004) else 0.0),
            }
            per_alpha.append(item)
            all_sdf.append(sdf_rms); all_wsdf.append(w_sdf_rms); all_surf.append(surface_rms); all_surf_max.append(surface_max)
            if worst is None or surface_rms > worst["surface_rms"]:
                worst = {"lodA": int(l), "lodB": int(l + 1), **item}
        pairs_out.append({
            "lodA": int(l), "lodB": int(l + 1),
            "depthA": int(model.lod_depth[l]) if l < len(model.lod_depth) else int(model.max_depth),
            "depthB": int(model.lod_depth[l + 1]) if l + 1 < len(model.lod_depth) else int(model.max_depth),
            "mean_sdf_rms": float(np.mean([x["sdf_rms"] for x in per_alpha])) if per_alpha else 0.0,
            "mean_weighted_sdf_rms": float(np.mean([x["weighted_sdf_rms"] for x in per_alpha])) if per_alpha else 0.0,
            "mean_surface_rms": float(np.mean([x["surface_rms"] for x in per_alpha])) if per_alpha else 0.0,
            "max_surface_rms": float(np.max([x["surface_rms"] for x in per_alpha])) if per_alpha else 0.0,
            "max_surface_max": float(np.max([x["surface_max"] for x in per_alpha])) if per_alpha else 0.0,
            "alphas": _safe_json_metadata(per_alpha),
        })
    if not pairs_out:
        return {"lods": int(L), "alphas": [float(a) for a in alphas],
                "include_endpoints": bool(include_endpoints), "samples": int(len(pos)),
                "surface_samples": int(np.count_nonzero(sm)), "pairs": [],
                "mean_sdf_rms": 0.0, "mean_weighted_sdf_rms": 0.0,
                "mean_surface_rms": 0.0, "max_surface_rms": 0.0, "max_surface_max": 0.0,
                "worst": {}}
    return {
        "lods": int(L), "alphas": [float(a) for a in alphas],
        "include_endpoints": bool(include_endpoints), "samples": int(len(pos)),
        "surface_samples": int(np.count_nonzero(sm)),
        "pairs": _safe_json_metadata(pairs_out),
        "mean_sdf_rms": float(np.mean(all_sdf)),
        "mean_weighted_sdf_rms": float(np.mean(all_wsdf)),
        "mean_surface_rms": float(np.mean(all_surf)),
        "max_surface_rms": float(np.max(all_surf)),
        "max_surface_max": float(np.max(all_surf_max)),
        "worst": _safe_json_metadata(worst or {}),
    }

def normal_aware_refit_leaves(model: SDFModel, bvh: TriangleBVH, cfg: LodMimicConfig,
                              verbose: bool = False) -> Dict[str, Any]:
    """Refit FLDD type-14 leaf quadratic residuals with value + normal constraints.

    Uses exact dense surface samples (zero value + reference normal), exact
    near-surface probes (BVH signed distance + closest-face normal) and the
    balanced training set.  Only leaf polynomial residuals are updated; the
    octree topology, node count, FLDD layout and file size stay identical.
    Each fit is guarded against value-error regression so surface thresholds
    remain satisfied while normal-vector error is minimized.
    """
    t0 = time.time()
    nodes = model.nodes
    if not nodes:
        return {"fitted": 0, "rejected": 0, "skipped": 0, "surface_samples": 0,
                "near_samples": 0, "train_samples": 0, "seconds": 0.0}
    rng = np.random.default_rng(int(getattr(cfg, "normal_refit_seed", 123)))
    n_surf = max(0, int(getattr(cfg, "normal_refit_surface_samples", 60000)))
    sp, sn, _ = bvh.sample_surface(n_surf, rng)
    sp = np.asarray(sp, dtype=np.float64); sn = np.asarray(sn, dtype=np.float64)
    t_query = time.time()
    n_near = max(0, int(getattr(cfg, "normal_refit_near_samples", 30000)))
    if n_near > 0 and len(sp) > 0:
        idx = rng.integers(0, len(sp), size=n_near)
        mag = rng.uniform(0.004, 0.035, size=n_near)
        sgn = np.where(rng.random(n_near) < 0.5, -1.0, 1.0)
        q = sp[idx] + sn[idx] * (sgn * mag)[:, None]
        sd, info = bvh.signed_distance(q)
        good = np.isfinite(sd)
        q = q[good]
        sd = np.asarray(sd, dtype=np.float64)[good]
        qn = np.asarray(info.get("normals", sn[idx]), dtype=np.float64)[good]
    else:
        q = np.zeros((0, 3), dtype=np.float64)
        sd = np.zeros((0,), dtype=np.float64)
        qn = np.zeros((0, 3), dtype=np.float64)
    query_time = time.time() - t_query
    train_path = os.path.join(cfg.output_dir, "lod_mimic_dataset.npz")
    tr_pos = np.zeros((0, 3)); tr_ref = np.zeros((0,)); tr_norm = np.zeros((0, 3)); tr_prox = np.zeros((0,))
    if os.path.exists(train_path):
        try:
            td = load_dataset(train_path)
            tr_pos = np.asarray(td["pos"], dtype=np.float64)
            tr_ref = np.asarray(td["ref"], dtype=np.float64)
            tr_norm = np.asarray(td.get("normal", np.zeros_like(tr_pos)), dtype=np.float64)
            tr_prox = np.asarray(td.get("proximity", np.abs(tr_ref)), dtype=np.float64)
        except Exception:
            pass
    # Lipschitz mode: add deterministic domain coverage (leaf corners + random volume)
    # so quadratic residuals are constrained throughout each leaf, not only on the
    # surface/near-surface band.
    lipschitz_mode = bool(getattr(cfg, "lipschitz_mode", False))
    dom_pos = np.zeros((0, 3), dtype=np.float64)
    dom_ref = np.zeros((0,), dtype=np.float64)
    dom_norm = np.zeros((0, 3), dtype=np.float64)
    dom_is_corner = np.zeros((0,), dtype=bool)
    domain_query_time = 0.0
    if lipschitz_mode:
        t_dom = time.time()
        cand = []
        if bool(getattr(cfg, "lipschitz_leaf_corners", True)):
            corners = []
            for nd in model.nodes:
                if nd.first_child < 0:
                    c = np.asarray(nd.center, dtype=np.float64)
                    hc = float(nd.half) * 0.985
                    for k in range(8):
                        sgn = np.array([1.0 if (k & 1) else -1.0, 1.0 if (k & 2) else -1.0, 1.0 if (k & 4) else -1.0])
                        corners.append(c + sgn * hc * 0.72)
            if corners:
                cand.append(np.asarray(corners, dtype=np.float64))
        n_vol = max(0, int(getattr(cfg, "lipschitz_domain_samples", 0)))
        if n_vol > 0:
            cand.append(rng.uniform(-float(cfg.root_half), float(cfg.root_half), size=(n_vol, 3)))
        if cand:
            dpts = np.vstack(cand)
            try:
                dsd, dinfo = bvh.signed_distance(dpts)
                good = np.isfinite(dsd)
                dpts = dpts[good]
                dsd = np.asarray(dsd, dtype=np.float64)[good]
                dnr = np.asarray(dinfo.get("normals", np.zeros_like(dpts)), dtype=np.float64)[good]
                dom_pos, dom_ref, dom_norm = dpts, dsd, dnr
                n_c = len(dpts) - n_vol
                # mark only actual corners appended first
                dom_is_corner = np.zeros(len(dpts), dtype=bool)
                if bool(getattr(cfg, "lipschitz_leaf_corners", True)):
                    n_corners = min(n_c, len(dpts))
                    dom_is_corner[:n_corners] = True
            except Exception:
                pass
        domain_query_time = time.time() - t_dom
    P = np.concatenate([sp, q, tr_pos, dom_pos], axis=0)
    R = np.concatenate([np.zeros(len(sp), dtype=np.float64), sd, tr_ref, dom_ref], axis=0)
    G = np.zeros((len(P), 3), dtype=np.float64)
    if len(sp):
        G[:len(sp)] = sn
    if len(q):
        G[len(sp):len(sp) + len(q)] = qn
    n_tr = len(tr_pos)
    n_dom = len(dom_pos)
    n_pre = len(sp) + len(q)
    GV = np.zeros(len(P), dtype=bool)
    GV[:n_pre] = True
    if n_tr:
        tr_near = tr_prox <= 0.05
        G[n_pre:n_pre + n_tr][tr_near] = tr_norm[tr_near]
        GV[n_pre:n_pre + n_tr] = tr_near
    if n_dom:
        # only use exact-face normals for normal-gradient targets close to the surface
        dom_near = np.abs(dom_ref) <= 0.045
        G[n_pre + n_tr:][dom_near] = dom_norm[dom_near]
        GV[n_pre + n_tr:] = dom_near
    W = np.ones(len(P), dtype=np.float64)
    if len(sp): W[:len(sp)] = 2.0
    if len(q): W[len(sp):len(sp) + len(q)] = 1.5
    if n_dom:
        W[n_pre + n_tr:] = 0.65
    root = nodes[0]
    if root.kind != 0 or root.tree is None:
        return {"fitted": 0, "rejected": 0, "skipped": 1, "reason": "root is not an absolute expression",
                "surface_samples": int(len(sp)), "near_samples": int(len(q)), "train_samples": int(len(tr_pos)),
                "seconds": time.time() - t0}
    h = 2e-3
    def eval_root(p):
        return root.tree.eval(p, model.dicts, np.zeros(3), model.root_half, 2)
    t_eval = time.time()
    rv = eval_root(P)
    rg = np.stack([
        (eval_root(P + np.array([h, 0.0, 0.0])) - eval_root(P - np.array([h, 0.0, 0.0]))) / (2.0 * h),
        (eval_root(P + np.array([0.0, h, 0.0])) - eval_root(P - np.array([0.0, h, 0.0]))) / (2.0 * h),
        (eval_root(P + np.array([0.0, 0.0, h])) - eval_root(P - np.array([0.0, 0.0, h]))) / (2.0 * h),
    ], axis=1)
    root_time = time.time() - t_eval
    grad_weight = float(getattr(cfg, "normal_refit_weight", 0.15))
    ridge = float(getattr(cfg, "normal_refit_ridge", 0.005))
    min_pts = int(getattr(cfg, "normal_refit_min_points", 6))
    guard_scale = float(getattr(cfg, "normal_refit_guard", 1.15))
    lip_refit_weight = float(getattr(cfg, "lipschitz_refit_weight", 0.0)) if lipschitz_mode else 0.0
    lip_cap = float(getattr(cfg, "lipschitz_cap", 1.0))
    lip_iters = int(getattr(cfg, "lipschitz_refit_iters", 4))
    stats = {"fitted": 0, "rejected": 0, "skipped": 0}
    def visit(idx: int, inds: np.ndarray, av: np.ndarray, ag: np.ndarray):
        if len(inds) == 0:
            return
        nd = nodes[idx]
        if nd.kind == 2 and nd.tree is not None and isinstance(nd.tree.root, PolyNode):
            c = np.asarray(nd.tree.root.coeffs, dtype=np.float64)
            u = (P[inds] - nd.center) / max(nd.half, 1e-8)
            if nd.first_child < 0 and len(inds) >= min_pts:
                oldv = nd.half * poly_eval_np(c, u, 2)
                oldg = poly_grad_np(c, u)
                oldres = (av + oldv) - R[inds]
                old_max = float(np.max(np.abs(oldres))) if len(oldres) else 0.0
                old_mse = float(np.mean(oldres ** 2)) if len(oldres) else 0.0
                y = R[inds] - av
                gtres = np.where(GV[inds, None], G[inds] - ag, 0.0)
                cnew = _fit_normal_aware_leaf_poly(P[inds], y, W[inds], gtres, grad_weight,
                                                   nd.center, nd.half, ridge=ridge,
                                                   root_grad=ag if lip_refit_weight > 0.0 else None,
                                                   lipschitz_weight=lip_refit_weight,
                                                   lipschitz_cap=lip_cap,
                                                   lipschitz_iters=lip_iters)
                newv = nd.half * poly_eval_np(cnew, u, 2)
                newres = (av + newv) - R[inds]
                new_max = float(np.max(np.abs(newres))) if len(newres) else 0.0
                new_mse = float(np.mean(newres ** 2)) if len(newres) else 0.0
                if new_max > max(old_max * guard_scale + 2e-5, 0.0045) or new_mse > old_mse * 1.5 + 1e-10:
                    ag = ag + oldg
                    stats["rejected"] += 1
                else:
                    nd.tree = ExprTree(PolyNode(cnew))
                    c = cnew
                    av = av + newv
                    ag = ag + poly_grad_np(cnew, u)
                    stats["fitted"] += 1
            else:
                av = av + nd.half * poly_eval_np(c, u, 2)
                ag = ag + poly_grad_np(c, u)
                if nd.first_child < 0:
                    stats["skipped"] += 1
        elif nd.kind == 2 and nd.tree is not None:
            av = av + nd.tree.eval(P[inds], model.dicts, nd.center, nd.half, 2)
        if nd.first_child >= 0:
            rel = P[inds] - nd.center
            base = (np.where(rel[:, 0] >= 0, 1, 0) | np.where(rel[:, 1] >= 0, 2, 0) |
                    np.where(rel[:, 2] >= 0, 4, 0))
            for octv in range(8):
                ci = nd.first_child + octv
                if ci >= len(nodes):
                    break
                m = base == octv
                if not np.any(m):
                    continue
                visit(ci, inds[m], av[m], ag[m])
    visit(0, np.arange(len(P)), rv, rg)
    stats.update({
        "surface_samples": int(len(sp)), "near_samples": int(len(q)), "train_samples": int(len(tr_pos)),
        "domain_samples": int(n_dom), "leaf_corners": int(np.count_nonzero(dom_is_corner)),
        "gradient_weight": grad_weight, "ridge": ridge, "min_points": min_pts,
        "guard_scale": guard_scale, "seed": int(getattr(cfg, "normal_refit_seed", 123)),
        "lipschitz_refit_weight": lip_refit_weight, "lipschitz_cap": lip_cap,
        "lipschitz_refit_iters": lip_iters,
        "near_query_sec": query_time, "root_eval_sec": root_time,
        "domain_query_sec": domain_query_time, "seconds": time.time() - t0,
        "method": ("Lipschitz-constrained normal-aware leaf quadratic refit (values + normal gradients + 1-Lipschitz hinge)"
                   if lip_refit_weight > 0.0 else
                   "normal-constrained leaf quadratic refit (values + reference surface-normal gradients)"),
    })
    if verbose:
        print(f"[NLM+] normal-aware leaf refit: fitted {stats['fitted']}, rejected {stats['rejected']}, "
              f"skipped {stats['skipped']} ({len(sp)} surface + {len(q)} near samples, {query_time:.1f}s query, "
              f"{stats['seconds']:.1f}s total)", flush=True)
    return stats


def train_lod_mimic(cfg: LodMimicConfig) -> Dict[str, Any]:
    t_start = time.time()
    os.makedirs(cfg.output_dir, exist_ok=True)
    evolutionary_skeleton_nlm_mode = bool(getattr(cfg, "evolutionary_skeleton_nlm", False))
    evolutionary_mixed_nlm_mode = bool(getattr(cfg, "evolutionary_mixed_nlm", False)) or evolutionary_skeleton_nlm_mode
    evolutionary_nlm_mode = bool(getattr(cfg, "evolutionary_nlm", False)) or evolutionary_mixed_nlm_mode
    if evolutionary_skeleton_nlm_mode:
        cfg.evolutionary_skeleton_nlm = True
        cfg.evolutionary_mixed_nlm = True
        cfg.evolutionary_nlm = True
        if int(getattr(cfg, "root_opt_iters", 700)) == 700:
            cfg.root_opt_iters = 12000
    elif evolutionary_mixed_nlm_mode:
        cfg.evolutionary_mixed_nlm = True
        cfg.evolutionary_nlm = True
        if int(getattr(cfg, "root_opt_iters", 700)) == 700:
            cfg.root_opt_iters = 20000
    if evolutionary_nlm_mode:
        cfg.evolutionary_nlm = True
        cfg.interp_mode = True
        if not getattr(cfg, "warm_start_model", ""):
            candidate = os.path.join("models", "rabbit_evolved", "model.json")
            if os.path.exists(candidate):
                cfg.warm_start_model = candidate
        if getattr(cfg, "blend_delta", None) is None:
            cfg.blend_delta = 0.08
        # Programmatic callers that enable evolutionary_nlm without supplying the
        # NLM interpolation objective options still get the full all-techniques
        # default schedule (the CLI supplies the same values explicitly).
        if (float(getattr(cfg, "interp_weight", 0.0)) <= 0.0
                and int(getattr(cfg, "interp_epochs", 0)) <= 0
                and float(getattr(cfg, "interp_refit_weight", 0.0)) <= 0.0
                and float(getattr(cfg, "interp_endpoint_weight", 0.0)) <= 0.0):
            cfg.interp_weight = 0.75
            cfg.interp_epochs = 120
            cfg.interp_refit_weight = 0.5
            cfg.interp_endpoint_weight = 1.0
            cfg.interp_refit_passes = max(int(getattr(cfg, "interp_refit_passes", 1)), 6)
    interp_mode = (bool(getattr(cfg, "interp_mode", False))
                   or evolutionary_nlm_mode
                   or float(getattr(cfg, "interp_weight", 0.0)) > 0.0
                   or int(getattr(cfg, "interp_epochs", 0)) > 0
                   or float(getattr(cfg, "interp_refit_weight", 0.0)) > 0.0
                   or float(getattr(cfg, "interp_endpoint_weight", 0.0)) > 0.0)
    if interp_mode:
        cfg.interp_mode = True
        cfg.lipschitz_mode = True
        # Extends NLM + Lipschitz: ensure the Lipschitz/eikonal defaults are active
        # when a caller enables interpolation mode without passing explicit weights.
        if float(getattr(cfg, "lipschitz_loss_weight", 0.0)) <= 0.0:
            cfg.lipschitz_loss_weight = 2.0
        if float(getattr(cfg, "lipschitz_eikonal_weight", 0.0)) <= 0.0:
            cfg.lipschitz_eikonal_weight = 0.35
        if float(getattr(cfg, "normal_unit_weight", 0.0)) <= 0.0:
            cfg.normal_unit_weight = 0.1
        if float(getattr(cfg, "lipschitz_refit_weight", 0.0)) <= 0.0:
            cfg.lipschitz_refit_weight = 20.0
    lipschitz_mode = (bool(getattr(cfg, "lipschitz_mode", False))
                      or float(getattr(cfg, "lipschitz_loss_weight", 0.0)) > 0.0
                      or float(getattr(cfg, "lipschitz_eikonal_weight", 0.0)) > 0.0
                      or float(getattr(cfg, "normal_unit_weight", 0.0)) > 0.0
                      or interp_mode)
    if lipschitz_mode:
        cfg.lipschitz_mode = True
        if float(getattr(cfg, "normal_loss_weight", 0.0)) <= 0.0:
            cfg.normal_loss_weight = 1.0
    normal_mode = float(getattr(cfg, "normal_loss_weight", 0.0)) > 0.0 or lipschitz_mode
    if evolutionary_skeleton_nlm_mode:
        algorithm_label = "neural_evolutionary_skeleton_lod_mimic"
        strategy_label = "NEURAL_EVOLUTIONARY_SKELETON_LOD_MIMIC"
        method_label = "Neural Evolutionary + rabbit-skeleton NLM (skeleton-anchored shapes + all NLM techniques)"
    elif evolutionary_mixed_nlm_mode:
        algorithm_label = "neural_evolutionary_mixed_lod_mimic"
        strategy_label = "NEURAL_EVOLUTIONARY_MIXED_LOD_MIMIC"
        method_label = "Neural Evolutionary + mixed-shape NLM (all basic SDF primitives + all NLM techniques)"
    elif evolutionary_nlm_mode:
        algorithm_label = "neural_evolutionary_lod_mimic"
        strategy_label = "NEURAL_EVOLUTIONARY_LOD_MIMIC"
        method_label = "Neural Evolutionary + NLM (all NLM techniques)"
    elif interp_mode:
        algorithm_label = "neural_lod_mimic_lipschitz_interp"
        strategy_label = "NEURAL_LOD_MIMIC_LIPSCHITZ_INTERP"
        method_label = "Neural LOD Mimic + Normal + Lipschitz + LOD Interpolation"
    elif lipschitz_mode:
        algorithm_label = "neural_lod_mimic_lipschitz"
        strategy_label = "NEURAL_LOD_MIMIC_LIPSCHITZ"
        method_label = "Neural LOD Mimic + Normal + Lipschitz"
    else:
        algorithm_label = "neural_lod_mimic_normal" if normal_mode else "neural_lod_mimic"
        strategy_label = "NEURAL_LOD_MIMIC_NORMAL" if normal_mode else "NEURAL_LOD_MIMIC"
        method_label = "Neural LOD Mimic + Normal" if normal_mode else "Neural LOD Mimic"
    rng = np.random.default_rng(int(cfg.seed))
    if cfg.verbose:
        print(f"[NLM] loading mesh {cfg.input_path}", flush=True)
    t0 = time.time()
    mesh = load_obj(cfg.input_path)
    bvh = TriangleBVH(mesh)
    mesh_time = time.time() - t0
    train_path = os.path.join(cfg.output_dir, "lod_mimic_dataset.npz")
    val_path = os.path.join(cfg.output_dir, "validation.npz")
    train_ds = val_ds = None
    if cfg.dataset_cache and os.path.exists(train_path):
        try:
            d = load_dataset(train_path)
            meta = d.get("metadata", {})
            if (int(meta.get("samples", -1)) == int(cfg.samples) and int(meta.get("seed", -1)) == int(cfg.seed)
                    and abs(float(meta.get("root_half", -1)) - float(cfg.root_half)) < 1e-6):
                train_ds = d
        except Exception:
            train_ds = None
    if train_ds is None:
        if cfg.verbose:
            print(f"[NLM] generating mixed original-SDF training dataset ({cfg.samples} samples)", flush=True)
        t0 = time.time()
        train_ds = generate_ehsc_dataset(mesh, bvh, samples=cfg.samples, seed=cfg.seed,
                                         root_half=cfg.root_half, weights=cfg.sampling_weights)
        save_dataset(train_ds, train_path, {
            "source": os.path.basename(cfg.input_path), "samples": int(cfg.samples),
            "seed": int(cfg.seed), "root_half": float(cfg.root_half),
            "method": "nlm-mixed-exact-triangle-closest+3ray-majority-parity",
            "boundary_edges": mesh.boundary_edges, "capped_triangles": mesh.capped_triangles,
        })
        if cfg.verbose:
            print(f"[NLM] training dataset generated in {time.time() - t0:.2f}s", flush=True)
    if cfg.dataset_cache and os.path.exists(val_path):
        try:
            d = load_dataset(val_path)
            meta = d.get("metadata", {})
            if (int(meta.get("samples", -1)) == int(cfg.validation_samples)
                    and int(meta.get("seed", -1)) == int(cfg.seed) + 9173
                    and abs(float(meta.get("root_half", -1)) - float(cfg.root_half)) < 1e-6):
                val_ds = d
        except Exception:
            val_ds = None
    if val_ds is None:
        if cfg.verbose:
            print(f"[NLM] generating validation dataset ({cfg.validation_samples} samples)", flush=True)
        val_ds = generate_dataset(mesh, bvh, samples=max(32, int(cfg.validation_samples)),
                                  seed=int(cfg.seed) + 9173, root_half=cfg.root_half)
        save_dataset(val_ds, val_path, {
            "source": os.path.basename(cfg.input_path), "samples": int(cfg.validation_samples),
            "seed": int(cfg.seed) + 9173, "root_half": float(cfg.root_half),
            "method": "exact-triangle-closest+3ray-majority-parity", "independent": True,
        })

    # 1. Train one neural student per octree LOD against the original SDF.
    if cfg.verbose:
        print(f"[NLM] training {cfg.lod_heads} per-LOD neural SDF students "
              f"(epochs={cfg.student_epochs}, hidden={cfg.student_hidden})", flush=True)
    students, neural_info = train_lod_students(train_ds, val_ds, bvh, cfg)
    if cfg.verbose:
        print(f"[NLM] per-LOD students trained in {neural_info['training_time_sec']:.2f}s", flush=True)
        for m in neural_info["lod_metrics"]:
            print(f"       LOD {m['lod']} depth {m['depth_cutoff']}: "
                  f"student surface RMS {m['validation']['surface_rms']:.5f} "
                  f"max {m['validation']['surface_max']:.5f}", flush=True)

    warm_started = False
    skeleton: Optional[Dict[str, Any]] = None
    skeleton_summary: Dict[str, Any] = {}
    skeleton_files: Dict[str, str] = {}
    if cfg.warm_start_model and os.path.exists(cfg.warm_start_model):
        # Optional warm start from a compact analytical FLDD type-14 prior hierarchy.
        # The per-LOD neural students still train against the original SDF and the
        # distilled artifact is revalidated per LOD before export.
        from .model import load_model_any
        if cfg.verbose:
            print(f"[NLM] warm-starting octree from {cfg.warm_start_model}", flush=True)
        model = load_model_any(cfg.warm_start_model)
        if cfg.warm_start_model.endswith('.nevs') and not os.path.exists(cfg.warm_start_model[:-5] + '.json'):
            raise FileNotFoundError('warm-start .nevs requires sibling full JSON')
        actual_depth = model.max_depth
        max_lods = max(1, min(int(cfg.max_lods), actual_depth + 1))
        model.max_lods = max_lods
        model.lod_depth = (interp_lod_depth_vector(max_lods, actual_depth)
                           if interp_mode else lod_depth_vector(max_lods, actual_depth))
        _finalize_lods_and_bounds(model, model.lod_depth if interp_mode else None)
        root_time = 0.0
        root_info = {"method": "warm_start_prior", "path": cfg.warm_start_model}
        refine_time = 0.0
        refine_info = {"warm_start": True, "nodes": len(model.nodes)}
        if cfg.verbose:
            print(f"[NLM] warm-start hierarchy loaded: {len(model.nodes)} nodes, depth {actual_depth}, {max_lods} LODs", flush=True)
        if evolutionary_skeleton_nlm_mode:
            # Rabbit-skeleton-guided NLM root distillation on top of the evolved octree:
            # construct the detailed articulated skeleton and place all nine basic SDF
            # primitive types around its bones, then jointly refine the skeleton-anchored
            # shapes while retaining and refitting the evolved residual octree.
            if cfg.verbose:
                print(f"[NLM] fitting rabbit-skeleton-anchored NLM LOD-0 analytical root over evolved hierarchy "
                      f"(25 skeleton shapes, all 9 basic primitive types, iters={cfg.root_opt_iters})", flush=True)
            t_root = time.time()
            sk_root_tree, sk_root_info, skeleton = fit_skeleton_root(train_ds, bvh, cfg, rng=rng)
            from .skeleton import save_skeleton
            skeleton_files = save_skeleton(skeleton, cfg.output_dir)
            skeleton_summary = dict(skeleton.get("summary", {}))
            skeleton_summary["skeleton_json"] = os.path.basename(skeleton_files["skeleton_json"])
            skeleton_summary["skeleton_overlay"] = os.path.basename(skeleton_files["skeleton_overlay"])
            sk_root_tree, _ = simplify_tree(sk_root_tree, [], cfg.quant_bits, cfg.effective_quant_bits)
            model.nodes[0].tree = sk_root_tree
            model.nodes[0].kind = 0
            root_time = time.time() - t_root
            root_info = {"method": "nlm_skeleton_anchored_shape_root_on_evolved_warm_start",
                         "warm_start_prior": cfg.warm_start_model,
                         "prior_nodes": int(len(model.nodes)),
                         "root_shape_mode": "skeleton_shapes",
                         "skeleton_summary": skeleton_summary,
                         **(sk_root_info or {})}
            if cfg.verbose:
                print(f"[NLM] skeleton-anchored NLM root fitted in {root_time:.2f}s: "
                      f"{sk_root_info.get('primitive_count', 0)} primitives, "
                      f"types={sk_root_info.get('primitive_type_counts', {})}, "
                      f"joints={sk_root_info.get('skeleton_joint_count', 0)}, "
                      f"bones={sk_root_info.get('skeleton_bone_count', 0)}, "
                      f"k={sk_root_info.get('k', 0):.4f}, loss={sk_root_info.get('loss', 0):.3e}", flush=True)
        elif evolutionary_mixed_nlm_mode:
            # Mixed-shape NLM root distillation on top of the evolved octree: replace the
            # evolved root with a smooth union/subtraction of all nine basic SDF primitive
            # types, each with full non-uniform scale and quaternion rotation, fitted to
            # the original SDF while retaining and refitting the evolved residual octree.
            if cfg.verbose:
                print(f"[NLM] fitting mixed-shape NLM LOD-0 analytical root over evolved hierarchy "
                      f"(all 9 basic primitive types, iters={cfg.root_opt_iters})", flush=True)
            t_root = time.time()
            mixed_root_tree, mixed_root_info = fit_mixed_shape_root(train_ds, bvh, cfg, rng=rng)
            mixed_root_tree, _ = simplify_tree(mixed_root_tree, [], cfg.quant_bits, cfg.effective_quant_bits)
            model.nodes[0].tree = mixed_root_tree
            model.nodes[0].kind = 0
            root_time = time.time() - t_root
            root_info = {"method": "nlm_mixed_shape_root_on_evolved_warm_start",
                         "warm_start_prior": cfg.warm_start_model,
                         "prior_nodes": int(len(model.nodes)),
                         "root_shape_mode": "mixed_shapes",
                         **(mixed_root_info or {})}
            if cfg.verbose:
                print(f"[NLM] mixed-shape NLM root fitted in {root_time:.2f}s: "
                      f"{mixed_root_info.get('primitive_count', 0)} primitives, "
                      f"types={mixed_root_info.get('primitive_type_counts', {})}, "
                      f"k={mixed_root_info.get('k', 0):.4f}, loss={mixed_root_info.get('loss', 0):.3e}", flush=True)
        elif evolutionary_nlm_mode:
            # NLM root distillation on top of the evolved octree: the evolved two-primitive
            # root is replaced by a smoother multi-ellipsoid smooth union fitted to the
            # original SDF, while the evolved octree/residual hierarchy is retained and
            # subsequently refit with all NLM Lipschitz/interpolation constraints.
            if cfg.verbose:
                print(f"[NLM] fitting NLM LOD-0 analytical root over evolved hierarchy "
                      f"(clusters={cfg.root_clusters}, iters={cfg.root_opt_iters})", flush=True)
            t_root = time.time()
            nlm_root_tree, nlm_root_info = greedy_cluster_union(
                train_ds, cfg, k=int(cfg.root_clusters), substrate=0,
                rng=rng, opt_iters=int(cfg.root_opt_iters))
            nlm_root_tree, _ = simplify_tree(nlm_root_tree, [], cfg.quant_bits, cfg.effective_quant_bits)
            model.nodes[0].tree = nlm_root_tree
            model.nodes[0].kind = 0
            root_time = time.time() - t_root
            root_info = {"method": "nlm_cluster_union_on_evolved_warm_start",
                         "warm_start_prior": cfg.warm_start_model,
                         "prior_nodes": int(len(model.nodes)),
                         **(nlm_root_info or {})}
            if cfg.verbose:
                print(f"[NLM] NLM root fitted in {root_time:.2f}s: {root_info}", flush=True)
        ind = Individual(tree=model.nodes[0].tree.copy(), dicts=copy.deepcopy(model.dicts), nodes=copy.deepcopy(model.nodes), generation=0)
        ind.max_model_depth = lambda: actual_depth  # type: ignore[method-assign]
        warm_started = True
    else:
        # 2. Fit the analytical root expression (LOD 0) using deterministic cluster unions.
        if cfg.verbose:
            print(f"[NLM] fitting LOD-0 analytical root (clusters={cfg.root_clusters}, "
                  f"iters={cfg.root_opt_iters})", flush=True)
        t0 = time.time()
        if evolutionary_skeleton_nlm_mode:
            root_tree, root_info, skeleton = fit_skeleton_root(train_ds, bvh, cfg, rng=rng)
            from .skeleton import save_skeleton
            skeleton_files = save_skeleton(skeleton, cfg.output_dir)
            skeleton_summary = dict(skeleton.get("summary", {}))
            skeleton_summary["skeleton_json"] = os.path.basename(skeleton_files["skeleton_json"])
            skeleton_summary["skeleton_overlay"] = os.path.basename(skeleton_files["skeleton_overlay"])
            root_info = {"method": "nlm_skeleton_anchored_shape_root",
                         "root_shape_mode": "skeleton_shapes",
                         "skeleton_summary": skeleton_summary,
                         **(root_info or {})}
        else:
            root_tree, root_info = greedy_cluster_union(train_ds, cfg, k=int(cfg.root_clusters), substrate=0,
                                                        rng=rng, opt_iters=int(cfg.root_opt_iters))
        root_tree, _ = simplify_tree(root_tree, [], cfg.quant_bits, cfg.effective_quant_bits)
        root_time = time.time() - t0
        if cfg.verbose:
            print(f"[NLM] root fitted in {root_time:.2f}s: {root_info.get('method', '')}", flush=True)

        # 3. Distill into an adaptive octree whose split priority is guided by the
        #    per-LOD neural student ensemble. Every leaf still receives an exact
        #    original-SDF local quadratic residual fit.
        ind = Individual(tree=root_tree, dicts=[], nodes=[], generation=0)
        if cfg.verbose:
            print(f"[NLM] distilling into octree (max_nodes={cfg.max_nodes}, "
                  f"target={cfg.error_target}, probes={cfg.adaptive_probe_budget})", flush=True)
        t0 = time.time()
        ref_eval = ReferenceEvaluator(bvh, budget=int(cfg.adaptive_probe_budget))
        added, refine_info = adaptive_refine_ehsc(
            ind, train_ds, cfg, bvh=bvh, ref_eval=ref_eval, rng=rng,
            max_new_nodes=int(cfg.max_nodes) - 1, target_error=float(cfg.error_target),
            neural_field=students,
        )
        refine_time = time.time() - t0
        ind = residual_cleanup(ind, cfg)
        if cfg.verbose:
            print(f"[NLM] distilled octree in {refine_time:.2f}s: +{added} nodes, "
                  f"total {len(ind.nodes)}, probes {refine_info.get('probes_used', 0)}", flush=True)

        # 4. Finalize model, LODs and independent validation metrics.
        model = ind.to_model(cfg)
        actual_depth = model.max_depth
        max_lods = max(1, min(int(cfg.max_lods), actual_depth + 1))
        model.max_lods = max_lods
        model.lod_depth = (interp_lod_depth_vector(max_lods, actual_depth)
                           if interp_mode else lod_depth_vector(max_lods, actual_depth))
        _finalize_lods_and_bounds(model, model.lod_depth if interp_mode else None)
        ind.max_model_depth = lambda: actual_depth  # keep to_model consistent if re-exported
        ind.tree = model.nodes[0].tree
        ind.nodes = model.nodes
        ind.dicts = model.dicts

    if lipschitz_mode and getattr(cfg, "blend_delta", None) is not None:
        model.blend_delta = float(cfg.blend_delta)
    if lipschitz_mode:
        # Respect the configured spatial blend mode explicitly: a warm-started
        # Lipschitz model carries linear_blend=True, which must not leak into the
        # interpolation-aware smoothstep schedule.
        model.linear_blend = bool(getattr(cfg, "lipschitz_linear_blend", False))
    lipschitz_root_info: Dict[str, Any] = {}
    if lipschitz_mode and bool(getattr(cfg, "lipschitz_root_ellipsoid", True)):
        try:
            probe = np.vstack([np.asarray(train_ds["pos"], dtype=np.float64),
                               np.asarray(val_ds["pos"], dtype=np.float64)])
            rng_probe = np.random.default_rng(int(cfg.seed) + 5151)
            probe = np.vstack([probe, rng_probe.uniform(-float(cfg.root_half), float(cfg.root_half),
                                                        size=(max(400, min(4000, len(probe))), 3))])
            lipschitz_root_info = apply_conservative_root_lipschitz(model, probe)
            if cfg.verbose:
                rg = lipschitz_root_info.get("root_gradient", {})
                print(f"[NLM+L] conservative 1-Lipschitz root: {lipschitz_root_info.get('flagged', 0)} ellipsoids, "
                      f"root grad max {rg.get('grad_norm_max', 0):.4f} p99 {rg.get('grad_norm_p99', 0):.4f}", flush=True)
        except Exception as exc:
            lipschitz_root_info = {"applied": False, "reason": str(exc)}

    interp_before_metrics: Dict[str, Any] = {}
    interp_after_metrics: Dict[str, Any] = {}
    if interp_mode:
        interp_before_metrics = evaluate_interpolation_metrics(
            model, val_ds, cfg, eval_alphas=max(3, int(getattr(cfg, "interp_eval_alphas", 9))),
            include_endpoints=False)
        if cfg.verbose:
            print(f"[NLM+L+I] interpolation validation before refit: mean surface RMS "
                  f"{interp_before_metrics.get('mean_surface_rms', 0.0):.6f}, mean SDF RMS "
                  f"{interp_before_metrics.get('mean_sdf_rms', 0.0):.6f}", flush=True)

    normal_refit_info: Dict[str, Any] = {}
    normal_refit_time = 0.0
    if lipschitz_mode:
        if cfg.verbose:
            print(f"[NLM+L{' +I' if interp_mode else ''}] Lipschitz-constrained hierarchy refit "
                  f"(lipschitz weight={cfg.lipschitz_refit_weight}, cap={cfg.lipschitz_cap}, "
                  f"blend delta={model.blend_delta:.2f}, linear blend={bool(model.linear_blend)})"
                  + (f", interpolation weight={cfg.interp_refit_weight}, endpoint weight={cfg.interp_endpoint_weight}, "
                     f"passes={int(cfg.interp_refit_passes)}, LOD cutoffs={list(model.lod_depth)}" if interp_mode else ""),
                  flush=True)
        normal_refit_info = lipschitz_refit_leaves(model, bvh, cfg, verbose=cfg.verbose)
        normal_refit_time = float(normal_refit_info.get("seconds", 0.0))
        rscale = float(getattr(cfg, "lipschitz_residual_scale", 1.0))
        if abs(rscale - 1.0) > 1e-9:
            for nd in model.nodes:
                if nd.kind == 2 and nd.tree is not None and isinstance(nd.tree.root, PolyNode):
                    nd.tree.root.coeffs = np.asarray(nd.tree.root.coeffs, dtype=np.float64) * rscale
            normal_refit_info["residual_scale"] = rscale
        _finalize_lods_and_bounds(model, list(model.lod_depth) if interp_mode else None)
    elif normal_mode:
        if cfg.verbose:
            print(f"[NLM+] refining leaf polynomials with normal-vector constraints "
                  f"(weight={cfg.normal_refit_weight}, ridge={cfg.normal_refit_ridge})", flush=True)
        normal_refit_info = normal_aware_refit_leaves(model, bvh, cfg, verbose=cfg.verbose)
        normal_refit_time = float(normal_refit_info.get("seconds", 0.0))
        _finalize_lods_and_bounds(model, list(model.lod_depth) if interp_mode else None)
    if interp_mode:
        interp_after_metrics = evaluate_interpolation_metrics(
            model, val_ds, cfg, eval_alphas=max(3, int(getattr(cfg, "interp_eval_alphas", 9))),
            include_endpoints=False)
        if cfg.verbose:
            print(f"[NLM+L+I] interpolation validation after refit: mean surface RMS "
                  f"{interp_after_metrics.get('mean_surface_rms', 0.0):.6f}, mean SDF RMS "
                  f"{interp_after_metrics.get('mean_sdf_rms', 0.0):.6f} "
                  f"(delta {interp_before_metrics.get('mean_surface_rms', 0.0) - interp_after_metrics.get('mean_surface_rms', 0.0):+.6f})",
                  flush=True)

    t0 = time.time()
    # Deterministic Lipschitz audit set: validation samples + random volume probes.
    audit_pts = np.asarray(val_ds["pos"], dtype=np.float64)
    if lipschitz_mode:
        rng_audit = np.random.default_rng(int(cfg.seed) + 8181)
        n_aud = max(64, int(getattr(cfg, "lipschitz_audit_volume_samples", 1200)))
        audit_pts = np.vstack([audit_pts, rng_audit.uniform(-float(cfg.root_half), float(cfg.root_half), size=(n_aud, 3))])
    lod_metrics: List[Dict[str, Any]] = []
    lip_audit_by_lod: Dict[int, Dict[str, Any]] = {}
    for l in range(max_lods):
        cutoff = int(model.lod_depth[l])
        vm = evaluate_model_ehsc(model, val_ds, cfg, compute_normal=True, lod=l, normal_samples=48)
        tm = evaluate_model_ehsc(model, train_ds, cfg, compute_normal=False, lod=l, normal_samples=24)
        lip_m = evaluate_lipschitz_metrics(model, audit_pts, lod=l) if lipschitz_mode else {}
        # Neural student vs distilled model agreement at this LOD.
        vpos = np.asarray(val_ds["pos"], dtype=np.float64)
        mpred = model.evaluate(vpos, lod=l, terms=2)
        spred = students.sdf(vpos, lod=min(l, len(students.heads) - 1))
        vref = np.asarray(val_ds["ref"], dtype=np.float64)
        vprox = np.asarray(val_ds.get("proximity", np.abs(vref)), dtype=np.float64)
        smask = vprox <= max(0.03, 0.06 * cfg.root_half)
        if np.count_nonzero(smask) < 8:
            smask = np.ones(len(vref), dtype=bool)
        vs_student = float(np.sqrt(np.mean((mpred[smask] - spred[smask]) ** 2))) if np.any(smask) else 0.0
        lod_metrics.append({
            "lod": l, "depth_cutoff": cutoff,
            "nodes": int(sum(1 for n in model.nodes if n.depth <= cutoff)),
            "sdf_rms": float(vm["sdf_rms"]), "sdf_max": float(vm["sdf_max"]),
            "surface_rms": float(vm["surface_rms"]), "surface_max": float(vm["surface_max"]),
            "normal_mean_deg": float(vm["normal_mean_deg"]), "gradDev": float(vm["gradDev"]),
            "sign_mismatch_rate": float(vm.get("sign_mismatch", vm.get("sign_mismatch_rate", 0.0))),
            "train_sdf_rms": float(tm["sdf_rms"]),
            "model_vs_student_surface_rms": vs_student,
            "student_surface_rms": float(neural_info["lod_metrics"][min(l, len(neural_info["lod_metrics"]) - 1)]["validation"]["surface_rms"]),
            "student_sdf_rms": float(neural_info["lod_metrics"][min(l, len(neural_info["lod_metrics"]) - 1)]["validation"]["sdf_rms"]),
        })
        if lipschitz_mode:
            lod_metrics[-1]["lipschitz"] = lip_m
            lip_audit_by_lod[l] = lip_m
    eval_time = time.time() - t0
    lip_global_max = max((v.get("grad_norm_max", 0.0) for v in lip_audit_by_lod.values()), default=1.0) if lipschitz_mode else 0.0
    lip_global_p99 = max((v.get("grad_norm_p99", 0.0) for v in lip_audit_by_lod.values()), default=0.0) if lipschitz_mode else 0.0
    lip_global_dev = float(np.mean([v.get("grad_mean_abs_dev", 0.0) for v in lip_audit_by_lod.values()])) if lipschitz_mode else 0.0
    lip_violation = max((v.get("lipschitz_violation_frac", 0.0) for v in lip_audit_by_lod.values()), default=0.0) if lipschitz_mode else 0.0
    interp_lip_metrics: Dict[str, Any] = {}
    if interp_mode:
        interp_lip_metrics = evaluate_interpolation_lipschitz_metrics(
            model, audit_pts, alphas=_interp_alpha_grid(3, include_endpoints=False),
            h=1e-3, threshold=1.05)
        lip_global_max = max(float(lip_global_max), float(interp_lip_metrics.get("grad_norm_max", 0.0)))
        lip_global_p99 = max(float(lip_global_p99), float(interp_lip_metrics.get("grad_norm_p99", 0.0)))
        lip_violation = max(float(lip_violation), float(interp_lip_metrics.get("lipschitz_violation_frac", 0.0)))
    if lipschitz_mode:
        # Honest runtime Lipschitz bound: descriptor lip >= 1 and never below the audited max
        # (including octree blending, continuous LOD interpolation and the residual safety scale).
        lip_runtime = max(1.0, float(lip_global_max) * 1.03)
        for nd in model.nodes:
            nd.lip = lip_runtime

    exact_sizes = exact_model_sizes(model)
    # Validate structural integrity with the same lower-level compiler check used by exports.
    model_ok = model.compile_fldd()
    if not model_ok:
        raise RuntimeError("NLM model produced an empty FLDD payload")

    # Root and node statistics.
    root_metrics = evaluate_model_ehsc(model, val_ds, cfg, compute_normal=False, lod=0, normal_samples=12)
    final_validation = lod_metrics[-1] if lod_metrics else {}
    student_avg_surface = float(np.mean([m["validation"]["surface_rms"] for m in neural_info["lod_metrics"]]))
    guidance_delta = float(max(0.0, neural_info["lod_metrics"][0]["validation"]["surface_rms"] - final_validation.get("surface_rms", 0.0)))
    total_params = int(sum(sum(int(np.asarray(w).size) for w in h.W) + sum(int(np.asarray(b).size) for b in h.b)
                           for h in students.heads))
    n_nodes = len(model.nodes)
    n_leaves = int(sum(1 for n in model.nodes if n.first_child < 0))
    n_subdiv = n_nodes - n_leaves
    n_instr = int(sum(1 for _ in model.compile_fldd()))
    # Compute instruction count from FLDD header word 9 when available (compile_fldd is validated).
    try:
        words = model.compile_fldd()
        n_instr = int(words[9]); n_prims = int(words[8]) if False else int(sum(
            1 for i in range(int(words[9])) if (words[int(words[2]) + i * 4] & 0xFF) == 0))
    except Exception:
        n_instr = 0; n_prims = int(root_metrics.get("primitives", 0))
    training_time = time.time() - t_start
    root_shape_mode = ("skeleton_shapes" if evolutionary_skeleton_nlm_mode else
                       ("mixed_shapes" if evolutionary_mixed_nlm_mode else
                        ("ellipsoids" if evolutionary_nlm_mode else "")))
    root_primitive_types = (list(root_info.get("primitive_types", []) or [])
                            if (evolutionary_skeleton_nlm_mode or evolutionary_mixed_nlm_mode) else [])
    root_uses_scale_rotation = bool(evolutionary_skeleton_nlm_mode or evolutionary_mixed_nlm_mode)
    interp_metadata: Dict[str, Any] = {}
    if interp_mode:
        interp_metadata = _safe_json_metadata({
            "mode": True,
            "studentWeight": float(getattr(cfg, "interp_weight", 0.0)),
            "studentEpochs": int(getattr(cfg, "interp_epochs", 0)),
            "studentLr": float(getattr(cfg, "interp_lr", 0.0)),
            "alphas": _interp_alpha_grid(int(getattr(cfg, "interp_alphas", 5))),
            "refitWeight": float(getattr(cfg, "interp_refit_weight", 0.0)),
            "endpointWeight": float(getattr(cfg, "interp_endpoint_weight", 0.0)),
            "refitPasses": int(getattr(cfg, "interp_refit_passes", 1)),
            "evalAlphas": _interp_alpha_grid(max(3, int(getattr(cfg, "interp_eval_alphas", 9))), include_endpoints=False),
            "beforeRefit": interp_before_metrics,
            "afterRefit": interp_after_metrics,
            "meanSurfaceRmsBefore": float(interp_before_metrics.get("mean_surface_rms", 0.0)),
            "meanSurfaceRmsAfter": float(interp_after_metrics.get("mean_surface_rms", 0.0)),
            "surfaceRmsImprovement": float(interp_before_metrics.get("mean_surface_rms", 0.0) - interp_after_metrics.get("mean_surface_rms", 0.0)),
            "meanSdfRmsBefore": float(interp_before_metrics.get("mean_sdf_rms", 0.0)),
            "meanSdfRmsAfter": float(interp_after_metrics.get("mean_sdf_rms", 0.0)),
            "sdfRmsImprovement": float(interp_before_metrics.get("mean_sdf_rms", 0.0) - interp_after_metrics.get("mean_sdf_rms", 0.0)),
            "maxSurfaceMaxBefore": float(interp_before_metrics.get("max_surface_max", 0.0)),
            "maxSurfaceMaxAfter": float(interp_after_metrics.get("max_surface_max", 0.0)),
            "lodCutoffs": [int(x) for x in model.lod_depth],
            "spatialBlend": "linear" if bool(getattr(model, "linear_blend", False)) else "smoothstep",
            "baseModel": "neural_evolutionary" if evolutionary_nlm_mode else "neural_lod_mimic_lipschitz",
            "rootShapeMode": root_shape_mode,
            "allNlmTechniques": bool(evolutionary_nlm_mode),
            "studentMetrics": neural_info.get("interp_metrics", {}),
            "lipschitzAudit": interp_lip_metrics,
            "runtime": "continuous linear blend of adjacent FLDD type-14 analytical fields (no runtime neural inference)",
        })

    metadata_block = {
        "project": algorithm_label,
        "version": "1.0",
        "strategy": strategy_label,
        "algorithm": algorithm_label,
        "profile": "balanced",
        "selection": "balanced",
        "coordinate_system": "normalized-y-up",
        "reference_method": "exact-triangle-closest+3ray-majority-parity",
        "quant_bits": int(cfg.quant_bits),
        "root_half": float(cfg.root_half),
        "max_lods": int(max_lods),
        "lod_depth": [int(x) for x in model.lod_depth],
        "metrics": _safe_json_metadata({**final_validation, **exact_sizes,
                                         "nodes": n_nodes, "leaves": n_leaves,
                                         "subdivided": n_subdiv, "primitives": n_prims,
                                         "instructions": n_instr}),
        "validation": _safe_json_metadata(final_validation),
        "exact_serialized_bytes": int(exact_sizes["core_bytes"]),
        "candidate_count": int(n_nodes),
        "pareto_count": 1,
        "generations_completed": int(cfg.student_epochs),
        "population_size": int(max_lods),
        "training_time_sec": float(training_time),
        "neural_guidance_delta": guidance_delta,
        "error_map_max": float(max((n.empirical_error for n in model.nodes), default=0.0)),
        "evolutionaryNlmMode": bool(evolutionary_nlm_mode),
        "evolutionaryMixedNlmMode": bool(evolutionary_mixed_nlm_mode),
        "evolutionarySkeletonNlmMode": bool(evolutionary_skeleton_nlm_mode),
        "rootShapeMode": root_shape_mode,
        "rootPrimitiveTypes": root_primitive_types,
        "rootUsesScaleRotation": root_uses_scale_rotation,
        "baseModel": "neural_evolutionary" if evolutionary_nlm_mode else "",
        "neural_lod_mimic": _safe_json_metadata({
            "method": ("Neural Evolutionary warm-started hierarchy with a rabbit-skeleton-anchored LOD-0 root (detailed 69-joint/68-bone skeleton with a 19-vertebra vertebral column, five rib pairs, head/ear/forelimb/hindlimb/tail chains and stored head/shoulder/elbow/wrist/hip/knee/hock pose rotations; 25 shapes placed around bones using all nine basic SDF primitive types with per-primitive non-uniform scale and quaternion rotations), plus all NLM techniques (normal-aware per-LOD students, 1-Lipschitz/eikonal constraints, conservative root projection, interpolation-aware multi-pass refit, smoothstep blending and audited descriptor lip)"
                       if evolutionary_skeleton_nlm_mode else
                       ("Neural Evolutionary warm-started hierarchy with a mixed-shape LOD-0 root using all nine basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with per-primitive non-uniform scale and quaternion rotations, plus all NLM techniques (normal-aware per-LOD students, 1-Lipschitz/eikonal constraints, conservative root projection, interpolation-aware multi-pass refit, smoothstep blending and audited descriptor lip)"
                       if evolutionary_mixed_nlm_mode else
                       ("Neural Evolutionary warm-started hierarchy with all NLM techniques (normal-aware per-LOD students, 1-Lipschitz/eikonal constraints, conservative root projection, interpolation-aware multi-pass refit, smoothstep blending and audited descriptor lip)"
                       if evolutionary_nlm_mode else
                       ("Interpolation-aware Lipschitz-constrained normal-aware per-octree-LOD neural SDF distillation"
                        if interp_mode else ("Lipschitz-constrained normal-aware per-octree-LOD neural SDF distillation"
                                             if lipschitz_mode else "per-octree-LOD neural SDF distillation"))))),
            "student_ensemble": neural_info,
            "lod_metrics": lod_metrics,
            "root_fit": root_info,
            "root_time_sec": root_time,
            "refinement": refine_info,
            "refinement_time_sec": refine_time,
            "evaluation_time_sec": eval_time,
            "student_parameter_count": total_params,
            "student_average_surface_rms": student_avg_surface,
            "student_average_normal_deg": float(np.mean([m["validation"].get("normal_mean_deg", 0.0)
                                                          for m in neural_info["lod_metrics"]])) if neural_info["lod_metrics"] else 0.0,
            "normalAware": bool(normal_mode),
            "normalLossWeight": float(getattr(cfg, "normal_loss_weight", 0.0)),
            "normalRefit": normal_refit_info,
            "normalRefitTimeSec": float(normal_refit_time),
            "lipschitz": _safe_json_metadata({
                "mode": bool(lipschitz_mode),
                "lossWeight": float(getattr(cfg, "lipschitz_loss_weight", 0.0)),
                "eikonalWeight": float(getattr(cfg, "lipschitz_eikonal_weight", 0.0)),
                "normalUnitWeight": float(getattr(cfg, "normal_unit_weight", 0.0)),
                "cap": float(getattr(cfg, "lipschitz_cap", 1.0)),
                "refitWeight": float(getattr(cfg, "lipschitz_refit_weight", 0.0)),
                "refitIterations": int(getattr(cfg, "lipschitz_refit_iters", 4)),
                "domainSamples": int(getattr(cfg, "lipschitz_domain_samples", 0)),
                "domainWeight": float(getattr(cfg, "lipschitz_domain_weight", 0.85)),
                "latticeSamples": bool(getattr(cfg, "lipschitz_lattice_samples", True)),
                "latticeRadius": float(getattr(cfg, "lipschitz_lattice_radius", 0.95)),
                "residualWindow": bool(getattr(cfg, "lipschitz_residual_window", False)),
                "residualScale": float(getattr(cfg, "lipschitz_residual_scale", 1.0)),
                "blendDelta": float(model.blend_delta),
                "linearBlend": bool(getattr(model, "linear_blend", False)),
                "rootProjection": lipschitz_root_info,
                "audit": lip_audit_by_lod,
                "finestGradMax": float(lip_global_max),
                "finestGradP99": float(lip_global_p99),
                "finestGradMeanAbsDev": float(lip_global_dev),
                "violationFraction": float(lip_violation),
                "runtimeDescriptorLip": float(max(1.0, lip_global_max * 1.01)) if lipschitz_mode else 1.0,
                "conditionSatisfied": bool(lip_global_max <= 1.05) if lipschitz_mode else False,
                "descriptorCoversEmpirical": bool(lip_runtime >= lip_global_max - 1e-9) if lipschitz_mode else True,
            }) if lipschitz_mode else {},
            "warm_start": cfg.warm_start_model if warm_started else "",
            "interpolationMode": bool(interp_mode),
            "interpolationMeanSurfaceRms": float(interp_after_metrics.get("mean_surface_rms", 0.0)) if interp_mode else 0.0,
            "guidance": (
                "neural-evolutionary hierarchy warm start + rabbit-skeleton-anchored LOD-0 root (detailed 19-vertebra vertebral column, rib pairs, rotated head/arms/legs, ears and tail; 25 shapes placed around bones using all nine basic SDF primitive types with scale and rotation) + all NLM techniques: adjacent-LOD interpolation-aware 1-Lipschitz/correct-SDF constrained per-LOD students, conservative 1-Lipschitz root projection, smoothstep spatial blending and multi-pass Lipschitz-guarded normal+endpoint+interpolation residual fits"
                if evolutionary_skeleton_nlm_mode else
                "neural-evolutionary hierarchy warm start + mixed-shape LOD-0 root (all nine basic SDF primitive types with scale and rotation) + all NLM techniques: adjacent-LOD interpolation-aware 1-Lipschitz/correct-SDF constrained per-LOD students, conservative 1-Lipschitz root projection, smoothstep spatial blending and multi-pass Lipschitz-guarded normal+endpoint+interpolation residual fits"
                if evolutionary_mixed_nlm_mode else
                "neural-evolutionary hierarchy warm start + all NLM techniques: adjacent-LOD interpolation-aware 1-Lipschitz/correct-SDF constrained per-LOD students, conservative 1-Lipschitz root projection, smoothstep spatial blending and multi-pass Lipschitz-guarded normal+endpoint+interpolation residual fits"
                if evolutionary_nlm_mode else
                "adjacent-LOD interpolation-aware 1-Lipschitz/correct-SDF constrained per-LOD students, conservative 1-Lipschitz ellipsoid LOD-0 root and multi-pass Lipschitz-guarded normal+endpoint+interpolation residual fits"
                if interp_mode else
                "1-Lipschitz/correct-SDF constrained per-LOD students, conservative 1-Lipschitz ellipsoid LOD-0 root and Lipschitz-guarded normal-aware original-SDF leaf fits"
                if lipschitz_mode else
                "per-LOD student disagreement prioritizes octree splits; leaves are normal-constrained original-SDF quadratic fits"
                if normal_mode else
                "per-LOD student disagreement prioritizes octree splits; leaves are exact-SDF local quadratic fits"
            ),
            "runtime": "FLDD type 14 analytical hierarchy (no runtime neural inference)",
        }),
        "interpolationMode": bool(interp_mode),
        "interpolation": interp_metadata,
        "pareto_objectives": ["core_bytes", "sdf_rms", "surface_max", "surface_rms", "normal_mean_deg", "nodes"],
        "objective_names": ["core_bytes", "sdf_rms", "surface_max", "surface_rms", "normal_mean_deg", "nodes"],
        "limitations": (
            "Neural-evolutionary hierarchy warm start, rabbit-skeleton construction (69 joints, 68 bones, 19-vertebra vertebral column, five rib pairs, rotated head/arms/legs) with 25 skeleton-anchored shapes using all nine basic SDF primitive types, skeleton-anchored root fitting (non-uniform scale and quaternion rotations within a bounded bone anchor radius) and all NLM techniques (adjacent-LOD blend loss, 1-Lipschitz/eikonal student regularization, multi-pass Lipschitz-constrained endpoint+interpolation residual refits, conservative root projection, smoothstep spatial blending and conservative descriptor lip) are training-time; runtime executes compact analytical FLDD type-14 instructions only and blends adjacent LOD fields linearly without neural inference. The skeleton overlay is rendered as a CPU post-process projection over the runtime frames for visualization. Lipschitz constraints and continuous interpolation errors are enforced/audited empirically on dense surface, near-surface and volume samples; conservative error bounds remain empirical/local."
            if evolutionary_skeleton_nlm_mode else
            "Neural-evolutionary hierarchy warm start, mixed-shape LOD-0 root fitting (all nine basic SDF primitive types with non-uniform scale and quaternion rotations) and all NLM techniques (adjacent-LOD blend loss, 1-Lipschitz/eikonal student regularization, multi-pass Lipschitz-constrained endpoint+interpolation residual refits, conservative root projection, smoothstep spatial blending and conservative descriptor lip) are training-time; runtime executes compact analytical FLDD type-14 instructions only and blends adjacent LOD fields linearly without neural inference. Lipschitz constraints and continuous interpolation errors are enforced/audited empirically on dense surface, near-surface and volume samples; conservative error bounds remain empirical/local."
            if evolutionary_mixed_nlm_mode else
            "Neural-evolutionary hierarchy warm start and all NLM techniques (adjacent-LOD blend loss, 1-Lipschitz/eikonal student regularization, multi-pass Lipschitz-constrained endpoint+interpolation residual refits, conservative root projection, smoothstep spatial blending and conservative descriptor lip) are training-time; runtime executes compact analytical FLDD type-14 local polynomials only and blends adjacent LOD fields linearly without neural inference. Lipschitz constraints and continuous interpolation errors are enforced/audited empirically on dense surface, near-surface and volume samples; conservative error bounds remain empirical/local."
            if evolutionary_nlm_mode else
            "Interpolation-aware adjacent-LOD blend loss, 1-Lipschitz/eikonal student regularization, multi-pass Lipschitz-constrained endpoint+interpolation leaf refits and conservative ellipsoid root projection are training-time; runtime executes compact analytical FLDD type-14 local polynomials only and blends adjacent LOD fields linearly without neural inference. Lipschitz constraints and continuous interpolation errors are enforced/audited empirically on dense surface, near-surface and volume samples; conservative error bounds remain empirical/local."
            if interp_mode else
            "1-Lipschitz/eikonal student regularization, Lipschitz-constrained leaf refits and conservative ellipsoid root projection are training-time; runtime executes compact analytical FLDD type-14 local polynomials only. Lipschitz constraint is enforced/audited empirically on dense surface, near-surface and volume samples; conservative error bounds remain empirical/local."
            if lipschitz_mode else
            "Per-LOD neural students (with auxiliary normal head) and leaf normal-constrained refinement are training-time only; runtime executes compact analytical FLDD type-14 local polynomials only. Conservative bounds are empirical/local."
            if normal_mode else
            "Per-LOD neural students are training-time teachers; runtime executes compact analytical FLDD type-14 local polynomials only. Conservative bounds are empirical/local."
        ),
    }
    if skeleton_summary:
        metadata_block["skeletonSummary"] = _safe_json_metadata(skeleton_summary)
    if normal_mode:
        metadata_block["normalRefit"] = normal_refit_info
        metadata_block["normalLossWeight"] = float(getattr(cfg, "normal_loss_weight", 0.0))
        metadata_block["normalRefitWeight"] = float(getattr(cfg, "normal_refit_weight", 0.15))
    if lipschitz_mode:
        metadata_block["lipschitzMode"] = True
        metadata_block["lipschitz"] = _safe_json_metadata({
            "lossWeight": float(getattr(cfg, "lipschitz_loss_weight", 0.0)),
            "eikonalWeight": float(getattr(cfg, "lipschitz_eikonal_weight", 0.0)),
            "normalUnitWeight": float(getattr(cfg, "normal_unit_weight", 0.0)),
            "cap": float(getattr(cfg, "lipschitz_cap", 1.0)),
            "refitWeight": float(getattr(cfg, "lipschitz_refit_weight", 0.0)),
            "refitIterations": int(getattr(cfg, "lipschitz_refit_iters", 4)),
            "domainSamples": int(getattr(cfg, "lipschitz_domain_samples", 0)),
            "domainWeight": float(getattr(cfg, "lipschitz_domain_weight", 0.85)),
            "latticeSamples": bool(getattr(cfg, "lipschitz_lattice_samples", True)),
            "latticeRadius": float(getattr(cfg, "lipschitz_lattice_radius", 0.95)),
            "residualWindow": bool(getattr(cfg, "lipschitz_residual_window", False)),
            "residualScale": float(getattr(cfg, "lipschitz_residual_scale", 1.0)),
            "blendDelta": float(model.blend_delta),
            "linearBlend": bool(getattr(model, "linear_blend", False)),
            "rootProjection": lipschitz_root_info,
            "gradMax": float(lip_global_max),
            "gradP99": float(lip_global_p99),
            "gradMeanAbsDev": float(lip_global_dev),
            "violationFraction": float(lip_violation),
            "audit": lip_audit_by_lod,
            "interpolationAudit": interp_lip_metrics if interp_mode else {},
            "conditionSatisfied": bool(lip_global_max <= 1.05),
            "descriptorCoversEmpirical": bool(lip_runtime >= lip_global_max - 1e-9),
        })
    model.metadata = _safe_json_metadata(metadata_block)
    model.write_nevs(os.path.join(cfg.output_dir, "model.nevs"))
    model.write_json(os.path.join(cfg.output_dir, "model.json"), model.metadata)

    # Standalone progressive LOD artifacts for inspection/reporting.
    lod_dir = os.path.join(cfg.output_dir, "lods"); os.makedirs(lod_dir, exist_ok=True)
    exported_lods = []
    for l in range(max_lods):
        cutoff = int(model.lod_depth[l])
        lm_ind = prune_to_depth(ind, cutoff, cfg)
        lm = lm_ind.to_model(cfg) if hasattr(lm_ind, "to_model") else model.copy()
        _finalize_lods_and_bounds(lm)
        lm.max_lods = 1; lm.lod_depth = [cutoff]
        lm.metadata = dict(model.metadata)
        lm.metadata["lod"] = l; lm.metadata["depth_cutoff"] = cutoff; lm.metadata["selection"] = "balanced"
        lm.write_nevs(os.path.join(lod_dir, f"lod{l}.nevs"))
        lm.write_json(os.path.join(lod_dir, f"lod{l}.json"), lm.metadata)
        exported_lods.append({"lod": l, "depth_cutoff": cutoff,
                              "nevs": os.path.join(lod_dir, f"lod{l}.nevs"),
                              "json": os.path.join(lod_dir, f"lod{l}.json")})

    lipschitz_summary_value = _safe_json_metadata({
        "mode": bool(lipschitz_mode),
        "lossWeight": float(getattr(cfg, "lipschitz_loss_weight", 0.0)),
        "eikonalWeight": float(getattr(cfg, "lipschitz_eikonal_weight", 0.0)),
        "normalUnitWeight": float(getattr(cfg, "normal_unit_weight", 0.0)),
        "cap": float(getattr(cfg, "lipschitz_cap", 1.0)),
        "refitWeight": float(getattr(cfg, "lipschitz_refit_weight", 0.0)),
        "refitIterations": int(getattr(cfg, "lipschitz_refit_iters", 6)),
        "domainSamples": int(getattr(cfg, "lipschitz_domain_samples", 0)),
        "domainWeight": float(getattr(cfg, "lipschitz_domain_weight", 0.85)),
        "latticeSamples": bool(getattr(cfg, "lipschitz_lattice_samples", True)),
        "latticeRadius": float(getattr(cfg, "lipschitz_lattice_radius", 0.95)),
        "residualWindow": bool(getattr(cfg, "lipschitz_residual_window", False)),
        "residualScale": float(getattr(cfg, "lipschitz_residual_scale", 1.0)),
        "blendDelta": float(model.blend_delta),
        "linearBlend": bool(getattr(model, "linear_blend", False)),
        "rootProjection": lipschitz_root_info,
        "audit": lip_audit_by_lod,
        "gradMax": float(lip_global_max),
        "gradP99": float(lip_global_p99),
        "gradMeanAbsDev": float(lip_global_dev),
        "violationFraction": float(lip_violation),
        "runtimeDescriptorLip": float(max(1.0, lip_global_max * 1.03)),
        "interpolationAudit": interp_lip_metrics if interp_mode else {},
        "conditionSatisfied": bool(lip_global_max <= 1.05),
        "descriptorCoversEmpirical": bool(lip_runtime >= lip_global_max - 1e-9),
    }) if lipschitz_mode else {}
    summary = _safe_json_metadata({
        "project": algorithm_label, "version": "1.0", "strategy": strategy_label,
        "algorithm": algorithm_label, "selection": "balanced", "profile": "balanced",
        "candidates": int(n_nodes), "pareto_count": 1,
        "generations_completed": int(cfg.student_epochs), "population_size": int(max_lods),
        "training_time_sec": float(training_time), "seed": int(cfg.seed),
        "timings": {"mesh_bvh": mesh_time, "student_training": neural_info["training_time_sec"],
                    "root_fit": root_time, "distillation": refine_time,
                    "normal_refit": normal_refit_time, "evaluation": eval_time},
        "neural_guidance_delta": guidance_delta,
        "neural": neural_info,
        "method": {
            "name": method_label,
            "description": (
                "Warm-start from the neural-evolutionary analytical hierarchy, construct a detailed articulated rabbit skeleton (19-vertebra vertebral column, five rib pairs, skull/jaw/snout, two 3-joint ears, forelimbs, hindlimbs and tail, with stored head, shoulder/elbow/wrist and hip/knee/hock pose rotations), place 25 shapes around its bones using all nine basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with non-uniform scale and quaternion rotations, jointly refine the skeleton-anchored LOD-0 root within bounded bone-anchor offsets, retain and refit the evolved octree with all NLM techniques (normal-aware 1-Lipschitz/eikonal per-LOD students, coupled adjacent-LOD interpolation fine-tuning, conservative 1-Lipschitz root projection, smoothstep C1 spatial blending and multi-pass endpoint/interpolation Lipschitz-hinge residual refits), and serialize the skeleton JSON + overlay for render/video visualization."
                if evolutionary_skeleton_nlm_mode else
                "Warm-start from the neural-evolutionary analytical hierarchy, fit a mixed-shape LOD-0 root using all nine basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with deterministic optimization of non-uniform scales and quaternion rotations to capture sharp features, retain and refit the evolved octree with all NLM techniques: normal-aware 1-Lipschitz/eikonal per-LOD students, coupled adjacent-LOD interpolation fine-tuning, conservative 1-Lipschitz root projection, smoothstep C1 spatial blending, and multi-pass endpoint/interpolation Lipschitz-hinge residual refits on dense surface, near-surface and domain samples."
                if evolutionary_mixed_nlm_mode else
                "Warm-start from the neural-evolutionary analytical hierarchy, distill an NLM multi-ellipsoid LOD-0 root while retaining the evolved octree, train normal-aware 1-Lipschitz/eikonal per-LOD students with coupled adjacent-LOD interpolation fine-tuning, project the root to conservative 1-Lipschitz bounds, switch to smoothstep C1 spatial blending, and refit internal/leaf quadratic residuals over multiple passes with value+normal+Lipschitz-hinge endpoint and continuous LOD interpolation blend constraints on dense surface, near-surface and domain samples."
                if evolutionary_nlm_mode else
                "Extend the Lipschitz-constrained normal-aware per-LOD neural students with a coupled adjacent-LOD linear interpolation blend loss, project the LOD-0 root to 1-Lipschitz conservative ellipsoid bounds, then refit internal/leaf quadratic residuals over multiple passes with value+normal+Lipschitz-hinge endpoint and continuous LOD interpolation blend constraints on dense surface, near-surface and domain samples."
                if interp_mode else
                "Train one neural student per octree LOD on the original SDF with an auxiliary normal head plus analytic 1-Lipschitz/eikonal input-gradient regularization, project the LOD-0 root to 1-Lipschitz conservative ellipsoid bounds, then refit leaf quadratic residuals with value+normal+Lipschitz hinge constraints on dense surface, near-surface and domain samples."
                if lipschitz_mode else
                "Train one neural student per octree LOD on the original SDF with an auxiliary normal-vector head, distill into FLDD type-14 analytical octree residuals, then refine leaf polynomials with normal-constrained fits."
                if normal_mode else
                "Train one neural student per octree LOD on the original SDF, then distill into FLDD type-14 analytical octree residuals guided by per-LOD student disagreement."
            ),
            "student_objective": ("weighted original-SDF MSE + auxiliary normal-vector MSE + analytic 1-Lipschitz/eikonal input-gradient regularization + adjacent-LOD linear interpolation blend MSE (gradient norm = 1 surface, <= 1 globally) with conservative root and multi-pass interpolation-aware Lipschitz-guarded residual refinement"
                                  if interp_mode else
                                  ("weighted original-SDF MSE + auxiliary normal-vector MSE + analytic 1-Lipschitz/eikonal input-gradient regularization (gradient norm = 1 surface, <= 1 globally) with conservative root and Lipschitz-guarded normal leaf refinement"
                                   if lipschitz_mode else ("weighted original-SDF MSE + auxiliary normal-vector MSE with balanced solid mass, LOD-progressive near-surface weighting and normal-constrained leaf refinement"
                                                           if normal_mode else
                                                           "weighted original-SDF MSE with balanced solid mass and LOD-progressive near-surface weighting"))),
            "runtime": "analytical FLDD type 14 (no neural inference at runtime)",
            "max_depth": int(actual_depth), "max_lods": int(max_lods),
            "max_nodes": int(cfg.max_nodes), "probe_budget": int(cfg.adaptive_probe_budget),
            "student_samples": int(neural_info["student_samples"]),
            "student_parameter_count": total_params,
        },
        "evolutionary_nlm_mode": bool(evolutionary_nlm_mode),
        "evolutionary_mixed_nlm_mode": bool(evolutionary_mixed_nlm_mode),
        "evolutionary_skeleton_nlm_mode": bool(evolutionary_skeleton_nlm_mode),
        "root_shape_mode": root_shape_mode,
        "root_primitive_types": root_primitive_types,
        "root_uses_scale_rotation": root_uses_scale_rotation,
        "base_model": "neural_evolutionary" if evolutionary_nlm_mode else "",
        "skeleton": _safe_json_metadata(skeleton_summary) if skeleton_summary else {},
        "skeleton_files": dict(skeleton_files),
        "root_fit": root_info,
        "refinement": refine_info,
        "warm_start": cfg.warm_start_model if warm_started else "",
        "lod_metrics": lod_metrics,
        "student_lod_metrics": neural_info["lod_metrics"],
        "student_average_surface_rms": student_avg_surface,
        "student_average_normal_deg": float(np.mean([m["validation"].get("normal_mean_deg", 0.0)
                                                      for m in neural_info["lod_metrics"]])) if neural_info["lod_metrics"] else 0.0,
        "normal_loss_weight": float(getattr(cfg, "normal_loss_weight", 0.0)),
        "normal_refit_weight": float(getattr(cfg, "normal_refit_weight", 0.15)),
        "normal_refit": normal_refit_info,
        "normal_refit_time_sec": float(normal_refit_time),
        "lipschitz_mode": bool(lipschitz_mode),
        "lipschitz_loss_weight": float(getattr(cfg, "lipschitz_loss_weight", 0.0)),
        "lipschitz_eikonal_weight": float(getattr(cfg, "lipschitz_eikonal_weight", 0.0)),
        "normal_unit_weight": float(getattr(cfg, "normal_unit_weight", 0.0)),
        "lipschitz_cap": float(getattr(cfg, "lipschitz_cap", 1.0)),
        "lipschitz_refit_weight": float(getattr(cfg, "lipschitz_refit_weight", 0.0)),
        "lipschitz_root_projection": lipschitz_root_info,
        "lipschitz_residual_scale": float(getattr(cfg, "lipschitz_residual_scale", 1.0)),
        "lipschitz_blend_delta": float(model.blend_delta),
        "lipschitz_linear_blend": bool(getattr(model, "linear_blend", False)),
        "lipschitz_descriptor_lip": float(max(1.0, lip_global_max * 1.03)) if lipschitz_mode else 1.0,
        "lipschitz_finest_grad_max": float(lip_global_max),
        "lipschitz_finest_grad_p99": float(lip_global_p99),
        "lipschitz_finest_mean_abs_dev": float(lip_global_dev),
        "lipschitz_violation_fraction": float(lip_violation),
        "lipschitz_condition_satisfied": bool(lip_global_max <= 1.05) if lipschitz_mode else False,
        "lipschitz_descriptor_covers_empirical": bool(lip_runtime >= lip_global_max - 1e-9) if lipschitz_mode else True,
        "lipschitz": lipschitz_summary_value,
        "interpolation_mode": bool(interp_mode),
        "interpolation_weight": float(getattr(cfg, "interp_weight", 0.0)),
        "interpolation_epochs": int(getattr(cfg, "interp_epochs", 0)),
        "interpolation_refit_weight": float(getattr(cfg, "interp_refit_weight", 0.0)),
        "interpolation_endpoint_weight": float(getattr(cfg, "interp_endpoint_weight", 0.0)),
        "interpolation_refit_passes": int(getattr(cfg, "interp_refit_passes", 1)),
        "interpolation_metrics": interp_after_metrics if interp_mode else {},
        "interpolation_before_metrics": interp_before_metrics if interp_mode else {},
        "interpolation_lipschitz": interp_lip_metrics if interp_mode else {},
        "interpolation": interp_metadata,
        "selected_metrics": _safe_json_metadata({**final_validation, **exact_sizes,
                                                  "nodes": n_nodes, "leaves": n_leaves,
                                                  "subdivided": n_subdiv, "primitives": n_prims,
                                                  "instructions": n_instr}),
        "exact_serialized_bytes": int(exact_sizes["core_bytes"]),
        "files": {"model_nevs": os.path.join(cfg.output_dir, "model.nevs"),
                  "model_json": os.path.join(cfg.output_dir, "model.json"),
                  "lods": exported_lods, "dataset": train_path, "validation": val_path,
                  **({"skeleton_json": skeleton_files.get("skeleton_json", ""),
                      "skeleton_overlay": skeleton_files.get("skeleton_overlay", "")} if skeleton_files else {})},
    })
    with open(os.path.join(cfg.output_dir, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(_safe_json_metadata(summary), f, indent=2)
    if cfg.verbose:
        fin = final_validation
        print(f"{'[NLM+L+I]' if interp_mode else ('[NLM+]' if normal_mode else '[NLM]')} done in {training_time:.2f}s: {n_nodes} nodes, {max_lods} LODs, "
              f"core {exact_sizes['core_bytes']/1024:.1f} KB, "
              f"surface RMS {fin.get('surface_rms', 0):.5f}, max {fin.get('surface_max', 0):.5f}, "
              f"normal {fin.get('normal_mean_deg', 0):.2f} deg -> {os.path.join(cfg.output_dir, 'model.nevs')}",
              flush=True)
    return {"summary": summary, "model": model, "students": students, "dataset": train_ds,
            "validation": val_ds, "neural_info": neural_info,
            "files": summary["files"]}
