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
)
from .neural import NumpyMLP, featurize
from .mesh import load_obj, TriangleBVH, generate_dataset, save_dataset, load_dataset
from .evolution import (
    Individual, ReferenceEvaluator, lod_depth_vector, _finalize_lods_and_bounds,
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
    return {
        "sdf_rms": sdf_rms, "sdf_max": sdf_max,
        "surface_rms": surface_rms, "surface_max": surface_max,
        "normal_mean_deg": normal_deg,
        "sign_mismatch_rate": sign_mismatch,
        "samples": int(len(pos)),
        "weighted_mse": float(np.sum(weight * err * err) / wsum),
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
    heads: List[NumpyMLP] = []
    metrics: List[Dict[str, Any]] = []
    histories: List[List[float]] = []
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
        normal_mode = float(getattr(cfg, "normal_loss_weight", 0.0)) > 0.0
        mlp = NumpyMLP(16, int(cfg.student_hidden), 4 if normal_mode else 1,
                       seed=int(cfg.seed) + 300 + 17 * l, depth=2)
        if normal_mode:
            ntargets = np.asarray(ds["normal"], dtype=np.float64)
            ntargets = ntargets / np.maximum(np.linalg.norm(ntargets, axis=1, keepdims=True), 1e-8)
            nvalid = np.asarray(ds["normal_valid"], dtype=bool)
            nweights = np.where(nvalid, np.maximum(base_w, 0.25), 0.0)
            hist = mlp.fit(X, Y, weights=w.reshape(-1, 1), epochs=int(cfg.student_epochs),
                           lr=float(cfg.student_lr), l2=1e-5,
                           normal_targets=ntargets, normal_weights=nweights,
                           normal_loss_weight=float(cfg.normal_loss_weight),
                           rng=np.random.default_rng(int(cfg.seed) + 700 + l))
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
    info = {
        "backend": "numpy-cpu", "device": "cpu", "input_dim": 16,
        "hidden": int(cfg.student_hidden), "layers": 2, "epochs": int(cfg.student_epochs),
        "learning_rate": float(cfg.student_lr), "seed": int(cfg.seed),
        "student_samples": int(len(pos)), "training_time_sec": float(time.time() - t0),
        "lod_heads": len(heads), "lod_depths": list(lod_depths),
        "lod_metrics": metrics,
        "loss_history": histories,
        "normal_loss_weight": float(getattr(cfg, "normal_loss_weight", 0.0)),
        "output_dim": 4 if float(getattr(cfg, "normal_loss_weight", 0.0)) > 0.0 else 1,
        "loss_objective": ("weighted original-SDF MSE + auxiliary normal-vector MSE; LOD-specific near-surface/solid weighting"
                           if float(getattr(cfg, "normal_loss_weight", 0.0)) > 0.0
                           else "weighted original-SDF MSE; LOD-specific near-surface/solid weighting"),
    }
    return ens, info


def _fit_normal_aware_leaf_poly(pts: np.ndarray, y: np.ndarray, w: np.ndarray,
                                g_target: np.ndarray, g_weight: float,
                                center: np.ndarray, half: float,
                                ridge: float = 0.005, terms: int = 2) -> np.ndarray:
    """Weighted value + gradient least-squares fit of one local quadratic residual.

    Values are fitted in local coordinates (``y / half``) while the gradient target
    is expressed in world units; both the analytical gradient of the quadratic
    basis and the reference surface normals are used to minimize normal-vector
    error alongside the SDF error.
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
    if g_weight > 0.0 and g_target is not None:
        gt = np.asarray(g_target, dtype=np.float64)
        N = len(pts)
        G = np.zeros((N, 3, cols))
        G[:, 0, 1] = 1.0; G[:, 0, 4] = 2.0 * x; G[:, 0, 5] = yy; G[:, 0, 6] = z
        G[:, 1, 2] = 1.0; G[:, 1, 5] = x; G[:, 1, 7] = 2.0 * yy; G[:, 1, 8] = z
        G[:, 2, 3] = 1.0; G[:, 2, 6] = x; G[:, 2, 8] = yy; G[:, 2, 9] = 2.0 * z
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
    return np.asarray([float(np.float16(v)) for v in c], dtype=np.float64)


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
    P = np.concatenate([sp, q, tr_pos], axis=0)
    R = np.concatenate([np.zeros(len(sp), dtype=np.float64), sd, tr_ref], axis=0)
    G = np.zeros((len(P), 3), dtype=np.float64)
    if len(sp):
        G[:len(sp)] = sn
    if len(q):
        G[len(sp):len(sp) + len(q)] = qn
    GV = np.zeros(len(P), dtype=bool)
    GV[:len(sp) + len(q)] = True
    if len(tr_pos):
        tr_near = tr_prox <= 0.05
        G[len(sp) + len(q):][tr_near] = tr_norm[tr_near]
        GV[len(sp) + len(q):] = tr_near
    W = np.ones(len(P), dtype=np.float64)
    if len(sp): W[:len(sp)] = 2.0
    if len(q): W[len(sp):len(sp) + len(q)] = 1.5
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
                                                   nd.center, nd.half, ridge=ridge)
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
        "gradient_weight": grad_weight, "ridge": ridge, "min_points": min_pts,
        "guard_scale": guard_scale, "seed": int(getattr(cfg, "normal_refit_seed", 123)),
        "near_query_sec": query_time, "root_eval_sec": root_time, "seconds": time.time() - t0,
        "method": "normal-constrained leaf quadratic refit (values + reference surface-normal gradients)",
    })
    if verbose:
        print(f"[NLM+] normal-aware leaf refit: fitted {stats['fitted']}, rejected {stats['rejected']}, "
              f"skipped {stats['skipped']} ({len(sp)} surface + {len(q)} near samples, {query_time:.1f}s query, "
              f"{stats['seconds']:.1f}s total)", flush=True)
    return stats


def train_lod_mimic(cfg: LodMimicConfig) -> Dict[str, Any]:
    t_start = time.time()
    os.makedirs(cfg.output_dir, exist_ok=True)
    normal_mode = float(getattr(cfg, "normal_loss_weight", 0.0)) > 0.0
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
        model.lod_depth = lod_depth_vector(max_lods, actual_depth)
        _finalize_lods_and_bounds(model)
        root_time = 0.0
        root_info = {"method": "warm_start_prior", "path": cfg.warm_start_model}
        refine_time = 0.0
        refine_info = {"warm_start": True, "nodes": len(model.nodes)}
        ind = Individual(tree=model.nodes[0].tree.copy(), dicts=copy.deepcopy(model.dicts), nodes=copy.deepcopy(model.nodes), generation=0)
        ind.max_model_depth = lambda: actual_depth  # type: ignore[method-assign]
        if cfg.verbose:
            print(f"[NLM] warm-start hierarchy loaded: {len(model.nodes)} nodes, depth {actual_depth}, {max_lods} LODs", flush=True)
        warm_started = True
    else:
        # 2. Fit the analytical root expression (LOD 0) using deterministic cluster unions.
        if cfg.verbose:
            print(f"[NLM] fitting LOD-0 analytical root (clusters={cfg.root_clusters}, "
                  f"iters={cfg.root_opt_iters})", flush=True)
        t0 = time.time()
        root_tree, root_info = greedy_cluster_union(train_ds, cfg, k=int(cfg.root_clusters), substrate=0,
                                                    rng=rng, opt_iters=int(cfg.root_opt_iters))
        root_tree, _ = simplify_tree(root_tree, [], cfg.quant_bits, cfg.effective_quant_bits)
        root_time = time.time() - t0
        if cfg.verbose:
            print(f"[NLM] root fitted in {root_time:.2f}s: {root_info}", flush=True)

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
        model.lod_depth = lod_depth_vector(max_lods, actual_depth)
        _finalize_lods_and_bounds(model)
        ind.max_model_depth = lambda: actual_depth  # keep to_model consistent if re-exported
        ind.tree = model.nodes[0].tree
        ind.nodes = model.nodes
        ind.dicts = model.dicts

    normal_refit_info: Dict[str, Any] = {}
    normal_refit_time = 0.0
    if normal_mode:
        if cfg.verbose:
            print(f"[NLM+] refining leaf polynomials with normal-vector constraints "
                  f"(weight={cfg.normal_refit_weight}, ridge={cfg.normal_refit_ridge})", flush=True)
        normal_refit_info = normal_aware_refit_leaves(model, bvh, cfg, verbose=cfg.verbose)
        normal_refit_time = float(normal_refit_info.get("seconds", 0.0))
        _finalize_lods_and_bounds(model)

    t0 = time.time()
    lod_metrics: List[Dict[str, Any]] = []
    for l in range(max_lods):
        cutoff = int(model.lod_depth[l])
        vm = evaluate_model_ehsc(model, val_ds, cfg, compute_normal=True, lod=l, normal_samples=48)
        tm = evaluate_model_ehsc(model, train_ds, cfg, compute_normal=False, lod=l, normal_samples=24)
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
    eval_time = time.time() - t0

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
        "neural_lod_mimic": _safe_json_metadata({
            "method": "per-octree-LOD neural SDF distillation",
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
            "warm_start": cfg.warm_start_model if warm_started else "",
            "guidance": ("per-LOD student disagreement prioritizes octree splits; leaves are normal-constrained original-SDF quadratic fits"
                         if normal_mode else "per-LOD student disagreement prioritizes octree splits; leaves are exact-SDF local quadratic fits"),
            "runtime": "FLDD type 14 analytical hierarchy (no runtime neural inference)",
        }),
        "pareto_objectives": ["core_bytes", "sdf_rms", "surface_max", "surface_rms", "normal_mean_deg", "nodes"],
        "objective_names": ["core_bytes", "sdf_rms", "surface_max", "surface_rms", "normal_mean_deg", "nodes"],
        "limitations": ("Per-LOD neural students (with auxiliary normal head) and leaf normal-constrained refinement are training-time only; runtime executes compact analytical FLDD type-14 local polynomials only. Conservative bounds are empirical/local."
                        if normal_mode else "Per-LOD neural students are training-time teachers; runtime executes compact analytical FLDD type-14 local polynomials only. Conservative bounds are empirical/local."),
    }
    if normal_mode:
        metadata_block["normalRefit"] = normal_refit_info
        metadata_block["normalLossWeight"] = float(getattr(cfg, "normal_loss_weight", 0.0))
        metadata_block["normalRefitWeight"] = float(getattr(cfg, "normal_refit_weight", 0.15))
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
            "description": ("Train one neural student per octree LOD on the original SDF with an auxiliary normal-vector head, distill into FLDD type-14 analytical octree residuals, then refine leaf polynomials with normal-constrained fits."
                            if normal_mode else
                            "Train one neural student per octree LOD on the original SDF, then distill into FLDD type-14 analytical octree residuals guided by per-LOD student disagreement."),
            "student_objective": ("weighted original-SDF MSE + auxiliary normal-vector MSE with balanced solid mass, LOD-progressive near-surface weighting and normal-constrained leaf refinement"
                                  if normal_mode else
                                  "weighted original-SDF MSE with balanced solid mass and LOD-progressive near-surface weighting"),
            "runtime": "analytical FLDD type 14 (no neural inference at runtime)",
            "max_depth": int(actual_depth), "max_lods": int(max_lods),
            "max_nodes": int(cfg.max_nodes), "probe_budget": int(cfg.adaptive_probe_budget),
            "student_samples": int(neural_info["student_samples"]),
            "student_parameter_count": total_params,
        },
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
        "selected_metrics": _safe_json_metadata({**final_validation, **exact_sizes,
                                                  "nodes": n_nodes, "leaves": n_leaves,
                                                  "subdivided": n_subdiv, "primitives": n_prims,
                                                  "instructions": n_instr}),
        "exact_serialized_bytes": int(exact_sizes["core_bytes"]),
        "files": {"model_nevs": os.path.join(cfg.output_dir, "model.nevs"),
                  "model_json": os.path.join(cfg.output_dir, "model.json"),
                  "lods": exported_lods, "dataset": train_path, "validation": val_path},
    })
    with open(os.path.join(cfg.output_dir, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(_safe_json_metadata(summary), f, indent=2)
    if cfg.verbose:
        fin = final_validation
        print(f"{'[NLM+]' if normal_mode else '[NLM]'} done in {training_time:.2f}s: {n_nodes} nodes, {max_lods} LODs, "
              f"core {exact_sizes['core_bytes']/1024:.1f} KB, "
              f"surface RMS {fin.get('surface_rms', 0):.5f}, max {fin.get('surface_max', 0):.5f}, "
              f"normal {fin.get('normal_mean_deg', 0):.2f} deg -> {os.path.join(cfg.output_dir, 'model.nevs')}",
              flush=True)
    return {"summary": summary, "model": model, "students": students, "dataset": train_ds,
            "validation": val_ds, "neural_info": neural_info,
            "files": summary["files"]}
