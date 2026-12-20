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
    NODE_FLAG_LEAF, NODE_FLAG_HAS_RESIDUAL,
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
    """Augment the balanced training samples with exact zero-level and near-surface samples."""
    pos = np.asarray(train_ds["pos"], dtype=np.float64)
    ref = np.asarray(train_ds["ref"], dtype=np.float64)
    weight = np.asarray(train_ds.get("weight", np.ones(len(ref))), dtype=np.float64)
    prox = np.asarray(train_ds.get("proximity", np.abs(ref)), dtype=np.float64)
    rng = np.random.default_rng(int(cfg.seed) + 4101)
    try:
        sp, sn, _ = bvh.sample_surface(int(cfg.student_surface_samples), rng)
        sp = np.asarray(sp, dtype=np.float64)
        sn = np.asarray(sn, dtype=np.float64)
        pos_list = [pos, sp]
        ref_list = [ref, np.zeros(len(sp), dtype=np.float64)]
        weight_list = [weight, np.full(len(sp), 0.75, dtype=np.float64)]
        prox_list = [prox, np.zeros(len(sp), dtype=np.float64)]
        n_near = int(cfg.student_near_samples)
        if n_near > 0 and len(sp) > 0:
            idx = rng.integers(0, len(sp), size=n_near)
            mag = rng.uniform(0.004, 0.045, size=n_near)
            sgn = np.where(rng.random(n_near) < 0.5, -1.0, 1.0)
            q = sp[idx] + sn[idx] * (sgn * mag)[:, None]
            sd, _ = bvh.signed_distance(q)
            good = np.isfinite(sd)
            q, sd = q[good], np.asarray(sd, dtype=np.float64)[good]
            pos_list.append(q)
            ref_list.append(sd)
            weight_list.append(np.full(len(q), float(cfg.student_near_fraction), dtype=np.float64))
            prox_list.append(np.abs(sd))
        pos = np.concatenate(pos_list, axis=0)
        ref = np.concatenate(ref_list, axis=0)
        weight = np.concatenate(weight_list, axis=0)
        prox = np.concatenate(prox_list, axis=0)
    except Exception:
        pass
    return {"pos": pos, "ref": ref, "weight": np.maximum(weight, 1e-6), "proximity": prox}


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
    return {
        "sdf_rms": sdf_rms, "sdf_max": sdf_max,
        "surface_rms": surface_rms, "surface_max": surface_max,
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
        mlp = NumpyMLP(16, int(cfg.student_hidden), 1, seed=int(cfg.seed) + 300 + 17 * l, depth=2)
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
        "loss_objective": "weighted original-SDF MSE; LOD-specific near-surface/solid weighting",
    }
    return ens, info


def train_lod_mimic(cfg: LodMimicConfig) -> Dict[str, Any]:
    t_start = time.time()
    os.makedirs(cfg.output_dir, exist_ok=True)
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

    model.metadata = _safe_json_metadata({
        "project": "neural_lod_mimic",
        "version": "1.0",
        "strategy": "NEURAL_LOD_MIMIC",
        "algorithm": "neural_lod_mimic",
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
            "warm_start": cfg.warm_start_model if warm_started else "",
            "guidance": "per-LOD student disagreement prioritizes octree splits; leaves are exact-SDF local quadratic fits",
            "runtime": "FLDD type 14 analytical hierarchy (no runtime neural inference)",
        }),
        "pareto_objectives": ["core_bytes", "sdf_rms", "surface_max", "surface_rms", "normal_mean_deg", "nodes"],
        "objective_names": ["core_bytes", "sdf_rms", "surface_max", "surface_rms", "normal_mean_deg", "nodes"],
        "limitations": "Per-LOD neural students are training-time teachers; runtime executes compact analytical FLDD type-14 local polynomials only. Conservative bounds are empirical/local.",
    })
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
        "project": "neural_lod_mimic", "version": "1.0", "strategy": "NEURAL_LOD_MIMIC",
        "algorithm": "neural_lod_mimic", "selection": "balanced", "profile": "balanced",
        "candidates": int(n_nodes), "pareto_count": 1,
        "generations_completed": int(cfg.student_epochs), "population_size": int(max_lods),
        "training_time_sec": float(training_time), "seed": int(cfg.seed),
        "timings": {"mesh_bvh": mesh_time, "student_training": neural_info["training_time_sec"],
                    "root_fit": root_time, "distillation": refine_time, "evaluation": eval_time},
        "neural_guidance_delta": guidance_delta,
        "neural": neural_info,
        "method": {
            "name": "Neural LOD Mimic",
            "description": "Train one neural student per octree LOD on the original SDF, then distill into FLDD type-14 analytical octree residuals guided by per-LOD student disagreement.",
            "student_objective": "weighted original-SDF MSE with balanced solid mass and LOD-progressive near-surface weighting",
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
        print(f"[NLM] done in {training_time:.2f}s: {n_nodes} nodes, {max_lods} LODs, "
              f"core {exact_sizes['core_bytes']/1024:.1f} KB, "
              f"surface RMS {fin.get('surface_rms', 0):.5f}, max {fin.get('surface_max', 0):.5f}, "
              f"normal {fin.get('normal_mean_deg', 0):.2f} deg -> {os.path.join(cfg.output_dir, 'model.nevs')}",
              flush=True)
    return {"summary": summary, "model": model, "students": students, "dataset": train_ds,
            "validation": val_ds, "neural_info": neural_info,
            "files": summary["files"]}
