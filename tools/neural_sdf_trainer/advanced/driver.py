"""Hybrid evolutionary training driver integrating all advanced components.

This module keeps the public ``evolution.train`` API, artifact formats and CLI
compatibility while orchestrating configurable structural search, continuous
optimization, adaptive mutation, diversity archives, neural guidance, active learning,
multi-fidelity evaluation, topology/LOD objectives and complete checkpoints.
"""
from __future__ import annotations

import copy
import json
import math
import os
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import ADVANCED_DEFAULTS, PRESETS, validate_config, serialize_config
from .checkpoint import (
    CHECKPOINT_VERSION, save_checkpoint, load_checkpoint, dataset_identity,
    config_signature, compare_config_signatures,
)
from .evaluation import MultiFidelityEvaluator, exact_model_sizes, quantized_copy, subset_dataset
from .pareto import ParetoArchive, genotype_signature
from .nsga3 import assign_nsga3, nsga3_survivor_selection
from .moead import MOEADState, decompose_objective
from .map_elites import MapElitesArchive
from .novelty import NoveltySearch, structural_distance
from .islands import IslandModel
from .mutation import MutationBandit, MUTATION_ARMS, mutation_context, compute_mutation_reward
from .optimizers import optimize_individual_parameters
from .simplification import simplify_individual
from .active_learning import ActiveLearner, dataset_content_hash
from .neural_architectures import reconstruct_architecture


def _json_safe(obj: Any) -> Any:
    """Recursively convert trainer summary objects to JSON-safe compact values."""
    import numpy as _np
    if isinstance(obj, _np.ndarray):
        if obj.size <= 32:
            return obj.tolist()
        return {"__array_shape__": list(obj.shape), "dtype": str(obj.dtype)}
    if isinstance(obj, (_np.floating, _np.integer)):
        return float(obj) if isinstance(obj, _np.floating) else int(obj)
    if isinstance(obj, (_np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _compact_optimizer_stats(stats: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: v for k, v in stats.items() if k != "sub_optimizers"}
    sub = {}
    for name, s in (stats.get("sub_optimizers") or {}).items():
        sub[name] = {k: v for k, v in s.items() if k not in ("state",)}
    if sub:
        out["sub_optimizers"] = sub
    return _json_safe(out)


def _apply_preset_if_needed(cfg: Any) -> None:
    name = str(getattr(cfg, "preset", "baseline") or "baseline")
    if name not in PRESETS:
        raise ValueError(f"unknown preset '{name}' (choices: {', '.join(PRESETS)})")
    overrides = PRESETS.get(name, {})
    for k, v in overrides.items():
        # Only apply preset value if the config field still equals its baseline default
        # (explicit non-default API overrides are preserved).
        if getattr(cfg, k, None) == ADVANCED_DEFAULTS.get(k):
            setattr(cfg, k, copy.deepcopy(v))


def _dataset_meta(mesh: Any, input_path: str, samples: int, seed: int, root_half: float,
                  sampling_version: int, thin_threshold: float, extra: Optional[dict] = None) -> dict:
    from ..mesh import mesh_content_hash
    base = {
        "source": os.path.basename(input_path), "source_path": input_path,
        "mesh_hash": getattr(mesh, "mesh_hash", "") or mesh_content_hash(input_path),
        "samples": int(samples), "seed": int(seed), "root_half": float(root_half),
        "sampling_version": int(sampling_version), "thin_feature_threshold": float(thin_threshold),
        "method": "exact-triangle-closest+3ray-majority-parity+dihedral-curvature+bvh-thickness",
        "normalization": {"center": mesh.original_center.tolist(),
                          "scale": float(mesh.normalization_scale),
                          "bounds": [mesh.normalized_bounds[0].tolist(), mesh.normalized_bounds[1].tolist()]},
        "open_boundary_edges": int(mesh.boundary_edges), "capped_triangles": int(mesh.capped_triangles),
    }
    if extra:
        base.update(extra)
    return base


def _dataset_cache_valid(meta: dict, mesh_hash: str, cfg: Any, samples: int, seed: int,
                         val: bool = False) -> bool:
    try:
        return (meta.get("mesh_hash", "") == mesh_hash and
                int(meta.get("samples", -1)) == int(samples) and
                int(meta.get("seed", -1)) == int(seed) and
                abs(float(meta.get("root_half", -1)) - float(cfg.root_half)) < 1e-6 and
                int(meta.get("sampling_version", -1)) == int(cfg.dataset_sampling_version) and
                abs(float(meta.get("thin_feature_threshold", -1)) - float(cfg.thin_feature_threshold)) < 1e-9)
    except Exception:
        return False


def _strategy_names() -> Dict[str, Any]:
    from .. import evolution as ev
    return {"ev": ev}


def _assign_fitness_for_strategy(pop: List[Any], strategy: str, cfg: Any,
                                 ev: Any, moead_state: Optional[MOEADState] = None,
                                 nsga3_ref: Optional[np.ndarray] = None,
                                 novelty_search: Optional[NoveltySearch] = None) -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    if not pop:
        return info
    # Novelty scores are computed for every advanced diversity strategy that uses them.
    if novelty_search is not None and str(getattr(cfg, "diversity_strategy", "none")) in ("novelty", "islands"):
        scores = [novelty_search.novelty_score(ind) for ind in pop]
        for ind, sc in zip(pop, scores):
            ind.novelty = float(sc)
            ind.metrics["novelty"] = float(sc)
        info["novelty_scores"] = scores
    if strategy == "nsga3":
        div = int(round(max(1, len(pop)) ** (1.0 / max(1, len(pop[0].objectives) - 1)))) if False else None
        details = assign_nsga3(pop, reference_points=nsga3_ref)
        info.update({k: v for k, v in details.items() if k in ("fronts", "reference_points", "ideal",
                                                               "intercepts", "divisions")})
    elif strategy == "moead":
        n_obj = len(pop[0].objectives)
        if moead_state is None or len(moead_state.ideal) != n_obj:
            moead_state = MOEADState(max(1, len(pop)), n_obj,
                                     decomposition="tchebycheff", rng=np.random.default_rng(int(cfg.seed)))
        moead_state_assign = moead_state.assign(pop)
        info.update({"moead": moead_state_assign})
    else:
        ev.assign_ranks(pop)
    for i, ind in enumerate(pop):
        if str(getattr(cfg, "diversity_strategy", "none")) == "novelty":
            # Novelty acts as a selection bonus while validity/Pareto rank remain primary.
            ind.scalar_fitness = float(ind.scalar_fitness - float(cfg.novelty_weight) * float(getattr(ind, "novelty", 0.0)))
    info["fronts"] = info.get("fronts", [])
    return info


def _parent_key(ind: Any, cfg: Any, strategy: str) -> Tuple:
    if strategy == "moead":
        return (float(getattr(ind, "scalar_fitness", 1e9)),)
    novelty_bonus = 0.0
    if str(getattr(cfg, "diversity_strategy", "none")) == "novelty":
        novelty_bonus = float(cfg.novelty_weight) * float(getattr(ind, "novelty", 0.0))
    return (int(ind.rank), -float(ind.crowding) - novelty_bonus, float(ind.scalar_fitness))


def _select_survivors(pool: List[Any], target: int, strategy: str, cfg: Any, ev: Any,
                      moead_state: Optional[MOEADState] = None,
                      novelty_search: Optional[NoveltySearch] = None,
                      nsga3_ref: Optional[np.ndarray] = None) -> Tuple[List[Any], Dict[str, Any]]:
    if not pool or target <= 0:
        return [], {}
    strategy = "nsga2" if strategy not in ("nsga2", "nsga3", "moead") else strategy
    if strategy == "nsga3":
        details = assign_nsga3(pool, reference_points=nsga3_ref)
        idx = nsga3_survivor_selection(pool, min(target, len(pool)), reference_points=nsga3_ref)
        if len(idx) < min(target, len(pool)):
            remaining = [i for i in range(len(pool)) if i not in set(idx)]
            remaining.sort(key=lambda i: _parent_key(pool[i], cfg, strategy))
            idx.extend(remaining[:min(target, len(pool)) - len(idx)])
        selected = [pool[i] for i in idx]
        return selected, {"method": "nsga3", "selected": idx,
                          "reference_points": details.get("reference_points")}
    if strategy == "moead":
        if moead_state is None or moead_state.n_weights != target:
            moead_state = MOEADState(target, len(pool[0].objectives),
                                     decomposition="tchebycheff", rng=np.random.default_rng(int(cfg.seed)))
        moead_state.assign(pool)
        idx = moead_state.environmental_selection(pool, min(target, len(pool)))
        if len(idx) < min(target, len(pool)):
            remaining = [i for i in range(len(pool)) if i not in set(idx)]
            remaining.sort(key=lambda i: _parent_key(pool[i], cfg, "moead"))
            idx.extend(remaining[:min(target, len(pool)) - len(idx)])
        selected = [pool[i] for i in idx]
        return selected, {"method": "moead", "selected": idx}
    # NSGA-II combined environmental selection with optional novelty tie-breaking.
    ev.assign_ranks(pool)
    if novelty_search is not None and str(getattr(cfg, "diversity_strategy", "none")) == "novelty":
        for ind in pool:
            ind.novelty = float(novelty_search.novelty_score(ind))
            ind.metrics["novelty"] = ind.novelty
    for ind in pool:
        if strategy == "nsga2" and str(getattr(cfg, "diversity_strategy", "none")) == "novelty":
            ind.scalar_fitness = float(ind.scalar_fitness - float(cfg.novelty_weight) * ind.novelty)
    ordered = sorted(range(len(pool)), key=lambda i: (
        int(pool[i].rank), -float(pool[i].crowding), float(pool[i].scalar_fitness)))
    idx = ordered[:min(target, len(pool))]
    return [pool[i] for i in idx], {"method": "nsga2", "selected": idx}


def _make_simple_primitive_proposal(rng: np.random.Generator, samples: np.ndarray,
                                    cfg: Any) -> Any:
    from ..evolution import build_random_proposals
    return build_random_proposals(rng, samples, count=1)[0]


def run_training(cfg: Any):
    """Run the hybrid evolutionary trainer, preserving the existing return contract."""
    from .. import evolution as ev
    from ..mesh import load_obj, TriangleBVH, generate_dataset, save_dataset, load_dataset
    from ..neural import NeuralSDFField, NumpyMLP, PrimitiveTypeClassifier, train_neural_field
    from ..model import SDFModel

    _apply_preset_if_needed(cfg)
    errors = validate_config(cfg)
    if errors:
        raise ValueError("invalid training configuration: " + "; ".join(errors))
    tStart = time.time()
    integration_log: List[str] = []

    def log(msg: str) -> None:
        ev._log(cfg, msg)
        integration_log.append(str(msg))

    rng = np.random.default_rng(int(cfg.seed))
    os.makedirs(cfg.output_dir, exist_ok=True)
    mesh = load_obj(cfg.input_path)
    bvh = TriangleBVH(mesh)
    mesh_hash = getattr(mesh, "mesh_hash", "") or mesh_content_hash(cfg.input_path)

    # --- Resume checkpoint (validated before any overwrite) ---
    ck = None
    if cfg.resume_checkpoint and os.path.exists(cfg.resume_checkpoint):
        ck = load_checkpoint(cfg.resume_checkpoint, cfg,
                             allow_config_change=bool(getattr(cfg, "resume_allow_config_change", False)))
        if ck.get("legacy_checkpoint"):
            log("[neural_sdf_trainer] loaded legacy checkpoint (v1); advanced reset state will be reconstructed")
    # --- Datasets (mesh-content hash + sampling version + normalization aware) ---
    dataset = None; val_dataset = None
    if ck is not None and "dataset" in ck and "val_dataset" in ck:
        ident = ck.get("dataset_identity", {})
        if ident.get("mesh_hash", mesh_hash) == mesh_hash and \
                int(ident.get("sampling_version", cfg.dataset_sampling_version)) == int(cfg.dataset_sampling_version):
            dataset = ck["dataset"]
            val_dataset = ck["val_dataset"]
            log(f"[neural_sdf_trainer] restored dataset/validation from checkpoint ({len(dataset['pos'])}/{len(val_dataset['pos'])})")
    dataset_path = os.path.join(cfg.output_dir, "dataset.npz")
    val_path = os.path.join(cfg.output_dir, "dataset_val.npz")
    if dataset is None and os.path.exists(dataset_path):
        try:
            ds_cached = load_dataset(dataset_path)
            if _dataset_cache_valid(ds_cached.get("metadata", {}), mesh_hash, cfg, int(cfg.samples), int(cfg.seed)):
                dataset = ds_cached
        except Exception:
            dataset = None
    if dataset is None:
        log(f"[neural_sdf_trainer] generating {cfg.samples} reference samples (exact BVH + dihedral curvature + ray thickness)")
        dataset = generate_dataset(mesh, bvh, samples=int(cfg.samples), seed=int(cfg.seed),
                                   root_half=cfg.root_half,
                                   sampling_version=int(cfg.dataset_sampling_version),
                                   thin_threshold=float(cfg.thin_feature_threshold))
        strategy_counts = {str(int(k)): int(v) for k, v in zip(*np.unique(dataset["strategy"], return_counts=True))}
        meta = _dataset_meta(mesh, cfg.input_path, int(cfg.samples), int(cfg.seed), float(cfg.root_half),
                             int(cfg.dataset_sampling_version), float(cfg.thin_feature_threshold),
                             {"strategy_counts": strategy_counts})
        save_dataset(dataset, dataset_path, meta)
        dataset["metadata"] = meta
    if dataset.get("metadata") is None and "metadata_json" in dataset:
        try:
            dataset["metadata"] = json.loads(str(dataset["metadata_json"].item()))
        except Exception:
            dataset["metadata"] = {}
    dataset["dataset_hash"] = dataset_content_hash(dataset)
    if val_dataset is None and os.path.exists(val_path):
        try:
            dv = load_dataset(val_path)
            if _dataset_cache_valid(dv.get("metadata", {}), mesh_hash, cfg, int(cfg.validation_samples),
                                    int(cfg.seed) + 9173, val=True):
                val_dataset = dv
        except Exception:
            val_dataset = None
    if val_dataset is None:
        val_n = max(32, int(cfg.validation_samples))
        log(f"[neural_sdf_trainer] generating {val_n} validation samples")
        val_dataset = generate_dataset(mesh, bvh, samples=val_n, seed=int(cfg.seed) + 9173,
                                       root_half=cfg.root_half,
                                       sampling_version=int(cfg.dataset_sampling_version),
                                       thin_threshold=float(cfg.thin_feature_threshold))
        meta_v = _dataset_meta(mesh, cfg.input_path, val_n, int(cfg.seed) + 9173, float(cfg.root_half),
                               int(cfg.dataset_sampling_version), float(cfg.thin_feature_threshold))
        save_dataset(val_dataset, val_path, meta_v)
        val_dataset["metadata"] = meta_v
    val_dataset["dataset_hash"] = dataset_content_hash(val_dataset)
    identity = dataset_identity(cfg, dataset, val_dataset, mesh_hash)

    # --- State objects ---
    start_gen = 0; pop: List[Any] = []; history: List[dict] = []
    neural_field: Optional[NeuralSDFField] = None
    neural_info: Dict[str, Any] = {}
    neural_guidance_delta = 0.0
    candidate_counter = 0
    parameter_optimizer_history: List[dict] = []
    mutation_history: List[dict] = []
    refinement_history: List[dict] = []
    active_learning_history: List[dict] = []
    classifier_info: Dict[str, Any] = {}
    proposal_history: List[dict] = []
    evaluation_history: List[dict] = []
    optimization_stats = {"attempts": 0, "accepted": 0, "total_nfev": 0, "elapsed_sec": 0.0,
                          "improvement_sum": 0.0, "by_optimizer": {}}
    checkpoint_saved_count = 0

    pareto_archive = ParetoArchive(capacity=int(cfg.pareto_archive_size),
                                   reference_point=float(cfg.pareto_archive_ref_point),
                                   hypervolume_samples=int(cfg.hypervolume_samples))
    diversity_name = str(getattr(cfg, "diversity_strategy", "none"))
    map_elites = MapElitesArchive(descriptors=list(cfg.map_elites_descriptors),
                                  resolutions=list(cfg.map_elites_resolutions),
                                  capacity=int(cfg.map_elites_capacity))
    novelty_search = NoveltySearch(k=int(cfg.novelty_k), archive_size=int(cfg.novelty_archive_size),
                                   threshold=0.08, archive_prob=0.25, seed=int(cfg.seed) + 811)
    mutation_bandit = MutationBandit(policy=str(cfg.mutation_policy), arms=list(MUTATION_ARMS),
                                     exploration_c=float(cfg.mutation_bandit_c),
                                     alpha=float(cfg.mutation_bandit_alpha),
                                     exploration=float(cfg.mutation_bandit_exploration),
                                     min_trials=int(cfg.mutation_bandit_min_trials),
                                     seed=int(cfg.seed) + 913, context_dim=8)
    island_model = IslandModel(island_count=int(cfg.island_count),
                               migration_interval=int(cfg.island_migration_interval),
                               migration_size=int(cfg.island_migration_size),
                               strategies=list(cfg.island_strategies))
    moead_state: Optional[MOEADState] = None
    if str(cfg.evolution_strategy) == "moead" or (diversity_name == "islands" and
            any(s == "moead" for s in island_model.strategies)):
        moead_state = MOEADState(int(cfg.population), 9, decomposition="tchebycheff",
                                 weight_method="lattice", rng=np.random.default_rng(int(cfg.seed) + 55))
    classifier: Optional[PrimitiveTypeClassifier] = None
    evaluator: Optional[MultiFidelityEvaluator] = None
    if str(cfg.evaluation_strategy) == "multi-fidelity":
        evaluator = MultiFidelityEvaluator(cfg, dataset)
    active_learner = ActiveLearner(cfg, dataset, bvh) if bool(cfg.active_learning) else None

    # --- Restore advanced state from checkpoint ---
    if ck is not None:
        start_gen = int(ck.get("generation", 0))
        history = list(ck.get("history", []))
        neural_guidance_delta = float(ck.get("neural_guidance_delta", 0.0))
        neural_info = dict(ck.get("neural_info", {}))
        candidate_counter = int(ck.get("candidate_counter", 0))
        if "rng_state" in ck:
            rng = np.random.default_rng()
            rng.bit_generator.state = ck["rng_state"]
        else:
            rng = np.random.default_rng(int(ck.get("seed", cfg.seed)))
        pop = list(ck.get("population", []))
        if "pareto_archive" in ck:
            pareto_archive = ParetoArchive.from_state_dict(ck["pareto_archive"])
        if "map_elites" in ck:
            map_elites = MapElitesArchive.from_state_dict(ck["map_elites"])
        if "novelty_search" in ck:
            novelty_search = NoveltySearch.from_state_dict(ck["novelty_search"])
        if "mutation_bandit" in ck:
            try:
                mutation_bandit = MutationBandit.from_state_dict(ck["mutation_bandit"])
            except Exception:
                pass
        if "moead_state" in ck and ck["moead_state"]:
            try:
                moead_state = MOEADState.from_state_dict(ck["moead_state"])
            except Exception:
                pass
        if "island_state" in ck:
            try:
                island_model.migrations = int(ck["island_state"].get("migrations", 0))
                island_model.migration_history = list(ck["island_state"].get("history", []))
            except Exception:
                pass
        parameter_optimizer_history = list(ck.get("parameter_optimizer_history", []))
        mutation_history = list(ck.get("mutation_history", []))
        refinement_history = list(ck.get("refinement_history", []))
        active_learning_history = list(ck.get("active_learning_history", []))
        classifier_info = dict(ck.get("classifier_info", {}))
        proposal_history = list(ck.get("proposal_history", []))
        optimization_stats = dict(ck.get("optimization_stats", optimization_stats))
        if "active_learner_state" in ck and ck["active_learner_state"] and active_learner is not None:
            active_learner.dataset = dataset
            active_learner.load_state_dict(ck["active_learner_state"])
        if "classifier" in ck and ck["classifier"] is not None:
            classifier = ck["classifier"]
        if "neural_state" in ck and ck["neural_state"] is not None:
            ns = ck["neural_state"]
            try:
                if isinstance(ns, dict) and (ns.get("kind") or ck.get("neural_architecture", "mlp") != "mlp"):
                    mlp = reconstruct_architecture(ns, cfg.root_half)
                else:
                    mlp = NumpyMLP.from_state_dict(ns)
                neural_field = NeuralSDFField(mlp, cfg.root_half)
            except Exception:
                neural_field = None
        if "evaluation_cache" in ck and evaluator is not None:
            try:
                evaluator.cache = dict(ck["evaluation_cache"])
                evaluator.cache_order = list(ck.get("evaluation_cache_order", []))
                evaluator.stats = dict(ck.get("evaluation_stats", evaluator.stats))
            except Exception:
                pass
        log(f"[neural_sdf_trainer] resumed checkpoint v{ck.get('checkpoint_version', 1)} generation {start_gen} population {len(pop)}")

    # --- Classifier and neural field ---
    need_neural_train = bool(cfg.use_neural and neural_field is None)
    if need_neural_train:
        log(f"[neural_sdf_trainer] training neural proposal field (architecture={cfg.neural_architecture}, epochs={cfg.epochs}, device={cfg.device})")
        adv_kwargs = {}
        if str(cfg.neural_architecture) != "mlp" or cfg.neural_loss_weights is not None:
            adv_kwargs["loss_weights"] = dict(cfg.neural_loss_weights or {})
        if int(cfg.neural_early_stopping_patience) > 0:
            adv_kwargs["validation_dataset"] = val_dataset
            adv_kwargs["early_stopping_patience"] = int(cfg.neural_early_stopping_patience)
        if str(cfg.neural_architecture) == "siren":
            adv_kwargs["siren_config"] = {"hidden": int(cfg.siren_hidden), "layers": int(cfg.siren_layers),
                                          "first_omega": float(cfg.siren_first_omega),
                                          "hidden_omega": float(cfg.siren_hidden_omega)}
        if str(cfg.neural_architecture) == "hash-mlp":
            adv_kwargs["hash_config"] = {"levels": int(cfg.hash_levels), "features": int(cfg.hash_features),
                                         "table_size": int(cfg.hash_table_size),
                                         "base_resolution": int(cfg.hash_base_resolution),
                                         "growth": float(cfg.hash_growth), "hidden": int(cfg.hidden)}
        if str(cfg.neural_architecture) == "ensemble":
            adv_kwargs["ensemble_size"] = int(cfg.ensemble_size)
        neural_field, neural_info = train_neural_field(
            dataset, root_half=cfg.root_half, epochs=cfg.epochs, seed=cfg.seed,
            device=cfg.device, hidden=cfg.hidden, architecture=str(cfg.neural_architecture),
            **adv_kwargs)
        log(f"[neural_sdf_trainer] neural backend={neural_info.get('backend')} architecture={neural_info.get('architecture', cfg.neural_architecture)} "
            f"final_loss={float(neural_info.get('final_loss', 0.0)):.5f}")
    if classifier is None and cfg.use_neural and bool(cfg.classifier_guidance):
        log("[neural_sdf_trainer] training primitive-family classifier (synthetic rotated/translated/scaled patches)")
        classifier = PrimitiveTypeClassifier().train(seed=int(cfg.seed) + 31, per_class=24, epochs=8, n_augment=2)
        classifier_info = {"trained": True, **classifier.augmentation_counts}

    # --- Initial population ---
    if not pop:
        log("[neural_sdf_trainer] building initial population")
        train_pos = np.asarray(dataset["pos"], dtype=np.float64)
        surface_mask = np.asarray(dataset.get("proximity", np.zeros(len(train_pos)))) < cfg.root_half * 0.15
        surf_samples = train_pos[surface_mask] if np.any(surface_mask) else train_pos
        proposal_stats: List[dict] = []
        if neural_field is not None:
            neural_trees = ev.build_neural_proposals(
                neural_field, rng, count=max(2, cfg.population // 4), root_half=cfg.root_half,
                classifier=classifier, feature_fn=None, use_classifier=bool(cfg.classifier_guidance),
                top_k=int(cfg.classifier_top_k),
                confidence_threshold=float(cfg.classifier_confidence_threshold),
                proposal_stats=proposal_stats)
        else:
            neural_trees = []
        proposal_history.extend(proposal_stats)
        random_trees = ev.build_random_proposals(rng, surf_samples, count=max(1, cfg.population // 3))
        if cfg.compute_ablation and neural_field is not None:
            try:
                neural_models = []
                for tr in neural_trees:
                    ind = ev.Individual(tree=tr.copy(), nodes=[], generation=0)
                    ev._prepare_individual(ind, dataset, cfg)
                    neural_models.append(ind)
                rand_models = []
                for tr in random_trees:
                    ind = ev.Individual(tree=tr.copy(), nodes=[], generation=0)
                    ev._prepare_individual(ind, dataset, cfg)
                    rand_models.append(ind)
                if neural_models and rand_models:
                    n_best = min(float(m.objectives[0] + 0.5 * m.objectives[1]) for m in neural_models)
                    r_best = min(float(m.objectives[0] + 0.5 * m.objectives[1]) for m in rand_models)
                    neural_guidance_delta = float(r_best - n_best)
                    neural_info["ablation_random_best"] = r_best
                    neural_info["ablation_neural_best"] = n_best
                    neural_info["ablation_delta"] = neural_guidance_delta
            except Exception as exc:
                neural_info["ablation_error"] = str(exc)
        pool_trees = list(neural_trees) + list(random_trees)
        # Building fresh tree-only candidates cannot carry dictionary pools, so disable
        # dictionary-reference mutations during this bootstrap pass (otherwise a DictRefNode
        # could be kept without its template and fail FLDD validation at export).
        pool_cfg = copy.copy(cfg)
        pool_cfg.enable_dictionary_mutations = False
        while len(pool_trees) < cfg.population:
            if pool_trees and rng.random() < 0.75:
                base = pool_trees[int(rng.integers(0, len(pool_trees)))].copy()
                ind_tmp = ev.Individual(tree=base)
                ev.mutate_individual(ind_tmp, rng, surf_samples, pool_cfg, 1.0)
                if ev.validate_individual(ind_tmp, pool_cfg) and not ind_tmp.dicts:
                    pool_trees.append(ind_tmp.tree.copy())
                else:
                    pool_trees.append(_make_simple_primitive_proposal(rng, surf_samples, cfg))
            else:
                pool_trees.append(_make_simple_primitive_proposal(rng, surf_samples, cfg))
        for ti, tr in enumerate(pool_trees[:cfg.population]):
            ind = ev.Individual(tree=tr, dicts=[], nodes=[], uid=ti, generation=start_gen)
            if ti >= 2 and rng.random() < 0.4:
                ev.mutate_individual(ind, rng, surf_samples, cfg, 0.7)
            if bool(cfg.simplify_candidates):
                simplify_individual(ind, int(cfg.quant_bits))
            ev._prepare_individual(ind, dataset, cfg)
            pop.append(ind)
        # Optional continuous optimization on promising initial candidates.
        if str(cfg.parameter_optimizer) != "none" and cfg.optimizer_promote_fraction > 0:
            k_opt = max(1, int(math.ceil(float(cfg.optimizer_promote_fraction) * len(pop))))
            ranked = sorted(range(len(pop)), key=lambda i: ev.weighted_fitness(pop[i], cfg))[:k_opt]
            for i in ranked:
                old = pop[i]
                new_ind, stats = optimize_individual_parameters(old, cfg, rng, dataset=dataset)
                optimization_stats["attempts"] += 1
                optimization_stats["total_nfev"] += int(stats.get("nfev", 0))
                optimization_stats["elapsed_sec"] += float(stats.get("elapsed_sec", 0.0))
                if stats.get("accepted"):
                    optimization_stats["accepted"] += 1
                    optimization_stats["improvement_sum"] += float(stats.get("improvement", 0.0))
                    new_ind.uid = old.uid; new_ind.generation = old.generation
                    new_ind.metrics = {}
                    ev._prepare_individual(new_ind, dataset, cfg)
                    pop[i] = new_ind
                parameter_optimizer_history.append(_compact_optimizer_stats(stats))
                by = optimization_stats["by_optimizer"].setdefault(str(cfg.parameter_optimizer), {"attempts": 0, "accepted": 0, "nfev": 0})
                by["attempts"] += 1; by["accepted"] += int(bool(stats.get("accepted"))); by["nfev"] += int(stats.get("nfev", 0))
        for ti, ind in enumerate(pop):
            ind.uid = ti
            ind.generation = start_gen
            ind.island = ti % island_model.island_count if diversity_name == "islands" else -1
        log(f"[neural_sdf_trainer] initial population best sdf_rms={min(p.metrics.get('sdf_rms', 9e9) for p in pop):.5f} "
            f"neural_guidance_delta={neural_guidance_delta:.5f}")

    # --- Nested helpers for advanced loop ---
    def refresh_evaluator(new_dataset: Dict[str, Any]):
        nonlocal evaluator
        if evaluator is None:
            return
        old_stats = copy.deepcopy(evaluator.stats)
        evaluator = MultiFidelityEvaluator(cfg, new_dataset)
        evaluator.stats = old_stats
        evaluator.stats.setdefault("evaluations", 0)

    def apply_individual_result(ind: Any, gen: int, evaluation_stage: Optional[int] = None) -> None:
        nonlocal candidate_counter
        ind.generation = gen - 1
        candidate_counter += 1
        ind.metrics["candidate_count"] = candidate_counter
        ind.metrics["population_size"] = cfg.population
        ind.metrics["generations_completed"] = gen - 1
        ind.metrics["training_time_sec"] = time.time() - tStart
        ind.metrics["neural_guidance_delta"] = neural_guidance_delta
        ind.metrics["error_map_max"] = max((nd.empirical_error for nd in ind.nodes), default=0.0)
        ind.metrics["evaluation_stage"] = int(evaluation_stage if evaluation_stage is not None else ind.metrics.get("evaluation_stage", 3))
        ind.metrics["quant_bits"] = int(cfg.quant_bits)

    def cheap_screen_children(children: List[Any]) -> List[Tuple[float, int]]:
        pos = np.asarray(dataset["pos"], dtype=np.float64)
        ref = np.asarray(dataset["ref"], dtype=np.float64)
        w = np.asarray(dataset["weight"], dtype=np.float64)
        rng_s = np.random.default_rng(int(cfg.seed) + 3301)
        take = min(24, len(pos))
        idx = rng_s.choice(len(pos), size=take, replace=False) if len(pos) > take else np.arange(len(pos))
        p_s = pos[idx]; r_s = ref[idx]; w_s = w[idx]
        scores = []
        for ci, ch in enumerate(children):
            try:
                pred = ch.tree.eval(p_s, ch.dicts, np.zeros(3), cfg.root_half, 2)
                err = pred - r_s
                mse = float(np.sum(w_s * err * err) / max(float(np.sum(w_s)), 1e-9))
                stats = ch.tree.stats(True)
                score = mse + 1e-5 * float(stats["instructions"]) + 1e-4 * float(stats["primitives"])
            except Exception:
                score = 1e12
            scores.append((score, ci))
        scores.sort(key=lambda x: (x[0], x[1]))
        return scores

    def offspring_from_parents(parents: List[Any], gen: int, count: int, samples_pos: np.ndarray,
                               strategy: str, island_idx: int = -1) -> List[Any]:
        from .mutation import MUTATION_ARMS as _ARMS
        children: List[Any] = []
        if not parents:
            return children
        # Diversity estimate for contextual bandit.
        diversity_val = 0.0
        if len(parents) >= 2:
            sample_parents = parents[:min(8, len(parents))]
            try:
                ds = [structural_distance(sample_parents[i], sample_parents[j])
                      for i in range(len(sample_parents)) for j in range(i + 1, len(sample_parents))]
                diversity_val = float(np.mean(ds)) if ds else 0.0
            except Exception:
                diversity_val = 0.0
        recent_improve = 0.0
        if len(history) >= 2:
            try:
                recent_improve = max(0.0, float(history[-2].get("best_fitness", 0.0) - history[-1].get("best_fitness", 0.0)))
            except Exception:
                recent_improve = 0.0
        parent_rank_scale = max(1.0, float(max((getattr(p, "rank", 0) for p in parents), default=1)))

        def _acc_key(ind: Any) -> float:
            return float(ev.solid_accuracy_score(getattr(ind, "metrics", {}) or {}, float(cfg.root_half)))

        def _parsimony_key(ind: Any) -> Tuple:
            m = getattr(ind, "metrics", {}) or {}
            return (int(m.get("primitives", 9999)), int(m.get("instructions", 999999)),
                    int(m.get("serialized_bytes", 10 ** 12)), _acc_key(ind))

        def _reset_offspring(child: Any, pa: Any, pb: Any) -> Any:
            child.nodes = []
            child.generation = gen - 1
            child.parents = (pa.uid, pb.uid)
            child.mutations = []
            child.island = island_idx
            child.metrics = {}
            child.objectives = np.zeros_like(pa.objectives)
            child.objectives_raw = np.zeros_like(pa.objectives_raw)
            child.rank = 0; child.crowding = 0.0; child.scalar_fitness = 1e9
            child.novelty = 0.0; child.mutation_arm = ""; child.before_metrics = {}
            child.mutation_context = []; child.mutation_time = 0.0
            child.mutation_provisional_reward = 0.0
            if hasattr(child, "_eval_signature"):
                delattr(child, "_eval_signature")
            return child

        def _guided_child(kind: str):
            """Create an explicit per-generation attempt to improve accuracy or parsimony."""
            eligible = [p for p in parents if getattr(p, "metrics", None)]
            if not eligible:
                return None
            if kind == "accuracy":
                pa = min(eligible, key=lambda p: (_acc_key(p), int(p.metrics.get("primitives", 9999))))
                arms = ["parameter", "parameter", "change_type", "operator", "add_primitive"]
            else:
                # Parsimony attempt: any candidate with room to drop a primitive/instruction.
                cands = [p for p in eligible
                         if int(p.metrics.get("primitives", 0)) > 1
                         or int(p.metrics.get("instructions", 0)) > 1]
                if not cands:
                    return None
                pa = min(cands, key=_parsimony_key)
                arms = ["simplify", "remove_primitive", "simplify"]
            before_metrics = copy.deepcopy(pa.metrics)
            context = mutation_context(pa, gen, cfg.population, diversity=diversity_val,
                                       archive_improvement=0.0, recent_improvement=recent_improve)
            elapsed_total = 0.0
            chosen = None
            for arm in arms:
                child = _reset_offspring(pa.copy(), pa, pa)
                st_before = child.tree.stats(True)
                ok, invalid_mut, elapsed_mut = ev.apply_mutation_arm(child, rng, samples_pos, cfg, arm, 1.0)
                elapsed_total += elapsed_mut
                if not ok or not ev.validate_individual(child, cfg):
                    continue
                st_after = child.tree.stats(True)
                if kind == "parsimony" and not (
                        st_after["primitives"] < st_before["primitives"]
                        or st_after["instructions"] < st_before["instructions"]):
                    continue
                chosen = (child, arm, invalid_mut)
                break
            if chosen is None:
                return None
            child, arm, invalid_mut = chosen
            child.mutation_arm = arm
            child.mutation_context = list(context)
            child.mutation_time = float(elapsed_total)
            child.before_metrics = before_metrics
            if arm in mutation_bandit.stats:
                provisional = 0.08 if not invalid_mut else -0.30
                mutation_bandit.update(arm, provisional, success=not invalid_mut, invalid=invalid_mut,
                                       accepted=False, improved=False, elapsed=elapsed_total,
                                       evals=1, context=list(context))
                child.mutation_provisional_reward = provisional
            return child

        attempt = 0
        while len(children) < count and attempt < count * 8:
            attempt += 1
            slot = len(children)
            guided = None
            if slot == 0 and count >= 1:
                guided = _guided_child("accuracy")
            elif slot == 1 and count >= 2:
                guided = _guided_child("parsimony")
            if guided is not None:
                guided.uid = int(candidate_counter + gen * 10000 + len(children) + 1)
                children.append(guided)
                continue
            # Parent selection: tournament over Pareto rank/crowding/novelty (or MOEA/D neighborhood).
            if strategy == "moead" and moead_state is not None and len(parents) >= 2:
                sub = len(children) % moead_state.n_weights
                nbrs = [j for j in moead_state.neighborhoods[sub] if j < len(parents)]
                pool_a = [parents[j] for j in nbrs] if nbrs else parents
                pa = pool_a[int(rng.integers(0, len(pool_a)))]
                pb = pool_a[int(rng.integers(0, len(pool_a)))]
            else:
                def tournament():
                    a = parents[int(rng.integers(0, len(parents)))]
                    b = parents[int(rng.integers(0, len(parents)))]
                    ka = _parent_key(a, cfg, strategy); kb = _parent_key(b, cfg, strategy)
                    return a if ka <= kb else b
                pa = tournament(); pb = tournament()
            child = ev.crossover(pa, pb, rng, cfg)
            _reset_offspring(child, pa, pb)
            before_metrics = copy.deepcopy(pa.metrics)
            context = mutation_context(pa, gen, cfg.population, diversity=diversity_val,
                                       archive_improvement=0.0, recent_improvement=recent_improve)
            mutation_info = {"arm": "", "changed": False, "invalid": False, "elapsed": 0.0}
            if rng.random() < cfg.mutation_rate:
                mutation_info = ev.mutate_individual_policy(child, rng, samples_pos, cfg, mutation_bandit,
                                                            context, 1.0)
                sel_arm = str(mutation_info.get("arm", ""))
                if sel_arm and (sel_arm not in mutation_bandit.stats):
                    sel_arm = ""
                if sel_arm:
                    invalid_mut = bool(mutation_info.get("invalid", False))
                    changed_mut = bool(mutation_info.get("changed", False))
                    provisional = 0.05 if (changed_mut and not invalid_mut) else (-0.30 if invalid_mut else -0.08)
                    mutation_bandit.update(
                        sel_arm, provisional, success=changed_mut, invalid=invalid_mut,
                        accepted=False, improved=False,
                        elapsed=float(mutation_info.get("elapsed", 0.0)), evals=1,
                        context=list(mutation_info.get("context", context)))
                    mutation_info["provisional_reward"] = provisional
                    child.mutation_provisional_reward = provisional
                if mutation_info.get("changed"):
                    child.mutation_arm = sel_arm
                    child.mutation_context = list(mutation_info.get("context", context))
                    child.mutation_time = float(mutation_info.get("elapsed", 0.0))
                    child.before_metrics = before_metrics
            # Semantics-preserving simplification is always attempted: it can only reduce
            # instruction/shape count and never enlarges a valid candidate.
            try:
                simplify_individual(child, int(cfg.quant_bits))
            except Exception:
                pass
            if not ev.validate_individual(child, cfg):
                # Fallback: copy a valid parent with cleared residuals.
                child = _reset_offspring(pa.copy(), pa, pa)
            child.uid = int(candidate_counter + gen * 10000 + len(children) + 1)
            children.append(child)
        # Continuous optimization on promising new offspring (cheap screen first).
        if str(cfg.parameter_optimizer) != "none" and children and cfg.optimizer_promote_fraction > 0:
            screen = cheap_screen_children(children)
            k_opt = max(1, int(math.ceil(float(cfg.optimizer_promote_fraction) * len(children))))
            chosen = [children[ci] for _, ci in screen[:k_opt]]
            opt_budget = int(cfg.optimizer_max_evals)
            for ci, child in enumerate(children):
                if child not in chosen:
                    continue
                if int(cfg.max_evals_total) > 0 and optimization_stats["total_nfev"] >= int(cfg.max_evals_total):
                    break
                old_tree = child.tree.copy(); old_dicts = copy.deepcopy(child.dicts)
                before_metrics = child.before_metrics or {}
                new_ind, stats = optimize_individual_parameters(child, cfg, rng, dataset=dataset)
                optimization_stats["attempts"] += 1
                optimization_stats["total_nfev"] += int(stats.get("nfev", 0))
                optimization_stats["elapsed_sec"] += float(stats.get("elapsed_sec", 0.0))
                by = optimization_stats["by_optimizer"].setdefault(str(cfg.parameter_optimizer),
                                                                  {"attempts": 0, "accepted": 0, "nfev": 0})
                by["attempts"] += 1; by["nfev"] += int(stats.get("nfev", 0))
                parameter_optimizer_history.append(_compact_optimizer_stats(stats))
                if stats.get("accepted"):
                    optimization_stats["accepted"] += 1
                    optimization_stats["improvement_sum"] += float(stats.get("improvement", 0.0))
                    by["accepted"] += 1
                    child.tree = new_ind.tree
                    child.dicts = new_ind.dicts
                    child.nodes = []
                    child.before_metrics = before_metrics
                    child.mutations.append("continuous_optimization")
                    if bool(cfg.simplify_candidates):
                        try:
                            simplify_individual(child, int(cfg.quant_bits))
                        except Exception:
                            pass
                    if not ev.validate_individual(child, cfg):
                        child.tree = old_tree; child.dicts = old_dicts
                else:
                    # restore unchanged (optimizer does not mutate on failure but be safe)
                    child.tree = old_tree; child.dicts = old_dicts
        return children

    def save_ckpt(gen: int) -> None:
        nonlocal checkpoint_saved_count
        ckpt_path = cfg.checkpoint_path or os.path.join(cfg.output_dir, "checkpoint.pkl")
        state = {
            "generation": int(gen),
            "seed": int(cfg.seed),
            "config": serialize_config(cfg),
            "config_signature": config_signature(cfg),
            "dataset_identity": dataset_identity(cfg, dataset, val_dataset, mesh_hash),
            "dataset": dataset,
            "val_dataset": val_dataset,
            "population": pop,
            "history": history,
            "rng_state": rng.bit_generator.state,
            "neural_guidance_delta": neural_guidance_delta,
            "neural_info": neural_info,
            "neural_architecture": str(cfg.neural_architecture),
            "neural_state": neural_field.mlp.state_dict() if neural_field is not None else None,
            "pareto_archive": pareto_archive.state_dict(),
            "map_elites": map_elites.state_dict(),
            "novelty_search": novelty_search.state_dict(),
            "mutation_bandit": mutation_bandit.state_dict(),
            "moead_state": moead_state.state_dict() if moead_state is not None else None,
            "island_state": island_model.stats(),
            "parameter_optimizer_history": parameter_optimizer_history[-500:],
            "mutation_history": mutation_history[-500:],
            "refinement_history": refinement_history,
            "active_learning_history": active_learning_history,
            "active_learner_state": active_learner.state_dict() if active_learner is not None else None,
            "classifier": classifier,
            "classifier_info": classifier_info,
            "proposal_history": proposal_history[-500:],
            "optimization_stats": optimization_stats,
            "evaluation_stats": evaluator.stats if evaluator is not None else {},
            "evaluation_cache": evaluator.cache if evaluator is not None else {},
            "evaluation_cache_order": evaluator.cache_order if evaluator is not None else [],
            "candidate_counter": candidate_counter,
            "checkpoint_version": CHECKPOINT_VERSION,
        }
        try:
            save_checkpoint(ckpt_path, state)
            checkpoint_saved_count += 1
        except Exception as exc:
            log(f"[neural_sdf_trainer] checkpoint save failed: {exc}")

    def record_pending_mutation_rewards(current_pop: List[Any], accepted_uids: set) -> None:
        for ind in current_pop:
            arm = getattr(ind, "mutation_arm", "")
            if not arm:
                continue
            before = getattr(ind, "before_metrics", {}) or {}
            after = ind.metrics or {}
            accepted = ind.uid in accepted_uids
            reward = compute_mutation_reward(before, after, accepted=accepted,
                                             archive_improved=bool(ind.metrics.get("archive_improved", False)),
                                             novelty_delta=float(ind.metrics.get("novelty_delta", 0.0)),
                                             invalid=not bool(after),
                                             elapsed=float(getattr(ind, "mutation_time", 0.0)),
                                             eval_cost=int(after.get("instructions", 0)))
            context = getattr(ind, "mutation_context", []) or []
            mutation_bandit.observe_outcome(
                arm, reward, provisional=float(getattr(ind, "mutation_provisional_reward", 0.0)),
                accepted=accepted,
                improved=float(after.get("sdf_rms", 1e9)) < float(before.get("sdf_rms", 1e9)),
                context=context)
            mutation_history.append({"generation": ind.generation, "arm": arm, "reward": reward,
                                     "accepted": accepted, "before_rms": float(before.get("sdf_rms", 0.0)),
                                     "after_rms": float(after.get("sdf_rms", 0.0))})
            ind.mutation_arm = ""
            ind.mutation_provisional_reward = 0.0
            ind.before_metrics = {}
            ind.metrics.pop("pending_arm", None)

    def apply_novelty_archives(current_pop: List[Any]) -> None:
        for ind in current_pop:
            if ind.metrics:
                pareto_archive.insert(ind)
        if diversity_name == "novelty" or diversity_name == "islands":
            novelty_scores = [novelty_search.novelty_score(ind) for ind in current_pop]
            for ind, sc in zip(current_pop, novelty_scores):
                ind.novelty = float(sc)
                ind.metrics["novelty"] = float(sc)
            # Update archive with valid high-novelty or random archive members.
            for ind, sc in zip(current_pop, novelty_scores):
                novelty_search.update(ind, sc)
        if diversity_name == "map-elites":
            map_elites.update(current_pop)

    def inject_diversity_survivors(next_pop: List[Any], target: int, gen: int) -> List[Any]:
        if not next_pop:
            return next_pop
        if diversity_name == "map-elites" and len(map_elites.cells) > 0:
            elites = map_elites.elites(limit=min(max(1, int(cfg.elitism)), max(1, target // 3)))
            for e in elites:
                if len(next_pop) >= target:
                    # Replace a duplicate / worst member if this elite has a new genotype.
                    existing = {genotype_signature(x, int(cfg.quant_bits)) for x in next_pop}
                    sig = genotype_signature(e, int(cfg.quant_bits))
                    if sig in existing:
                        continue
                    worst = max(range(len(next_pop)), key=lambda i: _parent_key(next_pop[i], cfg, "nsga2"))
                    copy_e = e.copy(); copy_e.nodes = []; copy_e.metrics = {}; copy_e.uid = int(candidate_counter + gen * 10000 + 9000 + len(next_pop))
                    next_pop[worst] = copy_e
                else:
                    copy_e = e.copy(); copy_e.nodes = []; copy_e.metrics = {}; copy_e.uid = int(candidate_counter + gen * 10000 + 9000 + len(next_pop))
                    next_pop.append(copy_e)
        if diversity_name == "novelty" and len(novelty_search.archive) > 0 and target >= 4:
            n_inject = max(1, target // 10)
            for k in range(n_inject):
                e = novelty_search.archive[int(rng.integers(0, len(novelty_search.archive)))].copy()
                e.nodes = []; e.metrics = {}; e.uid = int(candidate_counter + gen * 10000 + 7000 + k)
                if len(next_pop) >= target:
                    worst = max(range(len(next_pop)), key=lambda i: _parent_key(next_pop[i], cfg, "nsga2"))
                    next_pop[worst] = e
                else:
                    next_pop.append(e)
        return next_pop[:target] if len(next_pop) > target else next_pop

    def _eval_signature_key() -> Tuple:
        return (str(dataset.get("dataset_hash", "")), int(len(dataset["pos"])),
                int(getattr(cfg, "quant_bits", 16)), str(cfg.evaluation_strategy))

    def evaluate_members(members: List[Any], generation_label: int, force: bool = False) -> int:
        """Evaluate any members lacking current-dataset metrics; returns count evaluated."""
        if not members:
            return 0
        sig = _eval_signature_key()
        multi_fidelity = evaluator is not None and str(cfg.evaluation_strategy) == "multi-fidelity"
        todo = [ind for ind in members
                if force or getattr(ind, "_eval_signature", None) != sig or not getattr(ind, "metrics", None)
                or (multi_fidelity and int(ind.metrics.get("evaluation_stage", 3)) < 3)]
        if not todo:
            return 0
        if evaluator is not None and str(cfg.evaluation_strategy) == "multi-fidelity":
            t_eval = time.perf_counter()
            evaluator.evaluate_population(todo)
            for ind in todo:
                apply_individual_result(ind, generation_label, ind.metrics.get("evaluation_stage", 1))
                ind._eval_signature = sig
            evaluation_history.append({
                "generation": generation_label - 1,
                "evaluations": evaluator.stats.get("evaluations", 0),
                "cache_hits": evaluator.stats.get("cache_hits", 0),
                "stage1": evaluator.stats.get("stage1", 0),
                "stage2": evaluator.stats.get("stage2", 0),
                "stage3": evaluator.stats.get("stage3", 0),
                "early_rejected": evaluator.stats.get("early_rejected", 0),
                "wall_time_sec": time.perf_counter() - t_eval})
        else:
            for ind in todo:
                ev._prepare_individual(ind, dataset, cfg)
                apply_individual_result(ind, generation_label, 3)
                ind._eval_signature = sig
        return len(todo)

    def score_population(pop_list: List[Any]) -> Dict[str, Any]:
        if not pop_list:
            return {}
        if diversity_name == "islands":
            islands = island_model.split(pop_list)
            for isl_i, isl in enumerate(islands):
                if not isl:
                    continue
                strat_i = island_model.strategy_for(isl_i)
                _assign_fitness_for_strategy(
                    isl, strat_i, cfg, ev,
                    moead_state=moead_state if strat_i == "moead" else None,
                    novelty_search=novelty_search if diversity_name == "islands" else None)
                for ind in isl:
                    ind.island = isl_i
            return {"method": "islands", "strategies": island_model.strategies}
        return _assign_fitness_for_strategy(
            pop_list, str(cfg.evolution_strategy), cfg, ev, moead_state=moead_state,
            novelty_search=novelty_search if diversity_name == "novelty" else None)

    def record_generation_history(pop_list: List[Any], generation_index: int,
                                  strategy_info: Optional[Dict[str, Any]] = None) -> Optional[dict]:
        if not pop_list:
            return None
        valid = [i for i in pop_list if isinstance(getattr(i, "metrics", None), dict) and i.metrics]
        if not valid:
            return None
        def _acc(ind: Any) -> float:
            return float(ev.solid_accuracy_score(ind.metrics, float(cfg.root_half)))
        best_bal = min(valid, key=lambda i: ev.weighted_fitness(i, cfg))
        best_acc = min(valid, key=_acc)
        best_rms = min(valid, key=lambda i: (float(i.metrics.get("sdf_rms", 1e9)),
                                             float(i.metrics.get("volume_rms", 1e9)),
                                             int(i.metrics.get("primitives", 9999))))
        best_pars = min(valid, key=lambda i: (int(i.metrics.get("primitives", 9999)),
                                              int(i.metrics.get("instructions", 999999)),
                                              int(i.metrics.get("serialized_bytes", 10 ** 12)), _acc(i)))
        avg_fit = float(np.mean([ev.weighted_fitness(i, cfg) for i in valid]))
        strategy_info = strategy_info or {}
        front_size = len(pareto_archive.entries)
        try:
            fronts = strategy_info.get("fronts") or []
            if isinstance(fronts, list) and fronts and isinstance(fronts[0], list):
                front_size = len(fronts[0])
            else:
                front_indices = adv_non_dominated_sort([i.objectives for i in valid])
                front_size = len(front_indices[0]) if front_indices else len(pareto_archive.entries)
        except Exception:
            pass
        diversity_mean = 0.0
        if len(valid) >= 2:
            try:
                sample = valid[:min(6, len(valid))]
                pairs = [structural_distance(sample[i], sample[j])
                         for i in range(len(sample)) for j in range(i + 1, len(sample))]
                diversity_mean = float(np.mean(pairs)) if pairs else 0.0
            except Exception:
                diversity_mean = 0.0
        rec = {
            "generation": int(generation_index),
            "best_sdf_rms": float(best_rms.metrics.get("sdf_rms", 0.0)),
            "best_volume_rms": float(best_acc.metrics.get("volume_rms", best_acc.metrics.get("sdf_rms", 0.0))),
            "best_sign_mismatch_rate": float(best_acc.metrics.get("sign_mismatch_rate", 0.0)),
            "best_surface_rms": float(best_acc.metrics.get("surface_rms", 0.0)),
            "best_surface_max": float(best_acc.metrics.get("surface_max", 0.0)),
            "best_normal_mean_deg": float(best_acc.metrics.get("normal_mean_deg", 0.0)),
            "best_fitness": float(ev.weighted_fitness(best_bal, cfg)),
            "best_accuracy_score": float(_acc(best_acc)),
            "avg_fitness": avg_fit,
            "primitives": int(best_bal.metrics.get("primitives", 0)),
            "min_primitives": int(best_pars.metrics.get("primitives", 0)),
            "instructions": int(best_bal.metrics.get("instructions", 0)),
            "min_instructions": int(min(int(i.metrics.get("instructions", 10 ** 9)) for i in valid)),
            "nodes": int(best_bal.metrics.get("nodes", 0)),
            "dictionary": int(best_bal.metrics.get("dictionary_entries", 0)),
            "serialized_bytes": int(best_bal.metrics.get("serialized_bytes", 0)),
            "min_serialized_bytes": int(min(int(i.metrics.get("serialized_bytes", 10 ** 12)) for i in valid)),
            "fldd_valid": bool(best_bal.metrics.get("flld_valid", False)),
            "pareto_front_size": int(front_size),
            "archive_size": len(pareto_archive),
            "archive_hypervolume": float(pareto_archive.hypervolume_history[-1]) if pareto_archive.hypervolume_history else 0.0,
            "archive_coverage": float(pareto_archive.coverage()),
            "map_elites_size": len(map_elites),
            "map_elites_coverage": float(map_elites.coverage()) if diversity_name == "map-elites" else 0.0,
            "novelty_mean": float(np.mean([getattr(i, "novelty", 0.0) for i in valid])),
            "diversity": diversity_mean,
            "candidate_count": int(candidate_counter),
            "active_learning_samples": int(sum(h.get("added", 0) for h in active_learning_history)),
            "evaluation_stage_avg": float(np.mean([i.metrics.get("evaluation_stage", 3) for i in valid])),
        }
        if "lod_weighted_error" in best_bal.metrics:
            rec["best_lod_weighted_error"] = float(best_bal.metrics.get("lod_weighted_error", 0.0))
        if "topology_discrepancy" in best_bal.metrics:
            rec["best_topology_discrepancy"] = float(best_bal.metrics.get("topology_discrepancy", 0.0))
        prev = history[-1] if history else None
        if prev is not None:
            rec["improved_sdf_rms_vs_prev"] = bool(rec["best_sdf_rms"] < float(prev.get("best_sdf_rms", 1e18)) - 1e-12)
            rec["improved_primitives_vs_prev"] = bool(rec["min_primitives"] < int(prev.get("min_primitives", prev.get("primitives", 10 ** 9))))
            rec["improved_fitness_vs_prev"] = bool(rec["best_fitness"] < float(prev.get("best_fitness", 1e18)) - 1e-12)
            rec["improved_accuracy_vs_prev"] = bool(rec["best_accuracy_score"] < float(prev.get("best_accuracy_score", 1e18)) - 1e-12)
        history.append(rec)
        log(f"[neural_sdf_trainer] gen {generation_index}: best rms={rec['best_sdf_rms']:.5f} "
            f"vol={rec['best_volume_rms']:.5f} sign={rec['best_sign_mismatch_rate']:.4f} "
            f"surf_max={rec['best_surface_max']:.5f} prims={rec['primitives']} min_prims={rec['min_primitives']} "
            f"fitness={rec['best_fitness']:.4f} bytes={rec['serialized_bytes']}/{rec['min_serialized_bytes']} "
            f"archive={rec['archive_size']} moe={rec['map_elites_size']} hv={rec['archive_hypervolume']:.4f}")
        if cfg.status_callback:
            cfg.status_callback({"generation": generation_index, "best": rec, "population": len(pop_list),
                                 "history": history, "pareto_count": rec["pareto_front_size"],
                                 "archive": pareto_archive.coverage_stats(), "map_elites": map_elites.stats(),
                                 "mutation_bandit": mutation_bandit.stats_payload(),
                                 "optimization": optimization_stats})
        if cfg.status_dict is not None:
            cfg.status_dict.update({"generation": generation_index, "best": rec, "population": len(pop_list),
                                    "history": history, "pareto_count": rec["pareto_front_size"],
                                    "archive": pareto_archive.coverage_stats(), "map_elites": map_elites.stats(),
                                    "mutation_bandit": mutation_bandit.stats_payload(),
                                    "optimization": optimization_stats, "phase": "evolving"})
        return rec

    def enforce_champion_elites(next_pop: List[Any], pool: List[Any], target: int) -> List[Any]:
        """Guarantee non-worsening survival of error, accuracy, balanced and parsimony champions."""
        if not next_pop or target <= 0:
            return next_pop[:target]
        valid_pool = [p for p in pool if isinstance(getattr(p, "metrics", None), dict) and p.metrics]
        if not valid_pool:
            return next_pop[:target]

        def _sig(ind: Any) -> str:
            return genotype_signature(ind, int(cfg.quant_bits))

        def _acc(ind: Any) -> float:
            return float(ev.solid_accuracy_score(ind.metrics, float(cfg.root_half)))

        specs = [
            lambda i: ev.weighted_fitness(i, cfg),
            _acc,
            lambda i: (int(i.metrics.get("primitives", 9999)), int(i.metrics.get("instructions", 999999)),
                       int(i.metrics.get("serialized_bytes", 10 ** 12)), _acc(i)),
            lambda i: (float(i.metrics.get("sdf_rms", 1e9)), float(i.metrics.get("volume_rms", 1e9)),
                       int(i.metrics.get("primitives", 9999))),
            lambda i: (int(i.metrics.get("serialized_bytes", 10 ** 12)), _acc(i)),
        ]
        mandatory: List[Any] = []
        seen_mandatory = set()
        for key in specs:
            if len(mandatory) >= target:
                break
            best = min(valid_pool, key=key)
            sig = _sig(best)
            if sig in seen_mandatory:
                continue
            seen_mandatory.add(sig)
            mandatory.append(best)
        for champ in mandatory:
            if any(_sig(x) == _sig(champ) for x in next_pop):
                continue
            mand_sigs = {_sig(c) for c in mandatory}
            victims = [i for i, x in enumerate(next_pop) if _sig(x) not in mand_sigs]
            champ_copy = champ.copy()
            if len(next_pop) < target:
                next_pop.append(champ_copy)
            elif victims:
                def _victim_score(i: int) -> float:
                    x = next_pop[i]
                    if not isinstance(getattr(x, "metrics", None), dict) or not x.metrics:
                        return 1e18
                    try:
                        return float(ev.weighted_fitness(x, cfg))
                    except Exception:
                        return 1e17
                worst_i = max(victims, key=_victim_score)
                next_pop[worst_i] = champ_copy
        return next_pop[:target]

    # --- Generations ---
    for gen in range(start_gen + 1, int(cfg.generations) + 1):
        if cfg.pause_event is not None:
            while cfg.pause_event.is_set():
                if cfg.stop_event is not None and cfg.stop_event.is_set():
                    break
                if cfg.status_dict is not None:
                    cfg.status_dict["paused"] = True
                time.sleep(0.05)
            if cfg.status_dict is not None:
                cfg.status_dict["paused"] = False
        if cfg.stop_event is not None and cfg.stop_event.is_set():
            log(f"[neural_sdf_trainer] stop requested before generation {gen}")
            break
        if time.time() - tStart > cfg.time_limit:
            log(f"[neural_sdf_trainer] time limit reached before generation {gen}")
            break
        # Evaluate current population (re-use metrics when the dataset is unchanged).
        evaluate_members(pop, gen)
        # Score, update archives and record generation best/improvement history.
        strategy_info = score_population(pop)
        apply_novelty_archives(pop)
        for ind in pop:
            ind.metrics["archive_improved"] = 1.0 if any(
                genotype_signature(ind, int(cfg.quant_bits)) == genotype_signature(e, int(cfg.quant_bits))
                for e in pareto_archive.entries) else 0.0
        record_generation_history(pop, gen - 1, strategy_info)
        best = min(pop, key=lambda i: ev.weighted_fitness(i, cfg)) if pop else None
        if time.time() - tStart > cfg.time_limit:
            log(f"[neural_sdf_trainer] time limit reached after generation {gen - 1}; finalizing")
            save_ckpt(gen - 1)
            break
        train_pos = np.asarray(dataset["pos"], dtype=np.float64)
        surf_mask = np.asarray(dataset.get("proximity", np.zeros(len(train_pos)))) < cfg.root_half * 0.12
        surf_samples = train_pos[surf_mask] if np.any(surf_mask) else train_pos

        target = int(cfg.population)
        all_children: List[Any] = []
        if diversity_name == "islands":
            islands = island_model.split(pop)
            new_islands: List[List[Any]] = []
            for isl_i, isl in enumerate(islands):
                if not isl:
                    new_islands.append([])
                    continue
                strat_i = island_model.strategy_for(isl_i)
                size_i = len(isl)
                children_island = offspring_from_parents(isl, gen, size_i, surf_samples, strat_i, island_idx=isl_i)
                # Evaluate offspring BEFORE selection so newcomers compete on real metrics.
                evaluate_members(children_island, gen + 1)
                all_children.extend(children_island)
                pool_i = [x.copy() for x in isl] + children_island
                for x in pool_i:
                    x.island = isl_i
                sel_i, _ = _select_survivors(pool_i, size_i, strat_i, cfg, ev,
                                             moead_state=moead_state if strat_i == "moead" else None,
                                             novelty_search=novelty_search,
                                             nsga3_ref=None)
                new_islands.append(sel_i)
            new_islands = island_model.migrate(new_islands, gen)
            next_pop = island_model.flatten(new_islands)
            protected_pool = [x.copy() for x in pop] + all_children
            # If migration changed size, trim/pad to target from combined pool.
            if len(next_pop) != target and len(next_pop) > target:
                next_pop = next_pop[:target]
            elif len(next_pop) < target:
                extra = [x.copy() for x in pop[:max(0, target - len(next_pop))]]
                next_pop.extend(extra)
        else:
            full_parents = pop
            children = offspring_from_parents(full_parents, gen, target, surf_samples,
                                              str(cfg.evolution_strategy))
            # Evaluate offspring BEFORE survivor selection (previously unevaluated zero-objective
            # children displaced all elites and generation-to-generation learning stalled).
            evaluate_members(children, gen + 1)
            all_children = list(children)
            protected_pool = [x.copy() for x in pop] + children
            next_pop, sel_info = _select_survivors(protected_pool, target, str(cfg.evolution_strategy),
                                                   cfg, ev, moead_state=moead_state,
                                                   novelty_search=novelty_search if diversity_name == "novelty" else None,
                                                   nsga3_ref=None)
        next_pop = inject_diversity_survivors(next_pop, target, gen)
        # Always retain previous/current best champions so best error, accuracy, balanced score and
        # fewest-primitive structure can never regress from one generation to the next.
        next_pop = enforce_champion_elites(next_pop, protected_pool, target)
        selected_uids = {int(x.uid) for x in next_pop}
        # Update bandit rewards for this generation's offspring (accepted = survived into next gen).
        record_pending_mutation_rewards(all_children, selected_uids)
        for child in next_pop:
            child.generation = gen
            child.mutation_arm = ""
            child.before_metrics = {}
            child.mutation_context = []
            child.mutation_time = 0.0
            child.mutation_provisional_reward = 0.0
            child.rank = 0; child.crowding = 0.0; child.scalar_fitness = 1e9; child.novelty = 0.0
            if isinstance(getattr(child, "metrics", None), dict) and child.metrics:
                child.metrics["generations_completed"] = gen
                child.metrics["population_size"] = int(cfg.population)
            elif hasattr(child, "_eval_signature"):
                # Diversity-injected copies have cleared metrics and must be evaluated next gen.
                delattr(child, "_eval_signature")
        # Active learning at configured interval.
        if active_learner is not None and int(cfg.active_learning_interval) > 0 and \
                (gen % int(cfg.active_learning_interval) == 0) and best is not None and \
                len(dataset["pos"]) < int(cfg.samples) + int(cfg.active_learning_max_total):
            try:
                best_model = best.to_model(cfg)
                al = active_learner.propose(best_model, neural_field,
                                            max_points=int(cfg.active_learning_batch), add_to_dataset=True)
                if al.get("added", 0) > 0:
                    active_learning_history.append(al["history"])
                    dataset = active_learner.dataset
                    dataset["dataset_hash"] = dataset_content_hash(dataset)
                    refresh_evaluator(dataset)
                    # Retrain neural proposal field on augmented training samples (never validation).
                    if cfg.use_neural and int(cfg.epochs) > 0:
                        neural_field, neural_info = train_neural_field(
                            dataset, root_half=cfg.root_half, epochs=int(cfg.epochs), seed=int(cfg.seed),
                            device=cfg.device, hidden=cfg.hidden, architecture=str(cfg.neural_architecture),
                            loss_weights=dict(cfg.neural_loss_weights or {}) if str(cfg.neural_architecture) != "mlp" else None,
                            siren_config={"hidden": int(cfg.siren_hidden), "layers": int(cfg.siren_layers),
                                          "first_omega": float(cfg.siren_first_omega),
                                          "hidden_omega": float(cfg.siren_hidden_omega)} if str(cfg.neural_architecture) == "siren" else None,
                            hash_config={"levels": int(cfg.hash_levels), "features": int(cfg.hash_features),
                                         "table_size": int(cfg.hash_table_size),
                                         "base_resolution": int(cfg.hash_base_resolution),
                                         "growth": float(cfg.hash_growth)} if str(cfg.neural_architecture) == "hash-mlp" else None,
                            ensemble_size=int(cfg.ensemble_size))
                    history[-1]["active_learning_added"] = int(al.get("added", 0))
                    log(f"[neural_sdf_trainer] active learning round {active_learner.rounds}: +{al.get('added', 0)} exact samples "
                        f"(total {len(dataset['pos'])})")
            except Exception as exc:
                log(f"[neural_sdf_trainer] active learning skipped: {exc}")
        pop = next_pop[:int(cfg.population)]
        if int(cfg.checkpoint_interval) > 0 and gen % int(cfg.checkpoint_interval) == 0:
            save_ckpt(gen)

    # --- Final full evaluation and multi-candidate adaptive refinement ---
    log("[neural_sdf_trainer] final adaptive refinement and validation")
    if not pop:
        raise RuntimeError("no individuals available for final export")
    for ind in pop:
        if evaluator is not None and str(cfg.evaluation_strategy) == "multi-fidelity":
            # Force exact stage 3 for final candidates.
            res = evaluator.evaluate_stage(ind, 3, compute_normal=True,
                                           topology=bool(cfg.topology_loss),
                                           lods=bool(cfg.optimize_lods), force=True)
            ind.metrics = {**ind.metrics, **res["metrics"]}
            ind.objectives_raw = np.asarray(res["objectives_raw"], dtype=np.float64)
            ind.objectives = np.asarray(res["objectives"], dtype=np.float64)
            ind.scalar_fitness = ev.weighted_fitness(ind, cfg)
            ind.metrics["evaluation_stage"] = 3
        else:
            ev._prepare_individual(ind, dataset, cfg, force_full=True)
        apply_individual_result(ind, max(1, len(history) + 1), 3)
        ind._eval_signature = _eval_signature_key()
    record_pending_mutation_rewards(pop, {x.uid for x in pop})
    try:
        pop_fronts = ev.assign_ranks(pop)
    except Exception:
        pop_fronts = []
    # Record the final selected generation and refresh archives before refinement/export.
    final_generation_index = int(len(history))
    try:
        final_strategy_info = score_population(pop)
        apply_novelty_archives(pop)
        record_generation_history(pop, final_generation_index, final_strategy_info)
    except Exception as exc:
        log(f"[neural_sdf_trainer] final history update skipped: {exc}")
    # Collect multiple distinct Pareto candidates for refinement.
    pre_refine_selected = ev.select_pareto_solutions(pop, cfg)
    refine_targets: List[Any] = []
    seen_sigs = set()
    ordered_names = ["maximum_accuracy", "balanced", "maximum_compression", "minimum_gpu_cost", "minimum_memory", "custom_budget"]
    for nm in ordered_names:
        cand = pre_refine_selected.get(nm)
        if cand is None:
            continue
        sig = genotype_signature(cand, int(cfg.quant_bits))
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            refine_targets.append(cand)
    # Add top archive candidates if fewer than requested.
    if len(refine_targets) < int(cfg.refine_pareto_candidates):
        for cand in sorted(pareto_archive.entries, key=lambda x: ev.weighted_fitness(x, cfg)):
            sig = genotype_signature(cand, int(cfg.quant_bits))
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                refine_targets.append(cand)
            if len(refine_targets) >= int(cfg.refine_pareto_candidates):
                break
    refine_targets = refine_targets[:max(1, int(cfg.refine_pareto_candidates))]
    if cfg.enable_refinement and cfg.adaptive_probe_budget > 0 and refine_targets:
        per_budget = max(64, int(cfg.adaptive_probe_budget) // len(refine_targets))
        for ti, ind in enumerate(refine_targets):
            ev_ref = ev.ReferenceEvaluator(bvh, budget=per_budget)
            snapshot = ind.copy()
            before_score = ev.solid_accuracy_score(snapshot.metrics, float(cfg.root_half))
            before_sign = float(snapshot.metrics.get("sign_mismatch_rate", 0.0))
            accepted = False
            try:
                nodes_before = len(ind.nodes)
                added = ev.refine_individual_spatial(ind, dataset, cfg, ev_ref, rng,
                                                     max_new_nodes=max(8, cfg.max_nodes - len(ind.nodes)),
                                                     target_error=cfg.error_target, force_min_depth=0)
                ev._prepare_individual(ind, dataset, cfg, force_full=True)
                after_score = ev.solid_accuracy_score(ind.metrics, float(cfg.root_half))
                after_sign = float(ind.metrics.get("sign_mismatch_rate", 0.0))
                accepted = bool(ind.metrics.get("flld_valid", True)
                                and after_score <= before_score + 1e-6
                                and after_sign <= before_sign + 0.01)
                if not accepted:
                    # Roll back a refinement that worsened solid-volume/surface accuracy.
                    ind.tree = snapshot.tree
                    ind.dicts = snapshot.dicts
                    ind.nodes = snapshot.nodes
                    ind.metrics = snapshot.metrics
                    ind.objectives_raw = snapshot.objectives_raw
                    ind.objectives = snapshot.objectives
                    ind.scalar_fitness = snapshot.scalar_fitness
                rec = {"candidate": ti, "uid": int(ind.uid), "nodes_added": int(added if accepted else 0),
                       "nodes_before": int(nodes_before), "nodes_after": len(ind.nodes),
                       "accepted": bool(accepted),
                       "score_before": float(before_score),
                       "score_after": float(after_score if accepted else before_score),
                       "sign_mismatch_before": float(before_sign),
                       "sign_mismatch_after": float(after_sign if accepted else before_sign),
                       "probes_used": int(ev_ref.used), "probe_budget": int(ev_ref.budget),
                       "error_map_max": float(max((nd.empirical_error for nd in ind.nodes), default=0.0)),
                       "optimizer_strategy": str(cfg.evolution_strategy)}
                refinement_history.append(rec)
                log(f"[neural_sdf_trainer] refined candidate {ti} (uid {ind.uid}): +{rec['nodes_added']} nodes, "
                    f"probes {ev_ref.used}/{ev_ref.budget}, accepted={accepted}, error-map max {rec['error_map_max']:.5f}")
            except Exception as exc:
                log(f"[neural_sdf_trainer] refinement skipped: {exc}")
    pop.sort(key=lambda i: ev.weighted_fitness(i, cfg))
    try:
        fronts = ev.assign_ranks(pop)
    except Exception:
        fronts = []
    # Include historical archive entries in Pareto export candidates.
    combined_candidates: List[Any] = list(pop)
    seen_pool = {genotype_signature(x, int(cfg.quant_bits)) for x in combined_candidates}
    for arch_idx in sorted(pareto_archive.entries, key=lambda x: ev.weighted_fitness(x, cfg)):
        sig = genotype_signature(arch_idx, int(cfg.quant_bits))
        if sig not in seen_pool:
            seen_pool.add(sig)
            combined_candidates.append(arch_idx)
    # Ensure combined candidates have current metrics (archive entries already evaluated).
    try:
        ev.assign_ranks(combined_candidates)
    except Exception:
        pass
    selected = ev.select_pareto_solutions(combined_candidates, cfg)
    validation_cache: Dict[int, dict] = {}
    for name, ind in selected.items():
        key = id(ind)
        if key not in validation_cache:
            try:
                model_sel = ind.to_model(cfg)
                eval_model_sel = quantized_copy(model_sel, int(cfg.quant_bits)) if bool(cfg.quantization_aware) else model_sel
                vm = ev.evaluate_metrics(eval_model_sel, val_dataset, terms=2, compute_normal=True)
                vm["quant_bits"] = int(cfg.quant_bits)
                validation_cache[key] = vm
                ind.metrics["validation"] = vm
                ind.metrics["validation_sdf_rms"] = vm["sdf_rms"]
                ind.metrics["validation_surface_max"] = vm["surface_max"]
                ind.metrics["validation_normal_deg"] = vm["normal_mean_deg"]
                ind.metrics["validation_volume_rms"] = vm.get("volume_rms", vm["sdf_rms"])
                ind.metrics["validation_sign_mismatch_rate"] = vm.get("sign_mismatch_rate", 0.0)
                ind.metrics["validation_volume_sign_accuracy"] = vm.get("volume_sign_accuracy", 1.0)
            except Exception as exc:
                validation_cache[key] = {"error": str(exc)}
                ind.metrics["validation_error"] = str(exc)
        else:
            vm = validation_cache[key]
            ind.metrics["validation"] = vm
            if "error" not in vm:
                ind.metrics["validation_sdf_rms"] = vm.get("sdf_rms", 0.0)
                ind.metrics["validation_surface_max"] = vm.get("surface_max", 0.0)
                ind.metrics["validation_normal_deg"] = vm.get("normal_mean_deg", 0.0)
                ind.metrics["validation_volume_rms"] = vm.get("volume_rms", vm.get("sdf_rms", 0.0))
                ind.metrics["validation_sign_mismatch_rate"] = vm.get("sign_mismatch_rate", 0.0)
                ind.metrics["validation_volume_sign_accuracy"] = vm.get("volume_sign_accuracy", 1.0)
    training_time = time.time() - tStart
    for ind in combined_candidates:
        ind.metrics["candidate_count"] = candidate_counter
        ind.metrics["pareto_count"] = len(fronts[0]) if fronts else 1
        ind.metrics["population_size"] = cfg.population
        ind.metrics["generations_completed"] = max(0, int(len(history) - 1))
        ind.metrics["training_time_sec"] = training_time
        ind.metrics["neural_guidance_delta"] = neural_guidance_delta
        ind.metrics["error_map_max"] = max((nd.empirical_error for nd in ind.nodes), default=0.0)
    advanced_summary = _json_safe({
        "checkpoint_version": CHECKPOINT_VERSION,
        "preset": str(cfg.preset),
        "evolution_strategy": str(cfg.evolution_strategy),
        "parameter_optimizer": str(cfg.parameter_optimizer),
        "mutation_policy": str(cfg.mutation_policy),
        "diversity_strategy": str(cfg.diversity_strategy),
        "neural_architecture": str(cfg.neural_architecture),
        "evaluation_strategy": str(cfg.evaluation_strategy),
        "active_learning": bool(cfg.active_learning),
        "topology_loss": bool(cfg.topology_loss),
        "optimize_lods": bool(cfg.optimize_lods),
        "quantization_aware": bool(cfg.quantization_aware),
        "config": serialize_config(cfg),
        "dataset_identity": dataset_identity(cfg, dataset, val_dataset, mesh_hash),
        "archive": pareto_archive.coverage_stats(),
        "archive_hypervolume_history": pareto_archive.hypervolume_history,
        "map_elites": map_elites.stats(),
        "novelty": {"archive_size": len(novelty_search.archive), "insertions": novelty_search.insertions},
        "mutation_bandit": mutation_bandit.stats_payload(),
        "optimization": optimization_stats,
        "parameter_optimizer_history_count": len(parameter_optimizer_history),
        "parameter_optimizer_history": parameter_optimizer_history[-20:],
        "mutation_history_count": len(mutation_history),
        "mutation_history": mutation_history[-20:],
        "evaluation_stats": evaluator.stats if evaluator is not None else {},
        "evaluation_history": evaluation_history,
        "islands": island_model.stats(),
        "active_learning_history": active_learning_history,
        "active_learner": active_learner.state_dict() if active_learner is not None else None,
        "classifier": classifier_info,
        "proposal_history": proposal_history[-20:],
        "refinement_history": refinement_history,
        "lipschitz_note": "lipschitz_empirical and gradient_mag_dev are sampled empirical diagnostics, not certified proofs",
        "topology_note": "voxel topology diagnostics are empirical sampled descriptors, not formal topological certifications",
        "notes": "All advanced neural/evolutionary computation is training-time only; export is FLDD type 14 analytical.",
    })
    # --- Export selected models, Pareto variants and LODs (legacy-compatible layout) ---
    selected_name = cfg.pareto_selection if cfg.pareto_selection in selected else "balanced"
    model_dir = cfg.output_dir
    pareto_dir = os.path.join(model_dir, "pareto")
    os.makedirs(pareto_dir, exist_ok=True)
    exported_files: Dict[str, Any] = {}
    pareto_meta: List[dict] = []
    canonical_json_by_ind: Dict[int, Any] = {}
    for name, ind in selected.items():
        meta_summary = {
            "name": name, "uid": int(ind.uid), "generation": int(ind.generation),
            "sdf_rms": float(ind.metrics.get("sdf_rms", 0.0)),
            "surface_rms": float(ind.metrics.get("surface_rms", 0.0)),
            "surface_max": float(ind.metrics.get("surface_max", 0.0)),
            "volume_rms": float(ind.metrics.get("volume_rms", 0.0)),
            "sign_mismatch_rate": float(ind.metrics.get("sign_mismatch_rate", 0.0)),
            "volume_sign_accuracy": float(ind.metrics.get("volume_sign_accuracy", 1.0)),
            "normal_mean_deg": float(ind.metrics.get("normal_mean_deg", 0.0)),
            "primitives": int(ind.metrics.get("primitives", 0)),
            "instructions": int(ind.metrics.get("instructions", 0)),
            "dictionary_entries": int(ind.metrics.get("dictionary_entries", 0)),
            "nodes": int(ind.metrics.get("nodes", 0)),
            "serialized_bytes": int(ind.metrics.get("serialized_bytes", 0)),
            "fldd_bytes": int(ind.metrics.get("fldd_bytes", 0)),
            "fldd_valid": bool(ind.metrics.get("flld_valid", False)),
            "memory_bytes": int(ind.metrics.get("memory_bytes", 0)),
            "gpu_eval_cost": float(ind.metrics.get("gpu_eval_cost", 0.0)),
            "validation": ind.metrics.get("validation", {}),
            "objectives_raw": [float(x) for x in ind.objectives_raw],
            "objective_names": ev.OBJECTIVE_KEYS,
        }
        pareto_meta.append(meta_summary)
        key = id(ind)
        canonical = canonical_json_by_ind.get(key)
        if canonical is None:
            nevs, jsonp = ev.save_individual_artifacts(ind, pareto_dir, name, cfg, {"pareto_name": name})
            canonical_json_by_ind[key] = (name, jsonp)
        else:
            nevs = os.path.join(pareto_dir, name + ".nevs")
            shutil.copy2(os.path.join(pareto_dir, canonical[0] + ".nevs"), nevs)
            jsonp = os.path.join(pareto_dir, name + ".json")
            with open(jsonp, "w", encoding="utf-8") as f:
                json.dump({"name": name, "alias_of": canonical[0], "model_nevs": os.path.basename(nevs),
                           "frontier_entry": meta_summary}, f, indent=1)
        exported_files[name] = {"nevs": nevs, "json": jsonp}
    main_ind = selected[selected_name]
    main_meta = dict(main_ind.metrics)
    main_meta["selection"] = selected_name
    main_nevs, main_json = ev.save_individual_artifacts(main_ind, model_dir, "model", cfg,
                                                        {"selected_from": selected_name,
                                                         "advanced": advanced_summary})
    if selected_name != "balanced":
        ev.save_individual_artifacts(main_ind, model_dir, selected_name, cfg,
                                     {"selected_from": selected_name, "advanced": advanced_summary})
    # LOD variants
    lods_dir = os.path.join(model_dir, "lods")
    os.makedirs(lods_dir, exist_ok=True)
    main_model = main_ind.to_model(cfg)
    ev._finalize_lods_and_bounds(main_model)
    eval_main = quantized_copy(main_model, int(cfg.quant_bits)) if bool(cfg.quantization_aware) else main_model
    lod_metrics = []
    for l in range(main_model.max_lods):
        lm = ev.evaluate_metrics(eval_main, val_dataset, terms=2, compute_normal=False, lod=l)
        rms = float(lm["sdf_rms"]); mx = float(lm["sdf_max"])
        lod_metrics.append({"lod": l, "depth_cutoff": int(main_model.lod_depth[l]), "sdf_rms": rms,
                            "sdf_max": mx, "surface_rms": float(lm["surface_rms"]),
                            "surface_max": float(lm["surface_max"]),
                            "volume_rms": float(lm.get("volume_rms", rms)),
                            "sign_mismatch_rate": float(lm.get("sign_mismatch_rate", 0.0))})
        variant = main_model.copy()
        variant.lod_depth = [int(main_model.lod_depth[l])]
        variant.max_lods = 1
        variant.metadata = {"lod": l, "depth_cutoff": int(main_model.lod_depth[l]), "sdf_rms": rms,
                            "sdf_max": mx, "selection": selected_name}
        with open(os.path.join(lods_dir, f"lod{l}.json"), "w", encoding="utf-8") as f:
            json.dump({"lod": lod_metrics[-1], "model_nevs": f"lod{l}.nevs",
                       "model_summary": {"nodes": len(variant.nodes), "depth": variant.max_depth,
                                         "max_lods": 1, "lod_depth": list(variant.lod_depth),
                                         "selection": selected_name}}, f, indent=1)
        variant.write_nevs(os.path.join(lods_dir, f"lod{l}.nevs"))
    try:
        lod_diagnostics = _json_safe(evaluate_lods(eval_main, val_dataset, main_model.max_lods,
                                                   weights=cfg.lod_weights, compute_normal=True))
    except Exception as exc:
        lod_diagnostics = {"error": str(exc)}
    summary = {
        "project": "neural_evolutionary_sdf", "version": "1.2",
        "selection": selected_name, "candidates": candidate_counter,
        "pareto_count": len(fronts[0]) if fronts else 1,
        "generations_completed": max(0, int(len(history) - 1)), "population_size": cfg.population,
        "training_time_sec": training_time, "seed": cfg.seed,
        "neural_guidance_delta": neural_guidance_delta, "ablation": neural_info,
        "error_map_max": max((nd.empirical_error for nd in main_ind.nodes), default=0.0),
        "sdf_rms": float(main_ind.metrics.get("sdf_rms", 0.0)),
        "surface_rms": float(main_ind.metrics.get("surface_rms", 0.0)),
        "surface_max": float(main_ind.metrics.get("surface_max", 0.0)),
        "volume_rms": float(main_ind.metrics.get("volume_rms", 0.0)),
        "sign_mismatch_rate": float(main_ind.metrics.get("sign_mismatch_rate", 0.0)),
        "volume_sign_accuracy": float(main_ind.metrics.get("volume_sign_accuracy", 1.0)),
        "primitives": int(main_ind.metrics.get("primitives", 0)),
        "instructions": int(main_ind.metrics.get("instructions", 0)),
        "nodes": int(main_ind.metrics.get("nodes", 0)),
        "serialized_bytes": int(main_ind.metrics.get("serialized_bytes", 0)),
        "validation_volume_rms": float(main_ind.metrics.get("validation_volume_rms", 0.0)),
        "validation_sign_mismatch_rate": float(main_ind.metrics.get("validation_sign_mismatch_rate", 0.0)),
        "neural_backend": neural_info.get("backend", "disabled"),
        "neural_architecture": str(cfg.neural_architecture),
        "neural_loss_history": neural_info.get("loss_history", []),
        "neural_loss_components": neural_info.get("loss_components_final", {}),
        "dataset": {"samples": int(len(dataset["pos"])), "validation_samples": int(len(val_dataset["pos"])),
                    "method": str(dataset.get("method", "exact-triangle-closest+3ray-majority-parity")),
                    "root_half": cfg.root_half, "reference_source": cfg.input_path,
                    "mesh_hash": mesh_hash, "sampling_version": int(cfg.dataset_sampling_version),
                    "dataset_hash": dataset.get("dataset_hash", ""),
                    "solid_weight_fraction": float(dataset.get("solid_weight_fraction", 0.0)),
                    "strategy_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(dataset["strategy"], return_counts=True))},
                    "open_boundary_edges": mesh.boundary_edges, "capped_triangles": mesh.capped_triangles,
                    "boundary_policy": "centroid-fan boundary loop capping when open; parity confidence recorded"},
        "pareto_solutions": pareto_meta,
        "selected_metrics": {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                             for k, v in main_ind.metrics.items()
                             if isinstance(v, (int, float, str, bool, np.floating, np.integer))},
        "lod_metrics": lod_metrics,
        "lod_diagnostics": lod_diagnostics,
        "history": history,
        "advanced": advanced_summary,
        "evaluation_stats": evaluator.stats if evaluator is not None else {},
        "optimization_stats": optimization_stats,
        "mutation_bandit": mutation_bandit.stats_payload(),
        "archive_stats": pareto_archive.coverage_stats(),
        "map_elites_stats": map_elites.stats(),
        "active_learning": active_learning_history,
        "checkpoint_version": CHECKPOINT_VERSION,
        "files": {"model_nevs": main_nevs, "model_json": main_json,
                  "pareto": exported_files, "lods": lods_dir,
                  "checkpoint": cfg.checkpoint_path or os.path.join(model_dir, "checkpoint.pkl")},
    }
    summary["advanced"]["lod_diagnostics"] = lod_diagnostics
    summary_safe = _json_safe(summary)
    with open(os.path.join(model_dir, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_safe, f, indent=2)
    # Ensure a checkpoint exists even when generation budget was zero or stopped early.
    ckpt_path = cfg.checkpoint_path or os.path.join(model_dir, "checkpoint.pkl")
    if not os.path.exists(ckpt_path):
        save_ckpt(len(history))
    # Also write an explicit final checkpoint snapshot distinct from the resumable state.
    try:
        final_ck = {
            "generation": len(history), "seed": cfg.seed, "config": serialize_config(cfg),
            "dataset_identity": dataset_identity(cfg, dataset, val_dataset, mesh_hash),
            "dataset": dataset, "val_dataset": val_dataset, "population": combined_candidates,
            "history": history, "rng_state": rng.bit_generator.state,
            "neural_guidance_delta": neural_guidance_delta, "neural_info": neural_info,
            "neural_architecture": str(cfg.neural_architecture),
            "neural_state": neural_field.mlp.state_dict() if neural_field is not None else None,
            "pareto_archive": pareto_archive.state_dict(), "map_elites": map_elites.state_dict(),
            "novelty_search": novelty_search.state_dict(), "mutation_bandit": mutation_bandit.state_dict(),
            "moead_state": moead_state.state_dict() if moead_state is not None else None,
            "island_state": island_model.stats(), "parameter_optimizer_history": parameter_optimizer_history[-500:],
            "mutation_history": mutation_history[-500:], "refinement_history": refinement_history,
            "active_learning_history": active_learning_history,
            "active_learner_state": active_learner.state_dict() if active_learner is not None else None,
            "classifier": classifier, "classifier_info": classifier_info,
            "proposal_history": proposal_history[-500:], "optimization_stats": optimization_stats,
            "evaluation_stats": evaluator.stats if evaluator is not None else {},
            "evaluation_cache": evaluator.cache if evaluator is not None else {},
            "evaluation_cache_order": evaluator.cache_order if evaluator is not None else [],
            "candidate_counter": candidate_counter, "checkpoint_version": CHECKPOINT_VERSION,
            "final_export": True,
        }
        save_checkpoint(os.path.join(model_dir, "checkpoint_final.pkl"), final_ck)
    except Exception as exc:
        log(f"[neural_sdf_trainer] final checkpoint snapshot failed: {exc}")
    log(f"[neural_sdf_trainer] training done in {training_time:.2f}s: best sdf_rms={main_ind.metrics.get('sdf_rms', 0):.5f} "
        f"surface_max={main_ind.metrics.get('surface_max', 0):.5f} nodes={main_ind.metrics.get('nodes', 0)} "
        f"bytes={main_ind.metrics.get('serialized_bytes', 0)} pareto={summary['pareto_count']} -> {main_nevs}")
    return {"summary": summary, "selected": selected, "main_individual": main_ind, "main_model": main_model,
            "history": history, "history_pareto": pareto_meta, "dataset": dataset, "validation": val_dataset,
            "neural_info": neural_info, "neural_guidance_delta": neural_guidance_delta,
            "exported_files": exported_files, "files": {"model_nevs": main_nevs, "model_json": main_json},
            "archive": pareto_archive, "map_elites": map_elites, "evaluator": evaluator,
            "mutation_bandit": mutation_bandit, "advanced": advanced_summary}
