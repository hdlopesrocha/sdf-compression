"""Advanced trainer configuration, validation, presets and serialization."""
from __future__ import annotations

import copy
import dataclasses
from typing import Any, Dict, Iterable, List, Optional

CHOICES: Dict[str, List[str]] = {
    "evolution_strategy": ["nsga2", "nsga3", "moead"],
    "parameter_optimizer": ["none", "cmaes", "differential-evolution", "adam", "lbfgs", "hybrid"],
    "mutation_policy": ["fixed", "ucb1", "thompson", "contextual"],
    "diversity_strategy": ["none", "novelty", "map-elites", "islands"],
    "neural_architecture": ["mlp", "siren", "hash-mlp", "ensemble"],
    "evaluation_strategy": ["single", "multi-fidelity"],
    "topology_metric": ["occupancy-iou", "component-count", "combined"],
}

# Defaults are intentionally the legacy NSGA-II / fixed-mutation / single-fidelity
# configuration.  Experimental strategies are enabled through explicit flags or presets.
ADVANCED_DEFAULTS: Dict[str, Any] = {
    "preset": "baseline",
    "evolution_strategy": "nsga2",
    "parameter_optimizer": "none",
    "mutation_policy": "fixed",
    "diversity_strategy": "none",
    "neural_architecture": "mlp",
    "evaluation_strategy": "single",
    "active_learning": False,
    "topology_loss": False,
    "optimize_lods": False,
    "quantization_aware": True,
    "refine_pareto_candidates": 3,
    "simplify_candidates": False,
    # continuous optimization
    "optimizer_population": 10,
    "optimizer_iterations": 8,
    "optimizer_context_samples": 96,
    "optimizer_promote_fraction": 0.4,
    "optimizer_max_evals": 180,
    "cma_sigma": 0.15,
    "de_differential_weight": 0.6,
    "de_crossover_probability": 0.7,
    "de_strategy": "rand1bin",
    "lbfgs_memory": 6,
    "lbfgs_steps": 10,
    "lbfgs_fd_eps": 1e-4,
    "adam_steps": 10,
    "adam_lr": 0.02,
    "parameter_bounds_scale": 1.0,
    # mutation bandit
    "mutation_bandit_c": 1.1,
    "mutation_bandit_alpha": 1.0,
    "mutation_bandit_exploration": 0.05,
    "mutation_bandit_min_trials": 1,
    "mutation_bandit_state_path": "",
    # diversity / archives
    "pareto_archive_size": 48,
    "pareto_archive_ref_point": 8.0,
    "hypervolume_samples": 2048,
    "map_elites_descriptors": ["primitives", "tree_depth", "dictionary_entries", "gpu_eval_cost"],
    "map_elites_resolutions": [4, 4, 4, 4],
    "map_elites_capacity": 128,
    "novelty_k": 4,
    "novelty_archive_size": 64,
    "novelty_weight": 0.12,
    "island_count": 4,
    "island_migration_interval": 2,
    "island_migration_size": 1,
    "island_strategies": ["nsga2", "nsga3", "moead", "nsga2"],
    # multi-fidelity
    "multifidelity_stage1_fraction": 0.18,
    "multifidelity_promote_fraction": 0.45,
    "multifidelity_cache_size": 512,
    # neural architecture
    "siren_hidden": 32,
    "siren_layers": 2,
    "siren_first_omega": 20.0,
    "siren_hidden_omega": 1.0,
    "hash_levels": 4,
    "hash_features": 4,
    "hash_table_size": 256,
    "hash_base_resolution": 4,
    "hash_growth": 2.0,
    "ensemble_size": 3,
    "neural_loss_weights": {
        "sdf": 1.0, "normal": 0.35, "eikonal": 0.08,
        "curvature": 0.0, "sign": 0.35, "surface": 0.55,
    },
    "neural_validation_fraction": 0.15,
    "neural_early_stopping_patience": 0,
    # primitive classifier guidance
    "classifier_guidance": True,
    "classifier_top_k": 2,
    "classifier_confidence_threshold": 0.35,
    # active learning / geometry
    "active_learning_interval": 2,
    "active_learning_batch": 24,
    "active_learning_max_total": 160,
    "active_learning_disagreement_weight": 1.5,
    "active_learning_thin_weight": 1.2,
    "dataset_sampling_version": 3,
    "thin_feature_threshold": 0.075,
    "curvature_sample_fraction": 0.16,
    "thin_sample_fraction": 0.10,
    # topology / LOD / evaluation objectives
    "topology_grid_res": 12,
    "topology_objective": False,
    "topology_weight": 0.35,
    "lod_weights": [],
    "lod_objective_weight": 0.25,
    "lod_transition_weight": 0.1,
    # general budgets and determinism
    "max_evals_total": 0,
    "checkpoint_interval": 1,
    "resume_allow_config_change": False,
}

# Presets.  Only fields that deliberately differ from baseline are listed.
PRESETS: Dict[str, Dict[str, Any]] = {
    "baseline": {},
    "accuracy": {
        "parameter_optimizer": "lbfgs",
        "mutation_policy": "ucb1",
        "topology_loss": True,
        "optimize_lods": True,
        "quantization_aware": True,
        "active_learning": False,
        "neural_loss_weights": {"sdf": 1.0, "normal": 0.5, "eikonal": 0.08, "curvature": 0.05, "sign": 0.40, "surface": 0.75},
        "refine_pareto_candidates": 4,
    },
    "maximum_compression": {
        "evolution_strategy": "moead",
        "parameter_optimizer": "cmaes",
        "mutation_policy": "thompson",
        "diversity_strategy": "map-elites",
        "quantization_aware": True,
        "simplify_candidates": True,
        "optimize_lods": True,
        "topology_loss": True,
        "refine_pareto_candidates": 2,
        "mutation_bandit_exploration": 0.10,
    },
    "balanced": {
        "evolution_strategy": "nsga3",
        "parameter_optimizer": "hybrid",
        "mutation_policy": "ucb1",
        "diversity_strategy": "novelty",
        "evaluation_strategy": "multi-fidelity",
        "active_learning": True,
        "topology_loss": True,
        "optimize_lods": True,
        "simplify_candidates": True,
        "quantization_aware": True,
        "refine_pareto_candidates": 3,
    },
    "maximum_quality_diversity": {
        "evolution_strategy": "nsga3",
        "parameter_optimizer": "cmaes",
        "mutation_policy": "contextual",
        "diversity_strategy": "islands",
        "evaluation_strategy": "multi-fidelity",
        "active_learning": True,
        "topology_loss": True,
        "optimize_lods": True,
        "simplify_candidates": True,
        "quantization_aware": True,
        "refine_pareto_candidates": 4,
        "novelty_weight": 0.2,
        "island_count": 4,
    },
    "hybrid_advanced": {
        "evolution_strategy": "nsga3",
        "parameter_optimizer": "hybrid",
        "mutation_policy": "contextual",
        "diversity_strategy": "islands",
        "neural_architecture": "ensemble",
        "evaluation_strategy": "multi-fidelity",
        "active_learning": True,
        "topology_loss": True,
        "optimize_lods": True,
        "simplify_candidates": True,
        "quantization_aware": True,
        "refine_pareto_candidates": 4,
        "novelty_weight": 0.16,
        "island_count": 4,
    },
}


def preset_overrides(name: str) -> Dict[str, Any]:
    if name not in PRESETS:
        raise ValueError(f"unknown preset '{name}' (choices: {', '.join(PRESETS)})")
    return copy.deepcopy(PRESETS[name])


def apply_preset(cfg: Any, name: str, explicit: Optional[Iterable[str]] = None) -> Any:
    """Apply a named preset to a config object/namespace.

    Fields in *explicit* (or fields whose value differs from the current advanced
    defaults) are treated as explicit overrides and are not overwritten.
    """
    if not name:
        return cfg
    preset = preset_overrides(name)
    if explicit is None:
        explicit_fields = set()
    else:
        explicit_fields = set(explicit)
    for k, v in preset.items():
        if k in explicit_fields:
            continue
        setattr(cfg, k, copy.deepcopy(v))
    if hasattr(cfg, "preset"):
        cfg.preset = name
    return cfg


def validate_config(cfg: Any) -> List[str]:
    errors: List[str] = []
    for key, allowed in CHOICES.items():
        default = ADVANCED_DEFAULTS.get(key, allowed[0])
        val = getattr(cfg, key, default)
        if val not in allowed:
            errors.append(f"{key}='{val}' is not one of {allowed}")
    for key in ("optimizer_population", "optimizer_iterations", "optimizer_max_evals",
                "mutation_bandit_min_trials", "pareto_archive_size", "novelty_k",
                "novelty_archive_size", "island_count", "island_migration_interval",
                "island_migration_size", "hash_levels", "hash_features", "hash_table_size",
                "hash_base_resolution", "ensemble_size", "active_learning_batch",
                "active_learning_max_total", "topology_grid_res", "refine_pareto_candidates"):
        val = getattr(cfg, key, ADVANCED_DEFAULTS[key])
        if int(val) < (0 if key in ("island_migration_size", "mutation_bandit_min_trials") else 1):
            errors.append(f"{key}={val} is out of range")
    if float(getattr(cfg, "optimizer_promote_fraction", 0.4)) <= 0 or float(getattr(cfg, "optimizer_promote_fraction", 0.4)) > 1:
        errors.append("optimizer_promote_fraction must be in (0, 1]")
    if float(getattr(cfg, "multifidelity_stage1_fraction", 0.18)) <= 0 or float(getattr(cfg, "multifidelity_stage1_fraction", 0.18)) > 1:
        errors.append("multifidelity_stage1_fraction must be in (0, 1]")
    if float(getattr(cfg, "cma_sigma", 0.15)) <= 0:
        errors.append("cma_sigma must be positive")
    if not (0.0 <= float(getattr(cfg, "de_crossover_probability", 0.7)) <= 1.0):
        errors.append("de_crossover_probability must be in [0, 1]")
    if not (0.0 <= float(getattr(cfg, "de_differential_weight", 0.6)) <= 2.0):
        errors.append("de_differential_weight must be in [0, 2]")
    if int(getattr(cfg, "quant_bits", 16)) not in (16, 32):
        errors.append("quant_bits must be 16 or 32")
    return errors


def serialize_config(cfg: Any) -> Dict[str, Any]:
    """JSON/pickle-safe config dictionary (callbacks and sync objects excluded)."""
    out: Dict[str, Any] = {}
    if dataclasses.is_dataclass(cfg):
        for f in dataclasses.fields(cfg):
            if f.name in ("log_callback", "status_callback", "pause_event", "stop_event", "status_dict"):
                continue
            val = getattr(cfg, f.name)
            if isinstance(val, (str, int, float, bool, type(None))):
                out[f.name] = val
            elif isinstance(val, (list, tuple, dict)):
                out[f.name] = copy.deepcopy(val)
    else:
        for k, v in vars(cfg).items():
            if callable(v) or k.startswith("_") or k in ("pause_event", "stop_event", "status_dict"):
                continue
            if isinstance(v, (str, int, float, bool, type(None), list, tuple, dict)):
                out[k] = copy.deepcopy(v)
    return out
