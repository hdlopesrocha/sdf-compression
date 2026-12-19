"""Versioned training checkpoint persistence and compatibility validation."""
from __future__ import annotations

import copy
import os
import pickle
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from .config import serialize_config

CHECKPOINT_VERSION = 2
CHECKPOINT_MAGIC = "nevs-advanced-checkpoint"

# Immutable configuration fields for resume compatibility checks.
IMMUTABLE_CONFIG_FIELDS = [
    "input_path", "root_half", "seed", "samples", "validation_samples", "quant_bits",
    "evolution_strategy", "parameter_optimizer", "mutation_policy", "diversity_strategy",
    "neural_architecture", "evaluation_strategy", "active_learning", "topology_loss",
    "optimize_lods", "max_depth", "max_nodes", "max_lods", "max_tree_depth",
    "max_primitives", "max_dictionary", "max_instructions", "quantization_aware",
    "dataset_sampling_version",
]


def config_signature(cfg: Any) -> Dict[str, Any]:
    d = serialize_config(cfg)
    return {k: d.get(k) for k in IMMUTABLE_CONFIG_FIELDS if k in d}


def compare_config_signatures(saved: Dict[str, Any], current: Dict[str, Any]) -> List[str]:
    """Return descriptions of incompatible configuration fields."""
    diffs = []
    for k in IMMUTABLE_CONFIG_FIELDS:
        if k not in saved or k not in current:
            continue
        a = saved[k]; b = current[k]
        if k == "input_path":
            if os.path.abspath(str(a)) != os.path.abspath(str(b)):
                diffs.append(f"input_path: checkpoint={a} current={b}")
            continue
        if isinstance(a, float) or isinstance(b, float):
            try:
                if abs(float(a) - float(b)) > 1e-9:
                    diffs.append(f"{k}: checkpoint={a} current={b}")
            except Exception:
                if a != b:
                    diffs.append(f"{k}: checkpoint={a} current={b}")
        elif a != b:
            diffs.append(f"{k}: checkpoint={a} current={b}")
    return diffs


def save_checkpoint(path: str, checkpoint: Dict[str, Any]) -> str:
    """Atomically write a versioned checkpoint."""
    ck = dict(checkpoint)
    ck.setdefault("magic", CHECKPOINT_MAGIC)
    ck["checkpoint_version"] = int(CHECKPOINT_VERSION)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".ckpt_", suffix=".pkl", dir=os.path.dirname(os.path.abspath(path)))
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(ck, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass
    return path


def load_checkpoint(path: str, cfg: Any = None, allow_config_change: bool = False) -> Dict[str, Any]:
    """Load and validate a checkpoint, enforcing immutable config compatibility."""
    with open(path, "rb") as f:
        ck = pickle.load(f)
    if not isinstance(ck, dict):
        raise ValueError("checkpoint is not a dictionary")
    version = int(ck.get("checkpoint_version", 1))
    if version > CHECKPOINT_VERSION:
        raise ValueError(f"unsupported checkpoint version {version} (max supported {CHECKPOINT_VERSION})")
    if version >= 2:
        if ck.get("magic") != CHECKPOINT_MAGIC:
            raise ValueError("invalid checkpoint magic")
        saved_cfg = ck.get("config", {})
        if cfg is not None:
            diffs = compare_config_signatures(saved_cfg, config_signature(cfg))
            if diffs and not (allow_config_change or bool(getattr(cfg, "resume_allow_config_change", False))):
                raise ValueError("incompatible checkpoint configuration: " + "; ".join(diffs) +
                                 " (pass --allow-config-change or resume_allow_config_change=True to override)")
        # Dataset identity check against current mesh if available.
        if cfg is not None and "dataset_identity" in ck and hasattr(cfg, "input_path"):
            try:
                from ..mesh import mesh_content_hash
                cur_hash = mesh_content_hash(str(cfg.input_path))
                saved_hash = ck["dataset_identity"].get("mesh_hash", "")
                if saved_hash and cur_hash and saved_hash != cur_hash:
                    if not (allow_config_change or bool(getattr(cfg, "resume_allow_config_change", False))):
                        raise ValueError(f"checkpoint dataset mesh hash {saved_hash[:12]} differs from current input {cur_hash[:12]}")
            except ValueError:
                raise
            except Exception:
                pass
    else:
        ck.setdefault("checkpoint_version", 1)
        ck["legacy_checkpoint"] = True
    return ck


def dataset_identity(cfg: Any, dataset: Dict[str, Any], val_dataset: Optional[Dict[str, Any]],
                     mesh_hash: str = "") -> Dict[str, Any]:
    from .active_learning import dataset_content_hash
    meta = dataset.get("metadata", {}) if isinstance(dataset, dict) else {}
    return {
        "mesh_hash": mesh_hash or meta.get("mesh_hash", ""),
        "mesh_hash_short": (mesh_hash or meta.get("mesh_hash", ""))[:16],
        "sampling_version": int(getattr(cfg, "dataset_sampling_version", meta.get("sampling_version", 2))),
        "samples": int(len(dataset.get("pos", []))),
        "validation_samples": int(len(val_dataset.get("pos", []))) if val_dataset is not None else 0,
        "seed": int(getattr(cfg, "seed", 0)),
        "root_half": float(getattr(cfg, "root_half", 0.62)),
        "dataset_hash": dataset_content_hash(dataset),
        "validation_hash": dataset_content_hash(val_dataset) if val_dataset is not None else "",
        "normalization": meta.get("normalization", {}),
    }
