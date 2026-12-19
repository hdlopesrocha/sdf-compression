"""Modular advanced optimization components for the Neural Evolutionary SDF trainer.

All components here are training-time only.  They are independently configurable,
testable and opt-in through :class:`neural_sdf_trainer.evolution.TrainConfig`.
Runtime execution remains pure analytical FLDD type 14 in C++/Vulkan.
"""
from __future__ import annotations

from .config import (
    ADVANCED_DEFAULTS, PRESETS, CHOICES, apply_preset, serialize_config,
)

__all__ = ["ADVANCED_DEFAULTS", "PRESETS", "CHOICES", "apply_preset", "serialize_config"]
