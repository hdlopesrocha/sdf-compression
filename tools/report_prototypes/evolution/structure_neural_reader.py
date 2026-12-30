#!/usr/bin/env python3
"""Thin adapter loading Prompt 06 structure modules by path without module-name
collisions with the Prompt 08 evolution package."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STRUCT = ROOT / "tools" / "report_prototypes" / "structure"
if str(STRUCT) not in sys.path:
    sys.path.insert(0, str(STRUCT))


def _load(name):
    return __import__(name)


def train_existing_neural():
    ng = _load("neural_guidance")
    return ng.train_guidance_model(seed=20261230, n_per_family=8, n_aux_per_label=8, epochs=100)


def geometry_feature(P, N):
    ng = _load("neural_guidance")
    import numpy as np
    return ng.geometric_feature_vector(P, N, curvature=np.zeros((1, 2)))


def run_existing_evolution(shape, data, model, feat, seed=20261230, budget=32, population=8):
    se = _load("structural_evolution")
    return se.evolutionary_search(shape, data, seed=seed, budget=budget, population=population,
                                  symmetry=None, neural_model=model, features=feat,
                                  guidance_label="existing_neural_evolutionary")
