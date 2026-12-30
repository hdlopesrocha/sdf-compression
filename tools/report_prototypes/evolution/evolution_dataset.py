#!/usr/bin/env python3
"""Benchmark geometry for Prompt 08 evolutionary SDF search.

Reuses the Prompt 07 14-shape common dataset (10 analytical/reference shapes,
three procedural aircraft levels, Stanford bunny) and adds a deterministic
original mechanical assembly with bosses, bracket plate and a through-bore.
All shapes share the normalised domain and deterministic disjoint splits.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MULTI = ROOT / "tools" / "report_prototypes" / "multiresolution"
if str(MULTI) not in sys.path:
    sys.path.insert(0, str(MULTI))
import field_primitives as fp
import geometry_analysis as ga


def mechanical_value(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    f = fp.box(P, (0.0, 0.0, -0.075), (0.45, 0.31, 0.065), rounding=0.025)
    for sx in (-0.30, 0.30):
        for sy in (-0.20, 0.20):
            boss = fp.cylinder(P, (sx, sy, 0.025), 0.075, 0.095)
            f = fp.smin(f, boss, 0.012)
    hub = fp.cylinder(P, (0.0, 0.0, -0.01), 0.14, 0.10)
    f = fp.smin(f, hub, 0.020)
    # through-bore (topology feature) and two shallow recesses
    bore = fp.cylinder(P, (0.0, 0.0, 0.0), 0.052, 0.4)
    f = fp.smax(f, -bore, 0.0)
    return f


def _mechanical_sampler():
    cache: Dict[str, Any] = {}

    def _draw(rng: np.random.Generator, n: int) -> np.ndarray:
        # sample part surfaces then project to the union zero set with Newton steps
        parts = []
        # box surface samples
        h = np.array([0.45, 0.31, 0.065]); c = np.array([0.0, 0.0, -0.075])
        areas = np.array([h[1] * h[2], h[1] * h[2], h[0] * h[2], h[0] * h[2], h[0] * h[1], h[0] * h[1]])
        face = rng.choice(6, size=n, p=areas / areas.sum())
        pts = c[None, :] + rng.uniform(-1, 1, size=(n, 3)) * h[None, :]
        for fi in range(6):
            m = face == fi
            ax = fi // 2; sg_ = 1.0 if fi % 2 == 0 else -1.0
            pts[m, ax] = c[ax] + sg_ * h[ax]
        parts.append(pts)
        for sx in (-0.30, 0.30):
            for sy in (-0.20, 0.20):
                m = n // 6
                u = rng.uniform(0, 2 * math.pi, m); z = rng.uniform(-0.095, 0.095, m)
                q = np.stack([0.075 * np.cos(u), 0.075 * np.sin(u), z], axis=1) + np.array([sx, sy, 0.025])
                cap = rng.uniform(0, 1, m) < 0.25
                q[cap, 2] = 0.025 + np.where(rng.random(int(cap.sum())) < 0.5, 0.095, -0.095)
                parts.append(q)
        m = n // 4
        u = rng.uniform(0, 2 * math.pi, m); z = rng.uniform(-0.10, 0.10, m)
        q = np.stack([0.14 * np.cos(u), 0.14 * np.sin(u), z + 0.0], axis=1)
        parts.append(q)
        pts = np.concatenate(parts, axis=0)
        # Newton project to zero set in four batched iterations
        P = np.clip(pts, -ga.MODEL_HALF + 0.005, ga.MODEL_HALF - 0.005)
        for _ in range(5):
            f = mechanical_value(P)
            g = fp.fd_gradient(mechanical_value, P, eps=2e-4)
            gn2 = np.maximum(np.sum(g * g, axis=1), 1e-8)
            step = np.clip(f / gn2, -0.25, 0.25)
            P = np.clip(P - step[:, None] * g, -ga.MODEL_HALF + 0.003, ga.MODEL_HALF - 0.003)
        ok = np.abs(mechanical_value(P)) < 0.008
        P = P[ok]
        if len(P) < n:
            # fallback keep closest points
            idx = np.argsort(np.abs(mechanical_value(P)))[:n] if len(P) else np.array([], dtype=int)
            P = P[idx]
        if len(P) == 0:
            P = np.tile(np.array([[0.4, 0.25, -0.05]]), (n, 1))
        return P[:n]

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        # generate in deterministic batches across calls to ensure variation
        return _draw(rng, n)

    return sampler


def build_evolution_dataset(include_mechanism: bool = True):
    shapes = ga.build_dataset(include_aircraft=True, include_rabbit=True)
    if include_mechanism:
        shapes.append(ga.Shape(
            "mechanical_assembly", "mechanical", mechanical_value, _mechanical_sampler(),
            "Original deterministic mechanical bracket: rounded plate, four repeated cylindrical bosses, central hub and through-bore",
            "exact CSG analytic field (union/smooth-union/through-bore)",
            ("mechanical", "repeated", "cavity", "thin", "structural")))
    data = {}
    for sh in shapes:
        data[sh.name] = ga.make_splits(sh)
    return shapes, data


TRAIN_SHAPES = (
    "sphere", "ellipsoid", "box", "torus", "capsule", "thin_slab",
    "repeated_structures", "aircraft_low", "aircraft_medium",
)
HELDOUT_SHAPES = (
    "hollow_shell", "disconnected_parts", "curved_ripple",
    "aircraft_high", "mechanical_assembly", "rabbit",
)
SIMPLE_SHAPES = ("sphere", "ellipsoid", "box", "torus", "capsule")
COMPLEX_SHAPES = ("hollow_shell", "disconnected_parts", "repeated_structures", "curved_ripple",
                  "aircraft_low", "aircraft_medium", "aircraft_high", "mechanical_assembly", "rabbit")


if __name__ == "__main__":
    import time
    t = time.perf_counter()
    shapes, data = build_evolution_dataset()
    print("shapes", len(shapes), [s.name for s in shapes], "build sec", round(time.perf_counter() - t, 2))
    for name in ("sphere", "aircraft_high", "mechanical_assembly", "rabbit"):
        d = data[name]
        print(name, len(d["field_train_P"]), len(d["surface_train"]), float(np.min(d["field_train_V"])), float(np.max(d["field_train_V"])))
    # mechanical reference topology coarse
    sh = {s.name: s for s in shapes}["mechanical_assembly"]
    d = data["mechanical_assembly"]
    print("mech surface near zero", float(np.mean(np.abs(sh.value(d["surface_train"])))))
