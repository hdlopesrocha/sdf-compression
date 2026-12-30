#!/usr/bin/env python3
"""Declarative representation configuration registry shared by all experiments."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(HERE), ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "multiresolution"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import implicit_models as im
import local_models as lm
import parametric as pm
import structural as sm
import hybrid as hy
import decomposition as dec
import universal_frontends as uf


def _sdf(**kw):
    return lambda name, sp: im.USIRSDFBaselineModel.fit(
        name, sp, kind=kw["kind"], dim=kw.get("dim", 16), bits=kw.get("bits", 16),
        keep_fraction=kw.get("keep_fraction", 0.25), budget=kw.get("budget", 0.04),
        max_depth=kw.get("max_depth", 2))


def _poly(**kw):
    return lambda name, sp: im.PolynomialImplicitModel.fit(name, sp, degree=kw["degree"])


def _rat(**kw):
    return lambda name, sp: im.RationalImplicitModel.fit(name, sp, p_degree=kw["p_degree"],
                                                         q_degree=kw["q_degree"])


def _spec(**kw):
    return lambda name, sp: im.SpectralFourierModel.fit(name, sp, max_freq=kw["max_freq"])


def _rbf(**kw):
    return lambda name, sp: im.CompactRBFModel.fit(name, sp, n_centers=kw["n_centers"],
                                                   support=kw["support"])


def _herm(**kw):
    return lambda name, sp: lm.LocalHermiteModel.fit(name, sp, depth=kw["depth"], degree=kw["degree"])


def _sparse(**kw):
    return lambda name, sp: lm.SparseOctreeModel.fit(name, sp, max_depth=kw["max_depth"],
                                                     margin=kw.get("margin", 0.035))


def _patch(**kw):
    return lambda name, sp: pm.BezierPatchModel.fit(name, sp, max_patches=kw["max_patches"],
                                                    degree=kw["degree"], grid=7)


def _struct(**kw):
    return lambda name, sp: sm.StructuralProgramModel.fit(name, sp, max_primitives=kw["max_primitives"],
                                                          segment_k=kw["segment_k"], refine=True)


def _hybrid(**kw):
    return lambda name, sp: hy.HybridModel.fit(name, sp, base_kind=kw["base_kind"],
                                               base_config=kw.get("base_config", {}),
                                               residual_depth=kw.get("residual_depth", 2),
                                               residual_degree=kw.get("residual_degree", 2))


def _adaptive(**kw):
    return lambda name, sp: dec.AdaptiveRegionModel(name, kw).fit(sp, k_regions=kw.get("k_regions", 6),
                                                                 target_rms=kw.get("target_rms", 0.025))


CONFIGS: List[Dict[str, Any]] = [
    # Existing SDF baselines (USIR families)
    {"family": "sdf_baseline", "tag": "analytic_csg", "factory": _sdf(kind="analytic_csg"),
     "config": {"kind": "analytic_csg"}, "requires_analytic": True},
    {"family": "sdf_baseline", "tag": "grid10_fp16", "factory": _sdf(kind="grid", dim=10, bits=16),
     "config": {"kind": "grid", "dim": 10, "bits": 16}},
    {"family": "sdf_baseline", "tag": "grid14_fp16", "factory": _sdf(kind="grid", dim=14, bits=16),
     "config": {"kind": "grid", "dim": 14, "bits": 16}},
    {"family": "sdf_baseline", "tag": "grid16_fp16", "factory": _sdf(kind="grid", dim=16, bits=16),
     "config": {"kind": "grid", "dim": 16, "bits": 16}},
    {"family": "sdf_baseline", "tag": "grid18_fp16", "factory": _sdf(kind="grid", dim=18, bits=16),
     "config": {"kind": "grid", "dim": 18, "bits": 16}},
    {"family": "sdf_baseline", "tag": "grid24_fp16", "factory": _sdf(kind="grid", dim=24, bits=16),
     "config": {"kind": "grid", "dim": 24, "bits": 16}},
    {"family": "sdf_baseline", "tag": "grid32_fp16", "factory": _sdf(kind="grid", dim=32, bits=16),
     "config": {"kind": "grid", "dim": 32, "bits": 16}},
    {"family": "sdf_baseline", "tag": "wavelet16_fp16", "factory": _sdf(kind="wavelet", dim=16, keep_fraction=0.25, bits=16),
     "config": {"kind": "wavelet", "dim": 16, "keep_fraction": 0.25, "bits": 16}},
    {"family": "sdf_baseline", "tag": "wavelet32_fp16", "factory": _sdf(kind="wavelet", dim=32, keep_fraction=0.25, bits=16),
     "config": {"kind": "wavelet", "dim": 32, "keep_fraction": 0.25, "bits": 16}},
    {"family": "sdf_baseline", "tag": "region_d2_b04", "factory": _sdf(kind="region", budget=0.04, max_depth=2, bits=16),
     "config": {"kind": "region", "budget": 0.04, "max_depth": 2, "bits": 16}},
    {"family": "sdf_baseline", "tag": "region_d3_b04", "factory": _sdf(kind="region", budget=0.04, max_depth=3, bits=16),
     "config": {"kind": "region", "budget": 0.04, "max_depth": 3, "bits": 16}},
    # General implicit functions
    {"family": "polynomial_implicit", "tag": "poly3", "factory": _poly(degree=3), "config": {"degree": 3}},
    {"family": "polynomial_implicit", "tag": "poly4", "factory": _poly(degree=4), "config": {"degree": 4}},
    {"family": "polynomial_implicit", "tag": "poly6", "factory": _poly(degree=6), "config": {"degree": 6}},
    {"family": "rational_implicit", "tag": "rat41", "factory": _rat(p_degree=4, q_degree=1), "config": {"p_degree": 4, "q_degree": 1}},
    {"family": "rational_implicit", "tag": "rat42", "factory": _rat(p_degree=4, q_degree=2), "config": {"p_degree": 4, "q_degree": 2}},
    {"family": "rational_implicit", "tag": "rat62", "factory": _rat(p_degree=6, q_degree=2), "config": {"p_degree": 6, "q_degree": 2}},
    {"family": "fourier_spectral", "tag": "spectral1", "factory": _spec(max_freq=1), "config": {"max_freq": 1}},
    {"family": "fourier_spectral", "tag": "spectral2", "factory": _spec(max_freq=2), "config": {"max_freq": 2}},
    {"family": "fourier_spectral", "tag": "spectral3", "factory": _spec(max_freq=3), "config": {"max_freq": 3}},
    {"family": "compact_rbf", "tag": "rbf24_08", "factory": _rbf(n_centers=24, support=0.8), "config": {"n_centers": 24, "support": 0.8}},
    {"family": "compact_rbf", "tag": "rbf32_10", "factory": _rbf(n_centers=32, support=1.0), "config": {"n_centers": 32, "support": 1.0}},
    {"family": "compact_rbf", "tag": "rbf64_11", "factory": _rbf(n_centers=64, support=1.1), "config": {"n_centers": 64, "support": 1.1}},
    # Local differential representations
    {"family": "local_hermite", "tag": "hermite_d1_c3", "factory": _herm(depth=1, degree=3), "config": {"depth": 1, "degree": 3}},
    {"family": "local_hermite", "tag": "hermite_d2_q2", "factory": _herm(depth=2, degree=2), "config": {"depth": 2, "degree": 2}},
    {"family": "local_hermite", "tag": "hermite_d2_c3", "factory": _herm(depth=2, degree=3), "config": {"depth": 2, "degree": 3}},
    {"family": "local_hermite", "tag": "hermite_d3_q2", "factory": _herm(depth=3, degree=2), "config": {"depth": 3, "degree": 2}},
    # Sparse volumetric
    {"family": "sparse_volumetric", "tag": "sparse_d2", "factory": _sparse(max_depth=2), "config": {"max_depth": 2, "margin": 0.035}},
    {"family": "sparse_volumetric", "tag": "sparse_d3", "factory": _sparse(max_depth=3), "config": {"max_depth": 3, "margin": 0.035}},
    {"family": "sparse_volumetric", "tag": "sparse_d4", "factory": _sparse(max_depth=4), "config": {"max_depth": 4, "margin": 0.035}},
    # Parametric patches
    {"family": "parametric_patches", "tag": "patch4_c3", "factory": _patch(max_patches=4, degree=3), "config": {"max_patches": 4, "degree": 3}},
    {"family": "parametric_patches", "tag": "patch8_c3", "factory": _patch(max_patches=8, degree=3), "config": {"max_patches": 8, "degree": 3}},
    {"family": "parametric_patches", "tag": "patch16_c3", "factory": _patch(max_patches=16, degree=3), "config": {"max_patches": 16, "degree": 3}},
    {"family": "parametric_patches", "tag": "patch24_q2", "factory": _patch(max_patches=24, degree=2), "config": {"max_patches": 24, "degree": 2}},
    # Structural / constructive programs
    {"family": "structural_program", "tag": "struct1_k1", "factory": _struct(max_primitives=1, segment_k=1), "config": {"max_primitives": 1, "segment_k": 1}},
    {"family": "structural_program", "tag": "struct2_k2", "factory": _struct(max_primitives=2, segment_k=2), "config": {"max_primitives": 2, "segment_k": 2}},
    {"family": "structural_program", "tag": "struct4_k4", "factory": _struct(max_primitives=4, segment_k=4), "config": {"max_primitives": 4, "segment_k": 4}},
    # Hybrid
    {"family": "hybrid", "tag": "hybrid_rbf24_h2q", "factory": _hybrid(base_kind="rbf", base_config={"n_centers": 24, "support": 0.8}, residual_depth=2, residual_degree=2),
     "config": {"base_kind": "rbf", "base_config": {"n_centers": 24, "support": 0.8}, "residual_depth": 2, "residual_degree": 2}},
    {"family": "hybrid", "tag": "hybrid_poly4_h2q", "factory": _hybrid(base_kind="polynomial", base_config={"degree": 4}, residual_depth=2, residual_degree=2),
     "config": {"base_kind": "polynomial", "base_config": {"degree": 4}, "residual_depth": 2, "residual_degree": 2}},
    {"family": "hybrid", "tag": "hybrid_spec1_h2q", "factory": _hybrid(base_kind="spectral", base_config={"max_freq": 1}, residual_depth=2, residual_degree=2),
     "config": {"base_kind": "spectral", "base_config": {"max_freq": 1}, "residual_depth": 2, "residual_degree": 2}},
    # Adaptive region planner variants (used in decomposition/selection experiments)
    {"family": "adaptive_region_selection", "tag": "adaptive_k4", "factory": _adaptive(k_regions=4, target_rms=0.025), "config": {"k_regions": 4, "target_rms": 0.025}},
    {"family": "adaptive_region_selection", "tag": "adaptive_k6", "factory": _adaptive(k_regions=6, target_rms=0.025), "config": {"k_regions": 6, "target_rms": 0.025}},
    {"family": "adaptive_region_selection", "tag": "adaptive_k10", "factory": _adaptive(k_regions=10, target_rms=0.025), "config": {"k_regions": 10, "target_rms": 0.025}},
]

FAMILIES = ["sdf_baseline", "polynomial_implicit", "rational_implicit", "fourier_spectral",
            "compact_rbf", "local_hermite", "sparse_volumetric", "parametric_patches",
            "structural_program", "hybrid", "adaptive_region_selection"]

EXPERIMENT_FAMILIES = ["sdf_baseline", "polynomial_implicit", "rational_implicit",
                       "fourier_spectral", "compact_rbf", "local_hermite",
                       "sparse_volumetric", "parametric_patches", "structural_program",
                       "hybrid", "adaptive_region_selection"]

LOD_CONFIGS = {
    "sdf_baseline": ["grid10_fp16", "grid14_fp16", "grid18_fp16"],
    "polynomial_implicit": ["poly3", "poly4", "poly6"],
    "rational_implicit": ["rat41", "rat42", "rat62"],
    "fourier_spectral": ["spectral1", "spectral2", "spectral3"],
    "compact_rbf": ["rbf24_08", "rbf32_10", "rbf64_11"],
    "local_hermite": ["hermite_d1_c3", "hermite_d2_q2", "hermite_d3_q2"],
    "sparse_volumetric": ["sparse_d2", "sparse_d3", "sparse_d4"],
    "parametric_patches": ["patch4_c3", "patch8_c3", "patch16_c3"],
    "structural_program": ["struct1_k1", "struct2_k2", "struct4_k4"],
    "hybrid": ["hybrid_rbf24_h2q", "hybrid_poly4_h2q"],
    "adaptive_region_selection": ["adaptive_k4", "adaptive_k6", "adaptive_k10"],
}

GPU_REPRESENTATIVE_SHAPES = ["sphere", "aircraft_assembly", "rabbit"]
GPU_LOD_SHAPES = ["aircraft_assembly", "rabbit"]
GPU_LOD_FAMILIES = ["sdf_baseline", "compact_rbf", "local_hermite", "parametric_patches"]
CONVERSION_SHAPES = ["sphere", "torus", "vehicle", "aircraft_assembly", "repeated_architecture",
                     "thin_concavity", "hollow_shell", "rabbit"]


def configs_by_family() -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for c in CONFIGS:
        out.setdefault(c["family"], []).append(c)
    return out


def config_by_tag(tag: str) -> Dict[str, Any]:
    for c in CONFIGS:
        if c["tag"] == tag:
            return c
    raise KeyError(tag)


def available_for_shape(entry: Dict[str, Any], shape_name: str, split: Dict[str, Any]) -> bool:
    if entry.get("requires_analytic"):
        return bool(split.get("analytic_csg")) and shape_name in uf.REFERENCE_DEFS
    return True
