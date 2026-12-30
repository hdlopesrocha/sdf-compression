#!/usr/bin/env python3
"""Canonical mixed-representation interoperability objects."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np

import representations as rp
from representations import (
    AnalyticPrimitive, LocalTaylorField, HybridResidualAdapter, BezierPatchAdapter,
    StructuralProgramAdapter, USIRAdapter, UniversalRepresentation,
)
from hybrid_scene import UniversalObject, SpatialRegion
from conversion_graph import primitive_to_structural
import conversion_graph as cg

DOMAIN_HALF = 0.62
BOUNDS = ([-DOMAIN_HALF] * 3, [DOMAIN_HALF] * 3)


def build_hybrid_partition_sphere(dataset: Dict[str, Any]) -> Dict[str, Any]:
    """Four-quadrant hybrid sphere: exact analytic SDF, structural CSG program,
    local Taylor cells and a global-base+local-residual hybrid."""
    t0 = time.perf_counter()
    sp = dataset["shapes"]["sphere"]
    lo = np.full(3, -DOMAIN_HALF); hi = np.full(3, DOMAIN_HALF)
    exact = AnalyticPrimitive("sphere", {"center": [0.0, 0.0, 0.0], "radius": 0.46}, "sphere")
    struct = primitive_to_structural(exact)
    # left-upper local Taylor region
    b2_lo = np.array([-DOMAIN_HALF, -DOMAIN_HALF, 0.0]); b2_hi = np.array([0.0, DOMAIN_HALF, DOMAIN_HALF])
    t1 = time.perf_counter()
    local = LocalTaylorField.fit(sp["_fn"], "sphere_local_upper_left", (b2_lo, b2_hi),
                                 cells=(2, 2, 2), degree=3)
    local_fit = time.perf_counter() - t1
    # right-upper hybrid residual region
    t1 = time.perf_counter()
    hyb = HybridResidualAdapter.fit("sphere_hybrid_upper_right", sp, base_kind="rbf",
                                    base_config={"n_centers": 24, "support": 0.8},
                                    residual_depth=2, residual_degree=2)
    hyb_fit = time.perf_counter() - t1
    regions = [
        SpatialRegion("analytic_sw", exact, [-DOMAIN_HALF, -DOMAIN_HALF, -DOMAIN_HALF], [0.0, DOMAIN_HALF, 0.0],
                      role="volume", priority=0, label="analytic_exact_sphere",
                      metadata={"region_index": 0, "capability_requirements": ["ray_intersection", "implicit_function_eval"]}),
        SpatialRegion("structural_se", struct, [0.0, -DOMAIN_HALF, -DOMAIN_HALF], [DOMAIN_HALF, DOMAIN_HALF, 0.0],
                      role="volume", priority=0, label="structural_csg_program_sphere",
                      metadata={"region_index": 1, "capability_requirements": ["ray_intersection", "implicit_function_eval"]}),
        SpatialRegion("local_taylor_nw", local, b2_lo, b2_hi, role="volume", priority=0,
                      label="local_taylor_cells", error_bound=0.02,
                      metadata={"region_index": 2, "capability_requirements": ["ray_intersection", "implicit_function_eval"]}),
        SpatialRegion("hybrid_residual_ne", hyb, [0.0, -DOMAIN_HALF, 0.0], [DOMAIN_HALF, DOMAIN_HALF, DOMAIN_HALF],
                      role="volume", priority=0, label="hybrid_global_plus_local_residual", error_bound=0.03,
                      metadata={"region_index": 3, "capability_requirements": ["ray_intersection", "implicit_function_eval"]}),
    ]
    contract = {"positional_tolerance": 0.025, "normal_deg_tolerance": 20.0,
                "sign_consistency": True, "watertight": False, "value_tolerance": 0.03}
    links = [
        {"a": "analytic_sw", "b": "structural_se", "kind": "volume_volume_partition", "axis": 0, "contract": contract},
        {"a": "analytic_sw", "b": "local_taylor_nw", "kind": "volume_volume_partition", "axis": 2, "contract": contract},
        {"a": "structural_se", "b": "hybrid_residual_ne", "kind": "volume_volume_partition", "axis": 2, "contract": contract},
        {"a": "local_taylor_nw", "b": "hybrid_residual_ne", "kind": "volume_volume_partition", "axis": 0, "contract": contract},
    ]
    obj = UniversalObject("hybrid_partition_sphere", regions, links=links, composition="partition",
                          bounds=BOUNDS, metadata={"pipeline": "hybrid_partition",
                                                   "reference_shape": "sphere",
                                                   "families": ["analytic_primitive", "structural_program",
                                                                "local_taylor_field", "hybrid_residual"],
                                                   "test_seam_roles": "analytic/structural/local/hybrid quadrants"})
    return {"object": obj, "build_sec": time.perf_counter() - t0,
            "local_fit_sec": local_fit, "hybrid_fit_sec": hyb_fit,
            "reference_shape": "sphere"}


def build_hybrid_surface_sphere(dataset: Dict[str, Any], max_patches: int = 16, degree: int = 3) -> Dict[str, Any]:
    """Overlay object combining a volume exact SDF and a surface-only Bezier patch
    approximation of the same sphere; exercises mixed volume/surface semantics."""
    t0 = time.perf_counter()
    sp = dataset["shapes"]["sphere"]
    vol = AnalyticPrimitive("sphere", {"center": [0.0, 0.0, 0.0], "radius": 0.46}, "sphere")
    t1 = time.perf_counter()
    patch = BezierPatchAdapter.fit("sphere", sp, max_patches=int(max_patches), degree=int(degree),
                                   grid=7, tess_seg=2)
    patch_fit = time.perf_counter() - t1
    regions = [
        SpatialRegion("sphere_volume", vol, [-DOMAIN_HALF] * 3, [DOMAIN_HALF] * 3,
                      role="volume", priority=0, label="analytic_volume_sphere",
                      metadata={"region_index": 0, "capability_requirements": ["ray_intersection", "implicit_function_eval"]}),
        SpatialRegion("sphere_patch_overlay", patch, [-DOMAIN_HALF] * 3, [DOMAIN_HALF] * 3,
                      role="surface", priority=1, label="bezier_patch_surface_overlay",
                      boundary_contract={"positional_tolerance": 0.08, "normal_deg_tolerance": 32.0,
                                         "sign_consistency": False, "watertight": False, "value_tolerance": 0.08},
                      metadata={"region_index": 1, "capability_requirements": ["ray_intersection", "surface_query"],
                                "surface_only": True}),
    ]
    links = [
        {"a": "sphere_volume", "b": "sphere_patch_overlay", "kind": "volume_surface_overlay",
         "contract": {"positional_tolerance": 0.08, "normal_deg_tolerance": 32.0,
                      "sign_consistency": False, "watertight": False, "value_tolerance": 0.08}},
    ]
    obj = UniversalObject("hybrid_surface_sphere", regions, links=links, composition="overlay",
                          bounds=BOUNDS, metadata={"pipeline": "hybrid_surface_overlay",
                                                   "reference_shape": "sphere",
                                                   "families": ["analytic_primitive", "bezier_patch"],
                                                   "field_semantics": "volume regions only; patch overlay is surface-only"})
    return {"object": obj, "build_sec": time.perf_counter() - t0, "patch_fit_sec": patch_fit,
            "reference_shape": "sphere", "patches": int(patch.model.meta.get("patches", 0))}
