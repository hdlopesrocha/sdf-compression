#!/usr/bin/env python3
"""Hypothesis generation from the measured algorithm catalogue and dataset
weakness profile.  Hypotheses are explicit, falsifiable records; none is
marked supported until evaluated by the experiment engine.
"""
from __future__ import annotations

import copy
from collections import Counter
from typing import Any, Dict, List, Optional

import components as comp
import search as srch


def generate_hypotheses(catalogue: Optional[Dict[str, Any]] = None,
                        dataset_meta: Optional[Dict[str, Any]] = None,
                        pilot_outcomes: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    cat_names = {a.get("name") for a in (catalogue or {}).get("algorithms", [])} if catalogue else set()
    shapes = list((dataset_meta or {}).keys())
    def spec(bop, bp, rop=None, rp=None, passes=None):
        return srch.make_spec(bop, bp, rop, rp, passes or [])
    specs = [
        ("H1", "symbol_dictionary_plus_quadratic_region_residual",
         "Fine detail and thin features are poorly captured by coarse symbol blocks, while adaptive region residuals can localize correction.",
         ["symbol_dictionary", "adaptive_quadratic_region_residual"],
         ["production symbol dictionary (shared blocks + residual layers)", "Prompt 05-09 adaptive/region polynomial hierarchies"],
         "Symbols should compress repeated local patches compactly; a residual fitted only on the remaining error should recover thin/detail geometry at lower byte cost than a finer grid everywhere.",
         ["excessive_geometric_error", "lost_topology", "thin_feature_destruction", "poor_compression"],
         "On repeated_architecture and thin_concavity, H1 must achieve test field max <= manual baseline and zlib bytes <= manual baseline on at least one shape, and remain feasible on >=75% of development shapes; otherwise rejected.",
         spec("symbol", {"dim": 12, "block_dim": 4, "n_symbols": 8, "bits": 16},
              "region", {"budget": 0.03, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
              ["canonicalize", "algebraic", "cse_dce"])),
        ("H2", "wavelet_plus_region_residual",
         "Global spectral wavelet compression can represent multiscale fields compactly but rings/oscillates at sharp/thin local detail.",
         ["haar_wavelet_spectrum", "adaptive_quadratic_region_residual"],
         ["Prompt 09 wavelet family", "Prompt 05 hybrid residual octree / region polynomial"],
         "A sparse Haar/Walsh base captures smooth global energy; sparse quadratic region cells localize sharp corrections near high-frequency/thin features.",
         ["unstable_lod_transition", "poor_compression", "excessive_geometric_error"],
         "On curved_ripple, aircraft_assembly and thin_concavity, H2 must beat single wavelet and single region manual baselines in validation field max or bytes on at least two shapes without losing feasibility; otherwise rejected.",
         spec("wavelet", {"dim": 16, "keep_fraction": 0.25, "bits": 16},
              "region", {"budget": 0.03, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
              [])),
        ("H3", "tensor_train_plus_region_residual",
         "Low-rank tensor cores are compact for smooth separable fields but underfit irregular/localized residuals.",
         ["tensor_train", "adaptive_quadratic_region_residual"],
         ["Prompt 09 tensor-train family", "adaptive multi-region residual models"],
         "TT-SVD captures global structure; region residuals handle local errors, potentially Pareto-improving error-bytes trade-off on CSG/multiscale shapes.",
         ["excessive_geometric_error", "thin_feature_destruction"],
         "On mechanical_assembly and aircraft_assembly, H3 must reduce validation field max or bytes versus manual grid/analytic baselines while passing CPU/GPU validation if promoted; otherwise rejected.",
         spec("tensor", {"dim": 8, "rank1": 3, "rank2": 4},
              "region", {"budget": 0.03, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
              [])),
        ("H4", "grid_plus_symbol_residual",
         "Regular grids are simple but waste bytes on repeated structures; a symbol dictionary can compact the residual.",
         ["regular_grid", "symbol_dictionary_residual"],
         ["production dense grid baseline", "Prompt 09 symbol-field family"],
         "A coarse grid captures global field, and a low-rank symbol dictionary encodes residual blocks; may reduce bytes on repetitive geometry.",
         ["poor_compression", "lost_topology", "incorrect_sign"],
         "On repeated_architecture and terrain, H4 must be feasible and have lower validation field max or bytes than the manual grid baseline on at least one shape; otherwise rejected.",
         spec("grid", {"dim": 12, "bits": 16},
              "symbol", {"dim": 8, "block_dim": 4, "n_symbols": 8, "bits": 16},
              [])),
        ("H5", "rbf_plus_region_residual",
         "Global Gaussian RBFs approximate smooth organic fields but blur high-curvature/local features.",
         ["gaussian_rbf", "adaptive_quadratic_region_residual"],
         ["Prompt 09 RBF family", "local adaptive region models"],
         "Smooth radial basis handles organic/low-frequency shape; local quadratic residual recovers scanned/organic detail.",
         ["high_register_pressure", "poor_compression", "excessive_geometric_error"],
         "On rabbit/hollow_shell, H5 must be feasible and improve validation field max over a single RBF or grid baseline on at least one shape; otherwise rejected.",
         spec("rbf", {"n_centers": 24, "epsilon": 1.35, "bits": 16, "centers_mode": "farthest"},
              "region", {"budget": 0.03, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 16, "n_lattice": 4, "adapt": True},
              [])),
        ("H6", "symbol_plus_grid_residual",
         "A symbol dictionary captures repeats but is discontinuous between blocks; a small dense residual grid can smooth/refine.",
         ["symbol_dictionary", "dense_grid_residual"],
         ["production symbol dictionary", "Prompt 09 sampled grid"],
         "Symbol base accounts for repeated structures; residual grid corrects block boundary error with regular interpolation.",
         ["unstable_lod_transition", "poor_compression", "incorrect_sign"],
         "On repeated_architecture and mechanical_assembly, H6 must be feasible and Pareto-improve validation field max/bytes over manual baseline on at least one shape; otherwise rejected.",
         spec("symbol", {"dim": 12, "block_dim": 4, "n_symbols": 8, "bits": 16},
              "grid", {"dim": 8, "bits": 16}, ["canonicalize", "algebraic", "cse_dce"])),
        ("H7", "wavelet_plus_symbol_residual",
         "Wavelet captures global multiscale field; symbol dictionary can compactly represent repeated large residual patterns.",
         ["haar_wavelet_spectrum", "symbol_dictionary_residual"],
         ["Prompt 09 wavelet family", "Prompt 09 symbol family"],
         "Spectral base handles smooth multiscale component; symbol residual targets repeated architectural/local errors.",
         ["thin_feature_destruction", "lost_topology", "poor_compression"],
         "On repeated_architecture and terrain, H7 must be feasible and improve validation field max or bytes over manual baseline on at least one shape; otherwise rejected.",
         spec("wavelet", {"dim": 16, "keep_fraction": 0.25, "bits": 16},
              "symbol", {"dim": 8, "block_dim": 4, "n_symbols": 8, "bits": 16}, [])),
        ("H8", "compiler_structural_factoring_for_analytic_csg",
         "Large analytic CSG expressions contain repeated translated primitives that can be factored by compiler passes without changing exact semantics.",
         ["typed_USIR_analytic_csg", "bounded_compiler_passes"],
         ["Prompt 09 universal compiler canonicalize/CSE-DCE/structural factoring", "production analytical CSG registry"],
         "Structural factoring plus CSE/DCE should reduce serialized bytes and node count on analytic shapes while preserving exactness; no new geometry approximation is introduced.",
         ["slow_build", "malformed_candidate", "no_byte_reduction"],
         "On analytic-capable development shapes, H8 must reduce serialized bytes versus unoptimized analytic_csg (same exact error) and validate exact equivalence; otherwise rejected.",
         spec("analytic_csg", {}, None, None, ["canonicalize", "algebraic", "cse_dce", "structural"])),
    ]
    hyps = []
    for hid, title, problem, combines, existing, rationale, failure_modes, falsification, cspec in specs:
        hyps.append({
            "id": hid, "title": title, "problem": problem,
            "combines": list(combines), "existing_approaches": list(existing),
            "rationale": rationale,
            "expected_failure_modes": list(failure_modes),
            "falsification_experiment": {
                "statement": falsification,
                "dataset": "same 12-shape Prompt 11 protocol; discovery on 8 train shapes",
                "baseline": "manual selection per shape (analytic_csg for analytic shapes; grid16 for terrain/organic; wavelet16 high-frequency; quadratic region for thin/topology)",
                "candidate_spec": copy.deepcopy(cspec),
                "metrics": ["test_field_max", "test_sign_error", "occupancy_iou", "thin_feature_recall", "asset_bytes_zlib", "cpu_eval_us_per_point", "feasibility"],
                "test_shapes": [s for s in shapes if s in ("repeated_architecture", "thin_concavity", "curved_ripple", "aircraft_assembly", "mechanical_assembly", "terrain", "rabbit", "hollow_shell")],
            },
            "candidate_spec": cspec,
            "status": "unverified",
            "evaluation": None,
            "provenance": "unverified hypothesis generated from catalogue + measured pilot weaknesses; not a claim",
            "catalogue_evidence": sorted(list(cat_names & {"symbol", "predictive", "wavelet", "tensor_train", "adaptive", "xdf", "universal_compiler", "structure", "multiresolution"}))[:8],
        })
    return hyps


def update_hypothesis_status(hyp: Dict[str, Any], candidate_outcomes: List[Dict[str, Any]],
                             manual_outcomes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Attach measured per-shape evidence and update support/reject status."""
    by_shape = {r["shape"]: r for r in candidate_outcomes}
    man_by_shape = {r["shape"]: r for r in manual_outcomes}
    rows = []
    improved_shapes = []
    feasible_shapes = 0
    comparable_shapes = 0
    failures = Counter()
    for sh, r in by_shape.items():
        m = r.get("metrics") or {}
        val = m.get("val") or {}; test = m.get("test") or {}
        size = m.get("size") or {}; cpu = m.get("cpu") or {}
        mo = man_by_shape.get(sh)
        mv = ((mo or {}).get("metrics") or {}).get("val") or {}
        ms = ((mo or {}).get("metrics") or {}).get("size") or {}
        feasible = bool(r.get("feasible", False))
        if feasible:
            feasible_shapes += 1
        if mo:
            comparable_shapes += 1
            if feasible and (not mo.get("feasible", False) or
                             float(val.get("field_max", 1e9)) < float(mv.get("field_max", 1e9)) or
                             (float(val.get("field_max", 1e9)) <= float(mv.get("field_max", 1e9)) + 1e-9 and
                              float(size.get("asset_bytes_zlib", 1e18)) < float(ms.get("asset_bytes_zlib", 1e18)))):
                improved_shapes.append(sh)
        for lab in r.get("failure_labels", []):
            failures[lab] += 1
        rows.append({
            "shape": sh, "feasible": feasible, "failure_labels": list(r.get("failure_labels", [])),
            "val_field_max": val.get("field_max"), "val_sign_error": val.get("sign_error"),
            "val_occupancy_iou": val.get("occupancy_iou"), "val_thin_recall": val.get("thin_feature_recall"),
            "test_field_max": test.get("field_max"), "test_sign_error": test.get("sign_error"),
            "test_occupancy_iou": test.get("occupancy_iou"), "test_thin_recall": test.get("thin_feature_recall"),
            "asset_bytes_zlib": size.get("asset_bytes_zlib"),
            "manual_val_field_max": mv.get("field_max") if mo else None,
            "manual_asset_bytes_zlib": ms.get("asset_bytes_zlib") if mo else None,
            "improved_vs_manual": sh in improved_shapes,
        })
    n = len(rows)
    if n == 0:
        status = "not_evaluated"
    elif improved_shapes and feasible_shapes >= max(1, int(0.5 * n)):
        status = "supported_on_subset"
    elif feasible_shapes == 0 or (improved_shapes == [] and comparable_shapes >= 2 and failures.get("excessive_geometric_error", 0) > n / 2):
        status = "rejected"
    else:
        status = "inconclusive"
    hyp = copy.deepcopy(hyp)
    hyp["status"] = status
    hyp["evaluation"] = {
        "candidate_shapes": sorted(by_shape.keys()),
        "feasible_shapes": feasible_shapes, "shapes_evaluated": n,
        "improved_shape_count": len(improved_shapes), "improved_shapes": sorted(improved_shapes),
        "failure_counts": dict(sorted(failures.items())),
        "per_shape": rows,
        "judgement_rule": "supported_on_subset if >=1 feasible shape Pareto-dominates manual baseline on validation max-error/bytes and feasible on >=50% evaluated shapes; rejected if no shapes feasible or errors exceed threshold on majority; otherwise inconclusive.",
        "provenance": "measured candidate outcomes in Prompt 11 protocol",
    }
    return hyp
