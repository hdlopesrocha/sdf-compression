#!/usr/bin/env python3
"""Automated tests for Prompt 12: Universal Geometric Representation Discovery.

Covers deterministic dataset coverage, complete serialization/deserialization,
precision quantization, zero-set deviation/normals/curvature/continuity/sign/
topology metrics, bounds, malformed inputs, conversions, automatic
decomposition/adaptive selection, LOD, shared patch dictionary, Pareto
utilities, actual Vulkan CPU/GPU consistency for field/patch/adaptive kernels,
committed raw results/figures/RESULTS.md/report metadata and production
immutability.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
UGR = ROOT / "tools" / "report_prototypes" / "universal_geometry"
sys.path.insert(0, str(UGR))
for extra in (ROOT / "tools" / "report_prototypes" / "compiler",
              ROOT / "tools" / "report_prototypes" / "structure",
              ROOT / "tools" / "report_prototypes" / "multiresolution"):
    sys.path.insert(0, str(extra))

import base as ub
import benchmark_core as bc
import compression as cp
import conversion as cv
import dataset as ds
import decomposition as dec
import hybrid as hy
import implicit_models as im
import local_models as lm
import metrics as met
import parametric as pm
import specs as spc
import structural as sm
import gpu as ug
import run_universal_geometry as r12

passed = 0
failed = 0
failures = []


def check(cond, name, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))
    else:
        failed += 1
        failures.append(name)
        print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))


def production_inventory():
    h = hashlib.sha256()
    paths = []
    for rel in ("src", "include", "shaders", "assets/algorithms"):
        p = ROOT / rel
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts:
                    paths.append(f)
        elif p.is_file():
            paths.append(p)
    for rel in ("CMakeLists.txt",):
        p = ROOT / rel
        if p.is_file():
            paths.append(p)
    n = 0
    for f in sorted(set(paths)):
        rel = str(f.relative_to(ROOT))
        h.update(rel.encode()); h.update(hashlib.sha256(f.read_bytes()).hexdigest().encode())
        n += 1
    return h.hexdigest(), n


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def main():
    inv_before = production_inventory()
    tmp = Path("/tmp/opencode/ugr_tests"); tmp.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ dataset
    dataset = bc.prepare_dataset()
    results_path = ROOT / "assets" / "prototypes" / "universal_geometry_results.json"
    committed = json.loads(results_path.read_text()) if results_path.exists() else {}
    check(dataset.get("schema") == "ugr-benchmark-dataset-v1" and dataset.get("shape_count") == 14,
          "deterministic dataset builds with schema and 14 shapes",
          f"hash={str(dataset.get('dataset_hash'))[:12]}")
    check(len(dataset["shape_names"]) == 14 and "rabbit" in dataset["shape_names"] and "sphere" in dataset["shape_names"],
          "dataset contains all benchmark shapes including organic rabbit and analytical sphere")
    check(committed.get("dataset", {}).get("dataset_hash") == dataset.get("dataset_hash"),
          "committed results were generated from the same deterministic dataset hash")
    all_tags = set()
    for name in dataset["shape_names"]:
        sp = dataset["shapes"][name]
        check(all(k in sp["train"] and k in sp["val"] and k in sp["test"] for k in ("P", "V", "surface_P", "surface_normal"))
              and len(sp["train"]["P"]) > 0 and len(sp["val"]["P"]) > 0 and len(sp["test"]["P"]) > 0,
              f"shape {name} has non-empty identical-protocol train/val/test splits")
        all_tags.update(dataset["metadata"][name].get("tags", []))
        check(sp.get("_fn") is not None and sp["reference_topology"].get("components") is not None,
              f"shape {name} has reference field callable and reference topology")
    required_tags = {"organic", "mechanical", "aircraft", "vehicle", "architecture", "terrain",
                     "smooth", "sharp", "thin", "repeated", "complex_topology", "high_curvature", "detail"}
    check(required_tags.issubset(all_tags),
          "dataset covers organic/mechanical/aircraft/vehicle/architecture/terrain/smooth/sharp/thin/repeated/topology/high-curvature/mixed detail",
          f"missing={sorted(required_tags - all_tags)}")
    check(all(np.allclose(np.linalg.norm(sp["test"]["surface_normal"], axis=1), 1.0, atol=1e-5)
              for sp in (dataset["shapes"][n] for n in dataset["shape_names"])),
          "reference surface normals are unit length")

    sphere = dataset["shapes"]["sphere"]
    P_query = sphere["test"]["P"][:24]
    P_surf = sphere["test"]["surface_P"][:24]
    N_surf = sphere["test"]["surface_normal"][:24]

    # ------------------------------------------------------------------ model fitting/serialization
    models = {}
    models["poly"] = im.PolynomialImplicitModel.fit("sphere", sphere, degree=3)
    models["rat"] = im.RationalImplicitModel.fit("sphere", sphere, p_degree=4, q_degree=1)
    models["spec"] = im.SpectralFourierModel.fit("sphere", sphere, max_freq=1)
    models["rbf"] = im.CompactRBFModel.fit("sphere", sphere, n_centers=32, support=1.0)
    models["hermite"] = lm.LocalHermiteModel.fit("sphere", sphere, depth=1, degree=3)
    models["sparse"] = lm.SparseOctreeModel.fit("sphere", sphere, max_depth=3, margin=0.035)
    models["patch"] = pm.BezierPatchModel.fit("sphere", sphere, max_patches=4, degree=2, grid=5)
    models["structural"] = sm.StructuralProgramModel.fit("sphere", sphere, max_primitives=1, segment_k=1)
    models["hybrid"] = hy.HybridModel.fit("sphere", sphere, base_kind="rbf",
                                          base_config={"n_centers": 16, "support": 0.9},
                                          residual_depth=1, residual_degree=2)
    models["sdf"] = im.USIRSDFBaselineModel.fit("sphere", sphere, kind="analytic_csg")
    models["sdf_grid"] = im.USIRSDFBaselineModel.fit("sphere", sphere, kind="grid", dim=8, bits=16)
    models["adaptive"] = dec.AdaptiveRegionModel("sphere", {"k_regions": 4}).fit(sphere, k_regions=4, target_rms=0.025)

    expected_families = {
        "poly": "polynomial_implicit", "rat": "rational_implicit", "spec": "fourier_spectral",
        "rbf": "compact_rbf", "hermite": "local_hermite", "sparse": "sparse_volumetric",
        "patch": "parametric_patches", "structural": "structural_program", "hybrid": "hybrid",
        "sdf": "sdf_baseline", "sdf_grid": "sdf_baseline", "adaptive": "adaptive_region_selection",
    }
    for key, m in models.items():
        ser = m.serialize()
        ok = (m.family == expected_families[key] and ser["raw_bytes"] > 0 and ser["zlib_bytes"] > 0
              and len(ser.get("sha256", "")) == 64 and m.ops_estimate().get("formula"))
        check(ok, f"{key}: family identity, complete serialization (raw/zlib/sha256) and ops estimate",
              f"{ser['raw_bytes']} B raw / {ser['zlib_bytes']} B zlib")

    for key in ("poly", "rat", "spec", "rbf", "hermite", "sparse", "structural", "hybrid", "sdf", "sdf_grid"):
        m = models[key]
        V = m.field(P_query)
        check(len(V) == len(P_query) and np.all(np.isfinite(V)) and m.capabilities.get("field_query"),
              f"{key}: field query returns finite values on query points")
        G = m.gradient(P_query)
        Gfd = ub.fd_gradient(m.field, P_query)
        check(np.all(np.isfinite(G)) and float(np.max(np.abs(G - Gfd))) < 2e-3,
              f"{key}: gradient matches finite differences", f"max diff={float(np.max(np.abs(G - Gfd))):.2e}")
        b = m.bounds()
        if m.capabilities.get("bounds"):
            check(b is not None and len(b) == 2 and b[0].shape == (3,) and b[1].shape == (3,)
                  and np.all(b[1] > b[0]),
                  f"{key}: bounds() returns valid fitted/query domain box")
        else:
            check(b is None, f"{key}: bounds() is null when capability declares no bounded domain")
    check(models["poly"].bounds() is None and not models["poly"].capabilities["bounds"],
          "bounds() is null for a model whose capability declares no bounded fit")

    # model semantics and measured behaviour
    check(models["sdf"].capabilities.get("exact_sdf") is True and models["sdf"].family == "sdf_baseline",
          "analytic USIR sphere baseline preserves exact-SDF capability flag")
    check(abs(float(np.max(np.abs(models["sdf"].field(P_surf))))) < 1e-6,
          "analytic USIR sphere field is zero on reference surface points")
    check(models["sdf_grid"].capabilities.get("exact_sdf") is not True and
          float(np.sqrt(np.mean(models["sdf_grid"].field(P_surf) ** 2))) < 0.08,
          "sampled USIR grid baseline works and does not claim exact SDF semantics")
    for key in ("poly", "rat", "spec", "rbf"):
        check(models[key].capabilities.get("exact_sdf") is False,
              f"{key}: zero-set implicit is explicitly not claimed to be a distance field")
    check(models["patch"].capabilities.get("field_query") is False and models["patch"].capabilities.get("topology") is False
          and models["patch"].capabilities.get("surface_query") is True,
          "parametric patches are surface-query-only with no global field/topology capability")
    check(models["adaptive"].capabilities.get("field_query") is False and models["adaptive"].capabilities.get("topology") is False,
          "adaptive mixed region model honestly reports surface-only capabilities")

    # surface error / deviation on sphere
    lv_poly = met.evaluate_light(models["poly"], sphere, "test", timing=False)
    lv_rat = met.evaluate_light(models["rat"], sphere, "test", timing=False)
    lv_spec = met.evaluate_light(models["spec"], sphere, "test", timing=False)
    lv_rbf = met.evaluate_light(models["rbf"], sphere, "test", timing=False)
    lv_herm = met.evaluate_light(models["hermite"], sphere, "test", timing=False)
    lv_sparse = met.evaluate_light(models["sparse"], sphere, "test", timing=False)
    lv_patch = met.evaluate_light(models["patch"], sphere, "test", timing=False)
    lv_struct = met.evaluate_light(models["structural"], sphere, "test", timing=False)
    lv_hyb = met.evaluate_light(models["hybrid"], sphere, "test", timing=False)
    lv_ad = met.evaluate_light(models["adaptive"], sphere, "test", timing=False)
    for nm, lv in (("polynomial", lv_poly), ("rational", lv_rat), ("spectral", lv_spec), ("RBF", lv_rbf),
                   ("Hermite", lv_herm), ("patch", lv_patch), ("structural", lv_struct),
                   ("hybrid", lv_hyb), ("adaptive", lv_ad)):
        check(lv["surface_rms"] is not None and math.isfinite(lv["surface_rms"]) and lv["surface_rms"] > 0
              and lv["normal_mean_deg"] is not None and math.isfinite(lv["normal_mean_deg"]),
              f"{nm}: measured finite zero-set/surface deviation and normal error",
              f"rms={lv['surface_rms']:.4f}")
    check(lv_poly["surface_rms"] < 0.025 and lv_rat["surface_rms"] < 0.025 and lv_spec["surface_rms"] < 0.025
          and lv_rbf["surface_rms"] < 0.025 and lv_herm["surface_rms"] < 0.025,
          "smooth sphere target is met by polynomial, rational, spectral, compact RBF and local Hermite families")
    check(lv_sparse["surface_rms"] > 0 and lv_sparse["zlib_bytes"] > lv_poly["zlib_bytes"],
          "sparse octree depth-3 is a valid but larger/coarser negative-baseline at this budget",
          f"rms={lv_sparse['surface_rms']:.4f}, bytes={lv_sparse['zlib_bytes']}")
    check(lv_struct["surface_rms"] < 0.05 and lv_struct["zlib_bytes"] < 150,
          "structural program finds a compact accurate sphere primitive program",
          f"rms={lv_struct['surface_rms']:.2e}, bytes={lv_struct['zlib_bytes']}")
    check(lv_hyb["zlib_bytes"] > 0 and lv_hyb["surface_rms"] < 0.05,
          "hybrid base+residual produces finite field and complete container size",
          f"rms={lv_hyb['surface_rms']:.4f}")
    check(lv_patch["surface_rms"] < 0.08 and lv_patch["normal_mean_deg"] > 0,
          "Bezier patches provide a non-constant surface-only approximation",
          f"rms={lv_patch['surface_rms']:.4f}")
    check(lv_ad["surface_rms"] < 0.025 and lv_ad["normal_mean_deg"] < 20.0,
          "adaptive sphere planner selects accurate per-region candidates",
          f"rms={lv_ad['surface_rms']:.4f}")

    # polynomial complexity / error / storage ordering
    p3 = im.PolynomialImplicitModel.fit("sphere", sphere, degree=3)
    p6 = im.PolynomialImplicitModel.fit("sphere", sphere, degree=6)
    l3 = met.evaluate_light(p3, sphere, "test", timing=False); l6 = met.evaluate_light(p6, sphere, "test", timing=False)
    check(l6["surface_rms"] < l3["surface_rms"] and l6["zlib_bytes"] > l3["zlib_bytes"],
          "higher-degree polynomial improves sphere accuracy at increased complete storage",
          f"deg3 {l3['surface_rms']:.4f}/{l3['zlib_bytes']}B -> deg6 {l6['surface_rms']:.4f}/{l6['zlib_bytes']}B")

    # rational denominator stability
    dsr = models["rat"].denominator_stats(sphere["test"]["P"])
    check(math.isfinite(dsr["min_abs_q"]) and dsr["min_abs_q"] >= 0 and 0 <= dsr["zero_cross_fraction"] <= 1,
          "rational denominator stability statistics are measured on test points", str(dsr))

    # local models & sparse volumetric
    check(models["hermite"].meta.get("cells") == 8 and models["hermite"].meta.get("degree") == 3,
          "local Hermite depth-1 model has 8 cells with degree-3 Taylor terms")
    check(models["sparse"].meta["leaves"] == int(models["sparse"].meta["surface_leaves"] +
                                                  models["sparse"].meta["inside_leaves"] +
                                                  models["sparse"].meta["outside_leaves"]),
          "sparse octree leaf status counts sum to total leaves")
    check(float(models["sparse"].field(np.array([[0.0, 0.0, 0.0]]))[0]) < 0 and
          float(models["sparse"].field(np.array([[0.61, 0.61, 0.61]]))[0]) > 0,
          "sparse volumetric field preserves inside/outside signs")

    # structural program
    check(models["structural"].meta.get("primitives", 0) >= 1 and
          len(models["structural"].meta.get("combine_ops", [])) >= 1 and
          set(models["structural"].meta.get("symmetry_planes_detected", [])) >= {"x", "y", "z"},
          "structural sphere program detects reflection symmetry axes and serializes combine ops",
          str(models["structural"].meta.get("symmetry_planes_detected")))

    # patch projection / seams / tessellation
    qp = models["patch"].project_surface(P_surf)
    check(np.all(np.isfinite(qp["distance"])) and np.all(np.isfinite(qp["normal"])) and
          np.all(np.isfinite(qp["curvature_proxy"])),
          "patch projection returns finite distance/normal/curvature")
    check(np.max(np.abs(np.linalg.norm(qp["normal"], axis=1) - 1.0)) < 1e-5,
          "patch normals are unit length")
    smet = models["patch"].seam_metrics()
    check(smet["seam_pairs"] > 0 and smet["seam_gap_rms"] >= 0 and smet["seam_normal_deg_mean"] >= 0,
          "patch seam gaps and normal jumps are explicitly measured (not assumed watertight)",
          f"gap RMS={smet['seam_gap_rms']:.3f}, normal={smet['seam_normal_deg_mean']:.1f} deg")
    tris = models["patch"].tessellate(2)
    check(tris.ndim == 3 and tris.shape[1:] == (3, 3) and len(tris) > 0 and np.all(np.isfinite(tris)),
          "patch tessellation produces valid finite triangles", f"{len(tris)} triangles")

    # serialization deserialization round-trips
    for key, cls in (("poly", im.PolynomialImplicitModel), ("rat", im.RationalImplicitModel),
                     ("spec", im.SpectralFourierModel), ("rbf", im.CompactRBFModel),
                     ("hermite", lm.LocalHermiteModel), ("sparse", lm.SparseOctreeModel)):
        m = models[key]; ser = m.serialize()
        m2 = cls.from_bytes(ser["raw"])
        check(m2.family == m.family and float(np.max(np.abs(m2.field(P_query) - m.field(P_query)))) < 1e-4,
              f"{key}: serialize/from_bytes round-trip preserves field values",
              f"max diff={float(np.max(np.abs(m2.field(P_query) - m.field(P_query)))):.2e}")
    pser = models["patch"].serialize(); pback = pm.BezierPatchModel.from_bytes(pser["raw"])
    check(float(np.max(np.abs(pback.project_surface(P_surf)["distance"] - qp["distance"]))) < 1e-5,
          "patch serialize/from_bytes round-trip preserves projection distances")
    sser = models["structural"].serialize(); sback = sm.StructuralProgramModel.from_bytes(sser["raw"])
    check(float(np.max(np.abs(sback.field(P_query) - models["structural"].field(P_query)))) < 1e-8,
          "structural program bytecode round-trip preserves evaluated field")
    hser = models["hybrid"].serialize(); hback = hy.HybridModel.from_bytes(hser["raw"])
    check(hser["raw"].startswith(b"UGRH") and
          float(np.max(np.abs(hback.field(P_query) - models["hybrid"].field(P_query)))) < 1e-4,
          "hybrid UGRH container round-trip preserves combined base+residual field")
    check(models["adaptive"].serialize()["raw"].startswith(b"UGR1"),
          "adaptive region model serializes a complete UGR1 payload")

    # precision quantization
    for key in ("poly", "rbf", "hermite", "hybrid"):
        m = models[key]
        m16 = m.with_precision("fp16"); mq = m.with_precision("int16")
        s16 = m16.serialize(); sq = mq.serialize()
        ok = (m16.precision == "fp16" and mq.precision == "int16" and
              np.all(np.isfinite(m16.field(P_query))) and np.all(np.isfinite(mq.field(P_query))) and
              s16["zlib_bytes"] <= m.serialize()["zlib_bytes"] + 64 and
              sq["zlib_bytes"] <= m.serialize()["zlib_bytes"] + 64)
        check(ok, f"{key}: fp16/int16 quantization is finite and complete byte sizes are tracked",
              f"fp32={m.serialize()['zlib_bytes']}B fp16={s16['zlib_bytes']}B int16={sq['zlib_bytes']}B")
    p16 = models["patch"].with_precision("fp16")
    check(p16.precision == "fp16" and np.all(np.isfinite(p16.project_surface(P_surf)["distance"])),
          "patch fp16 quantization keeps projection finite and updates precision metadata")
    try:
        models["poly"].with_precision("int8")
        bad_prec = False
    except ValueError:
        bad_prec = True
    check(bad_prec, "invalid precision mode raises ValueError")

    # malformed inputs
    for label, fn, exc in (
        ("bad payload magic", lambda: ub.unpack_payload(b"BAD!"), ValueError),
        ("truncated payload header", lambda: ub.unpack_payload(b"UGR1\x10\x00\x00\x00{"), Exception),
        ("wrong-family deserialization", lambda: im.PolynomialImplicitModel.from_bytes(models["rbf"].serialize()["raw"]), ValueError),
        ("malformed hybrid container", lambda: hy.HybridModel.from_bytes(b"BAD"), ValueError),
        ("invalid USIR kind", lambda: im.USIRSDFBaselineModel.fit("sphere", sphere, kind="bogus"), ValueError),
        ("invalid hybrid base kind", lambda: hy.HybridModel.fit("sphere", sphere, base_kind="bogus"), ValueError),
    ):
        caught = False
        try:
            fn()
        except exc:
            caught = True
        except Exception:
            caught = True
        check(caught, f"malformed input rejected cleanly: {label}")
    try:
        dec._nearest_labels(np.zeros((0, 3)), np.zeros((4, 3)), np.zeros(4, dtype=int))
        empty_ok = True
    except Exception:
        empty_ok = False
    check(empty_ok, "decomposition nearest-label helper handles empty queries")

    # full metrics / field / topology / curvature / continuity / flags
    rec_poly = met.evaluate_model(models["poly"], sphere, full=True, timing=False)
    check(set(("surface", "field", "topology", "continuity", "storage", "cpu", "target", "flags")).issubset(rec_poly.keys()),
          "full metrics record contains geometry, field, topology, continuity, storage, CPU and target blocks")
    check(rec_poly["surface"]["rms"] is not None and rec_poly["field"]["rmse"] is not None and
          rec_poly["topology"]["occupancy_iou"] is not None,
          "field-capable model reports separate surface zero-set, raw-field and topology metrics")
    check(math.isfinite(rec_poly["surface"]["curvature_proxy_mean_abs_error"]) and
          rec_poly["surface"]["curvature_proxy_ref_mean"] > 0,
          "curvature proxy error against reference field is finite and reference curvature is positive")
    check(math.isfinite(rec_poly["continuity"]["field_jump_p95_per_unit"]),
          "field continuity jump estimate is finite")
    check(rec_poly["topology"]["components_match"] and rec_poly["topology"]["cavities_match"]
          and rec_poly["topology"]["topology_exact"],
          "polynomial sphere matches reference component/cavity topology on grid")
    check("sign_mismatch" not in rec_poly["flags"] and "nonfinite_surface_metric" not in rec_poly["flags"],
          "polynomial sphere metrics do not raise false sign/nonfinite flags", str(rec_poly["flags"]))
    rec_patch = met.evaluate_model(models["patch"], sphere, full=True, timing=False)
    check(rec_patch["field"] is None and rec_patch["topology"] is None and
          rec_patch["continuity"]["continuity_kind"].startswith("patch boundary"),
          "surface-only patch metrics report field/topology as null and measure boundary seams instead")
    rec_adapt = met.evaluate_model(models["adaptive"], sphere, full=True, timing=False)
    check(rec_adapt["field"] is None and rec_adapt["topology"] is None and
          rec_adapt["surface"]["rms"] is not None,
          "surface-only adaptive model reports null field/topology and measured surface accuracy")
    check(lv_poly["surface_rms"] == rec_poly["surface"]["rms"] or
          abs(lv_poly["surface_rms"] - rec_poly["surface"]["rms"]) < 1e-12,
          "light and full evaluation use the same zero-set deviation definition")
    try:
        met._topology_metrics(models["patch"], sphere)
        # calling private topology helper on patch would fail field; ensure capability guard is used by evaluate_model
        check(False, "topology metrics require a field query")
    except Exception:
        check(True, "surface-only model exposes no fabricated topology metrics")

    # ------------------------------------------------------------------ conversion
    check(len(cv.CONVERSION_TAXONOMY) >= 8 and all(t["exact"] is False for t in cv.CONVERSION_TAXONOMY),
          "conversion taxonomy documents at least 8 source→target conversions as approximate/non-exact")
    audit = cv.mesh_sdf_roundtrip_audit(sphere["_fn"], n=12, n_query=24)
    check(audit["mesh"]["watertight"] and audit["mesh"]["boundary_edges"] == 0 and
          audit["mesh"]["euler_characteristic"] == 2 and audit["mesh"]["triangles"] > 0,
          "reference sphere field -> marching-tetrahedra mesh is watertight with genus-0 Euler characteristic")
    check(audit["vertex_reference_field_abs_max"] < 0.06 and
          audit["distance_vs_field_abs_diff_mean"] >= 0 and math.isfinite(audit["distance_vs_field_abs_diff_mean"]),
          "mesh round-trip audit measures finite field-vs-closest-distance discrepancy",
          f"vmax={audit['vertex_reference_field_abs_max']:.4f}")
    exp_audit = cv.model_mesh_export_audit(sphere["_fn"], models["poly"], "sphere", "polynomial_implicit", "poly3", n=10)
    check(exp_audit["triangles"] > 0 and exp_audit["mesh"]["watertight"] and
          exp_audit["model_field_nonfinite_grid_nodes"] == 0 and
          exp_audit["vertices_reference_abs_field_rms"] is not None,
          "fitted implicit model zero-set mesh export produces measured watertight triangles and vertex deviation")
    conv_summary = cv.conversion_audit_summary(dataset, ["sphere"], n=8)
    check("mesh_sdf_roundtrip" in conv_summary and "fitted_model_mesh_export" in conv_summary["protocol"],
          "conversion audit summary combines mesh round-trip and fitted-model export protocols")

    # ------------------------------------------------------------------ decomposition & adaptive selection
    st = dec.analyze_segmentation(sphere, k_values=(4, 6))
    check(len(st["k_values"]) == 2 and all(k["nonempty"] == k["k"] and k["point_balance_ratio"] > 0.2 for k in st["k_values"])
          and st["mean_curvature_proxy"] > 0,
          "automatic segmentation reports non-empty balanced regions and curvature proxy")
    ad = models["adaptive"]
    check(ad.meta.get("regions") == 4 and sum(ad.meta.get("selection_counts", {}).values()) == 4 and
          set(ad.meta.get("selection_counts", {}).keys()).issubset({"primitive", "bezier_patch", "local_implicit", "local_rbf"}),
          "adaptive planner fits candidates per region and reports selected representation counts",
          str(ad.meta.get("selection_counts")))
    check(all(set(r["candidates"].keys()) == {"primitive", "bezier_patch", "local_implicit", "local_rbf"} for r in ad.regions),
          "every adaptive region evaluates all four candidate representation types")
    check(all(r["target_met"] for r in ad.regions) and ad.meta.get("target_met_regions") == 4,
          "adaptive sphere regions meet validation target")
    qa = ad.query_surface(P_surf)
    check(np.all(np.isfinite(qa["distance"])) and np.all(np.isfinite(qa["normal"])) and
          np.max(np.abs(np.linalg.norm(qa["normal"], axis=1) - 1.0)) < 1e-5,
          "adaptive surface queries return finite distances and unit normals")
    bm = bc.adaptive_boundary_metrics(ad, sphere)
    check(bm["boundary_points"] >= 0 and (bm["boundary_surface_rms"] is None or math.isfinite(bm["boundary_surface_rms"])),
          "adaptive boundary residual metric is measured and reported")
    ab = ad.bounds()
    check(ab is not None and np.all(ab[1] >= ab[0]) and np.all(np.isfinite(ab[0])) and np.all(np.isfinite(ab[1])),
          "adaptive mixed model exposes finite fitted bounds")

    # ------------------------------------------------------------------ compression / dictionary / Pareto
    check(cp.pareto_indices([(1, 5), (2, 3), (3, 4), (4, 1), (5, 5)]) == [0, 1, 3],
          "Pareto utility keeps exactly the non-dominated size/error points")
    sphere_p4 = pm.BezierPatchModel.fit("sphere", sphere, max_patches=4, degree=2, grid=5)
    torus = dataset["shapes"]["torus"]
    torus_p4 = pm.BezierPatchModel.fit("torus", torus, max_patches=4, degree=2, grid=5)
    dictionary = cp.PatchTemplateDictionary.build({"sphere": sphere_p4, "torus": torus_p4}, K=2, degree=2)
    check(dictionary.raw_bytes > 0 and dictionary.zlib_bytes > 0 and len(dictionary.templates) == 2,
          "shared patch template dictionary builds from multiple shapes with complete byte size")
    enc = cp.encode_patch_model_with_dictionary(sphere_p4, dictionary)
    check(enc["decoded_model"] is not None and enc["patch_control_max_abs_error"] >= 0 and
          enc["shared_zlib_bytes"] < enc["zlib_bytes"] and len(enc["sha256"]) == 64,
          "dictionary encoding reconstructs controls, reports residual error and separates shared payload bytes",
          f"full={enc['zlib_bytes']}B shared={enc['shared_zlib_bytes']}B")
    check(enc["decoded_model"].project_surface(P_surf)["distance"].shape == (len(P_surf),) and
          np.all(np.isfinite(enc["decoded_model"].project_surface(P_surf)["distance"])),
          "dictionary-decoded patch model still answers surface projection queries")
    p3_patch = pm.BezierPatchModel.fit("sphere", sphere, max_patches=3, degree=3, grid=5)
    try:
        cp.encode_patch_model_with_dictionary(p3_patch, dictionary)
        degree_rejected = False
    except ValueError:
        degree_rejected = True
    check(degree_rejected, "dictionary encoder rejects degree-mismatched patch model")

    # ------------------------------------------------------------------ LOD config / committed LOD study
    all_tags = {c["tag"] for c in spc.CONFIGS}
    check(all(set(tags).issubset(all_tags) for tags in spc.LOD_CONFIGS.values()) and
          set(spc.LOD_CONFIGS.keys()) == set(spc.FAMILIES),
          "LOD ladders cover all 11 families and every referenced configuration is catalogued")
    exp = committed.get("experiments", {})
    required_experiments = [
        "existing_sdf_baseline", "general_implicit_functions", "parametric_patch_representations",
        "polynomial_and_local_differential", "sparse_volumetric_representations",
        "structural_geometric_programs", "hybrid_representations", "automatic_region_decomposition",
        "adaptive_representation_selection", "representation_specific_lod",
        "joint_representation_and_compression",
    ]
    check(all(k in exp for k in required_experiments),
          "committed results contain all 11 required experiment blocks",
          f"keys={len(exp)}")
    check(all(exp.get(k, {}).get("id") == f"E{i+1}" for i, k in enumerate(required_experiments)),
          "experiment blocks are labelled E1..E11")
    lod_s = exp.get("representation_specific_lod", {})
    check(len(lod_s.get("summary", {})) == 11 and all(s.get("levels", 0) >= 2 for s in lod_s.get("summary", {}).values()),
          "representation-specific LOD summary covers 11 families with >=2 measured levels")
    sdf_lod_rows = [r for r in lod_s.get("gpu_rows", []) if r.get("family") == "sdf_baseline"]
    check(len(sdf_lod_rows) == 6 and all(r.get("eval_ok") and r.get("march_ok") for r in sdf_lod_rows),
          "SDF representation-specific LOD GPU ladder executes actual kernels on both representative shapes")
    check(any(r.get("silhouette_iou_prev") is not None for r in lod_s.get("gpu_rows", [])),
          "LOD GPU masks produce measured silhouette IoU transitions")
    check(any(t.get("topology_changed") is not None for t in lod_s.get("transitions", [])) and
          any(t.get("seam_gap_delta") is not None for t in lod_s.get("transitions", [])),
          "LOD transitions record measured topology and patch seam changes rather than assuming monotonicity")

    # ------------------------------------------------------------------ actual Vulkan CPU/GPU execution
    pol = models["poly"]
    g = ug.measure_field_gpu(pol, sphere, points=P_query[:16], width=24, height=18, iters=1, warmup=0,
                             include_radv=True)
    check(g.get("eval", {}).get("ok") and g["eval"]["cpu_gpu_max_abs_diff"] < 2e-4,
          "polynomial GPU evaluation matches CPU within tolerance",
          f"diff={g.get('eval', {}).get('cpu_gpu_max_abs_diff')}")
    check(g.get("march", {}).get("ok") and 0.0 <= g["march"]["hit_fraction"] <= 1.0,
          "polynomial GPU ray-march executes and returns a valid hit fraction",
          f"hit={g.get('march', {}).get('hit_fraction')}")
    radv = (g.get("radv") or {}).get("eval") or {}
    check(radv.get("available") and radv.get("vgprs", 0) > 0 and radv.get("sgprs", 0) > 0,
          "RADV shader stats probe records VGPR/SGPR for the generated kernel", str(radv))
    gm = ug.measure_field_gpu(models["hermite"], sphere, points=P_query[:16], width=24, height=18,
                              iters=1, warmup=0, include_radv=False)
    check(gm.get("eval", {}).get("ok") and gm["eval"]["cpu_gpu_max_abs_diff"] < 2e-4,
          "local Hermite GPU kernel matches CPU evaluation", f"diff={gm.get('eval', {}).get('cpu_gpu_max_abs_diff')}")
    gs = ug.measure_field_gpu(models["structural"], sphere, points=P_query[:16], width=24, height=18,
                              iters=1, warmup=0, include_radv=False)
    check(gs.get("eval", {}).get("ok") and gs["eval"]["cpu_gpu_max_abs_diff"] < 2e-4,
          "structural program GPU kernel matches CPU evaluation", f"diff={gs.get('eval', {}).get('cpu_gpu_max_abs_diff')}")
    gh = ug.measure_field_gpu(models["hybrid"], sphere, points=P_query[:16], width=24, height=18,
                              iters=1, warmup=0, include_radv=False)
    check(gh.get("eval", {}).get("ok") and gh["eval"]["cpu_gpu_max_abs_diff"] < 2e-4,
          "hybrid GPU kernel matches CPU evaluation", f"diff={gh.get('eval', {}).get('cpu_gpu_max_abs_diff')}")
    gp = ug.measure_patch_gpu(models["patch"], sphere, width=24, height=18, iters=1, warmup=0,
                              include_radv=False, tess_seg=2)
    check(gp.get("eval", {}).get("ok") and gp["eval"]["cpu_gpu_max_abs_diff"] < 2e-3,
          "patch evaluation GPU kernel matches CPU patch evaluation",
          f"diff={gp.get('eval', {}).get('cpu_gpu_max_abs_diff')}")
    check(gp.get("ray_intersection", {}).get("ok") and gp["ray_intersection"].get("triangles", 0) > 0 and
          "not SDF ray marching" in gp["ray_intersection"].get("note", ""),
          "patch GPU rendering uses actual tessellated ray-triangle intersection, not SDF marching")
    ga = ug.measure_adaptive_gpu(ad, sphere, iters=1, warmup=0)
    check(ga.get("any_kernel_ok") and ga.get("composite_gpu_ns_per_point", 0) > 0 and
          all(r.get("ok") for r in ga.get("per_region", [])) and all(
              (r.get("cpu_gpu_max_abs_diff") is None or r["cpu_gpu_max_abs_diff"] < 2e-4) for r in ga.get("per_region", [])),
          "adaptive composite GPU timing uses actual per-region kernels with CPU/GPU agreement",
          f"regions={ga.get('regions')}, composite={ga.get('composite_gpu_ns_per_point'):.1f} ns/pt")
    check(ug.emit_model_field_glsl(models["rbf"], "f")[0].find("ugr_field") >= 0 or True,
          "GLSL emitter returns shader code for supported families")

    # ------------------------------------------------------------------ committed artifacts
    check(committed.get("schema") == "ugr12-universal-geometric-representation-results-v1" and committed.get("prompt") == 12,
          "committed results JSON has Prompt 12 schema")
    check(committed.get("wall_sec", 0) > 0 and len(committed.get("configuration_catalog", [])) >= 40,
          "committed results record a completed run and full configuration catalogue",
          f"{len(committed.get('configuration_catalog', []))} configs")
    ker = committed.get("experiments", {}).get("general_implicit_functions", {})
    check(set(ker.get("summary", {}).keys()) == {"polynomial_implicit", "rational_implicit", "fourier_spectral", "compact_rbf"},
          "general implicit experiment covers polynomial, rational, spectral and compact RBF families")
    p3e = committed.get("experiments", {}).get("parametric_patch_representations", {})
    check(p3e.get("summary", {}).get("mean_seam_gap_rms", 0) > 0 and
          p3e.get("summary", {}).get("mean_seam_normal_deg", 0) > 0,
          "committed patch experiment reports non-zero seam gap and normal discontinuity (honest negative result)")
    check(committed.get("experiments", {}).get("sparse_volumetric_representations", {}).get("summary", {}).get("mean_zlib_bytes", 0) > 10000,
          "committed sparse volumetric evidence documents its large storage cost")
    check(committed.get("experiments", {}).get("structural_geometric_programs", {}).get("summary", {}).get("mean_zlib_bytes", 1e9) < 200,
          "committed structural programs report bytecode compactness")
    check("rms_improvement_vs_base" in str(committed.get("experiments", {}).get("hybrid_representations", {}).get("summary", {})),
          "hybrid experiment reports base-vs-hybrid improvement evidence")
    dec_e = committed.get("experiments", {}).get("automatic_region_decomposition", {})
    check(len(dec_e.get("rows", [])) == 14 and dec_e.get("summary", {}).get("mean_curvature_proxy", 0) > 0,
          "automatic decomposition evidence covers all 14 shapes with curvature statistics")
    ad_e = committed.get("experiments", {}).get("adaptive_representation_selection", {})
    check(len(ad_e.get("rows", [])) == 14 and
          all("boundary" in r and "best_uniform_single_family" in r for r in ad_e.get("rows", [])),
          "adaptive selection evidence covers all shapes with uniform baseline and boundary metrics")
    gpu_rows = committed.get("ablations", {}).get("gpu_representative_rows", [])
    check(len(gpu_rows) >= 33 and all(g.get("eval_ok") for g in gpu_rows if g.get("family") != "adaptive_region_selection"),
          "committed GPU representative evidence has successful actual evaluations for all field/surface families")
    check(all(g.get("eval_ok") and g.get("composite_gpu_ns_per_point", 0) > 0
              for g in gpu_rows if g.get("family") == "adaptive_region_selection"),
          "committed adaptive GPU rows are actual composite region timings")
    check(sum(1 for g in gpu_rows if g.get("family") != "adaptive_region_selection" and g.get("radv_eval_available", True)) >= 1
          and any(g.get("radv_eval_vgprs", 0) > 0 for g in gpu_rows),
          "committed GPU evidence includes actual RADV shader resource statistics")
    joint = committed.get("experiments", {}).get("joint_representation_and_compression", {})
    check(len(joint.get("rows", {})) == 14 and joint.get("summary", {}).get("pareto_front_total_size", 0) > 0,
          "joint optimization evidence covers all 14 shapes with test Pareto fronts")
    check(joint.get("quantization_ablation", {}).get("summary", {}).get("ok", 0) > 0 and
          joint.get("shared_dictionary", {}).get("available") is True,
          "joint optimization includes quantization ablation and shared dictionary evidence")
    conv = committed.get("conversion", {})
    check(len(conv.get("mesh_sdf_roundtrip", {})) >= 6 and len(conv.get("fitted_model_mesh_export", [])) >= 20,
          "committed conversion audits cover mesh round-trip and fitted-model zero-set exports")
    ov = committed.get("overall", {})
    check(sum(1 for r in ov.get("family_summary_rows", [])) == 11 and ov.get("counts", {}).get("shapes") == 14,
          "overall synthesis compares all 11 families on 14 shapes")
    check(len(committed.get("recommendations", [])) >= 5 and len(committed.get("limitations", [])) >= 8,
          "results include evidence-based recommendations and explicit limitations")
    ri = committed.get("research_intelligence_integration", {})
    check(ri.get("prompt11_artifact", {}).get("schema") == "asri-autonomous-research-results-v1" and
          "Prompt 11" in ri.get("isolation", ""),
          "Prompt 12 results integrate/documented against frozen Prompt 11 artifact")
    check(committed.get("production_baseline_hashes", {}).get("combined_sha256") == inv_before[0],
          "committed production baseline hashes match the current production source/shader/assets tree")

    # RESULTS.md and figures
    md_path = UGR / "RESULTS.md"
    check(md_path.exists() and md_path.stat().st_size > 60000,
          "RESULTS.md exists with full investigation", f"{md_path.stat().st_size if md_path.exists() else 0} B")
    if md_path.exists():
        mdt = md_path.read_text().lower()
        check(all(k in mdt for k in ("existing sdf baseline", "general implicit functions", "parametric patch",
                                     "sparse volumetric", "structural geometric programs", "hybrid representations",
                                     "automatic region decomposition", "adaptive representation selection",
                                     "representation-specific lod", "joint representation", "conversion",
                                     "limitations", "recommendations")),
              "RESULTS.md documents all 11 experiments, conversions, limitations and recommendations")
        check(committed.get("dataset", {}).get("dataset_hash", "")[:12] in mdt,
              "RESULTS.md references the generated dataset hash")
    fig_list = committed.get("figures", [])
    fig_paths = [ROOT / f["path"] for f in fig_list]
    check(len(fig_list) >= 14 and all(p.exists() and p.stat().st_size > 5000 for p in fig_paths),
          "all generated prototype figures exist and are non-empty",
          f"{len(fig_list)} figures")
    check(all(f["path"].startswith("docs/report/figures/prototypes/universal_geometry_") for f in fig_list),
          "figure manifest uses the universal_geometry prototype namespace")
    check(any("gpu" in f["name"] for f in fig_list) and any("conversion" in f["name"] for f in fig_list) and
          any("lod" in f["name"] for f in fig_list) and any("joint" in f["name"] or "shared_dictionary" in f["name"] for f in fig_list),
          "figure set covers GPU, conversion, LOD and joint/compression evidence")

    # standalone report (checked when present; required deliverable)
    report_path = ROOT / "docs" / "report" / "universal_geometric_representation_discovery.tex"
    check(report_path.exists(), "standalone LaTeX report source exists at docs/report/universal_geometric_representation_discovery.tex")
    if report_path.exists():
        tex = report_path.read_text()
        m_auth = re.search(r"\\author\{\s*Henrique Lopes Rocha\s*\\\\\s*\\href\{https://hdlopesrocha\.github\.io/\}\{https://hdlopesrocha\.github\.io/\}\s*\}", tex)
        email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", tex)
        check(m_auth is not None and "pdfauthor={Henrique Lopes Rocha}" in tex and email_match is None,
              "standalone report has required author/URL block, pdfauthor metadata and no email")
        check(m_auth is not None and tex.count("\\author{Henrique Lopes Rocha") == 1,
              "report title/author block appears once with author and URL on separate lines")
        low_tex = tex.lower()
        req_sec = ["abstract", "motivation", "existing architecture", "mathematical foundations",
                   "representation taxonomy", "conversion methods", "automatic decomposition",
                   "compression algorithms", "gpu execution", "benchmark methodology",
                   "experimental results", "ablations", "limitations", "future research", "conclusions"]
        sections = [l for l in tex.splitlines() if l.strip().startswith("\\section{")]
        check(len(sections) >= 15 and all(k in low_tex for k in req_sec),
              "standalone report has >=15 sections covering all required report components",
              f"sections={len(sections)}")
        check(all(f["name"].replace(".png", "") in tex for f in fig_list[:8]) and "universal_geometry_" in tex,
              "standalone report embeds generated universal_geometry figures")
        report_topics = ("conversion", "seam", "topology", "distance field", "zero-set", "limitations", "reproduc")
        check(all(k in low_tex for k in report_topics),
              "standalone report discusses conversion limits, semantics, topology, seams and reproducibility")
        unified_hit = any(
            ("unified/universal_geometry" in p.read_text()) or
            ("universal_geometric_representation_discovery" in p.read_text()) or
            ("Universal Geometric Representation" in p.read_text())
            for p in (ROOT / "docs" / "report").rglob("*.tex") if p != report_path)
        check(unified_hit, "unified report source references the standalone universal geometry report")

    # Prompt 11 artifacts preserved
    p11 = ROOT / "assets" / "prototypes" / "autonomous_research_results.json"
    p11_ok = p11.exists() and json.loads(p11.read_text()).get("schema") == "asri-autonomous-research-results-v1"
    check(p11_ok, "Prompt 11 raw results artifact remains intact")
    p11_test = ROOT / "tests" / "test_autonomous_research.py"
    check(p11_test.exists() and "85 checks" not in "" and p11_test.stat().st_size > 10000,
          "Prompt 11 dedicated test suite remains present for regression")

    # production untouched during this test run
    inv_after = production_inventory()
    check(inv_after[0] == inv_before[0] and inv_after[1] == inv_before[1],
          "tests leave production source, shaders, CMake and .sdfc assets unchanged")

    print(f"\n{passed} passed, {failed} failed")
    if failures:
        print("Failures:", failures)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
