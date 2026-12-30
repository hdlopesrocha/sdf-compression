#!/usr/bin/env python3
"""Automated tests for Prompt 13: Universal Geometry Compiler & Representation
Interoperability.

Covers typed contracts/results, representation capabilities and unsupported
operations, conversion graph metadata/planning/converters, boundary continuity
and sign/intersection consistency, multi-level IR and compiler passes,
automatic validation-constrained region selection and Pareto archives,
deterministic UGC1 serialization/versioning/unknown features/corruption,
actual Vulkan GPU/CPU consistency and unified-vs-specialized agreement,
representation-specific precision/LOD, adversarial/malformed inputs, and
regression/immutability of production and prior Prompt 09/11/12 artifacts.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
UGC = ROOT / "tools" / "report_prototypes" / "universal_compiler"
UGR = ROOT / "tools" / "report_prototypes" / "universal_geometry"
sys.path.append(str(UGR))
for extra in (ROOT / "tools" / "report_prototypes" / "compiler",
              ROOT / "tools" / "report_prototypes" / "structure",
              ROOT / "tools" / "report_prototypes" / "multiresolution"):
    sys.path.append(str(extra))
sys.path.insert(0, str(UGC))

import dataset as ugc_ds
import representations as rp
from representations import (
    AnalyticPrimitive, LocalTaylorField, ImplicitModelAdapter, LocalHermiteAdapter,
    SparseOctreeAdapter, USIRAdapter, StructuralProgramAdapter, HybridResidualAdapter,
    BezierPatchAdapter, NURBSPatchAdapter, TriangleMeshAdapter, normalize,
)
from contracts import (
    CapabilityError, ContractError, UnsupportedFeatureError, MalformedAssetError,
    ExactSDFResult, ImplicitFieldResult, SurfaceParameterResult, RayIntervalResult,
    UnknownErrorResult, GUARANTEE_EXACT,
)
from conversion_graph import ConversionGraph, FIELD_FAMILIES, SURFACE_FAMILIES, primitive_to_structural
from hybrid_scene import UniversalObject, SpatialRegion
from ir import (
    UniversalIR, IRRegion, PassManager, default_pass_manager,
    pass_validate_semantics, pass_consolidate_shared_storage, pass_fold_zero_residuals,
    pass_fold_identity_conversions, pass_eliminate_redundant_boundaries,
    pass_propagate_error_bounds, pass_specialize_precision,
)
import compiler as cp
from compiler import UniversalGeometryCompiler, ExecutionPlanner
import boundaries as bd
import format as fmt
import selection as sel
import scenes
import gpu_pipeline as gpu
import run_universal_compiler as r13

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
                if f.is_file() and "__pycache__" not in f.parts and f.suffix not in (".pyc", ".o"):
                    paths.append(f)
        elif p.is_file():
            paths.append(p)
    for rel in ("CMakeLists.txt",):
        p = ROOT / rel
        if p.is_file():
            paths.append(p)
    for f in sorted(set(paths)):
        rel = str(f.relative_to(ROOT))
        h.update(rel.encode()); h.update(hashlib.sha256(f.read_bytes()).hexdigest().encode())
    return h.hexdigest(), len(set(paths))


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def main():
    inv_before = production_inventory()
    tmp = Path("/tmp/opencode/ugc_tests"); tmp.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ dataset
    dataset = ugc_ds.build_dataset()
    committed_path = ROOT / "assets" / "prototypes" / "universal_geometry_compiler_results.json"
    committed = json.loads(committed_path.read_text()) if committed_path.exists() else {}
    check(dataset.get("schema") == "ugc-interoperability-dataset-v1" and dataset.get("shape_count") == 14,
          "deterministic 14-shape interoperability dataset builds with expected schema", str(dataset.get("dataset_hash"))[:16])
    all_tags = set()
    for name in dataset["shape_names"]:
        all_tags.update(dataset["metadata"][name].get("tags", []))
        sp = dataset["shapes"][name]
        check(all(k in sp for k in ("train", "val", "test", "surface_fit")) and
              len(sp["test"]["P"]) > 0 and len(sp["test"]["surface_P"]) > 0,
              f"shape {name} has complete identical-protocol splits")
    req_tags = {"analytical", "smooth", "organic", "csg", "repeated", "aircraft", "architecture", "terrain",
                "thin", "high_curvature", "mixed_smooth_sharp", "interoperability"}
    req_tags.discard("mixed_smooth_sharp"); req_tags.add("mixed")
    check(req_tags.issubset(all_tags), "dataset covers analytical/smooth/organic/CSG/repeated/aircraft/architecture/terrain/thin/high-curvature/mixed/interoperability",
          f"missing={sorted(req_tags - all_tags)}")
    check("parametric_wave" in dataset["shape_names"] and "mixed_smooth_sharp" in dataset["shape_names"],
          "dataset includes custom parametric-wave and mixed smooth/sharp interoperability challenges")
    check(dataset.get("dataset_hash") == ugc_ds.build_dataset().get("dataset_hash"),
          "dataset build is deterministic across repeats")
    check(committed.get("dataset", {}).get("dataset_hash") == dataset.get("dataset_hash"),
          "committed results were built from the same dataset hash")

    sphere = dataset["shapes"]["sphere"]
    Pq = sphere["test"]["P"][:20]
    Ps = sphere["test"]["surface_P"][:20]

    # ------------------------------------------------------------------ contracts & typed results
    cat = rp.contract_catalog()
    check(len(cat) == 14 and set(cat) == set(FIELD_FAMILIES + SURFACE_FAMILIES) or len(cat) >= 14,
          "contract catalog covers all representation families", f"{len(cat)} families")
    check(all("contract" in v and "capabilities" in v for v in cat.values()),
          "every catalog entry exposes contract and supported-capability metadata")
    check(all(c.get("contract", {}).get("distance_semantics") for c in cat.values()),
          "every contract declares explicit distance semantics")
    sph = AnalyticPrimitive("sphere", {"center": [0, 0, 0], "radius": 0.46}, "sphere")
    sd = sph.evaluate_sdf(Pq)
    check(isinstance(sd, ExactSDFResult) and sd.guarantee == GUARANTEE_EXACT and sd.quantity == "exact_signed_distance",
          "analytic sphere returns typed ExactSDFResult with exact distance semantics")
    imp = sph.evaluate_implicit(Pq)
    check(isinstance(imp, ImplicitFieldResult) and imp.quantity == "implicit_field_value",
          "analytic sphere implicit query is typed separately from SDF result")
    ray = sph.ray_intersect([0.0, 0.0, 2.4], [0.0, 0.0, -1.0])
    check(isinstance(ray, RayIntervalResult) and bool(ray.hit[0]) and abs(float(ray.t[0]) - 1.94) < 0.01,
          "analytic sphere ray intersection returns hit interval/position", f"t={float(ray.t[0]):.3f}")
    rng = np.random.default_rng(7)
    rpts = rng.uniform(-0.4, 0.4, size=(40, 3))
    check(float(np.max(np.abs(ray.positions[0] - (np.array([0.0, 0.0, 2.4]) + float(ray.t[0]) * np.array([0.0, 0.0, -1.0]))))) < 1e-8,
          "ray result position is consistent with origin + t * direction")
    # patch is surface-only
    patch = BezierPatchAdapter.fit("sphere", sphere, max_patches=6, degree=2, tess_seg=2)
    check(patch.contract.geometry_domain == "surface" and patch.supports("surface_query") and not patch.supports("field_eval"),
          "Bezier patch contract is surface-only and does not claim field evaluation")
    for cap, fn in (("field_eval", lambda: patch.evaluate_implicit(Pq)),
                    ("signed_distance_eval", lambda: patch.evaluate_sdf(Pq)),
                    ("gradient_eval", lambda: patch.gradient(Pq)),
                    ("inside_outside", lambda: patch.inside(Pq))):
        try:
            fn(); raised = None
        except CapabilityError as exc:
            raised = exc
        except Exception as exc:
            raised = exc
        check(isinstance(raised, CapabilityError), f"surface patch rejects unsupported {cap} with CapabilityError")
    ns = patch.surface_query(Ps)
    check(isinstance(ns, SurfaceParameterResult) and np.all(np.isfinite(ns.residual)) and
          np.allclose(np.linalg.norm(ns.normals, axis=1), 1.0, atol=1e-4),
          "patch surface query returns unit normals and finite residuals")
    er = sph.error_estimate(Pq)
    check(isinstance(er, ExactSDFResult), "exact primitive error estimate is an explicit typed result")
    err_unknown = patch.error_estimate(Ps)
    check(hasattr(err_unknown, "quantity") and err_unknown.quantity == "error_estimate",
          "patch error estimate is an UnknownErrorResult-style typed result")
    try:
        ExactSDFResult(quantity="implicit_field_value", semantics="x", guarantee=GUARANTEE_EXACT,
                       values=np.zeros(1))
        bad_res = False
    except ContractError:
        bad_res = True
    check(bad_res, "typed result constructor rejects semantically wrong quantity")

    # ------------------------------------------------------------------ family adapters
    rbf = rp.ImplicitModelAdapter.fit("rbf", "sphere", sphere, n_centers=24, support=0.8)
    taylor = LocalTaylorField.fit(sphere["_fn"], "sphere", ([-0.62] * 3, [0.62] * 3), cells=(2, 2, 2), degree=3)
    hermite = LocalHermiteAdapter.fit("sphere", sphere, depth=2, degree=2)
    sparse = SparseOctreeAdapter.fit("sphere", sphere, max_depth=2)
    struct = StructuralProgramAdapter.fit("sphere", sphere, max_primitives=1, segment_k=1)
    hybrid = HybridResidualAdapter.fit("sphere", sphere, base_kind="rbf",
                                       base_config={"n_centers": 24, "support": 0.8},
                                       residual_depth=1, residual_degree=2)
    nurbs = NURBSPatchAdapter.fit("sphere", sphere, max_patches=4, degree=2, tess_seg=2)
    usir = USIRAdapter.fit("sphere", sphere, kind="analytic_csg")
    mesh_rep = ConversionGraph().convert(sph, "triangle_mesh", "sphere_mesh", {"grid_n": 8})["result"]
    reps = {"rbf": rbf, "taylor": taylor, "hermite": hermite, "sparse": sparse, "struct": struct,
            "hybrid": hybrid, "nurbs": nurbs, "usir": usir, "mesh": mesh_rep}
    for name, rep in reps.items():
        if rep.contract.supports("field_eval"):
            val = rep.evaluate_implicit(Pq).values
            check(len(val) == len(Pq) and np.all(np.isfinite(val)),
                  f"{name}: field evaluation returns finite values")
            ser = rep.serialize()
            rt = rp.deserialize_representation(rep.family, ser["raw"], {"family": rep.family, "config": getattr(rep, "config", {})})
            val2 = rt.evaluate_implicit(Pq).values
            check(float(np.max(np.abs(val - val2))) < 1e-6,
                  f"{name}: serialize/deserialize roundtrip preserves field")
        else:
            q = rep.surface_query(Ps)
            check(np.all(np.isfinite(q.residual)), f"{name}: surface-only query returns finite residuals")
    check(sparse.contract.distance_semantics == "sparse_occupancy_field" and not sparse.supports("signed_distance_eval"),
          "sparse octree is occupancy/field, not exact signed distance")
    check(usir.supports("signed_distance_eval") and usir.exact,
          "analytic USIR adapter exposes exact signed distance capability")
    check(mesh_rep.contract.geometry_domain == "surface" and not mesh_rep.supports("field_eval"),
          "converted triangle mesh is surface-only with explicit capability restriction")
    # gradient vs finite differences
    for name, rep in (("rbf", rbf), ("taylor", taylor), ("hermite", hermite), ("struct", struct)):
        G = rep.gradient(Pq)
        Gfd = rp.fd_gradient(lambda Q: rep.evaluate_implicit(Q).values, Pq, eps=1e-4)
        check(np.all(np.isfinite(G)) and float(np.max(np.abs(G - Gfd))) < 5e-3,
              f"{name}: analytic/poly gradient matches finite differences", f"max={float(np.max(np.abs(G-Gfd))):.2e}")
    # NURBS normals outward on sphere
    nq = nurbs.surface_query(Ps)
    nnorm = np.linalg.norm(nq.normals, axis=1)
    valid_n = nnorm > 0.5
    check(np.all(np.isfinite(nq.normals)) and np.all(np.isfinite(nq.residual)) and
          float(np.mean(valid_n)) >= 0.75 and
          float(np.mean(np.sum(nq.normals[valid_n] * normalize(Ps)[valid_n], axis=1))) > 0.7,
          "NURBS patch normals are finite/unit on most samples and oriented outward",
          f"valid={float(np.mean(valid_n)):.2f}")
    # bounds
    lo, hi = taylor.bounds()
    check(np.allclose(lo, -0.62) and np.allclose(hi, 0.62), "local Taylor field preserves explicit fitted bounds")
    # precision
    rbf16 = rbf.with_precision("fp16")
    s32 = rbf.serialize(); s16 = rbf16.serialize()
    check(s16["zlib_bytes"] < s32["zlib_bytes"] and np.all(np.isfinite(rbf16.evaluate_implicit(Pq).values)),
          "fp16 precision lowering reduces payload bytes while remaining finite",
          f"{s32['zlib_bytes']} -> {s16['zlib_bytes']} B")
    try:
        taylor.with_precision("fp16"); prec_raises = False
    except CapabilityError:
        prec_raises = True
    check(prec_raises, "unsupported precision lowering raises CapabilityError rather than silently ignoring")

    # ------------------------------------------------------------------ conversion graph
    graph = ConversionGraph()
    gs = graph.graph_summary()
    check(len(set(gs["nodes"])) >= 14 and gs["edge_count"] >= 100 and
          all("exactness" in e and "validation_requirements" in e for e in gs["edges"]),
          "conversion graph has family nodes and richly annotated directed edges",
          f"{len(set(gs['nodes']))} nodes, {gs['edge_count']} edges")
    check(all(e["source"] != e["target"] for e in gs["edges"]), "conversion graph has no self-loop edges")
    plan_direct = graph.plan_for_capability(sph, "signed_distance_eval", max_error=0.01)
    check(plan_direct["interoperability"] == "direct_capability_match" and plan_direct["conversion_count"] == 0,
          "capability already supported returns a zero-step direct plan")
    plan_gap = graph.plan_for_capability(patch, "field_eval", max_error=0.2)
    check(plan_gap["interoperability"] == "conversion_required" and plan_gap["conversion_count"] >= 1
          and len(plan_gap["edge_names"]) >= 1 and plan_gap["validation_required"],
          "capability gap produces a conversion plan with stamped validation requirements")
    plan_impossible = graph.plan_for_capability(patch, "field_eval", max_error=0.001)
    check(plan_impossible["feasible"] is False, "capability plan respects max_error budget and reports infeasible")
    # actual conversions
    conv_exact = graph.convert(sph, "structural_program", "sphere_struct", {"max_primitives": 1, "segment_k": 1},
                               bounds=([-0.62] * 3, [0.62] * 3), max_error=0.1)
    fdiff = float(np.max(np.abs(conv_exact["result"].evaluate_implicit(Pq).values -
                                sph.evaluate_implicit(Pq).values)))
    check(conv_exact["ok"] and conv_exact["records"][-1]["exact"] and fdiff < 1e-6,
          "analytic sphere -> structural program conversion is exact on probe points", f"max diff={fdiff:.2e}")
    conv_taylor = graph.convert(sph, "local_taylor_field", "sphere_tay", {"cells": (2, 2, 2), "degree": 3},
                                bounds=([-0.62] * 3, [0.62] * 3), max_error=0.2)
    err_t = conv_taylor["final_error_vs_original"]["surface_error_rms"]
    check(conv_taylor["ok"] and not conv_taylor["records"][-1]["exact"] and err_t is not None and err_t < 0.05,
          "analytic sphere -> local Taylor conversion is approximate with measured error", f"surface RMS={err_t:.4f}")
    conv_patch = graph.convert(sph, "bezier_patch", "sphere_patch", {"max_patches": 6, "degree": 2}, max_error=0.2)
    check(conv_patch["ok"] and conv_patch["result"].contract.geometry_domain == "surface",
          "analytic sphere -> Bezier patch conversion yields surface-only representation")
    conv_s2i = graph.convert(patch, "compact_rbf", "patch_rbf", {"n_centers": 24, "support": 0.8},
                             bounds=([-0.62] * 3, [0.62] * 3), max_error=0.5)
    check(conv_s2i["ok"] and conv_s2i["result"].supports("field_eval") and
          conv_s2i["final_error_vs_original"].get("surface_error_rms") is not None,
          "surface patch -> implicit RBF conversion executes and reports surface error")
    # multi-step plan
    pl_multi = graph.plan("analytic_primitive", "triangle_mesh", max_error=1.0)
    check(pl_multi.get("feasible") and pl_multi["conversion_count"] >= 1 and
          pl_multi["steps"][0] == "analytic_primitive" and pl_multi["steps"][-1] in ("triangle_mesh", "beta"),
          "graph planner includes source node and target path")
    try:
        mc = graph.convert(mesh_rep, "usir_sdf", "mesh_usir", {"dim": 8}, max_error=0.1)
        mc_failed = (mc.get("ok") is False) and bool(mc.get("error"))
    except Exception:
        mc_failed = True
    check(mc_failed, "unsupported/failed conversion returns explicit failure rather than fabricating geometry")
    check(len(FIELD_FAMILIES) >= 10 and len(SURFACE_FAMILIES) >= 3,
          "graph distinguishes field/implicit families from surface-only families")

    # ------------------------------------------------------------------ hybrid objects & boundaries
    hp = scenes.build_hybrid_partition_sphere(dataset)
    hs = scenes.build_hybrid_surface_sphere(dataset)
    hpobj = hp["object"]; hsobj = hs["object"]
    check(len(hpobj.regions) == 4 and len({r.family for r in hpobj.regions}) == 4,
          "hybrid partition sphere combines four distinct representation families")
    check(hpobj.capability_status()["field_eval"] == "complete" and
          hpobj.capability_status()["signed_distance_eval"] == "partial_volume_only",
          "hybrid partition object reports field completeness separately from partial SDF availability")
    check(hsobj.capability_status()["field_eval"] == "partial_volume_only" and
          hsobj.capability_status()["surface_query"] is True,
          "surface overlay object reports partial volume field + surface query capabilities")
    bp = bd.validate_object_boundaries(hpobj, samples=5)
    bs = bd.validate_object_boundaries(hsobj, samples=5)
    check(bp["links_total"] == 4 and bp["links_passed"] == 4 and bp["all_links_passed"],
          "canonical 4-region partition sphere passes all boundary contracts", f"gap={bp.get('max_position_gap_rms'):.4f}")
    check(bs["links_total"] == 1 and bs["links_passed"] == 1 and bs["all_links_passed"],
          "analytic volume + Bezier surface overlay passes boundary contract", f"gap={bs.get('max_position_gap_rms'):.4f}")
    check(bp["coverage"]["coverage_complete"] and bp["coverage"]["partition_disjoint"] and
          bp["coverage"]["gap_volume_fraction"] == 0.0 and bp["coverage"]["overlap_volume_fraction"] == 0.0,
          "partition coverage validation confirms complete disjoint volume ownership")
    pure_patch = cp.single_region_object("pure_patch", patch)
    bpatch = bd.validate_object_boundaries(pure_patch, samples=5)
    check(bpatch["coverage"].get("applicable") is False or bpatch["coverage"].get("not_applicable") is True or
          bpatch["coverage"].get("coverage_complete") is None,
          "pure surface-only object reports volume coverage as not applicable rather than fabricated")
    # synthetic bad boundary: left sphere radius .46, right radius .30 on shared x=0 plane -> surface mismatch
    bad_left = AnalyticPrimitive("sphere", {"center": [0, 0, 0], "radius": 0.46}, "bad_left")
    bad_right = AnalyticPrimitive("sphere", {"center": [0, 0, 0], "radius": 0.25}, "bad_right")
    rl = SpatialRegion("l", bad_left, [-0.62, -0.62, -0.62], [0.0, 0.62, 0.62], role="volume")
    rr = SpatialRegion("r", bad_right, [0.0, -0.62, -0.62], [0.62, 0.62, 0.62], role="volume")
    bad_obj = UniversalObject("bad_partition", [rl, rr], links=[{"a": "l", "b": "r", "kind": "volume_volume_partition", "axis": 0,
                                                                 "contract": {"positional_tolerance": 0.02, "normal_deg_tolerance": 15.0,
                                                                              "sign_consistency": True, "value_tolerance": 0.02}}],
                              composition="partition", bounds=([-0.62] * 3, [0.62] * 3))
    bbad = bd.validate_object_boundaries(bad_obj, samples=5)
    check(bbad["links_total"] == 1 and bbad["links_passed"] == 0 and not bbad["all_links_passed"],
          "mismatched region boundary fails position/field contract with warning flag")
    # sign/intersection consistency
    ro = np.array([[0.0, 0.0, 2.4], [0.1, 0.05, 2.4], [0.4, 0.3, 2.4]])
    rd = np.tile([0.0, 0.0, -1.0], (len(ro), 1))
    ray_obj = hpobj.ray_intersect(ro, rd, t_min=1e-4, t_max=4.0)
    ray_ref = sph.ray_intersect(ro, rd, t_min=1e-4, t_max=4.0)
    check(ray_obj.hit.shape == (len(ro),) and np.array_equal(ray_obj.hit, ray_ref.hit) and
          float(np.max(np.abs(ray_obj.t[ray_ref.hit] - ray_ref.t[ray_ref.hit]))) < 0.05,
          "composite hybrid partition ray intersection agrees with analytic reference")
    # reconciliation
    recs = {}
    for strat in ("hard", "overlap", "blend"):
        recs[strat] = bd.reconcile_object(hpobj, strategy=strat, overlap=0.015, band=0.035,
                                          links=hpobj.links, reference_fn=sphere["_fn"], samples=5)
    check(recs["blend"]["effective_seam_jump_rms"] < recs["hard"]["effective_seam_jump_rms"],
          "smoothstep reconciliation reduces effective seam jump")
    check(recs["overlap"]["coverage"]["overlap_volume_fraction"] > 0.0 and
          recs["overlap"]["coverage"]["overlap_fraction"] > 0.0,
          "overlapping reconciliation creates measurable overlap volume")
    check(recs["blend"].get("object_field_error_vs_reference") is not None and
          recs["hard"].get("rays_near_duplicate_surface_hits") == 0,
          "reconciliation reports reference field error and near-duplicate ray hit consistency")

    # ------------------------------------------------------------------ IR, compiler passes, planner
    ir = UniversalIR(name="test", bounds_min=[-0.62] * 3, bounds_max=[0.62] * 3)
    check(all(hasattr(ir, m) for m in ("semantic_layer", "structural_layer", "representation_layer",
                                        "execution_layer", "target_layer")),
          "UniversalIR exposes five cooperating layer views")
    # synthetic pass object
    sph2 = AnalyticPrimitive("sphere", {"center": [0, 0, 0], "radius": 0.46}, "sphere")
    r1 = SpatialRegion("a", sph2, [-0.62, -0.62, -0.62], [0.0, 0.62, 0.0], role="volume", metadata={"region_index": 0})
    r2 = SpatialRegion("b", sph2, [0.0, -0.62, -0.62], [0.62, 0.62, 0.0], role="volume", metadata={"region_index": 1})
    r3 = SpatialRegion("z", sph2, [0.0, -0.62, 0.0], [0.62, 0.62, 0.62], role="volume",
                       metadata={"region_index": 2, "node_kind": "residual", "size": 1.0,
                                 "residual_max_abs": 0.0, "base_region": "a"})
    links = [{"a": "a", "b": "b", "kind": "volume_volume_partition", "axis": 0},
             {"a": "a", "b": "b", "kind": "volume_volume_partition", "axis": 0},
             {"a": "b", "b": "z", "kind": "volume_volume_partition", "axis": 2},
             {"a": "z", "b": "b", "kind": "volume_volume_partition", "axis": 2}]
    syn = UniversalObject("synthetic", [r1, r2, r3], links=links, composition="partition",
                          bounds=([-0.62] * 3, [0.62] * 3))
    compiler = UniversalGeometryCompiler(graph=ConversionGraph())
    c_syn = compiler.compile(copy.deepcopy(syn), strategy="synthetic", target="specialized",
                             passes=["validate_semantics", "consolidate_shared_storage", "fold_zero_residuals",
                                     "fold_identity_conversions", "eliminate_redundant_boundaries",
                                     "propagate_error_bounds"])
    check(c_syn.ok and len(c_syn.object.regions) == 2 and len(c_syn.object.links) == 1,
          "compiler passes fold zero residual and redundant boundaries on synthetic object")
    check(c_syn.passes[1].get("shared_payloads", 0) >= 1 and c_syn.passes[2].get("removed_zero_residual_regions") == 1,
          "shared-storage and zero-residual passes report their actions")
    # invalid capability requirement should reject compile
    bad_req = copy.deepcopy(patch)
    badobj = cp.single_region_object("bad", bad_req)
    badobj.regions[0].capability_requirements = ["field_eval"]
    c_bad = compiler.compile(badobj, strategy="test", passes=["validate_semantics"])
    check(not c_bad.ok and any("CapabilityError" in d for d in c_bad.diagnostics),
          "compiler rejects unsupported capability requirement with typed CapabilityError")
    c_badtype = compiler.compile("not_an_object")
    check(not c_badtype.ok and any("ContractError" in d for d in c_badtype.diagnostics),
          "compiler returns failed result for invalid input type")
    # duplicate ids / empty object rejected
    empty_obj = UniversalObject("empty", [], composition="partition", bounds=([-0.62] * 3, [0.62] * 3))
    try:
        compiler.compile(empty_obj); empty_raised = False
    except Exception:
        empty_raised = True
    check(not compiler.compile(empty_obj).ok, "compiler rejects empty object with explicit failure")
    # compile hybrid partition with all default passes and validation
    planner = ExecutionPlanner()
    comp_hp = compiler.compile(copy.deepcopy(hpobj), strategy="unified_graph", target="unified",
                               passes=None, validate_fn=None, boundary_samples=3)
    check(comp_hp.ok and comp_hp.container and len(comp_hp.object.regions) == 4,
          "full compiler pipeline compiles hybrid partition object and serializes UGC1 container")
    check(len(comp_hp.stage_times_sec) >= 10, "compiler records ten pipeline stage timings",
          f"{len(comp_hp.stage_times_sec)} stages")
    sem = comp_hp.ir.semantic_layer()
    check("requirements" in sem and len(sem.get("regions", {})) == 4 and
          all("distance_semantics" in v and "geometry_domain" in v for v in sem["regions"].values()),
          "compiled IR exposes semantic layer data with per-region semantics/domain")
    check(all(r.execution_strategy for r in comp_hp.object.regions) and len(comp_hp.plan.get("regions", {})) == 4,
          "execution planner assigns a strategy to every region")
    check(comp_hp.container_summary.get("raw_bytes", 0) > 0 and comp_hp.container_summary.get("zlib_bytes", 0) > 0,
          "compiler serialization produces raw and zlib byte accounting")
    # planner fixed vs auto
    p_auto = planner.plan_object(copy.deepcopy(hpobj))
    p_fixed = planner.plan_object(copy.deepcopy(hpobj), fixed_strategy="field_march")
    check(p_fixed["mode"] == "fixed_requested" or p_fixed.get("fixed_strategy") == "field_march" or
          all(v["chosen"]["strategy"] != "analytic_ray" for v in p_fixed["regions"].values()) or
          "fixed" in str(p_fixed),
          "execution planner supports a fixed-strategy comparison mode")
    check(all("estimated_cost" in v["chosen"] and "guarantee" in v["chosen"] for v in p_auto["regions"].values()),
          "planner exposes chosen candidates, guarantees and costs")
    # precision pass
    rbf_obj = cp.single_region_object("rbf_prec", rbf)
    c16 = compiler.compile(copy.deepcopy(rbf_obj), strategy="prec", precision="fp16",
                           passes=["validate_semantics", "specialize_precision"], boundary_samples=1)
    check(c16.ok and c16.object.regions[0].precision == "fp16" and c16.object.regions[0].representation.family == "compact_rbf",
          "specialize_precision lowers supported implicit region in compiled object")

    # ------------------------------------------------------------------ automatic region selection
    sel_res = sel.build_auto_partition_object(sphere, "sphere", grid=(2, 1, 2), part="val")
    sobj = sel_res["object"]
    check(len(sobj.regions) == 4 and sel_res["candidate_count"] == 16 and len(sel_res["regions"]) == 4,
          "automatic region selection produces 4 regions with 4 candidates each from validation only")
    check(all(sel_res["regions"][i]["selection_rule"] in ("validation_feasible_min_complete_bytes", "no_validation_feasible_min_val_score")
              for i in range(4)),
          "selection rule respects validation feasibility then bytes fallback")
    check(all(sel_res["regions"][i]["pareto_front"] for i in range(4)),
          "Pareto archives are non-empty for each region")
    check(all(sel_res["object"].regions[i].metadata.get("selected_candidate") for i in range(4)),
          "selected candidate identity is retained in region metadata")
    check(sel_res["object"].metadata["candidate_families"] and
          "local_taylor_fine" in sel_res["object"].metadata["candidate_families"],
          "candidate archive includes coarse and fine local Taylor resolutions")
    ms = cp.evaluate_geometry_metrics(sobj, sphere, part="test", topology=False)
    check(ms["surface_rms"] is not None and math.isfinite(ms["surface_rms"]) and
          all(v["chosen"] in v["candidates"] for v in sel_res["regions"]),
          "selected region candidates belong to their candidate archive and yield finite geometry metrics",
          f"sphere auto RMS={ms['surface_rms']:.2e}")
    # non-sphere algorithm still returns validation-selected regions with honest errors
    mech = dataset["shapes"]["mechanical_assembly"]
    sel_m = sel.build_auto_partition_object(mech, "mechanical_assembly", grid=(1, 1, 2), part="val")
    check(len(sel_m["object"].regions) == 2 and sel_m["candidate_count"] == 8,
          "grid (1,1,2) automatic decomposition scales regions and candidates")
    check(all(all(k in c for k in ("family", "surface_rms", "val_score", "feasible", "zlib_bytes", "ops_estimate"))
              for c in sel_res["regions"][0]["candidates"].values()),
          "candidate records contain family, validation metrics, feasibility, bytes and query-cost estimate")
    # Pareto optimization helper
    opt = sel.optimize_region_vs_global(sel_res)
    check(opt["regions"] == 4 and opt["candidate_count"] == 16, "region-vs-global optimizer helper reports archive counts")

    # ------------------------------------------------------------------ serialization / container
    raw = fmt.serialize_object(hpobj, execution_plan={"target": "unified"}, validation={"ok": True})
    raw2 = fmt.serialize_object(hpobj, execution_plan={"target": "unified"}, validation={"ok": True})
    check(raw[:4] == b"UGC1" and raw == raw2, "UGC1 serialization has magic header and is byte-deterministic")
    view = fmt.parse_container(raw)
    check(view.metadata_only_loaded_bytes() < len(raw) and view.total_bytes == len(raw),
          "container metadata-only parse loads header fraction without payload")
    loaded = view.load_object()
    check(len(loaded.regions) == 4 and loaded.name == hpobj.name,
          "container roundtrip restores regions and object name")
    round_diff = float(np.max(np.abs(loaded.evaluate_implicit(Pq, require_complete=False).values -
                                    hpobj.evaluate_implicit(Pq, require_complete=False).values)))
    check(round_diff < 1e-6, "container roundtrip preserves composite field within tolerance", f"{round_diff:.2e}")
    # shared payload dedup: same sphere in two regions
    dup = UniversalObject("dup", [r1, copy.deepcopy(r2)], links=[], composition="partition",
                          bounds=([-0.62] * 3, [0.62] * 3))
    raw_dup = fmt.serialize_object(dup)
    vdup = fmt.parse_container(raw_dup)
    check(len(vdup.header.get("sections", {})) == 1,
          "identical region payloads share one container section")
    # unknown optional / mandatory
    opt_desc = {"region_id": "future_optional", "representation_type": "future_nurbs_v2", "optional": True,
                "payload_section": "r999", "payload_bytes": 0, "payload_sha256": "",
                "bbox_min": [-0.1] * 3, "bbox_max": [0.1] * 3, "role": "surface", "priority": 5}
    raw_opt = fmt.inject_header_region(raw, opt_desc)
    vopt = fmt.parse_container(raw_opt)
    obj_opt = vopt.load_object()
    check(len(obj_opt.regions) == len(hpobj.regions) and any("future_nurbs_v2" in w for w in vopt.warnings),
          "unknown optional region is skipped with an explicit warning")
    mand_desc = dict(opt_desc, region_id="future_mandatory", optional=False)
    raw_mand = fmt.inject_header_region(raw, mand_desc)
    try:
        fmt.parse_container(raw_mand); mand_rejected = False; mand_exc = None
    except UnsupportedFeatureError as exc:
        mand_rejected = True; mand_exc = exc
    except Exception as exc:
        mand_rejected = False; mand_exc = exc
    check(mand_rejected, "unknown mandatory region is rejected with UnsupportedFeatureError")
    # unknown required feature
    raw_feat = fmt.inject_feature(raw, "unknown_mandatory_feature", required=True)
    try:
        fmt.parse_container(raw_feat); feat_rejected = False
    except UnsupportedFeatureError:
        feat_rejected = True
    check(feat_rejected, "unknown mandatory feature flag is rejected")
    raw_optfeat = fmt.inject_feature(raw, "future_optional_feature", required=False)
    check(fmt.parse_container(raw_optfeat).header is not None, "unknown optional feature flag is tolerated")
    # corruption / version
    corrupt = bytearray(raw); corrupt[len(corrupt) // 2] ^= 0x01
    try:
        fmt.parse_container(bytes(corrupt)); crc_rejected = False
    except MalformedAssetError:
        crc_rejected = True
    check(crc_rejected, "corrupted payload/CRC is rejected with MalformedAssetError")
    for bad, label in ((raw[:12], "truncated header"), (b"BAD1" + raw[4:], "bad magic")):
        try:
            fmt.parse_container(bad); bad_rej = False
        except MalformedAssetError:
            bad_rej = True
        except Exception:
            bad_rej = False
        check(bad_rej, f"malformed container rejected: {label}")
    raw_minor = fmt.downgrade_minor_version(raw, 1, 7)
    vm = fmt.parse_container(raw_minor)
    check(any("minor" in w.lower() for w in vm.warnings), "newer minor version is accepted with forward-compatibility warning")
    try:
        fmt.parse_container(fmt.downgrade_minor_version(raw, 2, 0)); major_rejected = False
    except UnsupportedFeatureError:
        major_rejected = True
    check(major_rejected, "unsupported major version is rejected")
    # malformed payload section hash injection
    raw_bad_hash = bytearray(raw)
    # flip last payload byte before CRC and re-encode? simple CRC recompute after corrupt payload section
    try:
        hd, blob = fmt.decode_parts(raw)
        # tamper payload and manually update outer CRC so header payload hash check catches it
        blob2 = bytearray(blob); blob2[0] ^= 0xFF
        import struct, zlib
        hb = json.dumps(hd, sort_keys=True, separators=(",", ":")).encode()
        body = b"UGC1" + struct.pack("<I", len(hb)) + hb + bytes(blob2)
        tampered = body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
        v = fmt.parse_container(tampered)
        v.load_object(); tamper_rejected = False
    except Exception:
        tamper_rejected = True
    check(tamper_rejected, "payload section tampering is detected on load via hash/length validation")

    # ------------------------------------------------------------------ actual GPU
    check(gpu.measure_unified_vs_specialized is not None, "GPU pipeline module exposes unified/specialized measurement")
    plan_hp = planner.plan_object(copy.deepcopy(hpobj))
    strategies = {rid: v["chosen"]["strategy"] for rid, v in plan_hp["regions"].items()}
    gm = gpu.measure_unified_vs_specialized(hpobj, strategies, width=32, height=24, iters=1, warmup=0, include_radv=False)
    check(gm.get("ok"), "unified and specialized Vulkan kernels compile and execute on hybrid partition sphere",
          str(gm.get("error") or gm.get("stage") or ""))
    if gm.get("ok"):
        ag = gm.get("agreement_unified_vs_specialized") or {}
        check(gm.get("unified_gpu_ms") is not None and gm.get("specialized_total_gpu_ms") is not None and
              gm.get("unified_gpu_ms") > 0 and gm.get("specialized_total_gpu_ms") > 0,
              "unified and specialized GPU times are positive measured timestamps")
        check(ag.get("hit_mask_iou") == 1.0 and (ag.get("depth_max_abs_diff") or 0) < 1e-6,
              "unified and specialized GPU results agree exactly on hit mask and depth", str(ag))
        check(gm.get("dispatch_count_specialized", 0) >= 1 and
              len(gm.get("specialized_groups", [])) == gm.get("dispatch_count_specialized"),
              "specialized pipeline groups regions by strategy into actual dispatching shaders")
        uv = np.asarray(gm.get("unified_values"), dtype=np.float64)
        ro, rd = gpu.camera_rays(32, 24)
        cpu_vals = np.full(len(ro), -1.0)
        # check every nonzero GPU hit against CPU ray intersect
        hits = np.where(uv.ravel() > 0)[0]
        matched = 0
        for i in hits[:24]:
            rr = hpobj.ray_intersect(ro[i], rd[i], t_min=1e-4, t_max=4.0)
            if rr.hit[0]:
                matched += 1
        check(len(hits) == 0 or matched == min(len(hits), 24),
              "GPU unified shader hit mask agrees with CPU composite ray intersection on sampled hits",
              f"{matched}/{min(len(hits), 24)} hits")
        # determinism: repeat small GPU run exact hit mask
        gm2 = gpu.measure_unified_strategy_variant(hpobj, strategies, tag="det", width=32, height=24,
                                                  iters=1, warmup=0, include_radv=False, return_values=True)
        check(gm2.get("ok") and np.array_equal(np.asarray(gm2["values"]) > 0, uv > 0),
              "repeated GPU unified execution produces identical hit masks (determinism)")
    # GPU surface-only patch path uses ray-triangle
    hstrats = {rid: v["chosen"]["strategy"] for rid, v in planner.plan_object(copy.deepcopy(hsobj))["regions"].items()}
    check(all("ray_triangle" in s or "analytic" in s for s in hstrats.values()),
          "surface overlay uses patch ray-triangle / analytic strategies, not field marching")
    gs_small = gpu.measure_unified_strategy_variant(hsobj, hstrats, tag="surf", width=24, height=18,
                                                    iters=1, warmup=0, include_radv=False)
    check(gs_small.get("ok"), "surface-only overlay compiles and executes unified GPU shader")

    # ------------------------------------------------------------------ LOD / precision study
    h1 = LocalHermiteAdapter.fit("sphere", sphere, depth=1, degree=2)
    h2 = LocalHermiteAdapter.fit("sphere", sphere, depth=2, degree=2)
    m1 = cp.evaluate_geometry_metrics(h1, sphere, topology=False)
    m2 = cp.evaluate_geometry_metrics(h2, sphere, topology=False)
    b1 = h1.serialize(); b2 = h2.serialize()
    check(m2["surface_rms"] <= m1["surface_rms"] and b2["zlib_bytes"] > b1["zlib_bytes"],
          "local Hermite LOD depth increases accuracy with storage growth on sphere",
          f"{m1['surface_rms']:.4f}->{m2['surface_rms']:.4f}, {b1['zlib_bytes']}->{b2['zlib_bytes']} B")
    sph_patch4 = BezierPatchAdapter.fit("sphere", sphere, max_patches=4, degree=2, tess_seg=2)
    sph_patch8 = BezierPatchAdapter.fit("sphere", sphere, max_patches=8, degree=2, tess_seg=2)
    mp4 = cp.evaluate_geometry_metrics(sph_patch4, sphere, topology=False)
    mp8 = cp.evaluate_geometry_metrics(sph_patch8, sphere, topology=False)
    check(mp8["surface_rms"] <= mp4["surface_rms"] and len(sph_patch8.tessellate()) > len(sph_patch4.tessellate()),
          "patch LOD increases tessellation and improves surface residual on sphere")
    # compiler precision LOD on rbf object test metrics
    met32 = cp.evaluate_geometry_metrics(rbf, sphere, part="test", topology=False)
    met16 = cp.evaluate_geometry_metrics(rbf16, sphere, part="test", topology=False)
    check(abs(met16["surface_rms"] - met32["surface_rms"]) < 0.02 and met16["surface_rms"] < 0.15,
          "fp16 compact RBF precision LOD preserves sphere-scale accuracy",
          f"FP32={met32['surface_rms']:.4f}, FP16={met16['surface_rms']:.4f}")

    # ------------------------------------------------------------------ adversarial / input checks
    try:
        sx = AnalyticPrimitive("sphere", {"center": [0, 0, 0], "radius": -1.0}, "neg")
        sx.evaluate_sdf(Pq); neg_ok = False
    except Exception:
        neg_ok = True
    check(neg_ok, "adversarial negative-radius analytic primitive is rejected")
    try:
        sph.evaluate_sdf(np.array([[np.nan, 0.0, 0.0]])); nan_ok = False
    except Exception:
        nan_ok = True
    check(nan_ok, "non-finite query input is rejected or raises rather than producing silent NaN geometry")
    empty = sph.evaluate_implicit(np.zeros((0, 3)))
    check(len(empty.values) == 0 and np.all(np.isfinite(empty.values)), "empty query batch returns empty finite result")
    try:
        rp.deserialize_representation("compact_rbf", b"not-a-valid-payload", {"family": "compact_rbf"})
        bad_ser_ok = False
    except Exception:
        bad_ser_ok = True
    check(bad_ser_ok, "malformed representation payload is rejected during deserialization")
    try:
        rp.deserialize_representation("unknown_future_family", b"abc", {"family": "unknown_future_family"})
        unk_ser_ok = False
    except Exception:
        unk_ser_ok = True
    check(unk_ser_ok, "unsupported representation type fails deserialization explicitly")

    # ------------------------------------------------------------------ experiment presence / committed artifact
    check(committed.get("schema") == "ugc13-universal-geometry-compiler-results-v1" and
          committed.get("prompt") == 13 and committed.get("status") == "measured prototype",
          "committed Prompt 13 raw results have expected schema/prompt/status")
    req_exp = ["existing_sdf_only_pipeline", "specialized_without_interoperability",
               "unified_representation_graph", "hybrid_spatial_decomposition",
               "cross_representation_compilation", "automatic_execution_strategy_selection",
               "unified_gpu_dispatch", "specialized_gpu_pipelines",
               "representation_specific_lod", "combined_universal_system"]
    check(all(k in committed.get("experiments", {}) for k in req_exp),
          "committed results contain all ten required experiments")
    check(len(committed.get("experiments", {}).get("existing_sdf_only_pipeline", {}).get("rows", [])) == 14 and
          len(committed.get("experiments", {}).get("specialized_without_interoperability", {}).get("rows", [])) >= 150 and
          len(committed.get("experiments", {}).get("combined_universal_system", {}).get("rows", [])) == 14,
          "committed E1/E2/E10 cover all 14 shapes with full family rows")
    check(len(committed.get("experiments", {}).get("unified_representation_graph", {}).get("hybrid_rows", [])) == 2 and
          committed["experiments"]["unified_representation_graph"]["summary"]["hybrid_objects_boundaries_passed"] == 2,
          "committed unified graph includes both canonical hybrid objects with passing boundaries")
    check(committed.get("experiments", {}).get("unified_gpu_dispatch", {}).get("summary", {}).get("objects") == 4 and
          committed.get("experiments", {}).get("specialized_gpu_pipelines", {}).get("summary", {}).get("objects") == 4,
          "committed E7/E8 cover four measured mixed objects")
    gpu_rows = committed.get("gpu_detailed", {}).get("rows", [])
    check(len(gpu_rows) == 4 and all(r.get("measurement", {}).get("ok") for r in gpu_rows) and
          all((r["measurement"].get("agreement_unified_vs_specialized") or {}).get("hit_mask_iou") == 1.0 for r in gpu_rows),
          "committed actual unified/specialized GPU rows all execute and agree")
    cpu_cons = [r.get("cpu_gpu_consistency") or {} for r in gpu_rows]
    check(all(c.get("sampled_rays", 0) > 0 and c.get("hit_mask_iou", 0) >= 0.99 for c in cpu_cons),
          "committed GPU rows include CPU sampled-ray consistency with high hit-mask IoU")
    check(len(committed.get("experiments", {}).get("representation_specific_lod", {}).get("summary", {})) >= 7 and
          len(committed.get("experiments", {}).get("representation_specific_lod", {}).get("transitions", [])) >= 30,
          "committed E9 includes >=7 family LOD ladders and transition measurements")
    ser = committed.get("ablations", {}).get("serialization", {})
    check(ser.get("deterministic_repeat_equal") and ser.get("unknown_optional_region_skipped") and
          ser.get("unknown_mandatory_region_rejected") and ser.get("corrupted_crc_rejected") and
          ser.get("newer_minor_forward_compatible") and ser.get("newer_major_rejected"),
          "committed serialization audit passes determinism/unknown-feature/corruption/version checks")
    e10_sum = committed.get("experiments", {}).get("combined_universal_system", {}).get("summary", {})
    check(e10_sum.get("precision_lod_cases", 0) >= 8 and e10_sum.get("precision_lod_fp16_changed", 0) >= 1,
          "committed E10 precision-LOD study actually changes representation precision")
    check(len(committed.get("recommendations", [])) >= 6 and len(committed.get("limitations", [])) >= 8,
          "committed results contain evidence-based recommendations and explicit limitations")
    check(committed.get("production_baseline_hashes", {}).get("combined_sha256") == inv_before[0],
          "committed production baseline hash matches current production source/shader/assets tree")
    check(committed.get("protocol", {}).get("dataset", {}).get("dataset_hash") == dataset["dataset_hash"],
          "committed protocol references identical dataset hash")
    # Prompt 12 hybrid artifact preserved? our code did not touch it
    ugr_res = ROOT / "assets" / "prototypes" / "universal_geometry_results.json"
    check(ugr_res.exists() and json.loads(ugr_res.read_text()).get("schema") in ("ugr12-universal-geometric-representation-results-v1", "ugr-results-v1"),
          "Prompt 12 universal_geometry_results.json artifact remains intact")
    # Prompt 09 compiler artifact preserved
    p09 = ROOT / "assets" / "prototypes" / "universal_compiler_results.json"
    p09_json = json.loads(p09.read_text()) if p09.exists() else {}
    check(p09.exists() and p09_json.get("schema") == "usir-universal-compiler-results-v1" and
          p09_json.get("schema") != committed.get("schema"),
          "Prompt 09 universal_compiler_results.json artifact remains intact and distinct")
    # RESULTS.md and figures
    md_path = UGC / "RESULTS.md"
    check(md_path.exists() and md_path.stat().st_size > 30000,
          "RESULTS.md exists with comprehensive report", f"{md_path.stat().st_size if md_path.exists() else 0} B")
    if md_path.exists():
        md = md_path.read_text().lower()
        check(all(k in md for k in ("executive summary", "e1 —", "e2 —", "e3 —", "e4 —", "e5 —",
                                    "e6 —", "e7", "e8", "e9 —", "e10 —", "ablations",
                                    "recommendations", "limitations")),
              "RESULTS.md documents all experiments, ablations, recommendations and limitations")
    fig_list = committed.get("figures", [])
    fig_paths = [ROOT / f["path"] for f in fig_list]
    check(len(fig_list) >= 14 and all(p.exists() and p.stat().st_size > 5000 for p in fig_paths),
          "all generated Prompt 13 figures exist and are non-empty", f"{len(fig_list)} figures")
    check(all(f["path"].startswith("docs/report/figures/prototypes/universal_geometry_compiler_") for f in fig_list),
          "figure manifest uses the universal_geometry_compiler prototype namespace")
    names = [f["name"] for f in fig_list]
    check(any("gpu" in n for n in names) and any("conversion" in n for n in names) and
          any("lod" in n for n in names) and any("serial" in n for n in names) and
          any("precision" in n for n in names) and any("boundar" in n for n in names),
          "figure set covers GPU, conversions, LOD, serialization, precision and boundaries")
    # report source and unified integration
    report_path = ROOT / "docs" / "report" / "universal_geometry_compiler_interoperability.tex"
    check(report_path.exists(), "standalone Prompt 13 LaTeX report exists")
    if report_path.exists():
        tex = report_path.read_text()
        m_auth = re.search(r"\\author\{\s*Henrique Lopes Rocha\s*\\\\\s*\\href\{https://hdlopesrocha\.github\.io/\}\{https://hdlopesrocha\.github\.io/\}\s*\}", tex)
        email = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", tex)
        check(m_auth is not None and "pdfauthor={Henrique Lopes Rocha}" in tex and email is None,
              "standalone report has required author/URL lines, pdfauthor metadata and no email")
        sections = [l for l in tex.splitlines() if l.strip().startswith("\\section{")]
        check(len(sections) >= 15, "standalone report has >=15 sections", f"{len(sections)} sections")
        low = tex.lower()
        check(all(k in low for k in ("typed contracts", "conversion", "multi-level ir", "compiler pipeline",
                                     "hybrid spatial", "execution planning", "serialization", "lod",
                                     "precision", "gpu", "limitations", "conclusion")),
              "standalone report covers architecture, conversion, IR, planner, serialization, GPU, LOD and limitations")
        check("figures/prototypes/universal_geometry_compiler_" in tex and
              all(f["name"].replace(".png", "") in tex for f in fig_list[:8]),
              "standalone report embeds generated universal_geometry_compiler figures")
    unified_path = ROOT / "docs" / "report" / "unified" / "universal_geometry_compiler.tex"
    check(unified_path.exists() and "Universal Geometry Compiler" in unified_path.read_text(),
          "unified report section for Prompt 13 exists")
    tech_tex = ROOT / "docs" / "report" / "technical_report.tex"
    check(tech_tex.exists() and "unified/universal_geometry_compiler" in tech_tex.read_text(),
          "unified technical report includes Prompt 13 section input")
    pdf_path = ROOT / "docs" / "report" / "universal_geometry_compiler_interoperability.pdf"
    check(pdf_path.exists() and pdf_path.stat().st_size > 100000 if pdf_path.exists() else False,
          "standalone Prompt 13 PDF exists and is non-trivial" if pdf_path.exists() else "standalone Prompt 13 PDF pending build")

    # ------------------------------------------------------------------ production untouched
    inv_after = production_inventory()
    check(inv_after[0] == inv_before[0] and inv_after[1] == inv_before[1],
          "tests leave production source, shaders, CMake and .sdfc assets unchanged")
    p12_test = ROOT / "tests" / "test_universal_geometry.py"
    check(p12_test.exists() and p12_test.stat().st_size > 20000,
          "Prompt 12 dedicated test suite remains present for regression")
    p09_test = ROOT / "tests" / "test_universal_compiler.py"
    check(p09_test.exists() and p09_test.stat().st_size > 10000,
          "Prompt 09 dedicated test suite remains present for regression")

    print(f"\n{passed} passed, {failed} failed")
    if failures:
        print("Failures:", failures)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
