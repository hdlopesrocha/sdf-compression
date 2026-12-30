#!/usr/bin/env python3
"""Automated tests for Prompt 11: Autonomous SDF Research & Compression
Intelligence.

Covers catalogue construction, deterministic 12-shape dataset, candidate
validation/composition/rejection, real USIR evaluation, resource limits,
cancellation/checkpoint/resume, append-only archive integrity, isolation
(no writes outside the workspace), failed experiments, Pareto utilities,
strategy smoke tests, failure-aware search, learned guidance, cross-geometry
transfer logic, actual Vulkan CPU/GPU consistency, the strict production
promotion gate, committed artifacts, figure/report presence and production
immutability/regression.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
AUTO = ROOT / "tools" / "report_prototypes" / "autonomous_research"
if str(AUTO) not in sys.path:
    sys.path.insert(0, str(AUTO))

import components as comp
import dataset as ds
import experiment_engine as ee
import hypotheses as hyp
import oracle as orc
import promotion as prom
import runner as rnr
import search as srch
import strategies as st

TMP = Path(tempfile.mkdtemp(prefix="asri_tests_"))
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


def make_budget(max_evals=20, max_gpu=1, **kw):
    d = dict(max_wall_seconds=120.0, max_cpu_seconds=120.0, max_memory_mb=4096.0,
             max_candidate_evaluations=max_evals, max_dataset_points=4000,
             max_population=8, max_generations=8, max_search_depth=3,
             max_gpu_compiles=max_gpu, max_serialized_bytes=2_000_000,
             max_concurrent_experiments=1, checkpoint_every=1)
    d.update(kw)
    return ee.ResourceBudget(**d)


def make_spec(exp_id, strategy, dataset_id, max_evals=20, shapes=None, seed=20261230):
    bp = {"shapes": list(shapes or ["sphere"]), "search_budget_per_shape": 2,
          "population_size": 4, "deterministic_seed": seed}
    return ee.make_experiment_spec(
        exp_id, {"id": "H_TEST", "statement": "test statement", "falsification": "test falsification"},
        {"strategy": strategy}, dataset_id, "manual selection", 0.12,
        ["test_field_max", "asset_bytes_zlib", "feasibility"], "test outcome",
        ["excessive_geometric_error"], seed, make_budget(max_evals=max_evals, max_gpu=0),
        benchmark_parameters=bp)


def main():
    global passed, failed
    inv_before = prom.production_inventory(ROOT)

    # ------------------------------------------------------------- catalogue
    cat_path = ROOT / "assets" / "prototypes" / "autonomous_research_catalogue.json"
    schema_path = ROOT / "assets" / "prototypes" / "autonomous_research_experiment_schema.json"
    check(cat_path.exists() and schema_path.exists(), "catalogue and experiment schema artifacts exist")
    catalogue = json.loads(cat_path.read_text())
    check(catalogue.get("schema") == "asri-algorithm-catalogue-v1" and
          catalogue.get("summary", {}).get("total_entries") == 46 and
          catalogue["summary"].get("production_codecs") == 25 and
          catalogue["summary"].get("research_prototypes") == 21,
          "catalogue has 46 entries = 25 production codecs + 21 research prototypes",
          f"summary={catalogue.get('summary')}")
    check(len(catalogue.get("algorithms", [])) == 46 and
          all({"id", "name", "kind", "provenance", "compression_behavior", "sources"} <= set(a.keys())
              for a in catalogue["algorithms"]),
          "catalogue entries have provenance/source/behaviour fields")
    comp_json = json.loads((ROOT / "assets" / "algorithms" / "comparison.json").read_text())
    prod_names = {a["name"] for a in catalogue["algorithms"] if a["kind"] == "production_codec"}
    bench_names = {a["name"] for a in comp_json["algorithms"]}
    check(prod_names == bench_names and len(prod_names) == 25,
          "catalogue production codecs match measured production benchmark entries")
    check(len(catalogue.get("shared_components", [])) >= 15 and
          any(sc.get("path") == "src/compression/CodecRegistry.cpp" for sc in catalogue["shared_components"]),
          "catalogue shared-component inventory references actual repository files",
          f"components={len(catalogue.get('shared_components', []))}")
    prov_fields = set(); prov_tags = set()
    for a in catalogue["algorithms"]:
        p = a.get("provenance")
        if isinstance(p, dict):
            prov_fields.update(p.keys())
            txt = " ".join(str(v).lower() for v in p.values())
            for tag in ("measured", "documented", "theoretical", "unverified", "verified source"):
                if tag in txt:
                    prov_tags.add(tag)
    check(len(prov_fields) >= 8 and {"measured", "documented", "theoretical", "unverified"} <= prov_tags and
          "autonomous_research" not in {a["name"] for a in catalogue["algorithms"]},
          "catalogue records per-field provenance tags and excludes itself", f"tags={sorted(prov_tags)}")
    ov = catalogue.get("overlap_and_unexplored_analysis", {})
    check(len(ov.get("duplicate_or_overlapping_groups", [])) >= 1 and
          len(ov.get("unexplored_combinations_from_actual_audit", [])) >= 1,
          "catalogue identifies overlapping groups and unexplored combinations")
    schema_doc = json.loads(schema_path.read_text())
    check(schema_doc.get("json_schema", {}).get("required") and
          ee.validate_experiment_spec(schema_doc["sample"])["valid"] and
          "experiment_id" in schema_doc.get("required_record_fields", []),
          "experiment schema file validates its sample and documents record fields")

    # --------------------------------------------------------------- dataset
    ds_obj = ds.build_dataset()
    defs = ds.build_shape_definitions()
    ds_obj2 = ds.build_dataset()
    check(ds_obj["dataset_hash"] == ds_obj2["dataset_hash"] and len(ds_obj["shape_names"]) == 12,
          "dataset deterministically builds 12 shapes with stable hash", ds_obj["dataset_hash"][:16])
    check(len(ds_obj["train_shapes"]) == 8 and len(ds_obj["heldout_shapes"]) == 4 and
          not (set(ds_obj["train_shapes"]) & set(ds_obj["heldout_shapes"])),
          "dataset split is 8 train / 4 disjoint held-out shapes")
    check(any(s in ds_obj["heldout_shapes"] for s in ("rabbit", "thin_slab", "curved_ripple")) and
          len(ds_obj["feature_names"]) == 14 and
          all(len(ds_obj["metadata"][s]["feature_vector"]) == 14 for s in ds_obj["shape_names"]),
          "dataset includes rabbit/thin/curved held-out adversarials and 14 descriptors")
    check(all(isinstance(ds_obj["metadata"][s].get("reference_topology"), dict) for s in ds_obj["shape_names"]) and
          all(ds_obj["shapes"][s]["test"]["P"].shape[0] > 100 for s in ds_obj["shape_names"]),
          "dataset contains reference topology metadata and train/val/test point splits")
    check(ds_obj["shapes"]["rabbit"]["split"] == "heldout" and
          all(ds_obj["shapes"][s]["split"] == ("train" if s in ds_obj["train_shapes"] else "heldout")
              for s in ds_obj["shape_names"]),
          "dataset metadata split labels match train/heldout lists")

    # ------------------------------------------- candidate validation/compose
    meta_sphere = {"name": "sphere", "analytic_csg": True, "category": "analytical", "tags": []}
    meta_hollow = {"name": "hollow_shell", "analytic_csg": False, "category": "topology", "tags": []}
    grid8 = srch.make_spec("grid", {"dim": 8, "bits": 16})
    analytic = srch.make_spec("analytic_csg", {}, None, None,
                              ["canonicalize", "algebraic", "cse_dce", "structural"])
    check(comp.validate_candidate_spec(grid8, meta_hollow)["valid"] and
          comp.validate_candidate_spec(analytic, meta_sphere)["valid"],
          "valid grid and analytic candidates pass compatibility validation")
    malformed_cases = [
        (None, "malformed"), ("grid", "malformed"),
        ({"version": "bad", "base": grid8["base"], "residual": None, "passes": []}, "malformed"),
        (srch.make_spec("unknown_op", {}), "malformed"),
        (srch.make_spec("grid", {"dim": 999, "bits": 16}), "malformed"),
        (srch.make_spec("analytic_csg", {}, "region", {"budget": 0.03}), "incompatible"),
        (srch.make_spec("analytic_csg", {}, None, None, ["bogus_pass"]), "malformed"),
        (srch.make_spec("grid", {"dim": 8, "bits": 16}, None, None,
                        ["canonicalize", "canonicalize"]), "malformed"),
    ]
    all_bad_rejected = True
    for bad, kind in malformed_cases:
        v = comp.validate_candidate_spec(bad, meta_sphere)
        if v["valid"]:
            all_bad_rejected = False
        if kind == "incompatible" and not any("incompatible" in e for e in v.get("errors", [])):
            all_bad_rejected = False
    check(all_bad_rejected, "malformed and incompatible candidates are stably rejected")
    v_nonanalytic = comp.validate_candidate_spec(analytic, meta_hollow)
    check(not v_nonanalytic["valid"] and any("unavailable" in e for e in v_nonanalytic["errors"]),
          "analytic candidate is rejected for non-analytic geometry")
    out_bad = comp.evaluate_candidate("sphere", ds_obj["shapes"]["sphere"], defs["sphere"]["fn"], {"bad": True})
    check(out_bad["ok"] is False and out_bad["feasible"] is False and
          "malformed_candidate" in out_bad["failure_labels"],
          "evaluator rejects malformed candidate with failure class instead of exception")
    # spec canonicalization deterministic
    s1 = {"passes": ["cse_dce"], "residual": None, "version": comp.SPEC_VERSION,
          "base": {"params": {"bits": 16, "dim": 8}, "op": "grid"}}
    check(comp.spec_hash(s1) == comp.spec_hash(comp.canonical_spec(s1)) and
          comp.canonical_spec(s1) == comp.canonical_spec(comp.spec_hash.__globals__["json"].loads(
              json.dumps(s1, sort_keys=True))),
          "candidate spec canonicalization and hashing are order-independent")
    # actual evaluation + residual composition + metadata
    split_sphere = ds_obj["shapes"]["sphere"]
    out_grid = comp.evaluate_candidate("sphere", split_sphere, defs["sphere"]["fn"], grid8)
    check(out_grid["ok"] and out_grid["metrics"]["ok"] and
          out_grid["metrics"]["test"]["field_max"] > 0 and
          np.isfinite(out_grid["metrics"]["test"]["field_max"]) and
          out_grid["metrics"]["size"]["serialized_bytes_raw"] > 0 and
          out_grid["metrics"]["size"]["asset_bytes_zlib"] > 0,
          "real USIR grid candidate evaluation produces finite geometry/byte metrics",
          f"field_max={out_grid.get('metrics', {}).get('test', {}).get('field_max')}")
    check(all(k in out_grid["metrics"] for k in ("train", "val", "test", "size", "cpu", "module", "declared")) and
          "sign_error" in out_grid["metrics"]["test"] and
          out_grid["metrics"]["bound_satisfied_test"] in (True, False),
          "evaluation records splits, size, timing, module cost and bound validation separately")
    comp_spec = srch.make_spec("grid", {"dim": 8, "bits": 16}, "region",
                               {"budget": 0.02, "max_depth": 1, "min_depth": 0, "basis": 2,
                                "bits": 16, "n_lattice": 4, "adapt": True})
    bi_base = comp.build_candidate_module(meta_sphere, defs["sphere"]["fn"], grid8, split_sphere["train"]["P"])
    bi_comp = comp.build_candidate_module(meta_sphere, defs["sphere"]["fn"], comp_spec, split_sphere["train"]["P"])
    check(bi_base["ok"] and bi_comp["ok"] and
          len(bi_comp["module"].nodes) > len(bi_base["module"].nodes) and
          bi_comp["serialized"] != bi_base["serialized"] and
          bi_comp["module"].validate()["valid"],
          "hybrid composition builds a valid combined USIR module beyond base")
    out_comp = comp.evaluate_candidate("sphere", split_sphere, defs["sphere"]["fn"], comp_spec)
    check(out_comp["ok"] and out_comp["metrics"]["test"]["field_max"] > 0 and
          out_comp["metrics"]["size"]["asset_bytes_zlib"] > out_grid["metrics"]["size"]["asset_bytes_zlib"],
          "composed candidate evaluates and serializes independently of base")
    out_analytic = comp.evaluate_candidate("sphere", split_sphere, defs["sphere"]["fn"], analytic)
    check(out_analytic["ok"] and out_analytic["metrics"]["test"]["field_max"] < 1e-6,
          "analytic candidate evaluates exactly on analytic geometry",
          f"field_max={out_analytic.get('metrics', {}).get('test', {}).get('field_max')}")
    raw_ser = comp.uir.serialize_module(bi_comp["module"])
    rt_mod = comp.uir.deserialize_module(raw_ser)
    P_test = split_sphere["test"]["P"][:64]
    check(comp.uir.serialize_module(rt_mod) == raw_ser and
          np.array_equal(comp.ue.evaluate(bi_comp["module"], P_test, root="field"),
                         comp.ue.evaluate(rt_mod, P_test, root="field")),
          "USIR candidate serialization is deterministic and roundtrips to identical field values")

    # --------------------------------------------------- isolation / PathGuard
    ws = TMP / "workspace"
    guard = ee.PathGuard(ws)
    guard.write_json("nested/file.json", {"a": 1})
    check((ws / "nested" / "file.json").exists() and not (ws / "nested" / "file.json.tmp").exists(),
          "PathGuard writes atomically inside workspace")
    escapes = []
    for bad_path in ("../escape.json", "/etc/passwd", "a/../../escape", ""):
        try:
            guard.resolve(bad_path)
            escapes.append(bad_path)
        except ee.IsolationError:
            pass
    check(not escapes, "PathGuard rejects absolute, empty and traversal paths")
    check(not (ws.parent / "escape.json").exists(),
          "no writes occurred outside the workspace root")

    # -------------------------------------------- oracle cache / resource limits
    oracle = orc.EvaluationOracle(ds_obj, defs, guard)
    mon = ee.ResourceMonitor(make_budget(max_evals=4))
    o1 = oracle.evaluate("sphere", grid8, monitor=mon)
    o2 = oracle.evaluate("sphere", grid8, monitor=mon)
    check(o1["cache_hit"] is False and o2["cache_hit"] is True and
          oracle.physical_evaluations == 1 and mon.candidate_evaluations == 2 and
          mon.unique_physical_evaluations == 1,
          "oracle caches physical evaluation while charging logical budget and cache hits")
    o_unknown = oracle.evaluate("does_not_exist", grid8, monitor=mon)
    check(o_unknown["ok"] is False and "malformed_candidate" in o_unknown["failure_labels"],
          "oracle rejects unknown geometry safely")
    mon_small = ee.ResourceMonitor(make_budget(max_evals=1))
    oracle.evaluate("sphere", grid8, monitor=mon_small)
    budget_hit = False
    try:
        oracle.evaluate("sphere", grid8, monitor=mon_small)
    except ee.ResourceBudgetExceeded as exc:
        budget_hit = exc.resource == "candidate_evaluations"
    check(budget_hit, "evaluation budget stops logical evaluations at the configured limit")
    try:
        ee.ResourceBudget(max_candidate_evaluations=0)
        rb_bad = False
    except ee.MalformedExperimentError:
        rb_bad = True
    try:
        ee.ResourceBudget(max_concurrent_experiments=4)
        conc_bad = False
    except ee.MalformedExperimentError:
        conc_bad = True
    check(rb_bad and conc_bad, "invalid resource budgets are rejected up front")

    # ----------------------------------------- runner, cancel, checkpoint resume
    archive = ee.Archive(TMP / "archive.json")
    shared = {"hypotheses": []}
    run_sphere = make_spec("test_cancel_resume", "manual_algorithm_selection",
                           ds_obj["dataset_hash"], max_evals=10, shapes=["sphere", "torus"])
    runner = rnr.ExperimentRunner(ds_obj, defs, guard, archive, oracle, shared_resources=shared)
    full_res = runner.run_search(run_sphere, st.ManualSelectionStrategy())
    check(full_res["status"] == "success" and len(full_res["history"]) == 2 and
          set(full_res["final"]["selected"].keys()) == {"sphere", "torus"} and
          full_res["final"]["summary"]["mean_test_field_max"] is not None,
          "runner executes a deterministic two-shape manual baseline end-to-end",
          f"mean_test_field_max={full_res['final'].get('summary', {}).get('mean_test_field_max')}")
    # cancellation at 1 evaluation then resume with a fresh empty oracle (history fallback path)
    guard2 = ee.PathGuard(TMP / "workspace_resume")
    archive2 = ee.Archive(TMP / "archive_resume.json")
    oracle2 = orc.EvaluationOracle(ds_obj, defs, guard2)
    runner2 = rnr.ExperimentRunner(ds_obj, defs, guard2, archive2, oracle2, shared_resources=shared)
    cancel_res = runner2.run_search(run_sphere, st.ManualSelectionStrategy(), cancel_after_evaluations=1)
    ckpt = guard2.root / "checkpoints" / "test_cancel_resume.checkpoint.json"
    check(cancel_res["status"] == "cancelled" and len(cancel_res["history"]) == 1 and ckpt.exists() and
          cancel_res["record"]["status"] == "cancelled",
          "cancellation stops after the requested evaluation and preserves checkpoint + partial archive")
    oracle2_resume = orc.EvaluationOracle(ds_obj, defs, guard2)
    runner2_resume = rnr.ExperimentRunner(ds_obj, defs, guard2, archive2, oracle2_resume, shared_resources=shared)
    resume_res = runner2_resume.run_search(run_sphere, st.ManualSelectionStrategy(), resume=True)
    same_specs = (resume_res.get("final", {}).get("selected") == full_res["final"]["selected"])
    m_f = full_res["final"]["summary"]["mean_test_field_max"]
    m_r = resume_res.get("final", {}).get("summary", {}).get("mean_test_field_max")
    same_metric = isinstance(m_r, (int, float)) and abs(float(m_r) - float(m_f)) <= 1e-9
    check(resume_res["status"] == "success" and len(resume_res["history"]) == 2 and
          resume_res.get("record", {}).get("resume_count", 0) >= 1 and same_specs and same_metric,
          "resumed run reproduces uninterrupted selection and metrics from checkpoint plus history",
          f"resume_count={resume_res.get('record', {}).get('resume_count')}, metric={m_r}")
    # restart cancellation via callback API
    token = ee.CancelToken(); token.cancel("before_start")
    guard_tok = ee.PathGuard(TMP / "workspace_token")
    arc_tok = ee.Archive(TMP / "archive_token.json")
    runner_tok = rnr.ExperimentRunner(ds_obj, defs, guard_tok, arc_tok,
                                      orc.EvaluationOracle(ds_obj, defs, guard_tok), shared_resources=shared)
    tok_res = runner_tok.run_search(run_sphere, st.ManualSelectionStrategy(), cancel_token=token)
    check(tok_res["status"] == "cancelled" and len(tok_res["history"]) == 0,
          "pre-cancelled token aborts before any evaluation and archives cancellation record")

    # budget exhaustion via runner
    guard_b = ee.PathGuard(TMP / "workspace_budget")
    arc_b = ee.Archive(TMP / "archive_budget.json")
    runner_b = rnr.ExperimentRunner(ds_obj, defs, guard_b, arc_b,
                                    orc.EvaluationOracle(ds_obj, defs, guard_b), shared_resources=shared)
    budget_res = runner_b.run_search(make_spec("test_budget", "manual", ds_obj["dataset_hash"],
                                               max_evals=1, shapes=["sphere", "torus"]),
                                     st.ManualSelectionStrategy())
    check(budget_res["status"] == "budget_exhausted" and len(budget_res["history"]) == 1 and
          budget_res["resource_usage"]["candidate_evaluations"] == 1 and
          budget_res["record"]["status"] == "budget_exhausted",
          "runner enforces candidate evaluation budget and archives partial exhausted run")
    # malformed experiment spec
    bad_spec = make_spec("bad id!!", "manual", ds_obj["dataset_hash"])
    mal_raised = False
    try:
        runner_b.run_search(bad_spec, st.ManualSelectionStrategy())
    except ee.MalformedExperimentError:
        mal_raised = True
    check(mal_raised, "malformed experiment specification is rejected before execution")
    # failed experiment archived
    class _FailStrategy(rnr.Strategy):
        name = "intentional_failure_unit_test"
        def init_state(self, ctx):
            return {"x": 1}
        def step(self, state, ctx):
            raise RuntimeError("synthetic failure for test")
    guard_f = ee.PathGuard(TMP / "workspace_fail")
    arc_f = ee.Archive(TMP / "archive_fail.json")
    runner_f = rnr.ExperimentRunner(ds_obj, defs, guard_f, arc_f,
                                    orc.EvaluationOracle(ds_obj, defs, guard_f), shared_resources=shared)
    fail_res = runner_f.run_search(make_spec("test_failed_run", "failing", ds_obj["dataset_hash"]),
                                   _FailStrategy())
    check(fail_res["status"] == "failed" and "RuntimeError" in (fail_res["error"] or "") and
          arc_f.get("test_failed_run") is not None and
          arc_f.get("test_failed_run").get("status") == "failed" and
          (guard_f.root / "checkpoints" / "test_failed_run.checkpoint.json").exists(),
          "failed experiment is recorded honestly with error, checkpoint and archive record")

    # --------------------------------------------------- archive integrity/revisions
    arc_min = ee.Archive(TMP / "archive_min.json")
    rid1, dup1 = arc_min.store({"base_id": "arch-test-1", "status": "success", "value": 1})
    rid_same, dup_same = arc_min.store({"base_id": "arch-test-1", "status": "success", "value": 1})
    rid2, dup2 = arc_min.store({"base_id": "arch-test-1", "status": "success", "value": 2})
    check(rid1 == "arch-test-1" and not dup1 and dup_same and rid_same == rid1 and
          rid2 == "arch-test-1-r2" and not dup2,
          "archive deduplicates identical records and appends a new revision for changed records")
    check(len(arc_min.records()) == 2 and arc_min.records()[0]["value"] == 1 and
          arc_min.records()[1]["revision"] == 2 and arc_min.verify_all()["ok"],
          "archive is append-only and keeps original revision intact with valid integrity hashes")
    try:
        arc_min.store({"base_id": "arch-test-1", "status": "failed"}, allow_revision=False)
        conflict_ok = False
    except ee.ArchiveConflictError:
        conflict_ok = True
    check(conflict_ok, "archive rejects conflicting overwrite when revisions are disabled")
    arc_min.data["experiments"][0]["status"] = "tampered"
    va = arc_min.verify_all()
    check(not va["ok"] and "arch-test-1" in va["bad_ids"],
          "archive integrity check detects tampered record content")
    # reload disk copy unaffected by in-memory tamper
    arc_min_reload = ee.Archive(TMP / "archive_min.json")
    check(arc_min_reload.verify_all()["ok"] and len(arc_min_reload.records()) == 2,
          "archive disk state remains intact after in-memory tamper test")

    # ---------------------------------------------------- search / strategies
    rng1 = srch.RNG(42); rng2 = srch.RNG(42)
    seq1 = [rng1.next_u64() for _ in range(5)]
    st2 = rng1.state_dict(); rng3 = srch.RNG.from_state(st2)
    check(seq1 == [rng2.next_u64() for _ in range(5)] and
          [rng1.next_u64() for _ in range(4)] == [rng3.next_u64() for _ in range(4)],
          "SplitMix64 RNG is deterministic and JSON-serializable via state")
    gc = srch.grammar_candidates(meta_hollow, 24)
    gc2 = srch.grammar_candidates(meta_hollow, 24)
    check(len(gc) <= 24 and len(gc) > 10 and all(comp.validate_candidate_spec(s, meta_hollow)["valid"] for s in gc)
          and [comp.spec_hash(s) for s in gc] == [comp.spec_hash(s) for s in gc2],
          "bounded grammar enumeration is deterministic and only emits valid compatible pipelines")
    gca = srch.grammar_candidates(meta_sphere, 60)
    check(any(s["base"]["op"] == "analytic_csg" for s in gca) and
          all(s["residual"] is None for s in gca if s["base"]["op"] == "analytic_csg"),
          "grammar includes analytic productions for analytic shapes and prunes invalid residuals")
    man_hollow = srch.manual_spec_for_shape(meta_hollow)
    mut_fail = srch.mutate_spec(srch.RNG(7), grid8, meta_hollow, strength=1, failure_hint="excessive_geometric_error")
    check(comp.validate_candidate_spec(mut_fail, meta_hollow)["valid"] and
          (mut_fail["residual"] is not None or mut_fail["base"]["params"].get("dim", 8) >= 16),
          "failure-hinted mutation produces a valid corrective candidate")
    # Pareto utilities on synthetic objective records (unit fixture, not reported data)
    def mk_rec(name, fmax, sign, thin, topo, byt, nodes, cpu=10.0, feas=True):
        return {"shape": "synthetic", "spec_hash": name, "spec": None,
                "outcome": {"feasible": feas, "metrics": {
                    "val": {"ok": True, "field_max": fmax, "sign_error": sign,
                            "thin_feature_recall": thin, "topology_exact": topo, "occupancy_iou": 1.0},
                    "size": {"asset_bytes_zlib": byt}, "module": {"reachable_nodes": nodes},
                    "cpu": {"eval_us_per_point": cpu}}}}
    recs = [mk_rec("A", 0.1, 0.01, 1.0, True, 1000, 5),
            mk_rec("B", 0.2, 0.01, 1.0, True, 500, 3),
            mk_rec("C", 0.15, 0.02, 0.9, False, 800, 2, cpu=20.0),
            mk_rec("D", 0.2, 0.01, 1.0, True, 600, 4)]
    front = srch.pareto_front(recs, part="val")
    fids = {f["spec_hash"] for f in front}
    check("A" in fids and "B" in fids and "D" not in fids and "C" in fids,
          "Pareto front preserves non-dominated trade-offs and drops dominated candidates", f"front={sorted(fids)}")
    sel_idx = srch.nsga2_select_indices(recs, 3, part="val")
    check(sorted(sel_idx) == [0, 1, 2], "NSGA-II selection returns full non-dominated front before lower ranks")
    vec = srch.objective_vector(recs[0]["outcome"], part="val")
    check(vec.tolist() == [0.1, 0.01, 0.0, 0.0, 1000.0, 5.0] and
          len(srch.OBJECTIVE_NAMES) == 6 and srch.OBJECTIVE_NAMES[-1] == "ir_reachable_nodes" and
          srch.objective_vector(recs[2]["outcome"], part="val")[-1] == 2.0,
          "multi-objective vector preserves six deterministic objectives in fixed order")
    X = np.random.default_rng(0).normal(size=(20, 5)); Y = (X[:, :3] @ np.ones((3, 2)))[:, :2] + 0.01 * X[:, 3:5]
    ridge = srch.fit_ridge(X, Y, lam=0.1)
    pred = srch.predict_ridge(ridge, X)
    check(np.max(np.abs(pred - Y)) < 0.05 and srch.predicted_utility(np.array([0.1, 2.0, 1.0])) <
          srch.predicted_utility(np.array([0.5, 2.0, 0.0])),
          "ridge surrogate fits synthetic linear data and utility ranking prefers lower error/feasible")
    mlp1 = srch.MLPUtilityModel(n_in=4, hidden=6, n_out=2, seed=3)
    Xm = np.random.default_rng(1).normal(size=(16, 4)); Ym = np.tanh(Xm[:, :2]) + 0.5 * Xm[:, 2:4]
    fit_info = mlp1.fit(Xm, Ym, epochs=30, lr=0.03)
    pm1 = mlp1.predict(Xm[:3])
    mlp2 = srch.MLPUtilityModel(n_in=4, hidden=6, n_out=2, seed=3)
    mlp2.fit(Xm, Ym, epochs=30, lr=0.03)
    check(pm1.shape == (3, 2) and np.isfinite(pm1).all() and np.array_equal(pm1, mlp2.predict(Xm[:3])) and
          "mse" in fit_info,
          "tiny neural utility model trains deterministically with finite predictions")

    # strategy smoke tests (small shapes/budgets; actual evaluations)
    shared_s = {"hypotheses": [], "pilot_outcomes": []}
    guard_s = ee.PathGuard(TMP / "workspace_strategies")
    arc_s = ee.Archive(TMP / "archive_strategies.json")
    orc_s = orc.EvaluationOracle(ds_obj, defs, guard_s)
    runner_s = rnr.ExperimentRunner(ds_obj, defs, guard_s, arc_s, orc_s, shared_resources=shared_s)
    fi_spec = make_spec("test_failure_informed", "failure_informed_search", ds_obj["dataset_hash"],
                        max_evals=4, shapes=["hollow_shell"])
    fi_spec["benchmark_parameters"]["search_budget_per_shape"] = 2
    fi_res = runner_s.run_search(fi_spec, st.FailureInformedStrategy(True))
    check(fi_res["status"] == "success" and len(fi_res["history"]) == 2 and
          "failure_memory_counts" in fi_res["final"].get("strategy_notes", {}) and
          fi_res["final"]["selected"].get("hollow_shell") is not None,
          "failure-informed strategy completes, records failure memory and selects a candidate",
          f"failures={fi_res['failure_summary']}")
    pareto_spec = make_spec("test_pareto_strategy", "pareto_search", ds_obj["dataset_hash"],
                            max_evals=4, shapes=["hollow_shell"])
    pareto_spec["benchmark_parameters"]["search_budget_per_shape"] = 2
    pa_res = runner_s.run_search(pareto_spec, st.ParetoSearchStrategy())
    check(pa_res["status"] == "success" and "hollow_shell" in pa_res["final"].get("pareto_fronts", {}) and
          len(pa_res["final"].get("objective_names", [])) == 6 and
          pa_res["final"]["selected"].get("hollow_shell") is not None,
          "Pareto strategy records per-shape fronts from measured candidate outcomes")
    comb_spec = make_spec("test_combined_small", "combined_pipeline", ds_obj["dataset_hash"],
                          max_evals=4, shapes=["hollow_shell"])
    comb_spec["benchmark_parameters"]["search_budget_per_shape"] = 1
    co_res = runner_s.run_search(comb_spec, st.CombinedAutonomousPipelineStrategy())
    check(co_res["status"] == "success" and co_res["final"]["selected"].get("hollow_shell") is not None and
          co_res["final"].get("next_experiments") is not None,
          "combined autonomous workflow step runs under budget and emits next-experiment proposals",
          f"hyps={len(co_res['final'].get('hypotheses', []))}")
    # neural guidance model-based proposal on synthetic pilot outcomes (unit fixture)
    pilot_rows = []
    for i, sp in enumerate([grid8, analytic,
                            srch.make_spec("wavelet", {"dim": 8, "keep_fraction": 0.25, "bits": 16}),
                            srch.make_spec("region", {"budget": 0.02, "max_depth": 1, "min_depth": 0, "basis": 2,
                                                      "bits": 16, "n_lattice": 4, "adapt": True})]):
        for j, sh in enumerate(ds_obj["train_shapes"][:4]):
            pilot_rows.append({"shape": sh, "spec": sp, "spec_hash": comp.spec_hash(sp),
                               "ok": True, "feasible": j % 3 != 0,
                               "failure_labels": [] if j % 3 != 0 else ["lost_topology"],
                               "metrics": {"val": {"ok": True, "field_max": 0.05 + 0.01 * i + 0.01 * j},
                                           "size": {"asset_bytes_zlib": 1000 + 300 * i},
                                           "cpu": {"eval_us_per_point": 10.0}}})
    ng_spec = make_spec("test_neural_proposals", "neural_guided", ds_obj["dataset_hash"], max_evals=2,
                        shapes=["hollow_shell"])
    ng_spec["benchmark_parameters"]["search_budget_per_shape"] = 1
    ng_ctx = orc.StrategyContext(ng_spec, ds_obj, orc_s, ee.ResourceMonitor(ee.ResourceBudget.from_dict(ng_spec["resource_budget"])),
                                 None, [], resume=False)
    ng_ctx.shared = {"pilot_outcomes": pilot_rows}
    ng_strategy = st.NeuralGuidedStrategy()
    ng_state = ng_strategy.init_state(ng_ctx)
    props = ng_state["proposals"].get("hollow_shell", [])
    check(len(props) >= 1 and all(comp.validate_candidate_spec(p, meta_hollow)["valid"] for p in props) and
          ng_state["model_info"]["hollow_shell"]["training_rows"] == 16 and
          ng_state["model_info"]["hollow_shell"]["training_shapes_excluded"] == "hollow_shell",
          "neural-guided proposal ranks valid candidates using other-shape pilot outcomes only",
          f"pool={ng_state['model_info']['hollow_shell'].get('pool_size')}")
    # cross-geometry transfer logic (unit fixture; no held-out evaluation performed)
    transfer = st.CrossGeometryTransferStrategy()
    held_fixture = "rabbit"
    train_fixture = ds_obj["train_shapes"]
    pilot_transfer = []
    for i, sp in enumerate([grid8, analytic,
                            srch.make_spec("wavelet", {"dim": 8, "keep_fraction": 0.25, "bits": 16}),
                            srch.make_spec("region", {"budget": 0.02, "max_depth": 1, "min_depth": 0, "basis": 2,
                                                      "bits": 16, "n_lattice": 4, "adapt": True})]):
        for j, sh in enumerate(train_fixture):
            pilot_transfer.append({"shape": sh, "spec": sp, "spec_hash": comp.spec_hash(sp),
                                   "ok": True, "feasible": True, "failure_labels": [],
                                   "metrics": {"val": {"ok": True, "field_max": 0.04 + 0.01 * ((i + j) % 4),
                                                       "sign_error": 0.01}, "size": {"asset_bytes_zlib": 1500 + 200 * i},
                                               "cpu": {"eval_us_per_point": 12.0}}})
    fake_ctx = SimpleNamespace(
        experiment_spec={"benchmark_parameters": {"shapes": [held_fixture], "search_budget_per_shape": 2}},
        dataset=ds_obj, oracle=None, monitor=SimpleNamespace(budget=make_budget(max_evals=500)),
        seed=20261230, shared={"pilot_outcomes": pilot_transfer, "train_shapes": train_fixture,
                               "heldout_shapes": [held_fixture]})
    ts1 = transfer.init_state(fake_ctx)
    ts2 = transfer.init_state(fake_ctx)
    rec_spec = ts1["recommendations"].get(held_fixture)
    near_spec = ts1["nearest_recommendations"].get(held_fixture)
    task_kinds = {t["kind"] for t in ts1["tasks"]}
    check(rec_spec is not None and near_spec is not None and
          comp.validate_candidate_spec(rec_spec, {"name": held_fixture, "analytic_csg": False})["valid"] and
          comp.spec_hash(rec_spec) == comp.spec_hash(ts2["recommendations"][held_fixture]) and
          {"oracle_pool", "manual_baseline", "transfer_recommendation", "nearest_shape_baseline"} <= task_kinds and
          ts1["model_fitted"],
          "cross-geometry transfer fits deterministically on training pilot and plans held-out verification tasks")
    check(ts1["notes"]["heldout_shapes"] == [held_fixture] and
          ts1["notes"]["training_shapes"] == train_fixture,
          "transfer state keeps held-out shapes separate from training shapes")

    # --------------------------------------------------------- actual GPU test
    gpu_ws = TMP / "gpu_workspace"
    bi_gpu = comp.build_candidate_module(meta_sphere, defs["sphere"]["fn"], grid8, split_sphere["train"]["P"])
    gpu_res = comp.actual_gpu_validate(bi_gpu["module"], split_sphere, gpu_ws, tag="test_gpu") if bi_gpu.get("ok") else {}
    check(bool(gpu_res.get("ok")) and gpu_res.get("gpu_eval_points") == len(split_sphere["test"]["P"]) and
          isinstance(gpu_res.get("cpu_gpu_max_abs_diff"), (int, float)) and
          gpu_res["cpu_gpu_max_abs_diff"] <= 1e-3 and
          gpu_res.get("gpu_eval_ns_per_point", 0) > 0 and gpu_res.get("gpu_march_ms_median", 0) > 0,
          "actual Vulkan/SPIR-V execution validates CPU/GPU consistency and yields real timings",
          f"diff={gpu_res.get('cpu_gpu_max_abs_diff')}, ns/pt={gpu_res.get('gpu_eval_ns_per_point')}")

    # --------------------------------------------------- promotion gate
    gate_guard = ee.PathGuard(TMP / "promotion_workspace")
    gate = prom.PromotionGate(root=ROOT, guard=gate_guard)
    gate_budget = make_budget(max_evals=10, max_gpu=4)
    gate_mon = ee.ResourceMonitor(gate_budget)
    gate_oracle = orc.EvaluationOracle(ds_obj, defs, gate_guard)
    analytic_spec = srch.make_spec("analytic_csg", {}, None, None,
                                   ["canonicalize", "algebraic", "cse_dce", "structural"])
    a_out = gate_oracle.evaluate("sphere", analytic_spec, monitor=gate_mon)
    a_gpu = gate_oracle.validate_gpu("sphere", analytic_spec, gate_mon, tag="test_promo")
    check(a_gpu.get("ok") and (a_gpu.get("cpu_gpu_max_abs_diff") or 0) <= 1e-3,
          "analytic positive-control candidate passes actual GPU validation",
          f"diff={a_gpu.get('cpu_gpu_max_abs_diff')}")
    g_no_approval = gate.evaluate("sphere", analytic_spec, ds_obj, defs, oracle=gate_oracle,
                                  monitor=gate_mon, outcome=a_out, gpu_result=a_gpu,
                                  approval=None, run_gpu=False, run_regression=True,
                                  experiment_id="test_promo_no_review")
    check(g_no_approval["technical_checks_passed"] and g_no_approval["status"] == "pending_review" and
          g_no_approval["proposal_artifact"] is None and
          g_no_approval["proposal"]["review"]["required"] is True and
          g_no_approval["proposal"]["review"]["granted"] is False,
          "promotion gate leaves technically valid candidate pending review without explicit human approval",
          f"status={g_no_approval['status']}")
    check(set(g_no_approval["checks"].keys()) == {
        "malformed_candidate_rejection", "mathematical_correctness", "error_bound_validation",
        "serialization_tests", "cpu_gpu_consistency", "performance_benchmarks",
        "memory_safety_checks", "regression_tests", "compatibility_and_immutability"} and
          g_no_approval["production_unchanged"] and
          g_no_approval["proposal"]["rollback_manifest"]["production_inventory_aggregate_hash"],
          "promotion gate evaluates all required checks and records rollback metadata")
    approval = {"approved": True, "reviewer_id": "test-reviewer", "approval_token": "test-token"}
    g_approved = gate.evaluate("sphere", analytic_spec, ds_obj, defs, oracle=gate_oracle,
                               monitor=gate_mon, outcome=a_out, gpu_result=a_gpu,
                               approval=approval, run_gpu=False, run_regression=True,
                               experiment_id="test_promo_approved")
    artifact_ok = (g_approved["proposal_artifact"] is not None and
                   (gate_guard.root / g_approved["proposal_artifact"]["path"]).exists() and
                   g_approved["proposal_artifact"]["sha256"] == hashlib.sha256(
                       (gate_guard.root / g_approved["proposal_artifact"]["path"]).read_bytes()).hexdigest())
    check(g_approved["status"] == "approved_for_review" and g_approved["technical_checks_passed"] and artifact_ok and
          g_approved["production_unchanged"],
          "explicit approved review produces isolated promotion proposal artifact without touching production",
          f"status={g_approved['status']}")
    g_reject = gate.evaluate("sphere", analytic_spec, ds_obj, defs, oracle=gate_oracle,
                             monitor=gate_mon, outcome=a_out, gpu_result=a_gpu, approval=approval,
                             run_gpu=False, run_regression=True, experiment_id="test_promo_outside")
    # malformed candidate rejected even with approval
    g_mal = gate.evaluate("sphere", {"bad": True}, ds_obj, defs, oracle=gate_oracle,
                          monitor=gate_mon, outcome=None, gpu_result=None, approval=approval,
                          run_gpu=False, run_regression=False, experiment_id="test_promo_malformed")
    check(g_mal["status"] == "rejected" and not g_mal["technical_checks_passed"] and
          not g_mal["checks"]["malformed_candidate_rejection"]["passed"],
          "malformed candidate is rejected by promotion gate even with approval")
    inv_after = prom.production_inventory(ROOT)
    check(inv_before["aggregate_hash"] == inv_after["aggregate_hash"] and
          len(inv_after["files"]) >= 20,
          "production codecs, shaders, runtime and .sdfc inventory unchanged by gate tests",
          f"files={inv_after['file_count']}, hash={inv_after['aggregate_hash'][:12]}")

    # ------------------------------------------- benchmark artifacts and report
    res_path = ROOT / "assets" / "prototypes" / "autonomous_research_results.json"
    arch_path = ROOT / "assets" / "prototypes" / "autonomous_research_archive.json"
    md_path = AUTO / "RESULTS.md"
    report_path = ROOT / "docs" / "report" / "autonomous_sdf_research_compression_intelligence.tex"
    configs_path = ROOT / "assets" / "prototypes" / "autonomous_research_benchmark_configs.json"
    check(res_path.exists() and arch_path.exists() and configs_path.exists() and md_path.exists() and report_path.exists(),
          "committed results, archive, benchmark configs, RESULTS.md and standalone report source exist")
    if res_path.exists():
        data = json.loads(res_path.read_text())
        check(data.get("schema") == "asri-autonomous-research-results-v1" and data.get("status") == "success" and
              all(bool(v) for v in data.get("checks", {}).values()),
              "committed benchmark results are success with all self-checks passing",
              f"failed={[k for k, v in data.get('checks', {}).items() if not v]}")
        required = ["manual_selection", "parameter_optimization", "evolutionary_discovery",
                    "grammar_program_synthesis", "neural_guided_generation", "hybrid_composition",
                    "failure_informed_search", "pareto_search", "combined_pipeline"]
        es = data.get("experiment_summaries", {})
        check(all(k in es and es[k].get("status") == "success" for k in required) and
              es.get("cross_geometry_transfer", {}).get("status") == "success" and
              "cross_geometry_transfer" in data.get("experiment_summaries", {}),
              "all ten required research experiments completed successfully and are recorded",
              f"experiments={sorted(es.keys())}")
        check(data["dataset"]["shape_count"] == 12 and data["dataset"]["train_count"] == 8 and
              data["dataset"]["heldout_count"] == 4 and
              data["protocol"]["shared_search_budget_per_shape"] == data["metrics"]["Shared per-shape search budget"],
              "committed results record the 12-shape 8/4 protocol and matched budget")
        check(len(data.get("hypotheses", [])) >= 5 and
              all(h.get("status") in ("supported_on_subset", "rejected", "inconclusive", "not_evaluated")
                  for h in data["hypotheses"]) and
              all(h.get("evaluation", {}).get("shapes_evaluated", 0) > 0 for h in data["hypotheses"]),
              "hypotheses are evaluated with measured statuses and no unverified claim is marked supported")
        gv = data.get("gpu_validation", {}).get("summary", {})
        check(gv.get("ok_count", 0) > 0 and gv.get("cpu_gpu_consistency_passed") is True and
              gv.get("mean_gpu_eval_ns_per_point", 0) > 0 and gv.get("mean_gpu_march_ms", 0) > 0 and
              gv.get("cpu_gpu_max_abs_diff_max") is not None and gv["cpu_gpu_max_abs_diff_max"] <= 1e-3,
              "committed actual Vulkan validation has positive timings and CPU/GPU diff <= 1e-3",
              f"ok={gv.get('ok_count')}/{gv.get('validated_pairs')}, diff={gv.get('cpu_gpu_max_abs_diff_max')}")
        pr = data.get("promotion", {}).get("final", {})
        check(pr.get("production_inventory_unchanged") is True and pr.get("review_required") is True and
              pr.get("approval_granted_in_benchmark") is False and
              all(s in ("pending_review", "rejected") for s in pr.get("statuses", {}).values()) and
              len(pr.get("statuses", {})) >= 2,
              "committed promotion gate never self-approves and reports production unchanged",
              f"statuses={pr.get('statuses')}")
        repro = data.get("reproducibility", {})
        check(repro.get("comparison", {}).get("selected_specs_equal") is True and
              repro.get("comparison", {}).get("selected_metrics_equal") is True and
              repro.get("cancel_archive_id") != repro.get("resume_archive_id") and
              all(repro.get("checks", {}).values()),
              "committed repeated run and cancelled/resumed run match uninterrupted specs and metrics")
        figs = data.get("figures", [])
        fig_ok = len(figs) >= 10 and all((ROOT / f["path"]).exists() and
                                         (ROOT / f["path"]).stat().st_size > 3000 for f in figs)
        check(fig_ok, "all committed Prompt 11 figures exist and are non-trivial",
              f"figures={len(figs)}")
        ro = data.get("raw_outcomes", [])
        check(len(ro) >= 50 and any(r.get("failure_labels") for r in ro) and
              len(data.get("failure_analysis", {}).get("total_counts", {})) >= 3,
              "raw outcomes contain measured successes and classified failures",
              f"outcomes={len(ro)}, labels={len(data.get('failure_analysis', {}).get('total_counts', {}))}")
        check("Total prototype runtime (s)" in data.get("metrics", {}) and
              data["environment"].get("source_commit") not in (None, "", "unavailable") and
              len(data.get("notes", [])) >= 5 and len(data.get("limitations", [])) >= 5,
              "metrics/runtime/environment/notes/limitations are present in committed results")
        md = md_path.read_text() if md_path.exists() else ""
        check("Manual algorithm selection" in md and "Combined autonomous research pipeline" in md and
              "autonomous_research_strategy_comparison.png" in md and
              "limitations" in md.lower() and "promotion" in md.lower(),
              "RESULTS.md summarizes required experiments, figures, promotion status and limitations")
    if arch_path.exists():
        archived = json.loads(arch_path.read_text())
        exp_arch = archived.get("experiments", [])
        arc_check = ee.Archive(arch_path)
        va = arc_check.verify_all()
        check(va["ok"] and len(exp_arch) >= 10 and
              all({"experiment_id", "source_commit", "algorithm_versions", "config", "dataset_ids",
                   "dataset_hashes", "resource_usage", "random_seed", "raw_measurements", "status"} <=
                  set(r.keys()) for r in exp_arch),
              "committed archive is integrity-verified and entries contain required reproduction fields",
              f"records={len(exp_arch)}")
        base_ids = {r.get("base_id", r.get("experiment_id")) for r in exp_arch}
        check(any(x in base_ids for x in ("test_cancel_resume",)) is False and
              any(x.startswith("prompt11_") for x in base_ids),
              "committed archive contains Prompt 11 experiments and no unit-test records")
    if report_path.exists():
        tex = report_path.read_text()
        import re as _re
        m_auth = _re.search(r"\\author\{\s*Henrique Lopes Rocha\s*\\\\\s*\\href\{https://hdlopesrocha\.github\.io/\}\{https://hdlopesrocha\.github\.io/\}\s*\}", tex)
        email_match = _re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", tex)
        check(m_auth is not None and "pdfauthor={Henrique Lopes Rocha}" in tex and email_match is None,
              "standalone report has required title/author block with author then URL on a new line, pdfauthor metadata and no email")
        check(m_auth is not None and tex.count("\\author{Henrique Lopes Rocha") == 1,
              "report title/author block appears once with author and URL on separate LaTeX lines")
        n_sections = sum(1 for l in tex.splitlines() if l.strip().startswith("\\section{"))
        low_tex = tex.lower()
        check(n_sections >= 16 and all(k in low_tex for k in (
            "manual selection", "automated parameter optimization", "evolutionary discovery",
            "grammar-based program synthesis", "neural-guided", "hybrid algorithm composition",
            "failure-informed", "cross-geometry transfer", "pareto", "combined autonomous")),
            "standalone report has >=16 sections covering all required study components",
            f"sections={n_sections}")
        check("autonomous_research_strategy_comparison" in tex and "autonomous_research_gpu_validation" in tex and
              "limitations" in tex.lower() and "reproducibility" in tex.lower(),
              "standalone report embeds measured figures and discusses limitations/reproducibility")
    # unified report integration
    unified_files = list((ROOT / "docs" / "report").rglob("*.tex"))
    unified_hit = any(
        ("unified/autonomous_research" in p.read_text()) or
        ("autonomous_sdf_research" in p.read_text()) or
        ("Autonomous SDF Research" in p.read_text())
        for p in unified_files if p != report_path)
    check(unified_hit, "unified report source references the standalone autonomous research report")

    # final production immutability
    inv_end = prom.production_inventory(ROOT)
    check(inv_end["aggregate_hash"] == inv_before["aggregate_hash"],
          "all tests leave production source, shaders and .sdfc files unchanged")

    print(f"\n{passed} passed, {failed} failed")
    if failures:
        print("Failures:", failures)
    shutil.rmtree(TMP, ignore_errors=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
