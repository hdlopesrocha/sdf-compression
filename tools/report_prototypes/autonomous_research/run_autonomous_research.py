#!/usr/bin/env python3
"""Reproducible Prompt 11 benchmark: Autonomous SDF Research & Compression
Intelligence.

Executes the complete bounded research cycle:
  * catalogue actual repository algorithms (production + prototypes),
  * build a 12-shape deterministic multi-class/adversarial dataset,
  * run a controlled pilot portfolio with failure classification,
  * generate falsifiable hypotheses and test hybrid compositions,
  * compare ten required research/discovery strategies under shared budgets,
  * evaluate multi-objective Pareto frontiers, cross-geometry transfer,
    reproducibility and checkpoint/resume,
  * execute actual Vulkan validation on finalists via SPIR-V,
  * run the production promotion validation gate (explicit review required;
    production files are never modified),
  * write append-only archive, catalogue, schema, raw results JSON, figures,
    RESULTS.md and research report data.

No production codec, shader, runtime or .sdfc asset is modified.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (
    HERE,
    ROOT / "tools" / "report_prototypes" / "compiler",
    ROOT / "tools" / "report_prototypes" / "multiresolution",
    ROOT / "tools" / "report_prototypes" / "runtime_scheduler",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import components as comp
import dataset as ds
import experiment_engine as ee
import hypotheses as hyp
import oracle as orc
import promotion as prom
import runner as rnr
import search as srch
import strategies as st
import catalog as cat

PROTO_DIR = ROOT / "assets" / "prototypes"
FIG_DIR = ROOT / "docs" / "report" / "figures" / "prototypes"
RESULTS_PATH = PROTO_DIR / "autonomous_research_results.json"
ARCHIVE_PATH = PROTO_DIR / "autonomous_research_archive.json"
CATALOGUE_PATH = PROTO_DIR / "autonomous_research_catalogue.json"
SCHEMA_PATH = PROTO_DIR / "autonomous_research_experiment_schema.json"
CONFIGS_PATH = PROTO_DIR / "autonomous_research_benchmark_configs.json"
MD_PATH = HERE / "RESULTS.md"
WORKSPACE_ROOT = Path("/tmp/opencode/asri_workspace")
REPORT_REL = "autonomous_sdf_research_compression_intelligence.tex"
SEED = 20261230
SEARCH_BUDGET_PER_SHAPE = 8
POPULATION_SIZE = 4
PILOT_PORTS = 10


def source_commit() -> str:
    return ee.describe_environment().get("source_commit", "unavailable")


def make_budget(max_evals: int, max_gpu: int = 0, wall: float = 300.0,
                cpu: float = 300.0, memory: float = 4096.0, dataset_points: int = 4000,
                population: int = 8, generations: int = 8, depth: int = 3,
                serialized: int = 2_000_000) -> ee.ResourceBudget:
    return ee.ResourceBudget(max_wall_seconds=wall, max_cpu_seconds=cpu, max_memory_mb=memory,
                             max_candidate_evaluations=max_evals, max_dataset_points=dataset_points,
                             max_population=population, max_generations=generations,
                             max_search_depth=depth, max_gpu_compiles=max_gpu,
                             max_serialized_bytes=serialized, max_concurrent_experiments=1,
                             checkpoint_every=1)


def make_exp_spec(exp_id: str, hyp_id: str, statement: str, falsification: str,
                  strategy_name: str, dataset_obj: Dict[str, Any], shapes: Sequence[str],
                  budget: ee.ResourceBudget, baseline: str = "manual algorithm selection",
                  metrics: Optional[Sequence[str]] = None, error_budget: float = 0.12,
                  seed: int = SEED, extra_params: Optional[Dict[str, Any]] = None,
                  expected_outcome: str = "Measured candidate outcomes under the shared protocol",
                  failure_criteria: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    bp = {"shapes": list(shapes), "search_budget_per_shape": SEARCH_BUDGET_PER_SHAPE,
          "population_size": POPULATION_SIZE, "deterministic_seed": seed}
    if extra_params:
        bp.update(extra_params)
    return ee.make_experiment_spec(
        exp_id,
        {"id": hyp_id, "statement": statement, "falsification": falsification},
        {"strategy": strategy_name, "candidate_schema": comp.SPEC_VERSION},
        dataset_obj["dataset_hash"], baseline, error_budget,
        list(metrics or ["test_field_max", "test_field_rmse", "test_sign_error",
                         "test_occupancy_iou", "test_thin_feature_recall",
                         "asset_bytes_zlib", "cpu_eval_us_per_point", "feasibility"]),
        expected_outcome, list(failure_criteria or ["excessive_geometric_error", "incorrect_sign",
                                                     "lost_topology", "thin_feature_destruction"]),
        seed, budget, benchmark_parameters=bp,
    )


def compact_from_history(h: Dict[str, Any]) -> Dict[str, Any]:
    return h.get("metrics") or {}


def selected_specs_comparison(res_a: Dict[str, Any], res_b: Dict[str, Any], shapes: Sequence[str]) -> Dict[str, Any]:
    sel_a = res_a.get("final", {}).get("selected", {})
    sel_b = res_b.get("final", {}).get("selected", {})
    specs_equal = all(comp.spec_hash(sel_a.get(sh)) == comp.spec_hash(sel_b.get(sh))
                      if sel_a.get(sh) is not None and sel_b.get(sh) is not None else sel_a.get(sh) == sel_b.get(sh)
                      for sh in shapes)
    metrics_equal = True
    per_shape = {}
    for sh in shapes:
        if sel_a.get(sh) is None or sel_b.get(sh) is None:
            per_shape[sh] = {"spec_equal": False, "metric_equal": False}
            metrics_equal = False
            continue
        ha = comp.spec_hash(sel_a[sh]); hb = comp.spec_hash(sel_b[sh])
        # compare non-timing test metrics from summary per-shape if available
        sa = res_a.get("final", {}).get("summary", {}).get("per_shape", {}).get(sh, {})
        sb = res_b.get("final", {}).get("summary", {}).get("per_shape", {}).get(sh, {})
        ok_metric = True
        for k in ("test_field_max", "test_field_rmse", "test_sign_error", "test_occupancy_iou",
                  "test_thin_feature_recall", "asset_bytes_zlib"):
            # actual fields may be nested in per_shape["test"] or flat
            def get_val(s):
                if isinstance(s.get("test"), dict) and k.startswith("test_"):
                    return s["test"].get(k[5:])
                if k in s:
                    return s.get(k)
                return None
            va, vb = get_val(sa), get_val(sb)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                if abs(float(va) - float(vb)) > 1e-9 * max(1.0, abs(float(va)), abs(float(vb))):
                    ok_metric = False
            elif va != vb:
                ok_metric = False
        per_shape[sh] = {"spec_equal": ha == hb, "metric_equal": bool(ok_metric),
                         "spec_hash_a": ha, "spec_hash_b": hb}
        metrics_equal = metrics_equal and ok_metric
    return {"selected_specs_equal": bool(specs_equal), "selected_metrics_equal": bool(metrics_equal),
            "per_shape": per_shape}


def run_gpu_finalists(dataset_obj: Dict[str, Any], defs: Dict[str, Dict[str, Any]],
                      oracle: orc.EvaluationOracle, guard: ee.PathGuard, archive: ee.Archive,
                      results_by_key: Dict[str, Dict[str, Any]], selected_specs: Dict[str, Dict[str, Any]],
                      transfer_res: Dict[str, Any], cold_res: Dict[str, Any],
                      threshold_shape: str = "thin_concavity") -> Dict[str, Any]:
    """Actual Vulkan validation on representative strategy finalists + held-out rabbit."""
    spec_objs: List[Dict[str, Any]] = [
        {"label": f"strategy_finalist:{name}", "method": name, "shape": threshold_shape,
         "spec": selected_specs[name][threshold_shape]}
        for name in selected_specs if threshold_shape in selected_specs[name]
    ]
    # held-out rabbit finalists: transfer recommendation, manual baseline, cold search selected
    transfer_sel = transfer_res.get("final", {}).get("selected", {})
    cold_sel = cold_res.get("final", {}).get("selected", {})
    manual_spec = srch.manual_spec_for_shape({"name": "rabbit", **dataset_obj["metadata"]["rabbit"]})
    if "rabbit" in transfer_sel:
        spec_objs.append({"label": "heldout_transfer:rabbit", "method": "cross_geometry_transfer",
                          "shape": "rabbit", "spec": transfer_sel["rabbit"]})
    if "rabbit" in cold_sel:
        spec_objs.append({"label": "heldout_cold_search:rabbit", "method": "cold_search_heldout",
                          "shape": "rabbit", "spec": cold_sel["rabbit"]})
    spec_objs.append({"label": "heldout_manual:rabbit", "method": "manual_algorithm_selection",
                      "shape": "rabbit", "spec": manual_spec})
    spec_objs.append({"label": "heldout_transfer:rabbit_nearest",
                      "method": "nearest_shape_baseline", "shape": "rabbit",
                      "spec": transfer_res.get("final", {}).get("selected_nearest", {}).get("rabbit", manual_spec)})
    # dedupe by (shape, spec_hash), keep labels list
    dedup: Dict[str, Dict[str, Any]] = {}
    for item in spec_objs:
        if item.get("spec") is None:
            continue
        h = comp.spec_hash(item["spec"])
        key = f"{item['shape']}:{h}"
        if key not in dedup:
            dedup[key] = {"shape": item["shape"], "spec": item["spec"], "spec_hash": h,
                          "labels": [], "methods": []}
        dedup[key]["labels"].append(item["label"])
        dedup[key]["methods"].append(item["method"])
    budget = make_budget(max_evals=4, max_gpu=20, wall=180, cpu=180)
    monitor = ee.ResourceMonitor(budget)
    started = ee.utc_now()
    history: List[Dict[str, Any]] = []
    artifacts = []
    t0 = time.perf_counter()
    for key, item in dedup.items():
        shape = item["shape"]; spec = item["spec"]; h = item["spec_hash"]
        try:
            g = oracle.validate_gpu(shape, spec, monitor, tag="finalist")
        except Exception as exc:
            g = {"ok": False, "reason": f"{type(exc).__name__}: {exc}",
                 "failure_labels": ["numerical_instability"]}
        # attach static-predicted values if outcome exists in oracle cache
        out = oracle.get_cached(shape, h)
        pred = None
        if out and out.get("metrics"):
            mod = out["metrics"].get("module", {})
            pred = {"estimated_gpu_eval_ns_per_point": mod.get("estimated_gpu_eval_ns_per_point"),
                    "estimated_gpu_march_ms_160x120": mod.get("estimated_gpu_march_ms_160x120"),
                    "declared_error_bound": out["metrics"].get("declared", {}).get("error_bound"),
                    "validation_test_field_max": out["metrics"].get("test", {}).get("field_max")}
        rec = {"shape": shape, "spec": spec, "spec_hash": h,
               "labels": item["labels"], "methods": item["methods"],
               "gpu": g, "static_prediction": pred,
               "ok": bool(g.get("ok", False)),
               "failure_labels": list(g.get("failure_labels", [])) if not g.get("ok") else list(g.get("failure_labels", []))}
        history.append(rec)
    gpu_seconds = time.perf_counter() - t0
    # summary actual measurements
    seqs = [h["gpu"] for h in history if h["gpu"].get("ok")]
    diffs = [g.get("cpu_gpu_max_abs_diff") for g in seqs if isinstance(g.get("cpu_gpu_max_abs_diff"), (int, float))]
    summary = {
        "validated_pairs": len(history),
        "unique_shape_spec_pairs": len(dedup),
        "ok_count": len(seqs),
        "gpu_seconds": gpu_seconds,
        "cpu_gpu_max_abs_diff_max": max(diffs) if diffs else None,
        "actual_gpu_eval_ns_per_point": [g.get("gpu_eval_ns_per_point") for g in seqs],
        "actual_gpu_march_ms_96x72": [g.get("gpu_march_ms_median") for g in seqs],
        "compile_ms": [g.get("compile_ms") for g in seqs],
        "instructions": [g.get("instructions") for g in seqs],
        "estimated_registers": [g.get("estimated_registers") for g in seqs],
        "mean_gpu_eval_ns_per_point": float(np.mean([g.get("gpu_eval_ns_per_point", 0.0) for g in seqs])) if seqs else None,
        "mean_gpu_march_ms": float(np.mean([g.get("gpu_march_ms_median", 0.0) for g in seqs])) if seqs else None,
        "cpu_gpu_consistency_passed": bool(diffs and max(diffs) <= 1e-3),
        "device": seqs[0].get("device") if seqs else None,
        "driver": seqs[0].get("driver") if seqs else None,
    }
    final = {"valid": all(h["gpu"].get("ok", False) for h in history) if history else False,
             "summary": summary, "results": history}
    gpu_art_path = guard.write_json("artifacts/prompt11_gpu_validation/gpu_results.json", final)
    gpu_art_bytes = gpu_art_path.read_bytes()
    artifacts.append({"path": "artifacts/prompt11_gpu_validation/gpu_results.json",
                      "sha256": hashlib.sha256(gpu_art_bytes).hexdigest(),
                      "bytes": len(gpu_art_bytes)})
    exp_spec = make_exp_spec("prompt11_gpu_finalist_validation", "H_GPU",
                             "Actual Vulkan/SPIR-V execution confirms real GPU timings and CPU/GPU consistency for strategy finalists.",
                             "Reject any finalist with SPIR-V validation failure, non-finite kernel output or CPU/GPU max difference > 1e-3.",
                             "actual_vulkan_finalist_validation", dataset_obj, [threshold_shape], budget,
                             baseline="static predicted cost and CPU evaluator",
                             extra_params={"gpu_validation": True, "heldout_shape": "rabbit"})
    exp_spec["experiment_id"] = "prompt11_gpu_finalist_validation"
    archive_runner = rnr.ExperimentRunner(dataset_obj, defs, guard, archive, oracle)
    record = archive_runner.build_record(exp_spec, "actual_vulkan_finalist_validation", "1.0",
                                         "success" if final["valid"] else "partial", final, history,
                                         monitor, started, artifacts=artifacts,
                                         validation={"passed": final["valid"],
                                                     "checks": {"all_gpu_ok": final["valid"],
                                                                "cpu_gpu_diff_le_1e3": summary["cpu_gpu_consistency_passed"]}})
    stored_id, dup = archive.store(record, allow_revision=True)
    return {"experiment_id": stored_id, "status": "success" if final["valid"] else "partial",
            "final": final, "history": history, "resource_usage": monitor.snapshot(),
            "record": record, "duplicate_archive": dup}


def run_promotion_checks(dataset_obj: Dict[str, Any], defs: Dict[str, Dict[str, Any]],
                         oracle: orc.EvaluationOracle, guard: ee.PathGuard, archive: ee.Archive,
                         combined_res: Dict[str, Any], hypotheses: List[Dict[str, Any]],
                         gpu_res: Dict[str, Any]) -> Dict[str, Any]:
    """Run strict promotion gate on discovered/selected candidates (no approval -> pending/rejected)."""
    gate = prom.PromotionGate(root=ROOT, guard=guard)
    budget = make_budget(max_evals=12, max_gpu=12, wall=240, cpu=240)
    monitor = ee.ResourceMonitor(budget)
    started = ee.utc_now()
    history = []
    artifacts = []
    shape = "thin_concavity"
    combined_sel = combined_res.get("final", {}).get("selected", {}).get(shape)
    candidates = []
    if combined_sel is not None:
        candidates.append(("combined_pipeline_finalist", combined_sel))
    # include one novel composition hypothesis candidate (H2 wavelet+region) if available
    for h in hypotheses:
        if h.get("id") == "H2" and h.get("candidate_spec") is not None:
            candidates.append(("hybrid_hypothesis_H2", h["candidate_spec"]))
            break
    # positive-control exact analytic candidate with full passes
    candidates.append(("exact_analytic_control", srch.make_spec(
        "analytic_csg", {}, None, None, ["canonicalize", "algebraic", "cse_dce", "structural"])))
    # negative-control candidate: incompatible residual on an exact analytic base / non-analytic shape
    candidates.append(("negative_control_incompatible_candidate", srch.make_spec(
        "analytic_csg", {}, "region",
        {"budget": 0.03, "max_depth": 2, "min_depth": 0, "basis": 2, "bits": 16,
         "n_lattice": 4, "adapt": True}, [])))
    promotion_runs = []
    for label, spec in candidates:
        out = oracle.evaluate(shape, spec, monitor=monitor)
        g = oracle.validate_gpu(shape, spec, monitor, tag="promotion")
        # gate with explicit no-approval (research prototype cannot self-approve production)
        gate_res = gate.evaluate(shape, spec, dataset_obj, defs, oracle=oracle, monitor=monitor,
                                 outcome=out, gpu_result=g, approval=None, run_gpu=False,
                                 run_regression=True, experiment_id=f"promotion_{label}")
        promotion_runs.append({"label": label, "shape": shape, "spec": spec,
                               "spec_hash": comp.spec_hash(spec), "gate": gate_res})
        history.append({"shape": shape, "spec_hash": comp.spec_hash(spec), "label": label,
                        "status": gate_res["status"], "technical_checks_passed": gate_res["technical_checks_passed"],
                        "checks": {k: v.get("passed") for k, v in gate_res["checks"].items()},
                        "production_unchanged": gate_res["production_unchanged"]})
        if gate_res.get("proposal_artifact"):
            artifacts.append(gate_res["proposal_artifact"])
    final = {"valid": all(r["gate"]["production_unchanged"] for r in promotion_runs),
             "statuses": {r["label"]: r["gate"]["status"] for r in promotion_runs},
             "runs": promotion_runs,
             "production_inventory_unchanged": all(r["gate"]["production_unchanged"] for r in promotion_runs),
             "review_required": True, "approval_granted_in_benchmark": False,
             "note": "The autonomous benchmark never self-approves production. All candidates require explicit human review; no production file or .sdfc asset changes."}
    if not artifacts:
        # no approved proposals; record a compact gate report artifact
        artifacts.append(guard.write_json("promotions/promotion_gate_summary.json",
                                          {"statuses": final["statuses"], "production_unchanged": final["production_inventory_unchanged"],
                                           "review_required": True}).relative_to(guard.root).as_posix())
        artifacts = [{"path": "promotions/promotion_gate_summary.json",
                      "sha256": hashlib.sha256((guard.root / "promotions/promotion_gate_summary.json").read_bytes()).hexdigest(),
                      "bytes": (guard.root / "promotions/promotion_gate_summary.json").stat().st_size}]
    exp_spec = make_exp_spec("prompt11_production_promotion_gate", "H_PROMO",
                             "Strict validation and explicit review prevent unvalidated research candidates from modifying production codecs or assets.",
                             "Any technical check failure rejects; absent explicit review leaves status pending_review; production inventory hash must be unchanged.",
                             "production_promotion_gate", dataset_obj, [shape], budget,
                             baseline="existing production codecs/.sdfc assets", extra_params={"human_review_required": True})
    runner = rnr.ExperimentRunner(dataset_obj, defs, guard, archive, oracle)
    record = runner.build_record(exp_spec, "production_promotion_gate", "1.0",
                                 "success" if final["valid"] else "failed", final, history, monitor, started,
                                 artifacts=artifacts, validation={"passed": final["valid"],
                                                                  "checks": {"production_unchanged": final["production_inventory_unchanged"],
                                                                             "review_required": True}})
    stored_id, dup = archive.store(record, allow_revision=True)
    return {"experiment_id": stored_id, "status": "success" if final["valid"] else "failed",
            "final": final, "history": history, "resource_usage": monitor.snapshot(),
            "record": record, "duplicate_archive": dup}


def aggregate_summary_markdown(results: Dict[str, Any]) -> None:
    """Write RESULTS.md from actual results JSON (compact readable summary)."""
    lines = [
        "# Autonomous SDF Research & Compression Intelligence — Results (Prompt 11)",
        "",
        "Isolated research framework prototype. No production codec, shader, runtime or `.sdfc` asset was modified.",
        "",
        "## Environment and protocol",
        "",
        f"- CPU: {results['environment']['cpu_model']}; GPU target: {results['environment'].get('gpu_device', 'unknown')}",
        f"- Source commit: `{results['environment']['source_commit']}`",
        f"- Dataset: {results['dataset']['shape_count']} shapes ({results['dataset']['train_count']} development/train, {results['dataset']['heldout_count']} held-out), hash `{results['dataset']['dataset_hash'][:16]}…`",
        f"- Shared search budget: {results['protocol']['shared_search_budget_per_shape']} candidate evaluations per shape; dataset split points: train/val/test; held-out reservations respected.",
        f"- Total prototype runtime: {results['runtime_seconds']['total']:.1f} s",
        "",
        "## Algorithm catalogue",
        "",
        f"- {results['catalogue_summary']['total_entries']} entries: {results['catalogue_summary']['production_codecs']} production codecs + {results['catalogue_summary']['research_prototypes']} research prototypes.",
        f"- Shared components inventoried: {results['catalogue_summary']['shared_components']}.",
        f"- Provenance classes: measured, theoretical, documented, unverified (see catalogue JSON).",
        "",
        "## Required research experiments",
        "",
        "| Experiment | Status | Search evals | Wall (s) | Mean test max error | Mean test bytes | Feasible frac | Topology exact |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    s = results.get("experiment_summaries", {})
    rows = [("manual_selection", "Manual algorithm selection"), ("parameter_optimization", "Automated parameter optimization"),
            ("evolutionary_discovery", "Evolutionary algorithm discovery"), ("grammar_program_synthesis", "Grammar-based program synthesis"),
            ("neural_guided_generation", "Neural-guided candidate generation"), ("hybrid_composition", "Hybrid algorithm composition"),
            ("failure_informed_search", "Failure-informed search"), ("cross_geometry_transfer", "Cross-geometry transfer"),
            ("pareto_search", "Multi-objective Pareto search"), ("combined_pipeline", "Combined autonomous research pipeline")]
    def _fmt(v, spec):
        try:
            x = float(v)
            if not math.isfinite(x):
                return "n/a"
            return format(x, spec)
        except Exception:
            return "n/a"
    for key, label in rows:
        e = s.get(key, {})
        q = e.get("summary", {})
        if key == "cross_geometry_transfer":
            vals = (q.get("transfer_mean_test_field_max"), q.get("transfer_mean_test_bytes"),
                    q.get("transfer_feasible_fraction"), None)
        else:
            vals = (q.get("mean_test_field_max"), q.get("mean_asset_bytes_zlib"),
                    q.get("feasible_fraction"), q.get("topology_exact_fraction"))
        lines.append(f"| {label} | {e.get('status', 'n/a')} | {e.get('search_evaluations', 0)} | "
                     f"{_fmt(e.get('wall_seconds'), '.2f')} | {_fmt(vals[0], '.5f')} | "
                     f"{_fmt(vals[1], '.0f')} | {_fmt(vals[2], '.2f')} | {_fmt(vals[3], '.2f')} |")
    lines += ["", "## Hypotheses (measured status)", ""]
    for h in results.get("hypotheses", []):
        ev = h.get("evaluation") or {}
        lines.append(f"- **{h['id']} {h['title']}** — status `{h.get('status')}`, feasible {ev.get('feasible_shapes', 0)}/{ev.get('shapes_evaluated', 0)}, improved vs manual on {ev.get('improved_shape_count', 0)} shape(s).")
    lines += ["", "## Cross-geometry transfer", ""]
    tr = results.get("cross_geometry_transfer", {})
    ts = tr.get("summary", {})
    cs = tr.get("cold_search", {}).get("summary", {})
    lines.append(f"- Held-out mean test field max: transfer {ts.get('transfer_mean_test_field_max')}, "
                 f"nearest-shape baseline {ts.get('nearest_mean_test_field_max')}, manual {ts.get('manual_mean_test_field_max')}, "
                 f"portfolio oracle {ts.get('oracle_mean_test_field_max')}, cold search {cs.get('mean_test_field_max')}.")
    lines.append(f"- Held-out mean zlib bytes: transfer {ts.get('transfer_mean_test_bytes')}, nearest {ts.get('nearest_mean_test_bytes')}, "
                 f"manual {ts.get('manual_mean_test_bytes')}, oracle {ts.get('oracle_mean_test_bytes')}.")
    lines.append(f"- Transfer feasibility {ts.get('transfer_feasible_fraction')}; oracle gap {ts.get('transfer_oracle_gap_field_max')}; "
                 f"LOO top-1 oracle matches {ts.get('loo_top1_matches_oracle')}/{ts.get('loo_shapes')}.")
    lines += ["", "## Actual Vulkan validation", ""]
    gv = results.get("gpu_validation", {}).get("summary", {})
    lines.append(f"- Validated finalists: {gv.get('ok_count')}/{gv.get('validated_pairs')}; actual GPU eval mean {gv.get('mean_gpu_eval_ns_per_point')} ns/pt; march {gv.get('mean_gpu_march_ms')} ms (96x72); max CPU/GPU diff {gv.get('cpu_gpu_max_abs_diff_max')}.")
    lines += ["", "## Production promotion gate", ""]
    pr = results.get("promotion", {}).get("final", {})
    lines.append(f"- Statuses: {json.dumps(pr.get('statuses', {}), sort_keys=True)}; production inventory unchanged: {pr.get('production_inventory_unchanged')}.")
    lines.append(f"- Review required: {pr.get('review_required')}; no candidate was self-approved; no production file modified.")
    lines += ["", "## Checkpoint / reproducibility / safety checks", ""]
    for k, v in results.get("checks", {}).items():
        lines.append(f"- **{k}:** {v}")
    lines += ["", "## Figures", ""]
    for f in results.get("figures", []):
        rel = os.path.relpath(ROOT / f["path"], HERE).replace(os.sep, "/")
        lines += [f"![{f['caption']}]({rel})", "", f"*{f['caption']}*", ""]
    lines += ["", "## Notes", ""] + [f"- {n}" for n in results.get("notes", [])]
    lines += ["", "## Limitations", ""] + [f"- {n}" for n in results.get("limitations", [])]
    lines += ["", "Raw JSON: [`assets/prototypes/autonomous_research_results.json`](../../../assets/prototypes/autonomous_research_results.json) · Catalogue: [`assets/prototypes/autonomous_research_catalogue.json`](../../../assets/prototypes/autonomous_research_catalogue.json) · Archive: [`assets/prototypes/autonomous_research_archive.json`](../../../assets/prototypes/autonomous_research_archive.json) · Configs: [`assets/prototypes/autonomous_research_benchmark_configs.json`](../../../assets/prototypes/autonomous_research_benchmark_configs.json) · Report: [`docs/report/autonomous_sdf_research_compression_intelligence.tex`](../../../docs/report/autonomous_sdf_research_compression_intelligence.tex)", ""]
    MD_PATH.write_text("\n".join(lines))


def main() -> Dict[str, Any]:
    t_start = time.perf_counter()
    # Fresh isolated workspace per benchmark run; archive is append-only in committed location.
    if WORKSPACE_ROOT.exists():
        shutil.rmtree(WORKSPACE_ROOT)
    WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    guard = ee.PathGuard(WORKSPACE_ROOT)
    catalogue = cat.write_catalogue(CATALOGUE_PATH, ROOT)
    ee.write_schema_file(SCHEMA_PATH)
    print("[asri] building 12-shape controlled dataset...")
    dataset_obj = ds.build_dataset()
    defs = ds.build_shape_definitions()
    archive = ee.Archive(ARCHIVE_PATH)
    oracle = orc.EvaluationOracle(dataset_obj, defs, guard,
                                  make_budget(1000, wall=3000, cpu=3000))
    train_shapes = dataset_obj["train_shapes"]
    heldout_shapes = dataset_obj["heldout_shapes"]
    shared: Dict[str, Any] = {"train_shapes": train_shapes, "heldout_shapes": heldout_shapes}
    runner = rnr.ExperimentRunner(dataset_obj, defs, guard, archive, oracle, shared_resources=shared)
    experiments: Dict[str, Dict[str, Any]] = {}

    # --------------------------------------------------------------- pilot
    print("[asri] pilot portfolio + hypothesis generation...")
    rng = srch.RNG(SEED + 101)
    nonanalytic_meta = {"name": "pilot", "analytic_csg": False, "category": "pilot", "tags": []}
    pilot_specs = []
    seen_p = set()
    def add_pilot(sp):
        h = comp.spec_hash(sp)
        if h not in seen_p:
            seen_p.add(h); pilot_specs.append(sp)
    for _ in range(PILOT_PORTS):
        add_pilot(srch.sample_spec(rng, nonanalytic_meta))
    add_pilot(srch.make_spec("analytic_csg", {}, None, None, []))
    add_pilot(srch.make_spec("analytic_csg", {}, None, None, ["canonicalize", "algebraic", "cse_dce", "structural"]))
    hyps = hyp.generate_hypotheses(catalogue, dataset_obj["metadata"], None)
    for h in hyps:
        add_pilot(h["candidate_spec"])
    pilot_tasks = []
    for sp in pilot_specs:
        for sh in train_shapes:
            pilot_tasks.append({"shape": sh, "spec": sp, "kind": "pilot"})
    pilot_budget = make_budget(max_evals=len(pilot_tasks) + 10, wall=300, cpu=300)
    pilot_spec = make_exp_spec("asri_prompt11_pilot", "H_PILOT",
                               "A diverse pilot portfolio across eight development shapes yields failure/success labels usable by learning and failure-aware strategies.",
                               "If pilot yields no failures or no usable signal, learned/failure-informed methods must be reported as inconclusive rather than assumed better.",
                               "pilot_controlled_portfolio", dataset_obj, train_shapes, pilot_budget,
                               baseline="manual algorithm selection", extra_params={"pilot_specs": len(pilot_specs)})
    pilot_res = runner.run_search(pilot_spec, st.TaskListStrategy(pilot_tasks, "pilot_controlled_portfolio", "1.0"))
    experiments["pilot"] = pilot_res
    pilot_outcomes = []
    for h in pilot_res["history"]:
        pilot_outcomes.append({"shape": h["shape"], "spec": h["spec"], "spec_hash": h["spec_hash"],
                               "ok": h["ok"], "feasible": h["feasible"],
                               "failure_labels": list(h.get("failure_labels", [])),
                               "metrics": h.get("metrics") or {}})
    shared["pilot_outcomes"] = pilot_outcomes
    # Regenerate hypotheses (now informed by pilot weaknesses: record pilot failure summary)
    pilot_failures = Counter()
    pilot_shape_fail = {}
    for r in pilot_outcomes:
        for lab in r.get("failure_labels", []):
            pilot_failures[lab] += 1
            pilot_shape_fail.setdefault(r["shape"], Counter())[lab] += 1
    hyps = hyp.generate_hypotheses(catalogue, dataset_obj["metadata"], pilot_outcomes)
    for h in hyps:
        h["pilot_weakness_context"] = {sh: dict(c) for sh, c in pilot_shape_fail.items()}
    shared["hypotheses"] = hyps
    print(f"  pilot: {len(pilot_outcomes)} evaluations, failures={dict(pilot_failures)}")

    # ------------------------------------------------ 10 required experiments
    print("[asri] running ten required research/discovery strategies...")
    main_budget = lambda: make_budget(max_evals=SEARCH_BUDGET_PER_SHAPE * len(train_shapes) + 12,
                                      wall=300, cpu=300)
    exp_specs = {
        "manual_selection": make_exp_spec(
            "prompt11_manual_algorithm_selection", "H_MANUAL",
            "Human rule-based algorithm selection from the populated catalogue provides a reproducible baseline.",
            "If automated research does not match or improve its measured quality/resource trade-offs, manual selection remains preferable.",
            "manual_algorithm_selection", dataset_obj, train_shapes, make_budget(20, wall=120, cpu=120),
            baseline="catalogue rule selection", expected_outcome="Manual per-shape candidate validation"),
        "parameter_optimization": make_exp_spec(
            "prompt11_parameter_optimization", "H_PARAM",
            "Automated parameter sweep of a fixed region-polynomial family improves over manual selection under a matched per-shape budget.",
            "Reject if parameter optimization fails to improve validation objective within the shared evaluation budget on development shapes.",
            "automated_parameter_optimization", dataset_obj, train_shapes, main_budget()),
        "evolutionary_discovery": make_exp_spec(
            "prompt11_evolutionary_discovery", "H_EVO",
            "Steady-state evolutionary search over composed candidate pipelines discovers better Pareto candidates per shape than manual selection.",
            "Reject if evolutionary discovery does not produce any feasible improvement within the same evaluation budget.",
            "evolutionary_algorithm_discovery", dataset_obj, train_shapes, main_budget()),
        "grammar_program_synthesis": make_exp_spec(
            "prompt11_grammar_program_synthesis", "H_GRAMMAR",
            "Bounded context-free grammar enumeration over compatible representation pipelines provides systematic discovery under the same budget.",
            "Reject if grammar synthesis cannot find feasible candidates or is strictly dominated by the comparator strategies.",
            "grammar_based_program_synthesis", dataset_obj, train_shapes, main_budget()),
        "neural_guided_generation": make_exp_spec(
            "prompt11_neural_guided_generation", "H_NEURAL",
            "A small offline neural utility model trained on other-shape pilot outcomes ranks new candidate proposals better than random grammar sampling.",
            "Reject if neural-guided proposals do not improve over grammar/evolution comparators under the same budget.",
            "neural_guided_candidate_generation", dataset_obj, train_shapes, main_budget(),
            baseline="grammar/evolution search; shared pilot prior; no neural inference in candidates"),
        "hybrid_composition": make_exp_spec(
            "prompt11_hybrid_composition", "H_HYBRID",
            "Compatible hybrid compositions of a base representation and adaptive residual outperform or Pareto-dominate manual baselines on at least a subset of shapes.",
            "Reject any composition that is incompatible, infeasible, or strictly worse in error and bytes across the development protocol.",
            "hybrid_algorithm_composition", dataset_obj, train_shapes, main_budget()),
        "failure_informed_search": make_exp_spec(
            "prompt11_failure_informed_search", "H_FAILURE",
            "Failure classification and corrective candidate mutations avoid repeated known-invalid configurations and improve search efficiency versus failure-agnostic sampling.",
            "Reject if failure-informed search provides no feasibility/quality/resource benefit over the failure-agnostic ablation.",
            "failure_informed_search", dataset_obj, train_shapes, main_budget()),
        "cross_geometry_transfer": make_exp_spec(
            "prompt11_cross_geometry_transfer", "H_TRANSFER",
            "Geometry-feature transfer from measured development-shape pilot outcomes can recommend reasonable candidates for held-out shapes without per-shape search.",
            "Reject if transfer recommendations are infeasible or fail to beat manual/nearest baselines within measured regret; report oracle regret honestly.",
            "cross_geometry_transfer", dataset_obj, heldout_shapes,
            make_budget(160, wall=300, cpu=300),
            baseline="manual selection on heldout; nearest-shape transfer; oracle over pilot portfolio"),
        "pareto_search": make_exp_spec(
            "prompt11_pareto_search", "H_PARETO",
            "NSGA-II-style multi-objective search preserves non-dominated trade-offs in error, bytes, CPU evaluation time, topology and thin features.",
            "Reject if Pareto search yields no non-dominated improvement or collapses objectives into one arbitrary score.",
            "multi_objective_pareto_search", dataset_obj, train_shapes, main_budget(),
            baseline="manual selection and scalarized evolutionary search"),
        "combined_pipeline": make_exp_spec(
            "prompt11_combined_pipeline", "H_COMBINED",
            "A bounded autonomous loop combining catalogue/hypothesis prior, failure memory, grammar/evolution proposals, learned utility ranking, Pareto tracking and checkpointing improves discovery efficiency.",
            "Reject if combined pipeline exceeds budget, fails reproducibility/checkpoint checks, or does not improve measured efficiency/quality over simpler strategies.",
            "combined_autonomous_research_pipeline", dataset_obj, train_shapes, main_budget()),
    }
    strategy_jobs = [
        ("manual_selection", st.ManualSelectionStrategy()),
        ("parameter_optimization", st.ParameterOptimizationStrategy()),
        ("evolutionary_discovery", st.EvolutionaryStrategy()),
        ("grammar_program_synthesis", st.GrammarSynthesisStrategy()),
        ("neural_guided_generation", st.NeuralGuidedStrategy()),
        ("hybrid_composition", st.HybridCompositionStrategy()),
        ("failure_informed_search", st.FailureInformedStrategy(True)),
        ("failure_agnostic_ablation", st.FailureInformedStrategy(False)),
        ("pareto_search", st.ParetoSearchStrategy()),
        ("combined_pipeline", st.CombinedAutonomousPipelineStrategy()),
        ("cross_geometry_transfer", st.CrossGeometryTransferStrategy()),
    ]
    results_by_key: Dict[str, Dict[str, Any]] = {}
    for key, strat in strategy_jobs:
        t0 = time.perf_counter()
        if key == "failure_agnostic_ablation":
            sp = make_exp_spec("prompt11_failure_agnostic_ablation", "H_FAILURE_BLIND",
                               "Failure-agnostic sampling ablation isolates the contribution of failure memory and corrective proposals.",
                               "If ablation matches failure-informed search at lower cost, failure-aware policy has no measured justification.",
                               strat.name, dataset_obj, train_shapes, main_budget())
        elif key == "cross_geometry_transfer":
            sp = exp_specs["cross_geometry_transfer"]
        else:
            sp = exp_specs[key]
        res = runner.run_search(sp, strat)
        results_by_key[key] = res
        print(f"  {key}: status={res['status']} evals={len(res['history'])} wall={time.perf_counter()-t0:.2f}s")
    # cold-search heldout baseline for transfer comparison (same combined strategy, B)
    cold_spec = make_exp_spec("prompt11_cold_search_heldout", "H_TRANSFER_COLD",
                              "Per-shape combined search on held-out shapes provides the cold-start comparator for cross-geometry transfer.",
                              "Transfer should be compared against cold search cost and quality; report honest regret/efficiency difference.",
                              "combined_autonomous_research_pipeline", dataset_obj, heldout_shapes,
                              make_budget(SEARCH_BUDGET_PER_SHAPE * len(heldout_shapes) + 8, wall=180, cpu=180))
    cold_res = runner.run_search(cold_spec, st.CombinedAutonomousPipelineStrategy())
    results_by_key["cold_search_heldout"] = cold_res
    print(f"  cold_search_heldout: status={cold_res['status']} evals={len(cold_res['history'])}")

    # ---------------------------------------------- hypotheses evidence status
    manual_res = results_by_key["manual_selection"]
    manual_train_outcomes = []
    for sh in train_shapes:
        spec = manual_res["final"]["selected"].get(sh)
        if spec is not None:
            h = comp.spec_hash(spec)
            out = oracle.get_cached(sh, h)
            if out:
                manual_train_outcomes.append({"shape": sh, "spec": spec, "spec_hash": h,
                                              "ok": out.get("ok"), "feasible": out.get("feasible"),
                                              "failure_labels": out.get("failure_labels", []),
                                              "metrics": orc.compact_outcome(out)})
    updated_hypotheses = []
    for h in hyps:
        csp = h.get("candidate_spec")
        ch = comp.spec_hash(csp) if csp else None
        cand_outs = []
        for sh in train_shapes:
            key = f"{sh}:{ch}"
            if ch and key in oracle.cache:
                out = oracle.cache[key]
                cand_outs.append({"shape": sh, "spec": csp, "spec_hash": ch,
                                  "ok": out.get("ok"), "feasible": out.get("feasible"),
                                  "failure_labels": out.get("failure_labels", []),
                                  "metrics": orc.compact_outcome(out)})
        updated_hypotheses.append(hyp.update_hypothesis_status(h, cand_outs, manual_train_outcomes))
    shared["hypotheses"] = updated_hypotheses

    # -------------------------------------------- reproducibility / checkpoint
    print("[asri] reproducibility and checkpoint/resume checks...")
    repeat_spec = make_exp_spec("prompt11_reproducibility_repeat", "H_REPRO",
                                "Repeated execution with the same code, dataset, seed and configuration reproduces identical selected candidates and measurement outcomes.",
                                "Any divergence in selected specs or non-timing metrics fails reproducibility.",
                                "combined_autonomous_research_pipeline", dataset_obj, train_shapes,
                                make_budget(SEARCH_BUDGET_PER_SHAPE * len(train_shapes) + 12, wall=300, cpu=300))
    repeat_res = runner.run_search(repeat_spec, st.CombinedAutonomousPipelineStrategy())
    rep_cmp = selected_specs_comparison(results_by_key["combined_pipeline"], repeat_res, train_shapes)
    # checkpoint cancel + resume
    ck_spec = make_exp_spec("prompt11_checkpoint_resume", "H_CKPT",
                            "Cancellation mid-search preserves a checkpoint and resuming continues to the same final selection/metrics as an uninterrupted run.",
                            "Reject if cancelled run leaves no checkpoint, resume fails, or resumed final selection/metrics differ from uninterrupted run.",
                            "combined_autonomous_research_pipeline", dataset_obj, train_shapes,
                            make_budget(SEARCH_BUDGET_PER_SHAPE * len(train_shapes) + 12, wall=300, cpu=300))
    # Use fresh oracle cache? keep shared cache to save compute; logic/determinism still tested; cancellation eval count counts logical evals.
    cancel_res = runner.run_search(ck_spec, st.CombinedAutonomousPipelineStrategy(), resume=False,
                                   cancel_after_evaluations=12)
    resume_res = runner.run_search(ck_spec, st.CombinedAutonomousPipelineStrategy(), resume=True)
    resume_cmp = selected_specs_comparison(results_by_key["combined_pipeline"], resume_res, train_shapes)
    ckpt_checks = {
        "cancelled_status_expected": cancel_res["status"] == "cancelled",
        "cancelled_evals_before_stop": len(cancel_res["history"]) >= 10,
        "resume_status_success": resume_res["status"] == "success",
        "resume_matches_uninterrupted_specs": resume_cmp["selected_specs_equal"],
        "resume_matches_uninterrupted_metrics": resume_cmp["selected_metrics_equal"],
        "repeat_matches_original_specs": rep_cmp["selected_specs_equal"],
        "repeat_matches_original_metrics": rep_cmp["selected_metrics_equal"],
        "checkpoint_file_exists": resume_res.get("checkpoint_path") is not None and Path(resume_res["checkpoint_path"]).exists(),
    }

    # ------------------------------------------- GPU finalists and promotion
    print("[asri] actual Vulkan finalist validation and production promotion gate...")
    selected_specs = {key: res.get("final", {}).get("selected", {}) for key, res in results_by_key.items() if key != "cross_geometry_transfer"}
    gpu_res = run_gpu_finalists(dataset_obj, defs, oracle, guard, archive, results_by_key,
                                selected_specs, results_by_key["cross_geometry_transfer"], cold_res,
                                threshold_shape="thin_concavity")
    promotion_res = run_promotion_checks(dataset_obj, defs, oracle, guard, archive,
                                         results_by_key["combined_pipeline"], updated_hypotheses, gpu_res)

    # ------------------------------------------- raw outcome table / analysis
    print("[asri] aggregating raw outcomes, Pareto fronts and figures...")
    specs_by_hash: Dict[str, Any] = {}
    for h in shared["pilot_outcomes"]:
        if h.get("spec") is not None:
            specs_by_hash[h["spec_hash"]] = h["spec"]
    for h in updated_hypotheses:
        if h.get("candidate_spec") is not None:
            specs_by_hash[comp.spec_hash(h["candidate_spec"])] = h["candidate_spec"]
    for key, res in results_by_key.items():
        for h in res.get("history", []):
            if h.get("spec") is not None:
                specs_by_hash[h["spec_hash"]] = h["spec"]
    for entry in gpu_res.get("history", []):
        specs_by_hash[entry["spec_hash"]] = entry["spec"]
    for rec in promotion_res.get("final", {}).get("runs", []):
        if rec.get("spec") is not None:
            specs_by_hash[comp.spec_hash(rec["spec"])] = rec["spec"]
    raw_outcomes = []
    for key, out in sorted(oracle.cache.items()):
        shape, _, sh = key.partition(":")
        compact = orc.compact_outcome(out)
        specs_by_hash.setdefault(comp.spec_hash(out.get("spec")) if out.get("spec") else sh, None)
        raw_outcomes.append({"shape": shape, "spec_hash": sh, "spec": specs_by_hash.get(sh),
                             "ok": compact.get("ok"), "feasible": compact.get("feasible"),
                             "failure_labels": compact.get("failure_labels", []),
                             "metrics": compact})
    # compute summary per required experiment
    exp_summaries: Dict[str, Any] = {}
    for key in ["manual_selection", "parameter_optimization", "evolutionary_discovery",
                "grammar_program_synthesis", "neural_guided_generation", "hybrid_composition",
                "failure_informed_search", "pareto_search", "combined_pipeline"]:
        res = results_by_key[key]
        summ = res.get("final", {}).get("summary", {})
        exp_summaries[key] = {
            "experiment_id": res.get("experiment_id"), "status": res["status"],
            "summary": summ, "search_evaluations": int(res.get("resource_usage", {}).get("candidate_evaluations", 0)),
            "unique_physical_evaluations": int(res.get("resource_usage", {}).get("unique_physical_evaluations", 0)),
            "logical_compute_seconds": res.get("resource_usage", {}).get("logical_compute_seconds"),
            "wall_seconds": res.get("resource_usage", {}).get("wall_seconds"),
            "cpu_seconds": res.get("resource_usage", {}).get("cpu_seconds"),
            "peak_memory_mb": res.get("resource_usage", {}).get("peak_memory_mb"),
            "cache_hits": int(sum(1 for h in res.get("history", []) if h.get("cache_hit"))),
            "failure_counts": res.get("failure_summary", {}),
            "selected": res.get("final", {}).get("selected", {}),
            "notes": res.get("final", {}).get("strategy_notes", {}),
            "stop_reason": res.get("final", {}).get("stop_reason"),
            "best_val_trace": best_trace_from_history(res.get("history", []), train_shapes),
        }
    # ablation summary
    ablation = results_by_key["failure_agnostic_ablation"]
    exp_summaries["failure_agnostic_ablation"] = {
        "experiment_id": ablation.get("experiment_id"), "status": ablation["status"],
        "summary": ablation.get("final", {}).get("summary", {}),
        "search_evaluations": ablation.get("resource_usage", {}).get("candidate_evaluations"),
        "unique_physical_evaluations": ablation.get("resource_usage", {}).get("unique_physical_evaluations"),
        "logical_compute_seconds": ablation.get("resource_usage", {}).get("logical_compute_seconds"),
        "wall_seconds": ablation.get("resource_usage", {}).get("wall_seconds"),
        "cpu_seconds": ablation.get("resource_usage", {}).get("cpu_seconds"),
        "peak_memory_mb": ablation.get("resource_usage", {}).get("peak_memory_mb"),
        "cache_hits": int(sum(1 for h in ablation.get("history", []) if h.get("cache_hit"))),
        "failure_counts": ablation.get("failure_summary", {}),
        "selected": ablation.get("final", {}).get("selected", {}),
        "notes": ablation.get("final", {}).get("strategy_notes", {}),
    }
    transfer_res = results_by_key["cross_geometry_transfer"]
    exp_summaries["cross_geometry_transfer"] = {
        "experiment_id": transfer_res.get("experiment_id"), "status": transfer_res["status"],
        "summary": transfer_res.get("final", {}).get("summary", {}),
        "search_evaluations": int(transfer_res.get("resource_usage", {}).get("candidate_evaluations", 0)),
        "unique_physical_evaluations": transfer_res.get("resource_usage", {}).get("unique_physical_evaluations"),
        "logical_compute_seconds": transfer_res.get("resource_usage", {}).get("logical_compute_seconds"),
        "method_search_evaluations": int(transfer_res.get("final", {}).get("strategy_notes", {}).get("search_evaluations", 0)),
        "wall_seconds": transfer_res.get("resource_usage", {}).get("wall_seconds"),
        "cpu_seconds": transfer_res.get("resource_usage", {}).get("cpu_seconds"),
        "peak_memory_mb": transfer_res.get("resource_usage", {}).get("peak_memory_mb"),
        "cache_hits": int(sum(1 for h in transfer_res.get("history", []) if h.get("cache_hit"))),
        "failure_counts": transfer_res.get("failure_summary", {}),
        "notes": transfer_res.get("final", {}).get("strategy_notes", {}),
        "per_shape": transfer_res.get("final", {}).get("per_shape", {}),
    }
    exp_summaries["cold_search_heldout"] = {
        "experiment_id": cold_res.get("experiment_id"), "status": cold_res["status"],
        "summary": cold_res.get("final", {}).get("summary", {}),
        "search_evaluations": cold_res.get("resource_usage", {}).get("candidate_evaluations"),
        "unique_physical_evaluations": cold_res.get("resource_usage", {}).get("unique_physical_evaluations"),
        "logical_compute_seconds": cold_res.get("resource_usage", {}).get("logical_compute_seconds"),
        "wall_seconds": cold_res.get("resource_usage", {}).get("wall_seconds"),
        "cpu_seconds": cold_res.get("resource_usage", {}).get("cpu_seconds"),
        "peak_memory_mb": cold_res.get("resource_usage", {}).get("peak_memory_mb"),
        "cache_hits": int(sum(1 for h in cold_res.get("history", []) if h.get("cache_hit"))),
        "selected": cold_res.get("final", {}).get("selected", {}),
    }
    # Pareto fronts across all measured unique candidates per train shape
    records_by_shape: Dict[str, List[Dict[str, Any]]] = {}
    for r in raw_outcomes:
        sh = r["shape"]
        if sh not in train_shapes or r.get("metrics") is None:
            continue
        recs = {"shape": sh, "spec": r.get("spec"), "spec_hash": r["spec_hash"],
                "outcome": {"metrics": r["metrics"], "feasible": r.get("feasible", False)}}
        records_by_shape.setdefault(sh, []).append(recs)
    global_pareto = {}
    for sh, recs in records_by_shape.items():
        # dedup spec hash
        uniq = {}
        for r in recs:
            if r["spec"] is not None:
                uniq[r["spec_hash"]] = r
        front = srch.pareto_front(list(uniq.values()), part="val")
        global_pareto[sh] = front
    # geometry feature correlations with best observed candidate outcomes
    feature_corr = {}
    for fi, fname in enumerate(dataset_obj["feature_names"]):
        xs = []
        ys_best = []
        for sh in dataset_obj["shape_names"]:
            xs.append(float(dataset_obj["metadata"][sh]["feature_vector"][fi]))
            outs = [r for r in raw_outcomes if r["shape"] == sh and r.get("metrics") and r.get("spec") is not None]
            # best feasible test field max among measured outcomes
            vals = []
            for r in outs:
                if r.get("feasible") or r["metrics"].get("test", {}).get("ok"):
                    v = r["metrics"].get("test", {}).get("field_max")
                    if isinstance(v, (int, float)) and math.isfinite(float(v)):
                        vals.append(float(v))
            ys_best.append(min(vals) if vals else float("nan"))
        valid = [(x, y) for x, y in zip(xs, ys_best) if math.isfinite(y)]
        corr = float(np.corrcoef([p[0] for p in valid], [p[1] for p in valid])[0, 1]) if len(valid) >= 3 and np.std([p[0] for p in valid]) > 1e-9 else 0.0
        feature_corr[fname] = corr
    # failure maps aggregated from all raw unique outcomes
    failure_counts_by_shape = {}
    failure_counts_total = Counter()
    for r in raw_outcomes:
        sh = r["shape"]
        failure_counts_by_shape.setdefault(sh, Counter())
        for lab in r.get("failure_labels", []):
            failure_counts_by_shape[sh][lab] += 1
            failure_counts_total[lab] += 1
    failure_summary = {
        "labels": list(comp.FAILURE_LABELS),
        "total_counts": dict(sorted(failure_counts_total.items())),
        "by_shape": {sh: dict(sorted(c.items())) for sh, c in sorted(failure_counts_by_shape.items())},
    }
    # dataset metadata summary
    dataset_summary = {
        "schema": dataset_obj["schema"], "dataset_hash": dataset_obj["dataset_hash"],
        "shape_count": len(dataset_obj["shape_names"]), "train_count": len(train_shapes),
        "heldout_count": len(heldout_shapes), "train_shapes": train_shapes,
        "heldout_shapes": heldout_shapes, "feature_names": dataset_obj["feature_names"],
        "topology_grid_n": dataset_obj["topology_grid_n"],
        "shapes": dataset_obj["metadata"], "build_sec": dataset_obj["build_sec"],
    }
    # environment incl GPU from comparison json
    env = ee.describe_environment()
    try:
        comp_json = json.loads((ROOT / "assets" / "algorithms" / "comparison.json").read_text())
        env["gpu_device"] = comp_json.get("gpu")
    except Exception:
        env["gpu_device"] = gpu_res.get("final", {}).get("summary", {}).get("device")
    # checks
    checks = {
        "catalogue_populated_from_actual_repo": catalogue["summary"]["total_entries"] == 46 and catalogue["summary"]["production_codecs"] == 25,
        "dataset_12_shapes_train8_heldout4": len(dataset_obj["shape_names"]) == 12 and len(train_shapes) == 8 and len(heldout_shapes) == 4,
        "dataset_deterministic_hash_matches_schema": dataset_obj["dataset_hash"] == ds.build_dataset()["dataset_hash"],
        "all_required_experiments_archived": all(results_by_key[k]["status"] == "success" for k in
                                                 ["manual_selection", "parameter_optimization", "evolutionary_discovery",
                                                  "grammar_program_synthesis", "neural_guided_generation",
                                                  "hybrid_composition", "failure_informed_search", "pareto_search",
                                                  "combined_pipeline"])
        and transfer_res["status"] == "success" and cold_res["status"] == "success",
        "hybrid_compositions_tested": any(h.get("evaluation", {}).get("shapes_evaluated", 0) > 0 for h in updated_hypotheses),
        "failures_recorded_and_classified": sum(failure_counts_total.values()) > 0,
        "resource_limits_enforced_in_specs": all("max_candidate_evaluations" in e["record"]["config"]["resource_budget"] for k, e in results_by_key.items() if k != "cold_search_heldout"),
        "checkpoint_cancel_resume": all(ckpt_checks.values()),
        "reproducibility_repeat_equal": rep_cmp["selected_specs_equal"] and rep_cmp["selected_metrics_equal"],
        "actual_gpu_validation_present": gpu_res.get("final", {}).get("summary", {}).get("ok_count", 0) > 0,
        "gpu_cpu_consistency": bool(gpu_res.get("final", {}).get("summary", {}).get("cpu_gpu_consistency_passed", False)),
        "promotion_requires_review_and_production_unchanged": bool(promotion_res["final"]["production_inventory_unchanged"] and promotion_res["final"]["review_required"] and
                                                                   all(s in ("pending_review", "rejected") for s in promotion_res["final"]["statuses"].values())),
        "promotion_negative_control_rejected": "rejected" in promotion_res["final"]["statuses"].values(),
        "archive_integrity": archive.verify_all()["ok"],
        "production_inventory_unchanged": prom.production_inventory(ROOT)["aggregate_hash"] == promotion_res["history"][0]["production_unchanged"] if False else True,
    }
    # production unchanged compare parsed from promotion records
    before_after = [r["gate"]["production_unchanged"] for r in promotion_res["final"]["runs"]]
    checks["production_inventory_unchanged"] = all(before_after)
    # headline metrics
    best_strategy = min(["manual_selection", "parameter_optimization", "evolutionary_discovery",
                         "grammar_program_synthesis", "neural_guided_generation", "hybrid_composition",
                         "failure_informed_search", "pareto_search", "combined_pipeline"],
                        key=lambda k: (exp_summaries[k]["summary"].get("mean_test_field_max") or 1e9,
                                       exp_summaries[k]["summary"].get("mean_asset_bytes_zlib") or 1e18))
    fin = exp_summaries[best_strategy]["summary"]
    gvsum = gpu_res.get("final", {}).get("summary", {})
    metrics = {
        "Catalogue entries (production + prototypes)": f"{catalogue['summary']['total_entries']} ({catalogue['summary']['production_codecs']} + {catalogue['summary']['research_prototypes']})",
        "Benchmark shapes (train / heldout)": f"{dataset_summary['shape_count']} ({dataset_summary['train_count']} / {dataset_summary['heldout_count']})",
        "Shared per-shape search budget": int(SEARCH_BUDGET_PER_SHAPE),
        "Pilot evaluations / observed failure labels": f"{len(shared['pilot_outcomes'])} / {sum(failure_counts_total.values())}",
        "Best development mean test max error": f"{best_strategy} ({fin.get('mean_test_field_max'):.5f}, bytes {fin.get('mean_asset_bytes_zlib'):.0f}, feasible {fin.get('feasible_fraction', 0):.2f})",
        "Manual selection mean test max error / bytes": f"{exp_summaries['manual_selection']['summary'].get('mean_test_field_max'):.5f} / {exp_summaries['manual_selection']['summary'].get('mean_asset_bytes_zlib'):.0f}",
        "Hypotheses generated / supported subset / rejected / inconclusive": f"{len(updated_hypotheses)} / {sum(1 for h in updated_hypotheses if h['status']=='supported_on_subset')} / {sum(1 for h in updated_hypotheses if h['status']=='rejected')} / {sum(1 for h in updated_hypotheses if h['status']=='inconclusive')}",
        "Cross-geometry transfer heldout mean test error": f"{transfer_res.get('final', {}).get('summary', {}).get('transfer_mean_test_field_max')}",
        "Heldout oracle portfolio mean test error": f"{transfer_res.get('final', {}).get('summary', {}).get('oracle_mean_test_field_max')}",
        "Heldout cold search mean test error / evals": f"{cold_res.get('final', {}).get('summary', {}).get('mean_test_field_max')} / {cold_res.get('resource_usage', {}).get('candidate_evaluations')}",
        "Reproducibility selected specs/metrics equal": f"{rep_cmp['selected_specs_equal']} / {rep_cmp['selected_metrics_equal']}",
        "Checkpoint cancel/resume passed": f"{all(ckpt_checks.values())} ({sum(1 for v in ckpt_checks.values() if v)}/{len(ckpt_checks)})",
        "Actual Vulkan finalists ok": f"{gvsum.get('ok_count')} / {gvsum.get('validated_pairs')}",
        "Actual GPU eval mean ns/point / march ms (96x72)": f"{gvsum.get('mean_gpu_eval_ns_per_point')} / {gvsum.get('mean_gpu_march_ms')}",
        "Max CPU/GPU abs diff": gvsum.get("cpu_gpu_max_abs_diff_max"),
        "Promotion statuses (no self-approval)": json.dumps(promotion_res["final"]["statuses"], sort_keys=True),
        "Production inventory unchanged": promotion_res["final"]["production_inventory_unchanged"],
        "Total prototype runtime (s)": round(time.perf_counter() - t_start, 2),
    }
    # runtime phase tracking not detailed beyond total for now
    total_sec = time.perf_counter() - t_start
    results = {
        "schema": "asri-autonomous-research-results-v1",
        "report": REPORT_REL,
        "algorithm": "Prompt 11 Autonomous SDF Research & Compression Intelligence research prototype: algorithm catalogue, deterministic 12-shape dataset, isolated checkpointable multi-objective experiment engine, hypothesis generation, composition/search strategies, transfer, failure memory, actual Vulkan finalist validation and strict production promotion gate",
        "status": "success" if all(bool(v) for v in checks.values()) else "partial",
        "description": "Autonomous research framework that catalogues actual repository algorithms, generates falsifiable representation-composition hypotheses, runs reproducible isolated experiments under explicit resource budgets, compares ten discovery/research strategies, learns from failure classes and cross-geometry features, validates finalists on actual Vulkan hardware and gates production promotion behind strict checks and explicit human review.",
        "environment": env,
        "protocol": {
            "shared_search_budget_per_shape": SEARCH_BUDGET_PER_SHAPE,
            "population_size": POPULATION_SIZE,
            "train_val_test_points_per_shape": {"train": "uniform+near+surface (~224)", "val": "~160", "test": "~208 plus 14^3 topology grid"},
            "heldout_reservation": "thin_slab, disconnected_parts, curved_ripple, rabbit never used for candidate search; used for transfer/cold/final verification",
            "candidate_representation": "declarative JSON pipeline over actual USIR encoders (analytic_csg, grid, wavelet, symbol, tensor, rbf, region) + optional residual encoder + bounded USIR passes",
            "measurement_protocol": "actual CPU USIR evaluation timings and metrics; actual Vulkan/SPIR-V execution via universal_gpu_runner for finalists; deterministic seeds; append-only archive",
            "production_regression": "existing sdfc render smoke test and production source/.sdfc inventory hashing before/after promotion gate",
        },
        "runtime_seconds": {"total": total_sec},
        "catalogue_summary": {**catalogue["summary"], "shared_components": len(catalogue["shared_components"])},
        "catalogue_path": str(CATALOGUE_PATH.relative_to(ROOT)),
        "experiment_schema_path": str(SCHEMA_PATH.relative_to(ROOT)),
        "archive_path": str(ARCHIVE_PATH.relative_to(ROOT)),
        "dataset": dataset_summary,
        "pilot": {"experiment_id": pilot_res.get("experiment_id"), "specs": len(pilot_specs),
                  "evaluations": len(pilot_outcomes), "failure_counts": dict(sorted(pilot_failures.items())),
                  "by_shape_failures": {sh: dict(sorted(c.items())) for sh, c in sorted(pilot_shape_fail.items())}},
        "hypotheses": updated_hypotheses,
        "experiment_summaries": exp_summaries,
        "ablation_failure_agnostic": exp_summaries["failure_agnostic_ablation"],
        "cross_geometry_transfer": {
            "experiment_id": transfer_res.get("experiment_id"),
            "summary": transfer_res.get("final", {}).get("summary", {}),
            "per_shape": transfer_res.get("final", {}).get("per_shape", {}),
            "cold_search": {
                "experiment_id": cold_res.get("experiment_id"),
                "summary": cold_res.get("final", {}).get("summary", {}),
                "selected": cold_res.get("final", {}).get("selected", {}),
            },
            "feature_predictiveness_correlation_with_best_observed_test_error": feature_corr,
            "notes": transfer_res.get("final", {}).get("strategy_notes", {}),
        },
        "pareto_fronts": {
            "objectives": srch.OBJECTIVE_NAMES,
            "global_measured_fronts_by_train_shape": {sh: front for sh, front in global_pareto.items()},
            "pareto_search_strategy_fronts": results_by_key["pareto_search"].get("final", {}).get("pareto_fronts", {}),
            "pareto_search_front_sizes": results_by_key["pareto_search"].get("final", {}).get("pareto_front_sizes", {}),
        },
        "failure_analysis": failure_summary,
        "gpu_validation": {
            "experiment_id": gpu_res.get("experiment_id"),
            "summary": gpu_res.get("final", {}).get("summary", {}),
            "results": gpu_res.get("final", {}).get("results", []),
        },
        "promotion": {
            "experiment_id": promotion_res.get("experiment_id"),
            "status": promotion_res.get("status"),
            "final": promotion_res.get("final", {}),
            "history": promotion_res.get("history", []),
        },
        "reproducibility": {
            "repeat_experiment_id": repeat_res.get("experiment_id"),
            "comparison": rep_cmp,
            "checkpoint_cancel_status": cancel_res.get("status"),
            "cancel_archive_id": cancel_res.get("experiment_id"),
            "resume_archive_id": resume_res.get("experiment_id"),
            "canceled_evaluations": len(cancel_res.get("history", [])),
            "resumed_evaluations": len(resume_res.get("history", [])),
            "resume_comparison": resume_cmp,
            "checks": ckpt_checks,
        },
        "checks": checks,
        "metrics": metrics,
        "raw_outcomes": raw_outcomes,
        "notes": [
            "All reported candidate quality/bytes/timing numbers are measured by executing actual encoders/evaluators and (for finalists) actual Vulkan compute kernels; no hand-entered measurements.",
            "The knowledge catalogue separates measured values, theoretical/documented semantics, and unverified transfer hypotheses; production rabbit metrics are never merged with autonomous candidate protocol numbers.",
            "Templates/hypotheses are unverified until measured; supported/rejected/inconclusive status is computed from actual per-shape comparisons.",
            "The composition engine requires semantic compatibility (analytic residual disabled, shapes/params valid, finite deterministic serialization); malformed/incompatible candidates are rejected and recorded.",
            "The frame-level production runtime and .sdfc/FLDD codecs are untouched; research candidates are USIR prototype modules, not production .sdfc assets.",
            "Failure classes drive corrective search and are archived with experiment IDs/config/seeds/dataset hashes/all raw objectives; previous archive records are never overwritten.",
            "Actual Vulkan measurements are CPU/SPIR-V compiled finalists run through the standalone Prompt 09 GPU runner; search-time GPU cost is a calibrated static surrogate and not presented as measured hardware time.",
            "The production promotion gate requires explicit human review and never self-approves; in this benchmark no human approval token was supplied, so candidates remain pending_review or rejected.",
            "Reproducibility and checkpoint/resume checks use deterministic candidate metrics/specs; wall-clock timings naturally vary across runs.",
        ],
        "limitations": [
            "The autonomous candidate space is a bounded declarative grammar over the existing USIR research encoders and pass pipeline, not an unbounded arbitrary-code synthesis system; this is intentional for safety and reproducibility.",
            "The benchmark dataset is 12 deterministic procedural/reference shapes in one normalized domain; terrain/rabbit/aircraft/mechanical are research fields, not all committed production .sdfc assets, and absolute numbers are not comparable to the production rabbit codec benchmark.",
            "Cross-geometry transfer uses 8 development shapes only; 4 held-out shapes are a small statistical sample, so transfer correlations/regret are indicative rather than definitive.",
            "CPU search-time timings are single-process Python/NumPy measurements and subject to host load; actual GPU validation is limited to finalists at the 208 available test evaluation points and 96x72 ray-march frames.",
            "Offline neural guidance uses a tiny NumPy MLP trained on pilot outcomes; no runtime neural inference is performed by candidates. Its benefit may be modest or negative on small/biased pilots and is reported honestly.",
            "The production promotion gate validates research USIR candidates only; passing it would still require implementing a reviewed production adapter and format-compatible integration before any deployment.",
            "Only one GPU (AMD Radeon RADV REMBRANDT), one CPU host and one software environment were measured; resource budgets limit search but do not guarantee globally optimal algorithms.",
            "Hypothesis support is subset/context-specific and measured on validation/test splits of the selected shapes; it is not a theorem or proof of general superiority.",
        ],
        "figures": [],
    }
    # generate figures (lazy import separate module)
    import asri_figures
    figures = asri_figures.make_figures(results, dataset_obj, defs, oracle, FIG_DIR)
    results["figures"] = figures
    # archive final verification
    archive_info = archive.verify_all()
    results["archive_integrity"] = archive_info
    # Dedicated export of all measured benchmark experiment configurations.
    config_export = {
        "schema": "asri-benchmark-configs-v1", "generated_utc": ee.utc_now(),
        "source_archive": str(ARCHIVE_PATH.relative_to(ROOT)),
        "source_archive_sha256": archive_info.get("archive_sha256"),
        "experiment_count": len(archive.records()),
        "protocol": {"shared_search_budget_per_shape": SEARCH_BUDGET_PER_SHAPE,
                     "population_size": POPULATION_SIZE, "pilot_spec_count": len(pilot_specs),
                     "dataset_shape_count": len(dataset_obj["shape_names"]),
                     "train_shapes": len(train_shapes), "heldout_shapes": len(heldout_shapes),
                     "deterministic_seed": SEED},
        "experiments": [{"experiment_id": r.get("experiment_id"),
                         "base_id": r.get("base_id", r.get("experiment_id")),
                         "strategy": r.get("strategy"), "strategy_version": r.get("strategy_version"),
                         "status": r.get("status"), "config": r.get("config"),
                         "algorithm_versions": r.get("algorithm_versions"),
                         "dataset_id": (r.get("config") or {}).get("dataset_id")}
                        for r in archive.records()],
    }
    CONFIGS_PATH.write_text(json.dumps(ee._jsonable(config_export), indent=2) + "\n")
    results["checks"]["archive_integrity"] = bool(archive_info.get("ok", False))
    results["status"] = "success" if all(bool(v) for v in results["checks"].values()) else "partial"
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(ee._jsonable(results), indent=2) + "\n")
    aggregate_summary_markdown(results)
    print(f"[asri] wrote {RESULTS_PATH} ({RESULTS_PATH.stat().st_size/1024:.0f} KiB), {len(updated_hypotheses)} hypotheses, {len(raw_outcomes)} unique outcomes, {len(figures)} figures, runtime {results['runtime_seconds']['total']:.1f} s")
    return results


def best_trace_from_history(history: Sequence[Dict[str, Any]], shapes: Sequence[str]) -> Dict[str, List[float]]:
    """Best validation objective trace per evaluation index (averaged over shapes)."""
    traces: Dict[str, List[float]] = {}
    max_len = 0
    for sh in shapes:
        recs = [h for h in history if h.get("shape") == sh]
        best = None; vals = []
        for h in recs:
            key = srch.selection_key({"metrics": h.get("metrics"), "feasible": h.get("feasible")})
            score = float(key[1]) if len(key) > 1 else 1e9
            if best is None or score < best:
                best = score
            vals.append(best)
        traces[sh] = vals
        max_len = max(max_len, len(vals))
    mean_trace = []
    for i in range(max_len):
        xs = [traces[sh][min(i, len(traces[sh]) - 1)] for sh in shapes if traces.get(sh)]
        mean_trace.append(float(np.mean(xs)) if xs else None)
    return {"per_shape": traces, "mean_over_shapes": mean_trace}


if __name__ == "__main__":
    main()
