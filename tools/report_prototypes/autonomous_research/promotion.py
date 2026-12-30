#!/usr/bin/env python3
"""Strict production-promotion validation gate for Prompt 11.

No research candidate is ever written into production codecs, shaders,
`.sdfc` assets or the production runtime by this module.  The gate checks
mathematical correctness, error bounds, serialization integrity, CPU/GPU
consistency, measured performance, memory safety, existing production
regression smoke tests, compatibility/inventory immutability and explicit
human review.  A passing candidate produces only a reviewable promotion
proposal inside the isolated experiment workspace plus a rollback manifest.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import components as comp
import experiment_engine as ee
import oracle as orc
import search as srch

PROMOTION_SCHEMA = "asri-production-promotion-gate-v1"
DEFAULT_MEMORY_LIMIT_BYTES = 2_000_000
PRODUCTION_FILES_GLOBS = [
    "src/compression/*.cpp", "src/compression/*.hpp",
    "src/runtime/*.cpp", "src/runtime/*.hpp",
    "shaders/*.comp", "shaders/*.vert", "shaders/*.frag",
    "shaders/common/*.glsl", "docs/FORMAT.md",
    "assets/algorithms/*.sdfc",
]


def production_inventory(root: Path = ee.ROOT) -> Dict[str, Any]:
    files = []
    for pat in PRODUCTION_FILES_GLOBS:
        for p in sorted(root.glob(pat)):
            if p.is_file():
                files.append(p)
    entries = []
    agg = hashlib.sha256()
    for p in files:
        if not p.exists():
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rel = p.relative_to(root).as_posix()
        entries.append({"path": rel, "sha256": h, "bytes": p.stat().st_size})
        agg.update(rel.encode()); agg.update(h.encode())
    return {"aggregate_hash": agg.hexdigest(), "files": entries, "file_count": len(entries)}


def _corrupt_serialized_bytes(data: bytes) -> bytes:
    b = bytearray(data)
    if len(b) > 12:
        # flip payload byte near the end (CRC-protected USIR1)
        b[-7] ^= 0x01
    else:
        b[-1] ^= 0x01
    return bytes(b)


def _run_production_smoke(workspace: Path) -> Dict[str, Any]:
    bin_path = ee.ROOT / "build" / "sdfc"
    asset = ee.ROOT / "assets" / "algorithms" / "none.sdfc"
    if not bin_path.exists():
        return {"ran": False, "ok": False, "reason": f"production binary missing: {bin_path}"}
    if not asset.exists():
        return {"ran": False, "ok": False, "reason": f"production asset missing: {asset}"}
    workspace.mkdir(parents=True, exist_ok=True)
    out_png = workspace / f"promotion_smoke_{int(time.time()*1000)}.png"
    t0 = time.perf_counter()
    try:
        r = subprocess.run([str(bin_path), "render", "--asset", str(asset), "--out", str(out_png),
                            "--width", "32", "--height", "24", "--lod", "auto", "--target-px", "1.0"],
                           cwd=str(ee.ROOT), capture_output=True, text=True, timeout=60)
        ok = r.returncode == 0 and out_png.exists() and out_png.stat().st_size > 0
        reason = "" if ok else ((r.stderr or r.stdout)[-400:])
        return {"ran": True, "ok": bool(ok), "returncode": int(r.returncode),
                "png_bytes": out_png.stat().st_size if out_png.exists() else 0,
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2), "reason": reason,
                "asset_magic": asset.read_bytes()[:4].decode("latin1") if asset.exists() else ""}
    except Exception as exc:
        return {"ran": False, "ok": False, "reason": f"{type(exc).__name__}: {exc}"}


class PromotionGate:
    def __init__(self, root: Path = ee.ROOT, guard: Optional[ee.PathGuard] = None,
                 memory_limit_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES):
        self.root = Path(root)
        self.guard = guard
        self.memory_limit_bytes = int(memory_limit_bytes)

    def evaluate(self, shape: str, spec: Dict[str, Any], dataset: Dict[str, Any],
                 defs: Dict[str, Dict[str, Any]], oracle: Optional[orc.EvaluationOracle] = None,
                 monitor: Optional[ee.ResourceMonitor] = None, *,
                 outcome: Optional[Dict[str, Any]] = None,
                 gpu_result: Optional[Dict[str, Any]] = None,
                 approval: Optional[Dict[str, Any]] = None,
                 run_gpu: bool = True, run_regression: bool = True,
                 baseline_gpu_march_ms: Optional[float] = None,
                 experiment_id: str = "promotion-candidate") -> Dict[str, Any]:
        guard = self.guard or ee.PathGuard(Path(tempfile.mkdtemp(prefix="asri_promotion_")))
        checks: Dict[str, Dict[str, Any]] = {}
        split = dataset["shapes"][shape]
        meta = {"name": shape, "analytic_csg": split["analytic_csg"],
                "category": split["category"], "tags": split["tags"]}
        before = production_inventory(self.root)
        spec_validation = comp.validate_candidate_spec(spec, meta)
        checks["malformed_candidate_rejection"] = {
            "passed": bool(spec_validation["valid"]),
            "detail": spec_validation["errors"][:4] if not spec_validation["valid"] else "spec schema and shape compatibility valid",
        }
        module_info = None
        module = None
        if spec_validation["valid"]:
            module_info = comp.build_candidate_module(meta, defs[shape]["fn"], spec, split["train"]["P"])
            module = module_info.get("module") if module_info.get("ok") else None
        # 1. mathematical correctness
        math_ok = bool(module is not None)
        math_detail = []
        if module is not None:
            vr = module.validate()
            math_ok = bool(vr.get("valid", False))
            if not math_ok:
                math_detail.extend(vr.get("errors", [])[:4])
            try:
                vals = np.asarray(comp.ue.evaluate(module, split["test"]["P"], root="field"), dtype=np.float64)
                finite = bool(np.all(np.isfinite(vals)))
                if not finite:
                    math_ok = False; math_detail.append("non-finite evaluation")
                # deterministic re-evaluation
                vals2 = np.asarray(comp.ue.evaluate(module, split["test"]["P"], root="field"), dtype=np.float64)
                if not np.array_equal(vals, vals2):
                    math_ok = False; math_detail.append("non-deterministic evaluation")
            except Exception as exc:
                math_ok = False; math_detail.append(f"evaluation exception: {exc}")
        else:
            math_detail.append("module build failed: " + "; ".join((module_info or {}).get("errors", [])))
        checks["mathematical_correctness"] = {"passed": bool(math_ok), "detail": "; ".join(math_detail) or "valid module, finite deterministic field evaluation"}
        # obtain outcome metrics
        out = outcome
        if out is None and module_info is not None and module_info.get("ok") and oracle is not None:
            flex = comp.evaluate_candidate(shape, split, defs[shape]["fn"], spec)
            out = {"ok": flex.get("ok"), "feasible": flex.get("feasible"), "metrics": flex.get("metrics"),
                   "failure_labels": flex.get("failure_labels", [])}
        # 2. error bound validation
        m = (out or {}).get("metrics")
        err_ok = False
        err_detail = "no validation metrics"
        if m and m.get("test", {}).get("ok", False):
            bound_ok = m.get("bound_satisfied_test")
            declared = m.get("declared", {})
            err_ok = bool(bound_ok is True)
            err_detail = (f"test field max {m['test'].get('field_max')} <= declared {declared.get('error_bound')} ({declared.get('error_class')})"
                          if err_ok else
                          f"test field max {m['test'].get('field_max')} exceeds declared bound {declared.get('error_bound')} ({declared.get('error_class')})")
        checks["error_bound_validation"] = {"passed": err_ok, "detail": err_detail}
        # 3. serialization tests
        ser_checks: Dict[str, Any] = {}
        ser_ok = False
        if module is not None:
            try:
                raw1 = comp.uir.serialize_module(module)
                raw2 = comp.uir.serialize_module(module)
                det = raw1 == raw2
                rt = comp.uir.deserialize_module(raw1)
                same_field = bool(np.array_equal(
                    np.asarray(comp.ue.evaluate(module, split["test"]["P"])),
                    np.asarray(comp.ue.evaluate(rt, split["test"]["P"]))))
                corrupt_rejected = False
                try:
                    comp.uir.deserialize_module(_corrupt_serialized_bytes(raw1))
                except Exception:
                    corrupt_rejected = True
                ser_ok = bool(det and same_field and corrupt_rejected and module.validate().get("valid"))
                ser_checks = {"deterministic_serialization": det, "roundtrip_equal_field": same_field,
                              "corrupt_payload_rejected": corrupt_rejected,
                              "serialized_bytes": len(raw1)}
            except Exception as exc:
                ser_checks = {"error": f"{type(exc).__name__}: {exc}"}
        checks["serialization_tests"] = {"passed": bool(ser_ok), "detail": ser_checks}
        # 4. CPU/GPU consistency
        g = gpu_result
        if g is None and run_gpu and oracle is not None and monitor is not None and spec_validation["valid"]:
            try:
                g = oracle.validate_gpu(shape, spec, monitor, tag="promotion")
            except Exception as exc:
                g = {"ok": False, "reason": f"{type(exc).__name__}: {exc}", "failure_labels": ["numerical_instability"]}
        gpu_ok = False; gpu_detail: Any = "GPU validation not run"
        if g is not None:
            diff = g.get("cpu_gpu_max_abs_diff")
            gpu_ok = bool(g.get("ok") and diff is not None and float(diff) <= 1e-3)
            gpu_detail = {"ok": g.get("ok"), "cpu_gpu_max_abs_diff": diff,
                          "gpu_eval_ns_per_point": g.get("gpu_eval_ns_per_point"),
                          "gpu_march_ms_median": g.get("gpu_march_ms_median"),
                          "device": g.get("device"), "reason": g.get("reason")}
        checks["cpu_gpu_consistency"] = {"passed": gpu_ok, "detail": gpu_detail}
        # 5. performance benchmarks
        perf_ok = False; perf_detail: Any = "no measured GPU performance"
        if g is not None and g.get("ok"):
            ev_ns = g.get("gpu_eval_ns_per_point"); march = g.get("gpu_march_ms_median")
            has_timing = (isinstance(ev_ns, (int, float)) and math.isfinite(float(ev_ns)) and ev_ns > 0 and
                          isinstance(march, (int, float)) and math.isfinite(float(march)) and march > 0)
            if has_timing:
                if baseline_gpu_march_ms is not None:
                    perf_ok = bool(float(march) <= float(baseline_gpu_march_ms) * 1.10)
                    perf_detail = {"gpu_eval_ns_per_point": ev_ns, "gpu_march_ms_median": march,
                                   "baseline_gpu_march_ms": baseline_gpu_march_ms,
                                   "regression_rule": "candidate march <= 1.10x baseline"}
                else:
                    perf_ok = True
                    perf_detail = {"gpu_eval_ns_per_point": ev_ns, "gpu_march_ms_median": march,
                                   "rule": "actual measured timing present; no baseline supplied for relative gate"}
        checks["performance_benchmarks"] = {"passed": bool(perf_ok), "detail": perf_detail}
        # 6. memory safety
        mem_ok = False; mem_detail: Any = {}
        if m:
            size = m.get("size", {})
            ser_bytes = int(size.get("serialized_bytes_raw", 0) or 0)
            data_bytes = int(size.get("data_bytes", 0) or 0)
            gpu_mem = int((g or {}).get("gpu_memory_bytes_estimate", 0) or 0)
            finite = bool(m.get("test", {}).get("ok", False) and m.get("train", {}).get("ok", False) and m.get("val", {}).get("ok", False))
            mem_ok = bool(ser_bytes <= self.memory_limit_bytes and data_bytes <= self.memory_limit_bytes and
                          gpu_mem <= max(self.memory_limit_bytes * 4, 4_000_000) and finite)
            mem_detail = {"serialized_bytes": ser_bytes, "data_bytes": data_bytes,
                          "gpu_memory_bytes_estimate": gpu_mem, "limit_bytes": self.memory_limit_bytes,
                          "finite_metrics": finite}
        checks["memory_safety_checks"] = {"passed": bool(mem_ok), "detail": mem_detail}
        # 7. production regression / 8 compatibility & immutability
        smoke = _run_production_smoke(guard.root / "smoke") if run_regression else {"ran": False, "ok": True, "reason": "skipped by caller"}
        after_smoke = production_inventory(self.root)
        compat_ok = bool(smoke.get("ok") and after_smoke["aggregate_hash"] == before["aggregate_hash"] and
                         smoke.get("asset_magic") == "SDFC")
        checks["regression_tests"] = {
            "passed": bool(smoke.get("ok")),
            "detail": {"production_smoke": smoke, "note": "existing renderer smoke test only; full suite remains make test"},
        }
        checks["compatibility_and_immutability"] = {
            "passed": compat_ok,
            "detail": {"production_inventory_unchanged": before["aggregate_hash"] == after_smoke["aggregate_hash"],
                       "before_hash": before["aggregate_hash"], "after_hash": after_smoke["aggregate_hash"],
                       "production_file_count": before["file_count"], "sdfc_magic": smoke.get("asset_magic")},
        }
        technical_ok = all(c["passed"] for c in checks.values())
        # 9. explicit human review
        review = approval or {}
        review_granted = bool(review.get("approved") is True and str(review.get("reviewer_id", "")).strip() and
                              str(review.get("approval_token", "")).strip())
        if technical_ok and review_granted:
            status = "approved_for_review"
        elif technical_ok:
            status = "pending_review"
        else:
            status = "rejected"
        rollback = {
            "source_commit": ee.describe_environment().get("source_commit"),
            "production_inventory_aggregate_hash": before["aggregate_hash"],
            "production_inventory_files": before["files"],
            "candidate_schema": comp.SPEC_VERSION,
            "note": "No production file is modified by this gate. Rollback is trivial: delete the proposal artifact; production inventory hash is verified unchanged before/after.",
        }
        proposal = {
            "schema": "asri-promotion-proposal-v1",
            "experiment_id": experiment_id,
            "candidate_spec": spec, "candidate_spec_hash": comp.spec_hash(spec) if isinstance(spec, dict) else None,
            "shape": shape, "status": status,
            "technical_checks_passed": bool(technical_ok),
            "review": {"required": True, "granted": review_granted,
                       "reviewer_id": review.get("reviewer_id"), "approved": review.get("approved"),
                       "approval_token_present": bool(str(review.get("approval_token", "")).strip())},
            "checks": checks,
            "rollback_manifest": rollback,
            "compatibility_note": "Research USIR candidate; promotion requires explicit human review and production adapter/format integration. Does not modify .sdfc/FLDD compatibility or production codecs.",
            "generated_utc": ee.utc_now(),
        }
        artifact = None
        if status == "approved_for_review":
            artifact = guard._write_proposal if hasattr(guard, "_write_proposal") else None
            rel = f"promotions/{comp.spec_hash(spec)}_promotion_proposal.json"
            p = guard.write_json(rel, proposal)
            data = p.read_bytes()
            artifact = {"path": rel, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        return {"schema": PROMOTION_SCHEMA, "status": status, "technical_checks_passed": bool(technical_ok),
                "checks": checks, "proposal": proposal, "proposal_artifact": artifact,
                "production_inventory_before": before["aggregate_hash"],
                "production_inventory_after": after_smoke["aggregate_hash"],
                "production_unchanged": before["aggregate_hash"] == after_smoke["aggregate_hash"]}


if __name__ == "__main__":
    print("promotion module ok")
