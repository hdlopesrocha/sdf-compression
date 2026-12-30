#!/usr/bin/env python3
"""Knowledge archive, automated hypothesis generation/testing metadata,
strict human-approved promotion gate and reusable algorithm library helpers."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import ge_operations as ops
import ge_genome as gg
import ge_evolution as ev
import ge_gpu as ggpu


class KnowledgeArchive:
    def __init__(self):
        self.successful_structures: List[Dict[str, Any]] = []
        self.failed_structures: List[Dict[str, Any]] = []
        self.parameter_configurations: List[Dict[str, Any]] = []
        self.geometry_characteristics: List[Dict[str, Any]] = []
        self.mathematical_properties: List[Dict[str, Any]] = []
        self.known_failure_conditions: List[Dict[str, Any]] = []
        self.transfer_templates: List[gg.Genome] = []
        self._seen_success: set = set()
        self._seen_fail: set = set()

    def add_individual(self, ind: Dict[str, Any], domain: str = "general",
                       source_run: str = "run") -> None:
        if ind is None:
            return
        genome = ind["genome"]
        sig = genome.signature()
        evr = ind["eval"]
        base = {
            "signature": sig, "genome": genome.to_dict(), "ops": [n.op for n in genome.nodes],
            "domain": domain, "source_run": source_run, "feasible": bool(ind["feasible"]),
            "violation": float(ind["violation"]),
            "metrics": {k: evr.get(k) for k in ("bytes", "zlib_bytes", "compression_ratio", "surface_rms",
                                                "surface_max", "sign_mismatch", "decode_ms",
                                                "cpu_query_us_per_point", "gpu_ms_surrogate",
                                                "memory_bytes", "complexity", "feasible", "violation")},
            "failure_modes": ev.diagnose_failure(evr),
        }
        # mathematical properties from operations/contracts
        props = []
        for n in genome.nodes:
            c = ops.OP_CONTRACTS[n.op]
            props.append({"op": n.op, "kind": c["kind"], "accuracy": c["accuracy_guarantees"],
                          "semantics": c["mathematical_semantics"]})
        base["mathematical_properties"] = props
        if ind["feasible"]:
            if sig not in self._seen_success:
                self._seen_success.add(sig)
                self.successful_structures.append(base)
                self.parameter_configurations.append({"signature": sig, "params": [n.params for n in genome.nodes],
                                                      "ops": base["ops"]})
                if len(self.transfer_templates) < 24:
                    self.transfer_templates.append(genome)
        else:
            if sig not in self._seen_fail:
                self._seen_fail.add(sig)
                self.failed_structures.append(base)
                for mode in base["failure_modes"]:
                    self.known_failure_conditions.append({
                        "condition": mode, "signature": sig, "domain": domain,
                        "surface_rms": base["metrics"]["surface_rms"],
                        "bytes": base["metrics"]["bytes"], "ops": base["ops"],
                    })
        for sh in evr.get("per_shape", [])[:2]:
            self.geometry_characteristics.append({
                "shape": sh["shape"], "domain": domain,
                "best_feasible": bool(ind["feasible"]),
                "surface_rms": sh["metrics"].get("surface_rms"),
                "surface_max": sh["metrics"].get("surface_max"),
                "sign_mismatch": sh["metrics"].get("sign_mismatch"),
            })
            break

    def add_run(self, run: Dict[str, Any], domain: str = "general", source_run: str = "run") -> None:
        for ind in run.get("pareto_archive", []):
            self.add_individual(ind, domain, source_run)
        for ind in run.get("population", []):
            if not ind["feasible"]:
                self.add_individual(ind, domain, source_run)

    def to_dict(self, limit: int = 40) -> Dict[str, Any]:
        def trim(lst):
            return lst[:limit]
        return {
            "successful_structures": trim(self.successful_structures),
            "failed_structures": trim(self.failed_structures),
            "parameter_configurations": trim(self.parameter_configurations),
            "geometry_characteristics": trim(self.geometry_characteristics),
            "mathematical_properties": trim(self.mathematical_properties),
            "known_failure_conditions": trim(self.known_failure_conditions),
            "transfer_template_count": len(self.transfer_templates),
            "counts": {
                "successful": len(self.successful_structures),
                "failed": len(self.failed_structures),
                "failure_conditions": len(self.known_failure_conditions),
            },
        }


def _compiler_info() -> Dict[str, Any]:
    info = {}
    try:
        r = subprocess.run(["glslc", "--version"], capture_output=True, text=True, timeout=10)
        info["glslc"] = (r.stdout or r.stderr).strip().splitlines()[0] if (r.stdout or r.stderr) else "unknown"
    except Exception:
        info["glslc"] = "unknown"
    try:
        r = subprocess.run(["python3", "--version"], capture_output=True, text=True, timeout=10)
        info["python"] = (r.stdout or r.stderr).strip()
    except Exception:
        info["python"] = "unknown"
    info["numpy"] = np.__version__
    return info


def hardware_info() -> Dict[str, Any]:
    info = _compiler_info()
    try:
        out = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            if "deviceName" in line and "vulkan_device" not in info:
                info["vulkan_device"] = line.split("=", 1)[1].strip()
            if "driverInfo" in line and "driver" not in info:
                info["driver"] = line.split("=", 1)[1].strip()
    except Exception:
        pass
    return info


class HypothesisGenerator:
    """Data-driven hypothesis generator with required fields and priority."""
    def __init__(self, dataset: Dict[str, Any], archive: KnowledgeArchive):
        self.dataset = dataset
        self.archive = archive
        self.seq = 0

    def _new_id(self) -> str:
        self.seq += 1
        return f"GE-H{self.seq:02d}"

    def generate(self, benchmark_rows: Sequence[Dict[str, Any]],
                 per_domain: Optional[Dict[str, Any]] = None,
                 prior_outcomes: Optional[Sequence[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        hypotheses: List[Dict[str, Any]] = []
        # derive observed limitations from benchmark/domain data if supplied
        # failure/bottleneck analysis from knowledge archive
        dom_rms = {}
        dom_bytes = {}
        if per_domain:
            for dom, rows in per_domain.items():
                vals = rows if isinstance(rows, list) else rows.get("methods", [])
                rms_vals = [r.get("surface_rms") for r in vals if isinstance(r, dict) and r.get("surface_rms") is not None]
                by_vals = [r.get("bytes") for r in vals if isinstance(r, dict) and r.get("bytes") is not None]
                if rms_vals: dom_rms[dom] = float(np.mean(rms_vals))
                if by_vals: dom_bytes[dom] = float(np.mean(by_vals))
        worst_dom = max(dom_rms.items(), key=lambda kv: kv[1])[0] if dom_rms else "high_frequency_adversarial"
        worst_rms = dom_rms.get(worst_dom, None)
        fail_modes = {}
        for fc in self.archive.known_failure_conditions:
            fail_modes[fc["condition"]] = fail_modes.get(fc["condition"], 0) + 1
        common_fail = sorted(fail_modes.items(), key=lambda kv: -kv[1])[:3]
        fail_txt = ", ".join(f"{k} ({v})" for k, v in common_fail) or "no archive failures yet"
        rms_txt = f"{worst_rms:.4f}" if worst_rms is not None else "unmeasured"

        def add(tag: str, limitation: str, improvement: str, benefit: str, risks: str,
                experiment: str, criteria: str, info_gain: float, cost: float,
                candidate_factory: str) -> None:
            hypotheses.append({
                "id": self._new_id(), "tag": tag,
                "observed_limitation": limitation,
                "proposed_improvement": improvement,
                "expected_benefit": benefit,
                "expected_risks": risks,
                "required_experiment": experiment,
                "measurable_success_criteria": criteria,
                "expected_information_gain": float(info_gain),
                "estimated_cost": float(cost),
                "priority": float(info_gain / max(cost, 0.05)),
                "candidate_factory": candidate_factory,
                "status": "proposed",
            })

        add("hierarchical_detail_on_hard_domain",
            f"Hardest evaluated domain {worst_dom} has mean RMS {rms_txt}; archive failure modes: {fail_txt}.",
            "Add/strengthen hierarchical_detail residual levels on a spectral/procedural base instead of a single residual grid.",
            "Multi-scale residual grids can reduce high-frequency error at lower added bytes than dense single-level grids.",
            "Two grid levels add GPU fetch cost, hierarchy metadata and possible error accumulation.",
            f"Compare spectral/procedural base + residual_grid vs base + hierarchical_detail on {worst_dom} shapes under identical validation/test protocol and budgets.",
            ">=20% lower mean surface RMS at <=1.5x bytes, or lower bytes at equal RMS; topology regressions counted.",
            0.86, 1.0, "hierarchical_detail")
        add("local_residual_poly_on_mechanical",
            "Mechanical/aircraft shapes contain thin/localized features; global spectral/RBF bases miss local residuals.",
            "Add piecewise local polynomial residual cells on top of compact spectral/primitive bases.",
            "Localized polynomial correction targets residual without dense full-grid payload.",
            "Cell-boundary discontinuities can destabilize normals/curvature and increase decode cost.",
            "Evaluate base + local_residual_poly across mechanical_aircraft and held-out thin shapes vs global residual.",
            "Lower RMS/max with non-increasing topology mismatch count and bounded normal error; report seam failures.",
            0.82, 1.1, "local_residual_poly")
        add("dictionary_coding_repeated_arch",
            "Repeated/architectural grids contain repeated block patterns; plain quantization ignores block reuse.",
            "Apply dictionary_codec to quantized grids (with entropy-coded indices) before final serialization.",
            "Shared block dictionary plus entropy-coded indices reduces serialized bytes on repeated structures.",
            "Dictionary overhead can hurt unique-block grids; index decoding can be slower on CPU/GPU.",
            "Compare grid quantize vs quantize+dictionary on repeated_symmetric/architecture shapes with complete bytes and decode cost.",
            ">=10% complete-byte reduction on target class without RMS/topology degradation beyond budget; otherwise reject.",
            0.78, 0.9, "dictionary_coding")
        add("huffman_vs_zlib_small_models",
            "Small parameter models may be dominated by fixed float payload/header bytes; entropy method choice is untested.",
            "Test Huffman and arithmetic entropy coding against zlib on quantized coefficient/vector models.",
            "Bit-level coding can shrink small coefficient streams below byte-aligned container compression.",
            "Huffman/arithmetic tables and bit decoding add decode time and can be larger on very small payloads.",
            "Compare entropy_codec methods zlib/huffman/arithmetic over identical quantized poly/fourier/RBF programs.",
            "Report actual complete bytes and decode ms; supported only if bytes decrease without error change.",
            0.68, 0.7, "entropy_methods")
        add("gpu_layout_tradeoff",
            "GPU execution cost and stored size trade off differently across fp32/fp16/int8/int4 grid layouts.",
            "Evaluate gpu_pack layout mutations under multiobjective bytes/error/GPU Pareto selection with actual Vulkan finalist checks.",
            "Packed formats reduce storage; fp16 may preserve accuracy with lower GPU cost than int4.",
            "Quantization changes geometry/sign/topology; integer decode can increase GPU instructions/register pressure.",
            "Compare gpu_pack formats on grid/hybrid algorithms with actual Vulkan eval/march and geometric metrics.",
            "Select layouts that improve Pareto bytes at equal/acceptable error; report GPU measured ms and CPU/GPU diff.",
            0.80, 1.2, "gpu_layout")
        add("procedural_sparse_residual_organic",
            "Organic/scanned/vegetation shapes are poorly captured by small analytic primitive programs.",
            "Combine source_structural/source_primitive with sparse residual or local polynomial correction.",
            "Sparse/local corrections target irregular residuals while keeping compact procedural core.",
            "Sparse indices may cost more than dense residual; procedural source can overfit training shape.",
            "Evaluate procedural sources with residual_sparse/residual_grid/local_residual_poly on organic shapes.",
            "Reduce mean RMS below pure procedural and pure spectral baselines while keeping bytes within 2x; test held-out.",
            0.84, 1.3, "procedural_sparse")
        add("adaptive_quantization_low_bits",
            "Uniform block bits may overspend on smooth grid blocks while starving high-dynamic-range blocks.",
            "Use adaptive_quantize_grid with min/max bits per block based on local dynamic range.",
            "Variable bit depth reduces payload while protecting high-variance blocks.",
            "Packed variable-bit decode metadata and slower CPU decode; adaptive decisions can add error.",
            "Compare quantize_grid fixed bits vs adaptive_quantize_grid across shapes at matched error budget.",
            "Better bytes-vs-RMS Pareto or lower decode cost; otherwise reject.",
            0.72, 0.9, "adaptive_quantization")
        add("hybrid_blend_composition",
            "Some shape classes may benefit from combining complementary global bases (e.g., polynomial + Fourier).",
            "Evolve blend_hybrid nodes combining independently fitted bases and evaluate interaction effects.",
            "A blended hybrid may cancel complementary bias/oscillation errors.",
            "Naive blending can double payload/GPU cost without reducing error; semantics may degrade.",
            "Test blend_hybrid modes/weights over poly+fourier/RBF/local bases on shared validation protocol.",
            "Strictly dominate both components in bytes-error-DPareto or be rejected; report negative outcomes.",
            0.60, 0.8, "hybrid_blend")
        # rank by priority
        hypotheses.sort(key=lambda h: h["priority"], reverse=True)
        return hypotheses


def evaluate_hypothesis_candidate(engine: ev.EvaluationEngine, genome: gg.Genome,
                                  shapes: Sequence[str], baseline_genome: Optional[gg.Genome] = None,
                                  part: str = "val") -> Dict[str, Any]:
    # Use full metrics (topology, normals, curvature) for hypothesis verdicts, not the search proxy.
    r = engine.evaluate(genome, shapes, part=part, fast=False)
    out = {
        "candidate": summarize_candidate(genome, r),
        "baseline": None,
    }
    if baseline_genome is not None:
        rb = engine.evaluate(baseline_genome, shapes, part=part, fast=False)
        out["baseline"] = summarize_candidate(baseline_genome, rb)
        out["deltas"] = {
            "bytes": r["bytes"] - rb["bytes"],
            "bytes_fraction": (r["bytes"] - rb["bytes"]) / max(rb["bytes"], 1.0),
            "surface_rms": r["surface_rms"] - rb["surface_rms"],
            "surface_max": r["surface_max"] - rb["surface_max"],
            "sign_mismatch": r["sign_mismatch"] - rb["sign_mismatch"],
            "topology_exact_fraction": (r.get("topology_exact_fraction") or 0.0) - (rb.get("topology_exact_fraction") or 0.0),
            "normal_mean_deg": (r.get("normal_mean_deg") or 0.0) - (rb.get("normal_mean_deg") or 0.0),
            "gpu_ms_surrogate": r["gpu_ms_surrogate"] - rb["gpu_ms_surrogate"],
            "feasible_gain": int(r["feasible"]) - int(rb["feasible"]),
        }
    return out


def summarize_candidate(genome: gg.Genome, evr: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "signature": genome.signature(),
        "genome": genome.to_dict(),
        "ops": [n.op for n in genome.nodes],
        "bytes": evr["bytes"], "zlib_bytes": evr["zlib_bytes"],
        "compression_ratio": evr["compression_ratio"],
        "surface_rms": evr["surface_rms"], "surface_max": evr["surface_max"],
        "sign_mismatch": evr["sign_mismatch"], "field_rmse": evr["field_rmse"],
        "decode_ms": evr["decode_ms"], "cpu_query_us_per_point": evr["cpu_query_us_per_point"],
        "gpu_ms_surrogate": evr["gpu_ms_surrogate"],
        "memory_bytes": evr["memory_bytes"], "complexity": evr["complexity"],
        "feasible": evr["feasible"], "violation": evr["violation"],
        "topology_exact_fraction": evr.get("topology_exact_fraction"),
        "thin_feature_recall": evr.get("thin_feature_recall"),
        "normal_mean_deg": evr.get("normal_mean_deg"),
        "target_passed_shapes": int(sum(1 for p in evr["per_shape"] if p["metrics"].get("surface_rms", 1) <= 0.025 and p["metrics"].get("surface_max", 1) <= 0.09)),
        "shape_count": len(evr["per_shape"]),
    }


def promotion_gate(engine: ev.EvaluationEngine, genome: gg.Genome, shape: str,
                   gate_shapes_val: Sequence[str], gate_shapes_test: Sequence[str],
                   production_inventory_hash: str, expected_production_hash: str,
                   run_gpu: bool = True, log: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Strict automated checks for a proposed promoted algorithm.  Even if all
    automated checks pass, human_approved remains False and status is
    pending_human_review; no production integration is performed."""
    log = log or (lambda s: None)
    checks: List[Dict[str, Any]] = []
    def add(name: str, passed: bool, detail: str):
        checks.append({"check": name, "passed": bool(passed), "detail": str(detail)})

    # 1 mathematical correctness / type validation
    try:
        genome.validate()
        contracts_ok = all(ops.OP_CONTRACTS[n.op]["kind"] in ("source", "transform", "composition") for n in genome.nodes)
        model = gg.compile_genome(engine.ctx, genome, shape)
        P = np.random.default_rng(303).uniform(-0.5, 0.5, size=(64, 3))
        v = model.field(P)
        add("mathematical_correctness", bool(contracts_ok and np.all(np.isfinite(v))), "contracts valid; finite field on 64 probes")
    except Exception as exc:
        model = None
        add("mathematical_correctness", False, f"exception: {exc}")

    # 2 serialization validation/determinism/malformed
    if model is not None:
        try:
            raw1 = ops.serialize_container(model, shape, "promotion")
            raw2 = ops.serialize_container(model, shape, "promotion")
            add("serialization_deterministic", raw1["raw"] == raw2["raw"], f"{raw1['raw_bytes']} raw bytes, same sha={raw1['sha256'][:12]}")
            hdr, dec1 = ops.decode_container(raw1["raw"])
            hdr2, dec2 = ops.decode_container(raw2["raw"])
            add("serialization_decode", True, f"decoded header root={hdr.get('root_op')} sha={hdr.get('sha256','')[:12]}")
            bad = bytearray(raw1["raw"]); bad[-1] ^= 0xFF
            try:
                ops.decode_container(bytes(bad)); rej = False
            except Exception:
                rej = True
            try:
                ops.decode_container(raw1["raw"][:20]); rej2 = False
            except Exception:
                rej2 = True
            add("malformed_rejection", bool(rej and rej2), "CRC tamper and truncated stream rejected")
            # 3 CPU reconstruction
            f0 = model.field(P); f1 = dec1.field(P)
            diff = float(np.max(np.abs(f0 - f1))) if np.all(np.isfinite(f1)) else float("inf")
            add("cpu_reconstruction", bool(diff < 1e-5), f"max |original-decoded| = {diff:.3e}")
            # 7 determinism
            f2 = dec2.field(P)
            add("determinism", bool(np.array_equal(f1, f2) and raw1["raw"] == raw2["raw"]), "two independent decode/evaluation passes identical")
            # 6 memory safety
            mem = model.memory_bytes()
            add("memory_bounds", bool(mem < 5_000_000 and raw1["raw_bytes"] < 500_000 and np.all(np.abs(f0) < 1e6)),
                f"working memory {mem} B, serialized {raw1['raw_bytes']} B, field bounded")
        except Exception as exc:
            add("serialization_decode", False, f"exception: {exc}")
    else:
        for name in ("serialization_deterministic", "serialization_decode", "malformed_rejection",
                     "cpu_reconstruction", "determinism", "memory_bounds"):
            add(name, False, "model failed to compile")

    # 5 geometric error validation on full test/val splits (compile per shape)
    if model is not None:
        try:
            full_val = []
            for s in gate_shapes_val:
                gm = gg.compile_genome(engine.ctx, genome, s)
                full_val.append(compact_full_metrics_row(gm, engine.ctx.get_split(s), "val"))
            full_test = []
            for s in gate_shapes_test:
                gm = gg.compile_genome(engine.ctx, genome, s)
                full_test.append(compact_full_metrics_row(gm, engine.ctx.get_split(s), "test"))
            val_pass = all(r["surface_rms"] <= 0.025 and r["surface_max"] <= 0.09 for r in full_val)
            test_pass = all(r["surface_rms"] <= 0.025 and r["surface_max"] <= 0.09 for r in full_test)
            topo_val_n = int(sum(1 for r in full_val if r.get("topology_exact")))
            topo_test_n = int(sum(1 for r in full_test if r.get("topology_exact")))
            topo_val = topo_val_n == len(full_val)
            topo_test = topo_test_n == len(full_test)
            mean_val = float(np.mean([r["surface_rms"] for r in full_val]))
            mean_test = float(np.mean([r["surface_rms"] for r in full_test]))
            max_val = float(max(r["surface_max"] for r in full_val))
            max_test = float(max(r["surface_max"] for r in full_test))
            add("geometric_error_validation_val", val_pass,
                f"{len(full_val)} val shapes mean RMS {mean_val:.4f}, max detail error {max_val:.4f} (limits 0.025/0.09)")
            add("geometric_error_validation_test", test_pass,
                f"{len(full_test)} test shapes mean RMS {mean_test:.4f}, max detail error {max_test:.4f} (limits 0.025/0.09)")
            add("topology_validation", bool(topo_val and topo_test),
                f"val exact {topo_val_n}/{len(full_val)}, test exact {topo_test_n}/{len(full_test)} (strict all-shape topology check)")
        except Exception as exc:
            add("geometric_error_validation_val", False, f"exception: {exc}")
            add("geometric_error_validation_test", False, f"exception: {exc}")
            add("topology_validation", False, f"exception: {exc}")

    # 4 GPU differential tests (actual Vulkan)
    gpu_summary = None
    if model is not None and run_gpu:
        try:
            gr = ggpu.measure_model_gpu(model, shape, width=48, height=36, iters=1, warmup=0,
                                        include_march=True, include_radv=False)
            gpu_summary = gr
            ok = bool(gr["eval"].get("ok") and gr["march"].get("ok") and
                      gr["eval"].get("cpu_gpu_max_abs_diff", 1.0) < 1e-3 and
                      gr["march"].get("hit_mask_iou", 0.0) >= 0.99)
            add("gpu_differential", ok,
                f"eval diff={gr['eval'].get('cpu_gpu_max_abs_diff')}, march IoU={gr['march'].get('hit_mask_iou')}, GPU eval ms={gr['eval'].get('gpu_ms_median')}")
        except Exception as exc:
            add("gpu_differential", False, f"exception: {exc}")
    elif model is not None:
        add("gpu_differential", False, "GPU check disabled by request; cannot pass gate")

    # 8 performance benchmarks record
    if model is not None:
        try:
            raw = ops.serialize_container(model, shape, "promotion")
            t0 = time.perf_counter(); ops.decode_container(raw["raw"]); dec_ms = (time.perf_counter() - t0) * 1000
            add("performance_benchmarked", True, f"bytes={raw['raw_bytes']}, decode_ms={dec_ms:.3f}")
        except Exception as exc:
            add("performance_benchmarked", False, str(exc))

    # 9 compatibility / production immutability / no neural runtime
    add("production_inventory_unchanged", bool(production_inventory_hash == expected_production_hash),
        f"{production_inventory_hash[:16]} vs expected {expected_production_hash[:16]}")
    neural_ops = [n.op for n in genome.nodes if "neural" in n.op.lower()]
    add("no_runtime_neural_inference", len(neural_ops) == 0, f"neural ops in genome={neural_ops}")
    add("experimental_format_isolated", bool(genome.meta.get("not_production_format", True)),
        "GEA1 experimental container; no .sdfc/FLDD modification")

    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    automated_pass = passed == total
    return {
        "candidate_signature": genome.signature(),
        "genome": genome.to_dict(),
        "shape": shape,
        "gate_shapes_val": list(gate_shapes_val),
        "gate_shapes_test": list(gate_shapes_test),
        "checks": checks,
        "passed": passed, "total": total,
        "automated_checks_passed": bool(automated_pass),
        "human_approved": False,
        "production_integration_performed": False,
        "promotion_status": "pending_human_review" if automated_pass else "blocked_automated_checks_failed",
        "required_action": "Explicit human review and approval required before any production integration; automated checks alone never promote.",
        "gpu_summary": gpu_summary,
    }


def compact_full_metrics_row(model: ops.BaseModel, split: Dict[str, Any], part: str) -> Dict[str, Any]:
    m = ops.me.evaluate_field_fn(model.field, split, part=part, full=True, timing=True)
    return ev.compact_full_metrics(m)


def export_algorithm_library(path: Path, entries: Sequence[Dict[str, Any]],
                             dataset_hash: str, source_revision: str) -> Dict[str, Any]:
    doc = {
        "schema": "ge-algorithm-library-v1",
        "dataset_hash": dataset_hash,
        "source_revision": source_revision,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "algorithms": list(entries),
    }
    path.write_text(json.dumps(doc, indent=2) + "\n")
    return {"path": str(path), "algorithm_count": len(entries), "bytes": path.stat().st_size}


def load_algorithm_library(path: Path) -> List[Dict[str, Any]]:
    doc = json.loads(Path(path).read_text())
    out = []
    for e in doc.get("algorithms", []):
        g = gg.Genome.from_dict(e["genome"])
        out.append({**e, "genome_object": g})
    return out
