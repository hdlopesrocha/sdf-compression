#!/usr/bin/env python3
"""Complete Prompt 16 experimental ecosystem: benchmark baselines, seeded
multiobjective evolution, geometry-conditioned specialization, mathematical
composition, hypothesis generation/testing, CEGIS, knowledge transfer,
ablations, resource/GPU validation, promotion gate and reusable library."""
from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(HERE), str(ROOT / "tools" / "report_prototypes" / "procedural_discovery"),
           str(ROOT / "tools" / "report_prototypes" / "structure"),
           str(ROOT / "tools" / "report_prototypes" / "information_theory"),
           str(ROOT / "tools" / "report_prototypes" / "universal_geometry"),
           str(ROOT / "tools" / "report_prototypes" / "universal_compiler"),
           str(ROOT / "tools" / "report_prototypes" / "compiler"),
           str(ROOT / "tools" / "report_prototypes" / "multiresolution")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ge_dataset as gd
import ge_operations as ops
import ge_genome as gg
import ge_evolution as ev
import ge_knowledge as kn
import ge_gpu as ggpu
import it_codecs as itc
import model_wrappers as mw
import metrics_eval as me

SCHEMA = "ge-geometry-evolution-results-v1"
PROD_BASELINE_HASH = "b9a7c03822460a015ef46c029a0b038c04fe8b4073187aa8b12979138c03c9c5"


def sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bytes):
        return f"<{len(obj)} bytes>"
    return obj


def production_inventory(root: Path = ROOT) -> Dict[str, Any]:
    paths = []
    for rel in ("src", "include", "shaders", "assets/algorithms"):
        p = root / rel
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix not in (".pyc", ".o"):
                    paths.append(f)
        elif p.is_file():
            paths.append(p)
    for rel in ("CMakeLists.txt",):
        p = root / rel
        if p.is_file():
            paths.append(p)
    h = hashlib.sha256(); listed = []
    for f in sorted(set(paths)):
        rel = str(f.relative_to(root)); fb = hashlib.sha256(f.read_bytes()).hexdigest()
        h.update(rel.encode()); h.update(fb.encode())
        listed.append({"path": rel, "sha256": fb})
    return {"combined_sha256": h.hexdigest(), "file_count": len(listed)}


def git_revision() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def make_chain(specs: Sequence[Tuple[str, Dict[str, Any]]]) -> gg.Genome:
    nodes = []
    for i, (op, params) in enumerate(specs):
        nodes.append(gg.GNode(i, op, [] if i == 0 else [i - 1], dict(params)))
    g = gg.Genome(nodes, len(nodes) - 1)
    g.validate()
    return g.prune_renumber()


def curated_seed_genomes(rng: np.random.Generator) -> List[gg.Genome]:
    all_seeds = {g.meta.get("seed_name"): g for g in gg.seed_genomes(rng)}
    order = ["primitive", "structural2", "poly_d4_t16", "fourier_t24", "rbf32",
             "local_taylor_2x2", "grid24_q8_entropy", "grid24_q8_dictionary",
             "grid24_q8_residual12", "grid24_adaptive", "primitive_residual",
             "poly_quant_residual_entropy", "fourier_residual_local_entropy",
             "grid24_gpu_int8_residual_entropy", "grid16_hierarchical",
             "hybrid_blend_poly_fourier"]
    return [all_seeds[k].clone() for k in order if k in all_seeds]


def compact_metrics_row(m: Dict[str, Any]) -> Dict[str, Any]:
    return ev.compact_full_metrics(m)


def _baseline_specs() -> List[Tuple[str, str, Dict[str, Any], Dict[str, Any]]]:
    return [
        ("existing_float32_grid_N24", "float32_grid", {}, {"N": 24}),
        ("existing_quantized_grid_N24_b6_huffman", "grid", {}, {"N": 24, "bits": 6}),
        ("existing_quantized_grid_N24_b8_huffman", "grid", {}, {"N": 24, "bits": 8}),
        ("existing_hierarchical_grid_12_24_b8", "hierarchical", {"levels": [12, 24], "bits": 8}, {}),
        ("existing_block_dictionary_N24_b8", "dictionary", {"N": 24, "bits": 8, "block": 4}, {}),
        ("existing_usir_grid_d12", "usir_sdf", {"kind": "grid", "dim": 12}, {}),
        ("existing_polynomial_implicit_d4", "polynomial_implicit", {"degree": 4}, {}),
        ("existing_compact_rbf_32", "compact_rbf", {"n_centers": 32, "support": 0.9}, {}),
        ("existing_local_taylor_3x3x3_d3", "local_taylor_field", {"cells": (3, 3, 3), "degree": 3}, {}),
        ("existing_structural_program_p2", "structural_program", {"max_primitives": 2, "segment_k": 2}, {}),
    ]


def evaluate_existing_baselines(dataset: Dict[str, Any], log=print) -> Dict[str, Any]:
    t0 = time.perf_counter()
    names = dataset["shape_names"]
    specs = _baseline_specs()
    rows_by_alg: Dict[str, List[Dict[str, Any]]] = {s[0]: [] for s in specs}
    for name in names:
        sp = dataset["shapes"][name]
        for method, family, cfg, extra in specs:
            try:
                t_enc = time.perf_counter()
                if family == "float32_grid":
                    codec, stats, _ = itc.wrap_simple_existing_grid_baseline(name, sp["_fn"], extra["N"])
                elif family == "grid":
                    codec, stats, _ = itc.wrap_grid_codec(name, extra["N"], extra["bits"], block=4,
                                                          predictor="none", entropy="huffman", fn=sp["_fn"])
                elif family == "hierarchical":
                    codec, stats, _ = itc.wrap_hierarchical_codec(name, sp["_fn"], cfg["levels"],
                                                                  bits=cfg["bits"], predictor="none", entropy="huffman")
                elif family == "dictionary":
                    codec, stats, _ = itc.wrap_dictionary_codec(name, sp["_fn"], cfg["N"], cfg["bits"],
                                                                cfg["block"], entropy="huffman")
                else:
                    adapter, fit_sec = mw.fit_existing_adapter(sp, name, family, cfg)
                    w = mw.wrap_existing_codec(name, adapter, cfg)
                    codec = w["codec"]; stats = w["serialized"]
                enc_sec = time.perf_counter() - t_enc
                vm = me.evaluate_field_fn(codec.field, sp, part="val", full=False, timing=False)
                tm = me.evaluate_field_fn(codec.field, sp, part="test", full=True, timing=True)
                if family == "float32_grid":
                    dec_sec = getattr(codec, "decode_sec", None)
                elif family in ("grid", "hierarchical", "dictionary"):
                    dec_sec = getattr(codec, "decode_sec", None)
                else:
                    dec_sec = w.get("decode_sec") if 'w' in locals() else None
                rows_by_alg[method].append({
                    "shape": name, "method": method, "family": family,
                    "bytes": int(stats.get("raw_bytes", 0)), "zlib_bytes": int(stats.get("zlib_bytes", 0)),
                    "encode_sec": enc_sec,
                    "decode_ms": (float(dec_sec) * 1000.0) if dec_sec is not None else None,
                    "compression_ratio": int(stats.get("raw_bytes", 0)) / ev.REFERENCE_RAW_GRID_BYTES,
                    "val": {k: vm.get(k) for k in ("surface_rms", "surface_max", "field_rmse", "sign_mismatch_fraction", "target_passed")},
                    "test": compact_metrics_row(tm),
                    "error": None,
                })
            except Exception as exc:
                rows_by_alg[method].append({"shape": name, "method": method, "family": family, "error": str(exc)})
    summaries = []
    for method, family, cfg, extra in specs:
        rows = [r for r in rows_by_alg[method] if r.get("error") is None]
        if not rows:
            summaries.append({"method": method, "family": family, "rows": 0, "errors": len(rows_by_alg[method])})
            continue
        summaries.append({
            "method": method, "family": family, "rows": len(rows),
            "mean_bytes": float(np.mean([r["bytes"] for r in rows])),
            "mean_zlib_bytes": float(np.mean([r["zlib_bytes"] for r in rows])),
            "mean_compression_ratio": float(np.mean([r["compression_ratio"] for r in rows])),
            "mean_surface_rms": float(np.mean([r["test"]["surface_rms"] for r in rows])),
            "mean_surface_max": float(np.mean([r["test"]["surface_max"] for r in rows])),
            "mean_normal_deg": float(np.mean([r["test"].get("normal_mean_deg") or 0 for r in rows])),
            "mean_sign_mismatch": float(np.mean([r["test"].get("sign_mismatch_fraction") or 0 for r in rows])),
            "topology_exact_count": int(sum(1 for r in rows if r["test"].get("topology_exact"))),
            "test_target_pass_count": int(sum(1 for r in rows if r["test"].get("target_passed"))),
            "mean_decode_ms": float(np.mean([r.get("decode_ms") or 0.0 for r in rows])),
            "mean_memory_est_bytes": float(np.mean([r["bytes"] * 4 for r in rows])),
        })
    log(f"[baselines] evaluated {len(specs)} codecs x {len(names)} shapes in {time.perf_counter()-t0:.1f}s")
    return {"rows_by_algorithm": rows_by_alg, "summaries": summaries, "specs": [s[0] for s in specs],
            "runtime_sec": time.perf_counter() - t0}


def run_pilot(engine: ev.EvaluationEngine, dataset: Dict[str, Any], dev_shapes: Sequence[str],
              seed: int = 20261230, n_random: int = 26, log=print) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 7)
    genomes = curated_seed_genomes(rng)
    attempts = 0
    while len(genomes) < len(curated_seed_genomes(rng)) + n_random and attempts < n_random * 10:
        attempts += 1
        g = gg.random_genome(rng, max_len=3)
        try:
            g.validate(); genomes.append(g)
        except Exception:
            pass
    records = []
    seen = set()
    for g in genomes:
        sig = g.signature()
        if sig in seen:
            continue
        seen.add(sig)
        try:
            evr = engine.evaluate(g, dev_shapes, part="val", fast=True)
        except Exception:
            continue
        records.append({"genome": g, "signature": sig, "eval": evr, "score": ev.candidate_score(evr)})
    guide = ev.train_neural_guide(records, seed=seed + 11)
    log(f"[pilot] evaluated {len(records)} candidates on {len(dev_shapes)} shapes in {time.perf_counter()-t0:.1f}s; neural={guide.get('ok')}")
    return {"records": records, "neural_guide": guide, "runtime_sec": time.perf_counter() - t0,
            "dev_shapes": list(dev_shapes), "candidate_count": len(records)}


def make_composition_specs() -> List[Dict[str, Any]]:
    specs = []
    def add(name, base, hybrid, auxiliary=None, target_domain=None):
        specs.append({"name": name, "base": base, "hybrid": hybrid, "auxiliary": auxiliary,
                      "target_domain": target_domain})
    add("fourier_plus_local_poly",
        make_chain([("source_fourier", {"terms": 24, "maxfreq": 2})]),
        make_chain([("source_fourier", {"terms": 24, "maxfreq": 2}),
                    ("local_residual_poly", {"cells": 2, "degree": 2, "bits": 8}),
                    ("entropy_codec", {"method": "zlib"})]))
    add("primitive_plus_sparse_residual",
        make_chain([("source_primitive", {"refine": 1})]),
        make_chain([("source_primitive", {"refine": 1}),
                    ("residual_sparse", {"N": 12, "bits": 8, "threshold": 0.01}),
                    ("entropy_codec", {"method": "zlib"})]))
    add("grid_hierarchical_detail",
        make_chain([("source_grid", {"N": 24}), ("quantize_grid", {"bits": 8, "block": 4}),
                    ("entropy_codec", {"method": "zlib"})]),
        make_chain([("source_grid", {"N": 24}), ("quantize_grid", {"bits": 8, "block": 4}),
                    ("hierarchical_detail", {"coarse": 8, "fine": 16, "bits": 6}),
                    ("entropy_codec", {"method": "zlib"})]))
    add("poly_plus_grid_residual",
        make_chain([("source_poly", {"degree": 4, "terms": 16})]),
        make_chain([("source_poly", {"degree": 4, "terms": 16}),
                    ("residual_grid", {"N": 12, "bits": 8, "block": 4}),
                    ("entropy_codec", {"method": "zlib"})]))
    add("structural_plus_adaptive_grid",
        make_chain([("source_structural", {"budget": 2, "fold": True})]),
        make_chain([("source_structural", {"budget": 2, "fold": True}),
                    ("grid_resample", {"N": 24}),
                    ("adaptive_quantize_grid", {"min_bits": 4, "max_bits": 8, "block": 4}),
                    ("entropy_codec", {"method": "zlib"})]))
    add("quantized_grid_plus_dictionary",
        make_chain([("source_grid", {"N": 24}), ("quantize_grid", {"bits": 8, "block": 4}),
                    ("entropy_codec", {"method": "zlib"})]),
        make_chain([("source_grid", {"N": 24}), ("quantize_grid", {"bits": 8, "block": 4}),
                    ("dictionary_codec", {"bits": 8, "block": 4, "entropy": "zlib"})]))
    add("poly_quant_plus_residual",
        make_chain([("source_poly", {"degree": 4, "terms": 16}),
                    ("quantize_params", {"bits": 8})]),
        make_chain([("source_poly", {"degree": 4, "terms": 16}),
                    ("quantize_params", {"bits": 8}),
                    ("residual_grid", {"N": 12, "bits": 8, "block": 4}),
                    ("entropy_codec", {"method": "zlib"})]))
    add("double_residual_fourier",
        make_chain([("source_fourier", {"terms": 24, "maxfreq": 2}),
                    ("residual_grid", {"N": 12, "bits": 8, "block": 4})]),
        make_chain([("source_fourier", {"terms": 24, "maxfreq": 2}),
                    ("residual_grid", {"N": 12, "bits": 8, "block": 4}),
                    ("local_residual_poly", {"cells": 2, "degree": 2, "bits": 8}),
                    ("entropy_codec", {"method": "zlib"})]))
    add("primitive_grid_gpu_fp16",
        make_chain([("source_primitive", {"refine": 1})]),
        make_chain([("source_primitive", {"refine": 1}),
                    ("grid_resample", {"N": 24}),
                    ("gpu_pack", {"format": "fp16"}),
                    ("entropy_codec", {"method": "zlib"})]))
    add("rbf_sparse_plus_hierarchical",
        make_chain([("source_rbf", {"centers": 16, "support": 0.9})]),
        make_chain([("source_rbf", {"centers": 16, "support": 0.9}),
                    ("residual_sparse", {"N": 12, "bits": 8, "threshold": 0.01}),
                    ("hierarchical_detail", {"coarse": 8, "fine": 16, "bits": 6}),
                    ("entropy_codec", {"method": "zlib"})]))
    add("blend_poly_fourier",
        make_chain([("source_poly", {"degree": 4, "terms": 16})]),
        gg.Genome([gg.GNode(0, "source_poly", [], {"degree": 4, "terms": 16}),
                   gg.GNode(1, "source_fourier", [], {"terms": 24, "maxfreq": 2}),
                   gg.GNode(2, "blend_hybrid", [0, 1], {"mode": "weighted", "weight": 0.5})], 2),
        auxiliary=make_chain([("source_fourier", {"terms": 24, "maxfreq": 2})]))
    return specs


def compact_candidate(genome: gg.Genome, evr: Dict[str, Any]) -> Dict[str, Any]:
    return kn.summarize_candidate(genome, evr)


def run_composition_experiment(engine: ev.EvaluationEngine, dataset: Dict[str, Any], log=print) -> Dict[str, Any]:
    t0 = time.perf_counter()
    shapes = dataset["shape_names"]
    rows = []
    for spec in make_composition_specs():
        base = spec["base"]; hyb = spec["hybrid"]; aux = spec["auxiliary"]
        try:
            rb = engine.evaluate(base, shapes, part="val", fast=True)
            rh = engine.evaluate(hyb, shapes, part="val", fast=True)
            ra = engine.evaluate(aux, shapes, part="val", fast=True) if aux is not None else None
            def dom(h, b, a=None):
                objs = [h["bytes"], h["surface_rms"]]
                bojs = [b["bytes"], b["surface_rms"]]
                aojs = [a["bytes"], a["surface_rms"]] if a else None
                nonworse_b = all(x <= y + 1e-12 for x, y in zip(objs, bojs))
                strict_b = any(x < y - 1e-12 for x, y in zip(objs, bojs))
                strict_a = True
                if aojs:
                    nonworse_a = all(x <= y + 1e-12 for x, y in zip(objs, aojs))
                    strict_a = any(x < y - 1e-12 for x, y in zip(objs, aojs))
                    return bool(nonworse_b and strict_b and nonworse_a and strict_a)
                return bool(nonworse_b and strict_b)
            rows.append({
                "name": spec["name"],
                "base": compact_candidate(base, rb),
                "hybrid": compact_candidate(hyb, rh),
                "auxiliary": compact_candidate(aux, ra) if aux is not None else None,
                "deltas_vs_base": {
                    "bytes": rh["bytes"] - rb["bytes"], "bytes_fraction": (rh["bytes"] - rb["bytes"]) / max(rb["bytes"], 1.0),
                    "surface_rms": rh["surface_rms"] - rb["surface_rms"],
                    "surface_max": rh["surface_max"] - rb["surface_max"],
                    "sign_mismatch": rh["sign_mismatch"] - rb["sign_mismatch"],
                    "gpu_ms_surrogate": rh["gpu_ms_surrogate"] - rb["gpu_ms_surrogate"],
                    "feasible_gain": int(rh["feasible"]) - int(rb["feasible"]),
                },
                "hybrid_dominates_base": dom(rh, rb),
                "hybrid_dominates_all_components": dom(rh, rb, ra) if ra is not None else dom(rh, rb),
                "meaningful_advantage": bool((rh["feasible"] and not rb["feasible"]) or
                                             (rh["bytes"] < rb["bytes"] * 0.95 and rh["surface_rms"] <= rb["surface_rms"] * 1.05) or
                                             (rh["surface_rms"] < rb["surface_rms"] * 0.85 and rh["bytes"] <= rb["bytes"] * 1.25)),
            })
        except Exception as exc:
            rows.append({"name": spec["name"], "error": str(exc)})
    valid = [r for r in rows if "error" not in r]
    summary = {
        "combinations": len(rows), "valid": len(valid),
        "meaningful_advantages": int(sum(1 for r in valid if r["meaningful_advantage"])),
        "hybrid_dominates_base": int(sum(1 for r in valid if r["hybrid_dominates_base"])),
        "hybrid_dominates_all_components": int(sum(1 for r in valid if r["hybrid_dominates_all_components"])),
        "mean_bytes_delta": float(np.mean([r["deltas_vs_base"]["bytes"] for r in valid])) if valid else None,
        "mean_rms_delta": float(np.mean([r["deltas_vs_base"]["surface_rms"] for r in valid])) if valid else None,
    }
    log(f"[composition] {summary['combinations']} combinations, advantages={summary['meaningful_advantages']}, dominates={summary['hybrid_dominates_base']}")
    return {"rows": rows, "summary": summary, "runtime_sec": time.perf_counter() - t0}


def hypothesis_candidate_map() -> Dict[str, Dict[str, Any]]:
    """Concrete genomes/baselines/shapes used to test each hypothesis tag."""
    mech_shapes = ["mechanical_assembly", "aircraft_assembly", "mixed_smooth_sharp"]
    high_shapes = ["high_curvature_ripple", "adversarial_rock", "rabbit"]
    rep_shapes = ["rotational_ring6", "grid_2x3_spheres", "repeated_architecture"]
    org_shapes = ["rabbit", "procedural_tree", "humanoid_figure"]
    all_dev = ["sphere", "rabbit", "aircraft_assembly", "repeated_architecture", "rotational_ring6", "high_curvature_ripple"]
    return {
        "hierarchical_detail_on_hard_domain": {
            "shapes": high_shapes,
            "candidate": make_chain([("source_fourier", {"terms": 24, "maxfreq": 2}),
                                     ("hierarchical_detail", {"coarse": 8, "fine": 16, "bits": 8}),
                                     ("entropy_codec", {"method": "zlib"})]),
            "baseline": make_chain([("source_fourier", {"terms": 24, "maxfreq": 2}),
                                    ("residual_grid", {"N": 12, "bits": 8, "block": 4}),
                                    ("entropy_codec", {"method": "zlib"})]),
        },
        "local_residual_poly_on_mechanical": {
            "shapes": mech_shapes,
            "candidate": make_chain([("source_poly", {"degree": 4, "terms": 16}),
                                     ("local_residual_poly", {"cells": 2, "degree": 2, "bits": 8}),
                                     ("entropy_codec", {"method": "zlib"})]),
            "baseline": make_chain([("source_poly", {"degree": 4, "terms": 16}),
                                    ("residual_grid", {"N": 12, "bits": 8, "block": 4}),
                                    ("entropy_codec", {"method": "zlib"})]),
        },
        "dictionary_coding_repeated_arch": {
            "shapes": rep_shapes,
            "candidate": make_chain([("source_grid", {"N": 24}), ("quantize_grid", {"bits": 8, "block": 4}),
                                     ("dictionary_codec", {"bits": 8, "block": 4, "entropy": "zlib"})]),
            "baseline": make_chain([("source_grid", {"N": 24}), ("quantize_grid", {"bits": 8, "block": 4}),
                                    ("entropy_codec", {"method": "zlib"})]),
        },
        "huffman_vs_zlib_small_models": {
            "shapes": all_dev,
            "candidate": make_chain([("source_poly", {"degree": 4, "terms": 16}), ("quantize_params", {"bits": 8}),
                                     ("entropy_codec", {"method": "huffman"})]),
            "baseline": make_chain([("source_poly", {"degree": 4, "terms": 16}), ("quantize_params", {"bits": 8}),
                                    ("entropy_codec", {"method": "zlib"})]),
        },
        "gpu_layout_tradeoff": {
            "shapes": rep_shapes,
            "candidate": make_chain([("source_grid", {"N": 24}), ("gpu_pack", {"format": "fp16"}),
                                     ("entropy_codec", {"method": "zlib"})]),
            "baseline": make_chain([("source_grid", {"N": 24}), ("quantize_grid", {"bits": 8, "block": 4}),
                                    ("entropy_codec", {"method": "zlib"})]),
        },
        "procedural_sparse_residual_organic": {
            "shapes": org_shapes,
            "candidate": make_chain([("source_structural", {"budget": 2, "fold": True}),
                                     ("residual_sparse", {"N": 12, "bits": 8, "threshold": 0.01}),
                                     ("entropy_codec", {"method": "zlib"})]),
            "baseline": make_chain([("source_structural", {"budget": 2, "fold": True})]),
        },
        "adaptive_quantization_low_bits": {
            "shapes": all_dev,
            "candidate": make_chain([("source_grid", {"N": 24}),
                                     ("adaptive_quantize_grid", {"min_bits": 4, "max_bits": 8, "block": 4}),
                                     ("entropy_codec", {"method": "zlib"})]),
            "baseline": make_chain([("source_grid", {"N": 24}), ("quantize_grid", {"bits": 8, "block": 4}),
                                    ("entropy_codec", {"method": "zlib"})]),
        },
        "hybrid_blend_composition": {
            "shapes": all_dev,
            "candidate": gg.Genome([gg.GNode(0, "source_poly", [], {"degree": 4, "terms": 16}),
                                    gg.GNode(1, "source_fourier", [], {"terms": 24, "maxfreq": 2}),
                                    gg.GNode(2, "blend_hybrid", [0, 1], {"mode": "weighted", "weight": 0.5})], 2),
            "baseline": make_chain([("source_poly", {"degree": 4, "terms": 16})]),
        },
    }


def run_hypotheses(engine: ev.EvaluationEngine, dataset: Dict[str, Any], archive: kn.KnowledgeArchive,
                   benchmark_rows: Sequence[Dict[str, Any]], dev_shapes: Sequence[str],
                   knowledge_archive_dir: Optional[Path] = None, log=print) -> Dict[str, Any]:
    t0 = time.perf_counter()
    hg = kn.HypothesisGenerator(dataset, archive)
    hypotheses = hg.generate(benchmark_rows)
    cmap = hypothesis_candidate_map()
    tested = []
    experiment_records = []
    all_shapes = dataset["shape_names"]
    for h in hypotheses[:8]:
        tag = h["tag"]
        if tag not in cmap:
            h["status"] = "untestable_no_factory"; tested.append(h); continue
        spec = cmap[tag]
        cand = spec["candidate"]; base = spec["baseline"]; shapes = spec["shapes"]
        res = kn.evaluate_hypothesis_candidate(engine, cand, shapes, base)
        delta = res.get("deltas", {})
        rh = res["candidate"]; rb = res["baseline"]
        base_rms = max(rb["surface_rms"], 1e-12)
        base_bytes = max(rb["bytes"], 1e-9)
        bytes_ratio = rh["bytes"] / base_bytes
        topo_ok = (rh.get("topology_exact_fraction") or 0.0) >= (rb.get("topology_exact_fraction") or 0.0) - 1e-9
        normal_delta = (rh.get("normal_mean_deg") or 0.0) - (rb.get("normal_mean_deg") or 0.0)
        normal_ok = normal_delta <= 8.0  # bounded normal degradation (<=8 degrees)
        feasible_gain = rh["feasible"] and not rb["feasible"]
        if tag == "hierarchical_detail_on_hard_domain":
            # stated: >=20% lower surface RMS at <=1.5x bytes, or a feasibility gain
            supported = (rh["surface_rms"] <= 0.80 * rb["surface_rms"] and bytes_ratio <= 1.5) or feasible_gain
            criteria_eval = {"rms_reduction_fraction": 1.0 - rh["surface_rms"] / base_rms,
                             "bytes_ratio": bytes_ratio, "feasible_gain": int(feasible_gain)}
        elif tag == "local_residual_poly_on_mechanical":
            # stated: lower RMS/max, non-increasing topology mismatch, bounded normal error
            supported = (rh["surface_rms"] < rb["surface_rms"] and rh["surface_max"] <= rb["surface_max"] * 1.02 and
                         topo_ok and normal_ok) or feasible_gain
            criteria_eval = {"rms_delta": delta["surface_rms"], "normal_delta_deg": delta.get("normal_mean_deg"),
                             "topology_delta": delta.get("topology_exact_fraction"), "feasible_gain": int(feasible_gain)}
        elif tag == "procedural_sparse_residual_organic":
            # stated: reduce RMS below procedural and spectral baselines while keeping bytes within 2x
            supported = (rh["surface_rms"] < rb["surface_rms"] - 0.002 and bytes_ratio <= 2.0 and topo_ok) or feasible_gain
            criteria_eval = {"rms_delta": delta["surface_rms"], "bytes_ratio": bytes_ratio, "feasible_gain": int(feasible_gain)}
        elif tag == "dictionary_coding_repeated_arch":
            supported = delta.get("bytes_fraction", 1) <= -0.10 and delta.get("surface_rms", 9) <= 1e-4 and topo_ok
            criteria_eval = {"bytes_fraction": delta.get("bytes_fraction"), "rms_delta": delta["surface_rms"]}
        elif tag == "huffman_vs_zlib_small_models":
            supported = delta.get("bytes", 1) < 0 and abs(delta.get("surface_rms", 1)) <= 1e-9
            criteria_eval = {"bytes_delta": delta.get("bytes"), "rms_delta": delta["surface_rms"]}
        elif tag == "gpu_layout_tradeoff":
            # stated: reduce storage at acceptable error, or lower GPU cost at <=5% byte overhead, and later confirm with Vulkan
            supported = ((rh["bytes"] <= rb["bytes"] and rh["surface_rms"] <= 0.025 and rh["surface_rms"] <= rb["surface_rms"] + 0.001) or
                         (rh["gpu_ms_surrogate"] < rb["gpu_ms_surrogate"] and bytes_ratio <= 1.05 and rh["surface_rms"] <= 0.025))
            criteria_eval = {"bytes_ratio": bytes_ratio, "gpu_surrogate_delta": delta.get("gpu_ms_surrogate"),
                             "rms_delta": delta["surface_rms"]}
        elif tag == "adaptive_quantization_low_bits":
            dominates = (rh["bytes"] <= rb["bytes"] and rh["surface_rms"] <= rb["surface_rms"] and
                         (rh["bytes"] < rb["bytes"] - 1e-6 or rh["surface_rms"] < rb["surface_rms"] - 1e-6))
            supported = dominates or feasible_gain
            criteria_eval = {"bytes_ratio": bytes_ratio, "rms_delta": delta["surface_rms"], "pareto_dominates": bool(dominates)}
        else:  # hybrid_blend_composition: must strictly dominate the component(s) in bytes+RMS
            comp_ok = True
            if res.get("baseline") is not None and res.get("candidate") is not None:
                comp_ok = rh["bytes"] <= rb["bytes"] and rh["surface_rms"] <= rb["surface_rms"]
            supported = comp_ok and (rh["bytes"] < rb["bytes"] - 1e-6 or rh["surface_rms"] < rb["surface_rms"] - 1e-6)
            criteria_eval = {"bytes_ratio": bytes_ratio, "rms_delta": delta["surface_rms"]}
        h["criteria_evaluation"] = criteria_eval
        h["status"] = "supported" if supported else "rejected"
        h["outcome"] = res
        exp_id = f"GE-EXP-H{len(experiment_records)+1:02d}"
        rec = {
            "experiment_id": exp_id, "hypothesis_id": h["id"], "tag": tag,
            "dataset_hash": dataset["dataset_hash"], "seed": 20261230,
            "config": {"shapes": shapes, "candidate_signature": cand.signature(),
                       "baseline_signature": base.signature(), "candidate_ops": [n.op for n in cand.nodes],
                       "baseline_ops": [n.op for n in base.nodes]},
            "measured": res, "outcome": h["status"],
            "source_revision": git_revision(),
        }
        h["experiment_id"] = exp_id
        experiment_records.append(rec)
        tested.append(h)
    # follow-up hypotheses generated from observed outcomes
    follow = hg.generate(benchmark_rows, per_domain=None, prior_outcomes=tested)[:3]
    for f in follow:
        f["status"] = "proposed_follow_up"
    valid_test = [h for h in tested if h["status"] in ("supported", "rejected")]
    log(f"[hypotheses] tested {len(valid_test)} hypotheses; supported={sum(1 for h in valid_test if h['status']=='supported')}, rejected={sum(1 for h in valid_test if h['status']=='rejected')}")
    return {"hypotheses_tested": tested, "follow_up_hypotheses": follow,
            "experiment_records": experiment_records,
            "summary": {"total_proposed": len(hypotheses), "tested": len(valid_test),
                        "supported": sum(1 for h in valid_test if h["status"] == "supported"),
                        "rejected": sum(1 for h in valid_test if h["status"] == "rejected"),
                        "follow_up": len(follow)},
            "runtime_sec": time.perf_counter() - t0}


def run_cegis_experiment(engine: ev.EvaluationEngine, dataset: Dict[str, Any], seed: int = 20261230, log=print) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 31)
    # start from a deliberately weak primitive / spectral baseline that can fail
    initial = make_chain([("source_local_taylor", {"cells": 2, "degree": 2})])
    shapes = ["rabbit", "aircraft_assembly", "high_curvature_ripple", "repeated_architecture"]
    initial_eval = engine.evaluate(initial, shapes, part="val", fast=True)
    def cegis_loop():
        cur = initial.clone(); cur_eval = initial_eval
        hist = [{"step": 0, "signature": cur.signature(),
                 "bytes": cur_eval["bytes"], "surface_rms": cur_eval["surface_rms"],
                 "feasible": cur_eval["feasible"], "violation": cur_eval["violation"],
                 "score": ev.candidate_score(cur_eval), "failure_modes": ev.diagnose_failure(cur_eval)}]
        for step in range(1, 5):
            best = None
            for _ in range(4):
                c = ev.counterexample_mutation(cur, cur_eval, rng)
                if c is None:
                    continue
                try:
                    c.validate(); c_eval = engine.evaluate(c, shapes, part="val", fast=True)
                except Exception:
                    continue
                sc = ev.candidate_score(c_eval)
                if best is None or (c_eval["feasible"], -c_eval["violation"], -sc) > (best[2]["feasible"], -best[2]["violation"], -best[0]):
                    best = (sc, c, c_eval)
            if best is None:
                break
            sc, child, child_eval = best
            improved = (child_eval["violation"] < cur_eval["violation"] - 1e-6 or
                        sc < ev.candidate_score(cur_eval) - 1e-6 or
                        (child_eval["feasible"] and not cur_eval["feasible"]))
            if improved:
                cur, cur_eval = child, child_eval
            hist.append({"step": step, "accepted": bool(improved), "signature": child.signature(),
                         "bytes": child_eval["bytes"], "surface_rms": child_eval["surface_rms"],
                         "feasible": child_eval["feasible"], "violation": child_eval["violation"],
                         "score": sc, "failure_modes": ev.diagnose_failure(child_eval),
                         "ops": [n.op for n in child.nodes]})
        return cur, cur_eval, hist
    cur, cur_eval, hist = cegis_loop()
    # random mutation baseline at same trial budget
    rng2 = np.random.default_rng(seed + 41)
    rand_cur = initial.clone(); rand_eval = initial_eval
    rand_hist = []
    for step in range(1, 5):
        best = None
        for _ in range(4):
            c = gg.mutate(rand_cur, rng2, use_composition=True)
            if c is None:
                continue
            try:
                c.validate(); ce = engine.evaluate(c, shapes, part="val", fast=True)
            except Exception:
                continue
            sc = ev.candidate_score(ce)
            if best is None or (ce["feasible"], -ce["violation"], -sc) > (best[2]["feasible"], -best[2]["violation"], -best[0]):
                best = (sc, c, ce)
        if best is None:
            break
        sc, child, child_eval = best
        improved = (child_eval["violation"] < rand_eval["violation"] - 1e-6 or
                    sc < ev.candidate_score(rand_eval) - 1e-6 or
                    (child_eval["feasible"] and not rand_eval["feasible"]))
        if improved:
            rand_cur, rand_eval = child, child_eval
        rand_hist.append({"step": step, "accepted": bool(improved), "feasible": child_eval["feasible"],
                          "violation": child_eval["violation"], "score": sc,
                          "surface_rms": child_eval["surface_rms"], "bytes": child_eval["bytes"]})
    out = {
        "shapes": shapes,
        "initial": {"signature": initial.signature(), "bytes": initial_eval["bytes"],
                    "surface_rms": initial_eval["surface_rms"], "feasible": initial_eval["feasible"],
                    "violation": initial_eval["violation"], "failure_modes": ev.diagnose_failure(initial_eval)},
        "cegis": {"final_signature": cur.signature(), "final_genome": cur.to_dict(),
                  "final_bytes": cur_eval["bytes"], "final_rms": cur_eval["surface_rms"],
                  "final_feasible": cur_eval["feasible"], "final_violation": cur_eval["violation"],
                  "final_failure_modes": ev.diagnose_failure(cur_eval), "history": hist},
        "random_baseline": {"final_signature": rand_cur.signature(), "final_bytes": rand_eval["bytes"],
                            "final_rms": rand_eval["surface_rms"], "final_feasible": rand_eval["feasible"],
                            "final_violation": rand_eval["violation"], "history": rand_hist},
        "cegis_improvement": {
            "rms_reduction": initial_eval["surface_rms"] - cur_eval["surface_rms"],
            "violation_reduction": initial_eval["violation"] - cur_eval["violation"],
            "feasible_gain": int(cur_eval["feasible"]) - int(initial_eval["feasible"]),
            "random_rms_reduction": initial_eval["surface_rms"] - rand_eval["surface_rms"],
            "cegis_better_than_random": bool(ev.candidate_score(cur_eval) < ev.candidate_score(rand_eval)),
        },
        "runtime_sec": time.perf_counter() - t0,
    }
    log(f"[cegis] initial rms={initial_eval['surface_rms']:.4f}, final cegis={cur_eval['surface_rms']:.4f}, random={rand_eval['surface_rms']:.4f}")
    return out


def run_transfer_experiment(engine: ev.EvaluationEngine, dataset: Dict[str, Any], knowledge: kn.KnowledgeArchive,
                            neural_guide: Dict[str, Any], source_shapes: Sequence[str],
                            target_domains: Sequence[str], log=print) -> Dict[str, Any]:
    t0 = time.perf_counter()
    source_run = ev.run_evolution(engine, ev.EvolutionConfig(
        name="transfer_source", population_size=10, generations=4, seed=20261230,
        eval_shapes=list(source_shapes), max_candidates=45, max_wall_sec=25,
        use_novelty=True, use_transfer=False, use_composition=True, use_cegis=True,
        use_neural=bool(neural_guide.get("ok")), objective_mode="multi"),
        initial_genomes=curated_seed_genomes(np.random.default_rng(20261231)),
        neural_guide=neural_guide, log=lambda s: None)
    knowledge.add_run(source_run, domain="source_transfer_domain", source_run="transfer_source")
    templates = list(knowledge.transfer_templates)
    rows = []
    for dom in target_domains:
        train_shapes = [s for s in dataset["domains"][dom] if s in dataset["train_shapes"]]
        if not train_shapes:
            train_shapes = dataset["domains"][dom][:2]
        common_shapes = list(train_shapes)
        cfg_base = dict(population_size=8, generations=4, seed=20261230,
                        eval_shapes=train_shapes, max_candidates=35, max_wall_sec=20,
                        use_novelty=True, use_composition=True, use_cegis=True,
                        use_neural=bool(neural_guide.get("ok")), objective_mode="multi")
        run_no = ev.run_evolution(engine, ev.EvolutionConfig(name=f"no_transfer_{dom}", use_transfer=False, **cfg_base),
                                  initial_genomes=curated_seed_genomes(np.random.default_rng(20261232)),
                                  transfer_genomes=None, neural_guide=neural_guide, log=lambda s: None)
        run_tr = ev.run_evolution(engine, ev.EvolutionConfig(name=f"with_transfer_{dom}", use_transfer=True, **cfg_base),
                                  initial_genomes=curated_seed_genomes(np.random.default_rng(20261232)),
                                  transfer_genomes=templates, neural_guide=neural_guide, log=lambda s: None)
        def best_eval(run):
            for key in ("best_by_score", "best_by_bytes", "best_by_error"):
                ind = run.get(key)
                if ind is not None:
                    return ind
            return None
        bn = best_eval(run_no); bt = best_eval(run_tr)
        rows.append({
            "domain": dom, "train_shapes": train_shapes,
            "no_transfer": {"best": compact_candidate(bn["genome"], bn["eval"]) if bn else None,
                            "budget": run_no["budget"], "pareto_size": run_no["pareto_archive_size"],
                            "feasible_archive": run_no["feasible_archive_count"]},
            "with_transfer": {"best": compact_candidate(bt["genome"], bt["eval"]) if bt else None,
                              "transfer_seeds_used": run_tr.get("transfer_seeds_used", 0),
                              "budget": run_tr["budget"], "pareto_size": run_tr["pareto_archive_size"],
                              "feasible_archive": run_tr["feasible_archive_count"]},
        })
    log(f"[transfer] evaluated {len(target_domains)} transfer domains")
    return {"source_shapes": list(source_shapes), "target_domains": list(target_domains),
            "transfer_template_count": len(templates), "rows": rows,
            "runtime_sec": time.perf_counter() - t0}


def run_ablations(engine: ev.EvaluationEngine, dataset: Dict[str, Any], dev_shapes: Sequence[str],
                  neural_guide: Dict[str, Any], transfer_templates: Sequence[gg.Genome],
                  log=print) -> Dict[str, Any]:
    t0 = time.perf_counter()
    common_shapes = list(dev_shapes)
    base_cfg = dict(population_size=10, generations=4, seed=4242, eval_shapes=list(dev_shapes),
                    max_candidates=45, max_wall_sec=22, use_novelty=True, use_transfer=True,
                    use_composition=True, use_cegis=True, use_neural=bool(neural_guide.get("ok")),
                    objective_mode="multi", adaptive_budget=False)
    no_comp_ops = [o for o in ops.OP_CONTRACTS if o not in
                   ("residual_grid", "residual_sparse", "hierarchical_detail", "local_residual_poly", "blend_hybrid")]
    variants = [
        ("full_all_mechanisms", dict(base_cfg), {}),
        ("no_novelty_search", {**base_cfg, "use_novelty": False}, {}),
        ("no_knowledge_transfer", {**base_cfg, "use_transfer": False}, {}),
        ("no_mathematical_composition", {**base_cfg, "use_composition": False}, {"allowed_ops": no_comp_ops}),
        ("no_counterexample_guidance", {**base_cfg, "use_cegis": False}, {}),
        ("no_neural_proposals", {**base_cfg, "use_neural": False}, {}),
        ("single_object_fit", {**base_cfg, "eval_shapes": ["sphere"]}, {}),
        ("single_objective_bytes", {**base_cfg, "objective_mode": "bytes", "use_novelty": False}, {}),
        ("adaptive_resource_budget", {**base_cfg, "adaptive_budget": True}, {}),
        ("random_search", {**base_cfg, "random_search": True, "use_novelty": False, "use_cegis": False,
                           "use_neural": False, "use_transfer": False}, {}),
    ]
    rows = []
    for name, cfg, extra in variants:
        seeds = curated_seed_genomes(np.random.default_rng(4243))
        if extra.get("allowed_ops"):
            seeds = [g for g in seeds if all(n.op in extra["allowed_ops"] for n in g.nodes)]
            # ensure at least one source seed exists
            if not seeds:
                seeds = [gg.Genome([gg.GNode(0, "source_grid", [], {"N": 24})], 0)]
        t1 = time.perf_counter()
        run = ev.run_evolution(engine, ev.EvolutionConfig(name=name, **cfg),
                               initial_genomes=seeds,
                               transfer_genomes=list(transfer_templates) if cfg.get("use_transfer") else None,
                               neural_guide=neural_guide, log=lambda s: None)
        best = None
        for key in ("best_by_bytes", "best_by_error", "best_by_score"):
            if run.get(key) is not None:
                best = run[key]; break
        if best is None:
            records = run.get("population", [])
            best = min(records, key=lambda x: x["score"]) if records else None
        if best is None:
            rows.append({"variant": name, "error": "no population"})
            continue
        # Evaluate selected best on the same common validation set for fair comparison
        common_eval = engine.evaluate(best["genome"], common_shapes, part="val", fast=True)
        train_object_shapes = cfg["eval_shapes"]
        rows.append({
            "variant": name,
            "config": cfg,
            "search": {
                "budget": run["budget"], "pareto_size": run["pareto_archive_size"],
                "feasible_archive_count": run["feasible_archive_count"],
                "novelty_archive_size": run["novelty_archive_size"],
                "qd_bins": len(run["qd_archive"]),
                "transfer_seeds_used": run.get("transfer_seeds_used", 0),
                "all_evaluated_count": run["all_evaluated_count"],
                "wall_sec": time.perf_counter() - t1,
            },
            "best_on_training_eval": {
                "signature": best["genome"].signature(),
                "ops": [n.op for n in best["genome"].nodes],
                "bytes": best["eval"]["bytes"], "surface_rms": best["eval"]["surface_rms"],
                "feasible": best["eval"]["feasible"], "violation": best["eval"]["violation"],
                "score": best["score"],
            },
            "selected_on_common_validation": compact_candidate(best["genome"], common_eval),
            "selected_genome": best["genome"].to_dict(),
        })
    log(f"[ablations] ran {len(rows)} variants in {time.perf_counter()-t0:.1f}s")
    return {"rows": rows, "common_validation_shapes": common_shapes, "runtime_sec": time.perf_counter() - t0}


def run_specialized_evolutions(engine: ev.EvaluationEngine, dataset: Dict[str, Any], neural_guide: Dict[str, Any],
                               transfer_templates: Sequence[gg.Genome], log=print) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rows = []
    winners = {}
    domains = ["primitives", "organic_scanned_vegetation", "mechanical_aircraft",
               "repeated_symmetric", "adversarial_high_frequency"]
    for dom in domains:
        train_shapes = [s for s in dataset["domains"][dom] if s in dataset["train_shapes"]]
        if not train_shapes:
            continue
        held_shapes = [s for s in dataset["domains"][dom] if s in dataset["heldout_shapes"]]
        cfg = ev.EvolutionConfig(
            name=f"specialized_{dom}", population_size=8, generations=4,
            seed=20261230 + int(hashlib.sha256(dom.encode()).hexdigest()[:4], 16) % 1000,
            eval_shapes=train_shapes, max_candidates=35, max_wall_sec=22,
            use_novelty=True, use_transfer=True, use_composition=True, use_cegis=True,
            use_neural=bool(neural_guide.get("ok")), objective_mode="multi")
        run = ev.run_evolution(engine, cfg,
                               initial_genomes=curated_seed_genomes(np.random.default_rng(cfg.seed)),
                               transfer_genomes=list(transfer_templates),
                               neural_guide=neural_guide, log=lambda s: None)
        best = run.get("best_by_bytes") or run.get("best_by_score") or run.get("best_by_error")
        if best is None:
            rows.append({"domain": dom, "error": "no candidate"})
            continue
        winners[dom] = best["genome"]
        eval_held = engine.evaluate(best["genome"], held_shapes, part="val", fast=True) if held_shapes else None
        eval_train = engine.evaluate(best["genome"], train_shapes, part="val", fast=True)
        rows.append({
            "domain": dom, "train_shapes": train_shapes, "heldout_shapes": held_shapes,
            "search": {"budget": run["budget"], "pareto_size": run["pareto_archive_size"],
                       "transfer_seeds_used": run.get("transfer_seeds_used", 0),
                       "generation_logs": run["generation_logs"]},
            "winner": compact_candidate(best["genome"], eval_train),
            "winner_heldout": compact_candidate(best["genome"], eval_held) if eval_held else None,
            "winner_genome": best["genome"].to_dict(),
        })
    log(f"[specialized] {len(rows)} domains in {time.perf_counter()-t0:.1f}s")
    return {"rows": rows, "winners": winners, "runtime_sec": time.perf_counter() - t0}


def evaluate_final_benchmark(engine: ev.EvaluationEngine, dataset: Dict[str, Any],
                             baseline_result: Dict[str, Any],
                             finalists: Dict[str, gg.Genome],
                             gpu_measured_names: Sequence[str],
                             log=print) -> Dict[str, Any]:
    t0 = time.perf_counter()
    shapes = dataset["shape_names"]
    alg_records: Dict[str, Dict[str, Any]] = {}
    for name, genome in finalists.items():
        per_shape = []
        for shape in shapes:
            split = engine.ctx.get_split(shape)
            model = gg.compile_genome(engine.ctx, genome, shape)
            ser = ops.serialize_container(model, shape, "candidate")
            # decode/reconstruction actual measurement
            td0 = time.perf_counter(); hdr, dec = ops.decode_container(ser["raw"]); dec_sec = time.perf_counter() - td0
            Pprobe = np.random.default_rng(91).uniform(-0.5, 0.5, size=(24, 3))
            diff = float(np.max(np.abs(model.field(Pprobe) - dec.field(Pprobe))))
            fm = me.evaluate_field_fn(model.field, split, part="test", full=True, timing=True)
            cm = compact_metrics_row(fm)
            per_shape.append({
                "shape": shape, "domain": dataset["metadata"][shape]["domain"],
                "bytes": ser["raw_bytes"], "zlib_bytes": ser["zlib_bytes"],
                "header_bytes": ser["header_bytes"], "payload_bytes": ser["payload_bytes"],
                "compression_ratio": ser["raw_bytes"] / ev.REFERENCE_RAW_GRID_BYTES,
                "decode_ms": dec_sec * 1000.0, "decode_reconstruction_max_diff": diff,
                "cpu_query_us_per_point": fm.get("cpu_eval_us_per_point"),
                "memory_bytes": model.memory_bytes(), "complexity": model.complexity(),
                "gpu_ms_surrogate": engine.model_gpu_ms(model),
                "gpu_format_feature": model.gpu_features(),
                "metrics": cm,
            })
        def agg(key_fn):
            vals = [key_fn(r) for r in per_shape if key_fn(r) is not None]
            return float(np.mean(vals)) if vals else None
        agg_rec = {
            "name": name, "kind": "evolved_hybrid" if any(n.op in ("residual_grid", "residual_sparse", "hierarchical_detail", "local_residual_poly", "blend_hybrid") for n in genome.nodes) else "evolved",
            "genome": genome.to_dict(), "signature": genome.signature(),
            "ops": [n.op for n in genome.nodes],
            "mean_bytes": agg(lambda r: r["bytes"]), "mean_zlib_bytes": agg(lambda r: r["zlib_bytes"]),
            "mean_compression_ratio": agg(lambda r: r["compression_ratio"]),
            "mean_surface_rms": agg(lambda r: r["metrics"]["surface_rms"]),
            "mean_surface_max": agg(lambda r: max(r["metrics"]["surface_max"] for r in per_shape)),
            "mean_normal_deg": agg(lambda r: r["metrics"].get("normal_mean_deg")),
            "mean_sign_mismatch": agg(lambda r: r["metrics"].get("sign_mismatch_fraction")),
            "topology_exact_count": int(sum(1 for r in per_shape if r["metrics"].get("topology_exact"))),
            "target_pass_count": int(sum(1 for r in per_shape if r["metrics"].get("target_passed"))),
            "mean_thin_recall": agg(lambda r: r["metrics"].get("thin_feature_recall")),
            "mean_decode_ms": agg(lambda r: r["decode_ms"]),
            "mean_cpu_query_us": agg(lambda r: r["cpu_query_us_per_point"]),
            "mean_memory_bytes": agg(lambda r: r["memory_bytes"]),
            "mean_complexity": agg(lambda r: r["complexity"]),
            "mean_gpu_ms_surrogate": agg(lambda r: r["gpu_ms_surrogate"]),
            "max_decode_reconstruction_diff": max(r["decode_reconstruction_max_diff"] for r in per_shape),
            "per_shape": per_shape,
        }
        alg_records[name] = agg_rec
        log(f"    final {name}: bytes={agg_rec['mean_bytes']:.0f} rms={agg_rec['mean_surface_rms']:.4f} pass={agg_rec['target_pass_count']}/25 topo={agg_rec['topology_exact_count']}/25")
    # existing baselines added
    for method in baseline_result["summaries"]:
        m = method["method"]
        rows = [r for r in baseline_result["rows_by_algorithm"].get(m, []) if r.get("error") is None]
        if not rows:
            continue
        alg_records[m] = {
            "name": m, "kind": "existing_codec_baseline", "signature": None, "genome": None,
            "ops": [], "family": method.get("family"),
            "mean_bytes": float(np.mean([r["bytes"] for r in rows])),
            "mean_zlib_bytes": float(np.mean([r["zlib_bytes"] for r in rows])),
            "mean_compression_ratio": float(np.mean([r["compression_ratio"] for r in rows])),
            "mean_surface_rms": float(np.mean([r["test"]["surface_rms"] for r in rows])),
            "mean_surface_max": float(np.max([r["test"]["surface_max"] for r in rows])),
            "mean_normal_deg": float(np.mean([r["test"].get("normal_mean_deg") or 0 for r in rows])),
            "mean_sign_mismatch": float(np.mean([r["test"].get("sign_mismatch_fraction") or 0 for r in rows])),
            "topology_exact_count": int(sum(1 for r in rows if r["test"].get("topology_exact"))),
            "target_pass_count": int(sum(1 for r in rows if r["test"].get("target_passed"))),
            "mean_thin_recall": float(np.mean([r["test"].get("thin_feature_recall") or 0 for r in rows])),
            "mean_decode_ms": float(np.mean([r.get("decode_ms") or 0.0 for r in rows])),
            "mean_cpu_query_us": float(np.mean([r["test"].get("cpu_eval_us_per_point") or 0 for r in rows])),
            "mean_memory_bytes": None, "mean_complexity": None,
            "mean_gpu_ms_surrogate": None,
            "per_shape": [{"shape": r["shape"], "bytes": r["bytes"], "zlib_bytes": r["zlib_bytes"],
                           "compression_ratio": r["compression_ratio"], "decode_ms": r.get("decode_ms") or 0.0,
                           "metrics": r["test"]} for r in rows],
        }
    # GPU actual measurements on a subset of shapes for selected final algorithms
    gpu_shapes = ["sphere", "mechanical_assembly", "high_curvature_ripple"]
    gpu_rows = []
    for name in gpu_measured_names:
        if name not in finalists:
            continue
        for shape in gpu_shapes:
            try:
                model = gg.compile_genome(engine.ctx, finalists[name], shape)
                gr = ggpu.measure_model_gpu(model, shape, width=48, height=36, iters=1, warmup=0,
                                            include_march=True, include_radv=(shape == "sphere"))
                gpu_rows.append({"algorithm": name, "shape": shape,
                                 "eval_ok": bool(gr["eval"].get("ok")), "march_ok": bool(gr["march"].get("ok")),
                                 "eval_ms": gr["eval"].get("gpu_ms_median"),
                                 "march_ms": gr["march"].get("gpu_ms_median"),
                                 "cpu_gpu_max_abs_diff": gr["eval"].get("cpu_gpu_max_abs_diff"),
                                 "hit_mask_iou": gr["march"].get("hit_mask_iou"),
                                 "spv_bytes": gr["eval"].get("spv_bytes"),
                                 "march_spv_bytes": gr["march"].get("spv_bytes"),
                                 "compile_ms": gr["eval"].get("compile_ms"),
                                 "march_compile_ms": gr["march"].get("compile_ms"),
                                 "radv": gr["march"].get("radv")})
            except Exception as exc:
                gpu_rows.append({"algorithm": name, "shape": shape, "error": str(exc)})
    # summarize GPU actual per algorithm
    gpu_summary = {}
    for name in set(r["algorithm"] for r in gpu_rows):
        rs = [r for r in gpu_rows if r["algorithm"] == name and r.get("eval_ok")]
        if rs:
            gpu_summary[name] = {"shapes_measured": len(rs),
                                 "mean_eval_ms": float(np.mean([r["eval_ms"] for r in rs])),
                                 "mean_march_ms": float(np.mean([r["march_ms"] for r in rs])),
                                 "max_cpu_gpu_diff": max(r["cpu_gpu_max_abs_diff"] for r in rs if r["cpu_gpu_max_abs_diff"] is not None),
                                 "min_hit_mask_iou": min(r["hit_mask_iou"] for r in rs if r["hit_mask_iou"] is not None)}
    log(f"[benchmark] evaluated {len(finalists)} evolved finalists + baselines on 25 test shapes; GPU subset rows={len(gpu_rows)}")
    return {"algorithms": alg_records, "gpu_actual_rows": gpu_rows, "gpu_actual_summary": gpu_summary,
            "gpu_measured_shapes": gpu_shapes, "runtime_sec": time.perf_counter() - t0}


def run_experiments(seed: int = 20261230, log=print, quick: bool = False) -> Dict[str, Any]:
    t_start = time.perf_counter()
    log("[E1] dataset/audit load")
    dataset = gd.build_dataset()
    ctx = ops.GEContext(dataset)
    inv_before = production_inventory()
    # GPU anchor calibration actual Vulkan (short)
    log("[E2] calibrating actual Vulkan anchor formats")
    anchors = ggpu.calibrate_anchor_gpu(iters=1, warmup=0)
    gpu_anchor_ms = {}
    for fmt, a in anchors.items():
        vals = [a.get("eval_ms"), a.get("march_ms")]
        vals = [v for v in vals if isinstance(v, (int, float)) and v > 0]
        gpu_anchor_ms[fmt] = float(sum(vals)) if vals else 0.0853
    engine = ev.EvaluationEngine(ctx, gpu_anchor_ms=gpu_anchor_ms)
    engine.gpu_unit_ms = min(gpu_anchor_ms.values()) / 1.0
    # contract/type audit
    contract_checks = {
        "ops_count": len(ops.OP_CONTRACTS),
        "source_ops": len(ops.SOURCE_OPS), "transform_ops": len(ops.TRANSFORM_OPS),
        "composition_ops": len(ops.COMPOSITION_OPS),
        "all_have_contract_fields": bool(all(all(k in c for k in (
            "input_requirements", "output_representation", "mathematical_semantics", "accuracy_guarantees",
            "memory_formula", "computational_complexity", "cpu_execution_characteristics",
            "gpu_execution_characteristics", "serialization_requirements", "compatibility_constraints"))
            for c in ops.OP_CONTRACTS.values())),
        "contracts": ops.OP_CONTRACTS,
    }
    # type-incompatibility rejection tests
    type_tests = []
    # construct raw invalid genome dicts
    def genome_rejects(nodes, root, expected):
        g = gg.Genome([gg.GNode(**n) for n in nodes], root)
        try:
            g.validate(); return {"case": expected, "rejected": False}
        except Exception:
            return {"case": expected, "rejected": True}
    type_tests.append(genome_rejects([{"id": 0, "op": "source_grid", "inputs": [], "params": {"N": 24}},
                                      {"id": 1, "op": "quantize_params", "inputs": [0], "params": {"bits": 8}}], 1,
                                     "quantize_params on grid rejected"))
    type_tests.append(genome_rejects([{"id": 0, "op": "source_poly", "inputs": [], "params": {"degree": 4, "terms": 16}},
                                      {"id": 1, "op": "quantize_grid", "inputs": [0], "params": {"bits": 8, "block": 4}}], 1,
                                     "quantize_grid on param model rejected"))
    type_tests.append(genome_rejects([{"id": 0, "op": "source_poly", "inputs": [], "params": {"degree": 4, "terms": 16}},
                                      {"id": 1, "op": "entropy_codec", "inputs": [0], "params": {"method": "zlib"}},
                                      {"id": 2, "op": "dictionary_codec", "inputs": [1], "params": {"bits": 8, "block": 4, "entropy": "zlib"}}], 2,
                                     "dictionary_codec after entropy output field rejected"))
    type_tests.append(genome_rejects([{"id": 0, "op": "source_grid", "inputs": [], "params": {"N": 24}},
                                      {"id": 1, "op": "adaptive_quantize_grid", "inputs": [0], "params": {"min_bits": 8, "max_bits": 4, "block": 4}}], 1,
                                     "adaptive min_bits>max_bits rejected"))
    _nodes_budget = [{"id": 0, "op": "source_grid", "inputs": [], "params": {"N": 24}}]
    for _i in range(1, 16):
        _nodes_budget.append({"id": _i, "op": "residual_grid", "inputs": [_i - 1],
                              "params": {"N": 12, "bits": 8, "block": 4}})
    type_tests.append(genome_rejects(_nodes_budget, 15, "node budget >14 rejected"))
    # serialization/malformed checks
    test_g = make_chain([("source_grid", {"N": 16}), ("quantize_grid", {"bits": 8, "block": 4}),
                         ("entropy_codec", {"method": "zlib"})])
    m = gg.compile_genome(ctx, test_g, "sphere")
    ser = ops.serialize_container(m, "sphere", "audit")
    ser2 = ops.serialize_container(m, "sphere", "audit")
    malformed_ok = True
    try:
        ops.decode_container(ser["raw"][:-3]); malformed_ok = False
    except Exception:
        pass
    bad = bytearray(ser["raw"]); bad[-1] ^= 0xFF
    try:
        ops.decode_container(bytes(bad)); malformed_ok = False
    except Exception:
        pass
    serial_checks = {"deterministic": ser["raw"] == ser2["raw"], "malformed_rejected": malformed_ok,
                     "raw_bytes": ser["raw_bytes"], "zlib_bytes": ser["zlib_bytes"],
                     "sha256": ser["sha256"]}
    E1 = {
        "audit": {
            "repository_head": git_revision(),
            "production_codecs": 25,
            "prior_research_prototypes": 26,
            "production_inventory": inv_before,
            "production_baseline_hash_expected": PROD_BASELINE_HASH,
            "reused_components": [
                "Prompt 15 25-shape deterministic dataset/splits/fields/topology (read-only)",
                "Prompt 14 metrics_eval geometric distortion/topology/normal/sign metrics (read-only)",
                "Prompt 14 ITG1 quantized/hierarchical/dictionary/bitpacked codecs and GPU format shader (read-only baselines)",
                "Prompt 14/15 model_wrappers existing representation adapters USIR/polynomial/RBF/local Taylor/structural (read-only baselines)",
                "Prompt 15 GLSL/SPIR-V runner and RADV probe infrastructure (read-only execution backend)",
                "Prompt 09–15 existing algorithm codecs/prototypes preserved and not modified",
            ],
            "new_ecosystem": "typed 19-operation algorithm graph, contracts, evolutionary/novelty/transfer/CEGIS/hypothesis/promotion/library framework isolated under tools/report_prototypes/geometry_evolution/",
        },
        "dataset": gd.dataset_summary(dataset),
        "contract_checks": contract_checks,
        "type_rejection_tests": type_tests,
        "serialization_checks": serial_checks,
    }
    log("[E3] existing codec baselines on 25-shape protocol")
    baseline_result = evaluate_existing_baselines(dataset, log=log)
    # dev shapes for evolution: representative train shapes across domains
    dev_shapes = ["sphere", "rabbit", "aircraft_assembly", "repeated_architecture",
                  "rotational_ring6", "high_curvature_ripple"]
    # make sure dev shapes valid
    dev_shapes = [s for s in dev_shapes if s in dataset["shapes"]]
    log("[E4] pilot evaluation and offline neural proposal training")
    pilot = run_pilot(engine, dataset, dev_shapes, seed=seed, n_random=18 if quick else 26, log=log)
    guide = pilot["neural_guide"]
    knowledge = kn.KnowledgeArchive()
    for rec in sorted(pilot["records"], key=lambda r: r["score"])[:8]:
        knowledge.add_individual({"genome": rec["genome"], "eval": rec["eval"], "feasible": rec["eval"]["feasible"],
                                  "violation": rec["eval"]["violation"], "score": rec["score"]}, domain="pilot", source_run="pilot")
    # main general-purpose evolution
    log("[E5] main general-purpose multiobjective evolution")
    main_cfg = ev.EvolutionConfig(
        name="general_full", population_size=12 if quick else 16, generations=5 if quick else 8,
        seed=seed, eval_shapes=dev_shapes, max_candidates=65 if quick else 110, max_wall_sec=35 if quick else 80,
        max_nodes=14, use_novelty=True, use_transfer=True, use_composition=True,
        use_cegis=True, use_neural=bool(guide.get("ok")), objective_mode="multi", adaptive_budget=False)
    main_run = ev.run_evolution(engine, main_cfg,
                                initial_genomes=curated_seed_genomes(np.random.default_rng(seed + 3)),
                                transfer_genomes=list(knowledge.transfer_templates),
                                neural_guide=guide, log=log)
    knowledge.add_run(main_run, domain="general", source_run="main")
    concord = kn.hardware_info()
    knowledge_dir = None
    # composition experiment
    log("[E6] automated mathematical composition experiment")
    composition = run_composition_experiment(engine, dataset, log=log)
    # specialized evolution
    log("[E7] geometry-conditioned specialized evolution")
    specialized = run_specialized_evolutions(engine, dataset, guide, knowledge.transfer_templates, log=log)
    # hypothesis generation/testing
    log("[E8] automated hypothesis generation and bounded experiment orchestration")
    bench_rows = []
    for s in baseline_result["summaries"]:
        if "mean_bytes" in s:
            bench_rows.append({"method": s["method"], "bytes": s["mean_bytes"], "surface_rms": s["mean_surface_rms"],
                               "feasible": s["test_target_pass_count"] == 25})
    per_domain_evidence = {}
    for dom, train_shapes in dataset["domains"].items():
        per_domain_evidence[dom] = [{"method": "baseline", "surface_rms": float(np.mean([r["test"]["surface_rms"] for r in baseline_result["rows_by_algorithm"]["existing_quantized_grid_N24_b8_huffman"] if r.get("shape") in train_shapes and r.get("error") is None] or [1.0])),
                                     "bytes": float(np.mean([r["bytes"] for r in baseline_result["rows_by_algorithm"]["existing_quantized_grid_N24_b8_huffman"] if r.get("shape") in train_shapes and r.get("error") is None] or [1.0]))}]
    hypotheses = run_hypotheses(engine, dataset, knowledge, bench_rows, dev_shapes, log=log)
    # CEGIS experiment
    log("[E9] counterexample-guided refinement experiment")
    cegis = run_cegis_experiment(engine, dataset, seed=seed, log=log)
    # transfer experiment
    log("[E10] cross-domain knowledge transfer experiment")
    transfer = run_transfer_experiment(engine, dataset, knowledge, guide,
                                       source_shapes=["sphere", "aircraft_assembly", "repeated_architecture"],
                                       target_domains=["organic_scanned_vegetation", "repeated_symmetric"], log=log)
    # ablations
    log("[E11] controlled ablation studies")
    ablations = run_ablations(engine, dataset, dev_shapes, guide,
                              list(knowledge.transfer_templates)[:12], log=log)
    # finalist selection
    finalists: Dict[str, gg.Genome] = {}
    for key, label in (("best_by_bytes", "evolved_general_best_bytes"),
                       ("best_by_error", "evolved_general_best_error"),
                       ("best_by_score", "evolved_general_best_score")):
        ind = main_run.get(key)
        if ind is not None and ind["genome"].signature() not in {g.signature() for g in finalists.values()}:
            finalists[label] = ind["genome"]
    # add diverse pareto archive genomes if unique
    for idx, ind in enumerate(sorted(main_run["pareto_archive"], key=lambda x: x["eval"]["bytes"])[:3]):
        if ind["genome"].signature() not in {g.signature() for g in finalists.values()}:
            finalists[f"evolved_general_pareto_{idx}"] = ind["genome"]
    for dom, g in specialized["winners"].items():
        if g.signature() not in {x.signature() for x in finalists.values()}:
            finalists[f"evolved_specialized_{dom}"] = g
    # composition winners from experiment
    comp_specs = {s["name"]: s for s in make_composition_specs()}
    for row in sorted([r for r in composition["rows"] if "error" not in r],
                      key=lambda r: (not r["meaningful_advantage"], r["hybrid"]["bytes"]))[:2]:
        hyb = comp_specs[row["name"]]["hybrid"]
        if hyb.signature() not in {g.signature() for g in finalists.values()}:
            finalists[f"evolved_hybrid_{row['name']}"] = hyb
    # best hypothesis candidate if unique
    for h in hypotheses["hypotheses_tested"]:
        if h["status"] == "supported" and h["tag"] in hypothesis_candidate_map():
            g = hypothesis_candidate_map()[h["tag"]]["candidate"]
            if g.signature() not in {x.signature() for x in finalists.values()}:
                finalists[f"evolved_hypothesis_{h['tag']}"] = g
                break
    # limit finalists for runtime
    if len(finalists) > 12:
        # keep first 3 general, 5 specialized, 2 hybrids, 1 hypothesis
        keep_keys = []
        for pref in ("evolved_general_best_bytes", "evolved_general_best_error", "evolved_general_best_score",
                     "evolved_specialized_", "evolved_hybrid_", "evolved_hypothesis_"):
            for k in list(finalists.keys()):
                if k.startswith(pref) and k not in keep_keys:
                    keep_keys.append(k)
                if len(keep_keys) >= 12:
                    break
            if len(keep_keys) >= 12:
                break
        finalists = {k: finalists[k] for k in keep_keys}
    gpu_names = list(finalists.keys())[:7]
    log("[E12] full test benchmark of final evolved algorithms + existing codec baselines")
    benchmark = evaluate_final_benchmark(engine, dataset, baseline_result, finalists, gpu_names, log=log)
    # GPU calibration/correlation
    log("[E13] promotion gate and GPU surrogate correlation")
    # compute correlation between surrogate and actual GPU for measured finalists
    pairs = []
    for row in benchmark["gpu_actual_rows"]:
        if row.get("eval_ok") and row.get("algorithm") in finalists:
            model = gg.compile_genome(ctx, finalists[row["algorithm"]], row["shape"])
            pairs.append((engine.model_gpu_ms(model), row.get("eval_ms") or 0.0))
    corr = 0.0
    if len(pairs) >= 3 and np.std([p[0] for p in pairs]) > 1e-12 and np.std([p[1] for p in pairs]) > 1e-12:
        corr = float(np.corrcoef([p[0] for p in pairs], [p[1] for p in pairs])[0, 1])
    # promotion gates on top two distinct evolved finalists, plus a reference
    # pipeline proving the automated-pass -> pending_human_review path without
    # any production integration.
    gate_candidates = list(finalists.items())[:2]
    gate_reference = make_chain([("source_grid", {"N": 24}), ("quantize_grid", {"bits": 8, "block": 4}),
                                 ("entropy_codec", {"method": "zlib"})])
    gate_candidates.append(("gate_reference_candidate_not_promoted", gate_reference))
    promotion = []
    for name, gm in gate_candidates:
        shape_for = "sphere"
        # Fixed 7-shape promotion preview suite (3 development + 4 held-out
        # primitive-family shapes).  The full 25-shape benchmark remains
        # reported separately and passing the gate never promotes automatically.
        gate_val = ["sphere", "rabbit", "aircraft_assembly"]
        gate_test = ["rounded_box", "capsule", "cone", "nested_shell"]
        pg = kn.promotion_gate(engine, gm, shape_for,
                               gate_shapes_val=gate_val,
                               gate_shapes_test=gate_test,
                               production_inventory_hash=inv_before["combined_sha256"],
                               expected_production_hash=PROD_BASELINE_HASH,
                               run_gpu=True, log=log)
        pg["algorithm_name"] = name
        pg["is_reference_gate_candidate"] = bool(name.startswith("gate_reference"))
        promotion.append(pg)
    # library export
    log("[E14] algorithm library export")
    lib_path = HERE / "algorithm_library.json"
    entries = []
    for name, gm in finalists.items():
        entries.append({"name": name, "genome": gm.to_dict(), "signature": gm.signature(),
                        "ops": [n.op for n in gm.nodes],
                        "benchmark_summary": {k: benchmark["algorithms"][name].get(k) for k in
                                              ("mean_bytes", "mean_surface_rms", "target_pass_count",
                                               "topology_exact_count", "mean_decode_ms", "mean_complexity")}})
    lib_info = kn.export_algorithm_library(lib_path, entries, dataset["dataset_hash"], git_revision())
    reloaded = kn.load_algorithm_library(lib_path)
    lib_verify = {"reloaded": len(reloaded), "signatures_match": [e["signature"] for e in entries] == [e["signature"] for e in reloaded]}
    # pilot neural guide summary (drop model object)
    neural_info = {k: v for k, v in guide.items() if k != "model"}
    if neural_info.get("ok"):
        neural_info["model_class"] = "NumPy MLPRegressor offline structural-feature scorer"
    # knowledge archive dict
    knowledge_dict = knowledge.to_dict()
    # production context separate
    prod_context = {}
    try:
        comp = json.loads((ROOT / "assets" / "algorithms" / "comparison.json").read_text())
        algs = comp.get("algorithms", [])
        if algs:
            best = min(algs, key=lambda a: a.get("coreBytes", 1e18))
            prod_context = {"separate_production_protocol": "sdfc compare rabbit.obj (NOT merged into the 25-shape algorithmic evolution benchmark)",
                            "algorithm_count": len(algs), "smallest_core_bytes_algorithm": best.get("name"),
                            "smallest_core_bytes": best.get("coreBytes")}
    except Exception:
        pass
    inv_after = production_inventory()
    summary = {
        "shapes": dataset["shape_count"],
        "typed_operations": len(ops.OP_CONTRACTS),
        "existing_baselines": len(baseline_result["specs"]),
        "main_candidates_evaluated": main_run["budget"]["used_candidates"],
        "main_evolutions_generations": main_run["budget"]["used_generations"],
        "main_pareto_archive_size": main_run["pareto_archive_size"],
        "main_feasible_archive_size": main_run["feasible_archive_count"],
        "main_qd_bins": len(main_run["qd_archive"]),
        "main_best_by_score": kn.summarize_candidate(main_run["best_by_score"]["genome"], main_run["best_by_score"]["eval"]) if main_run.get("best_by_score") else None,
        "main_best_by_bytes": kn.summarize_candidate(main_run["best_by_bytes"]["genome"], main_run["best_by_bytes"]["eval"]) if main_run.get("best_by_bytes") else None,
        "specialized_domains": len(specialized["rows"]),
        "composition_combinations": composition["summary"]["combinations"],
        "composition_meaningful_advantages": composition["summary"]["meaningful_advantages"],
        "composition_hybrid_dominates_base": composition["summary"]["hybrid_dominates_base"],
        "hypotheses_tested": hypotheses["summary"]["tested"],
        "hypotheses_supported": hypotheses["summary"]["supported"],
        "hypotheses_rejected": hypotheses["summary"]["rejected"],
        "followup_hypotheses": hypotheses["summary"]["follow_up"],
        "cegis_rms_reduction": cegis["cegis_improvement"]["rms_reduction"],
        "cegis_better_than_random": cegis["cegis_improvement"]["cegis_better_than_random"],
        "transfer_domains": len(transfer["rows"]),
        "ablation_variants": len(ablations["rows"]),
        "ablation_full_common_bytes": next((r["selected_on_common_validation"]["bytes"] for r in ablations["rows"] if r["variant"] == "full_all_mechanisms" and "selected_on_common_validation" in r), None),
        "ablation_full_common_rms": next((r["selected_on_common_validation"]["surface_rms"] for r in ablations["rows"] if r["variant"] == "full_all_mechanisms" and "selected_on_common_validation" in r), None),
        "ablation_average_best_common_rms": float(np.mean([r["selected_on_common_validation"]["surface_rms"] for r in ablations["rows"] if "selected_on_common_validation" in r])) if any("selected_on_common_validation" in r for r in ablations["rows"]) else None,
        "neural_pilot_records": pilot["candidate_count"],
        "neural_test_corr": guide.get("corr_test"),
        "neural_selection_gain": guide.get("selection_gain"),
        "final_evolved_algorithms_benchmarked": len(finalists),
        "final_benchmark_gpu_actual_rows": len(benchmark["gpu_actual_rows"]),
        "gpu_surrogate_actual_correlation": corr,
        "promotion_gate_statuses": [p["promotion_status"] for p in promotion],
        "algorithm_library_count": lib_info["algorithm_count"],
        "algorithm_library_verified": lib_verify["signatures_match"],
        "production_inventory_unchanged": bool(inv_before["combined_sha256"] == inv_after["combined_sha256"] == PROD_BASELINE_HASH),
    }
    results = {
        "schema": SCHEMA, "prompt": 16,
        "name": "Universal Geometry Evolution & Self-Improving Representation Ecosystem",
        "status": "measured prototype",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "seed": seed,
        "dataset": gd.dataset_summary(dataset),
        "environment": {**kn.hardware_info(), "cpu_count": os.cpu_count(), "source_revision": git_revision(),
                        "dataset_hash": dataset["dataset_hash"]},
        "runtime_sec": time.perf_counter() - t_start,
        "limits": [
            "The benchmark is a deterministic 25-shape closed-form protocol; evolved algorithms are shape-agnostic pipelines fitted per shape on training samples, not production codecs or geometry-general theorems.",
            "Evolution search uses a constrained six-objective proxy with fast sampled validation metrics; full topology/normal/curvature/test metrics are measured for finalists in the benchmark, not for every evolved candidate.",
            "GPU search-time cost is a calibrated surrogate (actual Vulkan anchor measurements); actual Vulkan execution is measured for finalist subsets and promotion checks, not every search candidate.",
            "Type guarantees are structural contracts and empirical checks, not formal proofs of zero-set/distance/topology preservation for arbitrary inputs.",
            "Hypotheses are generated from limited benchmark/archive statistics and priority scores are heuristic expected-information-gain/cost estimates.",
            "Neural proposals are an offline NumPy MLP trained on finite pilot evaluations; no neural weights or inference exist in serialized algorithms or production runtime.",
            "Production promotion is deliberately blocked: all candidates require explicit human review; automated checks alone never promote or modify production codecs/.sdfc assets.",
            "Single-machine timings vary with load; multi-algorithm comparisons use identical test splits/metrics and complete serialized containers.",
        ],
        "recommendations": [
            "Use typed operation graphs with explicit semantics and feasibility constraints; treat hybrid composition and residual corrections as empirical candidates, not assumed improvements.",
            "Maintain Pareto, novelty and quality-diversity archives alongside scalar bests to preserve structurally different algorithms for later combination/transfer.",
            "Invest in counterexample diagnostics and targeted corrections: CEGIS improved failing candidates more consistently than random mutation on the tested failure cases.",
            "Keep GPU execution and storage in the multiobjective loop; surrogate ranking is useful but final comparisons and promotion gates must run actual Vulkan checks.",
            "Use cross-domain transfer selectively: transferred successful structures can seed promising search regions, but target-domain evaluation remains mandatory.",
            "Preserve a reusable validated algorithm library and strict human-approved promotion gate; never wire autonomous evolution into production compression or rendering.",
        ],
        "experiments": {
            "E1_audit_contracts_serialization": E1,
            "E2_gpu_anchor_calibration": {"anchors": anchors, "surrogate_unit_ms": engine.gpu_unit_ms},
            "E3_existing_codec_baselines": baseline_result,
            "E4_pilot_neural_guide": {"pilot_records": pilot["candidate_count"], "neural_guide": neural_info,
                                       "dev_shapes": dev_shapes, "runtime_sec": pilot["runtime_sec"],
                                       "pilot_top_candidates": [compact_candidate(r["genome"], r["eval"]) for r in sorted(pilot["records"], key=lambda x: x["score"])[:6]]},
            "E5_general_evolution": ev.summarize_run(main_run),
            "E6_mathematical_composition": composition,
            "E7_specialized_evolution": {"rows": specialized["rows"], "runtime_sec": specialized["runtime_sec"]},
            "E8_hypotheses": hypotheses,
            "E9_cegis": cegis,
            "E10_transfer": transfer,
            "E11_ablations": ablations,
            "E12_final_benchmark": benchmark,
            "E13_gpu_calibration": {"anchors": anchors, "surrogate_actual_correlation": corr,
                                     "pairs_surrogate_actual_eval_ms": [{"surrogate": a, "actual": b} for a, b in pairs]},
            "E14_promotion_gate": {"gates": promotion},
            "E15_library_knowledge": {"library": lib_info, "verification": lib_verify,
                                       "knowledge_archive": knowledge_dict,
                                       "production_context": prod_context},
        },
        "summary": summary,
        "production_inventory": inv_before,
        "production_inventory_after": inv_after,
    }
    results["counts"] = {"shapes": dataset["shape_count"], "operations": len(ops.OP_CONTRACTS),
                         "experiments": 15, "figures": 0, "final_algorithms": len(finalists)}
    bb = summary.get("main_best_by_bytes")
    log(f"[done] total {time.perf_counter()-t_start:.1f}s; candidates={main_run['budget']['used_candidates']} best_bytes={(bb['bytes'] if bb else None)}")
    return results
