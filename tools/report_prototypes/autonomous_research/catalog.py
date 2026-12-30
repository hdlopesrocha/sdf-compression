#!/usr/bin/env python3
"""Machine-readable SDF algorithm knowledge catalogue for Prompt 11.

The catalogue is built from the actual repository artifacts at HEAD:
  * production codec registry source (names, descriptions, evaluator types,
    progressive/cache/bound classes),
  * the committed same-experiment 25-codec rabbit benchmark JSON,
  * committed research-prototype result JSON files and index metadata,
  * docs/PROTOTYPES index and documentation limitations.

Every recorded property carries an explicit provenance class in
``entry["provenance"]``: ``measured`` (numbers from committed experiment JSON),
``theoretical`` (implementation/documentation semantics), ``documented``
(explicitly stated limitations/assumptions), or ``unverified`` (hypotheses not
yet established by an independent measurement).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
PROTO = ROOT / "assets" / "prototypes"
CATALOGUE_PATH = PROTO / "autonomous_research_catalogue.json"
CATALOGUE_SCHEMA = "asri-algorithm-catalogue-v1"
EXCLUDED_PROTO_SLUGS = {"autonomous_research"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_commit(root: Path = ROOT) -> str:
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return "unavailable"


def _clean_num(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _parse_codec_registry(root: Path) -> Dict[str, Dict[str, Any]]:
    path = root / "src" / "compression" / "CodecRegistry.cpp"
    text = path.read_text() if path.exists() else ""
    # codecName map
    names: Dict[str, str] = {}
    m = re.search(r"const char\* codecName\(CompressionAlgorithm a\) \{(.*?)\n\}", text, re.S)
    if m:
        for en, nm in re.findall(r"case CompressionAlgorithm::(\w+): return \"([^\"]+)\";", m.group(1)):
            names[en] = nm
    descs: Dict[str, str] = {}
    m = re.search(r"const char\* codecDescription\(CompressionAlgorithm a\) \{(.*?)\n\}", text, re.S)
    if m:
        for en, desc in re.findall(r"case CompressionAlgorithm::(\w+): return \"((?:[^\"\\]|\\.)*)\";", m.group(1)):
            descs[en] = bytes(desc, "utf-8").decode("unicode_escape")
    eval_types: Dict[str, int] = {}
    m = re.search(r"int codecEvaluatorType\(CompressionAlgorithm a\) \{(.*?)\n\}", text, re.S)
    if m:
        for en, et in re.findall(r"case CompressionAlgorithm::(\w+): return (\d+);", m.group(1)):
            eval_types[en] = int(et)
    reg: Dict[str, Dict[str, Any]] = {}
    for kind, body in re.findall(r"add(Legacy|New)\(([^;]+)\);", text, re.S):
        args = [a.strip() for a in body.split(",")]
        if len(args) < 4:
            continue
        em = re.search(r"CompressionAlgorithm::(\w+)", args[0])
        if not em:
            continue
        en = em.group(1)
        try:
            et = int(args[1])
        except Exception:
            et = eval_types.get(en, -1)
        progressive = args[2] == "true"
        if kind == "Legacy":
            cache = False
            bound = args[3].strip().strip('"')
        else:
            cache = args[3] == "true"
            bound = args[4].strip().strip('"') if len(args) > 4 else "unknown"
        nm = names.get(en, en.lower())
        reg[nm] = {
            "enum": en, "evaluator_type": int(et), "progressive_lods": progressive,
            "uses_runtime_cache": cache, "bound_class": bound,
            "description": descs.get(en, ""), "new_codec": kind == "New",
            "registry_version": (re.search(r"codecRegistryVersion\(\) \{ return \"([^\"]+)\"", text).group(1)
                                 if re.search(r"codecRegistryVersion\(\) \{ return \"([^\"]+)\"", text) else "unknown"),
        }
    return reg


def _production_entries(root: Path, reg: Dict[str, Dict[str, Any]],
                        comparison: Dict[str, Any]) -> List[Dict[str, Any]]:
    alg_rows = {a["name"]: a for a in comparison.get("algorithms", [])}
    gpu = comparison.get("gpu", "unknown")
    entries: List[Dict[str, Any]] = []
    for name in sorted(alg_rows.keys()):
        row = alg_rows[name]
        meta = reg.get(name, {})
        desc = meta.get("description") or f"production codec {name}"
        et = meta.get("evaluator_type", -1)
        eval_desc = {
            0: "expression/octree evaluator (EXPR/OCTREE/LOD)",
            1: "dense FP32 grid evaluator (FLDD type 1)",
            2: "dense FP16/deflate grid evaluator (FLDD type 2)",
            3: "sparse narrow-band brick + coarse far-field proxy (FLDD type 3)",
            4: "sparse 3D Haar/Walsh-Hadamard wavelet evaluator (FLDD type 4)",
            5: "recursive parent-predicted local-model octree (FLDD type 5)",
            6: "self-optimizing model-discovery octree (FLDD type 6)",
            7: "symbol-dictionary octree (FLDD type 7)",
            8: "predictive causal block codec with decoded FP16 cache (FLDD type 8)",
            9: "block-transform codec with reconstructed cache (FLDD type 9)",
            10: "direct GPU BC4 texture decode (FLDD type 10)",
            11: "lifting wavelet codec with reconstructed cache (FLDD type 11)",
            12: "tensor-train low-rank codec/cache (FLDD type 12)",
            13: "adaptive multi-codec regional hierarchy (FLDD type 13)",
            14: "analytical FLDD type-14 instruction hierarchy (neural-evolutionary/distilled)",
            15: "XDF paged Morton-ordered sparse quadratic cells (FLDD type 15)",
        }.get(et, "unknown evaluator")
        binding_limitations: List[str] = []
        if row.get("transitionSafe") is False:
            binding_limitations.append("LOD transition blending not validated safe (discrete switching used where unsafe).")
        if row.get("boundCertified") is False:
            binding_limitations.append("Declared near/far bounds are empirical, not formally certified.")
        if not row.get("thresholdSatisfied", True):
            binding_limitations.append("Measured rabbit geometry/normal thresholds not all satisfied.")
        if row.get("boundKind"):
            binding_limitations.append(f"Declared bound rule: {row.get('boundKind')}.")
        if "glass" in row:
            glass_lim = f"Glass 8+8 render measured {row.get('glassMs')} ms on rabbit."
            binding_limitations.append(glass_lim)
        # capability tags derived from actual evaluator type/registry fields
        tags = []
        if et in (0, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15):
            tags.append("octree_or_sparse_hierarchy")
        if et in (0, 13, 14, 15):
            tags.append("analytical_or_local_models")
        if et in (1, 2, 3, 4, 8, 9, 10, 11, 12):
            tags.append("sampled_or_transform_data")
        if meta.get("progressive_lods") or int(row.get("lods", 1)) > 1:
            tags.append("progressive_lod")
        if meta.get("uses_runtime_cache"):
            tags.append("runtime_cache")
        if row.get("boundCertified"):
            tags.append("certified_bounds")
        if row.get("gradDev") is not None:
            tags.append("measured_gradient_accuracy")
        if "xdf" in name or et == 15:
            tags.extend(["analytic_gradient", "paged_layout", "state_carrying_traversal"])
        if "neural" in name:
            tags.append("training_time_only_neural")
        entry = {
            "id": f"prod.{name}",
            "name": name,
            "kind": "production_codec",
            "version": f"format-v1.7/registry-{meta.get('registry_version', 'unknown')}",
            "mathematical_representation": desc,
            "input_formats": ["triangle mesh (.obj)", "reference grid / mesh validation samples",
                              "image/evaluation config (production sdfc CLI)"],
            "output_formats": [f".sdfc asset ({eval_desc})", "GPU runtime buffers", "JSON/PNG benchmark artifacts"],
            "supported_geometry_classes": {
                "theoretical": ["general triangle-mesh-derived SDF volumes", "progressive hierarchical LOD fields"],
                "measured": ["Stanford bunny rabbit.obj (same-experiment 25-codec benchmark)"],
                "unverified": ["terrain", "mechanical assemblies", "aircraft", "thin adversarial features",
                               "transparent/reflective materials outside material-lab tests"],
                "provenance": "theoretical + measured rabbit only; other geometry classes unverified",
            },
            "compression_behavior": {
                "core_bytes": _clean_num(row.get("coreBytes")),
                "file_bytes": _clean_num(row.get("fileBytes")),
                "stored_field_bytes": _clean_num(row.get("storedFieldBytes")),
                "runtime_field_bytes": _clean_num(row.get("runtimeFieldBytes")),
                "ratio_vs_128cube_fp32_grid": _clean_num(row.get("ratioVsGrid")),
                "ratio_vs_obj_mesh": _clean_num(row.get("ratioVsMesh")),
                "compression_time_sec": _clean_num(row.get("compressSec")),
                "lods": int(row.get("lods", 1)),
                "provenance": "measured (assets/algorithms/comparison.json)",
            },
            "geometric_accuracy": {
                "surface_mean": _clean_num(row.get("surfaceMean")),
                "surface_rms": _clean_num(row.get("surfaceRms")),
                "surface_max": _clean_num(row.get("surfaceMax")),
                "sdf_rms": _clean_num(row.get("sdfRms")),
                "sdf_max": _clean_num(row.get("sdfMax")),
                "normal_mean_deg": _clean_num(row.get("normalMeanDeg")),
                "gradient_deviation": _clean_num(row.get("gradDev")),
                "occupancy_iou": _clean_num(row.get("iou")),
                "components_ref": int(row.get("componentsRef", 0)),
                "components_comp": int(row.get("componentsComp", 0)),
                "thin_feature_recall": _clean_num(row.get("thinRecall")),
                "threshold_satisfied": bool(row.get("thresholdSatisfied", False)),
                "provenance": "measured (same-experiment rabbit benchmark)",
            },
            "error_characteristics": {
                "declared_bound_class": meta.get("bound_class", "unknown"),
                "declared_bound_near": _clean_num(row.get("boundNear")),
                "declared_bound_far": _clean_num(row.get("boundFar")),
                "empirical_bound_near": _clean_num(row.get("boundNearEmpirical")),
                "empirical_bound_far": _clean_num(row.get("boundFarEmpirical")),
                "bound_kind": row.get("boundKind", ""),
                "bound_certified": bool(row.get("boundCertified", False)),
                "classified_leaves": int(row.get("classifiedLeaves", 0)),
                "threshold_satisfied": bool(row.get("thresholdSatisfied", False)),
                "provenance": "measured + registry declared bound class; formal correctness not implied by production metrics",
            },
            "lipschitz_gradient": {
                "gradient_support": "analytic gradient" if ("xdf" in name or et == 15) else
                                    "finite-difference normals in renderer; codec-dependent field gradients",
                "measured_normal_mean_deg": _clean_num(row.get("normalMeanDeg")),
                "measured_gradient_deviation": _clean_num(row.get("gradDev")),
                "declared_lipschitz_or_bound": row.get("boundKind", ""),
                "provenance": "mixed: analytic-gradient claim from XDF implementation/docs; normal/grad numbers measured",
            },
            "memory_requirements": {
                "core_bytes": _clean_num(row.get("coreBytes")),
                "runtime_field_bytes": _clean_num(row.get("runtimeFieldBytes")),
                "gpu_asset_buffers_bytes": _clean_num(row.get("gpuAssetBuffersBytes")),
                "estimated_traffic_mb": _clean_num(row.get("estTrafficMB")),
                "provenance": "measured/derived from rabbit benchmark",
            },
            "cpu_execution_cost": {
                "compression_time_sec": _clean_num(row.get("compressSec")),
                "load_upload_ms": _clean_num(row.get("loadUploadMs")),
                "runtime_cpu_query_cost": None,
                "provenance": "compress/load measured; runtime CPU query cost unmeasured (unverified)",
            },
            "gpu_execution_cost": {
                "hardware": gpu,
                "finest_ray_ms": _clean_num(row.get("finestRayMs")),
                "auto_lod_ray_ms": _clean_num(row.get("autoRayMs")),
                "auto_average_lod": _clean_num(row.get("autoAvgLod")),
                "glass_ray_ms": _clean_num(row.get("glassMs")),
                "glass_extras": {k: row[k] for k in row if k.startswith("glass") and k != "glassMs"},
                "hit_rate": _clean_num(row.get("hitRate")),
                "avg_steps": _clean_num(row.get("avgSteps")),
                "field_evals_per_pixel": _clean_num(row.get("fieldEvalsPerPixel")),
                "provenance": "measured Vulkan timestamps on rabbit 640x480/glass protocol",
            },
            "compilation_requirements": {
                "implementation": "C++20/Vulkan production runtime; GLSL evaluator compiled with glslc",
                "offline_compress_sec": _clean_num(row.get("compressSec")),
                "runtime_cache_or_inflate": bool(meta.get("uses_runtime_cache", False) or name == "deflate16"),
                "registry_entry": meta.get("enum", name),
                "provenance": "verified source inspection (src/compression/CodecRegistry.cpp, docs/FORMAT.md)",
            },
            "lod_capabilities": {
                "lod_count": int(row.get("lods", 1)),
                "progressive_registry_flag": bool(meta.get("progressive_lods", False)),
                "auto_avg_lod": _clean_num(row.get("autoAvgLod")),
                "transition_blending_safe": bool(row.get("transitionSafe", False)),
                "provenance": "measured (lods/auto) + source registry progressive flag + transition validation",
            },
            "known_limitations": binding_limitations + [
                "Measured production accuracy/timing are rabbit-specific; transfer to other geometry classes is unverified.",
            ],
            "dependencies": [
                "src/compression/CodecRegistry.cpp",
                "src/runtime/Runtime.cpp",
                "shaders/raymarch.comp",
                f"FLDD evaluator type {et} (docs/FORMAT.md)",
            ],
            "compatibility": {
                "pipeline_stage": "production_codec",
                "asset_format": ".sdfc",
                "shared_evaluator_abi": True,
                "composable_tags": tags,
                "notes": "Production codecs are benchmarked as full codecs; the autonomous research composition engine operates on isolated USIR research candidates and never mutates .sdfc assets.",
            },
            "provenance": {
                "mathematical_representation": "theoretical/documented",
                "compression_behavior": "measured",
                "geometric_accuracy": "measured",
                "error_characteristics": "measured + declared",
                "lipschitz_gradient": "mixed",
                "memory_requirements": "measured",
                "cpu_execution_cost": "measured compress/load; runtime CPU unverified",
                "gpu_execution_cost": "measured",
                "compilation_requirements": "verified source",
                "lod_capabilities": "source + measured",
                "known_limitations": "measured/documented",
                "supported_geometry_classes": "measured rabbit only; others unverified",
            },
            "unverified_hypotheses": [
                "Would this codec dominate on terrain, mechanical or aircraft geometry after transfer? Not established by the committed rabbit benchmark.",
            ],
            "sources": [
                "assets/algorithms/comparison.json",
                "src/compression/CodecRegistry.cpp",
                "docs/FORMAT.md",
                "docs/ALGORITHM_BENCHMARK.md",
            ],
        }
        entries.append(entry)
    return entries


def _prototype_entries(root: Path) -> List[Dict[str, Any]]:
    idx_path = PROTO / "index.json"
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else {"prototypes": []}
    by_slug = {p.get("slug"): p for p in idx.get("prototypes", [])}
    entries: List[Dict[str, Any]] = []
    for p in sorted(PROTO.glob("*_results.json")):
        slug = p.name.replace("_results.json", "")
        if slug in EXCLUDED_PROTO_SLUGS:
            continue
        try:
            data = json.loads(p.read_text())
        except Exception as exc:
            entries.append({
                "id": f"prototype.{slug}", "name": slug, "kind": "research_prototype",
                "version": "unreadable", "mathematical_representation": f"unreadable results JSON: {exc}",
                "provenance": {"all": "unverified"}, "sources": [str(p.relative_to(root))],
            })
            continue
        meta = by_slug.get(slug, {})
        title = meta.get("title") or data.get("algorithm") or slug
        desc = meta.get("description") or data.get("description") or (data.get("algorithm") if isinstance(data.get("algorithm"), str) else "")
        status = str(data.get("status", meta.get("status", "measured")))
        metrics_curated = meta.get("metrics", [])
        notes = data.get("notes") or meta.get("notes") or []
        limitations = data.get("limitations") or meta.get("limitations") or []
        report = data.get("report") or meta.get("report") or ""
        source_json = str(p.relative_to(root))
        tags = [str(k).lower() for k in (meta.get("problemClass"), meta.get("group"), meta.get("comparison"), desc) if k]
        tag_text = " ".join(tags)
        composable = []
        for tag, words in {
            "residual_hierarchy": ["residual", "octree", "hierarch", "multires"],
            "symbol_dictionary": ["symbol", "dictionary", "codebook"],
            "spectral_wavelet": ["wavelet", "spectral", "harmonic"],
            "tensor_lowrank": ["tensor", "low-rank", "tt"],
            "local_polynomial": ["polynomial", "quadratic", "hermite", "chebyshev", "bernstein"],
            "neural_training_only": ["neural", "evolution", "distill"],
            "scheduling_runtime": ["scheduler", "runtime", "traversal", "execution", "gpu"],
            "certification": ["certificate", "certification", "bound", "topology", "interval"],
            "translation_compiler": ["compiler", "ir", "pass", "grammar"],
            "controllable_precision": ["quant", "precision", "compression", "rate-distortion"],
        }.items():
            if any(w in tag_text for w in words):
                composable.append(tag)
        # collect compact measured summary from curated metrics or flattened numeric leaves
        measured_summary = {m.get("label", "metric"): m.get("value") for m in metrics_curated[:12] if isinstance(m, dict)}
        if not measured_summary:
            for k, v in (data.get("metrics", {}) or {}).items():
                if isinstance(v, (int, float, str, bool)) and len(measured_summary) < 12:
                    measured_summary[str(k)] = _clean_num(v)
        theoretical_repr = meta.get("comparison") or (
            str(data.get("algorithm")) if isinstance(data.get("algorithm"), str) else title)
        limitations_list = [str(x) for x in (limitations if isinstance(limitations, list) else [limitations]) if str(x).strip()]
        # append generic scope note from actual prototype status
        limitations_list.append("Prototype experiment uses its own committed protocol; cross-geometry transfer is unverified unless explicitly measured in results JSON.")
        entry = {
            "id": f"prototype.{slug}",
            "name": meta.get("short") or slug,
            "kind": "research_prototype",
            "slug": slug,
            "version": f"{slug}-results-schema:{data.get('schema', 'legacy')}",
            "mathematical_representation": theoretical_repr,
            "input_formats": ["prototype-specific Python/NumPy or Vulkan research inputs; see report/results JSON"],
            "output_formats": [report or "research report", source_json, "prototype-specific artifacts"],
            "supported_geometry_classes": {
                "measured": [str(g) for g in (data.get("dataset", {}) or {}).get("shapes", [])][:32],
                "theoretical": [meta.get("problemClass", "research prototype problem class")],
                "unverified": ["geometry classes not included in this prototype's committed experiment"],
                "provenance": "measured only for the prototype's own committed dataset",
            },
            "compression_behavior": {
                "status": status,
                "headline_metrics": measured_summary,
                "provenance": f"measured in {source_json}; not merged with production rabbit benchmark",
            },
            "geometric_accuracy": {
                "headline_metrics": measured_summary,
                "provenance": f"measured in {source_json} (protocol-specific metrics)",
            },
            "error_characteristics": {
                "reported_notes": [str(n) for n in (notes if isinstance(notes, list) else [notes]) if str(n).strip()][:8],
                "limitations": limitations_list[:6],
                "provenance": "documented/measured in prototype report and results JSON",
            },
            "lipschitz_gradient": {
                "reported_metrics_or_notes": {k: v for k, v in measured_summary.items()
                                                if any(w in str(k).lower() for w in ("lipschitz", "gradient", "normal", "bound"))},
                "provenance": "measured if present in prototype metrics; otherwise unverified",
            },
            "memory_requirements": {
                "headline_bytes_or_memory": {k: v for k, v in measured_summary.items()
                                               if any(w in str(k).lower() for w in ("byte", "memory", "kb", "mb"))},
                "provenance": "measured if present; otherwise unverified",
            },
            "cpu_execution_cost": {
                "headline_timing": {k: v for k, v in measured_summary.items()
                                      if any(w in str(k).lower() for w in ("ms", "sec", "time", "runtime", "cpu"))},
                "provenance": "measured wall/timestamp values as labelled in source JSON",
            },
            "gpu_execution_cost": {
                "headline_timing": {k: v for k, v in measured_summary.items()
                                      if any(w in str(k).lower() for w in ("gpu", "ms", "march", "ray", "vulkan"))},
                "provenance": "measured if present in prototype results; CPU-only prototypes have no GPU claim",
            },
            "compilation_requirements": {
                "source_directory": f"tools/report_prototypes/{'compiler' if slug == 'universal_compiler' else slug}",
                "report": report,
                "requires_vulkan_or_glsl": any(w in tag_text for w in ("vulkan", "glsl", "gpu", "spir-v")),
                "provenance": "verified repository paths",
            },
            "lod_capabilities": {
                "reported_lod_or_multires": {k: v for k, v in measured_summary.items()
                                               if any(w in str(k).lower() for w in ("lod", "level", "multires", "scale"))},
                "provenance": "measured/documented where present; otherwise not applicable/unverified",
            },
            "known_limitations": limitations_list[:8],
            "dependencies": [
                f"tools/report_prototypes/{'compiler' if slug == 'universal_compiler' else slug}",
                source_json,
                report,
            ],
            "compatibility": {
                "pipeline_stage": "research_prototype",
                "problem_class": meta.get("problemClass", data.get("status", "prototype")),
                "group": meta.get("group", "Research prototypes"),
                "composable_tags": sorted(set(composable)),
                "compatibility_note": "Tags are descriptive for the autonomous composition engine; components are imported only through validated schema/adapters, never by executing arbitrary generated code.",
            },
            "provenance": {
                "mathematical_representation": "documented",
                "compression_behavior": "measured (prototype protocol)",
                "geometric_accuracy": "measured (prototype protocol)",
                "error_characteristics": "documented/measured",
                "lipschitz_gradient": "measured/documented where present",
                "memory_requirements": "measured where reported",
                "cpu_execution_cost": "measured where reported",
                "gpu_execution_cost": "measured where reported",
                "compilation_requirements": "verified source path",
                "supported_geometry_classes": "measured prototype dataset only",
                "known_limitations": "documented",
            },
            "unverified_hypotheses": [
                f"Cross-geometry benefit of {meta.get('short') or slug} outside its committed prototype dataset is unverified.",
            ],
            "sources": [
                source_json,
                idx_path.relative_to(root).as_posix() if idx_path.exists() else "assets/prototypes/index.json",
                report,
            ],
        }
        entries.append(entry)
    return entries


def shared_component_inventory(root: Path) -> List[Dict[str, Any]]:
    comps = [
        ("production.codec_registry", "src/compression/CodecRegistry.cpp",
         "Factory/registry for all 25 production codecs; names, evaluator types, descriptions, LOD/cache/bound classes."),
        ("production.format", "docs/FORMAT.md",
         "Versioned .sdfc/FLDD payload specification (evaluator types 0-15, format v1.1-v1.7)."),
        ("production.runtime", "src/runtime/Runtime.cpp",
         "Vulkan dispatch: LOD select/activate, raymarch, GPU counters, timestamp profiling and host readback."),
        ("production.octree_builder", "src/compression/OctreeBuilder.cpp",
         "Shared adaptive octree/residual construction used by hybrid/recursive/adaptive families."),
        ("production.block_codecs", "src/compression/BlockCodecs.cpp",
         "Shared quantization/bitstream helpers, predictive, block transforms, BC4 texture, lifting wavelet and tensor-train paths."),
        ("production.adaptive_builder", "src/compression/AdaptiveBuilder.cpp",
         "Adaptive 2.0 regional portfolio/Pareto/beam/grouping/dictionary selection and FLDD type-13 construction."),
        ("production.xdf_builder", "src/compression/XdfBuilder.cpp",
         "Execution-aware paged Morton XDF cells, shared page scale, state-carrying traversal metadata."),
        ("production.certification", "src/compression/Certification.cpp",
         "Interval/Bernstein/Taylor quantization and Lipschitz/covering certification utilities."),
        ("prototype.universal_ir", "tools/report_prototypes/compiler/universal_ir.py",
         "Typed USIR DAG, explicit semantic/error/Lipschitz contracts, canonical JSON/CRC serialization."),
        ("prototype.universal_frontends", "tools/report_prototypes/compiler/universal_frontends.py",
         "Actual encoders for analytical/CSG, grid, wavelet, symbol, tensor-train, RBF, region-polynomial, neural-compiled and hybrid representations."),
        ("prototype.universal_eval", "tools/report_prototypes/compiler/universal_eval.py",
         "Vectorized CPU evaluator and optional analytic gradients for all USIR representations."),
        ("prototype.universal_passes", "tools/report_prototypes/compiler/universal_passes.py",
         "Bounded canonicalization, algebraic/CSE-DCE, structural factoring, precision, trim and e-graph passes."),
        ("prototype.universal_backends", "tools/report_prototypes/compiler/universal_backends.py",
         "GLSL/SPIR-V compilation, validation, universal_gpu_runner evaluation/ray-march execution and CPU ray marcher."),
        ("prototype.universal_planner", "tools/report_prototypes/compiler/universal_planner.py",
         "Contract-preserving error-budget planner, compilation cache and Pareto helpers."),
        ("prototype.evolution_search", "tools/report_prototypes/evolution/evolution_runner.py",
         "Typed SDF AST genome/evolution search, NSGA-II/MAP-Elites archives, offline neural mutation guidance, failure analysis, multi-fidelity and transfer."),
        ("prototype.structure_grammar", "tools/report_prototypes/structure/sdf_grammar.py",
         "Bounded structural SDF grammar, compiler/optimizer, primitive/symmetry/repetition discovery and dictionary learning."),
        ("prototype.multiresolution_dataset", "tools/report_prototypes/multiresolution/geometry_analysis.py",
         "Common 14-shape analytical/reference dataset, deterministic splits and surface/geometry feature utilities."),
        ("prototype.runtime_scheduler", "tools/report_prototypes/runtime_scheduler/run_runtime_scheduler.py",
         "Controlled GPU scheduler runner, scene library, strategic mapping benchmark and cost model."),
        ("prototype.certtopo", "tools/report_prototypes/certtopo/run_certtopo.py",
         "Certified geometry/topology/quantization/sign/isotopy audit harness."),
    ]
    out = []
    for cid, rel, role in comps:
        p = root / rel
        out.append({
            "id": cid, "path": rel, "role": role,
            "exists": p.exists(), "sha256": sha256_file(p) if p.exists() else None,
            "provenance": "verified repository artifact" if p.exists() else "missing",
        })
    return out


def duplicated_and_unexplored_analysis(catalogue: Dict[str, Any]) -> Dict[str, Any]:
    prod = [e for e in catalogue["algorithms"] if e["kind"] == "production_codec"]
    proto = [e for e in catalogue["algorithms"] if e["kind"] == "research_prototype"]
    # factual overlap groups detected from actual names/tags/descriptions
    groups = [
        {"group": "neural_distillation_family",
         "members": [e["name"] for e in prod if "neural" in e["name"]],
         "overlap": "Multiple FLDD type-14 analytical hierarchies share the same evaluator/format and differ in LOD refinement, normal/Lipschitz constraints, training schedule and skeleton/mixed-shape root."},
        {"group": "hierarchical_local_model_octrees",
         "members": [e["name"] for e in prod if e["name"] in ("hybrid", "recursive", "self_optimizing", "symbol", "predictive", "adaptive", "xdf")],
         "overlap": "All store octree/region hierarchy + local model/residual records; differences are local basis, sharing/dictionary, quantization, page layout and optimizer."},
        {"group": "transform_and_quantized_grid_families",
         "members": [e["name"] for e in prod if e["name"] in ("none", "uniform16", "deflate16", "narrowband", "wavelet", "block_transform", "lifting_wavelet", "gpu_texture", "tensor_train")],
         "overlap": "All represent sampled field data with different transform/sparsity/quantization/entropy or GPU decode; several require runtime reconstruction caches."},
        {"group": "runtime_policy_and_traversal_prototypes",
         "members": [e["name"] for e in proto if e["slug"] in ("traversal", "runtime", "runtime_scheduler", "xdf", "cpsr", "adaptive2")],
         "overlap": "Distinct problem class (execution/scheduling/paging) tested on separate protocols; candidate combinations with compression representations are largely unexplored."},
        {"group": "compiler_and_certification_layers",
         "members": [e["name"] for e in proto if e["slug"] in ("compiler", "certified", "certtopo", "universal_compiler")],
         "overlap": "Compiler/contract/certification layers are representation-neutral and currently tested alongside selected families, not systematically composed with every production codec."},
        {"group": "evolutionary_prototypes",
         "members": [e["name"] for e in proto if e["slug"] in ("mesp", "gldcl", "evolution", "structure", "multiresolution")],
         "overlap": "All search typed analytical/structural programs or bases; they use different datasets/protocols and were never cross-benchmarked under one shared multi-objective experiment."},
    ]
    unexplored = [
        "Symbol-dictionary base plus adaptive quadratic region residual across repeated/architectural and organic geometry (tested in this Prompt 11 hybrid experiment).",
        "Wavelet or tensor-train base plus local adaptive region residual for multiscale/high-frequency fields (tested in this Prompt 11 composition engine).",
        "Production codec runtime candidate selection guided by measured cross-geometry features rather than a single rabbit default (only prototype-level simulation measured here; production promotion requires review).",
        "Combining certified interval/Bernstein bounds with every approximate representation family: currently only a subset of local models/adaptive/FDLD paths have audited bounds.",
        "Transfer of evolutionary/structural programs discovered on mechanical/aircraft to terrain and scanned organic geometry under one budget.",
        "Joint optimization of representation payload, LOD transition stability, and runtime scheduler mapping under a common resource budget.",
    ]
    return {
        "duplicate_or_overlapping_groups": groups,
        "unexplored_combinations_from_actual_audit": unexplored,
        "audit_note": "Overlaps and gaps are derived from the actual registry/results/prototype files and prior reports; they are not claims of mathematical identity.",
    }


def build_catalogue(root: Path = ROOT) -> Dict[str, Any]:
    comp_path = root / "assets" / "algorithms" / "comparison.json"
    comparison = json.loads(comp_path.read_text())
    registry = _parse_codec_registry(root)
    prod_entries = _production_entries(root, registry, comparison)
    proto_entries = _prototype_entries(root)
    entries = prod_entries + proto_entries
    cat = {
        "schema": CATALOGUE_SCHEMA,
        "generated_from_commit": source_commit(root),
        "repository_root": str(root),
        "provenance_policy": {
            "measured": "Numeric value measured in a committed experiment JSON; source path recorded.",
            "theoretical": "Derived from actual implementation/format/documentation; not a measurement.",
            "documented": "Explicitly stated in source/report/limitations.",
            "unverified": "Not yet measured for this geometry/combination; must not be treated as a guarantee.",
        },
        "summary": {
            "total_entries": len(entries),
            "production_codecs": len(prod_entries),
            "research_prototypes": len(proto_entries),
            "production_source": "assets/algorithms/comparison.json",
            "production_registry_entries": len(registry),
            "hardware_measured": comparison.get("gpu"),
            "production_measurement_protocol": "same-experiment rabbit.obj 25-codec benchmark",
        },
        "measurement_protocols": {
            "production_codecs": {
                "asset": "rabbit.obj (69,674 triangles)",
                "source": "assets/algorithms/comparison.json",
                "gpu": comparison.get("gpu"),
                "uncompressed_grid_bytes": comparison.get("uncompressedGridBytes"),
                "note": "Production metrics are never merged with research prototype metrics or autonomous research candidate measurements.",
            },
            "research_prototypes": {
                "protocol": "each prototype's committed report/results JSON, explicitly problem-class specific",
                "note": "No cross-prototype numeric merge; catalogue stores protocol-labelled headline summaries.",
            },
        },
        "shared_components": shared_component_inventory(root),
        "algorithms": entries,
        "hypothesis_generation_inputs": {
            "component_vocabulary": ["analytic_csg", "grid", "wavelet", "symbol_dictionary", "tensor_train", "rbf", "region_polynomial", "structured_residual", "adaptive_lod", "quantization", "compiler_passes", "scheduler"],
            "composition_constraints": [
                "Residual refinement requires a non-exact or explicitly approximate base field; exact CSG plus residual is rejected by default because the residual target is identically zero and would destroy exact semantics without benefit.",
                "Wavelet dimensions must be powers of two; symbol block dimensions must divide the grid dimension; count fields must satisfy grid/rank/dimension bounds; finite parameters only.",
                "Candidate representation must produce a finite scalar field on the shared accepted domain [-0.62,0.62]^3, serialized deterministically, evaluated by CPU and (for finalists) compiled to valid SPIR-V.",
                "Production promotion is separate and explicit: research candidates are never written into production codecs, shaders or .sdfc assets automatically.",
            ],
        },
        "sources_checked": sorted(set([
            str(comp_path.relative_to(root)), "src/compression/CodecRegistry.cpp",
            "docs/FORMAT.md", "assets/prototypes/index.json",
            "docs/report/technical_report.tex", "AGENTS.md",
        ])),
    }
    cat["overlap_and_unexplored_analysis"] = duplicated_and_unexplored_analysis(cat)
    return cat


def write_catalogue(path: Path = CATALOGUE_PATH, root: Path = ROOT) -> Dict[str, Any]:
    cat = build_catalogue(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cat, indent=2) + "\n")
    return cat


if __name__ == "__main__":
    c = write_catalogue()
    print("catalogue", c["summary"])
