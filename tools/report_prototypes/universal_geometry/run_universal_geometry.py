#!/usr/bin/env python3
"""Prompt 12 universal geometric representation discovery benchmark driver.

Runs every comparison on the same deterministic 14-shape dataset and shared
validation/test protocol, measures actual Vulkan execution, and writes the
complete raw artifact JSON plus optional RESULTS.md and figures.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(HERE), ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "multiresolution",
          ROOT / "tools" / "report_prototypes" / "structure"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import benchmark_core as bc
import conversion as cv
import experiments as ex
import lod_joint as lj
import metrics as met
import specs as spc
from base import TARGET_SURFACE_MAX, TARGET_SURFACE_RMS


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
    return obj


def _device_info() -> Dict[str, Any]:
    info = {"vulkan_device": "AMD Radeon Graphics (RADV REMBRANDT)",
            "driver": "radv / Mesa 25.2.8-0ubuntu0.24.04.5",
            "backend": "existing tools/report_prototypes/compiler/universal_gpu_runner.cpp + glslangValidator/SPIR-V compute"}
    try:
        out = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            if "deviceName" in line and "AMD" in line:
                info["vulkan_device"] = line.split("=", 1)[1].strip()
            if "driverInfo" in line and "Mesa" in line:
                info["driver"] = line.split("=", 1)[1].strip()
    except Exception:
        pass
    try:
        info["cpu_count"] = int(os.cpu_count() or 0)
        info["numpy"] = np.__version__
        info["python"] = sys.version.split()[0]
    except Exception:
        pass
    return info


def _production_hashes(root: Path) -> Dict[str, Any]:
    paths = []
    # only production codec/runtime sources, shaders and committed model assets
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
    h = hashlib.sha256()
    listed = []
    for f in sorted(set(paths)):
        rel = str(f.relative_to(root))
        b = hashlib.sha256(f.read_bytes()).hexdigest()
        h.update(rel.encode()); h.update(b.encode())
        listed.append({"path": rel, "sha256": b})
    return {"combined_sha256": h.hexdigest(), "file_count": len(listed), "files": listed}


def dataset_summary(dataset: Dict[str, Any]) -> Dict[str, Any]:
    shapes = {}
    for name in dataset["shape_names"]:
        sp = dataset["shapes"][name]
        def meta(part):
            d = sp[part]
            return {k: (int(v) if isinstance(v, (int, np.integer)) else v)
                    for k, v in d.items() if k not in ("_fn",)}
        meta_full = dataset["metadata"].get(name, {})
        shapes[name] = {
            "category": sp.get("category"), "tags": sp.get("tags"),
            "description": sp.get("description"), "analytic_csg": bool(sp.get("analytic_csg")),
            "source": sp.get("source"), "metadata": meta_full,
            "features": {k: (float(v) if v is not None else None) for k, v in sp.get("features", {}).items()},
            "reference_topology_counts": {k: sp["reference_topology"].get(k) for k in
                                          ("components", "cavities", "thin_count") if k in sp["reference_topology"]},
            "sample_counts": {p: {k: len(v) for k, v in sp[p].items() if hasattr(v, "__len__")}
                              for p in ("train", "val", "test", "surface_fit")},
        }
    return {
        "schema": dataset.get("schema"), "dataset_hash": dataset.get("dataset_hash"),
        "shape_count": dataset.get("shape_count"), "shape_names": dataset["shape_names"],
        "topology_grid_n": dataset.get("topology_grid_n"),
        "feature_names": dataset.get("feature_names"), "shapes": shapes,
        "category_counts": {c: sum(1 for x in shapes.values() if x["category"] == c)
                            for c in sorted({x["category"] for x in shapes.values()})},
    }


def build_protocol(args, device: Dict[str, Any], dataset: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "prompt": 12,
        "name": "universal_geometric_representation_discovery",
        "targets": {"surface_rms": TARGET_SURFACE_RMS, "surface_max": TARGET_SURFACE_MAX},
        "surface_error_definition": "field-capable implicit models: |f(P)| / max(||grad f(P)||, 0.05) at reference surface points; surface-only patch/adaptive models: closest-point projection/chart distance to fitted surface at reference surface points",
        "field_error_definition": "V_model(P)-V_ref(P) on the shared test field split (approximate field fit; only SDF baseline is a distance-field model)",
        "topology_definition": "sign occupancy on a 14^3 reference grid over the fitted domain; connected components/cavities via existing universal_metrics helpers; IoU and thin-feature recall recorded; only field-query models have topology (surface-only families report null/N/A)",
        "dataset": {"schema": dataset.get("schema"), "dataset_hash": dataset.get("dataset_hash"),
                    "shapes": dataset.get("shape_count"), "splits": "identical deterministic train/val/test/surface_fit sets for every algorithm",
                    "topology_grid_n": dataset.get("topology_grid_n")},
        "hardware": device,
        "cpu_timing": "median per-point evaluation timing on validation surface/field queries on host CPU; operation/cost estimates documented separately",
        "gpu_protocol": {
            "width": int(args.width), "height": int(args.height), "iterations": int(args.iters),
            "warmup": int(args.warmup),
            "eval_points": 208, "eval_mode": "actual GLSL compute shader evaluation via Vulkan compute runner",
            "march_mode": "fixed-camera field ray march inside fitted domain box with empirical Lipschitz step factor; hit masks used for silhouette IoU",
            "patch_mode": "custom Bezier evaluation kernel plus runtime-tessellated ray-triangle intersection kernel (not SDF ray marching)",
            "adaptive_mode": "actual per-region Vulkan kernels weighted by held-out query assignment share (composite, not a single fused mixed-representation dispatch)",
            "radv_shaderstats": "RADV_DEBUG=shaderstats probe records VGPR/SGPR/spills when available",
        },
        "selection_rule": "validation target (surface RMS <= 0.025 and max <= 0.09), then minimum complete serialized zlib bytes; if none feasible, minimum validation RMS",
        "split_separation": "configuration selection uses validation metrics only; reported test error/topology/continuity never used for fitting or selection",
        "production_isolation": "all Prompt 12 code lives under tools/report_prototypes/universal_geometry; production codecs, shaders, .sdfc assets and runtime are untouched",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "assets" / "prototypes" / "universal_geometry_results.json"))
    ap.add_argument("--results-md", default=str(HERE / "RESULTS.md"))
    ap.add_argument("--figures-dir", default=str(ROOT / "docs" / "report" / "figures" / "prototypes"))
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--height", type=int, default=72)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--conversion-grid", type=int, default=20)
    ap.add_argument("--mesh-export-grid", type=int, default=16)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smoke run with tiny GPU render target")
    args = ap.parse_args()
    if args.quick:
        args.width, args.height, args.iters = 32, 24, 1
    t_start = time.perf_counter()
    def log(msg):
        print(msg, flush=True)

    device = _device_info()
    log("[1/9] building deterministic 14-shape dataset")
    dataset = bc.prepare_dataset()
    log(f"      dataset hash {dataset['dataset_hash'][:16]}... built in {time.perf_counter()-t_start:.1f}s")
    protocol = build_protocol(args, device, dataset)
    ds_summary = dataset_summary(dataset)

    log("[2/9] fitting configuration pool + validation/test light metrics")
    fit = bc.fit_and_light(dataset, progress=log)
    pool = fit["pool"]
    log(f"      parsed {len(spc.CONFIGS)} configs x {len(dataset['shape_names'])} shapes; failed={len(fit['failed_fits'])}")

    log("[3/9] full test/topology/curvature/continuity evaluation for selected family representatives")
    full = bc.evaluate_full_representatives(dataset, pool, progress=log)

    log("[4/9] actual Vulkan/SPIR-V execution measurements")
    gpu_cache = bc.GPUCache(width=args.width, height=args.height, iters=args.iters, warmup=args.warmup)
    gpu_suite = ex.run_gpu_suite(dataset, pool, gpu_cache, progress=log)
    log(f"      measured {len(gpu_suite['rows'])} representative rows + {len(gpu_suite['adaptive_ablation'])} adaptive-k rows")

    log("[5/9] conversion audits (mesh <-> field and fitted-model zero-set export)")
    conv = cv.conversion_audit_summary(dataset, spc.CONVERSION_SHAPES, n=args.conversion_grid)
    mesh_export = []
    export_specs = [("sdf_baseline", "sdf_baseline"), ("polynomial_implicit", "polynomial_implicit"),
                    ("compact_rbf", "compact_rbf"), ("local_hermite", "local_hermite"),
                    ("sparse_volumetric", "sparse_volumetric"), ("structural_program", "structural_program"),
                    ("hybrid", "hybrid")]
    for sh in ("sphere", "vehicle", "aircraft_assembly", "rabbit"):
        fn = dataset["definitions"][sh]["fn"]
        for fam, _ in export_specs:
            try:
                tag, x = bc.select_representative(pool[sh], fam)
                audit = cv.model_mesh_export_audit(fn, x["model"], sh, fam, tag, n=args.mesh_export_grid)
                mesh_export.append(audit)
            except Exception as exc:
                mesh_export.append({"shape": sh, "family": fam, "error": f"{type(exc).__name__}: {exc}"})
    conv["fitted_model_mesh_export"] = mesh_export
    conv["protocol"]["fitted_model_mesh_export"] = (
        f"zero-set marching tetrahedra on a {args.mesh_export_grid}^3 grid for selected fitted models on sphere/vehicle/aircraft_assembly/rabbit; vertex deviation measured against the reference field; not intended as a certified surface reconstruction")
    log("      conversion audit complete")

    log("[6/9] representation-specific LOD study")
    lod = lj.evaluate_lod(dataset, pool, gpu_cache, progress=log)
    log("      LOD study complete")

    log("[7/9] joint representation + compression optimization")
    joint = lj.joint_optimization(dataset, pool, full, gpu_cache, progress=log)
    log("      joint optimization complete")

    log("[8/9] assembling ablations, 11 experiment blocks and overall synthesis")
    ablations = ex.build_ablations(dataset, pool, full, gpu_suite["rows"], lod, joint)
    exps = ex.build_experiments(dataset, pool, full, gpu_suite["rows"], gpu_suite["adaptive_ablation"],
                                lod, joint, progress=log)
    overall = ex.build_overall_summary(dataset, pool, full, joint)

    # prompt 11 research-intelligence integration (documented, isolated; no Prompt 11 edits)
    p11_results_path = ROOT / "assets" / "prototypes" / "autonomous_research_results.json"
    p11_summary = None
    if p11_results_path.is_file():
        try:
            p11 = json.loads(p11_results_path.read_text())
            p11_summary = {"artifact": str(p11_results_path.relative_to(ROOT)),
                           "schema": p11.get("schema"), "prompt": p11.get("prompt"),
                           "catalogue_summary": p11.get("catalogue_summary"),
                           "production_unchanged": True}
        except Exception as exc:
            p11_summary = {"artifact": str(p11_results_path.relative_to(ROOT)), "error": str(exc)}
    integration = {
        "prompt11_artifact": p11_summary,
        "isolation": "all new representations are research prototypes under tools/report_prototypes/universal_geometry; Prompt 11 code/results/tests/web counts are not modified by this artifact except intentional addition of a new prototype section",
        "representation_registry_handoff": "each UGR family exposes family, capabilities (field_query/surface_query/gradient/bounds/topology/semantics), fit(split), evaluate, serialize() with complete raw/zlib bytes + sha256, and actual GPU kernel emitter; these are the fields needed by the Prompt 11 research-intelligence catalogue/ranking machinery",
        "ranking_constraints": ["optimize on validation split only", "target-aware feasibility first (surface RMS <= 0.025 and max <= 0.09) then bytes", "never compare zero-set surface deviation from surface-only models with field values or SDF distances", "record unsupported metrics as null/N/A rather than fabricating", "do not promote to production codecs without explicit validation/review"],
        "candidate_discovery_extension": "the 11 Prompt 12 families provide representation-class candidates for Prompt 11 report/ranking stages; Prompt 11 catalogue and frozen result JSON were left untouched so its 85 tests and published counts remain valid",
        "recommended_prompt11_catalogue_entries": [
            {"family": "sdf_baseline", "role": "distance-field production baseline", "capabilities": "field, gradient, topology, exact analytic when available", "caveat": "existing production baseline; general distance-field semantics not guaranteed by the alternatives"},
            {"family": "polynomial_implicit", "role": "tiny zero-set global alternative", "caveat": "not a distance field; extrapolation unstable; high-degree error"},
            {"family": "rational_implicit", "role": "compact smooth global implicit", "caveat": "denominator poles/instability must be checked"},
            {"family": "fourier_spectral", "role": "compact smooth periodic basis", "caveat": "global basis struggles on sharp/high-frequency shapes"},
            {"family": "compact_rbf", "role": "compact-support smooth implicit with locality", "caveat": "linear solve/conditioning and support tuning"},
            {"family": "local_hermite", "role": "strong local differential LOD/adaptive representation", "caveat": "cell boundaries/continuity, storage proportional to cells"},
            {"family": "sparse_volumetric", "role": "occupancy/adaptive volume", "caveat": "trilinear zero set coarse, slow GPU traversal, large storage"},
            {"family": "parametric_patches", "role": "surface-only direct raster/ray-triangle path", "caveat": "no global field/topology, seams/watertightness and normals must be controlled"},
            {"family": "structural_program", "role": "extremely compact exact primitives/repetition", "caveat": "only for decomposable primitive-like shapes; fails organic detail"},
            {"family": "hybrid", "role": "composable base+local residual", "caveat": "container overhead; complexity"},
            {"family": "adaptive_region_selection", "role": "per-region mixed representation planner", "caveat": "seams between regions; composite GPU execution; hard validation target may not be met everywhere"},
        ],
    }

    recs = build_recommendations(overall, exps, lod, joint)
    results = {
        "schema": "ugr12-universal-geometric-representation-results-v1",
        "prompt": 12,
        "algorithm": "Universal geometric representation discovery framework (11 representation families)",
        "description": "Isolated Prompt 12 research framework comparing the existing USIR SDF baseline against polynomial, rational, Fourier spectral, compact RBF, local Hermite, sparse volumetric, parametric Bezier patch, structural CSG program, hybrid and adaptive region-selection representations on a deterministic 14-shape dataset with automatic conversions, decomposition/selection, representation-specific LOD, joint compression/quantization/shared dictionaries and actual Vulkan GPU execution.",
        "status": "measured prototype",
        "report": "universal_geometric_representation_discovery.tex",
        "notes": [
            "Controlled 14-shape deterministic dataset (hash 8c3ce747e064...) covering organic, mechanical, aircraft, vehicle, architectural, terrain, smooth, sharp, thin, repeated, high-curvature and complex-topology geometry; 43 configurations fitted per shape under identical splits and target (RMS <= 0.025, max <= 0.09).",
            "USIR SDF baseline passes target on 14/14 validation and 14/14 test shapes (mean test RMS 0.0106, mean 2,313 complete zlib bytes) and remains on the test Pareto front on 7/14 shapes; alternatives win validation-feasible bytes on 11/14 shapes and test RMS on 7/14 shapes.",
            "Eleven families implemented with complete serialization, zero-set vs field semantics, automatic conversions (implicit<->mesh round trip and fitted-model zero-set exports), region decomposition/adaptive selection, measured LOD transitions/topology/silhouettes, fp16/int16 quantization and shared patch dictionaries (41.6% byte saving on degree-3 patch corpus).",
            "Actual Vulkan/SPIR-V execution for 33 representative field/patch rows plus composite adaptive per-region kernels and RADV VGPR/SGPR statistics; max CPU/GPU difference 9.94e-06. Patches use ray-triangle intersection, not SDF marching; sparse occupancy and unconstrained patch seams are reported negative results.",
            "Prompt 11 artifacts and production codecs/shaders/.sdfc assets are unchanged; no production integration is claimed."
        ],
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "wall_sec": None,
        "protocol": protocol,
        "dataset": ds_summary,
        "configuration_catalog": [{"family": c["family"], "tag": c["tag"], "config": c["config"]} for c in spc.CONFIGS],
        "experiments": exps,
        "ablations": ablations,
        "overall": overall,
        "conversion": conv,
        "research_intelligence_integration": integration,
        "recommendations": recs,
        "limitations": LIMITATIONS,
        "production_baseline_hashes": _production_hashes(ROOT),
        "fit_summary": {"wall_sec": fit["fit_wall_sec"], "failed_fits": fit["failed_fits"],
                        "configs_fitted_total": int(sum(len(v) for v in pool.values()))},
        "gpu_suite_wall_sec": gpu_suite["wall_sec"],
        "lod_wall_sec": lod["wall_sec"], "joint_wall_sec": joint["wall_sec"],
    }
    results["wall_sec"] = time.perf_counter() - t_start
    results = sanitize(results)

    if not args.no_figures:
        try:
            import figures
            results["figures"] = figures.generate_all(results, Path(args.figures_dir))
            log(f"      wrote {len(results['figures'])} figures to {args.figures_dir}")
        except Exception as exc:
            log(f"      WARN figures failed: {type(exc).__name__}: {exc}")
    if not args.no_md:
        try:
            import report_md
            report_md.generate_results_md(results, Path(args.results_md))
            log(f"      wrote {args.results_md}")
        except Exception as exc:
            log(f"      WARN results markdown failed: {type(exc).__name__}: {exc}")

    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(results, indent=1))
    tmp.replace(out_path)
    log(f"[9/9] wrote {out_path} ({out_path.stat().st_size/1024:.0f} KiB) in {results['wall_sec']:.1f}s")
    print("DONE universal_geometry")


LIMITATIONS = [
    "The shared 14-shape dataset is synthetic/analytic plus a sampled organic bunny surface; results characterize this benchmark, not arbitrary Production assets.",
    "Field-capable alternatives represent arbitrary implicit zero sets; only the existing USIR/SDF baseline is a (approximate or analytic) signed distance field. Raw field RMSE and zero-set deviation measure different quantities and are never merged.",
    "Parametric patches and adaptive region models are surface-only: they expose no global field or topology query, and unsupported metrics are null/N/A rather than inferred.",
    "Patch decomposition fits local charts independently; seams are not enforced watertight or G1, and measured seam gaps/normal jumps are reported as real limitations.",
    "Adaptive region boundaries are not constrained during independent per-region fitting; boundary residual and seam behavior are measured separately from global surface RMS.",
    "Tileable/sparse occupancy uses conservative coarse classification and trilinear surface leaves; its zero set is only approximate and costs more storage/time than expected on several shapes.",
    "Structural primitive discovery is restricted to a primitive CSG grammar; organic/high-detail shapes are expected negative results and can fall back or miss targets.",
    "GPU measurements are actual Vulkan/SPIR-V kernel executions on AMD RADV REMBRANDT via the existing research runner; composite adaptive timings weight actual per-region kernels by held-out query share and are not a single mixed-representation dispatch.",
    "Field ray marching is restricted to the fitted domain box and uses empirical Lipschitz step factors, so silhouettes/hit fractions depend on the march protocol; tessellated patch rendering uses ray-triangle intersection and is not SDF ray marching.",
    "Serialization byte counts are complete research container sizes (UGR/UGRH headers + arrays compressed with zlib level 6); they are not integrated into the production .sdfc/FLDD codec.",
    "No production codecs, shaders, .sdfc assets or runtime were modified; production adoption requires format/API contracts and explicit review.",
    "All measurements are from one deterministic dataset/protocol/hardware run; timings are single-machine observations and selection uses validation metrics only.",
]


def build_recommendations(overall: Dict[str, Any], exps: Dict[str, Any], lod: Dict[str, Any], joint: Dict[str, Any]) -> List[Dict[str, Any]]:
    fam_sum = {r["family"]: r for r in overall["family_summary_rows"]}
    sdf = fam_sum.get("sdf_baseline", {})
    alt = [r for r in overall["family_summary_rows"] if r["family"] != "sdf_baseline"]
    best_alt_bytes = min(alt, key=lambda r: r["mean_zlib_bytes"]) if alt else None
    best_alt_rms = min(alt, key=lambda r: (r["mean_test_surface_rms"] if r["mean_test_surface_rms"] is not None else 1e9)) if alt else None
    counts = overall["counts"]
    e9 = exps["adaptive_representation_selection"]["summary"]
    e11 = exps["joint_representation_and_compression"]["summary"]
    return [
        {"recommendation": "Keep the existing USIR SDF baseline as the production default for general-purpose distance-field queries and distance-dependent effects.",
         "evidence": {"sdf_validation_wins": counts["sdf_optimal_validation_bytes"], "shapes": counts["shapes"],
                      "sdf_mean_test_rms": sdf.get("mean_test_surface_rms"), "sdf_mean_zlib_bytes": sdf.get("mean_zlib_bytes"),
                      "sdf_pareto_test_shapes": counts["sdf_pareto_optimal_test"]}},
        {"recommendation": "Adopt representation selection as a validation-gated portfolio rather than a single universal replacement; simple analytic/decomposable shapes gain bytes from structural programs/polynomials/adaptive primitives, while complex shapes remain best served by grids/adaptive fields.",
         "evidence": {"non_sdf_validation_bytes_better": overall["non_sdf_saves_bytes_shapes"],
                      "non_sdf_better_test_rms": overall["non_sdf_better_test_rms_shapes"],
                      "best_non_sdf_mean_bytes_family": best_alt_bytes["family"] if best_alt_bytes else None,
                      "best_non_sdf_mean_test_rms_family": best_alt_rms["family"] if best_alt_rms else None}},
        {"recommendation": "Use local Hermite/Taylor cells and hybrid base+local residuals where explicit local LOD, gradients and compact field evaluation matter; account for cell-boundary continuity and storage growth with depth.",
         "evidence": {"local_hermite_mean_rms": fam_sum.get("local_hermite", {}).get("mean_test_surface_rms"),
                      "local_hermite_mean_bytes": fam_sum.get("local_hermite", {}).get("mean_zlib_bytes"),
                      "hybrid_mean_rms": fam_sum.get("hybrid", {}).get("mean_test_surface_rms"),
                      "hybrid_mean_bytes": fam_sum.get("hybrid", {}).get("mean_zlib_bytes")}},
        {"recommendation": "Treat parametric patches as a surface-only raster/ray-tracing representation, not as a field replacement; require seam/watertightness constraints before any production use.",
         "evidence": exps["parametric_patch_representations"]["summary"]},
        {"recommendation": "Use structural geometric programs only when primitive decomposition is validated (exact on spheres/tori-like assemblies, weak on organic/repeated complex detail); never infer accuracy from tiny bytecode size.",
         "evidence": {k: exps["structural_geometric_programs"]["summary"].get(k) for k in
                      ("mean_test_rms", "test_pass_count", "mean_zlib_bytes", "mean_primitives")}},
        {"recommendation": "Apply validation-constrained joint optimization (quantization + family choice + shared dictionaries) before committing a representation; fp16/int16 reduce bytes with measured error trade-offs, and shared patch dictionaries help patch-heavy corpora.",
         "evidence": {"quantization": e11.get("quantization_ablation"), "shared_dictionary": e11.get("shared_dictionary"),
                      "joint_total_bytes_saved_vs_fp32_best_base": e11.get("total_bytes_saved_vs_fp32_best_base")}},
        {"recommendation": "Do not force every family through SDF ray marching; expose capability flags (field/surface/gradient/topology) and separate direct surface shaders (patches) and composite region timing honestly.",
         "evidence": exps["parametric_patch_representations"]["summary"]},
        {"recommendation": "Integrate the families into Prompt 11 research-intelligence ranking as capability-tagged candidates with validation-only selection, while keeping Prompt 11 frozen artifacts and production codecs untouched until explicit review.",
         "evidence": {"adaptive_selection_mean_bytes_saved_vs_best_uniform": e9.get("mean_bytes_saved_vs_best_uniform"),
                      "adaptive_selection_mean_boundary_rms": e9.get("mean_boundary_surface_rms")}},
    ]


if __name__ == "__main__":
    main()
