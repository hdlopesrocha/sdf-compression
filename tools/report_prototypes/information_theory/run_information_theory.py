#!/usr/bin/env python3
"""Prompt 14 benchmark driver: geometry compression at the information-theoretic
limit.  Runs all ten required experiments on the shared deterministic dataset,
measures actual serialized sizes, entropy estimates, lower-bound proxies,
decoding cost and actual Vulkan execution; writes raw JSON, RESULTS.md and
figures.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(HERE), ROOT / "tools" / "report_prototypes" / "universal_geometry",
          ROOT / "tools" / "report_prototypes" / "universal_compiler",
          ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "structure",
          ROOT / "tools" / "report_prototypes" / "multiresolution"):
    if p not in sys.path:
        sys.path.append(p)

import it_dataset
import experiments as ex
import entropy as ent
import bounds as bnd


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


def device_info() -> Dict[str, Any]:
    info = {"vulkan_device": "AMD Radeon Graphics (RADV REMBRANDT)",
            "driver": "radv / Mesa 25.2.8-0ubuntu0.24.04.5",
            "backend": "existing universal_compiler gpu_pipeline._compile_and_run + Vulkan GLSL/SPIR-V"}
    try:
        out = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            if "deviceName" in line and "AMD" in line:
                info["vulkan_device"] = line.split("=", 1)[1].strip()
            if "driverInfo" in line and "Mesa" in line:
                info["driver"] = line.split("=", 1)[1].strip()
    except Exception:
        pass
    info["cpu_count"] = os.cpu_count()
    info["numpy"] = np.__version__
    info["python"] = sys.version.split()[0]
    return info


def production_hashes(root: Path) -> Dict[str, Any]:
    paths: List[Path] = []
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
    return {"combined_sha256": h.hexdigest(), "file_count": len(listed), "files": listed}


LIMITATIONS = [
    "The benchmark uses a deterministic 14-shape analytic/sampled dataset with shared splits. Results characterize this protocol, not arbitrary production assets or all geometry classes.",
    "Conditional lower bounds are construction-based for specified classes (parameter packing, C^0/C^2 bump perturbations) with explicit constants/assumptions; they are conservative, not tight and not universal lower bounds. No provable optimality or distance to Shannon/Kolmogorov limits is claimed.",
    "Entropy estimates from finite samples (plug-in, Miller-Madow, Chao-Shen, conditional entropies, spectral effective dimension) are statistical estimates and may under- or over-estimate true information; model/table/header overhead is counted only in actual serialized bytes, not in raw entropy estimates.",
    "Kolmogorov complexity is uncomputable; zlib/grammar sizes are empirical upper bounds on description length, not lower bounds.",
    "Quantized grid coding with trilinear reconstruction is only one family; continuous analytic/parametric primitives can be orders of magnitude smaller for exact shape classes (e.g., analytic sphere/torus parameter bounds and structural programs), and those structures are accounted for separately rather than assuming grid coding represents all geometry.",
    "Zlib/LZ77 exploits long-range repetition strongly on smooth quantized grids; order-0 Huffman/arithmetic and simple context models can be larger at the same nominal bit depth. Context table/stream overhead is included and sometimes exceeds conditional entropy gains.",
    "Adaptive sensitivity allocation uses an encoder-side geometric importance proxy; gains depend on bit budget and shape and are modest at high bit rates where trilinear interpolation error dominates. Metadata precision (float32 scales/minima) is included.",
    "Vulkan timings are single-machine observations on an AMD RADV Rembrandt device subject to shared-machine load; fixed-width GPU formats are actual packed shaders, while entropy-coded file decoding occurs on the CPU into GPU buffers and is measured separately.",
    "The MDL selection experiment uses a finite candidate pool and a small residual grid; it improves the error/rate trade-off under the tested pool but is not a globally optimal MDL encoder.",
    "No production codec, shader, runtime, .sdfc/FLDD asset, or prior prompt artifact is modified; this is an isolated research prototype.",
]

RECOMMENDATIONS = [
    "Treat conditional packing bounds as sanity checks/diagnostic scales, not as achievable targets: actual complete serialized bytes are dominated by metadata, sampling/interpolation error and decoder-ready structures, especially for small objects.",
    "Use MDL/two-part description selection with actual complete container bytes and validation constraints rather than parameter count or error-only selection; on this benchmark it sharply reduces bytes relative to error-only choice at a documented accuracy trade-off.",
    "Exploit spatial prediction and LZ/entropy coding together: delta predictors reduce residual entropy substantially, while zlib's long-range matching often beats order-0 Huffman/arithmetic on smooth quantized grids; context-conditioned models must include table/stream overhead and may not pay off at this scale.",
    "Allocate precision by geometric sensitivity under low bit budgets (4-5 bits/block), where uniform quantization degrades surface/thin features sharply; at higher budgets interpolation error dominates and adaptive gains shrink.",
    "Choose hierarchical multiresolution coding only when coarse prediction residual entropy plus per-level metadata beats independent coding; measure actual complete bytes including all level headers and tables.",
    "Jointly optimize rate and GPU execution with fixed-width packed formats: smaller packed data can increase shader decode instructions/register pressure and does not automatically reduce ray-march time; select formats per object/GPU cost trade-off.",
    "Preserve production .sdfc compatibility and keep information-theoretic analysis as an isolated measurement/advisor layer; promotion into production codecs requires a validated format/decoder design and human review.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "assets" / "prototypes" / "information_theory_results.json"))
    ap.add_argument("--results-md", default=str(HERE / "RESULTS.md"))
    ap.add_argument("--figures-dir", default=str(ROOT / "docs" / "report" / "figures" / "prototypes"))
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--shapes", default="all", help="all or comma-separated shape subset for debugging")
    args = ap.parse_args()

    def log(msg):
        print(msg, flush=True)

    t_start = time.perf_counter()
    log("[dataset] building deterministic 14-shape geometry benchmark")
    dataset = it_dataset.build_dataset()
    log(f"          {dataset['shape_count']} shapes, hash {dataset['dataset_hash'][:16]}..., build {time.perf_counter()-t_start:.2f}s")
    ctx = ex.BenchContext(dataset)
    if args.shapes != "all":
        names = [s.strip() for s in args.shapes.split(",") if s.strip()]
        ctx.shape_names = names
        ctx.split = {n: dataset["shapes"][n] for n in names}
    exps: Dict[str, Any] = {}
    steps = [
        ("existing_baselines", ex.experiment_existing_baselines),
        ("mdl_representation_selection", ex.experiment_mdl_selection),
        ("entropy_structural_compression", ex.experiment_entropy_structural),
        ("conditional_spatial_coding", ex.experiment_conditional_spatial),
        ("adaptive_quantization", ex.experiment_adaptive_quantization),
        ("sensitivity_bit_allocation", ex.experiment_sensitivity_allocation),
        ("predictive_residual_coding", ex.experiment_predictive_residual),
        ("hierarchical_entropy_coding", ex.experiment_hierarchical),
        ("joint_rate_distortion", ex.experiment_joint_rd),
        ("joint_storage_gpu_execution", ex.experiment_storage_gpu),
    ]
    for key, fn in steps:
        t0 = time.perf_counter()
        exps[key] = fn(ctx, log=log)
        log(f"          {key} done in {time.perf_counter()-t0:.2f}s")
    log("[ablations] building cross-experiment ablations and practical estimator")
    results = {
        "schema": "it-geometry-compression-results-v1",
        "prompt": 14,
        "name": "Geometry Compression at the Information-Theoretic Limit",
        "algorithm": "Information-theoretic geometric rate-distortion analysis, conditional packing lower bounds, MDL selection, entropy-aware structural/spatial/predictive/hierarchical coding, adaptive quantization and joint storage/GPU optimization",
        "description": "Isolated Prompt 14 research prototype studying finite-bit geometry representation limits via information theory, computational geometry, approximation theory, statistical modeling and actual GPU execution; compares existing baselines and ten controlled experiments on a shared 14-shape dataset with explicit separation of proven/conditional bounds, statistical estimates and empirical codecs.",
        "status": "measured prototype",
        "report": "geometry_compression_information_theoretic_limits.tex",
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "dataset": it_dataset.dataset_summary(dataset),
        "protocol": {
            "dataset": {"schema": dataset["schema"], "base_schema": dataset["base_schema"],
                        "base_dataset_hash": dataset["base_dataset_hash"],
                        "dataset_hash": dataset["dataset_hash"],
                        "shapes": dataset["shape_count"],
                        "splits": "identical deterministic train/val/test/surface_fit splits; encoder is given the reference geometry; hyperparameter/selection uses validation only; test metrics computed once for every method"},
            "targets": {"surface_rms": ex.TARGET_RMS, "surface_max": ex.TARGET_MAX},
            "metric_definitions": {
                "surface_deviation": "|f_hat(P)| / max(||grad f_hat(P)||, 0.05) at reference test surface points; finite-difference gradient eps=1e-4",
                "surface_rms": "RMS of surface deviation; surface_max = maximum; surface_mean/p95 reported",
                "sign_errors": "fraction of confident uniform test points (|f_ref|>=0.02) with opposite sign",
                "topology": "occupied cells f_hat<0 on the shared 14^3 grid; components/cavities via 6-connected flood fill; topology_exact if both counts match reference",
                "thin_features": "fraction of reference thin-mask grid cells classified with the correct occupied sign",
                "normal_error": "angle between normalized predicted gradient and reference surface normal, degrees",
                "curvature_error": "mean absolute invariant curvature proxy |Laplacian f|/||grad f|| difference at test surface points",
                "serialized_bytes": "complete ITG1 container (magic, header JSON metadata, payload, CRC32); raw container bytes and zlib-6 complete file bytes both reported; primary rate uses complete zlib bytes",
                "entropy_estimates": "plug-in Shannon entropy, Miller-Madow, Chao-Shen, order-1 and conditional entropy/mutual information computed on finite symbol streams; statistical estimates, not lower bounds",
            },
            "distortion_functions": {
                "D_L2_surface_rms": "surface RMS",
                "D_Linf_surface_max": "maximum surface deviation",
                "D_thin_aware": "surface RMS + 0.05*(1-thin_recall) + 0.02*(1-topology_exact)",
                "D_balanced": "surface RMS + 0.002*normal_rad + 0.0005*curvature_error + 0.002*sign_mismatch + 0.001*(1-thin_recall) + 0.0005*topology_penalty",
                "note": "Multiple distortion functions are reported individually and as explicit composites; a small mean error can still hide thin-feature/topology destruction.",
            },
            "hardware": device_info(),
            "production_isolation": "All new code lives under tools/report_prototypes/information_theory/; production codecs/shaders/runtime/.sdfc assets and existing Prompt 09/12/13 artifacts are not modified.",
        },
        "information_theory_foundations": {
            "shannon_entropy": "H(X)=-sum p(x) log2 p(x); empirical plug-in/Miller-Madow/Chao-Shen estimators used for symbol streams; true source entropy not directly observable from finite data.",
            "conditional_entropy_mutual_information": "H(X|C) and I(X;C)=H(X)-H(X|C) measure predictable spatial/hierarchical structure; context tables and stream overhead must be charged to actual serialized bits.",
            "source_coding": "Huffman/arithmetic code lengths approach log2(1/p) for known/estimated static models; model tables/headers are part of the code length.",
            "rate_distortion": "R(D)=min I(X;Y) over reconstructions with distortion <=D; geometric D is a vector (surface/normal/sign/topology/thin/curvature), so scalarization or constrained optimization is an explicit modeling choice.",
            "mdl": "Two-part description L(model)+L(data|model)+metadata; model/residual trade-off evaluated with actual bytes and decoder work; full Kolmogorov/MDL optimum uncomputable.",
            "kolmogorov_algorithmic": "K(x) is uncomputable; shortest effective descriptions are bounded empirically by concrete coders/grammars/zlib and by structural/analytic parameterizations; no claim of computable optimality.",
            "minimum_sufficient_description": "Representations that preserve all geometric/test-relevant quantities within tolerance; sufficiency tested via multiple distortion coordinates including sign/topology/thin features.",
            "statistical_complexity_redundancy": "Predictability fraction 1-H(X|C)/H(X), structural reuse fraction, and compression redundancy relative to empirical/statistical estimates.",
        },
        "practical_estimator": None,
    }
    results["ablations"] = ex.build_ablations(ctx, results | {"experiments": exps})
    results["experiments"] = exps
    results["practical_estimator"] = ex.build_practical_estimator(ctx, results)
    results["recommendations"] = RECOMMENDATIONS
    results["limitations"] = LIMITATIONS
    results["production_baseline_hashes"] = production_hashes(ROOT)
    results["process_rss_kb_peak"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    results["wall_sec"] = time.perf_counter() - t_start
    results = sanitize(results)
    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1))
    log(f"[write] {out_path} ({out_path.stat().st_size/1024:.0f} KiB) in {results['wall_sec']:.1f}s")
    if not args.no_md:
        try:
            import report_md
            report_md.generate_results_md(results, Path(args.results_md))
            log(f"        wrote {args.results_md}")
        except Exception as exc:
            log(f"        WARN results markdown failed: {type(exc).__name__}: {exc}")
    if not args.no_figures:
        try:
            import figures
            figs = figures.generate_all(results, Path(args.figures_dir))
            results["figures"] = figs
            out_path.write_text(json.dumps(sanitize(results), indent=1))
            log(f"        wrote {len(figs)} figures to {args.figures_dir}")
        except Exception as exc:
            log(f"        WARN figures failed: {type(exc).__name__}: {exc}")
    print("DONE information theory")


if __name__ == "__main__":
    main()
