#!/usr/bin/env python3
"""Derive per-image render time and estimated FLOPs for every benchmark render/LOD image.

Inputs
------
assets/algorithms/comparison.json
    Measured GPU benchmark data written by ``sdfc compare`` (ray-march timestamps,
    average march steps, hit rate, traversal/model counters and per-LOD accuracy).

Outputs
-------
assets/algorithms/image_metrics.json
    Per-algorithm metrics for the three algorithm result images (finest render,
    signed difference map, auto-LOD map) and for every exported manual-LOD image,
    consumed by the web showcase, docs/RESULTS.md and the LaTeX report gallery.
    Every algorithm entry also carries the measured compression time
    (``compressSec`` from comparison.json), shared by its result and LOD images.

Cost model (all estimates are explicitly labelled ``estimated``)
---------------------------------------------------------------
Resolution is 640x480 (307,200 pixels).  The benchmark counters give average march
steps per pixel and hit rate.  Field evaluations per pixel are approximated as

    avgSteps + 4 * hitRate + hitRate * fallbackHitFrac

(the four extra evaluations are the tetrahedral 4-tap normal on hit pixels, plus
one near-hit fallback evaluation when a fallback hit occurred).  Estimated FLOPs
per frame multiply that by per-evaluator operation weights derived from the shader
evaluators (dense trilinear grid, sparse wavelet levels, expression graph, octree
traversal, residual/model evaluations, block caches, BC4 direct decode).  For
hierarchical evaluators the benchmark's measured traversal and active-model counts
per pixel are used directly.  These are relative operation-count estimates, not
hardware performance-counter measurements.

Finest-LOD ray-march timestamps are measured GPU timestamp values from
comparison.json.  Single-LOD images use that measured finest time.  Difference
maps reuse the same finest-LOD ray-march pass.  Auto-LOD map times scale the
measured 480x360 auto-LOD ray time to 640x480 by pixel count.  For multi-LOD
codecs, earlier LOD levels estimate their time by scaling the measured finest-LOD
time by the modelled LOD workload ratio (active depth cutoffs / residual counts /
wavelet levels); those values are marked estimated while the finest level remains
the measured value.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMP = ROOT / "assets" / "algorithms" / "comparison.json"
OUT = ROOT / "assets" / "algorithms" / "image_metrics.json"
LOD_VARIANTS = ROOT / "assets" / "algorithms" / "lod_variant_metrics.json"

WIDTH, HEIGHT = 640, 480
PIXELS = WIDTH * HEIGHT
AUTO_WIDTH, AUTO_HEIGHT = 480, 360
AUTO_PIXELS = AUTO_WIDTH * AUTO_HEIGHT

# Per-evaluator operation weights (estimated FLOPs per field evaluation or per
# traversal/model/residual step).  The weights reflect the shader implementations:
# dense/cached trilinear lookup, sparse wavelet level evaluation, analytical CSG
# expression evaluation, octree node traversal, residual/model evaluation, BC4
# palette decoding and direct hierarchical evaluators.
FLAT_FLOPS = {
    "none": 96,
    "uniform16": 96,
    "deflate16": 96,
    "narrowband": 136,
    "analytical": 260,
    "predictive": 112,
    "block_transform": 112,
    "lifting_wavelet": 112,
    "tensor_train": 112,
    "gpu_texture": 320,
}

# kind: "flat" = fixed FLOPs per field evaluation (multi-LOD cache codecs keep the
# same runtime field evaluation cost across levels); "wavelet" = base + per-level
# cost with cutoffs {3,4,5,6,7}; "hier"/"hybrid" = analytical/cache base per field
# eval plus measured traversal and active-model/residual counts scaled per LOD.
CONFIG = {
    "wavelet": ("wavelet", 64, 96),
    "recursive": ("hier", 260, 12, 28),
    "self_optimizing": ("hier", 140, 12, 44),
    "symbol": ("hier", 12, 12, 76),
    "hybrid": ("hybrid", 260, 12, 24),
    "adaptive": ("hier", 32, 12, 52),
    "neural_evolutionary": ("hier", 18, 12, 68),
    "neural_lod_mimic": ("hier", 18, 12, 68),
    "neural_lod_mimic_normal": ("hier", 18, 12, 68),
    "neural_lod_mimic_lipschitz": ("hier", 18, 12, 68),
    "neural_lod_mimic_lipschitz_interp": ("hier", 18, 12, 68),
    "neural_evolutionary_lod_mimic": ("hier", 18, 12, 68),
    "neural_evolutionary_mixed_lod_mimic": ("hier", 18, 12, 76),
    "neural_evolutionary_skeleton_lod_mimic": ("hier", 18, 12, 92),
    "xdf": ("xdf", 18, 12, 28),
}

LOD_CUTOFFS = {
    "wavelet": [3, 4, 5, 6, 7],
    "recursive": [0, 2, 3, 5, 6],
    "self_optimizing": [0, 2, 3, 5, 6],
    "symbol": [0, 3, 4, 5, 6],
    "hybrid": [0, 3, 4, 5, 6],
    "adaptive": [0, 2, 3, 4, 5],
    "neural_evolutionary": [0, 1, 2, 3, 4, 5],
    "neural_lod_mimic": [0, 1, 2, 4, 5, 6],
    "neural_lod_mimic_normal": [0, 1, 2, 4, 5, 6],
    "neural_lod_mimic_lipschitz": [0, 1, 2, 4, 5, 6],
    "neural_lod_mimic_lipschitz_interp": [0, 2, 3, 4, 5, 6],
    "neural_evolutionary_lod_mimic": [0, 1, 2, 3, 4, 5],
    "neural_evolutionary_mixed_lod_mimic": [0, 1, 2, 3, 4, 5],
    "neural_evolutionary_skeleton_lod_mimic": [0, 1, 2, 3, 4, 5],
    "xdf": [3, 4, 5, 6],
    "predictive": [0, 1],
    "block_transform": [0, 1, 2],
    "lifting_wavelet": [0, 1, 2],
    "tensor_train": [0, 1],
}
MAX_DEPTH = {
    "recursive": 6,
    "self_optimizing": 6,
    "symbol": 5,
    "hybrid": 6,
    "adaptive": 5,
    "neural_evolutionary": 5,
    "neural_lod_mimic": 6,
    "neural_lod_mimic_normal": 6,
    "neural_lod_mimic_lipschitz": 6,
    "neural_lod_mimic_lipschitz_interp": 6,
    "neural_evolutionary_lod_mimic": 5,
    "neural_evolutionary_mixed_lod_mimic": 5,
    "neural_evolutionary_skeleton_lod_mimic": 5,
    "xdf": 6,
}
# Active hybrid residuals per LOD as reported in docs/BENCHMARK.md and web metadata.
HYBRID_RESIDUALS = [0, 576, 3400, 15303, 60631]


def field_evals_per_pixel(alg: dict) -> float:
    hit = float(alg.get("hitRate", 0.0))
    fallback = float(alg.get("fallbackHitFrac", 0.0))
    return float(alg.get("avgSteps", 0.0)) + 4.0 * hit + hit * fallback


def per_pixel_flops(alg: dict, lod_index: int) -> float:
    name = alg["name"]
    fe = field_evals_per_pixel(alg)
    if name in FLAT_FLOPS:
        return fe * FLAT_FLOPS[name]
    kind, base, *rest = CONFIG[name]
    if kind == "wavelet":
        per_level = rest[0]
        return fe * (base + per_level * LOD_CUTOFFS[name][lod_index])
    if kind == "xdf":
        # Measured state-carrying traversal: field evaluations, node visits and active
        # coefficient terms per pixel from XDF instrumentation; scaled by the depth ratio
        # for coarser LODs (finest level uses the measured workload directly).
        traversed, term_cost = rest
        max_depth = MAX_DEPTH["xdf"]
        finest_cutoff = LOD_CUTOFFS["xdf"][-1]
        finest_fe = max(float(alg.get("fieldEvalsPerPixel", fe)), fe)
        finest_visits = float(alg.get("nodeVisitsPerPixel", 0.0))
        finest_terms = float(alg.get("activeTermsPerPixel", 0.0))
        cutoff = min(LOD_CUTOFFS["xdf"][lod_index], max_depth)
        ratio = max(cutoff, 1) / max(finest_cutoff, 1)
        if lod_index == len(LOD_CUTOFFS["xdf"]) - 1:
            return finest_fe * base + finest_visits * traversed + finest_terms * term_cost
        return fe * base + ratio * (finest_visits * traversed + finest_terms * term_cost)
    if kind == "hier":
        traversed, model_cost = rest
        max_depth = MAX_DEPTH[name]
        cutoff = min(LOD_CUTOFFS[name][lod_index], max_depth)
        ratio = cutoff / max_depth if max_depth else 0.0
        return fe * base + ratio * (
            float(alg.get("avgTraversalSteps", 0.0)) * traversed
            + float(alg.get("avgCorrectionEvals", 0.0)) * model_cost
        )
    if kind == "hybrid":
        traversed, residual_cost = rest
        max_depth = MAX_DEPTH["hybrid"]
        cutoff = min(LOD_CUTOFFS["hybrid"][lod_index], max_depth)
        depth_ratio = cutoff / max_depth if max_depth else 0.0
        residual_ratio = (
            HYBRID_RESIDUALS[lod_index] / HYBRID_RESIDUALS[-1]
            if HYBRID_RESIDUALS[-1]
            else 0.0
        )
        node_cost = float(alg.get("avgTraversalSteps", 0.0)) * traversed * depth_ratio
        res_cost = (
            float(alg.get("avgCorrectionEvals", 0.0)) * residual_cost * residual_ratio
        )
        return fe * base + node_cost + res_cost
    raise ValueError(f"unknown model kind {kind!r} for {name}")


def interpolate(values: list[float], x: float) -> float:
    if not values:
        return 0.0
    x = max(0.0, min(len(values) - 1.0, x))
    lo = int(x)
    hi = min(lo + 1, len(values) - 1)
    t = x - lo
    return values[lo] * (1.0 - t) + values[hi] * t


VARIANT_DATA = json.loads(LOD_VARIANTS.read_text()) if LOD_VARIANTS.exists() else {"algorithms": {}}


def build_algorithm(alg: dict) -> dict:
    name = alg["name"]
    lods = [int(p["lod"]) for p in alg.get("perLod", [])] or [0]
    flops_lods = [
        float(round(PIXELS * per_pixel_flops(alg, i))) for i in range(len(lods))
    ]
    finest_ms = float(alg["finestRayMs"])
    finest_flops = flops_lods[-1]

    per_lod_src = alg.get("perLod", [])
    lod_entries = []
    for i, lod in enumerate(lods):
        is_finest = i == len(lods) - 1
        measured = per_lod_src[i].get("renderMs") if i < len(per_lod_src) else None
        if measured is not None:
            render_ms = float(measured)
            estimated = bool(per_lod_src[i].get("renderEstimated", False))
        elif is_finest:
            render_ms = finest_ms
            estimated = False
        elif len(lods) == 1:
            render_ms = finest_ms
            estimated = False
        else:
            factor = flops_lods[i] / finest_flops if finest_flops else 1.0
            render_ms = finest_ms * factor
            estimated = True
        lod_entries.append(
            {
                "lod": lod,
                "renderMs": round(render_ms, 4),
                "renderEstimated": estimated,
                "compressSec": round(float(alg.get("compressSec", 0.0) or 0.0), 4),
                "flops": int(flops_lods[i]),
                "flopsEstimated": True,
            }
        )
    if lod_entries:
        finest_ms = float(lod_entries[-1]["renderMs"])

    auto_lod = float(alg.get("autoAvgLod", 0.0) or 0.0)
    auto_flops = float(round(interpolate(flops_lods, auto_lod)))
    auto_measured_640 = alg.get("autoRayMs640")
    auto_ms = float(auto_measured_640) if auto_measured_640 is not None else float(alg["autoRayMs"]) * (PIXELS / AUTO_PIXELS)
    compress_sec = round(float(alg.get("compressSec", 0.0) or 0.0), 4)
    auto = {
        "lod": round(auto_lod, 4),
        "renderMs": round(auto_ms, 4),
        "renderEstimated": auto_measured_640 is None,
        "measuredRayMs480": round(float(alg["autoRayMs"]), 4),
        "compressSec": compress_sec,
        "flops": int(auto_flops),
        "flopsEstimated": True,
    }
    finest = {
        "renderMs": round(finest_ms, 4),
        "renderEstimated": False,
        "compressSec": compress_sec,
        "flops": int(finest_flops),
        "flopsEstimated": True,
    }
    images = {
        "render": {**finest, "basis": "measured finest-LOD ray-march pass (640x480)"},
        "diff": {
            **finest,
            "basis": "same finest-LOD ray-march pass (debug mode 11, 640x480)",
        },
    }
    var_alg = VARIANT_DATA.get("algorithms", {}).get(name, {})
    if var_alg.get("lodmap"):
        lm = var_alg["lodmap"]
        images["lodmap"] = {
            "renderMs": round(float(lm["renderMs"]), 4),
            "renderEstimated": False,
            "compressSec": compress_sec,
            "flops": int(auto_flops),
            "flopsEstimated": True,
            "basis": "measured auto-LOD map ray-march pass (640x480, debug mode 5, target 1.0 px)",
        }
    elif len(lods) > 1:
        images["lodmap"] = {
            **auto,
            "basis": ("auto-LOD map measured ray-march pass (640x480)"
                      if auto_measured_640 is not None
                      else "auto-LOD map estimated at 640x480 from measured 480x360 pass"),
        }
    base_eval_cost = 0.0
    if alg.get("glass"):
        g = alg["glass"]
        fe = max(field_evals_per_pixel(alg), 1e-6)
        base_eval_cost = finest_flops / max(fe * PIXELS, 1.0)
        secondary_steps = (float(g.get("reflectionSteps", 0.0)) + float(g.get("transmissionSteps", 0.0))
                           + float(g.get("shadowSteps", 0.0)))
        secondary_hits = (float(g.get("reflectionRays", 0.0)) + float(g.get("transmissionRays", 0.0))
                          + float(g.get("materialShaded", 0.0)))
        extra_evals = secondary_steps + 4.0 * secondary_hits
        glass_flops = finest_flops + base_eval_cost * extra_evals
        images["glass"] = {
            "renderMs": round(float(g["renderMs"]), 4),
            "renderEstimated": False,
            "compressSec": compress_sec,
            "flops": int(round(glass_flops)),
            "flopsEstimated": True,
            "basis": "measured glass ray-march pass (640x480, 8 reflection/8 refraction steps, effort 2); FLOPs adds estimated secondary ray-step work",
        }
    # Per-LOD difference maps and glass 8+8 renders: non-finest passes are
    # measured in lod_variant_metrics.json; finest passes reuse the result image
    # metrics above so the viewer and result gallery agree.
    for i, entry in enumerate(lod_entries):
        lod = entry["lod"]
        var_lod = var_alg.get("lods", {}).get(str(lod), {})
        if "diff" in var_lod:
            dm = var_lod["diff"]
            entry["diff"] = {
                "renderMs": round(float(dm["renderMs"]), 4),
                "renderEstimated": False,
                "compressSec": compress_sec,
                "flops": int(flops_lods[i]),
                "flopsEstimated": True,
                "basis": "measured per-LOD reference difference ray-march pass (debug mode 11, 640x480)",
            }
        elif i == len(lods) - 1 and "diff" in images:
            d = images["diff"]
            entry["diff"] = {k: d[k] for k in ("renderMs", "renderEstimated", "compressSec", "flops", "flopsEstimated", "basis")}
        if "glass" in var_lod:
            gm = var_lod["glass"]
            extra = (float(gm.get("reflectionSteps", 0.0)) + float(gm.get("transmissionSteps", 0.0))
                     + float(gm.get("shadowSteps", 0.0))
                     + 4.0 * (float(gm.get("reflectionRays", 0.0)) + float(gm.get("transmissionRays", 0.0))
                              + float(gm.get("materialShaded", 0.0))))
            entry["glass"] = {
                "renderMs": round(float(gm["renderMs"]), 4),
                "renderEstimated": False,
                "compressSec": compress_sec,
                "flops": int(round(flops_lods[i] + base_eval_cost * extra)),
                "flopsEstimated": True,
                "basis": "measured per-LOD glass ray-march pass (640x480, 8 reflection/8 refraction steps, effort 2); FLOPs adds estimated secondary ray-step work",
            }
        elif i == len(lods) - 1 and "glass" in images:
            g = images["glass"]
            entry["glass"] = {k: g[k] for k in ("renderMs", "renderEstimated", "compressSec", "flops", "flopsEstimated", "basis")}
    return {
        "compressSec": compress_sec,
        "finest": finest,
        "auto": auto,
        "images": images,
        "lods": lod_entries,
    }


def main() -> None:
    data = json.loads(COMP.read_text())
    algorithms = {}
    for alg in data.get("algorithms", []):
        algorithms[alg["name"]] = build_algorithm(alg)
    out = {
        "model": {
            "resolution": [WIDTH, HEIGHT],
            "pixels": PIXELS,
            "autoResolution": [AUTO_WIDTH, AUTO_HEIGHT],
            "fieldEvalsPerPixel": "avgSteps + 4*hitRate + hitRate*fallbackHitFrac",
            "flatFlopsPerEval": FLAT_FLOPS,
            "hierarchy": {
                "wavelet": {"baseFlopsPerEval": 64, "flopsPerLevel": 96, "cutoffs": LOD_CUTOFFS["wavelet"]},
                "recursive": {"baseFlopsPerEval": 260, "traversalFlops": 12, "modelFlops": 28},
                "self_optimizing": {"baseFlopsPerEval": 140, "traversalFlops": 12, "modelFlops": 44},
                "symbol": {"baseFlopsPerEval": 12, "traversalFlops": 12, "modelFlops": 76},
                "hybrid": {"baseFlopsPerEval": 260, "traversalFlops": 12, "residualFlops": 24, "residualCounts": HYBRID_RESIDUALS},
                "adaptive": {"baseFlopsPerEval": 32, "traversalFlops": 12, "modelFlops": 52},
                "neural_evolutionary": {"baseFlopsPerEval": 18, "traversalFlops": 12, "modelFlops": 68},
                "neural_lod_mimic": {"baseFlopsPerEval": 18, "traversalFlops": 12, "modelFlops": 68, "cutoffs": LOD_CUTOFFS["neural_lod_mimic"]},
                "neural_lod_mimic_normal": {"baseFlopsPerEval": 18, "traversalFlops": 12, "modelFlops": 68, "cutoffs": LOD_CUTOFFS["neural_lod_mimic_normal"]},
                "neural_lod_mimic_lipschitz": {"baseFlopsPerEval": 18, "traversalFlops": 12, "modelFlops": 68, "cutoffs": LOD_CUTOFFS["neural_lod_mimic_lipschitz"]},
                "neural_lod_mimic_lipschitz_interp": {"baseFlopsPerEval": 18, "traversalFlops": 12, "modelFlops": 68, "cutoffs": LOD_CUTOFFS["neural_lod_mimic_lipschitz_interp"]},
                "neural_evolutionary_lod_mimic": {"baseFlopsPerEval": 18, "traversalFlops": 12, "modelFlops": 68, "cutoffs": LOD_CUTOFFS["neural_evolutionary_lod_mimic"]},
                "neural_evolutionary_mixed_lod_mimic": {"baseFlopsPerEval": 18, "traversalFlops": 12, "modelFlops": 76, "cutoffs": LOD_CUTOFFS["neural_evolutionary_mixed_lod_mimic"]},
                "neural_evolutionary_skeleton_lod_mimic": {"baseFlopsPerEval": 18, "traversalFlops": 12, "modelFlops": 92, "cutoffs": LOD_CUTOFFS["neural_evolutionary_skeleton_lod_mimic"]},
            },
            "notes": (
                "Estimated FLOPs/frame = 307,200 pixels x modelled operations per pixel "
                "(march/normal field evaluations plus measured traversal, active-model and "
                "residual counters weighted by per-evaluator shader op estimates). "
                "Finest-LOD ray-march times are measured GPU hardware timestamps; earlier "
                "manual-LOD times are estimated by scaling the finest time by modelled LOD "
                "workload, and auto-LOD map time scales the measured 480x360 auto-LOD time "
                "to 640x480 by pixel count. Estimates are relative operation counts, not "
                "hardware performance counters. Compression times are the measured per-asset "
                "wall-clock build times (compressSec) from comparison.json and apply to every "
                "result and LOD image of that algorithm. Finest glass render times are measured GPU "
                "timestamps for every algorithm with material=glass, 8 reflection steps and 8 "
                "refraction steps at effort 2; non-finest per-LOD glass and difference-map passes are "
                "measured in lod_variant_metrics.json on the same GPU-timestamp protocol. Glass FLOPs "
                "add an estimated secondary-ray workload to the primary per-frame estimate. Auto-LOD "
                "maps are available for all algorithms (single-LOD maps use the measured "
                "640x480 auto pass where available)."
            ),
        },
        "algorithms": algorithms,
    }
    OUT.write_text(json.dumps(out, indent=2, sort_keys=False) + "\n")
    print(f"wrote {OUT}: {len(algorithms)} algorithms, {sum(len(v['lods']) for v in algorithms.values())} LOD images")


if __name__ == "__main__":
    main()
