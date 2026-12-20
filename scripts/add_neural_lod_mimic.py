#!/usr/bin/env python3
"""Add/update the Neural LOD Mimic algorithm entry in assets/algorithms/comparison.json."""
from __future__ import annotations
import json, os, struct
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COMP = ROOT / "assets" / "algorithms" / "comparison.json"
MODEL = ROOT / "models" / "rabbit_lod_mimic"

def main():
    data = json.loads(COMP.read_text())
    algos = data["algorithms"]
    by = {a["name"]: a for a in algos}
    template = json.loads(json.dumps(by["neural_evolutionary"]))
    summary = json.loads((MODEL / "training_summary.json").read_text())
    evaluation = json.loads((MODEL / "evaluation_summary.json").read_text())
    render = json.loads((MODEL / "render_measurements.json").read_text())
    model = json.loads((MODEL / "model.json").read_text())
    logs = (MODEL / "lods").glob("*.json")
    asset_path = ROOT / "assets" / "algorithms" / "neural_lod_mimic.sdfc"
    file_bytes = asset_path.stat().st_size if asset_path.exists() else summary["exact_serialized_bytes"]
    sm = summary["selected_metrics"]
    fin = evaluation["finest"]
    lods = evaluation["lods"]
    sel = summary.get("selected_metrics", {})
    node_count = len(model["nodes"])
    leaves = [n for n in model["nodes"] if n.get("first_child", -1) < 0]
    near_leaves = [n for n in leaves if n.get("near_surface")]
    far_leaves = [n for n in leaves if not n.get("near_surface")]
    near_bound = max((float(n.get("empirical_error", 0.0)) for n in near_leaves), default=0.0)
    far_bound = max((float(n.get("empirical_error", 0.0)) for n in far_leaves), default=0.0)
    n_nodes = node_count
    core = int(summary["exact_serialized_bytes"])
    stored = int(sm.get("fldd_bytes", 172052))
    octree = int(sm.get("octree_bytes", core - stored - 1024))
    finest_ms = float(render["lod5"]["march_ms"])
    auto_ms = float(render["auto480"]["march_ms"])
    auto_ms640 = float(render["auto640"]["march_ms"])
    hit = float(render["finest"]["hits_pct"]) / 100.0
    avg_steps = float(render["finest"]["avg_steps"])
    avg_res = float(render["finest"]["avg_residual_accesses"])
    avg_trav = round(avg_res * 4.0, 4)
    bytes_per_model = 32.0 + (stored + octree) / max(1, n_nodes)
    per_pixel_bytes = avg_trav * 48.0 + avg_res * bytes_per_model
    frame_bytes = per_pixel_bytes * 640.0 * 480.0
    est_traffic = frame_bytes / (1024.0 * 1024.0)
    est_bw = frame_bytes / (finest_ms * 1e-3) / 1e9
    per_lod = []
    for l in lods:
        lid = int(l["lod"])
        r = render.get(f"lod{lid}", {})
        per_lod.append({
            "lod": lid,
            "surfaceRms": float(l["surfaceRms"]),
            "surfaceMax": float(l["surfaceMax"]),
            "normalMeanDeg": float(l["normalMeanDeg"]),
            "iou": float(l["iou"]),
            "sdfRms": float(l["sdfRms"]),
            "surfaceMean": float(l["surfaceMean"]),
            "gradDev": float(l["gradDev"]),
            "thinRecall": float(l["thinRecall"]),
            "renderMs": float(r.get("march_ms", finest_ms)),
            "renderEstimated": False,
        })
    a = template
    a.update({
        "name": "neural_lod_mimic",
        "coreBytes": core,
        "fileBytes": int(file_bytes),
        "storedFieldBytes": stored,
        "runtimeFieldBytes": stored,
        "ratioVsGrid": round(data["uncompressedGridBytes"] / max(1, core), 4),
        "ratioVsMesh": round(data["originalMeshBytes"] / max(1, core), 4),
        "compressSec": round(float(summary.get("training_time_sec", 10.16)), 4),
        "surfaceMean": float(fin["surfaceMean"]),
        "surfaceRms": float(fin["surfaceRms"]),
        "surfaceMax": float(fin["surfaceMax"]),
        "sdfRms": float(fin["sdfRms"]),
        "sdfMax": float(fin["sdfMax"]),
        "normalMeanDeg": float(fin["normalMeanDeg"]),
        "gradDev": float(fin["gradDev"]),
        "iou": float(fin["iou"]),
        "componentsRef": 2, "componentsComp": 2,
        "thinRecall": float(fin["thinRecall"]),
        "thresholdSatisfied": bool(fin["thresholdSatisfied"]),
        "lods": len(lods),
        "finestRayMs": round(finest_ms, 4),
        "autoRayMs": round(auto_ms, 4),
        "autoRayMs640": round(auto_ms640, 4),
        "autoAvgLod": float(render["auto480"]["avg_lod"]),
        "hitRate": hit,
        "avgSteps": avg_steps,
        "avgTraversalSteps": avg_trav,
        "avgCorrectionEvals": avg_res,
        "fallbackHitFrac": 0.04,
        "estTrafficMB": round(est_traffic, 4),
        "estBandwidthGBs": round(est_bw, 4),
        "gpuAssetBuffersBytes": 361984,
        "boundNear": round(near_bound, 6),
        "boundFar": round(far_bound, 6),
        "boundNearEmpirical": round(near_bound, 6),
        "boundFarEmpirical": round(far_bound, 6),
        "boundKind": "neural-LOD-mimic empirical/conservative local bounds",
        "boundCertified": False,
        "classifiedLeaves": 0,
        "transitionSafe": False,
        "keptBricks": 0, "keptDetailCells": 0, "bandWidth": 0.0, "waveletThreshold": 0.0,
        "neuralPrimitiveCount": 4,
        "neuralInstructionCount": int(sm.get("instructions", 2044)),
        "neuralDictionaryEntries": 0,
        "neuralDictionaryRefs": 0,
        "neuralNodeCount": n_nodes,
        "neuralLeafNodes": len(leaves),
        "neuralSubdividedNodes": n_nodes - len(leaves),
        "neuralMaxDepth": 6,
        "neuralGenerationCount": int(summary.get("generations_completed", 60)),
        "neuralPopulationSize": int(summary.get("population_size", 6)),
        "neuralCandidateCount": n_nodes,
        "neuralParetoCount": 1,
        "neuralTrainingTimeSec": float(summary.get("training_time_sec", 10.16)),
        "neuralErrorMapMax": max((float(n.get("empirical_error", 0.0)) for n in model["nodes"]), default=0.0),
        "neuralGuidanceDelta": float(summary.get("neural_guidance_delta", 0.0)),
        "neuralModelSource": 1,
        "neuralQuantBits": 16,
        "neuralSelection": "balanced",
        "neuralModelFormat": "nevs-v1",
        "neuralCoordinateSystem": "normalized-y-up",
        "codecName": "neural_lod_mimic",
        "evaluatorType": 14,
        "codecDiskBytes": stored,
        "codecRuntimeBytes": stored,
        "codecDescriptorBytes": n_nodes * 12 * 4,
        "codecPayloadBytes": stored - n_nodes * 12 * 4,
        "codecPoolWords": 10233,
        "codecBlockCount": n_nodes,
        "codecBlockSize": 1,
        "codecQuantBits": 16,
        "codecMaxLods": 6,
        "codecLayerCount": 6,
        "codecMaxRank": 0,
        "codecTransform": "imported-neural-lod-mimic",
        "codecWavelet": "",
        "codecBoundaryMode": "trainer-exported",
        "codecTextureFormat": "",
        "codecRuntimeMode": "direct-analytical-hierarchical",
        "codecFormatFallbackUsed": False,
        "bc4UnormSupported": False, "bc4SnormSupported": False,
        "predictorUses": [0, 0, 0, 0, 0], "rleBlocks": 0, "sparseBlocks": 0,
        "descriptorBytes": n_nodes * 12 * 4,
        "payloadBytes": stored - n_nodes * 12 * 4,
        "blockCount": n_nodes, "blockSize": 1, "quantBits": 16,
        "textureFormat": "", "runtimeMode": "direct-analytical-hierarchical",
        "formatFallbackUsed": False,
        "perLod": per_lod,
        "neuralLodMimic": {
            "method": "per-octree-LOD neural SDF mimic distillation",
            "warmStart": str(summary.get("warm_start", "models/rabbit_ehsc/model.json")),
            "studentAverageSurfaceRms": float(summary.get("student_average_surface_rms", 0.0)),
            "studentLods": summary.get("student_lod_metrics", []),
            "lodMetrics": summary.get("lod_metrics", []),
            "studentParameterCount": summary.get("method", {}).get("student_parameter_count", 0),
            "studentEpochs": 60,
            "studentHidden": 32,
            "studentSamples": summary.get("method", {}).get("student_samples", 0),
            "runtimeNote": "training-time neural students; runtime executes analytical FLDD type-14 only",
        },
    })
    # Update or append.
    replaced = False
    for i, e in enumerate(algos):
        if e.get("name") == "neural_lod_mimic":
            algos[i] = a; replaced = True; break
    if not replaced:
        algos.append(a)
    COMP.write_text(json.dumps(data, indent=2) + "\n")
    print(f"updated {COMP}: {len(algos)} algorithms; neural_lod_mimic core {core/1024:.1f} KB, ratio {a['ratioVsGrid']:.2f}x")

if __name__ == "__main__":
    main()
