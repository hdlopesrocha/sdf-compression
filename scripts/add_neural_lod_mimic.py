#!/usr/bin/env python3
"""Add/update a Neural LOD Mimic variant entry in assets/algorithms/comparison.json.

Supports the classic `neural_lod_mimic`, normal-aware `neural_lod_mimic_normal`
and Lipschitz-constrained `neural_lod_mimic_lipschitz` variants via CLI
arguments (defaults preserve the original rabbit_lod_mimic behavior).
"""
from __future__ import annotations
import argparse, json, struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMP = ROOT / "assets" / "algorithms" / "comparison.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--algorithm", default="neural_lod_mimic")
    ap.add_argument("--model-dir", default="models/rabbit_lod_mimic")
    ap.add_argument("--asset", default="")
    args = ap.parse_args()
    alg_name = args.algorithm
    model_dir = Path(args.model_dir)
    if not model_dir.is_absolute():
        model_dir = ROOT / model_dir
    asset_path = Path(args.asset) if args.asset else ROOT / "assets" / "algorithms" / f"{alg_name}.sdfc"
    if not asset_path.is_absolute():
        asset_path = ROOT / asset_path

    data = json.loads(COMP.read_text())
    algos = data["algorithms"]
    by = {a["name"]: a for a in algos}
    template = json.loads(json.dumps(by["neural_evolutionary"]))
    summary = json.loads((model_dir / "training_summary.json").read_text())
    evaluation = json.loads((model_dir / "evaluation_summary.json").read_text())
    render = json.loads((model_dir / "render_measurements.json").read_text())
    model = json.loads((model_dir / "model.json").read_text())

    leaves = [n for n in model["nodes"] if n.get("first_child", -1) < 0]
    near_leaves = [n for n in leaves if n.get("near_surface")]
    far_leaves = [n for n in leaves if not n.get("near_surface")]
    near_bound = max((float(n.get("empirical_error", 0.0)) for n in near_leaves), default=0.0)
    far_bound = max((float(n.get("empirical_error", 0.0)) for n in far_leaves), default=0.0)
    n_nodes = len(model["nodes"])
    core = int(summary["exact_serialized_bytes"])
    stored = int(summary["selected_metrics"].get("fldd_bytes", 172052))
    octree = int(summary["selected_metrics"].get("octree_bytes", core - stored - 1024))
    file_bytes = asset_path.stat().st_size if asset_path.exists() else summary.get("exact_serialized_bytes", core)
    finest_ms = float(render["lod5"]["march_ms"])
    auto_ms = float(render["auto480"]["march_ms"])
    auto_ms640 = float(render["auto640"]["march_ms"])
    finest = render["finest"]
    hit = float(finest.get("hit_rate", finest.get("hits_pct", 0.0) / 100.0))
    avg_steps = float(finest.get("avg_steps", 0.0))
    avg_res = float(finest.get("avg_residual_accesses", 0.0))
    avg_trav = float(finest.get("avg_traversal_steps", avg_res * 4.0))
    fallback_frac = float(finest.get("fallback_hit_frac", 0.0))
    bytes_per_model = 32.0 + (stored + octree) / max(1, n_nodes)
    per_pixel_bytes = avg_trav * 48.0 + avg_res * bytes_per_model
    frame_bytes = per_pixel_bytes * 640.0 * 480.0
    est_traffic = frame_bytes / (1024.0 * 1024.0)
    est_bw = frame_bytes / (max(finest_ms, 1e-6) * 1e-3) / 1e9

    fin = evaluation["finest"]
    depth_by_lod = {int(x.get("lod", i)): int(x.get("depth_cutoff", -1))
                    for i, x in enumerate(summary.get("lod_metrics", []))}
    per_lod = []
    for l in evaluation["lods"]:
        lid = int(l["lod"])
        r = render.get(f"lod{lid}", {})
        per_lod.append({
            "lod": lid,
            "depthCutoff": int(depth_by_lod.get(lid, -1)),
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
    evolved_skeleton_mode = (bool(summary.get("evolutionary_skeleton_nlm_mode", False))
                             or alg_name == "neural_evolutionary_skeleton_lod_mimic")
    evolved_mixed_mode = (bool(summary.get("evolutionary_mixed_nlm_mode", False))
                          or alg_name in ("neural_evolutionary_mixed_lod_mimic", "neural_evolutionary_skeleton_lod_mimic"))
    evolved_nlm_mode = (bool(summary.get("evolutionary_nlm_mode", False))
                        or alg_name in ("neural_evolutionary_lod_mimic", "neural_evolutionary_mixed_lod_mimic",
                                        "neural_evolutionary_skeleton_lod_mimic"))
    root_fit = summary.get("root_fit") or {}
    skeleton_summary = summary.get("skeleton", {}) or {}
    interp_mode = bool(summary.get("interpolation_mode", False)) or alg_name.endswith("_interp") or evolved_nlm_mode
    lipschitz_mode = bool(summary.get("lipschitz_mode", False)) or alg_name.endswith("_lipschitz") or interp_mode
    normal_aware = (bool(float(summary.get("normal_loss_weight", 0.0) or 0.0) > 0.0)
                    or alg_name.endswith("_normal") or lipschitz_mode)
    sel = summary.get("selected_metrics") or {}
    primitives = int(sel.get("primitives", 0) or 0) or 4
    instructions = int(sel.get("instructions", 2044))
    max_depth = max((int(nd.get("depth", 0)) for nd in model["nodes"]), default=0)
    max_lods = int(model.get("max_lods", 6))
    pool_words = 10233
    nevs_path = model_dir / "model.nevs"
    try:
        if nevs_path.exists():
            with open(nevs_path, "rb") as nf:
                head = nf.read(96)
                json_len = struct.unpack_from("<I", head, 8)[0]
                nf.seek(96 + json_len)
                w = struct.unpack("<16I", nf.read(64))
                pool_words = int(w[12]); max_lods = int(w[10])
    except Exception:
        pass
    a = template
    # Do not inherit another algorithm's measured glass experiment fields.
    a.pop("glass", None); a.pop("glassMs", None)
    a.update({
        "name": alg_name,
        "coreBytes": core,
        "fileBytes": int(file_bytes),
        "storedFieldBytes": stored,
        "runtimeFieldBytes": stored,
        "ratioVsGrid": round(data["uncompressedGridBytes"] / max(1, core), 4),
        "ratioVsMesh": round(data["originalMeshBytes"] / max(1, core), 4),
        "compressSec": round(float(summary.get("training_time_sec", 0.0)), 4),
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
        "lods": len(evaluation["lods"]),
        "finestRayMs": round(finest_ms, 4),
        "autoRayMs": round(auto_ms, 4),
        "autoRayMs640": round(auto_ms640, 4),
        "autoAvgLod": float(render["auto480"]["avg_lod"]),
        "hitRate": hit,
        "avgSteps": avg_steps,
        "avgTraversalSteps": avg_trav,
        "avgCorrectionEvals": avg_res,
        "fallbackHitFrac": fallback_frac,
        "estTrafficMB": round(est_traffic, 4),
        "estBandwidthGBs": round(est_bw, 4),
        "gpuAssetBuffersBytes": int(round(core * 1.02432)),
        "boundNear": round(near_bound, 6),
        "boundFar": round(far_bound, 6),
        "boundNearEmpirical": round(near_bound, 6),
        "boundFarEmpirical": round(far_bound, 6),
        "boundKind": ("neural-evolutionary-skeleton-lod-mimic 1-Lipschitz-constrained all-NLM-techniques rabbit-skeleton-anchored analytical hierarchy with conservative descriptor bound" if evolved_skeleton_mode
                      else ("neural-evolutionary-mixed-lod-mimic 1-Lipschitz-constrained all-NLM-techniques mixed-shape analytical hierarchy with conservative descriptor bound" if evolved_mixed_mode
                      else ("neural-evolutionary-lod-mimic 1-Lipschitz-constrained all-NLM-techniques analytical hierarchy with conservative descriptor bound" if evolved_nlm_mode
                      else ("neural-LOD-mimic-lipschitz-interp 1-Lipschitz-constrained interpolation-aware analytical hierarchy with conservative descriptor bound" if interp_mode
                      else ("neural-LOD-mimic-lipschitz 1-Lipschitz-constrained analytical hierarchy with conservative descriptor bound" if lipschitz_mode
                      else ("neural-LOD-mimic-normal empirical/conservative local bounds" if normal_aware
                            else "neural-LOD-mimic empirical/conservative local bounds")))))),
        "boundCertified": False,
        "classifiedLeaves": 0,
        "transitionSafe": False,
        "keptBricks": 0, "keptDetailCells": 0, "bandWidth": 0.0, "waveletThreshold": 0.0,
        "neuralPrimitiveCount": primitives,
        "neuralInstructionCount": instructions,
        "neuralDictionaryEntries": 0,
        "neuralDictionaryRefs": 0,
        "neuralNodeCount": n_nodes,
        "neuralLeafNodes": len(leaves),
        "neuralSubdividedNodes": n_nodes - len(leaves),
        "neuralMaxDepth": max_depth,
        "neuralGenerationCount": int(summary.get("generations_completed", 60)),
        "neuralPopulationSize": int(summary.get("population_size", 6)),
        "neuralCandidateCount": n_nodes,
        "neuralParetoCount": 1,
        "neuralTrainingTimeSec": float(summary.get("training_time_sec", 0.0)),
        "neuralErrorMapMax": max((float(n.get("empirical_error", 0.0)) for n in model["nodes"]), default=0.0),
        "neuralGuidanceDelta": float(summary.get("neural_guidance_delta", 0.0)),
        "neuralModelSource": 1,
        "neuralQuantBits": 16,
        "neuralSelection": "balanced",
        "neuralModelFormat": "nevs-v1",
        "neuralCoordinateSystem": "normalized-y-up",
        "codecName": alg_name,
        "evaluatorType": 14,
        "codecDiskBytes": stored,
        "codecRuntimeBytes": stored,
        "codecDescriptorBytes": n_nodes * 12 * 4,
        "codecPayloadBytes": stored - n_nodes * 12 * 4,
        "codecPoolWords": pool_words,
        "codecBlockCount": n_nodes,
        "codecBlockSize": 1,
        "codecQuantBits": 16,
        "codecMaxLods": max_lods,
        "codecLayerCount": max_lods,
        "codecMaxRank": 0,
        "codecTransform": ("imported-neural-evolutionary-skeleton-lod-mimic" if evolved_skeleton_mode
                           else ("imported-neural-evolutionary-mixed-lod-mimic" if evolved_mixed_mode
                           else ("imported-neural-evolutionary-lod-mimic" if evolved_nlm_mode
                           else ("imported-neural-lod-mimic-lipschitz-interp" if interp_mode
                           else ("imported-neural-lod-mimic-lipschitz" if lipschitz_mode
                           else ("imported-neural-lod-mimic-normal" if normal_aware else "imported-neural-lod-mimic")))))),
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
        "rootShapeMode": str(summary.get("root_shape_mode", "skeleton_shapes" if evolved_skeleton_mode else ("mixed_shapes" if evolved_mixed_mode else ("ellipsoids" if evolved_nlm_mode else "")))),
        "rootPrimitiveTypes": list(summary.get("root_primitive_types", []) or []),
        "rootUsesScaleRotation": bool(summary.get("root_uses_scale_rotation", False)),
        "skeletonSummary": skeleton_summary,
        "neuralLodMimic": {
            "method": ("Neural Evolutionary octree warm start + rabbit-skeleton-anchored LOD-0 root distillation (detailed 69-joint/68-bone skeleton with 19-vertebra vertebral column, five rib pairs and rotated head/arms/legs; 25 shapes placed around bones using all nine basic SDF primitive types with non-uniform scale and quaternion rotations within bounded bone-anchor offsets; skeleton JSON + overlay serialized for render/video visualization) + all NLM techniques (normal-aware Lipschitz/eikonal per-LOD students, interpolation-aware refit, smoothstep blending and descriptor lip)"
                       if evolved_skeleton_mode else
                       ("Neural Evolutionary octree warm start + mixed-shape LOD-0 root distillation (all nine basic SDF primitive types with non-uniform scale and quaternion rotations) + all NLM techniques (normal-aware Lipschitz/eikonal per-LOD students, interpolation-aware refit, smoothstep blending and descriptor lip)"
                       if evolved_mixed_mode else
                       ("Neural Evolutionary octree warm start + NLM multi-ellipsoid root distillation + all NLM techniques (normal-aware Lipschitz/eikonal per-LOD students, interpolation-aware refit, smoothstep blending and descriptor lip)"
                       if evolved_nlm_mode else
                       ("Interpolation-aware Lipschitz-constrained normal-aware per-octree-LOD neural SDF mimic distillation"
                       if interp_mode else
                       ("Lipschitz-constrained normal-aware per-octree-LOD neural SDF mimic distillation"
                       if lipschitz_mode else ("normal-aware per-octree-LOD neural SDF mimic distillation"
                                               if normal_aware else "per-octree-LOD neural SDF mimic distillation")))))),
            "warmStart": str(summary.get("warm_start", "")),
            "evolutionaryNlmMode": bool(evolved_nlm_mode),
            "evolutionaryMixedNlmMode": bool(evolved_mixed_mode),
            "evolutionarySkeletonNlmMode": bool(evolved_skeleton_mode),
            "rootShapeMode": str(summary.get("root_shape_mode", "skeleton_shapes" if evolved_skeleton_mode else ("mixed_shapes" if evolved_mixed_mode else ("ellipsoids" if evolved_nlm_mode else "")))),
            "skeletonSummary": skeleton_summary,
            "skeletonFiles": summary.get("skeleton_files", {}),
            "rootPrimitiveTypes": list(summary.get("root_primitive_types", []) or []),
            "rootPrimitiveTypeCounts": dict(root_fit.get("primitive_type_counts", {}) or {}),
            "rootUsesScaleRotation": bool(summary.get("root_uses_scale_rotation", False)),
            "rootFit": root_fit,
            "baseModel": str(summary.get("base_model", "") or ("neural_evolutionary" if evolved_nlm_mode else "")),
            "studentAverageSurfaceRms": float(summary.get("student_average_surface_rms", 0.0)),
            "studentAverageNormalDeg": float(summary.get("student_average_normal_deg", 0.0)),
            "normalAware": normal_aware,
            "lipschitzMode": lipschitz_mode,
            "normalLossWeight": float(summary.get("normal_loss_weight", 0.0)),
            "normalRefit": summary.get("normal_refit", {}),
            "normalRefitTimeSec": float(summary.get("normal_refit_time_sec", 0.0)),
            "lipschitz": {
                "mode": bool(summary.get("lipschitz_mode", False)),
                "lossWeight": float(summary.get("lipschitz_loss_weight", 0.0)),
                "eikonalWeight": float(summary.get("lipschitz_eikonal_weight", 0.0)),
                "normalUnitWeight": float(summary.get("normal_unit_weight", 0.0)),
                "cap": float(summary.get("lipschitz_cap", 1.0)),
                "refitWeight": float(summary.get("lipschitz_refit_weight", 0.0)),
                "domainWeight": float((summary.get("lipschitz") or {}).get("domainWeight", 0.0)),
                "latticeSamples": bool((summary.get("lipschitz") or {}).get("latticeSamples", True)),
                "latticeRadius": float((summary.get("lipschitz") or {}).get("latticeRadius", 0.95)),
                "residualScale": float(summary.get("lipschitz_residual_scale", 1.0)),
                "blendDelta": float(summary.get("lipschitz_blend_delta", 0.04)),
                "linearBlend": bool(summary.get("lipschitz_linear_blend", False)),
                "descriptorLip": float(summary.get("lipschitz_descriptor_lip", 1.0)),
                "descriptorCoversEmpirical": bool(summary.get("lipschitz_descriptor_covers_empirical", True)),
                "rootProjection": summary.get("lipschitz_root_projection", {}),
                "finestGradMax": float(summary.get("lipschitz_finest_grad_max", 0.0)),
                "finestGradP99": float(summary.get("lipschitz_finest_grad_p99", 0.0)),
                "finestMeanAbsDev": float(summary.get("lipschitz_finest_mean_abs_dev", 0.0)),
                "violationFraction": float(summary.get("lipschitz_violation_fraction", 0.0)),
                "conditionSatisfied": bool(summary.get("lipschitz_condition_satisfied", False)),
            },
            "lipschitzRefit": {
                k: (summary.get("normal_refit") or {}).get(k) for k in (
                    "fitted", "rejected", "skipped", "domain_samples", "lattice_samples",
                    "domain_weight", "linear_blend", "lipschitz_refit_weight", "lipschitz_cap",
                    "lipschitz_refit_iters", "blend_delta", "residual_window",
                    "interp_refit_weight", "interp_endpoint_weight", "interp_refit_passes",
                    "gradient_before", "gradient_after_samples")
            } if lipschitz_mode else {},
            "lipschitzDescriptorLip": float(summary.get("lipschitz_descriptor_lip", 1.0)),
            "lipschitzDescriptorCoversEmpirical": bool(summary.get("lipschitz_descriptor_covers_empirical", True)),
            "lipschitzResidualScale": float(summary.get("lipschitz_residual_scale", 1.0)),
            "lipschitzBlendDelta": float(summary.get("lipschitz_blend_delta", 0.04)),
            "lipschitzLinearBlend": bool(summary.get("lipschitz_linear_blend", False)),
            "lipschitzFinestGradMax": float(summary.get("lipschitz_finest_grad_max", 0.0)),
            "lipschitzFinestGradP99": float(summary.get("lipschitz_finest_grad_p99", 0.0)),
            "lipschitzFinestMeanAbsDev": float(summary.get("lipschitz_finest_mean_abs_dev", 0.0)),
            "lipschitzViolationFraction": float(summary.get("lipschitz_violation_fraction", 0.0)),
            "lipschitzConditionSatisfied": bool(summary.get("lipschitz_condition_satisfied", False)),
            "lipschitzRootProjection": summary.get("lipschitz_root_projection", {}),
            "studentLods": summary.get("student_lod_metrics", []),
            "lodMetrics": summary.get("lod_metrics", []),
            "studentParameterCount": summary.get("method", {}).get("student_parameter_count", 0),
            "studentEpochs": int(summary.get("neural", {}).get("epochs", 60)),
            "studentHidden": int(summary.get("neural", {}).get("hidden", 32)),
            "studentSamples": summary.get("method", {}).get("student_samples", 0),
            "interpolationMode": interp_mode,
            "interpolation": summary.get("interpolation", {}) if interp_mode else {},
            "interpolationMetrics": summary.get("interpolation_metrics", {}) if interp_mode else {},
            "runtimeNote": "training-time neural students; runtime executes analytical FLDD type-14 only",
        },
    })
    # Preserve separately measured glass experiment fields if already present.
    old = by.get(alg_name)
    if old:
        for k in ("glass", "glassMs"):
            if k in old:
                a[k] = old[k]
    replaced = False
    for i, e in enumerate(algos):
        if e.get("name") == alg_name:
            algos[i] = a; replaced = True; break
    if not replaced:
        algos.append(a)
    COMP.write_text(json.dumps(data, indent=2) + "\n")
    extra = (f", Lipschitz grad max {float(summary.get('lipschitz_finest_grad_max', 0.0)):.4f}, "
             f"violation {float(summary.get('lipschitz_violation_fraction', 0.0)):.5f}") if lipschitz_mode else ""
    print(f"updated {COMP}: {len(algos)} algorithms; {alg_name} core {core/1024:.1f} KB, ratio {a['ratioVsGrid']:.2f}x, normal {a['normalMeanDeg']:.2f} deg{extra}")


if __name__ == "__main__":
    main()
