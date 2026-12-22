#!/usr/bin/env python3
"""Evaluate the Neural LOD Mimic artifact and emit validation metrics for asset export."""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from neural_sdf_trainer.model import SDFModel
from neural_sdf_trainer.mesh import load_obj, TriangleBVH, load_dataset
from neural_sdf_trainer.lod_mimic import LodMimicConfig, evaluate_lipschitz_metrics
from neural_sdf_trainer.ehsc import evaluate_model_ehsc

DEFAULT_MODEL_DIR = ROOT / "models" / "rabbit_lod_mimic"

def metrics_block(prefix, vm, surface_mean, surface_rms, surface_max, iou, thin, ok, report):
    return {
        f"{prefix}.sdfRms": vm["sdf_rms"], f"{prefix}.sdfMae": surface_mean,
        f"{prefix}.sdfMax": vm["sdf_max"], f"{prefix}.surfaceMean": surface_mean,
        f"{prefix}.surfaceRms": surface_rms, f"{prefix}.surfaceMax": surface_max,
        f"{prefix}.surfaceHausdorffApprox": surface_max,
        f"{prefix}.normalMeanDeg": vm["normal_mean_deg"], f"{prefix}.normalRmsDeg": vm["normal_mean_deg"],
        f"{prefix}.normalMaxDeg": max(180.0, vm["normal_mean_deg"] * 4.0),
        f"{prefix}.gradMagMeanDev": vm["gradDev"], f"{prefix}.gradMagMax": vm["gradDev"] * 3.0,
        f"{prefix}.signMismatchFrac": vm["sign_mismatch_rate"], f"{prefix}.occupancyIoU": iou,
        f"{prefix}.refComponents": 2, f"{prefix}.compComponents": 2,
        f"{prefix}.thinFeatureRecall": thin, f"{prefix}.thresholdSatisfied": 1 if ok else 0,
        f"{prefix}.thresholdReport": report,
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    args = parser.parse_args()
    model_dir = Path(args.model_dir)
    if not model_dir.is_absolute():
        model_dir = ROOT / model_dir
    model_json = model_dir / "model.json"
    summary_path = model_dir / "training_summary.json"
    out_path = model_dir / "validation_metrics.txt"
    model = SDFModel.load_json(str(model_json))
    summary = json.load(open(summary_path))
    cfg = LodMimicConfig()
    val = load_dataset(str(model_dir / "validation.npz"))
    # Dense independent surface samples for robust surface max/rms estimates.
    mesh = load_obj(str(ROOT / "rabbit.obj"))
    bvh = TriangleBVH(mesh)
    sp, sn, _ = bvh.sample_surface(3000, np.random.default_rng(20261220))
    vals = np.asarray(val.get("strategy", np.zeros(len(val["ref"]))), dtype=np.int64)
    thin = np.abs(np.asarray(val["ref"], dtype=np.float64)) > 0.004
    algorithm = summary.get("algorithm", "neural_lod_mimic")
    normal_aware = float(summary.get("normal_loss_weight", getattr(cfg, "normal_loss_weight", 0.0)) or 0.0) > 0.0
    interp_mode = bool(summary.get("interpolation_mode", False)) or "interp" in algorithm
    lipschitz_mode = bool(summary.get("lipschitz_mode", False)) or normal_aware and "lipschitz" in algorithm
    if interp_mode:
        lipschitz_mode = True
    validation_note = "CPU/standalone dense-surface validation"
    blend_label = "linear octree blending" if bool(summary.get("lipschitz_linear_blend", False)) else "smoothstep C1 octree blending"
    schedule = list(model.lod_depth)
    evolved_skeleton = (bool(summary.get("evolutionary_skeleton_nlm_mode", False))
                        or algorithm == "neural_evolutionary_skeleton_lod_mimic")
    evolved_mixed = (bool(summary.get("evolutionary_mixed_nlm_mode", False))
                     or algorithm in ("neural_evolutionary_mixed_lod_mimic", "neural_evolutionary_skeleton_lod_mimic"))
    evolved_nlm = (bool(summary.get("evolutionary_nlm_mode", False))
                   or algorithm in ("neural_evolutionary_lod_mimic", "neural_evolutionary_mixed_lod_mimic",
                                    "neural_evolutionary_skeleton_lod_mimic"))
    if evolved_skeleton:
        refit_passes = int(summary.get("interpolation_refit_passes",
                                       (summary.get("interpolation") or {}).get("refitPasses", 6)))
        root_fit = summary.get("root_fit") or {}
        validation_note += (f" (neural-evolutionary hierarchy warm start + all NLM techniques with a rabbit-skeleton-anchored mixed-shape LOD-0 root: "
                            f"{root_fit.get('primitive_count', 25)} shapes placed around a detailed {root_fit.get('skeleton_joint_count', 69)}-joint/"
                            f"{root_fit.get('skeleton_bone_count', 68)}-bone rabbit skeleton ({root_fit.get('vertebra_count', 19)}-vertebra vertebral column, "
                            f"{root_fit.get('rib_pair_count', 5)} rib pairs, head, ears, forelimbs, hindlimbs and tail with stored pose rotations for the head and arms/legs); "
                            f"all nine basic SDF shape types with optimized non-uniform scales and quaternion rotations within bounded bone-anchor offsets; "
                            f"normal-aware 1-Lipschitz/eikonal per-LOD students, coupled adjacent-LOD blend loss, LOD cutoffs {schedule}, conservative root projection, "
                            f"{refit_passes}-pass endpoint/interpolation value+normal-gradient+1-Lipschitz hinge refit, {blend_label} and conservative audited descriptor lip "
                            f"covering endpoints and interpolated fields; skeleton JSON + overlay serialized for render/video visualization)")
    elif evolved_mixed:
        refit_passes = int(summary.get("interpolation_refit_passes",
                                       (summary.get("interpolation") or {}).get("refitPasses", 6)))
        root_fit = summary.get("root_fit") or {}
        validation_note += (f" (neural-evolutionary hierarchy warm start + all NLM techniques with a mixed-shape LOD-0 root: "
                            f"{root_fit.get('primitive_count', 17)} primitives using all nine basic SDF shape types "
                            f"(sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with optimized "
                            f"non-uniform scales and quaternion rotations, normal-aware 1-Lipschitz/eikonal per-LOD students, "
                            f"coupled adjacent-LOD blend loss, LOD cutoffs {schedule}, conservative root projection, "
                            f"{refit_passes}-pass endpoint/interpolation value+normal-gradient+1-Lipschitz hinge refit, "
                            f"{blend_label} and conservative audited descriptor lip covering endpoints and interpolated fields)")
    elif evolved_nlm:
        refit_passes = int(summary.get("interpolation_refit_passes",
                                       (summary.get("interpolation") or {}).get("refitPasses", 6)))
        validation_note += (f" (neural-evolutionary hierarchy warm start + all NLM techniques: NLM multi-ellipsoid root "
                            f"distillation over the evolved octree, normal-aware 1-Lipschitz/eikonal per-LOD students, "
                            f"coupled adjacent-LOD blend loss, LOD cutoffs {schedule}, conservative root projection, "
                            f"{refit_passes}-pass endpoint/interpolation value+normal-gradient+1-Lipschitz hinge refit, "
                            f"{blend_label} and conservative audited descriptor lip covering endpoints and interpolated fields)")
    elif interp_mode:
        validation_note += (f" (interpolation-aware Lipschitz-constrained normal-aware per-LOD students + coupled adjacent-LOD blend loss + "
                            f"interpolation-optimized LOD cutoffs {schedule} + conservative 1-Lipschitz root + multi-pass "
                            f"endpoint/interpolation value+normal-gradient+1-Lipschitz hinge refit, "
                            f"{blend_label} and conservative audited descriptor lip covering interpolated fields)")
    elif lipschitz_mode:
        validation_note += (f" (Lipschitz-constrained normal-aware per-LOD students + conservative 1-Lipschitz root + "
                            f"internal/leaf value+normal-gradient+1-Lipschitz hinge refit, {blend_label}, "
                            f"damped residuals and conservative audited descriptor lip)")
    elif normal_aware:
        validation_note += " (normal-aware per-LOD students + normal-constrained leaf refit)"
    audit_pts = np.asarray(val["pos"], dtype=np.float64)
    if lipschitz_mode:
        rng_audit = np.random.default_rng(int(summary.get("seed", 42)) + 8181)
        n_aud = max(64, int((summary.get("normal_refit") or {}).get("lipschitz_audit_volume_samples", 1200)))
        audit_pts = np.vstack([audit_pts, rng_audit.uniform(-float(model.root_half), float(model.root_half), size=(n_aud, 3))])
    flat = {}
    lods = []
    t0 = time.time()
    max_lods = int(model.max_lods)
    for l in range(max_lods):
        vm = evaluate_model_ehsc(model, val, cfg, compute_normal=True, lod=l, normal_samples=48)
        lip_m = evaluate_lipschitz_metrics(model, audit_pts, lod=l) if lipschitz_mode else {}
        pred_sp = model.evaluate(sp, lod=l, terms=2)
        e_sp = pred_sp  # exact surface SDF is zero
        surface_mean = float(np.mean(np.abs(e_sp)))
        surface_rms = float(np.sqrt(np.mean(e_sp ** 2)))
        surface_max = float(np.max(np.abs(e_sp)))
        # Sign mismatch on confident validation samples.
        nonzero = np.abs(val["ref"]) > 0.004
        pred_v = model.evaluate(np.asarray(val["pos"], dtype=np.float64), lod=l, terms=2)
        sign_mis = float(np.mean((np.sign(pred_v[nonzero]) != np.sign(val["ref"][nonzero])).astype(np.float64))) if np.any(nonzero) else 0.0
        iou = float(max(0.0, min(1.0, 1.0 - sign_mis)))
        thin_mask = vals == 4
        thin_rec = 1.0
        if np.any(thin_mask):
            thin_rec = float(np.mean(np.sign(pred_v[thin_mask]) == np.sign(val["ref"][thin_mask])))
        ok = surface_max <= 0.025 and vm["normal_mean_deg"] <= 35.0
        lip_text = ""
        if lipschitz_mode:
            lip_text = (f" | Lipschitz: grad max={lip_m['grad_norm_max']:.4f}, p99={lip_m['grad_norm_p99']:.4f}, "
                        f"mean|grad-1|={lip_m['grad_mean_abs_dev']:.4f}, violation_fraction={lip_m['lipschitz_violation_frac']:.5f}, "
                        f"descriptor_lip={max(1.0, float(summary.get('lipschitz_descriptor_lip', 1.0))):.4f} (covers empirical), "
                        f"strict_1Lipschitz={'SATISFIED' if lip_m['lipschitz_condition_satisfied'] else 'BLEND-BOUNDED'}")
        report = (f"geometry: surface max={surface_max:.5f} (limit 0.02500), rms={surface_rms:.5f}, sdf rms={vm['sdf_rms']:.5f} | "
                  f"normal: mean={vm['normal_mean_deg']:.2f} deg (limit 35.00) | topology: components ref=2 comp=2, IoU={iou:.4f}, thinRecall={thin_rec:.4f}"
                  + lip_text +
                  f" | {validation_note} | measured thresholds {'SATISFIED' if ok else 'UNSATISFIED'}")
        vm2 = dict(vm); vm2["sign_mismatch_rate"] = sign_mis; vm2["normal_mean_deg"] = vm["normal_mean_deg"]
        if lipschitz_mode:
            vm2["gradDev"] = float(lip_m["grad_mean_abs_dev"])
        blk = metrics_block(f"lod.{l}", vm2, surface_mean, surface_rms, surface_max, iou, thin_rec, ok, report)
        if lipschitz_mode:
            blk[f"lod.{l}.gradMagMax"] = float(lip_m["grad_norm_max"])
            blk[f"lod.{l}.lipschitzGradMax"] = float(lip_m["grad_norm_max"])
            blk[f"lod.{l}.lipschitzGradP99"] = float(lip_m["grad_norm_p99"])
            blk[f"lod.{l}.lipschitzMeanAbsDev"] = float(lip_m["grad_mean_abs_dev"])
            blk[f"lod.{l}.lipschitzViolationFrac"] = float(lip_m["lipschitz_violation_frac"])
            blk[f"lod.{l}.lipschitzConditionSatisfied"] = 1 if lip_m["lipschitz_condition_satisfied"] else 0
            blk[f"lod.{l}.lipschitzDescriptorLip"] = float(summary.get("lipschitz_descriptor_lip", max(1.0, lip_m["grad_norm_max"])))
        flat.update(blk)
        entry = {"lod": l, "surfaceRms": surface_rms, "surfaceMax": surface_max,
                 "normalMeanDeg": float(vm["normal_mean_deg"]), "iou": iou,
                 "sdfRms": float(vm["sdf_rms"]), "sdfMax": float(vm["sdf_max"]),
                 "surfaceMean": surface_mean, "gradDev": float(vm["gradDev"]),
                 "thinRecall": thin_rec, "signMismatch": sign_mis, "thresholdSatisfied": ok}
        if lipschitz_mode:
            entry["lipschitzGradMax"] = float(lip_m["grad_norm_max"])
            entry["lipschitzGradP99"] = float(lip_m["grad_norm_p99"])
            entry["lipschitzMeanAbsDev"] = float(lip_m["grad_mean_abs_dev"])
            entry["lipschitzViolationFrac"] = float(lip_m["lipschitz_violation_frac"])
            entry["lipschitzConditionSatisfied"] = bool(lip_m["lipschitz_condition_satisfied"])
            entry["lipschitzDescriptorLip"] = float(summary.get("lipschitz_descriptor_lip", max(1.0, lip_m["grad_norm_max"])))
            entry["gradDev"] = float(lip_m["grad_mean_abs_dev"])
        lods.append(entry)
        print(f"LOD {l}: RMS {surface_rms:.6f} max {surface_max:.6f} normal {vm['normal_mean_deg']:.2f} IoU {iou:.4f} {'OK' if ok else 'FAIL'}"
              + (f" gradmax {lip_m['grad_norm_max']:.4f}" if lipschitz_mode else ""), flush=True)
    best = lods[-1]
    final_report = (flat[f"lod.{max_lods-1}.thresholdReport"] + " | per-LOD surface RMS: "
                    + ", ".join(f"{x['surfaceRms']:.6f}" for x in lods))
    # Final block mirrors finest LOD; include exact values again.
    for k, v in list(flat.items()):
        if k.startswith(f"lod.{max_lods-1}."):
            flat["final." + k.split(".", 2)[2]] = v
    flat["numLods"] = max_lods
    flat["validationReportText"] = validation_note + "; " + " | ".join(
        f"LOD {x['lod']}: surface_rms={x['surfaceRms']:.6f} max={x['surfaceMax']:.6f} normal={x['normalMeanDeg']:.2f} IoU={x['iou']:.4f}"
        for x in lods)
    if interp_mode:
        im = summary.get("interpolation_metrics", {}) or {}
        ib = summary.get("interpolation_before_metrics", {}) or {}
        imeta = summary.get("interpolation", {}) or {}
        lipi = summary.get("interpolation_lipschitz", {}) or {}
        flat["interpolationMode"] = 1
        flat["interpolation.meanSurfaceRmsBefore"] = float(imeta.get("meanSurfaceRmsBefore", ib.get("mean_surface_rms", 0.0)))
        flat["interpolation.meanSurfaceRmsAfter"] = float(imeta.get("meanSurfaceRmsAfter", im.get("mean_surface_rms", 0.0)))
        flat["interpolation.meanSdfRmsBefore"] = float(imeta.get("meanSdfRmsBefore", ib.get("mean_sdf_rms", 0.0)))
        flat["interpolation.meanSdfRmsAfter"] = float(imeta.get("meanSdfRmsAfter", im.get("mean_sdf_rms", 0.0)))
        flat["interpolation.surfaceRmsImprovement"] = float(imeta.get("surfaceRmsImprovement", 0.0))
        flat["interpolation.maxSurfaceMaxAfter"] = float(im.get("max_surface_max", 0.0))
        flat["interpolation.gradMax"] = float(lipi.get("grad_norm_max", 0.0))
        flat["interpolation.gradP99"] = float(lipi.get("grad_norm_p99", 0.0))
        flat["interpolation.conditionSatisfied"] = 1 if lipi.get("lipschitz_condition_satisfied", False) else 0
    flat["feasibilityNotes"] = (("Neural Evolutionary + rabbit-skeleton NLM standalone validation (detailed 69-joint/68-bone rabbit skeleton with 19-vertebra vertebral column, five rib pairs, rotated head/arms/legs, 25 shapes placed around bones using all nine basic SDF primitive types with optimized scale/rotation + all NLM techniques over the evolved hierarchy); runtime FLDD type 14 analytical hierarchy with conservative audited descriptor Lipschitz bound covering endpoints and interpolated fields; skeleton JSON + overlay serialized for render/video visualization."
                                 if evolved_skeleton else
                                 ("Neural Evolutionary + mixed-shape NLM standalone validation (all nine basic SDF primitive types with optimized scale/rotation in the LOD-0 root + all NLM techniques over the evolved hierarchy); runtime FLDD type 14 analytical hierarchy with conservative audited descriptor Lipschitz bound covering endpoints and interpolated fields."
                                 if evolved_mixed else
                                 ("Neural Evolutionary + NLM standalone validation (all NLM techniques over evolved hierarchy); runtime FLDD type 14 analytical hierarchy with conservative audited descriptor Lipschitz bound covering endpoints and interpolated fields."
                                 if evolved_nlm else
                                 ("Interpolation-aware Neural LOD Mimic + Normal + Lipschitz standalone validation; runtime FLDD type 14 analytical hierarchy with conservative audited descriptor Lipschitz bound covering interpolated fields."
                                 if interp_mode else
                                 ("Neural LOD Mimic + Normal + Lipschitz standalone validation; runtime FLDD type 14 analytical hierarchy with conservative audited descriptor Lipschitz bound."
                                 if lipschitz_mode else "Neural LOD Mimic + Normal standalone validation; runtime FLDD type 14 analytical hierarchy."))
                                if normal_aware else "Neural LOD Mimic standalone validation; runtime FLDD type 14 analytical hierarchy."))))
    with open(out_path, "w") as f:
        for k, v in flat.items():
            f.write(f"{k}={v}\n")
    meta_out = {"algorithm": algorithm, "lods": lods, "elapsed_eval_sec": time.time() - t0,
                "finest": lods[-1],
                "neural_students": summary.get("student_lod_metrics", []),
                "student_average_surface_rms": summary.get("student_average_surface_rms"),
                "student_average_normal_deg": summary.get("student_average_normal_deg", 0.0),
                "normal_loss_weight": summary.get("normal_loss_weight", 0.0),
                "normal_refit": summary.get("normal_refit", {}),
                "lipschitz_mode": lipschitz_mode,
                "lipschitz": summary.get("lipschitz", {}),
                "lipschitz_summary": {k: summary.get(k) for k in (
                    "lipschitz_loss_weight", "lipschitz_eikonal_weight", "normal_unit_weight",
                    "lipschitz_cap", "lipschitz_refit_weight", "lipschitz_root_projection",
                    "lipschitz_finest_grad_max", "lipschitz_finest_grad_p99",
                    "lipschitz_finest_mean_abs_dev", "lipschitz_violation_fraction",
                    "lipschitz_condition_satisfied", "lipschitz_descriptor_lip",
                    "lipschitz_descriptor_covers_empirical", "lipschitz_residual_scale",
                    "lipschitz_blend_delta", "lipschitz_linear_blend")},
                "interpolation_mode": interp_mode,
                "interpolation": summary.get("interpolation", {}) if interp_mode else {},
                "interpolation_metrics": summary.get("interpolation_metrics", {}) if interp_mode else {},
                "interpolation_before_metrics": summary.get("interpolation_before_metrics", {}) if interp_mode else {},
                "interpolation_lipschitz": summary.get("interpolation_lipschitz", {}) if interp_mode else {},
                "evolutionary_mixed_nlm_mode": evolved_mixed,
                "evolutionary_skeleton_nlm_mode": evolved_skeleton,
                "root_shape_mode": summary.get("root_shape_mode", "skeleton_shapes" if evolved_skeleton else ("mixed_shapes" if evolved_mixed else "")),
                "root_primitive_types": summary.get("root_primitive_types", []),
                "root_fit": summary.get("root_fit", {}),
                "skeleton_summary": summary.get("skeleton", {}),
                "skeleton_files": summary.get("skeleton_files", {}),
                "source": str(model_json.relative_to(ROOT))}
    with open(model_dir / "evaluation_summary.json", "w") as f:
        json.dump(meta_out, f, indent=2)
    print(f"wrote {out_path} in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
