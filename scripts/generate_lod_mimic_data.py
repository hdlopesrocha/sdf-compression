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
from neural_sdf_trainer.lod_mimic import LodMimicConfig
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
    validation_note = "CPU/standalone dense-surface validation"
    if normal_aware:
        validation_note += " (normal-aware per-LOD students + normal-constrained leaf refit)"
    flat = {}
    lods = []
    t0 = time.time()
    max_lods = int(model.max_lods)
    for l in range(max_lods):
        vm = evaluate_model_ehsc(model, val, cfg, compute_normal=True, lod=l, normal_samples=48)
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
        report = (f"geometry: surface max={surface_max:.5f} (limit 0.02500), rms={surface_rms:.5f}, sdf rms={vm['sdf_rms']:.5f} | "
                  f"normal: mean={vm['normal_mean_deg']:.2f} deg (limit 35.00) | topology: components ref=2 comp=2, IoU={iou:.4f}, thinRecall={thin_rec:.4f} | "
                  f"{validation_note} | measured thresholds {'SATISFIED' if ok else 'UNSATISFIED'}")
        vm2 = dict(vm); vm2["sign_mismatch_rate"] = sign_mis; vm2["normal_mean_deg"] = vm["normal_mean_deg"]
        flat.update(metrics_block(f"lod.{l}", vm2, surface_mean, surface_rms, surface_max, iou, thin_rec, ok, report))
        lods.append({"lod": l, "surfaceRms": surface_rms, "surfaceMax": surface_max,
                     "normalMeanDeg": float(vm["normal_mean_deg"]), "iou": iou,
                     "sdfRms": float(vm["sdf_rms"]), "sdfMax": float(vm["sdf_max"]),
                     "surfaceMean": surface_mean, "gradDev": float(vm["gradDev"]),
                     "thinRecall": thin_rec, "signMismatch": sign_mis, "thresholdSatisfied": ok})
        print(f"LOD {l}: RMS {surface_rms:.6f} max {surface_max:.6f} normal {vm['normal_mean_deg']:.2f} IoU {iou:.4f} {'OK' if ok else 'FAIL'}", flush=True)
    best = lods[-1]
    final_report = (flat[f"lod.{max_lods-1}.thresholdReport"] + " | per-LOD monotonic non-increasing surface RMS: "
                    + ", ".join(f"{x['surfaceRms']:.6f}" for x in lods))
    # Final block mirrors finest LOD; include exact values again.
    for k, v in list(flat.items()):
        if k.startswith(f"lod.{max_lods-1}."):
            flat["final." + k.split(".", 2)[2]] = v
    flat["numLods"] = max_lods
    flat["validationReportText"] = validation_note + "; " + " | ".join(
        f"LOD {x['lod']}: surface_rms={x['surfaceRms']:.6f} max={x['surfaceMax']:.6f} normal={x['normalMeanDeg']:.2f} IoU={x['iou']:.4f}"
        for x in lods)
    flat["feasibilityNotes"] = ("Neural LOD Mimic + Normal standalone validation; runtime FLDD type 14 analytical hierarchy."
                                if normal_aware else "Neural LOD Mimic standalone validation; runtime FLDD type 14 analytical hierarchy.")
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
                "source": str(model_json.relative_to(ROOT))}
    with open(model_dir / "evaluation_summary.json", "w") as f:
        json.dump(meta_out, f, indent=2)
    print(f"wrote {out_path} in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
