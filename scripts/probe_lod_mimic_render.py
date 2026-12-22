#!/usr/bin/env python3
"""Render and profile basic-material + per-LOD images for a Neural LOD Mimic variant.

Uses the compiled `sdfc render` CLI with the temporary-shader-independent full
raymarch pipeline and the `--profile-batches` timing protocol (best of three
5-frame GPU-timestamp batches after warm-up, matching `sdfc compare`).
"""
from __future__ import annotations
import argparse, json, re, subprocess, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "sdfc"


def run_profile(args, timeout=300):
    cmd = [str(BIN), "render"] + [str(a) for a in args]
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout[-4000:]}")
    prof = None
    for line in p.stdout.splitlines():
        if line.startswith("RenderProfile "):
            kv = dict(re.findall(r"(\w+)=([^\s]+)", line))
            prof = kv
    if prof is None:
        raise RuntimeError(f"no RenderProfile line for {' '.join(cmd)}\n{p.stdout[-2000:]}")
    out = {
        "width": int(prof["width"]), "height": int(prof["height"]),
        "hits_pct": round(float(prof["hitRate"]) * 100.0, 2),
        "hit_rate": float(prof["hitRate"]),
        "avg_steps": float(prof["avgSteps"]),
        "avg_residual_accesses": float(prof["avgResidualAccesses"]),
        "avg_traversal_steps": float(prof["avgTraversalSteps"]),
        "avg_lod": float(prof["avgLod"]), "min_lod": int(prof["minLod"]), "max_lod": int(prof["maxLod"]),
        "fallback_hit_frac": float(prof["fallbackHitFrac"]),
        "reflection_rays": int(prof["reflectionRays"]), "reflection_steps": int(prof["reflectionSteps"]),
        "transmission_rays": int(prof["transmissionRays"]), "transmission_steps": int(prof["transmissionSteps"]),
        "transmission_fallbacks": int(prof["transmissionFallbacks"]), "transmission_bounces": int(prof["transmissionBounces"]),
        "material_shaded": int(prof["materialShaded"]), "shadow_rays": int(prof["shadowRays"]), "shadow_steps": int(prof["shadowSteps"]),
        "march_ms": float(prof["bestMarchMs"]), "total_ms": float(prof["bestTotalMs"]),
        "profile_batches": int(prof["profileBatches"]), "profile_frames": int(prof["profileFrames"]),
    }
    return out, p.stdout


def run_plain(args, timeout=180):
    cmd = [str(BIN), "render"] + [str(a) for a in args]
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout[-4000:]}")
    return p.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--algorithm", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--asset", required=True)
    ap.add_argument("--build-time", type=float, default=0.0)
    ap.add_argument("--max-lod", type=int, default=5)
    ap.add_argument("--skeleton-overlay", default="",
                    help="optional skeleton.overlay path drawn over basic renders (not diff/LOD maps)")
    args = ap.parse_args()
    model_dir = Path(args.model_dir)
    if not model_dir.is_absolute():
        model_dir = ROOT / model_dir
    asset = Path(args.asset)
    if not asset.is_absolute():
        asset = ROOT / asset
    alg = args.algorithm
    fig_alg = ROOT / "docs" / "report" / "figures" / "algorithms"
    fig_lod = ROOT / "docs" / "report" / "figures" / "lod"
    fig_alg.mkdir(parents=True, exist_ok=True)
    fig_lod.mkdir(parents=True, exist_ok=True)
    max_lod = args.max_lod
    measurements = {}
    skel_overlay = ""
    if args.skeleton_overlay:
        skel_overlay = str(Path(args.skeleton_overlay))
        if not Path(skel_overlay).is_absolute():
            skel_overlay = str(ROOT / skel_overlay)
        if not Path(skel_overlay).exists():
            raise RuntimeError(f"missing skeleton overlay: {skel_overlay}")
        measurements["skeletonOverlay"] = args.skeleton_overlay

    def base_args(extra):
        cmd = ["--asset", asset, "--material", "neutral", "--sky", "photosphere", "--eval-effort", "1",
               "--settle", "1", "--profile-batches", "3", "--profile-frames", "5"] + extra
        if skel_overlay:
            cmd += ["--skeleton-overlay", skel_overlay]
        return cmd

    # Finest basic render (manual LOD max_lod), matching sdfc compare's neutral
    # primary-ray benchmark settings.
    finest_out = fig_alg / f"{alg}_render.png"
    m, _ = run_profile(base_args(["--out", finest_out, "--width", "640", "--height", "480",
                                  "--lod", "manual", "--manual-lod", str(max_lod)]))
    measurements["finest"] = m
    print(f"[{alg}] finest basic {m['march_ms']:.2f} ms", flush=True)

    # Per-LOD measured basic renders.
    for l in range(max_lod + 1):
        out = fig_lod / f"{alg}_lod{l}.png"
        m, _ = run_profile(base_args(["--out", out, "--width", "640", "--height", "480",
                                      "--lod", "manual", "--manual-lod", str(l)]))
        measurements[f"lod{l}"] = m
        print(f"[{alg}] LOD {l} basic {m['march_ms']:.2f} ms", flush=True)

    # Auto-LOD 480x360 and 640x480 basic profiling.
    m480, _ = run_profile(base_args(["--width", "480", "--height", "360", "--lod", "auto", "--target-px", "1.0"]))
    m640, _ = run_profile(base_args(["--width", "640", "--height", "480", "--lod", "auto", "--target-px", "1.0"]))
    measurements["auto480"] = m480
    measurements["auto640"] = m640
    print(f"[{alg}] auto480 {m480['march_ms']:.2f} ms (avg LOD {m480['avg_lod']:.2f}); auto640 {m640['march_ms']:.2f} ms", flush=True)

    # Reference-grid embedded temporary asset for debug mode 11 difference map.
    ref_asset = Path(tempfile.gettempdir()) / f"{alg}_ref.sdfc"
    metrics = model_dir / "validation_metrics.txt"
    imp = [str(BIN), "import-neural", "--model", str(model_dir / "model.nevs"), "--output", str(ref_asset)]
    if metrics.exists():
        imp += ["--metrics", str(metrics)]
    imp += ["--input", str(ROOT / "rabbit.obj"), "--algorithm", alg,
            "--build-time", str(args.build_time), "--embed-reference-from", str(ROOT / "assets" / "algorithms" / "none.sdfc")]
    p = subprocess.run(imp, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"import-neural --embed-reference failed:\n{p.stdout[-2000:]}")
    diff_out = fig_alg / f"{alg}_diff.png"
    md, _ = run_profile(["--asset", ref_asset, "--out", diff_out, "--width", "640", "--height", "480",
                         "--debug", "11", "--lod", "manual", "--manual-lod", str(max_lod),
                         "--material", "neutral", "--eval-effort", "1", "--settle", "1",
                         "--profile-batches", "3", "--profile-frames", "5"])
    measurements["diff"] = md
    print(f"[{alg}] diff {md['march_ms']:.2f} ms", flush=True)

    # Auto-LOD colour map (debug mode 5).
    lodmap_out = fig_alg / f"{alg}_lodmap.png"
    ml, _ = run_profile(base_args(["--out", lodmap_out, "--width", "640", "--height", "480",
                                   "--debug", "5", "--lod", "auto", "--target-px", "1.0"]))
    measurements["lodmap"] = ml
    measurements["algorithm"] = alg
    measurements["material"] = "neutral"
    measurements["samplingEffort"] = 1
    measurements["profileProtocol"] = "best of 3 GPU-timestamp batches x 5 frames after 2-frame warm-up, 640x480 (auto 480x360 & 640x480)"
    (model_dir / "render_measurements.json").write_text(json.dumps(measurements, indent=2) + "\n")
    print(f"wrote {model_dir / 'render_measurements.json'}", flush=True)


if __name__ == "__main__":
    main()
