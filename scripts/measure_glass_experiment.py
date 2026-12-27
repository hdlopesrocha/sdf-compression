#!/usr/bin/env python3
"""Render and profile every algorithm variant with glass material, 8 reflection
steps and 8 refraction steps.

Writes docs/report/figures/algorithms/<algorithm>_glass.png and records the
measured per-algorithm timings/counters under `glass` / `glassMs` plus the
top-level `glassExperiment` block in assets/algorithms/comparison.json.
"""
from __future__ import annotations
import argparse, json, re, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "sdfc"
COMP = ROOT / "assets" / "algorithms" / "comparison.json"
OUT = ROOT / "docs" / "report" / "figures" / "algorithms"
OUT.mkdir(parents=True, exist_ok=True)

REFLECTION_STEPS = 8
REFRACTION_STEPS = 8


def profile_render(alg: str, asset: Path, finest: int, out_png: Path):
    cmd = [str(BIN), "render",
           "--asset", str(asset), "--out", str(out_png),
           "--width", "640", "--height", "480",
           "--material", "glass", "--sky", "photosphere",
           "--reflection-steps", str(REFLECTION_STEPS),
           "--refraction-steps", str(REFRACTION_STEPS),
           "--lod", "manual", "--manual-lod", str(finest),
           "--eval-effort", "2",
           "--settle", "1", "--profile-batches", "3", "--profile-frames", "5"]
    if alg == "neural_evolutionary_skeleton_lod_mimic":
        # Full 640x480 glass frame exceeds the RADV ~10 s per-submission watchdog;
        # render exact horizontal GPU bands directly instead of first losing the device context.
        from render_lod_variants import render_tiled_fallback
        g = render_tiled_fallback(cmd[1:], bands=3, timeout=900)
        g["finestLod"] = int(finest)
        return g
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
    if p.returncode != 0:
        # Very heavy 640x480 glass frames can exceed the RADV ~10 s per-submission
        # watchdog before a profiling batch finishes; retry as exact horizontal bands.
        print(f"    profiling batch failed for {alg}; retrying with --tile-bands 2", flush=True)
        from render_lod_variants import render_tiled_fallback
        try:
            g = render_tiled_fallback(cmd[1:], bands=2, timeout=900)
        except RuntimeError:
            print(f"    tile-bands 2 failed for {alg}; retrying with --tile-bands 3", flush=True)
            g = render_tiled_fallback(cmd[1:], bands=3, timeout=1200)
        g["finestLod"] = int(finest)
        return g
    prof = None
    for line in p.stdout.splitlines():
        if line.startswith("RenderProfile "):
            prof = dict(re.findall(r"(\w+)=([^\s]+)", line))
    if prof is None:
        raise RuntimeError(f"no RenderProfile line for {alg}:\n{p.stdout[-3000:]}")
    ints = lambda k: int(prof[k])
    return {
        "material": "glass", "sky": "photosphere",
        "reflectionSteps": ints("reflectionSteps"), "refractionSteps": ints("refractionSteps"),
        "samplingEffort": ints("samplingEffort"),
        "width": ints("width"), "height": ints("height"),
        "finestLod": int(finest),
        "renderMs": round(float(prof["bestMarchMs"]), 4),
        "totalMs": round(float(prof["bestTotalMs"]), 4),
        "hitRate": round(float(prof["hitRate"]), 6),
        "avgSteps": round(float(prof["avgSteps"]), 4),
        "avgResidualAccesses": round(float(prof["avgResidualAccesses"]), 4),
        "avgTraversalSteps": round(float(prof["avgTraversalSteps"]), 4),
        "avgLod": round(float(prof["avgLod"]), 4),
        "minLod": ints("minLod"), "maxLod": ints("maxLod"),
        "fallbackHitFrac": round(float(prof["fallbackHitFrac"]), 6),
        "reflectionRays": ints("reflectionRays"), "reflectionSteps": ints("reflectionSteps"),
        "transmissionRays": ints("transmissionRays"), "transmissionSteps": ints("transmissionSteps"),
        "transmissionFallbacks": ints("transmissionFallbacks"),
        "transmissionBounces": ints("transmissionBounces"),
        "materialShaded": ints("materialShaded"),
        "shadowRays": ints("shadowRays"), "shadowSteps": ints("shadowSteps"),
        "profileBatches": ints("profileBatches"), "profileFrames": ints("profileFrames"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--algorithms", default="", help="comma-separated algorithm names (default: all)")
    args = ap.parse_args()
    wanted = {x.strip() for x in args.algorithms.split(",") if x.strip()}
    data = json.loads(COMP.read_text())
    algs = data["algorithms"]
    for i, a in enumerate(algs, start=1):
        name = a["name"]
        if wanted and name not in wanted:
            continue
        asset = ROOT / "assets" / "algorithms" / f"{name}.sdfc"
        if not asset.exists():
            raise SystemExit(f"missing asset for {name}: {asset}")
        finest = int(a.get("lods", 1)) - 1
        out_png = OUT / f"{name}_glass.png"
        print(f"[{i}/{len(algs)}] {name}: glass 8+8, finest LOD {finest} ...", flush=True)
        g = profile_render(name, asset, finest, out_png)
        a["glass"] = g
        a["glassMs"] = g["renderMs"]
        print(f"    {g['renderMs']:.2f} ms | refl {g['reflectionRays']} rays/{g['reflectionSteps']} steps | "
              f"trans {g['transmissionRays']} rays/{g['transmissionSteps']} steps | fallbacks {g['transmissionFallbacks']}", flush=True)
        # Persist incrementally so a later heavy codec failure cannot discard completed measurements.
        COMP.write_text(json.dumps(data, indent=2) + "\n")
    data["glassExperiment"] = {
        "material": "glass", "sky": "photosphere",
        "reflectionSteps": REFLECTION_STEPS, "refractionSteps": REFRACTION_STEPS,
        "samplingEffort": 2, "width": 640, "height": 480,
        "profileBatches": 3, "profileFrames": 5,
        "methodology": (
            "Each algorithm asset rendered at its finest LOD with material=glass, reflectionSteps=8, "
            "refractionSteps=8, photosphere sky, default effort 2 (traced reflections/shadows and "
            "multi-step transmission), 640x480, camera distance 2.2; best GPU-timestamp raymarch "
            "average of three 5-frame batches after warm-up (matches sdfc compare protocol). "
            "Images saved to docs/report/figures/algorithms/<name>_glass.png."
        ),
        "algorithmsMeasured": sum(1 for a in algs if a.get("glass")),
    }
    tiled = [a for a in algs if (a.get("glass") or {}).get("tileBands")]
    if tiled:
        data["glassExperiment"]["note_skeleton_timeout"] = (
            ", ".join(f"{a['name']} ({a['glass'].get('tileBands')} bands)" for a in tiled)
            + " used exact horizontal GPU band rendering because the full 640x480 glass frame exceeds "
              "the RADV ~10 s per-submission watchdog; timings/counters are combined across bands."
        )
    COMP.write_text(json.dumps(data, indent=2) + "\n")
    print(f"wrote {COMP} with glass measurements for {len(algs)} algorithms")


if __name__ == "__main__":
    main()
