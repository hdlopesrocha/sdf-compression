#!/usr/bin/env python3
"""Render the missing per-LOD difference maps and glass 8+8 renders, plus the
auto-LOD maps for single-LOD codecs.

The unified web viewer exposes Render / Difference map / LOD map modes and the
Basic / Glass 8+8 material switch across every exported LOD.  Finest-LOD
result images already exist in docs/report/figures/algorithms/; this script
fills in the missing non-finest per-LOD difference maps and glass renders in
docs/report/figures/lod/, and the missing auto-LOD maps for the six single-LOD
codecs.  All renders use the full Vulkan raymarch pipeline and the same
best-of-three 5-frame GPU-timestamp protocol as sdfc compare.

Measurements are written to assets/algorithms/lod_variant_metrics.json.
The script is resumable: existing output files are skipped unless --force.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "sdfc"
COMP = ROOT / "assets" / "algorithms" / "comparison.json"
OUT_METRICS = ROOT / "assets" / "algorithms" / "lod_variant_metrics.json"
REF_ASSET = ROOT / "assets" / "algorithms" / "none.sdfc"
FIG_ALG = ROOT / "docs" / "report" / "figures" / "algorithms"
FIG_LOD = ROOT / "docs" / "report" / "figures" / "lod"

REFLECTION_STEPS = 8
REFRACTION_STEPS = 8


def parse_profile(stdout: str):
    line = next((x for x in stdout.splitlines() if x.startswith("RenderProfile ")), None)
    if line is None:
        return None
    kv = dict(re.findall(r"(\w+)=([^\s]+)", line))
    return {
        "width": int(kv["width"]),
        "height": int(kv["height"]),
        "material": kv["material"],
        "sky": kv["sky"],
        "reflectionSteps": int(kv["reflectionSteps"]),
        "refractionSteps": int(kv["refractionSteps"]),
        "samplingEffort": int(kv["samplingEffort"]),
        "profileBatches": int(kv["profileBatches"]),
        "profileFrames": int(kv["profileFrames"]),
        "renderMs": round(float(kv["bestMarchMs"]), 4),
        "totalMs": round(float(kv["bestTotalMs"]), 4),
        "hitRate": round(float(kv["hitRate"]), 6),
        "avgSteps": round(float(kv["avgSteps"]), 4),
        "avgResidualAccesses": round(float(kv["avgResidualAccesses"]), 4),
        "avgTraversalSteps": round(float(kv["avgTraversalSteps"]), 4),
        "avgLod": round(float(kv["avgLod"]), 4),
        "minLod": int(kv["minLod"]),
        "maxLod": int(kv["maxLod"]),
        "fallbackHitFrac": round(float(kv["fallbackHitFrac"]), 6),
        "reflectionRays": int(kv["reflectionRays"]),
        "reflectionSteps": int(kv["reflectionSteps"]),
        "transmissionRays": int(kv["transmissionRays"]),
        "transmissionSteps": int(kv["transmissionSteps"]),
        "transmissionFallbacks": int(kv["transmissionFallbacks"]),
        "transmissionBounces": int(kv["transmissionBounces"]),
        "materialShaded": int(kv["materialShaded"]),
        "shadowRays": int(kv["shadowRays"]),
        "shadowSteps": int(kv["shadowSteps"]),
    }


def render_profile(cmd: list[str], timeout: int = 300):
    p = subprocess.run([str(BIN)] + cmd, cwd=ROOT, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"render failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout[-4000:]}")
    prof = parse_profile(p.stdout)
    if prof is None:
        raise RuntimeError(f"no RenderProfile in output for {' '.join(cmd)}\n{p.stdout[-3000:]}")
    return prof


def write_json_if_changed(path: Path, data):
    text = json.dumps(data, indent=2, sort_keys=False) + "\n"
    path.write_text(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-render existing variant images")
    ap.add_argument("--algorithms", default="", help="comma-separated algorithm names (default: all)")
    args = ap.parse_args()

    FIG_ALG.mkdir(parents=True, exist_ok=True)
    FIG_LOD.mkdir(parents=True, exist_ok=True)
    data = json.loads(COMP.read_text())
    out = json.loads(OUT_METRICS.read_text()) if OUT_METRICS.exists() else {}
    out.setdefault("protocol", (
        "Full Vulkan raymarch pipeline, 640x480, camera distance 2.2, best GPU-timestamp "
        "raymarch average of three 5-frame batches after warm-up. Difference maps reuse "
        "the finest-LOD reference grid from assets/algorithms/none.sdfc via --reference-asset; "
        "glass renders use material=glass, 8 reflection steps, 8 refraction steps, photosphere "
        "sky and sampling effort 2; auto-LOD maps use debug mode 5, target 1.0 px, effort 1."
    ))
    algs = out.setdefault("algorithms", {})

    wanted = {x.strip() for x in args.algorithms.split(",") if x.strip()}
    total = 0
    for i, alg in enumerate(data["algorithms"], start=1):
        name = alg["name"]
        if wanted and name not in wanted:
            continue
        asset = ROOT / "assets" / "algorithms" / f"{name}.sdfc"
        if not asset.exists():
            raise SystemExit(f"missing asset: {asset}")
        lods = int(alg.get("lods", 1))
        entry = algs.setdefault(name, {"lods": {}})
        entry.setdefault("lods", {})

        # Missing auto-LOD map for single-LOD codecs (multi-LOD maps already exist).
        lodmap_out = FIG_ALG / f"{name}_lodmap.png"
        if not lodmap_out.exists() or args.force:
            total += 1
            print(f"[{i}/{len(data['algorithms'])}] {name}: auto-LOD map ...", flush=True)
            prof = render_profile([
                "render", "--asset", str(asset), "--out", str(lodmap_out),
                "--width", "640", "--height", "480", "--debug", "5",
                "--lod", "auto", "--target-px", "1.0",
                "--material", "neutral", "--sky", "photosphere", "--eval-effort", "1",
                "--settle", "1", "--profile-batches", "3", "--profile-frames", "5",
            ], timeout=300)
            entry["lodmap"] = prof
            print(f"    lodmap {prof['renderMs']:.2f} ms", flush=True)

        # Finest-LOD result images already exist; render non-finest per-LOD variants.
        for lod in range(lods - 1):
            lod_entry = entry["lods"].setdefault(str(lod), {})
            diff_out = FIG_LOD / f"{name}_lod{lod}_diff.png"
            if not diff_out.exists() or args.force:
                total += 1
                print(f"[{i}/{len(data['algorithms'])}] {name} LOD {lod}: difference map ...", flush=True)
                prof = render_profile([
                    "render", "--asset", str(asset), "--reference-asset", str(REF_ASSET),
                    "--out", str(diff_out), "--width", "640", "--height", "480",
                    "--debug", "11", "--lod", "manual", "--manual-lod", str(lod),
                    "--material", "neutral", "--sky", "photosphere", "--eval-effort", "1",
                    "--settle", "1", "--profile-batches", "3", "--profile-frames", "5",
                ], timeout=300)
                lod_entry["diff"] = prof
                print(f"    diff {prof['renderMs']:.2f} ms", flush=True)
            glass_out = FIG_LOD / f"{name}_lod{lod}_glass.png"
            if not glass_out.exists() or args.force:
                total += 1
                print(f"[{i}/{len(data['algorithms'])}] {name} LOD {lod}: glass 8+8 ...", flush=True)
                prof = render_profile([
                    "render", "--asset", str(asset), "--out", str(glass_out),
                    "--width", "640", "--height", "480",
                    "--material", "glass", "--sky", "photosphere",
                    "--reflection-steps", str(REFLECTION_STEPS),
                    "--refraction-steps", str(REFRACTION_STEPS),
                    "--lod", "manual", "--manual-lod", str(lod),
                    "--eval-effort", "2", "--settle", "1",
                    "--profile-batches", "3", "--profile-frames", "5",
                ], timeout=600)
                lod_entry["glass"] = prof
                print(f"    glass {prof['renderMs']:.2f} ms", flush=True)

        write_json_if_changed(OUT_METRICS, out)
        print(f"  wrote {OUT_METRICS.relative_to(ROOT)} ({total} new renders)", flush=True)

    print(f"done: {total} new renders; metrics written to {OUT_METRICS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
