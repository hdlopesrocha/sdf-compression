#!/usr/bin/env python3
"""Measure Photosphere & Material Lab configurations on the compressed hybrid asset.

Uses the full Vulkan raymarch pipeline at 640x480, manual finest LOD 4, camera
distance 2.2 and the same best-of-three 5-frame GPU-timestamp protocol as the
glass 8+8 experiment. Prints a Markdown table and optional JSON summary.
"""
from __future__ import annotations
import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "sdfc"
ASSET = ROOT / "assets" / "algorithms" / "hybrid.sdfc"

# (label, extra CLI args)
CONFIGS = [
    ("Neutral + simple gradient (detail/reflection/transmission off), effort 1",
     ["--material", "neutral", "--sky", "gradient", "--no-material-detail", "--no-reflection", "--no-transmission", "--eval-effort", "1"]),
    ("Neutral + simple gradient, effort 2",
     ["--material", "neutral", "--sky", "gradient", "--no-material-detail", "--no-reflection", "--no-transmission", "--eval-effort", "2"]),
    ("Neutral + photosphere, effort 1",
     ["--material", "neutral", "--sky", "photosphere", "--eval-effort", "1"]),
    ("Neutral + photosphere, effort 2 (default)",
     ["--material", "neutral", "--sky", "photosphere", "--eval-effort", "2"]),
    ("Neutral + photosphere, effort 3",
     ["--material", "neutral", "--sky", "photosphere", "--eval-effort", "3"]),
    ("Stone + photosphere, effort 2",
     ["--material", "stone", "--sky", "photosphere", "--eval-effort", "2"]),
    ("Metal + photosphere, effort 2",
     ["--material", "metal", "--sky", "photosphere", "--eval-effort", "2"]),
    ("Mixer 60% stone / 40% sand (noise) + photosphere, effort 2",
     ["--material", "stone", "--material-secondary", "sand", "--material-blend", "0.4", "--material-blend-mode", "noise", "--sky", "photosphere", "--eval-effort", "2"]),
    ("Glass + photosphere, effort 2 (default: refraction 4, reflection 8)",
     ["--material", "glass", "--sky", "photosphere", "--eval-effort", "2"]),
    ("Water + photosphere, effort 2",
     ["--material", "water", "--sky", "photosphere", "--eval-effort", "2"]),
    ("Glass, reflection disabled, effort 2",
     ["--material", "glass", "--sky", "photosphere", "--eval-effort", "2", "--no-reflection"]),
    ("Glass, transmission disabled, effort 2",
     ["--material", "glass", "--sky", "photosphere", "--eval-effort", "2", "--no-transmission"]),
    ("Glass, reflection Q1 + transmission Q1, effort 2",
     ["--material", "glass", "--sky", "photosphere", "--eval-effort", "2", "--reflection-quality", "1", "--transmission-quality", "1"]),
    ("Glass, max secondary steps 8, effort 2",
     ["--material", "glass", "--sky", "photosphere", "--eval-effort", "2", "--max-secondary-steps", "8"]),
    ("Glass, refraction steps 0, effort 2",
     ["--material", "glass", "--sky", "photosphere", "--eval-effort", "2", "--refraction-steps", "0"]),
    ("Glass, refraction steps 1, effort 2",
     ["--material", "glass", "--sky", "photosphere", "--eval-effort", "2", "--refraction-steps", "1"]),
    ("Glass, refraction steps 8, effort 2",
     ["--material", "glass", "--sky", "photosphere", "--eval-effort", "2", "--refraction-steps", "8"]),
    ("Glass, reflection steps 1, effort 2",
     ["--material", "glass", "--sky", "photosphere", "--eval-effort", "2", "--reflection-steps", "1"]),
    ("Glass, reflection steps 32, effort 2",
     ["--material", "glass", "--sky", "photosphere", "--eval-effort", "2", "--reflection-steps", "32"]),
    ("Metal, reflection steps 1, effort 2",
     ["--material", "metal", "--sky", "photosphere", "--eval-effort", "2", "--reflection-steps", "1"]),
]


def run_config(args: list[str], out_png: Path):
    cmd = [str(BIN), "render", "--asset", str(ASSET), "--out", str(out_png),
           "--width", "640", "--height", "480", "--lod", "manual", "--manual-lod", "4",
           "--settle", "1", "--profile-batches", "3", "--profile-frames", "5"] + args
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(f"render failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout[-4000:]}")
    prof = None
    for line in p.stdout.splitlines():
        if line.startswith("RenderProfile "):
            prof = dict(re.findall(r"(\w+)=([^\s]+)", line))
    if prof is None:
        raise RuntimeError("missing RenderProfile")
    n = lambda k: int(prof[k])
    f = lambda k: float(prof[k])
    return {
        "totalMs": round(f("bestTotalMs"), 2),
        "marchMs": round(f("bestMarchMs"), 2),
        "avgPrimarySteps": round(f("avgSteps"), 2),
        "reflectionRays": n("reflectionRays"),
        "reflectionSteps": n("reflectionSteps"),
        "transmissionRays": n("transmissionRays"),
        "transmissionSteps": n("transmissionSteps"),
        "transmissionFallbacks": n("transmissionFallbacks"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", default="", help="optional JSON output path")
    ap.add_argument("--out-dir", default="/tmp/opencode/lab_metrics")
    args = ap.parse_args()
    outp = Path(args.out_dir)
    outp.mkdir(parents=True, exist_ok=True)
    rows = []
    print("| Configuration | Total GPU (ms) | Ray-march (ms) | Avg primary steps | Avg refl steps/ray | Avg trans steps/ray | Refl rays | Trans rays | Trans fallbacks |", flush=True)
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|", flush=True)
    for i, (label, extra) in enumerate(CONFIGS):
        m = run_config(extra, outp / f"cfg_{i:02d}.png")
        refl_per = m["reflectionSteps"] / m["reflectionRays"] if m["reflectionRays"] else 0.0
        trans_per = m["transmissionSteps"] / m["transmissionRays"] if m["transmissionRays"] else 0.0
        row = {"configuration": label, **m, "reflStepsPerRay": round(refl_per, 2),
               "transStepsPerRay": round(trans_per, 2)}
        rows.append(row)
        print(f"| {label} | {m['totalMs']:.2f} | {m['marchMs']:.2f} | {m['avgPrimarySteps']:.2f} | "
              f"{refl_per:.2f} | {trans_per:.2f} | {m['reflectionRays']} | {m['transmissionRays']} | "
              f"{m['transmissionFallbacks']} |", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2) + "\n")
        print("wrote", args.json, flush=True)


if __name__ == "__main__":
    main()
