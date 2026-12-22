#!/usr/bin/env python3
"""Re-render all basic-material result images, auto-LOD maps and per-LOD basic views.

These renders use the same 640x480, camera distance 2.2, manual-finest / manual-LOD /
auto 1.0 px settings as the benchmark and the unified viewer. They update only PNGs
(docs/report/figures/algorithms/<name>_render.png, <name>_lodmap.png and
docs/report/figures/lod/<name>_lod<l>.png); measured benchmark JSON stays untouched.
"""
from __future__ import annotations
import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "sdfc"
COMP = ROOT / "assets" / "algorithms" / "comparison.json"
FIG_ALG = ROOT / "docs" / "report" / "figures" / "algorithms"
FIG_LOD = ROOT / "docs" / "report" / "figures" / "lod"


def render(cmd: list[str], timeout: int = 300):
    p = subprocess.run([str(BIN)] + cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"render failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout[-4000:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--algorithms", default="", help="comma-separated names (default: all)")
    ap.add_argument("--skip-lodmap", action="store_true")
    args = ap.parse_args()
    wanted = {x.strip() for x in args.algorithms.split(",") if x.strip()}
    data = json.loads(COMP.read_text())
    FIG_ALG.mkdir(parents=True, exist_ok=True)
    FIG_LOD.mkdir(parents=True, exist_ok=True)
    for i, alg in enumerate(data["algorithms"], start=1):
        name = alg["name"]
        if wanted and name not in wanted:
            continue
        asset = ROOT / "assets" / "algorithms" / f"{name}.sdfc"
        lods = len(alg.get("perLod") or [0])
        finest = lods - 1
        common = ["--asset", str(asset), "--width", "640", "--height", "480",
                  "--material", "neutral", "--sky", "photosphere", "--eval-effort", "1", "--settle", "1"]
        overlay = ""
        if name == "neural_evolutionary_skeleton_lod_mimic":
            ov = ROOT / "models" / "rabbit_neural_evolutionary_skeleton_lod_mimic" / "skeleton.overlay"
            if ov.exists():
                overlay = str(ov)
        if overlay:
            common += ["--skeleton-overlay", overlay]
        print(f"[{i}/{len(data['algorithms'])}] {name}: basic result + {lods} LOD view(s) ...", flush=True)
        render(["render"] + common + ["--out", str(FIG_ALG / f"{name}_render.png"),
                                      "--lod", "manual", "--manual-lod", str(finest)])
        for lod in range(lods):
            render(["render"] + common + ["--out", str(FIG_LOD / f"{name}_lod{lod}.png"),
                                          "--lod", "manual", "--manual-lod", str(lod)])
        if not args.skip_lodmap:
            lodmap_cmd = [c for i, c in enumerate(common) if not (overlay and i >= len(common) - 2)]
            render(["render"] + lodmap_cmd + ["--out", str(FIG_ALG / f"{name}_lodmap.png"),
                                              "--debug", "5", "--lod", "auto", "--target-px", "1.0"])
    print("basic views refreshed.")


if __name__ == "__main__":
    main()
