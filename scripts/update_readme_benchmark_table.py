#!/usr/bin/env python3
"""Refresh the algorithm comparison table in README.md from comparison.json.

Only numeric cells (LODs, core payload, ratio, surface RMS/max, normal mean,
finest ray time) are updated; the algorithm description cell is preserved.
"""
from __future__ import annotations
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMP = ROOT / "assets" / "algorithms" / "comparison.json"
README = ROOT / "README.md"
ORDER = [
    "none", "uniform16", "deflate16", "narrowband", "wavelet", "recursive",
    "self_optimizing", "symbol", "analytical", "hybrid", "predictive",
    "block_transform", "gpu_texture", "lifting_wavelet", "tensor_train",
    "adaptive", "neural_evolutionary", "neural_lod_mimic",
    "neural_lod_mimic_normal", "neural_lod_mimic_lipschitz",
    "neural_lod_mimic_lipschitz_interp", "neural_evolutionary_lod_mimic",
    "neural_evolutionary_mixed_lod_mimic",
    "neural_evolutionary_skeleton_lod_mimic",
    "xdf",
]

def core_text(a: dict, old: str) -> str:
    stored = a["coreBytes"] / 1024.0
    runtime = a.get("runtimeFieldBytes", a["coreBytes"]) / 1024.0
    if "stored /" in old:
        return f"{stored:.1f} KB stored / {runtime:.1f} KB runtime"
    if "stored/runtime" in old:
        return f"{stored:.1f} KB stored/runtime"
    return f"{stored:.1f} KB"

def main() -> None:
    data = json.loads(COMP.read_text())
    by = {a["name"]: a for a in data["algorithms"]}
    lines = README.read_text().splitlines()
    missing = []
    seen = set()
    for i, line in enumerate(lines):
        m = re.match(r"^\| `([^`]+)` \| (.*) \| (\d+) \| (.*) \| ([\d.]+)× \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)° \| ([\d.]+) \|$", line)
        if not m:
            continue
        name, desc, _lods, old_core, *_ = m.groups()
        if name not in by:
            continue
        a = by[name]
        new_line = (
            f"| `{name}` | {desc} | {int(a['lods'])} | {core_text(a, old_core)} | "
            f"{float(a['ratioVsGrid']):.2f}× | {float(a['surfaceRms']):.6f} | "
            f"{float(a['surfaceMax']):.6f} | {float(a['normalMeanDeg']):.2f}° | "
            f"{float(a['finestRayMs']):.2f} |"
        )
        lines[i] = new_line
        seen.add(name)
    missing = [n for n in ORDER if n not in seen]
    README.write_text("\n".join(lines) + ("\n" if README.read_text().endswith("\n") else ""))
    print(f"updated README table rows: {len(seen)}; missing: {missing}")

if __name__ == "__main__":
    main()
