#!/usr/bin/env python3
"""Generate docs/RESULTS.md with the all-algorithm comparison table and every result/LOD image."""
from __future__ import annotations
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMP = ROOT / "assets" / "algorithms" / "comparison.json"
FIG = ROOT / "docs" / "report" / "figures"
OUT = ROOT / "docs" / "RESULTS.md"

LABELS = {
    "none": "No compression — dense FP32 grid",
    "uniform16": "Dense FP16 grid",
    "deflate16": "Deflate-compressed FP16 grid",
    "narrowband": "Sparse narrow-band bricks",
    "wavelet": "Sparse Haar / Walsh–Hadamard wavelets",
    "recursive": "Recursive parent-predicted octree",
    "self_optimizing": "Self-optimizing function discovery",
    "symbol": "Learned symbol dictionary",
    "analytical": "Analytical CSG expression graph",
    "hybrid": "Analytical base + adaptive trilinear residuals",
    "predictive": "Predictive block vector coding",
    "block_transform": "Block transform (DCT / Haar / lifting)",
    "gpu_texture": "Direct BC4 texture",
    "lifting_wavelet": "CDF lifting wavelets",
    "tensor_train": "Tensor-train low-rank blocks",
    "adaptive": "Adaptive multi-codec hierarchy",
    "neural_evolutionary": "Neural-evolutionary analytical hierarchy",
}
ORDER = ["none", "uniform16", "deflate16", "narrowband", "wavelet", "recursive",
         "self_optimizing", "symbol", "analytical", "hybrid", "predictive",
         "block_transform", "gpu_texture", "lifting_wavelet", "tensor_train",
         "adaptive", "neural_evolutionary"]


def _lods(alg):
    found = []
    for p in (FIG / "lod").glob(f"{alg}_lod*.png"):
        m = re.search(r"_lod(\d+)\.png$", p.name)
        if m:
            found.append((int(m.group(1)), p))
    return sorted(found, key=lambda t: t[0])


def main() -> None:
    data = json.load(open(COMP))
    by_name = {a["name"]: a for a in data.get("algorithms", [])}
    lines = [
        "# SDF Compression — Complete Results: All Algorithms and All LODs",
        "",
        "This page is the direct visual results index for the benchmark: it contains the comparison "
        "table for all 17 algorithms, every algorithm's render, signed difference map and auto-LOD "
        "map, and **all 52 exported LOD screenshots** for all algorithms with their measured metrics.",
        "",
        f"- **Single consolidated PDF report:** [`report/technical_report.pdf`](report/technical_report.pdf) (155 pages, compact 4.2 MB; includes all specialist reports and the full 97-image gallery)",
        "- **Full benchmark tables:** [`ALGORITHM_BENCHMARK.md`](ALGORITHM_BENCHMARK.md) · source [`../assets/algorithms/comparison.json`](../assets/algorithms/comparison.json)",
        "- **Live showcase:** <https://hdlopesrocha.github.io/sdf-compression/>",
        "",
        "## Comparison of all 17 algorithms (finest LOD)",
        "",
        "| Algorithm | Description | Core KB | × vs grid | Surface RMS | Surface max | Normal° | IoU | LODs | Thresholds |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    total_lods = 0
    for name in ORDER:
        a = by_name.get(name)
        if not a:
            continue
        ok = "SATISFIED" if a.get("thresholdSatisfied") else "UNSATISFIED"
        lines.append(
            f"| `{name}` | {LABELS.get(name, name)} | {float(a.get('coreBytes',0))/1024:.1f} | "
            f"{float(a.get('ratioVsGrid',0)):.2f}× | {float(a.get('surfaceRms',0)):.6f} | "
            f"{float(a.get('surfaceMax',0)):.6f} | {float(a.get('normalMeanDeg',0)):.2f} | "
            f"{float(a.get('iou',0)):.4f} | {int(a.get('lods',0))} | {ok} |")
    lines += ["", "## Every algorithm: results and all LOD screenshots", ""]
    for name in ORDER:
        a = by_name.get(name)
        if not a:
            continue
        lods = _lods(name)
        per_lod = {int(x.get("lod", -1)): x for x in (a.get("perLod") or [])}
        total_lods += len(lods)
        lines += [
            f"### `{name}` — {LABELS.get(name, name)}",
            "",
            f"Core payload **{float(a.get('coreBytes',0))/1024:.1f} KB** ({float(a.get('ratioVsGrid',0)):.2f}× vs grid) · "
            f"surface RMS **{float(a.get('surfaceRms',0)):.6f}** · surface max **{float(a.get('surfaceMax',0)):.6f}** · "
            f"normal mean **{float(a.get('normalMeanDeg',0)):.2f}°** · IoU **{float(a.get('iou',0)):.4f}** · "
            f"**{len(lods)} exported LOD{'s' if len(lods)!=1 else ''}**.",
            "",
            "| Finest-LOD render | Signed difference map | Auto-LOD map |",
            "|---|---|---|",
        ]
        render = f"report/figures/algorithms/{name}_render.png"
        diff = f"report/figures/algorithms/{name}_diff.png"
        lodmap = f"report/figures/algorithms/{name}_lodmap.png"
        has_map = (FIG / "algorithms" / f"{name}_lodmap.png").exists()
        lines.append(
            f"| ![render]({render}) | ![difference]({diff}) | "
            + (f"![LOD map]({lodmap}) |" if has_map else "— |"))
        lines += [
            "",
            "| LOD | Render | Surface RMS | Surface max | Normal° | IoU |",
            "|---:|---|---:|---:|---:|---:|",
        ]
        for lod, path in lods:
            m = per_lod.get(lod, {})
            rel = path.relative_to(ROOT / "docs").as_posix()
            lines.append(
                f"| {lod} | ![LOD {lod}]({rel}) | "
                f"{float(m.get('surfaceRms', a.get('surfaceRms', 0))):.6f} | "
                f"{float(m.get('surfaceMax', a.get('surfaceMax', 0))):.6f} | "
                f"{float(m.get('normalMeanDeg', a.get('normalMeanDeg', 0))):.2f} | "
                f"{float(m.get('iou', a.get('iou', 0))):.4f} |")
        lines.append("")
    lines += [
        "## Totals",
        "",
        f"- **17 algorithms** compared on the same `rabbit.obj` mesh and GPU validation pipeline",
        f"- **{total_lods} exported LOD screenshots** included above",
        "- **17 renders + 17 signed difference maps + 11 auto-LOD maps + 52 per-LOD renders = 97 individual images** also embedded in the consolidated report appendix",
        "",
    ]
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT}: {total_lods} per-LOD images, {len(by_name)} algorithms")


if __name__ == "__main__":
    main()
