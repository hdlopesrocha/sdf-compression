#!/usr/bin/env python3
"""Generate docs/RESULTS.md with the all-algorithm comparison table and every result/LOD image."""
from __future__ import annotations
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMP = ROOT / "assets" / "algorithms" / "comparison.json"
METRICS = ROOT / "assets" / "algorithms" / "image_metrics.json"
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
    "neural_lod_mimic": "Neural LOD mimic — per-octree-LOD neural SDF distillation",
    "neural_lod_mimic_normal": "Neural LOD mimic + normal — normal-aware per-octree-LOD neural SDF distillation",
}
ORDER = ["none", "uniform16", "deflate16", "narrowband", "wavelet", "recursive",
         "self_optimizing", "symbol", "analytical", "hybrid", "predictive",
         "block_transform", "gpu_texture", "lifting_wavelet", "tensor_train",
         "adaptive", "neural_evolutionary", "neural_lod_mimic", "neural_lod_mimic_normal"]


def _lods(alg):
    found = []
    for p in (FIG / "lod").glob(f"{alg}_lod*.png"):
        m = re.search(r"_lod(\d+)\.png$", p.name)
        if m:
            found.append((int(m.group(1)), p))
    return sorted(found, key=lambda t: t[0])


def _flops(v):
    if v >= 1e9:
        return f"~{v / 1e9:.2f} GFLOP"
    return f"~{v / 1e6:.0f} MFLOP"


def _ms(v, estimated=False):
    return f"{'~' if estimated else ''}{v:.2f} ms"


def main() -> None:
    data = json.load(open(COMP))
    metrics = json.load(open(METRICS)) if METRICS.exists() else {"algorithms": {}}
    by_name = {a["name"]: a for a in data.get("algorithms", [])}
    metric_by_name = metrics.get("algorithms", {})
    lines = [
        "# SDF Compression — Complete Results: All Algorithms and All LODs",
        "",
        "This page is the direct visual results index for the benchmark: it contains the comparison "
        "table for all 19 algorithms, every algorithm's basic and glass 8+8 renders, signed difference map and auto-LOD "
        "map, and **all 64 exported LOD screenshots** for all algorithms with their measured metrics. "
        "Every image also reports its GPU ray-march render time, measured compression time and estimated FLOPs per 640×480 frame.",
        "",
        f"- **Single consolidated PDF report:** [`report/technical_report.pdf`](report/technical_report.pdf) (162 pages, compact 4.7 MB; includes all specialist reports and the full 134-image gallery)",
        "- **Full benchmark tables:** [`ALGORITHM_BENCHMARK.md`](ALGORITHM_BENCHMARK.md) · source [`../assets/algorithms/comparison.json`](../assets/algorithms/comparison.json)",
        "- **Live showcase:** <https://hdlopesrocha.github.io/sdf-compression/>",
        "",
        "## Comparison of all 19 algorithms (finest LOD)",
        "",
        "| Algorithm | Description | Core KB | × vs grid | Surface RMS | Surface max | Normal° | IoU | LODs | Finest ray | Glass 8+8 ray | Compress s | Est. FLOPs/frame | Thresholds |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    total_lods = 0
    for name in ORDER:
        a = by_name.get(name)
        if not a:
            continue
        ok = "SATISFIED" if a.get("thresholdSatisfied") else "UNSATISFIED"
        m = metric_by_name.get(name, {})
        finest = m.get("finest", {})
        lines.append(
            f"| `{name}` | {LABELS.get(name, name)} | {float(a.get('coreBytes',0))/1024:.1f} | "
            f"{float(a.get('ratioVsGrid',0)):.2f}× | {float(a.get('surfaceRms',0)):.6f} | "
            f"{float(a.get('surfaceMax',0)):.6f} | {float(a.get('normalMeanDeg',0)):.2f} | "
            f"{float(a.get('iou',0)):.4f} | {int(a.get('lods',0))} | "
            f"{_ms(float(a.get('finestRayMs',0)))} | "
            f"{_ms(float((a.get('glass') or {}).get('renderMs', 0)))} | "
            f"{float(a.get('compressSec',0)):.2f} s | "
            f"{_flops(int(finest.get('flops',0)))} | {ok} |")
    lines += ["", "## Every algorithm: results and all LOD screenshots", ""]
    for name in ORDER:
        a = by_name.get(name)
        if not a:
            continue
        lods = _lods(name)
        per_lod = {int(x.get("lod", -1)): x for x in (a.get("perLod") or [])}
        total_lods += len(lods)
        m_all = metric_by_name.get(name, {})
        imgs = m_all.get("images", {})
        lod_metrics = {int(x["lod"]): x for x in m_all.get("lods", [])}
        compress_s = float(m_all.get("compressSec", a.get("compressSec", 0.0)))
        lines += [
            f"### `{name}` — {LABELS.get(name, name)}",
            "",
            f"Core payload **{float(a.get('coreBytes',0))/1024:.1f} KB** ({float(a.get('ratioVsGrid',0)):.2f}× vs grid) · "
            f"surface RMS **{float(a.get('surfaceRms',0)):.6f}** · surface max **{float(a.get('surfaceMax',0)):.6f}** · "
            f"normal mean **{float(a.get('normalMeanDeg',0)):.2f}°** · IoU **{float(a.get('iou',0)):.4f}** · "
            f"compression time **{compress_s:.2f} s** · "
            f"**{len(lods)} exported LOD{'s' if len(lods)!=1 else ''}**.",
            "",
            "| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |",
            "|---|---|---|---|",
        ]
        render = f"report/figures/algorithms/{name}_render.png"
        diff = f"report/figures/algorithms/{name}_diff.png"
        lodmap = f"report/figures/algorithms/{name}_lodmap.png"
        glass = f"report/figures/algorithms/{name}_glass.png"
        has_map = (FIG / "algorithms" / f"{name}_lodmap.png").exists()
        def cap(key):
            x = imgs.get(key)
            if not x: return ""
            return f"{_ms(x['renderMs'], x.get('renderEstimated', False))} render · {compress_s:.2f} s compress · {_flops(x['flops'])} est."
        lines.append(
            f"| ![render]({render})<br>{cap('render')} | ![difference]({diff})<br>{cap('diff')} | "
            + (f"![LOD map]({lodmap})<br>{cap('lodmap')} |" if has_map else "— |")
            + f"![glass]({glass})<br>{cap('glass')} |")
        lines += [
            "",
            "| LOD | Render | Render time | Compression time | Est. FLOPs | Surface RMS | Surface max | Normal° | IoU |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for lod, path in lods:
            m = per_lod.get(lod, {})
            lm = lod_metrics.get(lod, {})
            rel = path.relative_to(ROOT / "docs").as_posix()
            lines.append(
                f"| {lod} | ![LOD {lod}]({rel}) | "
                f"{_ms(lm.get('renderMs', 0), lm.get('renderEstimated', False))} | "
                f"{float(lm.get('compressSec', compress_s)):.2f} s | "
                f"{_flops(lm.get('flops', 0))} | "
                f"{float(m.get('surfaceRms', a.get('surfaceRms', 0))):.6f} | "
                f"{float(m.get('surfaceMax', a.get('surfaceMax', 0))):.6f} | "
                f"{float(m.get('normalMeanDeg', a.get('normalMeanDeg', 0))):.2f} | "
                f"{float(m.get('iou', a.get('iou', 0))):.4f} |")
        lines.append("")
    lines += [
        "## Totals",
        "",
        f"- **19 algorithms** compared on the same `rabbit.obj` mesh and GPU validation pipeline",
        f"- **{total_lods} exported LOD screenshots** included above",
        "- **19 basic renders + 19 glass 8+8 renders + 19 signed difference maps + 13 auto-LOD maps + 64 per-LOD renders = 134 individual images** also embedded in the consolidated report appendix",
        "",
        "## Cost model notes",
        "",
        "- **Render time:** finest-LOD basic ray-march times are measured GPU hardware timestamps from `assets/algorithms/comparison.json` (640×480, camera distance 2.2, primary rays, best of three 5-frame batches). Glass 8+8 render times are measured with material=glass, reflectionSteps=8, refractionSteps=8, photosphere sky and effort 2 on the same protocol. Difference maps reuse the same finest-LOD ray-march pass. Auto-LOD map times use measured 640×480 values where available (`neural_lod_mimic`, `neural_lod_mimic_normal`) and otherwise scale the measured 480×360 auto-LOD time to 640×480 by pixel count. Manual-LOD times are measured for both Neural LOD Mimic variants and otherwise estimated by scaling the measured finest-LOD time by the modelled LOD workload ratio; single-LOD images and finest levels report measured values.",
        "- **Compression time:** measured wall-clock time to build each compressed `.sdfc` asset (reference preprocessing, compression/fitting and validation) from `assets/algorithms/comparison.json`; shared by all images and LOD levels of that algorithm.",
        "- **Estimated FLOPs:** 307,200 pixels × modelled operations per pixel: `avgSteps + 4×hitRate + hitRate×fallbackHitFrac` field evaluations per pixel weighted by per-codec shader operation counts (dense/cache trilinear lookup, sparse wavelet levels, expression graph, measured octree traversal/model/residual counts, BC4 direct decode). These are relative operation-count estimates, not hardware performance counters. Generated by `scripts/generate_image_metrics.py` into `assets/algorithms/image_metrics.json`.",
        "",
    ]
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT}: {total_lods} per-LOD images, {len(by_name)} algorithms")


if __name__ == "__main__":
    main()
