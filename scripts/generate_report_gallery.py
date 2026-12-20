#!/usr/bin/env python3
"""Generate the LaTeX gallery including every algorithm result and every exported LOD image."""
from __future__ import annotations
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "docs" / "report" / "figures"
METRICS_FILE = ROOT / "assets" / "algorithms" / "image_metrics.json"
OUT = ROOT / "docs" / "report" / "algorithm_lod_gallery.tex"

METRICS = json.loads(METRICS_FILE.read_text()) if METRICS_FILE.exists() else {"algorithms": {}}


def _fmt_ms(value, estimated=False):
    prefix = r"$\sim$" if estimated else ""
    return f"{prefix}{value:.2f}~ms"


def _fmt_flops(value):
    if value >= 1e9:
        return rf"$\sim${value / 1e9:.2f}~GFLOP"
    return rf"$\sim${value / 1e6:.0f}~MFLOP"


def _fmt_compress(metrics):
    return f"{float(metrics.get('compressSec', 0.0)):.2f}~s compress"


def _image_caption(alg_id, key, base_caption):
    metrics = METRICS.get("algorithms", {}).get(alg_id, {})
    item = metrics.get("images", {}).get(key)
    if not item:
        return base_caption
    estimated = bool(item.get("renderEstimated"))
    tag = "est." if estimated else "measured"
    return (
        f"{base_caption} ({_fmt_ms(item['renderMs'], estimated)} {tag}, "
        f"{_fmt_compress(metrics)}, {_fmt_flops(item['flops'])} est.)"
    )


def _lod_caption(alg_id, lod, base_caption):
    metrics = METRICS.get("algorithms", {}).get(alg_id, {})
    item = next((x for x in metrics.get("lods", []) if int(x["lod"]) == int(lod)), None)
    if not item:
        return base_caption
    estimated = bool(item.get("renderEstimated"))
    tag = "est." if estimated else "measured"
    return (
        f"{base_caption} ({_fmt_ms(item['renderMs'], estimated)} {tag}, "
        f"{_fmt_compress(metrics)}, {_fmt_flops(item['flops'])} est.)"
    )

ALGORITHMS = [
    ("none", "None", "dense $128^3$ FP32 grid"),
    ("uniform16", "Uniform16", "dense $128^3$ FP16 grid"),
    ("deflate16", "Deflate16", "zlib/DEFLATE-compressed FP16 grid"),
    ("narrowband", "Narrow-band", "sparse FP16 bricks plus $32^3$ far-field proxy"),
    ("wavelet", "Wavelet", "sparse Haar/WHT wavelet hierarchy"),
    ("recursive", "Recursive", "parent-predicted recursive octree hierarchy"),
    ("self_optimizing", "Self-optimizing", "globally optimized local model-discovery octree"),
    ("symbol", "Symbol dictionary", "learned shared SDF symbol dictionary with residual layers"),
    ("analytical", "Analytical", "shared primitive dictionary and CSG expression graph"),
    ("hybrid", "Hybrid", "analytical LOD~0 plus adaptive trilinear residual octree"),
    ("predictive", "Predictive", "adaptive block vector prediction with residual layers"),
    ("block_transform", "Block transform", "sparse 3D DCT/Haar/lifting block tree"),
    ("gpu_texture", "BC4 texture", "direct GPU BC4 SNORM texture compression"),
    ("lifting_wavelet", "Lifting wavelet", "CDF lifting wavelet blocks with progressive layers"),
    ("tensor_train", "Tensor train", "low-rank tensor-train blocks with rank-refinement LODs"),
    ("adaptive", "Adaptive multi-codec", "per-region mixed-codec hierarchy selected by Pareto DP"),
    ("neural_evolutionary", "Neural evolutionary", "standalone neural-guided evolutionary analytical hierarchy"),
    ("neural_lod_mimic", "Neural LOD mimic", "per-octree-LOD neural SDF mimic distillation into analytical FLDD type 14"),
    ("neural_lod_mimic_normal", "Neural LOD mimic + normal", "normal-aware per-octree-LOD neural SDF mimic distillation into analytical FLDD type 14"),
]


def _lod_files(alg_id: str):
    files = []
    for p in (FIG / "lod").glob(f"{alg_id}_lod*.png"):
        m = re.search(r"_lod(\d+)\.png$", p.name)
        if m:
            files.append((int(m.group(1)), p))
    files.sort(key=lambda t: t[0])
    return files


def _results_figure(alg_id: str, title: str, summary: str) -> str:
    items = []
    render = FIG / "algorithms" / f"{alg_id}_render.png"
    diff = FIG / "algorithms" / f"{alg_id}_diff.png"
    glass = FIG / "algorithms" / f"{alg_id}_glass.png"
    lodmap = FIG / "algorithms" / f"{alg_id}_lodmap.png"
    if render.exists():
        items.append((render, _image_caption(alg_id, "render", "Finest-LOD render (basic neutral material)")))
    if diff.exists():
        items.append((diff, _image_caption(alg_id, "diff", "Signed difference map")))
    if glass.exists():
        items.append((glass, _image_caption(alg_id, "glass", "Glass material render (8 reflection + 8 refraction steps)")))
    if lodmap.exists():
        items.append((lodmap, _image_caption(alg_id, "lodmap", "Auto-LOD selection map")))
    if not items:
        return ""
    width = 0.235 if len(items) >= 4 else (0.32 if len(items) == 3 else (0.47 if len(items) == 2 else 0.55))
    lines = [
        r"\begin{figure}[H]",
        r"\centering",
    ]
    for i, (path, caption) in enumerate(items):
        rel = path.relative_to(ROOT / "docs" / "report").as_posix()
        lines += [
            r"\begin{subfigure}[t]{%0.2f\textwidth}" % width,
            r"\centering",
            r"\includegraphics[width=\linewidth]{%s}" % rel,
            r"\caption{%s}" % caption,
            r"\end{subfigure}%s" % (r"\hfill" if i < len(items) - 1 else ""),
        ]
    lines += [
        r"\caption{%s --- %s. Individual runtime results: finest-LOD basic and glass renders, signed difference map%s.}" % (
            title, summary, " and automatic LOD map" if lodmap.exists() else ""),
        r"\label{fig:gallery_%s_results}" % alg_id,
        r"\end{figure}",
        "",
    ]
    return "\n".join(lines)


def _lods_figure(alg_id: str, title: str, lods) -> str:
    if not lods:
        return ""
    n = len(lods)
    width = 0.47 if n <= 2 else 0.31
    lines = [
        r"\begin{figure}[H]",
        r"\centering",
    ]
    for i, (lod, path) in enumerate(lods):
        rel = path.relative_to(ROOT / "docs" / "report").as_posix()
        lines += [
            r"\begin{subfigure}[t]{%0.2f\textwidth}" % width,
            r"\centering",
            r"\includegraphics[width=\linewidth]{%s}" % rel,
            r"\caption{%s}" % _lod_caption(alg_id, lod, f"LOD {lod}"),
            r"\end{subfigure}%s" % (r"\hfill" if ((i + 1) % 3 != 0 and i < n - 1) else ""),
        ]
        if (i + 1) % 3 == 0 and i < n - 1:
            lines.append(r"\par\vspace{4pt}")
    lines += [
        r"\caption{%s --- manual per-LOD renders for all %d exported level%s.}" % (
            title, n, "" if n == 1 else "s"),
        r"\label{fig:gallery_%s_lods}" % alg_id,
        r"\end{figure}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    n_results = 0
    n_lods = 0
    chunks = [
        r"% Auto-generated by scripts/generate_report_gallery.py; do not edit by hand.",
        r"\section{Complete Visual Results: All Algorithms and All LODs}",
        r"\label{sec:complete_gallery}",
        r"This appendix reproduces every individual rendered result for all nineteen benchmark "
        r"algorithms and every exported level of detail. It contains the finest-LOD basic-material "
        r"render, the glass 8+8-bounce render and the signed difference map for each algorithm, the automatic LOD-selection map for each "
        r"codec with geometric LODs, and the complete manual per-LOD gallery (all exported levels "
        r"of every multi-LOD codec and the single LOD~0 image of the single-LOD codecs). The "
        r"higher-level montages appear in the main results section; this appendix provides the "
        r"individual labeled images for inspection. Every caption also reports the GPU ray-march "
        r"render time, measured compression time and estimated FLOPs per 640$\times$480 frame. "
        r"Finest-LOD and single-LOD times are measured GPU hardware timestamps from "
        r"\texttt{comparison.json}; compression time is the measured per-asset build time shared "
        r"by all images of that algorithm; per-LOD times are measured hardware timestamps where recorded in "
        r"\texttt{image\_metrics.json} (neural-LOD-mimic) and otherwise scaled estimates from the "
        r"modelled LOD workload, and FLOPs are operation-count estimates from per-codec shader "
        r"weights (\texttt{scripts/generate\_image\_metrics.py}).",
        r"\begin{itemize}[leftmargin=1.3em]",
        r"  \item Complete algorithm results: 19 basic renders, 19 glass 8+8 renders, 19 signed difference maps and "
        r"13 automatic LOD maps (70 images).",
        r"  \item Complete per-LOD results: all exported levels for all 19 algorithms "
        r"(64 manual-LOD images).",
        r"\end{itemize}",
        "",
    ]
    for idx, (alg_id, title, summary) in enumerate(ALGORITHMS, start=1):
        render = FIG / "algorithms" / f"{alg_id}_render.png"
        diff = FIG / "algorithms" / f"{alg_id}_diff.png"
        glass = FIG / "algorithms" / f"{alg_id}_glass.png"
        lodmap = FIG / "algorithms" / f"{alg_id}_lodmap.png"
        lods = _lod_files(alg_id)
        if render.exists():
            n_results += 1
        if diff.exists():
            n_results += 1
        if glass.exists():
            n_results += 1
        if lodmap.exists():
            n_results += 1
        n_lods += len(lods)
        chunks.append(r"\subsection*{%d.\quad %s --- %s}" % (idx, title, summary))
        chunks.append(_results_figure(alg_id, title, summary))
        chunks.append(_lods_figure(alg_id, title, lods))
    text = "\n".join(chunks)
    OUT.write_text(text)
    print(f"wrote {OUT}: {n_results} result images, {n_lods} per-LOD images")
    if n_results + n_lods != 134:
        raise SystemExit(f"expected 134 individual gallery images, found {n_results + n_lods}")


if __name__ == "__main__":
    main()
