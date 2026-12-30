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

def _lod_variant_path(alg_id, lod, lods, key):
    finest = lods[-1][0] if lods else lod
    if key == "diff":
        if int(lod) == int(finest):
            return FIG / "algorithms" / f"{alg_id}_diff.png"
        return FIG / "lod" / f"{alg_id}_lod{lod}_diff.png"
    if key == "glass":
        if int(lod) == int(finest):
            return FIG / "algorithms" / f"{alg_id}_glass.png"
        return FIG / "lod" / f"{alg_id}_lod{lod}_glass.png"
    return FIG / "lod" / f"{alg_id}_lod{lod}.png"


def _lod_variant_caption(alg_id, lod, key, base_caption):
    metrics = METRICS.get("algorithms", {}).get(alg_id, {})
    item = next((x for x in metrics.get("lods", []) if int(x["lod"]) == int(lod)), None)
    variant = item.get(key) if item else None
    if not variant and item is not None:
        variant = metrics.get("images", {}).get(key) if int(lod) == max(
            (int(x["lod"]) for x in metrics.get("lods", [])), default=-1
        ) else None
    if not variant:
        return base_caption
    estimated = bool(variant.get("renderEstimated"))
    tag = "est." if estimated else "measured"
    return (
        f"{base_caption} ({_fmt_ms(variant['renderMs'], estimated)} {tag}, "
        f"{_fmt_compress(metrics)}, {_fmt_flops(variant['flops'])} est.)"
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
    ("neural_lod_mimic_lipschitz", "Neural LOD mimic + normal + Lipschitz", "1-Lipschitz/eikonal-constrained normal-aware per-octree-LOD neural SDF mimic distillation with windowed analytical FLDD type 14"),
    ("neural_lod_mimic_lipschitz_interp", "Interpolation-aware Neural LOD mimic + normal + Lipschitz", "1-Lipschitz-constrained normal-aware per-octree-LOD neural SDF mimic with interpolation-optimized LOD cutoffs (0/2/3/4/5/6), smoothstep octree blending, adjacent-LOD linear interpolation blend loss and four-pass endpoint/interpolation refit in analytical FLDD type 14"),
    ("neural_evolutionary_lod_mimic", "Neural evolutionary + NLM (all NLM techniques)", "neural-evolutionary octree warm start + NLM multi-ellipsoid root distillation with normal-aware Lipschitz/eikonal per-LOD students, conservative root projection, smoothstep blending, six-pass interpolation-aware refit and descriptor lip in analytical FLDD type 14"),
    ("neural_evolutionary_mixed_lod_mimic", "Neural evolutionary + mixed-shape NLM", "neural-evolutionary octree warm start + mixed-shape LOD-0 root using all nine basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with optimized non-uniform scale and quaternion rotations, plus all NLM techniques in analytical FLDD type 14"),
    ("neural_evolutionary_skeleton_lod_mimic", "Neural evolutionary + rabbit-skeleton NLM", "neural-evolutionary octree warm start + detailed 69-joint/68-bone rabbit skeleton-anchored LOD-0 root (19-vertebra vertebral column, five rib pairs, rotated head and arms/legs, 25 shapes placed around bones using all nine basic SDF primitive types with scale and rotation) + all NLM techniques in analytical FLDD type 14, with skeleton overlay visualized in renders and videos"),
    ("xdf", "XDF (execution-aware predictive cells)", "paged Morton-ordered sparse octree with parent-predicted quantized sparse quadratic residuals, shared page scales, state-carrying bounded GPU traversal, analytic gradients and certified bounds (FLDD type 15)"),
]


def _lod_files(alg_id: str):
    files = []
    for p in (FIG / "lod").glob(f"{alg_id}_lod*.png"):
        m = re.search(r"(?:^|_)lod(\d+)\.png$", p.name)
        if m and p.name == f"{alg_id}_lod{m.group(1)}.png":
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
        r"\caption{%s --- %s. Individual runtime results: finest-LOD basic and glass 8+8 renders, signed difference map and automatic LOD map.}" % (
            title, summary),
        r"\label{fig:gallery_%s_results}" % alg_id,
        r"\end{figure}",
        "",
    ]
    return "\n".join(lines)


def _lods_figures(alg_id: str, title: str, lods, max_rows: int = 3):
    """Emit one figure per group of up to max_rows LODs so no float exceeds a page."""
    if not lods:
        return []
    groups = [lods[i:i + max_rows] for i in range(0, len(lods), max_rows)]
    figures = []
    for gi, group in enumerate(groups, start=1):
        lines = [
            r"\begin{figure}[H]",
            r"\centering",
        ]
        for li, (lod, _path) in enumerate(group):
            variants = [
                ("render", _lod_variant_path(alg_id, lod, lods, "render"), f"LOD {lod} · basic render"),
                ("diff", _lod_variant_path(alg_id, lod, lods, "diff"), f"LOD {lod} · difference map"),
                ("glass", _lod_variant_path(alg_id, lod, lods, "glass"), f"LOD {lod} · glass 8+8"),
            ]
            for vi, (key, path, base) in enumerate(variants):
                if not path.exists():
                    continue
                rel = path.relative_to(ROOT / "docs" / "report").as_posix()
                caption = (
                    _lod_caption(alg_id, lod, base) if key == "render"
                    else _lod_variant_caption(alg_id, lod, key, base)
                )
                lines += [
                    r"\begin{subfigure}[t]{0.32\textwidth}",
                    r"\centering",
                    r"\includegraphics[width=\linewidth]{%s}" % rel,
                    r"\caption{%s}" % caption,
                    r"\end{subfigure}%s" % (r"\hfill" if vi < len(variants) - 1 else ""),
                ]
            if li < len(group) - 1:
                lines.append(r"\par\vspace{4pt}")
        part_note = ""
        if len(groups) > 1:
            part_note = f" (part {gi} of {len(groups)}: LOD {group[0][0]}--{group[-1][0]})"
        label = f"fig:gallery_{alg_id}_lods" + (f"_part{gi}" if gi > 1 else "")
        lines += [
            r"\caption{%s --- manual per-LOD renders for all %d exported level%s: basic neutral render, reference difference map and glass 8+8 render at each level%s.}" % (
                title, len(lods), "" if len(lods) == 1 else "s", part_note),
            r"\label{%s}" % label,
            r"\end{figure}",
            "",
        ]
        figures.append("\n".join(lines))
    return figures


def main() -> None:
    n_results = 0
    n_lods = 0
    n_alg = len(ALGORITHMS)
    total_levels = sum(len(_lod_files(alg_id)) for alg_id, _, _ in ALGORITHMS)
    expected_results = 4 * n_alg
    expected_lod_views = 3 * total_levels
    expected_total = expected_results + expected_lod_views
    chunks = [
        r"% Auto-generated by scripts/generate_report_gallery.py; do not edit by hand.",
        r"\section{Complete Visual Results: All Algorithms and All LODs}",
        r"\label{sec:complete_gallery}",
        r"This appendix reproduces every individual rendered result for all benchmark "
        r"algorithms and every exported level of detail. It contains the finest-LOD basic-material "
        r"render, the glass 8+8-bounce render, the signed difference map and the automatic LOD-selection "
        r"map for every codec, followed by the complete manual per-LOD gallery (all exported levels "
        r"of every multi-LOD codec and the single LOD~0 of the single-LOD codecs) in basic, reference "
        r"difference and glass 8+8 views. The higher-level montages appear in the main results "
        r"section; this appendix provides the individual labeled images for inspection. Every caption "
        r"also reports the GPU ray-march render time, measured compression time and estimated FLOPs "
        r"per 640$\times$480 frame. Finest-LOD and single-LOD times are measured GPU hardware "
        r"timestamps from \texttt{comparison.json}; compression time is the measured per-asset build "
        r"time shared by all images of that algorithm; per-LOD basic, difference and glass times are "
        r"measured hardware timestamps where recorded in \texttt{image\_metrics.json} / "
        r"\texttt{lod\_variant\_metrics.json} and otherwise modelled estimates, and FLOPs are "
        r"operation-count estimates from per-codec shader weights "
        r"(\texttt{scripts/generate\_image\_metrics.py}).",
        r"\begin{itemize}[leftmargin=1.3em]",
        r"  \item Complete algorithm results: %d basic renders, %d glass 8+8 renders, %d signed difference maps and "
        r"%d automatic LOD maps (%d images)." % (n_alg, n_alg, n_alg, n_alg, expected_results),
        r"  \item Complete per-LOD results: all %d exported levels for all %d algorithms in basic render, "
        r"difference-map and glass 8+8 views (%d images)." % (total_levels, n_alg, expected_lod_views),
        r"  \item Total individual gallery images: %d." % expected_total,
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
        n_lods += len(lods) * 3
        chunks.append(r"\subsection*{%d.\quad %s --- %s}" % (idx, title, summary))
        chunks.append(_results_figure(alg_id, title, summary))
        for fig in _lods_figures(alg_id, title, lods):
            chunks.append(fig)
    text = "\n".join(chunks)
    OUT.write_text(text)
    print(f"wrote {OUT}: {n_results} result images, {n_lods} per-LOD variant images")
    if n_results != expected_results or n_results + n_lods != expected_total:
        raise SystemExit(f"expected {expected_results} result and {expected_lod_views} per-LOD images "
                         f"(total {expected_total}), found {n_results} result and {n_lods} per-LOD images")


if __name__ == "__main__":
    main()
