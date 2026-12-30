#!/usr/bin/env python3
"""Generate docs/RESULTS.md with the all-algorithm comparison table and every result/LOD image."""
from __future__ import annotations
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMP = ROOT / "assets" / "algorithms" / "comparison.json"
METRICS = ROOT / "assets" / "algorithms" / "image_metrics.json"
ANIM = ROOT / "assets" / "algorithms" / "lod_animation_metrics.json"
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
    "adaptive": "Adaptive 2.0 calibrated multi-objective hierarchy",
    "neural_evolutionary": "Neural-evolutionary analytical hierarchy",
    "neural_lod_mimic": "Neural LOD mimic — per-octree-LOD neural SDF distillation",
    "neural_lod_mimic_normal": "Neural LOD mimic + normal — normal-aware per-octree-LOD neural SDF distillation",
    "neural_lod_mimic_lipschitz": "Neural LOD mimic + normal + Lipschitz — 1-Lipschitz/eikonal-constrained normal-aware per-octree-LOD neural SDF distillation",
    "neural_lod_mimic_lipschitz_interp": "Interpolation-aware Neural LOD mimic + normal + Lipschitz — interpolation-optimized LOD cutoff schedule (0/2/3/4/5/6), smoothstep octree blending, coupled adjacent-LOD blend loss and four-pass endpoint/interpolation residual refit over 1-Lipschitz-constrained analytical FLDD type 14",
    "neural_evolutionary_lod_mimic": "Neural evolutionary + NLM — evolved octree warm start + NLM multi-ellipsoid root distillation with all NLM techniques (normal-aware Lipschitz/eikonal students, conservative root, smoothstep blending, six-pass interpolation-aware refit and descriptor lip) in FLDD type 14",
    "neural_evolutionary_mixed_lod_mimic": "Neural evolutionary + mixed-shape NLM — evolved octree warm start + mixed-shape LOD-0 root using all nine basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with optimized non-uniform scale and quaternion rotations + all NLM techniques in FLDD type 14",
    "neural_evolutionary_skeleton_lod_mimic": "Neural evolutionary + rabbit-skeleton NLM — evolved octree warm start + detailed 69-joint/68-bone rabbit skeleton-anchored LOD-0 root (19-vertebra vertebral column, five rib pairs, rotated head and arms/legs, 25 shapes placed around bones using all nine basic SDF primitive types with non-uniform scale and quaternion rotations) + all NLM techniques in FLDD type 14; skeleton overlay shown in renders/videos",
    "xdf": "XDF — paged execution-aware predictive cell hierarchy: Morton-ordered cells, page-shared quantized sparse quadratic residuals, state-carrying bounded GPU traversal, analytic gradients and certified bounds (FLDD type 15)",
}
ORDER = ["none", "uniform16", "deflate16", "narrowband", "wavelet", "recursive",
         "self_optimizing", "symbol", "analytical", "hybrid", "predictive",
         "block_transform", "gpu_texture", "lifting_wavelet", "tensor_train",
         "adaptive", "neural_evolutionary", "neural_lod_mimic", "neural_lod_mimic_normal", "neural_lod_mimic_lipschitz",
         "neural_lod_mimic_lipschitz_interp", "neural_evolutionary_lod_mimic",
         "neural_evolutionary_mixed_lod_mimic", "neural_evolutionary_skeleton_lod_mimic", "xdf"]


def _lods(alg):
    found = []
    for p in (FIG / "lod").glob(f"{alg}_lod*.png"):
        m = re.search(r"(?:^|_)lod(\d+)\.png$", p.name)
        if m and p.name == f"{alg}_lod{m.group(1)}.png":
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
    anim_data = json.load(open(ANIM)) if ANIM.exists() else {"algorithms": {}}
    anim_by_name = anim_data.get("algorithms", {})
    by_name = {a["name"]: a for a in data.get("algorithms", [])}
    metric_by_name = metrics.get("algorithms", {})
    n_alg = len([n for n in ORDER if n in by_name])
    total_lods_all = sum(len(_lods(n)) for n in ORDER if n in by_name)
    n_result_images = 4 * n_alg
    n_lod_images = 3 * total_lods_all
    n_gallery = n_result_images + n_lod_images
    def anim_materials(entry):
        mats = entry.get("materials") if isinstance(entry.get("materials"), dict) else None
        if mats:
            return mats
        return {"basic": entry}
    n_videos = sum(len(anim_materials(anim_by_name[n])) for n in ORDER if n in anim_by_name)
    n_basic_videos = sum(1 for n in ORDER if n in anim_by_name and "basic" in anim_materials(anim_by_name[n]))
    n_glass_videos = sum(1 for n in ORDER if n in anim_by_name and "glass" in anim_materials(anim_by_name[n]))
    total_video_kb = sum(
        float(mat.get("videoKB", 0.0))
        for n in ORDER if n in anim_by_name
        for mat in anim_materials(anim_by_name[n]).values()
    )
    lines = [
        "# SDF Compression — Complete Results: All Algorithms and All LODs",
        "",
        "This page is the direct visual results index for the benchmark: it contains the comparison "
        f"table for all {n_alg} algorithms, every algorithm's basic and glass 8+8 renders, signed difference map and auto-LOD "
        f"map, and **all {total_lods_all} exported LODs** across basic render, difference-map and glass 8+8 views with their measured metrics. "
        "Every image also reports its GPU ray-march render time, measured compression time and estimated FLOPs per 640×480 frame. "
        f"It also links all {n_videos} continuous linear LOD interpolation MP4 animations ({n_basic_videos} Basic material + {n_glass_videos} Glass 8+8; seamless ping-pong loop L0→L1→…→Ln→L0, one second per transition).",
        "",
        f"- **Single unified PDF paper:** [`report/technical_report.pdf`](report/technical_report.pdf) (one title, abstract, table of contents and bibliography; all specialist designs/benchmarks integrated as internal sections plus the full {n_gallery}-image gallery)",
        f"- **Continuous LOD interpolation animations:** {n_videos} ping-pong MP4 videos ({n_basic_videos} Basic material + {n_glass_videos} Glass 8+8; field blend L0→L1→…→Ln→L0, 1 s per transition; {total_video_kb/1024:.1f} MB total) under [`web/media/animations/`](web/media/animations/) with storyboards [`report/figures/lod_animation_storyboard.png`](report/figures/lod_animation_storyboard.png) and [`report/figures/lod_animation_storyboard_glass.png`](report/figures/lod_animation_storyboard_glass.png)",
        "- **Full benchmark tables:** [`ALGORITHM_BENCHMARK.md`](ALGORITHM_BENCHMARK.md) · source [`../assets/algorithms/comparison.json`](../assets/algorithms/comparison.json)",
        "- **Live showcase:** <https://hdlopesrocha.github.io/sdf-compression/>",
        "",
        f"## Comparison of all {n_alg} algorithms (finest LOD)",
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
    lines += [
        "",
        "## Continuous LOD interpolation animations (MP4, Basic + Glass 8+8)",
        "",
        "Every algorithm is exported as H.264 MP4 loops in two materials by `sdfc animate`: **Basic material** (opaque neutral, primary rays, effort 1) and **Glass 8+8** (dielectric glass, 8 reflection + 8 refraction steps, photosphere sky, effort 2). Time in seconds blends adjacent LOD SDFs linearly — `L0 -> L1` in the first second, `L1 -> L2` in the second, ..., `Ln-1 -> Ln` — with one second per transition; multi-LOD clips are seamless ping-pong loops (`L0 -> Ln -> L0`) and single-LOD codecs export a static 1 s LOD 0 clip. The interpolated field itself is ray-marched (normals and shading evaluate the blended SDF, not a cross-fade of images). In the web viewer the video is the default view for each material, and clicking a LOD pauses at that LOD frame.",
        "",
    ]
    if anim_by_name:
        lines += [
            "| Algorithm | LODs | Timeline | Clip | Resolution / fps | Frames | Basic material MP4 | Glass 8+8 MP4 |",
            "|---|---:|---|---:|---|---:|---|---|",
        ]
        for name in ORDER:
            a = anim_by_name.get(name)
            if not a:
                continue
            mats = anim_materials(a)
            basic = mats.get("basic", a)
            glass = mats.get("glass")
            timeline = "static LOD 0" if a.get("singleLod") else f"{(int(a.get('lods', 1)) - 1)} × {float(a.get('transitionSec', 1.0)):.2f} s LOD blends"
            clip = "static 1 s" if a.get("singleLod") else f"{float(a.get('durationSec', 0)):.2f} s ping-pong"

            def mp4_cell(mat):
                if not mat:
                    return "—"
                vid = mat.get("video", f"media/animations/{name}_lod.mp4")
                rel_vid = "web/" + vid if vid.startswith("media/") else vid
                poster = mat.get("poster", f"media/lod/{name}_lod0.webp")
                return f"[MP4]({rel_vid}) · {float(mat.get('videoKB', 0)):.1f} KB · [poster](web/{poster})"

            lines.append(
                f"| `{name}` | {a.get('lods', 1)} | {timeline} | {clip} | "
                f"{a.get('width', 480)}×{a.get('height', 360)} @ {a.get('fps', 24)} fps | {a.get('frames', 0)} | "
                f"{mp4_cell(basic)} | {mp4_cell(glass)} |"
            )
        lines += [
            "",
            f"Total: {n_videos} MP4 animations ({n_basic_videos} Basic + {n_glass_videos} Glass 8+8), {total_video_kb:.1f} KB; rendered by `scripts/render_lod_animations.py` and measured in `lod_animation_metrics.json`.",
            "",
        ]
        for sb in ("lod_animation_storyboard.png", "lod_animation_storyboard_glass.png"):
            if (FIG / sb).exists():
                alt = "LOD interpolation storyboard (Basic material)" if "glass" not in sb else "LOD interpolation storyboard (Glass 8+8 material)"
                lines += [f"![{alt}](report/figures/{sb})", ""]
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
        ]
        aa = anim_by_name.get(name)
        if aa:
            mats = anim_materials(aa)
            parts = []
            for mk, label in (("basic", "Basic material"), ("glass", "Glass 8+8")):
                mat = mats.get(mk)
                if not mat:
                    continue
                vid = mat.get("video", f"media/animations/{name}_lod{'_glass' if mk == 'glass' else ''}.mp4")
                rel_vid = "web/" + vid if vid.startswith("media/") else vid
                parts.append(f"[{label} MP4]({rel_vid}) · {float(mat.get('videoKB', 0)):.1f} KB")
            suffix = (
                "single LOD · static 1 s clip"
                if aa.get("singleLod")
                else f"ping-pong loop ({float(aa.get('transitionSec', 1.0)):.2f} s per transition · {float(aa.get('durationSec', 0)):.2f} s clip)"
            )
            lines += [
                f"**LOD animations (default per material):** " + " · ".join(parts) + f" · {int(aa.get('lods', 1))} LOD{'s' if int(aa.get('lods', 1)) != 1 else ''} · "
                f"{aa.get('frames', 0)} frames · {aa.get('width', 480)}×{aa.get('height', 360)} @ {aa.get('fps', 24)} fps · {suffix}",
                "",
            ]
        lines += [
            "| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |",
            "|---|---|---|---|",
        ]
        render = f"report/figures/algorithms/{name}_render.png"
        diff = f"report/figures/algorithms/{name}_diff.png"
        lodmap = f"report/figures/algorithms/{name}_lodmap.png"
        glass = f"report/figures/algorithms/{name}_glass.png"
        has_map = (FIG / "algorithms" / f"{name}_lodmap.png").exists()
        def cap(key, x=None):
            x = x if x is not None else imgs.get(key)
            if not x: return ""
            return f"{_ms(x['renderMs'], x.get('renderEstimated', False))} render · {compress_s:.2f} s compress · {_flops(x['flops'])} est."
        lines.append(
            f"| ![render]({render})<br>{cap('render')} | ![difference]({diff})<br>{cap('diff')} | "
            + (f"![LOD map]({lodmap})<br>{cap('lodmap')} |" if has_map else "— |")
            + f"![glass]({glass})<br>{cap('glass')} |")
        lines += [
            "",
            "| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |",
            "|---:|---|---|---|---:|---:|---:|---:|",
        ]
        finest_lod = max((lod for lod, _ in lods), default=0)
        for lod, path in lods:
            m = per_lod.get(lod, {})
            lm = lod_metrics.get(lod, {})
            rel = path.relative_to(ROOT / "docs").as_posix()
            if lod == finest_lod:
                diff_rel = f"report/figures/algorithms/{name}_diff.png"
                glass_rel = f"report/figures/algorithms/{name}_glass.png"
            else:
                diff_rel = f"report/figures/lod/{name}_lod{lod}_diff.png"
                glass_rel = f"report/figures/lod/{name}_lod{lod}_glass.png"
            dm = lm.get("diff") or (imgs.get("diff") if lod == finest_lod else None)
            gm = lm.get("glass") or (imgs.get("glass") if lod == finest_lod else None)
            lines.append(
                f"| {lod} | ![LOD {lod} basic]({rel})<br>{cap('render', lm)} | "
                f"![LOD {lod} difference]({diff_rel})<br>{cap('diff', dm)} | "
                f"![LOD {lod} glass]({glass_rel})<br>{cap('glass', gm)} | "
                f"{float(m.get('surfaceRms', a.get('surfaceRms', 0))):.6f} | "
                f"{float(m.get('surfaceMax', a.get('surfaceMax', 0))):.6f} | "
                f"{float(m.get('normalMeanDeg', a.get('normalMeanDeg', 0))):.2f} | "
                f"{float(m.get('iou', a.get('iou', 0))):.4f} |")
        lines.append("")
    lines += [
        "## Totals",
        "",
        f"- **{n_alg} algorithms** compared on the same `rabbit.obj` mesh and GPU validation pipeline",
        f"- **{total_lods} exported LOD levels** included above",
        f"- **{n_result_images} result images** ({n_alg} basic renders + {n_alg} glass 8+8 renders + {n_alg} signed difference maps + {n_alg} auto-LOD maps) + **{n_lod_images} per-LOD variant images** ({total_lods} basic renders + {total_lods} difference maps + {total_lods} glass 8+8 renders) = **{n_gallery} individual gallery images** also embedded in the unified paper appendix",
        f"- **{n_videos} continuous LOD interpolation MP4 animations** ({n_basic_videos} Basic material + {n_glass_videos} Glass 8+8; {total_video_kb:.1f} KB total) under `web/media/animations/`; multi-LOD clips are seamless ping-pong loops (L0→Ln→L0, 1 s field-blend transitions), single-LOD clips are static 1 s loops",
        "",
        "## Cost model notes",
        "",
        "- **Render time:** finest-LOD basic ray-march times are measured GPU hardware timestamps from `assets/algorithms/comparison.json` (640×480, camera distance 2.2, primary rays, best of three 5-frame batches). Glass 8+8 render times are measured with material=glass, reflectionSteps=8, refractionSteps=8, photosphere sky and effort 2 on the same protocol, except `neural_evolutionary_skeleton_lod_mimic`, whose slowest 640×480 glass frame can exceed the RADV ~10 s per-submission watchdog, so its glass image/timing uses exact horizontal GPU bands (`--tile-bands`, C++ off-axis frustum projection) when the full frame submission is rejected. Finest-LOD difference maps reuse the finest ray-march pass; non-finest per-LOD difference maps and glass 8+8 passes are measured in `assets/algorithms/lod_variant_metrics.json` on the same GPU-timestamp protocol. Auto-LOD map times use measured 640×480 values where available (`neural_lod_mimic`, `neural_lod_mimic_normal`, `neural_lod_mimic_lipschitz`, `neural_lod_mimic_lipschitz_interp`, `neural_evolutionary_lod_mimic`, `neural_evolutionary_mixed_lod_mimic`, `neural_evolutionary_skeleton_lod_mimic`, and the six single-LOD maps) and otherwise scale the measured 480×360 auto-LOD time to 640×480 by pixel count. Manual-LOD basic times are measured for all eight neural FLDD type-14 variants and otherwise estimated by scaling the measured finest-LOD time by the modelled LOD workload ratio; single-LOD images and finest levels report measured values. Neural FLDD type-14 renders enforce extended primary/secondary convergence budgets (1024 primary steps, up to 256 secondary steps) so conservative analytical bounds reach complete surfaces. Basic/neutral renders are strictly opaque (transmission 0, no sky show-through or distance fade); glass 8+8 uses dielectric transmission 1.0, Fresnel/Snell entry-exit refraction, Beer–Lambert absorption and TIR within the loop and secondary-step caps.",
        "- **Compression time:** measured wall-clock time to build each compressed `.sdfc` asset (reference preprocessing, compression/fitting and validation) from `assets/algorithms/comparison.json`; shared by all images and LOD levels of that algorithm.",
        "- **Estimated FLOPs:** 307,200 pixels × modelled operations per pixel: `avgSteps + 4×hitRate + hitRate×fallbackHitFrac` field evaluations per pixel weighted by per-codec shader operation counts (dense/cache trilinear lookup, sparse wavelet levels, expression graph, measured octree traversal/model/residual counts, BC4 direct decode). These are relative operation-count estimates, not hardware performance counters. Generated by `scripts/generate_image_metrics.py` into `assets/algorithms/image_metrics.json`.",
        "",
    ]
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT}: {total_lods} LOD levels x 3 views = {total_lods * 3} per-LOD images, {len(by_name)} algorithms")


if __name__ == "__main__":
    main()
