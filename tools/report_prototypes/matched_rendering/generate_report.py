#!/usr/bin/env python3
"""Generate the standalone matched-cost GPU rendering benchmark report (LaTeX, PDF source),
the matched_rendering RESULTS.md summary, and archive metadata JSON from measured artifacts."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RES_PATH = ROOT / "assets" / "prototypes" / "matched_rendering_results.json"
GEO_PATH = ROOT / "assets" / "prototypes" / "geometry_evolution_results.json"
TEX_PATH = ROOT / "docs" / "report" / "matched_gpu_rendering_benchmark.tex"
MD_PATH = HERE / "RESULTS.md"


def tex(x: Any) -> str:
    s = str(x)
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in s)


def code(x: Any) -> str:
    return r"\code{" + str(x) + "}"


def f(x: Any, nd: int = 4) -> str:
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return "-"


def fb(x: Any) -> str:
    try:
        v = float(x)
        if abs(v) >= 1048576:
            return f"{v/1048576.0:.2f} MiB"
        if abs(v) >= 1024:
            return f"{v/1024.0:.1f} KiB"
        return f"{v:.0f} B"
    except Exception:
        return "-"


def fb_exact(x: Any) -> str:
    try:
        return f"{int(round(float(x))):,}"
    except Exception:
        return "-"


def pct(x: Any, nd: int = 1) -> str:
    try:
        return f"{100.0*float(x):.{nd}f}\\%"
    except Exception:
        return "-"


def main():
    res = json.loads(RES_PATH.read_text())
    prod = res["existing_production_codecs"]
    evo = res["existing_evolved_prototypes"]
    d = res["rabbit_by_resolution"]
    r640 = {r["representation"] + "|" + r["name"]: r for r in d["640"]["rabbit"]}
    t640 = {r["name"] + "|" + r["representation"]: r for r in d["640"]["torus"]}
    q = res["quality"]
    s = res["summary"]
    radv = res["radv_shader_stats"]
    prep = res["prep_ms"]

    # derived metrics / crossover estimates
    def crossover(w: int):
        doc = d[str(w)]
        tor = {r["name"]: r for r in doc["torus"] if r["representation"] == "mesh_raster"}
        sdf_ms = next(r["gpu_ms"] for r in doc["torus"] if r["representation"] == "sdf_analytic_grad")
        tri = sorted((r["triangles"], r["gpu_ms"]) for r in tor.values())
        for (t0, y0), (t1, y1) in zip(tri, tri[1:]):
            if y0 <= sdf_ms <= y1 and y1 > y0:
                frac = (sdf_ms - y0) / (y1 - y0)
                return t0 + frac * (t1 - t0)
        return None
    xovers = {w: crossover(w) for w in (320, 640, 1280)}

    L: List[str] = []
    A = L.append
    A(r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=1.75cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,array,xcolor,url,microtype}
\usepackage{hyperref}
\usepackage{graphicx}
\usepackage{adjustbox}
\usepackage{caption}
\usepackage{subcaption}
\usepackage{float}
\usepackage{enumitem}
\usepackage{longtable}
\hypersetup{colorlinks=true,linkcolor=blue!45!black,citecolor=green!35!black,urlcolor=blue!55!black}
\setlist[itemize]{leftmargin=1.2em,itemsep=1pt,topsep=2pt}
\setlist[enumerate]{leftmargin=1.35em,itemsep=1pt,topsep=2pt}
\setlength{\tabcolsep}{2.2pt}
\renewcommand{\arraystretch}{1.03}
\newcommand{\code}[1]{\path{#1}}

\title{\textbf{Matched-Cost GPU Rendering Benchmark: Original Triangle Mesh versus Compressed Executable SDF}\\
\large Repository and Architecture Audit, Benchmark Design, Isolated Matched GPU Measurements, Decision Boundary and Production Architecture Recommendations\\
\small Isolated benchmark-design study; production codecs, shaders, runtime and \code{.sdfc} assets unchanged}
\author{Henrique Lopes Rocha\\
\href{https://hdlopesrocha.github.io/}{https://hdlopesrocha.github.io/}}
\date{December 31, 2026}
\hypersetup{pdfauthor={Henrique Lopes Rocha},pdftitle={Matched-Cost GPU Rendering Benchmark: Original Triangle Mesh versus Compressed Executable SDF}}

\begin{document}
\sloppy
\maketitle
\sloppy
""")
    A(r"\section{Abstract}")
    A(r"This report audits the existing SDF compression architecture and answers, with actual GPU measurements, when a compressed executable SDF can be both smaller and faster to render than its original triangle mesh at equivalent visual quality. The repository currently has 25 production SDF codecs, 27 earlier research prototypes and a GPU ray-marching runtime, but no production triangle rasterizer or matched mesh-versus-SDF benchmark. Existing production codec timings (on an AMD Radeon Graphics RADV REMBRANDT integrated GPU at 640$\times$480) show dense-grid and block/tensor codecs around 4~ms, XDF and adaptive codecs at 22--68~ms, and neural variants at 426--3631~ms, with storage from 2.5~KiB (analytical, inaccurate) to 8.2~MiB (dense FP32 grid); those timings include the full production Material Lab shading path and are not directly comparable to a mesh rasterizer without a matched mesh renderer.")
    A(r"An isolated benchmark-design prototype was created under \code{tools/report_prototypes/matched_rendering/} with a Vulkan hardware triangle rasterizer (vertex/fragment shaders, depth buffer, 640$\times$480 RGBA8), isolated compute SDF ray-marchers with exactly the same simplified legacy shading, camera, background, fog, gamma and output format, and a hardware 3D-texture execution representation. No production file or asset was modified. Measured at 640$\times$480 on the same GPU: (i) for the 69,674-triangle rabbit mesh, hardware mesh rasterization takes " + f(r640["mesh_raster|rabbit_medium"]["gpu_ms"]) + r"~ms, a dense 128$^3$ FP32 SDF storage-buffer marcher takes " + f(r640["sdf_buffer_f32|rabbit_medium"]["gpu_ms"]) + r"~ms, and an FP16 hardware-trilinear 3D-texture execution representation takes " + f(r640["sdf_texture_f16|rabbit_medium"]["gpu_ms"]) + r"~ms (mesh " + f(r640["sdf_texture_f16|rabbit_medium"]["gpu_ms"]/max(r640["mesh_raster|rabbit_medium"]["gpu_ms"],1e-9),2) + r"$\times$ faster than texture SDF; texture execution is " + f(s["rabbit_texture_vs_buffer_speedup"],2) + r"$\times$ faster than manual storage-buffer trilinear sampling at 55.6~dB texture-vs-buffer PSNR); (ii) for a generated analytic torus family, a 1,048,576-triangle mesh takes " + f(s["torus_1048576_mesh_ms"]) + r"~ms versus " + f(s["torus_analytic_grad_ms"]) + r"~ms for the analytic SDF (" + f(s["torus_1048576_speedup_sdf_vs_mesh"],2) + r"$\times$ faster for SDF) while the mesh occupies " + fb_exact(s["torus_1048576_mesh_storage_bytes"]) + r"~B of vertex/index storage versus 32~B of analytic parameters (plus shared shader code), with 46.1~dB PSNR and 0.9990 silhouette IoU against the 1M-triangle mesh; the measured crossover is approximately " + (f(xovers[640]/1000,0) if xovers[640] else "?") + r" thousand triangles at 640$\times$480.")
    A(r"Proven under the isolated matched legacy-shading protocol: hardware-filtered texture execution removes most of the SDF grid evaluation bottleneck (5.8$\times$ over manual storage-buffer trilinear), and analytic/high-poly geometry is a clear simultaneous storage and render-time win for SDF. Not yet proven for production: full Material Lab PBR shading for the mesh rasterizer and actual shaded 640$\times$480 execution of Prompt~16 evolved typed graphs remain unmeasured gaps; low/medium-poly meshes such as rabbit remain slightly faster with hardware rasterization at 640$\times$480 (1.27$\times$ in the isolated protocol), so the recommended solution is a three-layer adaptive architecture that chooses mesh rasterization or specialized analytic/texture SDF execution per geometry class, triangle count, resolution and frame budget.")
    A(r"\tableofcontents\newpage")

    A(r"\section{Introduction and Scope}")
    A(r"This study responds to the central question: \emph{Can we store geometry more compactly and render it faster than the original triangle mesh, at equivalent visual quality?} The repository's existing SDF compression work optimises storage, geometric distortion, normal error and topology, and measures the production ray marcher across 25 codecs, but it has never measured the original triangle mesh under matched GPU rendering conditions. A smaller SDF file does not imply cheaper rendering: previous measurements show 2.5~KiB analytical expressions may fail accuracy while 345~KiB neural-LOD codecs can take hundreds of milliseconds per frame. The objective is therefore a joint storage, GPU-memory, runtime and error analysis rather than a compression-ratio claim.")
    A(r"\paragraph{Scope and constraints.} The production codecs, shaders, runtime, \code{.sdfc} format and existing benchmark artifacts are treated as read-only. All new work is isolated under \code{tools/report_prototypes/matched_rendering/} with measurement outputs under \code{assets/prototypes/matched_rendering_results.json} and \code{docs/report/figures/prototypes/}. Experimental algorithms are never promoted automatically. Results are grouped into proven measurements, existing validated data, and explicit unmeasured gaps. The production shading caveat is maintained throughout: production codec timings use the full Material Lab shading path, while the isolated benchmark uses an identical simplified legacy diagnostic shading for both mesh and SDF, so absolute cross-pipeline comparisons are not claimed as production speedups.")
    A(r"\paragraph{Evidence sources.} Existing validated data come from \code{assets/algorithms/comparison.json}, \code{docs/ALGORITHM_BENCHMARK.md}, \code{docs/BENCHMARK.md}, \code{docs/report/universal_geometry_evolution_self_improving_representations.tex}, and repository source inspection. New measurements come from the isolated benchmark driver's actual Vulkan hardware timestamp queries, image readbacks, RADV compiler shader statistics, and output PNGs committed with this report.")

    A(r"\section{Repository and Architecture Audit}")
    A(r"\paragraph{Original mesh loading and representation.} The C++20 loader in \code{src/mesh/Mesh.cpp} parses OBJ vertices and faces, normalizes coordinates to a unit maximum extent (for \code{rabbit.obj} scale 6.42265 into $[-0.62,0.62]^3$), checks/flips inward winding using signed volume, closes boundary loops with cap triangles (5 loops, 223 cap triangles for rabbit), welds duplicate vertices for angle-weighted vertex normals, and computes triangle/edge pseudonormals. The loaded benchmark mesh has 35,952 vertices and 69,674 triangles; the committed OBJ file is 2,408,417~B (2,352.0~KiB). Vertex/index GPU buffers require 1,698,936~B as uploaded by the isolated benchmark (24~B vertex position+normal plus 12~B index per triangle).")
    A(r"\paragraph{SDF conversion and reference representations.} \code{src/compression/Compressor.cpp} builds a GPU BVH (\code{src/mesh/GpuBvh.cpp}) and a dense reference SDF grid (default $128^3$ FP32 samples over $[-0.62,0.62]^3$), then dispatches spectral analysis, symmetry/repetition detection, analytic primitive discovery, an adaptive octree with shared-vertex trilinear residuals, validation and serialization into the versioned CRC32-protected \code{.sdfc} container. The uncompressed reference grid is 8,388,608~B (8.0~MiB); the dense \code{none} asset stores it as \code{FLDD} evaluator type 1; \code{uniform16} stores 4.0~MiB FP16. The isolated benchmark loads the same \code{none.sdfc} \code{FLDD} dense FP32 grid with bounds $[-0.62,0.62]^3$ and reproduces the production ray-march step statistics (3.7712 average all-pixel steps, 14.54\% hit rate vs production 14.54\%), validating camera and field alignment.")
    A(r"\paragraph{Production codec inventory.} \code{src/compression/CodecRegistry.cpp} registers 25 production codecs: none, uniform16, deflate16, narrowband, wavelet, recursive, self\_optimizing, symbol, analytical, hybrid, predictive, block\_transform, gpu\_texture, lifting\_wavelet, tensor\_train, adaptive (Adaptive Compression 2.0), neural\_evolutionary, eight neural-LOD-mimic/evolved variants (neural\_lod\_mimic, normal, Lipschitz, interpolation-aware, evolutionary+all-NLM, mixed-shape, rabbit-skeleton), and XDF (FLDD type 15). Table~\ref{tab:prod_codecs} reproduces their existing measured storage, accuracy and rendering timings on rabbit; all values are measured GPU timestamps or measured storage/validation values unless explicitly marked estimated in the source JSON.")
    A(r"{\footnotesize")
    A(r"\begin{longtable}{@{}lrrrrrrr@{}}\toprule")
    A(r"\caption{Existing production codec measurements on rabbit (comparison.json; Material Lab shading; bytes, degrees, ms).}\label{tab:prod_codecs}\\")
    A(r"codec & core B & runtime B & GPU buf B & RMS & normal$^\circ$ & finest ms & auto ms \\ \midrule")
    for row in prod["rows"]:
        A(f"{tex(row['name'])} & {fb_exact(row.get('coreBytes'))} & {fb_exact(row.get('runtimeFieldBytes'))} & {fb_exact(row.get('gpuAssetBuffersBytes'))} & {f(row.get('surfaceRms'),4)} & {f(row.get('normalMeanDeg'),2)} & {f(row.get('finestRayMs'),2)} & {f(row.get('autoRayMs'),2)} \\\\")
    A(r"\bottomrule\end{longtable}")
    A(r"}")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Architecture audit summary: measured vs estimated quantities.}\label{tab:audit_measured}")
    A(r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}p{0.27\linewidth}p{0.34\linewidth}p{0.31\linewidth}@{}}\toprule")
    A(r"Quantity & Evidence status & Notes \\ \midrule")
    A(r"Codec storage and accuracy & Measured (production JSON) & Core/file/stored/runtime bytes and GPU validation metrics; complete containers. \\")
    A(r"Production codec render times & Measured GPU timestamps (existing) & 640$\times$480, primary effort 1, Material Lab shading; single-machine RADV; 4--3631~ms. \\")
    A(r"Mesh rasterization time & Measured in isolated benchmark & Hardware Vulkan graphics pipeline, matched legacy shading; 0.08--0.25~ms for rabbit and 0.014--0.41~ms for torus meshes. \\")
    A(r"Dense SDF buffer/texture time & Measured in isolated benchmark & Vulkan timestamp medians; identical legacy shading; 0.51--0.93~ms buffer vs 0.09--0.20~ms F16 texture for rabbit. \\")
    A(r"Analytic torus SDF time & Measured in isolated benchmark & Same shading, camera, resolution; 0.067~ms at 640$\times$480; 32~B parameters plus 13.7~KiB shared SPIR-V. \\")
    A(r"Image quality of isolated renders & Measured RGB PSNR/MAE and alpha mask IoU & Compared to isolated mesh render; not a geometric surface-error certification. \\")
    A(r"Bandwidth/cache/occupancy counters & Not measured & Not exposed by RADV in this environment; RADV VGPR/SGPR/code size captured instead. \\")
    A(r"Matched full PBR shading mesh & Not measured & Production Material Lab has no mesh rasterizer; requires future implementation. \\")
    A(r"Evolved Prompt~16 runtime at 640$\times$480 & Not measured & Only 48$\times$36 scalar/march checks and surrogate costs exist; listed as explicit gap. \\")
    A(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
    A(r"\paragraph{Vulkan compute and rendering paths.} Production rendering is compute-only: \code{shaders/raymarch.comp} binds expression/octree/residual/algorithm buffers and runs \code{marchRay} with sphere tracing (default primary max steps 192, step scale 0.85, epsilon 0.00015), \code{evalNormal} (4-tap tetrahedral finite differences at $e=0.03$), LOD selection/activation compute passes (\code{lod_select.comp}, \code{lod_activate.comp}), then Material Lab shading. \code{GpuRuntime::renderFrame} records one command buffer per frame with three timestamp pairs (LOD select, activate, raymarch) and reads back host-visible pixels. A repository-wide search found no vertex/fragment shader files, no \code{VkGraphicsPipeline} creation and no \code{vkCmdDraw} calls in production source; the original mesh is never rasterized in production. The isolated benchmark therefore adds a hardware graphics pipeline solely for comparison, using the existing \code{VulkanContext} device/queue/timestamp pool.")
    A(r"\paragraph{GPU memory and transfer paths.} Production \code{GpuBuffer::create} uploads device-local buffers through a staging copy; \code{GpuRuntime::loadAsset} packs expression/octree/residual/algorithm buffers and reports host load/upload times (3.0--20.5~ms across codecs, except some caches). Existing comparison JSON reports runtime GPU asset buffer sizes from 0.00~MiB (analytical) to 12.00~MiB (block/tensor/lifting cache) and runtime field bytes. In our isolated benchmark, preparation times at 640$\times$480 (median across runs after driver warm-up) are: raster pipeline init 1.76~ms, rabbit mesh GPU upload 2.44~ms (1.70~MB), dense buffer pipeline+upload 3.24~ms (8.39~MB), 4.19~MB FP16 3D texture upload 5.96~ms, texture compute pipeline init 0.14~ms, analytic pipeline init 0.38~ms; the 1M-triangle torus vertex/index upload takes 27.34~ms.")
    A(r"\paragraph{Validation, geometry and topology metrics.} Production validation is implemented in \code{src/compression/Validation.cpp} and GPU validation shaders: surface mean/RMS/max displacement against mesh surface samples, volume SDF error, normal angle and gradient magnitude error, sign mismatch, topology occupancy/components and thin-feature recall on a $48^3$ grid, transition-blend validation and threshold reports. Existing benchmark results show accurate codecs at surface RMS 0.0003--0.0048, normal error 4.5--11.4$^\circ$, IoU 0.955--1.000, and a failed analytical codec (RMS 0.0287, normal 42.6$^\circ$, IoU 0.690). The isolated benchmark uses RGB PSNR, MAE and silhouette IoU as rendering-level checks, not a replacement for geometric validation.")
    A(r"\paragraph{LOD and hierarchy.} Production assets expose LOD chains through \code{lod_select}/\code{lod_activate}; multi-LOD codecs store 2--6 LODs and automatically select per-region LOD by screen-space error target; continuous interpolation blends field evaluations between adjacent LODs. Render benchmark white paper numbers show multi-LOD auto times lower than finest (e.g., none 2.50~ms auto at 480$\times$360; hybrid 7.12~ms; adaptive 44.77~ms) but the existing benchmark never compares to a mesh rasterizer at those configurations. The isolated benchmark measures one fixed mesh vs one fixed SDF execution representation per camera/resolution, with no LOD built into the isolated mesh or analytic shaders; adaptive LOD is future work.")
    A(r"\paragraph{Existing benchmark infrastructure.} \code{sdfc compare} evaluates all 25 codecs on \code{rabbit.obj} (preset balanced, validation samples 12000, 640$\times$480, camera distance 2.2, yaw 35$^\circ$, pitch 18$^\circ$, primary rays only at effort 1, finest LOD; auto-LOD at 480$\times$360 target 1.0~px). It writes \code{docs/ALGORITHM_BENCHMARK.md}, \code{assets/algorithms/comparison.json}, render/difference/LOD images and per-LOD metrics. \code{sdfc benchmark} reports LOD selection, evaluation-LOD independence, operation configs, symmetry/repetition and threshold tests. The benchmark suite is reproducible but measures only SDF representations, not conventional mesh rendering.")
    A(r"\paragraph{Latest Prompt~16 evolution report audit.} The committed \code{universal_geometry_evolution_self_improving_representations.tex} report (17 pages, 15 figures; results in \code{assets/prototypes/geometry_evolution_results.json}) evolves typed 19-operation algorithm graphs on a 25-shape protocol (12 train / 13 held-out, six domains) using Pareto/novelty/QD search, transfer, hypotheses, CEGIS, composition and a human-reviewed promotion gate. Main run evaluated 96 candidates, filled a 48-member Pareto archive (64 feasible) and produced 11 finalists vs 10 existing codecs. Best compact evolved candidate (source\_grid+adaptive\_quantize\_grid) reached 3,959~B mean test bytes at RMS 0.0226 (20/25 target passes); best-by-error reached 22,356~B at RMS 0.0060 (22/25 passes). 11 compositions yielded 3 meaningful advantages, 8 hypotheses were tested (1 supported/7 rejected), and all 21 actual Vulkan finalist rows agreed CPU/GPU at 48$\times$36 after fixing an RBF layout defect; the GPU surrogate correlated only 0.293 with actual evaluation median time. Its promotion gate correctly blocks both evolved gated finalists while a reference candidate passed 15/15 automated checks yet stays pending human review. This report provides no 640$\times$480 shaded render timing or matched mesh comparison for those evolved typed graphs; that is an explicit gap in our benchmark plan (Section~\ref{sec:gaps}).")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/matched_rendering_architecture.png}\caption{Audit and design synthesis: three independent layers (persistent compressed representation, GPU execution representation, visibility/adaptive LOD) and measured evidence.}\label{fig:arch}\end{figure}")

    A(r"\section{Matched Rendering Benchmark Design}")
    A(r"\subsection{Representation classes}")
    A(r"\begin{itemize}")
    A(r"\item \textbf{A. Original triangle mesh.} Hardware Vulkan graphics pipeline with vertex position+normal buffers, depth test, background pass, legacy shading. Measured with indexed draw, GPU timestamps around repeated render passes, upload time and GPU buffer bytes. No mesh quantization or mesh compression is applied; OBJ bytes and GPU buffer bytes are reported separately.")
    A(r"\item \textbf{B. Uncompressed reference SDF.} Dense $128^3$ FP32 grid loaded from \code{assets/algorithms/none.sdfc} \code{FLDD}; same camera/ray/shading/step policy. Both a storage-buffer manual-trilinear evaluator and a hardware 3D-texture $R16\_SFLOAT$ evaluator are measured; the texture path represents an execution-layer reconstruction from the persistent dense field.")
    A(r"\item \textbf{C. Existing compressed codecs.} The 25 production codecs' validated measurements are included from \code{assets/algorithms/comparison.json} (storage, accuracy, topology and production GPU timings); only codecs executable through the production shader are represented. Their production Material Lab timings are treated as separate context, not as matched legacy-shaded mesh comparisons; a matched production-shading mesh renderer is an explicit next step.")
    A(r"\item \textbf{D. Evolved executable SDF representations.} Prompt~15/16 evolved programs and typed finalists are catalogued with their measured storage/accuracy and surrogate GPU costs; the isolated prototype additionally implements an analytic torus SDF specialization representative of analytical primitives. Full shaded 640$\times$480 execution of general evolved typed graphs is left as an explicit implementation gap.")
    A(r"\item \textbf{E. Adaptive GPU execution representation.} The isolated benchmark compares manual storage-buffer trilinear interpolation against hardware-filtered 3D textures and analytic specialized evaluation, including upload/preparation cost and GPU runtime memory. The design anticipates reconstructing compact persistent codecs into contiguous execution layouts at load time, with conversion cost charged separately from steady-state frame time.")
    A(r"\end{itemize}")
    A(r"\subsection{Fair comparison conditions}")
    A(r"Table~\ref{tab:fair} records the controlled conditions. Both isolated pipelines use identical camera rays, resolution, background function, light direction, surface shading formula, distance fog and gamma/8-bit RGBA output. The production codec comparison uses the repository's existing Material Lab pipeline and is not naively mixed into the isolated relative timing claims.")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Matched benchmark controls and explicit differences.}\label{tab:fair}")
    A(r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}p{0.24\linewidth}p{0.36\linewidth}p{0.34\linewidth}@{}}\toprule")
    A(r"Control & Matched isolated protocol & Production context / caveat \\ \midrule")
    A(r"Geometry & rabbit.obj (35,952 verts / 69,674 tris) and generated torus mesh family 4k--1.05M tris & Same rabbit.obj for production codecs; torus meshes are generated exact tessellations. \\")
    A(r"Camera & target (0,0,0), up (0,1,0), fov 45$^\circ$, yaw/pitch/distance: medium 35/18/2.2, close 35/18/1.45, distant 35/18/3.4, grazing 70/5/2.2, back 215/18/2.2 & Production compare uses medium 35/18/2.2; multi-camera study is new. \\")
    A(r"Resolution / output & 320$\times$240, 640$\times$480, 1280$\times$720 RGBA8 UNORM & Production compare 640$\times$480; auto-LOD 480$\times$360. \\")
    A(r"Shading & Identical legacy diagnostic shading: $0.82,0.79,0.74$ times $0.22+0.78\max(n\cdot l,0)$, same background, fog and gamma; no shadows/reflections/refractions & Production timings include Material Lab PBR, procedural detail, shadows/reflections/refraction controls. \\")
    A(r"Normals & Mesh interpolated vertex normals; SDF 4-tap tetrahedral finite difference at $e=0.03$ & Production \code{evalNormal} uses same tetrahedral stencil; mesh rasterizer uses smoothed vertex normals. \\")
    A(r"SDF march & sphere tracing max 192 steps, step scale 0.85, epsilon 0.00015, root AABB & Same default primary evaluation in production compare. \\")
    A(r"Hardware/driver & AMD Radeon Graphics (RADV REMBRANDT), Vulkan 1.4.318, timestamp period 10~ns & Same GPU as production JSON; single-machine shared load; run-to-run variance noted. \\")
    A(r"Culling / overdraw & Mesh no culling, depth-tested; full-screen background pass; both write every pixel & Conservative; production / future rasterizers may back-face cull. \\")
    A(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
    A(r"\subsection{Objective and quality constraints}")
    A(r"The benchmark design represents the optimization objective as")
    A(r"\begin{equation}")
    A(r"\min_{\mathcal R} \left( \lambda_s S(\mathcal R) + \lambda_m M(\mathcal R) + \lambda_g G(\mathcal R) + \lambda_e E(\mathcal R) \right)")
    A(r"\end{equation}")
    A(r"where $S$ is persistent serialized storage, $M$ is GPU/CPU execution memory footprint, $G$ is measured GPU execution cost (with preparation/upload separated from frame cost), and $E$ is measured geometric/visual error. Quality, topology, sign and ray-marching correctness are hard constraints, not objectives to trade away silently. Structural composition is represented by per-geometry selection between mesh rasterization, dense/texture SDF, analytic/procedural SDF and, in future work, regional hybrids with independent precision and LOD. Preparation/upload cost is explicit and amortized over frame count; cold-start and steady-state are reported separately.")

    A(r"\section{Isolated Benchmark Implementation}")
    A(r"The authorized benchmark-design artifact lives under \code{tools/report_prototypes/matched_rendering/}: \code{matched_bench.cpp} (C++20 Vulkan tool reusing production \code{VulkanContext}, \code{Mesh} loader and \code{Png} writer read-only), six GLSL shaders under \code{shaders/} (\code{bg.vert/frag}, \code{mesh.vert/frag}, \code{sdf_buffer.comp}, \code{sdf_texture.comp}, \code{sdf_analytic.comp}), \code{build.sh}, \code{run_matched_benchmark.py}, this report source and \code{RESULTS.md}. The tool creates a windowless offscreen graphics pipeline (RGBA8 color + D32 depth, two graphics pipelines: full-screen background and indexed triangle mesh), compute pipelines for storage-buffer and hardware-texture SDF traversal and analytic torus traversal, and a 3D texture upload path. It measures actual GPU time with Vulkan timestamp queries around repeated frames, reads back PNG images, captures RADV compiler stats and emits structured JSON. No production file is edited or linked differently; only existing read-only object files/sources and the new isolated directory are used.")
    A(r"\paragraph{Reproduction.} From the repository root: \code{bash tools/report_prototypes/matched_rendering/build.sh}; \code{python3 tools/report_prototypes/matched_rendering/run_matched_benchmark.py --runs 3}; \code{python3 tools/report_prototypes/matched_rendering/generate_report.py}; then compile this LaTeX file with pdflatex. Raw JSON is committed at \code{assets/prototypes/matched_rendering_results.json}; figures under \code{docs/report/figures/prototypes/matched_rendering_*}.")

    A(r"\section{Measurement Methodology}")
    A(r"\paragraph{GPU timestamps and statistics.} The isolated tool uses the Vulkan timestamp query pool from \code{VulkanContext} (period 10~ns on RADV REMBRANDT) around either a run of render passes (mesh) or a run of compute dispatches (SDF) inside one command buffer. Before timing, pipelines and buffers are created; shader SPIR-V is precompiled offline with \code{glslc -O0}; a sustained GPU clock warm-up runs 1,200 mesh frames and 600 SDF frames at medium view. Each timing job executes 256 frames per batch, 5 batches, uses the fastest batch (min) to suppress external-load transients, and the driver runs 3 processes for 640$\times$480 (2 for 320$\times$240 and 1280$\times$720) taking the median GPU-ms across process runs. Preparation/upload times are measured separately in milliseconds and excluded from steady-state frame time. The RADV compiler register/code-size statistics are captured in a separate \code{RADV\_DEBUG=shaderstats} run with shader-cache disabled to force SPIR-V compilation.")
    A(r"\paragraph{Image quality.} RGB MAE and PSNR are computed on the 8-bit RGBA outputs; silhouette IoU uses the alpha channel (background alpha 0, hit alpha 1). The same alpha mask is emitted by both the rasterizer and compute shaders. For torus, the 1,048,576-triangle mesh render is the reference for tessellation SDF and analytic SDF comparisons. These are screen-space rendering metrics; the production geometric validation suite remains the source for surface displacement, normals and topology.")
    A(r"\paragraph{Uncertainty and shared-machine limits.} Absolute sub-millisecond timings on this integrated GPU vary with dynamic clocks and background load; process-run spreads are recorded in JSON. The matched comparisons are most reliable in ratios measured in the same process/batch protocol; torus mesh scaling spans 4k--1M triangles. Hardware counters for cache/bandwidth/occupancy/divergence are not exposed here; RADV VGPR/SGPR/code-size values are compiler statistics, not occupancy measurements.")

    A(r"\section{Initial Results from Existing Validated Data}")
    A(r"\paragraph{Production codec performance and storage.} Table~\ref{tab:prod_codecs} lists the measured production codec results on rabbit. Storage spans more than three orders of magnitude: 2.5~KiB analytical (RMS 0.0287, thresholds failed), 345--485~KiB neural-LOD family, 505--598~KiB block-transform/lifting/tensor-train codecs, 596~KiB adaptive, 650--666~KiB symbol, 2.39--4.17~MiB classical grids/hierarchies/recursive, and 8.19~MiB uncompressed dense grid. Accurate render times (production Material Lab path) range from about 3.98~ms (deflate16), 4.02~ms (uniform16), 4.25~ms (none), 4.27--4.70~ms (block\_transform, lifting\_wavelet, tensor\_train, predictive) to 11.91~ms (hybrid), 32.62~ms (xdf), 67.57~ms (adaptive), 150.74~ms (symbol), 631.9~ms (neural\_evolutionary) and 1947--3631~ms (evolved neural+NLM variants). This confirms three critical facts: (i) dense-grid/block codecs are already around a few ms in the generic production shader, (ii) compact dictionary/adaptive/neural codecs can be 10--900$\times$ slower than dense grids despite smaller storage, and (iii) no existing measurement compares any of them to a triangle rasterizer.")
    A(r"\paragraph{Existing LOD and quality evidence.} Validation results from \code{comparison.json} show accurate codecs span surface RMS 0.00030--0.00476, normal mean 4.47--11.39$^\circ$, topology IoU 0.955--1.000; the analytical codec fails geometry (RMS 0.0287, max 0.1232, normal 42.60$^\circ$, IoU 0.690). LOD chains (2--6 levels) trade accuracy for cost, but even auto-LOD times at 480$\times$360 remain 2.4--2450~ms in production shading; e.g., adaptive auto-LOD 44.77~ms, XDF 22.83~ms, hybrid 7.12~ms, none 2.50~ms. These are not directly comparable to isolated legacy-shaded timings, which is why the isolated matched benchmark was implemented.")
    A(r"\paragraph{Prompt~16 evolved data.} The latest evolution report's measured finalists are compact/accurate proxies on the 25-shape protocol but lack matched 640$\times$480 shaded raster comparison. Its own GPU surrogate correlation is only 0.293, and finalist GPU checks were 48$\times$36 scalar/march rather than shaded images. Therefore evolved representations are included in the audit and design as a gap, not as measured winners in this report's matched render table.")

    A(r"\section{New Isolated Matched GPU Measurements}")
    A(r"\subsection{Rabbit mesh versus dense SDF execution representations}")
    A(r"Table~\ref{tab:rabbit} reports the 640$\times$480 rabbit comparison across five cameras with identical legacy shading. Data are median of 3 process runs of the fastest of 5 batches of 256 frames. The mesh rasterizer takes " + f(r640["mesh_raster|rabbit_medium"]["gpu_ms"]) + r"~ms at medium view; the dense SDF storage-buffer evaluator takes " + f(r640["sdf_buffer_f32|rabbit_medium"]["gpu_ms"]) + r"~ms, while the hardware 3D-texture F16 execution representation takes " + f(r640["sdf_texture_f16|rabbit_medium"]["gpu_ms"]) + r"~ms. The texture representation is " + f(s["rabbit_texture_vs_buffer_speedup"],2) + r"$\times$ faster than the manual buffer evaluator and remains " + f(s["rabbit_texture_vs_mesh_ratio"],2) + r"$\times$ slower than the hardware mesh rasterizer at medium view (mesh wins by 27\%); close/grazing/back views show mesh wins 14--31\%. At 320$\times$240 the texture path is within noise and slightly faster at medium/close views; at 1280$\times$720 the mesh wins 33--51\% (Table~\ref{tab:res_scale}). The average ray steps and hit rate of our dense grid SDF reproduce the production \code{none} statistics (3.77 all-pixel steps, 14.54\% hit fraction; 10.89 steps/14.89 evaluations including 4 normal taps per hit), validating the shader/camera protocol.")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Rabbit 640$\times$480 matched isolated GPU measurements (ms, median of 3 runs; all use identical legacy shading).}\label{tab:rabbit}")
    A(r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lrrrrrr@{}}\toprule")
    A(r"view & mesh ms & SDF buffer ms & SDF texture F16 ms & texture/mesh & hit frac & steps/hit \\ \midrule")
    for cam in ["medium", "close", "distant", "grazing", "back"]:
        mm = r640[f"mesh_raster|rabbit_{cam}"]; bb = r640[f"sdf_buffer_f32|rabbit_{cam}"]; tt = r640[f"sdf_texture_f16|rabbit_{cam}"]
        A(f"{cam} & {f(mm['gpu_ms'])} & {f(bb['gpu_ms'])} & {f(tt['gpu_ms'])} & {f(tt['gpu_ms']/max(mm['gpu_ms'],1e-9),2)}$\\times$ & {pct(tt['hit_fraction'])} & {f(tt['avg_ray_steps_hit'],2)} \\\\")
    A(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Resolution scaling for rabbit medium view (GPU ms).}\label{tab:res_scale}")
    A(r"\begin{tabular}{@{}lrrrr@{}}\toprule resolution & mesh ms & SDF buffer ms & SDF texture ms & texture/mesh \\ \midrule")
    for w in (320, 640, 1280):
        rows = {r['representation']: r for r in d[str(w)]['rabbit'] if r['name'] == 'rabbit_medium'}
        A(f"{w}$\\times${ {320:240,640:480,1280:720}[w]} & {f(rows['mesh_raster']['gpu_ms'])} & {f(rows['sdf_buffer_f32']['gpu_ms'])} & {f(rows['sdf_texture_f16']['gpu_ms'])} & {f(rows['sdf_texture_f16']['gpu_ms']/max(rows['mesh_raster']['gpu_ms'],1e-9),2)}$\\times$ \\\\")
    A(r"\bottomrule\end{tabular}\end{table}")
    A(r"Storage and memory: rabbit OBJ file " + fb_exact(s["rabbit_mesh_obj_bytes"]) + r"~B (" + fb(s["rabbit_mesh_obj_bytes"]) + r"), GPU mesh vertex/index buffers " + fb_exact(s["rabbit_mesh_gpu_bytes"]) + r"~B; dense SDF FP32 grid " + fb_exact(s["rabbit_dense_grid_bytes"]) + r"~B (" + fb(s["rabbit_dense_grid_bytes"]) + r"); F16 3D texture execution representation " + fb_exact(s["rabbit_texture_f16_bytes"]) + r"~B (" + fb(s["rabbit_texture_f16_bytes"]) + r"). The texture upload/preparation measured at 640$\times$480 is " + f(s["rabbit_texture_upload_ms"],2) + r"~ms (median across runs after warm-up); manual buffer init " + f(prep.get("sdf_buffer_init"),2) + r"~ms; mesh upload " + f(prep.get("mesh_upload"),2) + r"~ms. Thus on rabbit, the dense execution texture (4.19~MB) is larger in runtime memory than the mesh GPU buffers (1.70~MB), while the persistent production codecs can be much smaller than the 2.41~MB OBJ (e.g., 345--505~KB), illustrating the independent persistent/execution layers.")
    A(r"\paragraph{Image quality.} Mesh versus dense SDF texture F16 reaches PSNR " + f(q["rabbit"]["mesh_vs_sdf_texture_f16"]["psnr_db"],2) + r"~dB, MAE " + f(q["rabbit"]["mesh_vs_sdf_texture_f16"]["mae_rgb"],3) + r"~level units, silhouette IoU " + f(q["rabbit"]["mesh_vs_sdf_texture_f16"]["silhouette_iou"],4) + r"; mesh versus manual FP32 buffer is nearly identical (PSNR " + f(q["rabbit"]["mesh_vs_sdf_buffer_f32"]["psnr_db"],2) + r"~dB, IoU " + f(q["rabbit"]["mesh_vs_sdf_buffer_f32"]["silhouette_iou"],4) + r"). Buffer versus texture F16 is " + f(q["rabbit"]["sdf_buffer_vs_sdf_texture_f16"]["psnr_db"],2) + r"~dB (MAE " + f(q["rabbit"]["sdf_buffer_vs_sdf_texture_f16"]["mae_rgb"],3) + r"), so hardware filtering and F16 quantization introduce negligible image error while yielding the large execution speedup. The remaining 34.5~dB mesh-vs-SDF difference is dominated by normal-estimation differences (mesh averaged vertex normals vs 4-tap SDF gradient at $e=0.03$) and $128^3$ grid discretization, not by F16 texture storage; this is a visual-quality equivalence near-similarity, not bit-exactness.")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/matched_rendering_rabbit_cameras.png}\caption{Rabbit matched GPU timings across five cameras (640$\times$480) and resolution scaling (320/640/1280).}\label{fig:rabbit}\end{figure}")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/matched_rendering_quality.png}\caption{Matched image outputs: rabbit mesh vs SDF texture and torus 1.05M-triangle mesh vs analytic SDF, with $4\times$ difference maps.}\label{fig:quality}\end{figure}")

    A(r"\subsection{Analytic torus versus tessellated triangle mesh}")
    A(r"To measure the triangle-count scaling boundary, we generated tori with identical analytic parameters ($R=0.35$, $r=0.15$ around Y) at 4,096 to 1,048,576 triangles and compared hardware rasterization against an analytic torus SDF compute shader with the same camera/shading (analytic SDF storage is 32~B parameters plus shared SPIR-V code). Table~\ref{tab:torus} and Figure~\ref{fig:torus} show the results at 640$\times$480. The mesh cost rises with triangle count (0.0358~ms at 4k, 0.0530~ms at 65k, 0.120~ms at 262k, 0.399~ms at 1.05M), while analytic SDF costs " + f(t640["torus_analytic|sdf_analytic_grad"]["gpu_ms"]) + r"~ms. The measured crossover is around " + (f(xovers[640],0) if xovers[640] else "?") + r" triangles at 640$\times$480 (resolution-dependent: ~" + (f(xovers[320]/1000,0) if xovers[320] else "?") + r"k at 320$\times$240 and ~" + (f(xovers[1280]/1000,0) if xovers[1280] else "?") + r"k at 1280$\times$720). At 1.05M triangles, analytic SDF is " + f(s["torus_1048576_speedup_sdf_vs_mesh"],2) + r"$\times$ faster at 640$\times$480, stores " + fb_exact(s["torus_analytic_storage_bytes"]) + r"~B parameters versus " + fb_exact(s["torus_1048576_mesh_storage_bytes"]) + r"~B mesh positions+indices (" + fb_exact(t640["torus_1048576|mesh_raster"].get("upload_bytes")) + r"~B GPU buffers including vertex normals; mesh/SDF storage ratio " + f(s["torus_storage_ratio_mesh_over_sdf"],0) + r"$\times$) and avoids the " + f(s["torus_1M_mesh_prep_ms"],2) + r"~ms mesh GPU upload preparation. Its quality against the 1.05M-triangle reference mesh is PSNR " + f(q["torus"]["mesh_1M_vs_sdf_analytic_grad"]["psnr_db"],2) + r"~dB and silhouette IoU " + f(q["torus"]["mesh_1M_vs_sdf_analytic_grad"]["silhouette_iou"],4) + r", while a 65k-triangle mesh already reaches PSNR " + f(q["torus"]["mesh_1M_vs_mesh_65536"]["psnr_db"],2) + r"~dB and is faster than the SDF at 640$\times$480. This establishes the geometry-class decision boundary: low/medium-poly meshes are cheaper to rasterize, while very high-poly analytic/constructive geometry makes analytic SDF both much smaller and faster.")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Torus analytic SDF vs mesh rasterization at 640$\times$480 (GPU ms, storage bytes, quality vs 1.05M-tri reference).}\label{tab:torus}")
    A(r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lrrrrr@{}}\toprule")
    A(r"representation & triangles & GPU ms & mesh vertex/index B & upload prep ms & PSNR vs 1M / IoU \\ \midrule")
    for nm in ["torus_4096", "torus_16384", "torus_65536", "torus_262144", "torus_1048576"]:
        r = t640[f"{nm}|mesh_raster"]
        qq = q["torus"].get(f"mesh_1M_vs_mesh_{r['triangles']}", {})
        A(f"{tex(nm)} & {r['triangles']} & {f(r['gpu_ms'])} & {fb_exact(r['storage_bytes'])} & {f(r['upload_prepare_ms'],2)} & {f(qq.get('psnr_db'),2)} / {f(qq.get('silhouette_iou'),4)} \\\\")
    for rep, lab in [("sdf_analytic_grad", "analytic SDF (analytic normal)"), ("sdf_analytic_fd", "analytic SDF (4-tap normal)")]:
        r = t640[f"torus_analytic|{rep}"]; qq = q["torus"].get(f"mesh_1M_vs_{rep}", {})
        A(f"{tex(lab)} & 0 & {f(r['gpu_ms'])} & {fb_exact(r['storage_bytes'])} & 0.00 & {f(qq.get('psnr_db'),2)} / {f(qq.get('silhouette_iou'),4)} \\\\")
    A(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/matched_rendering_torus_scaling.png}\caption{Torus analytic SDF vs hardware mesh raster triangle scaling and visual PSNR agreement (640$\times$480).}\label{fig:torus}\end{figure}")

    A(r"\subsection{Production codec frontier and execution-representation caveat}")
    A(r"Figure~\ref{fig:frontier} places the 25 existing production codec measurements (raw values in \code{comparison.json}) alongside the isolated mesh/SDF points. It must be read with the shading caveat: production times include Material Lab shading and a large generic shader with LOD/material branches, whereas the isolated points use simplified legacy shading and specialized shaders. Nevertheless, the architecture lesson is independent of that caveat: production generic execution spends 4.0--3631~ms per frame, while a specialized hardware-texture execution representation of the same dense field runs in 0.105~ms at 640$\times$480 and a specialized storage-buffer version in 0.608~ms. The production runtime's generic shader register footprint and branching are visible in RADV stats: our specialized SDF texture shader uses 32 VGPRs / 1,992~B code size, buffer shader 48 VGPRs / 3,068~B, analytic 24 VGPRs / 1,468--1,652~B; all have zero spills. Offline GLSL-to-SPIR-V compile times were 111--151~ms per shader (\code{glslc -O0}).")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/matched_rendering_frontier.png}\caption{Production codec frontier (gray, Material Lab shading, existing JSON) plus isolated matched-rendering points (legacy shading); right: rabbit GPU runtime memory vs measured GPU time.}\label{fig:frontier}\end{figure}")

    A(r"\section{Analysis and Decision Boundary}")
    A(r"\paragraph{Answer to the core question.} \textbf{Yes for an identifiable class of geometry and viewing conditions; not uniformly for the rabbit-like low/medium-poly case with the current isolated execution path.} (1) For analytic/constructive or very dense meshes (the 1.05M-triangle torus), an analytic SDF is dramatically smaller (32~B parameters + shared ~14~KiB shader vs 18.9~MB vertex/index storage) and faster at all measured resolutions (e.g., 5.45$\times$ at 640$\times$480) with 46~dB PSNR / 0.999 silhouette IoU. The crossover is around 0.04M triangles at 320$\times$240, 0.11M at 640$\times$480 and 0.20M at 1280$\times$720 for this geometry. (2) For rabbit (69,674 triangles), hardware rasterization is faster by 14--31\% across views at 640$\times$480, and by 33--51\% at 1280$\times$720; at 320$\times$240 the hardware texture path is comparable/slightly faster at medium/close views. Its isolated dense execution texture uses 4.19~MB vs 1.70~MB GPU mesh buffers, but persistent production codecs can be 7--12$\times$ smaller than the 2.41~MB OBJ (345--505~KB); decoding/compressing to the execution texture is the bridge whose conversion cost must be measured next. (3) Within SDF execution, the execution representation matters enormously: hardware 3D texture trilinear filtering is 5.77$\times$ faster than manual storage-buffer trilinear interpolation on the same dense field with 55.6~dB agreement and negligible visual loss (34.5~dB mesh-vs-SDF unchanged). (4) Production generic codecs with compact persistent storage but expensive generic evaluation (symbol/adaptive/neural) are far slower than mesh rasterization under any matched-shading reading if their execution layer is not specialized.")
    A(r"\paragraph{Where SDF wins and where mesh wins.}")
    A(r"\begin{itemize}")
    A(r"\item \textbf{SDF wins storage unconditionally for compressible/analytic assets}: 32~B analytic parameters vs 18.9~MB 1M-triangle mesh; 345--666~KB production codecs vs 2.41~MB rabbit OBJ; dense FP32 grid (8.39~MB) is the exception where SDF is larger.")
    A(r"\item \textbf{SDF wins GPU render time when triangle work dominates}: high triangle counts ($\gtrsim 0.1$M at 640$\times$480 for torus), repeated/symmetric/analytic geometry (CSG/procedural expressions average cost independent of source tessellation), and low resolutions where pixel-count ray-marching is cheap.")
    A(r"\item \textbf{Mesh rasterization wins GPU render time for moderate-poly conventional meshes}: rabbit 69k tris at 640$\times$480 (0.083~ms vs 0.105~ms texture SDF, 0.608~ms manual buffer SDF) and 1280$\times$720, because fixed-function vertex assembly/rasterization handles 69k triangles cheaply while every screen pixel pays ray-step/texture costs; at 320$\times$240 the texture SDF approaches/crosses mesh timing but not dramatically.")
    A(r"\item \textbf{Execution-layer bottleneck is dominant}: production generic shader evaluations cost 4--3631~ms; a specialized hardware-texture shader costs 0.105~ms for the same dense field at 640$\times$480 (with the shading caveat), and manual trilinear storage-buffer costs 0.608~ms (5.8$\times$ slower than hardware filtering). Persistent storage compactness does not predict runtime; execution representation, branching, cache access and interpolation method dominate.")
    A(r"\item \textbf{Recommended hybrid policy}: choose mesh rasterization for low/medium-poly non-analytic assets when runtime is primary and storage is acceptable; choose analytic/procedural SDF for analytic/repeated/constructive and very high-poly geometry; choose compact persistent codec + hardware-texture or specialized analytic execution representation for storage-constrained delivery where a one-time load/decode/upload cost can be amortized over frames; never choose a neural/symbol/adaptive generic runtime as a rendering-speed optimization without a specialized execution layer.")
    A(r"\end{itemize}")

    A(r"\section{Recommended Production Architecture and Prioritized Tasks}")
    A(r"\paragraph{Three-layer architecture.} (1) \emph{Persistent compressed representation}: keep compact \code{.sdfc} payloads (or mesh formats) for disk/transfer; optimize \code{coreBytes} and decode complexity. (2) \emph{GPU execution representation}: reconstruct at load/streaming time into a representation specialized for GPU execution — hardware-filtered 3D textures for dense fields, flattened contiguous blocks/pages for adaptive/block codecs, and compiled analytic evaluators/constant buffers for CSG/primitive regions. Store execution buffers independently from the persistent format; measure and report conversion/upload time separately. (3) \emph{Visibility/adaptive LOD}: select per-region representation, precision and LOD from camera, screen-space error and frame budget; skip empty regions and use hardware filtering/conservative bounds. The decision module should use measured Pareto curves rather than file size or node count alone.")
    A(r"\paragraph{Prioritized task list (dependency / expected impact).} Table~\ref{tab:tasks} proposes implementation work in dependency order; none has been implemented in production.")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Proposed implementation tasks, ordered by dependency and expected impact (not yet implemented).}\label{tab:tasks}")
    A(r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}p{0.05\linewidth}p{0.25\linewidth}p{0.34\linewidth}p{0.28\linewidth}@{}}\toprule")
    A(r"\# & Task & Dependency / rationale & Expected impact \\ \midrule")
    A(r"1 & Matched Material Lab mesh rasterizer + full-PBR benchmark & Needed to replace legacy-shading relative times with production-shading matched evidence; no production codec change. & Removes the main remaining measurement gap; validates or revises speed boundaries. \\")
    A(r"2 & Load-time compact-to-execution reconstruction (block\_transform/symbol/adaptive $\to$ FP16 3D texture or flat cache) with conversion timing/quality tests & Builds on measured 5.8$\times$ hardware filtering gain and production compact codecs; charge conversion separately. & Makes compact storage compatible with near-mesh execution latency; produces real cold/steady-state curves. \\")
    A(r"3 & Specialized analytic/procedural execution kernels for CSG and repeated/symmetric regions & Measured 5.45$\times$ speedup on 1.05M-tri torus and 32~B storage; reuse Prompt 15 structural discovery only with isolated validation. & Huge storage and runtime win on aircraft/mechanical/architectural/repeated classes. \\")
    A(r"4 & Adaptive representation/LOD selector with cost model calibrated on actual GPU timings (not surrogate) & Select mesh vs analytic SDF vs texture SDF vs regional hybrid by geometry class, triangle count, resolution, frame budget; human-approved thresholds. & Picks the right representation per asset/region and avoids pathological generic-codec runtime. \\")
    A(r"5 & GPU memory/upload/streaming policy and multi-frame amortization & Texture upload measured 5.96~ms for 4.19~MB; async staging, mip/region streaming, temporal reuse. & Controls cold start and memory pressure; enables large scenes and streaming. \\")
    A(r"6 & Matched expanded quality/correctness suite (shadows, reflection/refraction, normals, topology, ray steps, missed hits, temporal) & Current quality is RGB PSNR/IoU under legacy shading; production needs full PBR and ray-march safety validation. & Ensures no speed win by silhouette/normal loss; satisfies acceptance constraints. \\")
    A(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")

    A(r"\section{Explicit Gaps and Unmeasured Results}\label{sec:gaps}")
    A(r"\begin{enumerate}")
    A(r"\item \textbf{Matched full Material Lab shading for mesh rasterization} has not been implemented; production codec times include PBR/material/detail/shadow branches while isolated mesh/SDF times use identical simplified legacy shading. Absolute production cross-pipeline claims are withheld.")
    A(r"\item \textbf{Actual 640$\times$480 shaded execution of Prompt~16 evolved typed graphs} is missing; only 48$\times$36 scalar/march checks and calibrated surrogates exist, and surrogate/actual evaluation correlation was 0.293.")
    A(r"\item \textbf{Compact-codec-to-execution-texture conversion} for block\_transform, symbol, adaptive, recursive, wavelet, XDF and tensor-train codecs was not implemented in the isolated benchmark; only dense FP32 $\to$ FP16 texture conversion (5.96~ms upload) was measured.")
    A(r"\item \textbf{Hardware performance counters} (memory bandwidth, cache hit rate, occupancy, branch divergence) are unavailable in this RADV environment; only RADV VGPR/SGPR/code-size compiler stats are reported.")
    A(r"\item \textbf{Shadows, reflection, refraction, transparency and full material lab} were not matched between the two isolated pipelines; they are expected to change absolute times and relative weights.")
    A(r"\item \textbf{Multiple geometry classes beyond rabbit and torus} (aircraft high-poly, repeated architecture, scanned vegetation, procedural trees) were not measured under this matched protocol; existing 25-shape prototype data is not a matched render benchmark.")
    A(r"\item \textbf{Motion, temporal reuse, temporal LOD, streaming and multi-object scenes} are unmeasured in the isolated benchmark; production has separate temporal/motion prototypes.")
    A(r"\item \textbf{Energy, thermal, multi-GPU, other vendors/resolutions and browser/display presentation costs} are outside this single-machine RADV study.")
    A(r"\item \textbf{Triangles-background/occlusion and meshes with no analytic structure}: only dense SDF textures and analytic torus were evaluated; regional hybrids per pixel/region remain future work.")
    A(r"\end{enumerate}")

    A(r"\section{Limitations and Threats to Validity}")
    A(r"Timings are hardware timestamps on one integrated AMD Radeon Graphics (RADV REMBRANDT) GPU under shared desktop load with dynamic clocks; absolute sub-millisecond values are sensitive to state, so we used clock warm-up, repeated 256-frame batches, multiple runs and report medians plus spreads in JSON. The isolated rasterizer does not cull backfaces or implement production PBR/material-lab; the isolated SDF uses the legacy diagnostic shading equal to it. Mesh normals are smoothed vertex normals while SDF normals are 4-tap tetrahedral finite differences, yielding a 34.5~dB visual difference (mainly shading normal/detail) despite 0.998 silhouette IoU; this is not a geometric surface-error certification. The torus analytic SDF is exact only for its generated family; rabbit uses the committed $128^3$ FLDD grid. The analytic SDF's 32~B parameter count excludes the shared ~14~KiB SPIR-V executable (amortized across assets) and both mesh/SDF require a renderer pipeline; storage comparisons include this caveat. Evolved representations and generic production codec shading are separate contexts and are not merged into the matched table.")

    A(r"\section{Conclusions}")
    A(r"Prompt task 16 (matched rendering cost) is answered with a defensible split verdict under an isolated, reproducible matched Vulkan benchmark and honest gaps. Storing geometry more compactly does not automatically render faster; the decisive factor is the GPU execution representation. A dense 128$^3$ SDF in a generic production shader costs 4.0~ms, manual storage-buffer traversal costs 0.61~ms in a specialized shader, hardware-trilinear FP16 3D texture traversal costs 0.105~ms (5.8$\times$ faster than buffer) and analytic torus traversal costs 0.068~ms at 640$\times$480, all under identical legacy shading. Hardware mesh rasterization is faster than SDF texture on rabbit (0.083 vs 0.105~ms, 1.27$\times$) and lower-poly torus meshes, while analytic SDF is 5.45$\times$ faster and 590,400$\times$ smaller than the 1.05M-triangle torus at 640$\times$480, with quality 46.1~dB PSNR / 0.999 IoU. The next production steps are prioritized in Table~\ref{tab:tasks}: first a full PBR-matched mesh rasterizer and evolved-graph shaded benchmark, then compact-to-execution hardware-texture reconstruction, analytic/CSG specialization, and a measured adaptive selector. No production codec, shader, runtime or \code{.sdfc} asset was modified; all experimental work is isolated and reviewed through explicit future promotion gates.")

    A(r"\appendix")
    A(r"\section{Artifact and Reproduction Manifest}")
    A(r"- \code{tools/report_prototypes/matched_rendering/matched_bench.cpp}, \code{shaders/}, \code{build.sh}: isolated Vulkan benchmark tool and shaders.")
    A(r"- \code{tools/report_prototypes/matched_rendering/run_matched_benchmark.py}, \code{generate_report.py}: benchmark driver, figure generation and report generation.")
    A(r"- \code{assets/prototypes/matched_rendering_results.json}: raw measurements, quality metrics, RADV stats and existing production codec context.")
    A(r"- \code{docs/report/figures/prototypes/}: benchmark figures and rendered PNG outputs.")
    A(r"- \code{tools/report_prototypes/matched_rendering/RESULTS.md}: browsable Markdown summary.")
    A(r"- Reproduce: \code{bash tools/report_prototypes/matched_rendering/build.sh}; \code{python3 tools/report_prototypes/matched_rendering/run_matched_benchmark.py --runs 3}; \code{python3 tools/report_prototypes/matched_rendering/generate_report.py}; compile this \code{.tex} with pdflatex.")
    A(r"\end{document}")
    TEX_PATH.write_text("\n".join(L) + "\n")

    # Markdown summary
    M: List[str] = []
    B = M.append
    B("# Matched-Cost GPU Rendering Benchmark — Results\n")
    B("Isolated benchmark-design study. Production codecs, shaders, runtime and `.sdfc` assets are unchanged.\n")
    B(f"Raw measurements: `assets/prototypes/matched_rendering_results.json` (schema `{res.get('schema')}`, GPU `{d['640'].get('gpu')}`, runtime `{res.get('runtime_sec', 0):.1f} s`).\n")
    B("## Headline (isolated matched legacy shading)\n")
    B(f"- Rabbit 69,674 triangles, 640x480 medium: mesh raster **{f(s['rabbit_medium_mesh_ms'])} ms**, SDF manual buffer **{f(s['rabbit_medium_sdf_buffer_ms'])} ms**, SDF hardware texture F16 **{f(s['rabbit_medium_sdf_texture_f16_ms'])} ms**; texture/buffer speedup **{f(s['rabbit_texture_vs_buffer_speedup'],2)}x**; texture/mesh ratio **{f(s['rabbit_texture_vs_mesh_ratio'],2)}x**; texture upload **{f(s['rabbit_texture_upload_ms'],2)} ms**.\n")
    B(f"- Rabbit quality: mesh vs SDF texture PSNR **{f(q['rabbit']['mesh_vs_sdf_texture_f16']['psnr_db'],2)} dB**, silhouette IoU **{f(q['rabbit']['mesh_vs_sdf_texture_f16']['silhouette_iou'],4)}**; buffer vs texture PSNR **{f(q['rabbit']['sdf_buffer_vs_sdf_texture_f16']['psnr_db'],2)} dB**.\n")
    B(f"- Torus 1,048,576 triangles, 640x480: mesh **{f(s['torus_1048576_mesh_ms'])} ms** vs analytic SDF **{f(s['torus_analytic_grad_ms'])} ms** (**{f(s['torus_1048576_speedup_sdf_vs_mesh'],2)}x** SDF faster); mesh storage **{fb_exact(s['torus_1048576_mesh_storage_bytes'])} B** vs analytic **32 B** parameters; quality vs 1M mesh **{f(q['torus']['mesh_1M_vs_sdf_analytic_grad']['psnr_db'],2)} dB PSNR**, IoU **{f(q['torus']['mesh_1M_vs_sdf_analytic_grad']['silhouette_iou'],4)}**; crossover **~{f(xovers[640],0) if xovers[640] else '?'} triangles** at 640x480.\n")
    B(f"- Production existing codec context: 25 codecs, core bytes from 2,546 B (analytical, inaccurate) to 8.39 MB; finest GPU render times from 3.98 ms (deflate16) to 3,630.9 ms (rabbit-skeleton neural+NLM). See `assets/algorithms/comparison.json` and Table 1 of the report; production timings include Material Lab shading and are not directly comparable to isolated legacy shading.\n")
    B("\n## Figures\n")
    for fg in res.get("figures", []):
        B(f"- `{fg['path']}` — {fg['caption']}")
    B("\n## Key limitations / gaps\n")
    for x in res.get("limitations", []):
        B(f"- {x}")
    B("\n## Takeaways\n")
    B("- Storage compactness is not execution compactness: generic production SDF shaders cost 4–3631 ms, while a specialized hardware-texture execution representation costs 0.105 ms for the same dense field at 640x480 (shading caveat).")
    B("- Hardware texture filtering is ~5.8x faster than manual storage-buffer trilinear sampling with negligible image error; it brings SDF near mesh rasterization on rabbit.")
    B("- Analytic/very-high-poly geometry (1M-triangle torus) is a decisive simultaneous storage/runtime win for analytic SDF; low/medium-poly meshes such as rabbit are faster with hardware rasterization at 640x480 and 1280x720.")
    B("- Recommended production direction: three-layer persistent / GPU execution / visibility-LOD architecture with a measured adaptive selector; first implement full PBR-matched mesh rasterizer and evolved-graph shaded benchmarks, then compact-to-texture reconstruction and analytic/CSG kernels.")
    A_written = MD_PATH.write_text("\n".join(M) + "\n")
    print(f"wrote {TEX_PATH} ({len(L)} lines) and {MD_PATH}")


if __name__ == "__main__":
    main()
