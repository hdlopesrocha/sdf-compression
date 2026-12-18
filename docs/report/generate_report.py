#!/usr/bin/env python3
"""Generate the LaTeX technical report from the measured benchmark data.

Reads assets/algorithms/comparison.json and docs/BENCHMARK.md (synthetic symmetry test),
fills LaTeX tables, and writes docs/report/technical_report.tex. Figures are produced by
docs/report/generate_figures.py; public-domain images live in figures/public_domain/.
Compile with:
    cd docs/report && pdflatex technical_report && bibtex technical_report && pdflatex technical_report && pdflatex technical_report
"""
import json, os, re

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

with open(os.path.join(ROOT, "assets", "algorithms", "comparison.json")) as f:
    DATA = json.load(f)
ALGS = {a["name"]: a for a in DATA["algorithms"]}
ORDER = ["none", "uniform16", "deflate16", "narrowband", "wavelet", "recursive", "analytical", "hybrid"]
PRETTY = {
    "none": "None (uncompressed)", "uniform16": "Uniform16", "deflate16": "Deflate16",
    "narrowband": "Narrow-band", "wavelet": "Wavelet", "recursive": "Recursive (parent-predicted)",
    "analytical": "Analytical", "hybrid": "Hybrid (octree + LOD)",
}

def kb(x): return x / 1024.0
def fnum(x, d=2): return f"{x:.{d}f}"
def sci_tex(x, digits=2):
    m, e = f"{x:.{digits}e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"

# Optional symmetry benchmark numbers from docs/BENCHMARK.md
sym = {
    "enabled_nodes": "969", "enabled_res": "964", "enabled_rms": "0.000401",
    "enabled_max": "0.001852", "enabled_normal": "1.56", "enabled_iou": "0.9982", "enabled_kb": "103.2",
    "disabled_nodes": "1961", "disabled_res": "1960", "disabled_rms": "0.000399",
    "disabled_max": "0.001846", "disabled_normal": "1.56", "disabled_iou": "0.9982", "disabled_kb": "207.9",
}
bench_path = os.path.join(ROOT, "docs", "BENCHMARK.md")
if os.path.exists(bench_path):
    txt = open(bench_path).read()
    m1 = re.search(r"\| Symmetry enabled \|.*?\| (\d+) \| (\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", txt)
    m2 = re.search(r"\| Symmetry disabled \|.*?\| (\d+) \| (\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", txt)
    if m1:
        sym.update(enabled_nodes=m1.group(1), enabled_res=m1.group(2), enabled_rms=m1.group(3), enabled_max=m1.group(4),
                   enabled_normal=m1.group(5), enabled_iou=m1.group(6), enabled_kb=m1.group(7))
    if m2:
        sym.update(disabled_nodes=m2.group(1), disabled_res=m2.group(2), disabled_rms=m2.group(3), disabled_max=m2.group(4),
                   disabled_normal=m2.group(5), disabled_iou=m2.group(6), disabled_kb=m2.group(7))

# ----------------------------------------------------------------- tables
def storage_table():
    rows = []
    short = {
        "none": "dense FP32 grid (trilinear)",
        "uniform16": "dense FP16 grid (trilinear)",
        "deflate16": "FP16 grid + zlib/deflate",
        "narrowband": "sparse FP16 bricks + $32^3$ proxy",
        "wavelet": "dilated sparse Haar/WHT + int8",
        "recursive": "parent-predicted local models + quantized corrections",
        "analytical": "primitive CSG expression graph",
        "hybrid": "CSG base + adaptive octree residuals",
    }
    for n in ORDER:
        a = ALGS[n]
        rows.append(
            f"\\texttt{{{n}}} & {short[n]} & {kb(a['coreBytes']):.1f} & {a['ratioVsGrid']:.2f}$\\times$ & "
            f"{a['ratioVsMesh']:.2f}$\\times$ & {kb(a['fileBytes']):.1f} & {kb(a['storedFieldBytes']):.1f} & "
            f"{kb(a['runtimeFieldBytes']):.1f} & {a['compressSec']:.2f} & {a['lods']} \\\\"
        )
    return "\n".join(rows)

def accuracy_table():
    rows = []
    for n in ORDER:
        a = ALGS[n]
        rows.append(
            f"\\texttt{{{n}}} & {a['sdfRms']:.6f} & {a['sdfMax']:.6f} & {a['surfaceMean']:.6f} & "
            f"{a['surfaceRms']:.6f} & {a['surfaceMax']:.6f} & {a['normalMeanDeg']:.2f} & {a['gradDev']:.3f} & "
            f"{a['iou']:.4f} & {a['componentsRef']}/{a['componentsComp']} & {a['thinRecall']:.3f} & "
            f"{'SAT.' if a['thresholdSatisfied'] else 'UNSAT.'} \\\\"
        )
    return "\n".join(rows)

def perf_table():
    rows = []
    for n in ORDER:
        a = ALGS[n]
        rows.append(
            f"\\texttt{{{n}}} & {a['hitRate']*100:.1f}\\% & {a['avgSteps']:.2f} & {a['finestRayMs']:.2f} & "
            f"{a['autoAvgLod']:.2f} & {a['autoRayMs']:.2f} \\\\"
        )
    return "\n".join(rows)

def lod_table():
    rows = []
    for n in ["hybrid", "recursive", "wavelet"]:
        for p in ALGS[n]["perLod"]:
            rows.append(
                f"\\texttt{{{n}}} & {p['lod']} & {p['surfaceRms']:.6f} & {p['surfaceMax']:.6f} & "
                f"{p['normalMeanDeg']:.2f} & {p['iou']:.4f} \\\\"
            )
    return "\n".join(rows)

def full_lod_table():
    rows = []
    for n in ORDER:
        for p in ALGS[n]["perLod"]:
            rows.append(
                f"\\texttt{{{n}}} & {p['lod']} & {p['surfaceRms']:.6f} & {p['surfaceMax']:.6f} & "
                f"{p['normalMeanDeg']:.2f} & {p['iou']:.4f} \\\\"
            )
    return "\n".join(rows)

def json_asset_value(n, key):
    return ALGS[n][key]

tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=2.2cm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{amsmath,amssymb}
\usepackage{xcolor}
\usepackage{hyperref}
\usepackage{url}
\usepackage{microtype}
\usepackage{caption}
\usepackage{subcaption}
\usepackage{float}
\usepackage{enumitem}
\usepackage{array}
\usepackage{longtable}
\usepackage[numbers,sort&compress]{natbib}
\usepackage{tikz}
\urlstyle{same}
\hypersetup{colorlinks=true,linkcolor=blue!50!black,citecolor=green!35!black,urlcolor=blue!55!black}
\setlength{\parskip}{2pt}
\setlist[itemize]{leftmargin=1.3em,itemsep=1pt,topsep=2pt}

\title{\textbf{Multi-Algorithm Signed Distance Field Compression\\with GPU-Accelerated Level of Detail and Real-Time Comparison}}
\author{SDF Compression Project --- Technical Report}
\date{December 2026}

\begin{document}
\sloppy
\maketitle

\begin{abstract}
We present a GPU-accelerated C++20/Vulkan system that compresses triangle meshes into executable, hierarchical signed distance field (SDF) assets and compares eight SDF compression algorithms under one validation and rendering pipeline. The implemented methods span the no-compression baseline (dense $128^3$ FP32 grid), dense FP16 quantization, zlib/deflate entropy coding of the FP16 grid, sparse narrow-band brick storage, sparse 3D Haar/Walsh--Hadamard wavelet coding, a purely analytical constructive-solid-geometry (CSG) expression graph, a hybrid analytical base plus adaptive octree with progressive shared-vertex trilinear residuals, and a recursive parent-predicted hierarchy whose regions select compact constant/linear/quadratic/windowed-spectral/analytical-root models while children store only quantized corrections relative to their parent. On the Stanford bunny mesh (69{,}674 triangles, normalized cubic domain $\pm 0.62$, $128^3$ reference grid), measured core payloads range from 2.5~KB (analytical CSG, which does not meet the geometry thresholds) to 8{,}193.1~KB (no compression, surface RMS $3.0\times10^{-4}$). Narrow-band bricks with a $32^3$ FP16 far-field proxy give a $@@NB_RATIO@@\times$ reduction versus the uncompressed grid at the same surface accuracy, sparse wavelet coding with 26-neighbour detail dilation gives $@@WAVE_RATIO@@\times$ at surface RMS $@@WAVE_RMS_SCI@@$ and normal error $@@WAVE_NORMAL@@^\circ$ with five progressive LODs, the hybrid representation gives $1.21\times$ with five LODs, surface RMS $1.51\times10^{-3}$, mean normal error $9.13^\circ$, and validated safe temporal transitions, and the recursive representation gives $@@REC_RATIO@@\times$ with five LODs, surface RMS $@@REC_RMS_SCI@@$, normal error $@@REC_NORMAL@@^\circ$, @@REC_COEFFS@@ quantized coefficients, smooth cross-region blending, and separately stored empirical and Lipschitz+covering certified bounds. We report compression ratios, GPU validation metrics (volume, surface, normal, topology), rendering timings and traversal/evaluation counts, LOD progression, and honest threshold-feasibility results. A versioned \texttt{.sdfc} format (v1.2), an automated 101-check test suite, a CLI comparison benchmark, and a GLFW/Vulkan/ImGui editor supporting single, split-screen, and wipe comparisons of multiple algorithms in real time complete the system. We also review the related literature, quote primary sources, and include public-domain illustrations (CC0) with attribution.
\end{abstract}

\tableofcontents

\section{Introduction}
\label{sec:intro}

A signed distance field (SDF) represents a solid $\Omega \subset \mathbb{R}^3$ by a scalar function $f:\mathbb{R}^3\to\mathbb{R}$ whose zero level set is the boundary $\partial\Omega$, with negative values inside and positive values outside. Because an ideal SDF satisfies the eikonal equation $|\nabla f| = 1$ almost everywhere, it is 1-Lipschitz and supports sphere tracing~\cite{hart1996sphere}, collision queries, and constructive operations without re-meshing. Implicit distance representations trade explicit connectivity for volumetric data; a raw $128^3$ or $256^3$ FP32 grid costs 8--64~MB and scales cubically with resolution. The central question of this report is therefore how to store an SDF compactly while preserving a dynamically queryable, GPU-evaluable function and, ideally, progressive levels of detail.

This project implements and compares eight representations behind one GPU evaluator, validation harness, binary format, and interactive viewer:
\begin{enumerate}[label=(\arabic*)]
  \item \textbf{None} (no compression): dense $128^3$ FP32 grid with trilinear interpolation, our accuracy and size baseline.
  \item \textbf{Uniform16}: dense $128^3$ IEEE FP16 grid with trilinear interpolation.
  \item \textbf{Deflate16}: FP16 grid compressed with zlib/DEFLATE for storage and inflated into a GPU grid at load time~\cite{deutsch1996zlib,deutsch1996deflate}.
  \item \textbf{Narrow-band}: sparse $8^3$-cell bricks around the zero isosurface with FP16 corner samples, per-brick sign bits, and a compact $32^3$ FP16 far-field distance proxy.
  \item \textbf{Wavelet}: sparse 3D Haar/Walsh--Hadamard wavelet transform with 26-neighbour detail-cell dilation, per-level presence bitsets, popcount prefix ranks, per-level int8 quantization, and progressive reconstruction LODs~\cite{haar1910theorie,mallat1989theory}.
  \item \textbf{Recursive} (parent-predicted): an adaptive octree whose root and internal/leaf nodes store compact local models (constant, linear, quadratic, windowed-spectral, or analytical-root expression); children store only quantized corrections relative to the inherited parent field, with conservative classification, smooth hierarchical blending, and LOD activation.
  \item \textbf{Analytical}: shared primitive dictionary and postfix CSG expression graph with GPU primitive discovery, no residual storage~\cite{ricci1973constructive}.
  \item \textbf{Hybrid}: the analytical base as LOD~0 plus an adaptive octree carrying progressive shared-vertex trilinear residual cells for higher LODs, with GPU spectral/wavelet guidance and symmetry folding~\cite{frisken2000adfs,laney2002multiresolution,museth2013vdb}.
\end{enumerate}
All representations share the same GPU runtime: the \texttt{.sdfc} asset supplies either an expression/octree/residual hierarchy or a packed algorithm field (dense grid, narrow-band bricks, wavelet levels), and compute shaders evaluate it during sphere tracing, normals, shadows/reflections, picking, and field queries. The editor can load multiple algorithm assets and compare them side by side in real time (split-screen or wipe), while a CLI benchmark writes per-algorithm metrics, images, and JSON summaries.

Our contributions are: (i) a documented survey and taxonomy of SDF compression approaches (Section~\ref{sec:related}), (ii) a compact GPU-oriented storage format and evaluator covering eight algorithms including an explicit no-compression baseline and the recursive parent-predicted model, (iii) measured compression/accuracy/runtime benchmarks with per-LOD validation on a non-trivial scanned mesh, (iv) a real-time multi-algorithm comparison editor, and (v) a reproducible technical report with public-domain figures and literature citations.

\section{Related Work}
\label{sec:related}

\subsection{Implicit surfaces, distance fields, and rendering}
Constructive solid geometry (CSG) builds shapes from primitives combined by boolean operations~\cite{ricci1973constructive}; soft objects and implicit blending extend this to smooth unions~\cite{wyvill1986soft}. Level-set methods evolve implicit functions on grids~\cite{osher2003level}, and volumetric range-image fusion estimates signed distances around scanned surfaces before extracting meshes with Marching Cubes~\cite{lorensen1987marching,curless1996volumetric}. Hart's sphere tracing~\cite{hart1996sphere} marches along a ray using the distance value as a safe step length, which makes direct ray tracing of SDFs practical on GPUs. The CC0 diagram in Figure~\ref{fig:sphere_tracing} (quoted metadata: ``Scheme explaining the principle of operation of steps of tracing spheres'') illustrates this process~\cite{vyrii2026sphere}. Our runtime uses sphere tracing with a conservative step scale, central-difference normals, and optional secondary rays.

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.72\textwidth]{figures/public_domain/sphere_tracing.png}
  \caption{Public-domain illustration of sphere tracing (CC0~1.0, Vyrii, Wikimedia Commons~\cite{vyrii2026sphere}). Each sphere is a distance bound around a ray sample; the ray advances to the sphere boundary.}
  \label{fig:sphere_tracing}
\end{figure}

\subsection{Sparse, adaptive, and compressed distance fields}
Sparse and adaptive representations avoid storing the full volume. Octrees~\cite{meagher1980octree} and adaptive mesh refinement~\cite{berger1984amr} concentrate cells where detail is needed; adaptively sampled distance fields (ADFs) store distances in a hierarchy of cells and reconstruct values as needed~\cite{frisken2000adfs}. Sparse voxel octrees (SVOs)~\cite{laine2010svo} encode geometry in a compact DAG/tree for GPU traversal. For level sets, the DT-Grid~\cite{nielsen2006dtgrid}, hierarchical run-length encoded (H-RLE) level sets~\cite{houston2006hrle}, and OpenVDB~\cite{museth2013vdb} store only narrow-band or active topology. Nielsen et al.~\cite{nielsen2007outofcore} add value compression and out-of-core paging; their abstract states: \emph{``We also demonstrate that our compression techniques out-perform state-of-the-art compression algorithms for narrow bands.''} Our narrow-band implementation follows the narrow-band level-set idea with $8^3$-cell bricks, FP16 corner samples, and a sign bit for absent bricks; it keeps the design simple enough for direct GPU random access and comparison against dense baselines.

Wavelet-compressed signed-distance volumes were proposed by Laney et al.~\cite{laney2002multiresolution}. They write: \emph{``We present a surface compression method that stores surfaces as wavelet-compressed signed-distance volumes.''} and \emph{``Our method progressively compresses surfaces without the re-meshing that is required by subdivision based approaches.''} Their work uses B-spline wavelets, distance-based thresholding, and zerotree coding. Jones~\cite{jones2004distance} compares entropy coding, lossless/lossy Haar transforms, and a linear vector-transform predictor for distance fields, reporting that \emph{``The algorithm predicts each voxel value linearly based upon two previous voxels chosen from one of 13 directions which have been previously computed''} and that his lossless predictor reaches roughly one third of the size of entropy encoders and compares with lossy wavelets that zero about 75\% of coefficients. These studies motivate our sparse wavelet implementation and entropy-coded dense baseline; we implement a direct sparse 3D Haar/Walsh--Hadamard coder rather than zerotree or vector-transform predictive coding, and discuss both as future extensions.

\subsection{Transform coding, quantization, and entropy coding}
The Haar basis~\cite{haar1910theorie} and multiresolution wavelet theory~\cite{mallat1989theory,daubechies1988orthonormal,sweldens1998lifting} provide sparse multiscale decompositions for smooth signals. Our wavelet algorithm uses a 3D Walsh--Hadamard (Haar) transform per $2\times2\times2$ parent cell, thresholds cells by their largest detail coefficient, dilates significant cells by one 26-neighbour pass, and stores per-level int8 quantized coefficients with presence bitsets and rank lookup. The sparsity of natural distance fields in transform domains connects to compressed sensing~\cite{candes2006compressed,donoho2006compressed}, although our thresholding is deterministic magnitude thresholding rather than optimization-based recovery. The runtime SDF also exhibits strong low-frequency structure analyzed by our GPU 3D FFT~\cite{cooley1965fft} (used as refinement guidance in the hybrid algorithm). FP16 follows IEEE~754~\cite{ieee754}; zlib/DEFLATE follow RFCs~1950/1951~\cite{deutsch1996zlib,deutsch1996deflate}. We do not implement arithmetic/ANS or zerotree entropy coding for narrow-band or wavelet payloads yet; our \texttt{deflate16} baseline demonstrates offline entropy coding and its decompression-before-use trade-off.

\subsection{Level of detail, symmetry, and neural alternatives}
Hierarchical LOD has a long history in graphics~\cite{clark1976hierarchical,luebke2003lod}, including progressive meshes~\cite{hoppe1996progressive} and geometry compression~\cite{deering1995geometry,taubin1998geometric}. Our hybrid representation makes LOD intrinsic to the compressed SDF: LOD~0 is a procedural CSG expression, and higher LODs activate residual depths stored in an adaptive octree. Per-leaf selection uses perspective/orthographic screen-space error, hysteresis, per-region overrides, and validated temporal transitions. Symmetry detection and folding~\cite{podolak2006symmetry,mitra2006symmetry} halve storage for bilaterally symmetric domains; our synthetic test demonstrates this. We also surveyed neural implicit representations---DeepSDF~\cite{park2019deepsdf}, Occupancy Networks~\cite{mescheder2019occupancy}, NeRF~\cite{mildenhall2020nerf}, Neural Geometric LOD~\cite{takikawa2021nglod}, and instant NGP hash encodings~\cite{muller2022instant}. These methods can achieve very small models for specific shape distributions but require training and do not guarantee exact distance semantics or deterministic conservative error bounds; they are surveyed here and left for future comparative integration.

\subsection{Public-domain SDF illustration}
Figure~\ref{fig:sdf_duck} reproduces a public-domain (CC0) illustration of a discrete 2D signed distance field by Drummyfish~\cite{drummyfish2020sdf}. The author's file description reads: \emph{``This is an image visualizing a discrete 2D signed distance field (SDF).''} Crosses mark sample centers and circles visualize stored distance magnitudes. It is the 2D conceptual counterpart of the 3D grids, bricks, and wavelet detail cells compared in this report.

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.52\textwidth]{figures/public_domain/sdf_duck.png}
  \caption{Public-domain (CC0~1.0) illustration of a discrete 2D signed distance field by Drummyfish, Wikimedia Commons~\cite{drummyfish2020sdf}.}
  \label{fig:sdf_duck}
\end{figure}

\section{Theoretical Background}
\label{sec:theory}

For a closed surface $\partial\Omega$, the signed distance is $f(p) = s(p)\min_{q\in\partial\Omega}\|p-q\|_2$ with negative sign inside. It obeys $\|\nabla f\|=1$ away from the medial axis. A regular grid with $N^3$ samples at $p_{ijk} = g_{\min} + (i,j,k)/(N-1)\odot(g_{\max}-g_{\min})$ is evaluated by trilinear interpolation of the eight surrounding samples; the $N=128$ domain $g_{\min}=-0.62\cdot\mathbf{1}, g_{\max}=+0.62\cdot\mathbf{1}$ has voxel spacing $\approx 0.00976$ and an uncompressed FP32 payload of $128^3\cdot4 = 8{,}388{,}608$~B (8{,}192~KB). FP16 storage halves that payload; near the zero surface, half precision has sub-millimetre-scale resolution for normalized offsets, and we measured no surface degradation relative to FP32 in our $(10^{-3})$-scale metric.

\paragraph{Sphere tracing.} Starting at a ray origin $p_0$ outside the surface, sphere tracing iterates
\begin{equation}
  p_{n+1} = p_n + r(p_n)\,d,\qquad r(p)=f(p)>0,
\end{equation}
or a conservatively scaled step $s f(p_n)d$ with $s<1$. A hit is declared when $f(p)<\epsilon$; normals are estimated by central differences with step $\delta$:
$\mathbf{n} \approx \nabla f(p)/\|\nabla f(p)\|$, $g_x=(f(p+\delta e_x)-f(p-\delta e_x))/(2\delta)$.

\paragraph{Adaptive octree and trilinear residuals.} The hybrid algorithm starts from an analytical base $B(p)$ given by a postfix expression graph. On each octree depth $d$, active cells form a continuous piecewise-trilinear correction field $C_d(p)$ with eight corner values $c_0,\dots,c_7$ per cell, evaluated at normalized cell coordinate $u\in[-1,1]^3$:
\begin{equation}
  C_d(p) = \sum_{i=0}^{7} c_i \,\phi_i(u),\qquad
  \phi_0(u)=\tfrac14(1-u_x)(1-u_y)(1-u_z),\quad\ldots
\end{equation}
Corner values at shared lattice vertices are averaged across incident active cells, giving $C^0$ continuity. Exposed faces next to coarser leaves are constrained to zero, refinement is dilated by one face-neighbour, and gradient limiting keeps the combined field locally 1-Lipschitz. The LOD-$k$ field is
\begin{equation}
  D_k(p) = B(p) + \sum_{\substack{\text{path nodes }n\\ \operatorname{depth}(n)\le \ell_k,\; \operatorname{depth}(n)>0}} w_n\,C_{\operatorname{depth}(n)}(p),
  \label{eq:lodfield}
\end{equation}
where $w_n\in[0,1]$ is the runtime activation weight of node $n$ and $\ell_k$ is the depth threshold of LOD~$k$. Depth thresholds for the balanced preset are $\ell = \{0,3,4,5,6\}$; LOD~0 therefore uses only the analytical expression. Internal and leaf nodes store conservative per-LOD error bounds and measured RMS errors, aggregated bottom-up.

\paragraph{Narrow band.} For a band half-width $b$, bricks whose samples fall within $|f|\ge b$ and have uniform sign are represented by a single sign bit; samples inside active bricks are clamped to $[-b,b]$ and stored as FP16. This is the usual narrow-band level-set trade-off: exact topology and surface values near $\partial\Omega$, but only approximate values far from the surface. To fix the poor far-field behavior of a constant $\pm b$ fallback without storing a full volume, absent bricks evaluate a compact $32^3$ FP16 coarse distance proxy sampled from the reference grid, trilinearly interpolated and scaled by 0.95 to remain conservative for sphere tracing. With $8^3$-cell bricks ($9^3=729$ corner samples per brick including shared boundary samples), $(127/8)^2=16$ bricks per axis, and $b=0.10$, @@NB_KEPT@@ of 4{,}096 bricks are stored for the bunny plus the 64~KB coarse proxy.

\paragraph{Sparse 3D Haar/Walsh--Hadamard wavelets.} Consider a parent cell with eight child values $v_b$, $b\in\{0,\ldots,7\}$ indexed by bits $(b_x,b_y,b_z)$. The mean and seven detail coefficients are
\begin{equation}
  \mu = \frac18\sum_{b=0}^7 v_b,\qquad
  c_m = \frac18\sum_{b=0}^7 (-1)^{\operatorname{popcount}(m\mathbin{\&} b)}\,v_b,\quad m=1,\ldots,7,
\end{equation}
with exact inverse $v_b = \mu + \sum_{m=1}^7 (-1)^{\operatorname{popcount}(m\&b)}\,c_m$. Applying this recursively from $128^3$ down to $1^3$ yields $1+\sum_{\ell=1}^{7}8^{\ell-1}$ parent cells across levels (299{,}593 cells for $N=128$). A parent cell is significant at level $\ell$ if $\max_m|c_m|>\tau$ ($\tau=0.0038$ by default); significant cells are dilated by one 26-neighbour pass in the level's cell grid, and every cell in the dilated set stores its seven coefficients as signed int8 values with a per-level scale $s_\ell=\max|c_m|$ (dequantized as $\operatorname{round}(127\,c_m/s_\ell)\cdot s_\ell/127$). Dilation keeps small residual details in cells adjacent to significant cells, preventing sharp gradient jumps across cell boundaries (without it, cell thresholding produced visible cracks and a $16.34^\circ$ normal error; dilation reduces this to $@@WAVE_NORMAL@@^\circ$). A presence bit per parent cell, a per-32-bit-word popcount prefix array, and rank arithmetic locate coefficients in $O(1)$ memory reads. Each LOD~$k$ reconstructs levels up to cutoff $L_k\in\{3,4,5,6,7\}$; the finest LOD (cutoff 7) is trilinearly sampled from the reconstructed $128^3$ grid (eight sparse voxel reconstructions per field query). This representation is a first-generation Haar/wavelet coder with spatially dilated cell thresholding; its strengths, residual boundary effects, and runtime cost are measured in Section~\ref{sec:results}.

\paragraph{Primitive expression graph.} The analytical representation is a postfix instruction stream over a shared dictionary of nine primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane). Each instance stores an affine world-to-local transform, fold flags (mirror, repetition, radial), and a conservative distance scale; instructions combine operands through union, intersection, subtraction, and smooth variants (polynomial smooth minimum/maximum with radius $k$). GPU primitive discovery fits candidates to error clusters using batched candidate evaluation and workgroup reductions; expressions are deduplicated and pruned before evaluation.

\paragraph{Runtime LOD selection and evaluation LOD.} For each leaf and each LOD $k$, the perspective screen-space error is
\begin{equation}
  \mathrm{SSE}_k = \frac{e_k\,H}{2\,\max(d_{\text{cam}}-\text{halfExt},d_{\min})\,\tan(\mathrm{fov}/2)}
\end{equation}
where $e_k$ is the conservative per-LOD bound and $H$ the viewport height; for orthographic projection we use $\mathrm{SSE}_k = e_k H / H_{\text{ortho}}$. The selection shader chooses the lowest LOD satisfying the target pixel error, clamps by min/max/available LODs, supports manual global LOD, distance fallback, hysteresis, per-node ancestor overrides, and temporal blending. Independent evaluation LOD configurations (residual term budget 0/1/2, reduced precision, maximum steps, step scale, hit epsilon, sampling effort, primitive budget) are provided separately for primary, secondary, reflection, refraction, shadow, collision, and physics operations.

\paragraph{Recursive parent-predicted hierarchy.} For a node $n$ with centre $c_n$, half-size $h_n$, local coordinate $u=(p-c_n)/h_n\in[-1,1]^3$ and parent $\operatorname{par}(n)$, the stored model $M_n$ approximates the residual relative to the full parent approximation $S_{\operatorname{par}(n)}(p)=\sum_{a\in\operatorname{anc}(n)}M_a(p)$:
\begin{equation}
  M_n(p)\approx f_{\mathrm{ref}}(p)-S_{\operatorname{par}(n)}(p),\qquad
  S_n(p)=S_{\operatorname{par}(n)}(p)+M_n(p).
  \label{eq:recursive}
\end{equation}
Root and internal nodes also store a model so every descendant refines an increasingly accurate parent; leaf models are constant $1$, linear $x,y,z$ (4 coefficients), quadratic with $x^2,xy,xz,y^2,yz,z^2$ (10), a windowed tensor cosine basis $\cos(i\pi(u_x+1)/2)\cos(j\pi(u_y+1)/2)\cos(k\pi(u_z+1)/2)$ with an adaptively selected mode bitmask (up to the configured spectral budget), or, at the root, the GPU-discovered CSG expression graph. Coefficients are quantized with 8/16/32-bit signed fixed-point or FP32 and per-node step, and all error checks use the decoded quantized values. The model tree uses isotropic cells and stores only descriptors/coefficients, never dense per-region volumes. Candidate selection picks the cheapest model meeting the region error target, or subdivides; the memory budget is hard-enforced during construction and overloaded branches are explicitly marked budget-limited.

For continuity across cells of different adaptive depth and across LOD transitions, an internal node blends its octant children with axis smoothstep weights $w_+(u_i)=\mathrm{smoothstep}((u_i+\delta)/(2\delta))$ and $w_-=1-w_+$ over a small band $[-\delta,\delta]$ around the node midplanes; the eight products form a partition of unity and points away from midplanes follow a single path. The GPU evaluator traverses the flattened \texttt{GpuNode} tree iteratively with a bounded per-workgroup stack (shared-memory stack entries, visited-node cap), inheriting the parent value where a child model is inactive or the stack/visit bound is reached. LOD~$k$ activates models at octree depth $\le\ell_k$ via the existing \texttt{lod\_select}/\texttt{lod\_activate} pipeline; evaluation budgets truncate model degree (\texttt{residualTerms}), apply half-precision decoding, and choose conservative near-hit fallbacks.

\paragraph{Recursive error certification.} For each node we store (i) \emph{empirical} max/RMS error over a local $5^3$ lattice, used for model selection and LOD heuristics; (ii) a \emph{Lipschitz+covering certified} error upper bound from the local model error plus $(L_{\mathrm{ref}}+L_{\mathrm{model,path}})\,r_{\mathrm{cov}}+\epsilon$ where $r_{\mathrm{cov}}=\sqrt{3}h_n/(2(N_l-1))$ is the $5^3$ lattice covering radius and $L_{\mathrm{ref}}$ is a global Lipschitz bound of the trilinear reference grid computed from maximum finite differences; and (iii) a conservative classification flag when all lattice samples lie more than $L_{\mathrm{ref}}r_{\mathrm{cov}}$ away from zero, guaranteeing no zero crossing under the reference Lipschitz bound. The expression-root candidate is explicitly marked empirical rather than certified. Certified bounds are deliberately conservative because path Lipschitz constants accumulate along adaptive depths; they are reported separately and are never presented as measured errors.

\section{System Architecture and GPU Implementation}
\label{sec:system}

Figure~\ref{fig:pipeline} summarizes the pipeline. Mesh preprocessing normalizes the model, checks winding, closes boundary loops (the Stanford bunny has five boundary loops capped with 223 triangles, yielding 35{,}952 vertices and 69{,}674 triangles), and samples area-weighted surface points. A GPU compute BVH is built from Morton codes sorted by an in-place bitonic sort, followed by bottom-up AABB construction. A $128^3$ GPU reference SDF grid is computed from closest-point queries and a robust 3-ray majority parity sign. The hybrid path then runs spectral analysis (3D Stockham line FFT power spectrum and 3D Haar wavelet energy) and symmetry/repetition detection via GPU correlation, GPU primitive discovery/fitting, and the adaptive octree residual pipeline (per-depth cell fitting, occurrence generation and sort, shared-vertex averaging, Lipschitz limiting/smoothing, sparse compaction, prefix-sum child allocation, error bounds). The alternative algorithms are constructed from the downloaded reference grid in dedicated modules (dense packing, quantization, DEFLATE compression, brick extraction, wavelet transform and thresholding), while the recursive compressor runs on the CPU over that same cached GPU reference field (via \texttt{GpuReference::sampleGridCPU}) and reuses GPU spectral analysis and primitive discovery.

\begin{figure}[htbp]
  \centering
  \includegraphics[width=\textwidth]{figures/architecture_pipeline.png}
  \caption{Implemented pipeline: mesh preprocessing, GPU BVH and reference SDF, selectable compression algorithms, GPU validation, versioned serialization, GPU runtime LOD evaluation/rendering, and the real-time comparison editor.}
  \label{fig:pipeline}
\end{figure}

\paragraph{GPU validation.} The validator evaluates every LOD on the GPU. It computes volume SDF error against the reference grid (strided subsample), surface displacement and normal error at the mesh samples (including gradient magnitude deviation), topology metrics on a $48^3$ occupancy grid with GPU connected-component labels and thin-feature recall, and a transition blend test at $\alpha=0.5$ between the last two LODs (surface displacement, gradient deviation, normal error, sign flips). Threshold feasibility is reported explicitly: measured thresholds can be satisfied while a separate conservative refinement target is reported as not met rather than hidden.

\paragraph{Versioned asset format.} Assets use a 20-byte header (magic \texttt{SDFC}, 32-bit version \texttt{major<<16|minor}, flags, CRC32 over the body, section count) followed by length-prefixed chunks: \texttt{INFO}, \texttt{EXPR}, \texttt{OCTREE} (compact 52-byte nodes with FP16 statistics), \texttt{BOUNDS}, \texttt{META}, \texttt{VALID}, optional \texttt{REFSURF}/\texttt{REFGRID}, and a \texttt{FLDD} field chunk (evaluator type 5 for recursive models; types 1--4 for dense/narrow-band/wavelet). Format v1.2 appends recursive statistics to \texttt{META} while remaining backward compatible with v1.1 assets. Unknown chunks are skipped; newer major versions are rejected; newer minor versions are accepted; corrupt payloads fail the CRC32 check. All algorithms produce the same required chunks, so one runtime loader handles every asset.

\paragraph{GPU runtime and interactive comparison.} The runtime uploads the expression, octree, residuals, bounds, algorithm field words, and optional reference grid. Each rendered frame executes \texttt{lod\_select}, \texttt{lod\_activate}, and \texttt{raymarch} compute passes with hardware timestamp queries. For grid/wavelet/recursive assets, the raymarch shader branches to the corresponding evaluator: the shared recursive field include traverses the flattened model tree with smooth octant blending, cached shared-memory stack and bounded traversal, and falls back to full evaluation quality/finer models near uncertain hits; wavelet LOD selection reads the root node's selected LOD and blends levels during validated transitions. A field-query compute shader supports arbitrary point queries under collision/physics evaluation configs. The GLFW/Vulkan/ImGui editor displays a real-time algorithm comparison table (size, ratio, RMS, max, normal, IoU, live ray time and LOD), buttons to compress all algorithms from the UI, and single/split/wipe viewports that render two independent runtimes every frame with synchronized camera and runtime settings (Figure~\ref{fig:gui}).

\paragraph{Implementation scope note.} The GPU performs BVH/reference-SDF construction, spectral/symmetry analysis, primitive discovery, octree residual fitting, validation, LOD selection/activation, ray marching, and field queries. The alternative grid/brick/wavelet payload construction runs on the CPU from the downloaded GPU reference grid (taking tens of milliseconds for $128^3$, e.g.\ wavelet build $\approx0.05$~s); this is an explicit engineering trade-off in the current implementation and a clear target for future GPU porting.

\paragraph{Quality and correctness fixes.} Investigation of the first benchmark revealed three concrete problems, all fixed here: (1) narrow-band far-field error was dominated by the constant $\pm b$ fallback, fixed with the $32^3$ conservative proxy described above (volume RMS $0.1906\to@@NB_SDF_RMS@@$, max $0.6638\to@@NB_SDF_MAX@@$, average ray steps $6.22\to@@NB_STEPS@@$); (2) wavelet cell thresholding left sharp residual discontinuities at cell boundaries (normal error $16.34^\circ$), improved by 26-neighbour detail-cell dilation (normal error $@@WAVE_NORMAL@@^\circ$, max error $@@WAVE_MAX@@$, IoU $@@WAVE_IOU@@$, payload $+404$~KB); and (3) the optional reflection tracer evaluated the reflected surface normal at the wrong position; it now evaluates at the true reflected hit point (ray origin plus $t$ along the reflected direction), verified by a sampling-effort-3 render test.

\paragraph{Runtime micro-optimizations.} Independently of the quality fixes above (measured before them on the then-current assets), we profiled and optimized the GPU evaluators without changing semantic output. (i) The ray-march normal estimator now uses a tetrahedral four-tap gradient instead of six central-difference evaluations, reducing normal field evaluations by one third. (ii) The sparse wavelet evaluator adds levels whose wavelet child cell is shared by all eight trilinear corners only once (the common case at coarse levels), decodes the seven int8 coefficients with three 32-bit loads instead of seven byte loads, and pads the payload with two guard words for safe vectorized decoding. (iii) All compiler-generated expression graphs are left-deep CSG chains (validated at load time); we replaced the dynamically indexed postfix stack with a two-register chain evaluator, precomputed ellipsoid inverse radii in unused primitive parameter lanes, and added a direct FP32 residual evaluation path that avoids copying the eight-corner array. In back-to-back A/B shader benchmarks on the same $640\times480$ frame (20-frame GPU timestamp averages), ray-march time dropped from 10.19~ms to 6.23~ms ($\approx1.6\times$) for wavelet, from 4.15~ms to 2.47~ms ($\approx1.7\times$) for hybrid, from 3.45~ms to 1.86~ms ($\approx1.9\times$) for analytical, and from 0.57~ms to 0.50~ms for narrow-band; dense lookup stayed around 0.5~ms (within run-to-run noise). Benchmark timings below use hardware timestamps averaged over 5-frame batches, taking the best of three batches to suppress transient shared-machine load; sustained external load can still shift absolute numbers.

\section{Compression Algorithms Implemented}\section{Compression Algorithms Implemented}
\label{sec:algorithms}

\begin{table}[htbp]
\centering
\small
\caption{Algorithm overview. All methods are evaluated by GPU shaders from the same \texttt{.sdfc} asset format.}
\label{tab:overview}
\begin{tabular}{@{}p{1.8cm}p{5.6cm}p{1.3cm}p{4.7cm}@{}}
\toprule
Algorithm & Storage idea & LOD & Notes / primary sources \\
\midrule
\texttt{none} & Dense $128^3$ FP32 grid & 1 & No-compression baseline; trilinear GPU lookup \\
\texttt{uniform16} & Dense $128^3$ FP16 grid & 1 & IEEE 754 half precision~\cite{ieee754} \\
\texttt{deflate16} & FP16 grid + zlib/DEFLATE on disk & 1 & Inflated at load; RFC 1950/1951~\cite{deutsch1996zlib,deutsch1996deflate} \\
\texttt{narrowband} & Sparse $8^3$-cell bricks in band $\pm0.10$, FP16 + sign bits + $32^3$ far-field proxy & 1 & Narrow-band level sets~\cite{nielsen2006dtgrid,houston2006hrle,nielsen2007outofcore} \\
\texttt{wavelet} & Sparse 3D Haar/WHT details, 26-neighbour dilation, bitsets, prefix ranks, int8 & 5 & Haar/wavelets~\cite{haar1910theorie,mallat1989theory}; SDF compression~\cite{laney2002multiresolution,jones2004distance} \\
\texttt{recursive} & Parent-predicted octree of quantized local models (constant/linear/quadratic/spectral/root CSG) & 5 & Recursive correction residual $S_{child}=S_{parent}+R_{child}$; smooth blending; certified bounds; shared-memory iterative GPU traversal \\
\texttt{analytical} & Shared primitive dictionary + CSG postfix graph & 1 & CSG~\cite{ricci1973constructive}; GPU primitive fitting; no residual data \\
\texttt{hybrid} & CSG base + adaptive octree shared-vertex trilinear residuals & 5 & ADF/octree/level-set ideas~\cite{frisken2000adfs,museth2013vdb}; progressive residuals \\
\bottomrule
\end{tabular}
\end{table}

\paragraph{Dense FP32/FP16 grids and Deflate16.} \texttt{none} stores the $128^3$ reference samples verbatim as little-endian float32 words preceded by a 16-word header describing evaluator type, resolution, domain bounds, and algorithm parameters. \texttt{uniform16} packs two IEEE half values per 32-bit word and decodes them with \texttt{unpackHalf2x16}; trilinear interpolation is identical for both. \texttt{deflate16} applies zlib's \texttt{compress2} at level~9 to the packed FP16 payload; the asset stores the 16-word header and the compressed blob, and the loader inflates it back to the full FP16 grid for GPU upload. On disk this saves 914~KB relative to \texttt{uniform16}, but GPU memory returns to 4{,}096~KB and evaluation cost matches dense trilinear.

\paragraph{Narrow-band bricks.} The domain is partitioned into $16^3=4{,}096$ bricks, each covering up to $8^3$ cells (and $9^3$ shared corner samples, clamped at the domain boundary). A brick is stored if any sample lies within the band ($|f|<0.10$) or if signs change inside it; otherwise a sign bit is stored in a 128-word bitmap. Stored bricks are clamped to $[-0.10,0.10]$ and packed as 730 FP16 values (365 words). A lookup table of 4{,}096 int32 offsets maps bricks to words; offset 0 means absent. For absent bricks the shader now samples a $32^3$ FP16 far-field distance proxy (4{,}096 additional words, 64~KB) with trilinear interpolation and a conservative 0.95 scale, using the brick sign bit for inside/outside and clamping magnitude to at least the band. The payload is @@NB_CORE@@~KB core (@@NB_FIELD@@~KB field) with @@NB_KEPT@@ kept bricks; compared with the original constant-$\pm0.10$ fallback, volume SDF RMS drops from 0.1906 to @@NB_SDF_RMS@@ (max 0.6638 to @@NB_SDF_MAX@@), average ray steps drop from 6.22 to @@NB_STEPS@@ (dense baseline @@NONE_STEPS@@), and far-field queries now approximate the true distance instead of returning a constant.

\paragraph{Sparse wavelets.} For each level $\ell=7,\dots,1$, values are grouped in $2^3$ blocks and transformed with the Walsh--Hadamard equations above. Significant cells ($\max_m|c_m|>\tau=0.0038$) are dilated by one 26-neighbour pass at that level; all dilated cells store their quantized coefficients, and two guard words follow the payload for vectorized decoding. The level table stores, for each level, the word offset of its presence bitset, the offset of its per-word popcount prefix array, the byte offset of its int8 coefficients, and the float bits of its quantization scale. The presence bitset has one bit per parent cell; the prefix array stores the number of kept cells before each 32-bit word. A query at voxel coordinate $v$ computes parent index $p$ at each level, tests bit $p$, computes rank $=\text{prefix}[p/32]+\operatorname{popcount}(\text{bits}[p/32]\ \&\ ((1\ll(p\%32))-1))$, and dequantizes seven int8 coefficients. Reconstruction sums contributions along the eight-corner path; LOD cuts are represented by stopping at level $L_k$. Dilation keeps @@WAVE_KEPT@@ of 299{,}593 parent cells, yielding a @@WAVE_CORE@@~KB core (@@WAVE_FIELD@@~KB field, including bitsets/prefix arrays and the int8 detail stream). The dilation fixes most of the cell-boundary artifacts of undilated thresholding: surface RMS changes from 0.00187 to @@WAVE_RMS@@, surface max from 0.01360 to @@WAVE_MAX@@, mean normal error from $16.34^\circ$ to $@@WAVE_NORMAL@@^\circ$, gradient deviation from 0.184 to @@WAVE_GDEV@@, and IoU from 0.9839 to @@WAVE_IOU@@, for about 404~KB more payload. LOD cutoffs are $L=\{3,4,5,6,7\}$ for five LODs.

\paragraph{Analytical expression graph.} The analytical compressor discovers primitives greedily from error clusters (initial volumetric ellipsoids plus capsule/sphere/rounded-box/cylinder candidates), optimizes them with batched GPU evaluation and pattern search, accepts/rejects by objective weights (geometry, normal, topology, memory, evaluation), and deduplicates definitions/instances. The bunny yields 10 primitives, 10 shared definitions and 19 graph operations (1.4~KB expression bytes); the core payload is 2.5~KB. Without residuals it models only large lobes and misses ears/paws, failing the geometry and normal thresholds honestly reported in Table~\ref{tab:accuracy}.

\paragraph{Hybrid representation.} The hybrid asset keeps the analytical expression as LOD~0 and adds an adaptive octree with 60{,}641 nodes, 53{,}061 leaves and 60{,}631 trilinear residual records at depth~6. Each depth-level residual field uses least-squares fitting on 64 lattice samples with ridge and edge-smoothness regularization, shared-vertex averaging, gradient limiting against parent gradients, and one smoothing pass, with exposed faces constrained to zero. Residuals occupy 1{,}894.7~KB; octree compact nodes and bounds occupy 4{,}856.0~KB; total core is 6{,}753.2~KB. Symmetry folding halves residual storage on mirror-symmetric shapes; a synthetic test (\S\ref{sec:symmetry}) stores 964 instead of 1{,}960 records. The header/section layout is compatible with optional half-precision residuals (validated before enabling; enabled in the extreme preset) and progressive LOD publication.

\paragraph{Recursive parent-predicted representation.} The recursive compressor (\texttt{--algorithm recursive}, aliases \texttt{parent\_predicted}/\texttt{parent-predicted}) builds an isotropic octree over the same root cube using the cached GPU reference field. At each node it samples the reference and inherited parent total on a $5^3$ lattice, fits constant/linear/quadratic/windowed-cosine candidates by regularized least squares (the configured prediction strength adds ridge shrinkage toward zero correction), and at the root evaluates the GPU-discovered CSG expression as an absolute candidate. Coefficients are quantized with a per-node fixed-point step (8/16 bit) or FP32 (32 bit), and errors are re-evaluated on decoded parameters before selection. A region is classified conservatively outside/inside only when all lattice samples exceed $L_{\mathrm{ref}}r_{\mathrm{cov}}$ in magnitude, in which case a compact residual model under a relaxed (still target-bounded) tolerance terminates the branch; central/surface regions meet the stricter geometric target or subdivide until the configured maximum depth or hard memory budget (overloads are flagged budget-limited). On the bunny (balanced preset, depth 6, target 0.004, 16-bit coefficients, blend band $\delta=0.04$) the tree has @@REC_NODES@@ nodes (@@REC_LEAVES@@ leaves) and @@REC_COEFFS@@ coefficients; model counts are constant @@REC_CONST@@, linear @@REC_LIN@@, quadratic @@REC_QUAD@@, spectral @@REC_SPEC@@, analytical-root @@REC_EXPR@@; @@REC_CLASSIFIED@@ leaves are conservatively classified and @@REC_CERTIFIED@@ have valid certified error descriptors. Compact octree nodes/bounds occupy @@REC_OCT_KB@@~KB and the recursive \texttt{FLDD} descriptor/coefficient payload occupies @@REC_FIELD_KB@@~KB (of which @@REC_COEFF_KB@@~KB are coefficient words), giving a @@REC_CORE@@~KB core (@@REC_RATIO@@$\times$ versus the grid) and a @@REC_FILE@@~KB asset file with validation samples. The local spectral basis is selected from the same low-frequency cosine family guided by GPU spectral statistics; no dense per-region SDF volumes are created and the GPU BVH/reference evaluator and validation pipeline are reused unchanged.

\section{Experimental Methodology}
\label{sec:method}

\paragraph{Hardware and software.} Measurements were collected on an AMD Radeon Graphics (RADV REMBRANDT) integrated GPU via Vulkan API 1.4.318, C++20, GLSL compiled with \texttt{glslc}, GLFW/ImGui for the editor, and zlib for \texttt{deflate16}. The system was compiled with \texttt{g++ -O2} on Linux. The automated test suite runs 101 checks covering format integrity and v1.1 backward compatibility, validation, LOD selection, algorithms and compare reports, recursive FLDD parsing/bounds/classification safety, adaptive-boundary continuity, quantized models and memory budgets, seven synthetic SDF cases plus the bunny, quality regression checks (narrow-band proxy, wavelet dilation, reflection path), and the editor smoke tests.

\paragraph{Mesh and validation.} The source model is the Stanford bunny~\cite{stanfordbunny,turk1994zippered} (\texttt{rabbit.obj}, 2{,}408{,}417 bytes; after capping boundary holes: 35{,}952 vertices, 69{,}674 triangles), normalized to maximum extent 1.0 inside a cubic domain $[-0.62,0.62]^3$. Validation uses 12{,}000 area-weighted surface samples (16{,}000 for the standalone hybrid report) and a $128^3$ GPU reference grid. For each algorithm we report:
\begin{itemize}
  \item \textbf{Volume SDF error}: RMS and max over a strided subsample of the reference grid.
  \item \textbf{Surface metrics}: mean/RMS/max of $|D(p)|$ at mesh surface samples (normalized units), mean normal angle (degrees) between $\nabla D/\|\nabla D\|$ and the mesh normal, and gradient magnitude deviation $|\|\nabla D\|-1|$.
  \item \textbf{Topology}: occupancy IoU, connected-component counts on a $48^3$ grid, and thin-feature recall.
  \item \textbf{Threshold status}: geometry threshold $0.025$ (measured surface max), normal threshold $35^\circ$ (mean), and topology component consistency.
  \item \textbf{Storage}: core payload (algorithm payload plus 1~KB header allowance; excludes optional reference data/validation samples), on-disk file size (includes validation samples and metadata), stored field payload, runtime field bytes, and GPU asset buffers.
  \item \textbf{Rendering performance}: GPU timestamp milliseconds for LOD selection, activation, and ray marching, averaged over 5-frame batches after warm-up (best of three batches) at $640\times480$, camera distance 2.2, primary rays only, finest LOD; auto-LOD timings use $480\times360$ with target $1.0$~px. For the recursive evaluator we additionally record traversal steps, active model evaluations, fallback-hit fractions, estimated evaluator traffic/bandwidth, and auto-LOD mean at four resolution/distance/target combinations.
\end{itemize}

\paragraph{Reproducibility.} All benchmark numbers and images in this report can be regenerated with:
\begin{verbatim}
make -j6
./build/sdfc compress --input rabbit.obj --output rabbit.sdfc \
    --preset balanced --embed-reference --validation-samples 16000 \
    --report docs/COMPRESSION_REPORT.md
./build/sdfc compare --input rabbit.obj --preset balanced \
    --validation-samples 12000 --out-assets assets/algorithms \
    --out docs/ALGORITHM_BENCHMARK.md \
    --images docs/report/figures/algorithms
python3 docs/report/generate_figures.py
python3 docs/report/generate_report.py
make test
\end{verbatim}

\section{Results}
\label{sec:results}

Tables~\ref{tab:storage}--\ref{tab:perf} summarize the measured comparison on the bunny; all assets are available in \texttt{assets/algorithms/} for inspection in the interactive editor.

\begin{table}[htbp]
\centering
\footnotesize
\caption{Compression and storage comparison. Core excludes optional reference/validation chunks; stored field is the algorithm payload written to disk (zlib blob for \texttt{deflate16}); runtime field is the GPU payload after load; compress time includes shared mesh/BVH/reference-grid setup and validation.}
\label{tab:storage}
\setlength{\tabcolsep}{3.2pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llrrrrrrrr@{}}
\toprule
Algorithm & Representation & Core KB & $/$\ grid & $/$\ OBJ & File KB & Stored KB & Runtime KB & Time s & LODs \\
\midrule
@@STORAGE_ROWS@@
\bottomrule
\end{tabular}}
\end{table}

\begin{table}[htbp]
\centering
\footnotesize
\caption{Accuracy comparison on the finest LOD (GPU validation; surface metrics at 12{,}000 samples). SAT./UNSAT.\ refers to measured geometry and normal thresholds; all values are normalized units except angles.}
\label{tab:accuracy}
\setlength{\tabcolsep}{2.6pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrrrrrl@{}}
\toprule
Algorithm & SDF RMS & SDF max & Surf.\ mean & Surf.\ RMS & Surf.\ max & Norm.\ $^\circ$ & Grad dev & IoU & Comp. & Thin & Thresh. \\
\midrule
@@ACCURACY_ROWS@@
\bottomrule
\end{tabular}}
\end{table}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=\textwidth]{figures/algorithm_renders.png}
  \caption{Rendered bunny for each representation at its finest LOD (640$\times$480, primary rays). Titles give core payload and compression ratio versus the uncompressed grid. Note the smooth dense/narrow-band results, the dilated wavelet reconstruction, the recursive parent-predicted reconstruction (comparable surface error to wavelet/hybrid at a larger payload than wavelet), the missing features of the analytical graph, and the hybrid residuals.}
  \label{fig:renders}
\end{figure}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=\textwidth]{figures/algorithm_diffs.png}
  \caption{Debug mode 11: reference SDF minus compressed SDF sampled at hit points (blue = negative difference, red = positive difference, grey = close to zero). The dense variants are effectively error-free; wavelet, recursive, and hybrid show sparse localized errors; analytical shows large global deviation.}
  \label{fig:diffs}
\end{figure}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.94\textwidth]{figures/compression_scatter.png}
  \caption{Core payload versus surface RMS (log--log). Dashed horizontal line: uncompressed-grid surface RMS; dotted vertical line: uncompressed-grid core size. Analytical is tiny but inaccurate; narrow-band/uniform16/deflate16 match dense accuracy; wavelet, recursive, and hybrid trade some accuracy for compression/LOD functionality.}
  \label{fig:scatter}
\end{figure}

\paragraph{No-compression baseline and dense quantization.} The uncompressed FP32 grid (\texttt{none}) stores 8{,}193.1~KB core (8{,}570.1~KB on disk) and gives surface RMS $3.01\times10^{-4}$, max $4.59\times10^{-3}$, normal mean $4.47^\circ$ (discretization plus sampling error), IoU 1.0000, and @@NONE_RAY@@~ms ray time. \texttt{uniform16} halves the core to 4{,}097.1~KB with identical surface metrics and volume SDF RMS $5.6\times10^{-5}$ (FP16 quantization), while \texttt{deflate16} shrinks the stored payload to 3{,}182.5~KB (2.57$\times$ grid; 3{,}181.5~KB stored field) but requires 4{,}096.1~KB runtime memory after inflation, identical to \texttt{uniform16}. These methods have no LOD and remain $O(N^3)$.

\paragraph{Narrow-band.} Storing @@NB_KEPT@@ of 4{,}096 bricks (38.6\%) plus the 64~KB $32^3$ far-field proxy yields a @@NB_CORE@@~KB core (@@NB_RATIO@@$\times$ grid) and @@NB_FIELD@@~KB field payload, the smallest random-access representation with dense-grid surface accuracy (surface RMS $3.01\times10^{-4}$, normal $4.47^\circ$, IoU 1.0000). The coarse proxy reduces volume SDF RMS to @@NB_SDF_RMS@@ (max @@NB_SDF_MAX@@) and average ray steps to @@NB_STEPS@@ versus @@NONE_STEPS@@ for dense; ray time is @@NB_RAY@@~ms versus @@NONE_RAY@@~ms for the dense FP32 grid, reflecting its smaller memory footprint (2.28~MB) and memory-bandwidth-bound dense lookup. Far-field queries return conservative distances (about 5\% below the dense approximation) rather than a constant. This representation is a strong practical compromise when only surface accuracy and random-access GPU evaluation matter.

\paragraph{Wavelet.} With 26-neighbour detail-cell dilation the sparse Haar/WHT coder reaches @@WAVE_RATIO@@$\times$ grid compression (@@WAVE_CORE@@~KB core, @@WAVE_FIELD@@~KB field, @@WAVE_KEPT@@ kept cells at threshold 0.0038). Finest surface metrics are RMS @@WAVE_RMS@@, max @@WAVE_MAX@@, normal mean $@@WAVE_NORMAL@@^\circ$, gradient deviation @@WAVE_GDEV@@, IoU @@WAVE_IOU@@, thin recall @@WAVE_THIN@@; volume SDF RMS is @@WAVE_SDF_RMS@@. Dilation removed most of the visible boundary/crack artifacts and normal error of undilated thresholding (Figures~\ref{fig:renders}, \ref{fig:diffs}) at a cost of about 404~KB. It provides five progressive LODs (cutoffs 3--7) with surface RMS decreasing monotonically (Table~\ref{tab:lod}); however multi-level sparse reconstruction remains computationally heavier on the GPU: @@WAVE_RAY@@~ms for the finest LOD vs.\ @@NONE_RAY@@~ms for dense trilinear, and @@WAVE_AUTO_RAY@@~ms at auto-LOD 1~px on $480\times360$ (auto-selected LOD average @@WAVE_AUTO_LOD@@ because per-root conservative bounds make coarse LOD errors exceed 1~px at that distance). The wavelet representation is attractive for compact storage and progressive transmission; further work on lifting/B-spline wavelets and faster traversal is discussed below.

\paragraph{Analytical and hybrid.} The analytical CSG graph is tiny (2.5~KB core, 2{,}353$\times$ smaller than the grid) but its surface max error is 0.1232, normal mean $42.60^\circ$, gradient deviation 0.036, IoU 0.6900 with five components instead of two; it fails both measured geometry and normal thresholds (Table~\ref{tab:accuracy}) and demonstrates why residuals are necessary for complex scanned geometry. The hybrid representation adds adaptive octree residuals and five LODs for 6{,}753.2~KB core (1.21$\times$ grid; 6{,}753.2~KB excluding optional embedded reference data, 7{,}133.8~KB on-disk benchmark file): surface mean 0.000908, RMS 0.00151, max 0.01307 ($<0.025$ limit), normal mean $9.13^\circ$ ($<35^\circ$), gradient deviation 0.063, IoU 0.9898, thin recall 0.989. Its LOD surface RMS decreases monotonically $0.02869 \to 0.02233 \to 0.01212 \to 0.00481 \to 0.00151$, with LOD~0 being pure analytical CSG. Ray time is @@HYB_RAY@@~ms finest and @@HYB_AUTO_RAY@@~ms at auto-LOD (average selected LOD @@HYB_AUTO_LOD@@ on $480\times360$, 1~px target). The hybrid is larger than several alternatives (notably wavelet and narrow-band) because it stores the expression graph, 60{,}641 octree nodes, bounds, and 60{,}631 FP32 residual records; it offers the richest LOD hierarchy, per-region selection/overrides, evaluation LOD independence, symmetry folding, and validated temporal transitions. Its transition blend test measured surface mean 0.00194, RMS 0.00305, max 0.01994, gradient deviation mean 0.083/max 0.989, normal mean $11.71^\circ$, and 0\% sign flips, marked safe. The conservative near-surface leaf bound is 0.02327 versus refinement target 0.00400, so the threshold report explicitly states \emph{measured thresholds SATISFIED} and \emph{conservative refinement target NOT MET}: the bound is a sampled bound with a safety margin, not a formal proof, and we do not conflate it with the measured RMS.

\paragraph{Recursive parent-predicted models.} The recursive representation balances accuracy and size between wavelet/hybrid: @@REC_CORE@@~KB core (@@REC_RATIO@@$\times$ grid; @@REC_FIELD@@~KB \texttt{FLDD} field payload, of which @@REC_COEFF_KB@@~KB are 16-bit quantized coefficients, and @@REC_OCT_KB@@~KB compact octree nodes/bounds), @@REC_COEFFS@@ coefficients across @@REC_DESCS@@ descriptors, five LODs. Finest surface metrics are RMS @@REC_RMS@@, max @@REC_MAX@@ (limit 0.025), normal mean $@@REC_NORMAL@@^\circ$ (limit $35^\circ$), gradient deviation @@REC_GDEV@@, IoU @@REC_IOU@@, thin recall @@REC_THIN@@; volume SDF RMS is @@REC_SDF_RMS@@. The model mix is constant @@REC_CONST@@, linear @@REC_LIN@@, quadratic @@REC_QUAD@@, spectral @@REC_SPEC@@, analytical-root @@REC_EXPR@@ nodes; @@REC_CLASSIFIED@@ leaves use certified classification and @@REC_CERTIFIED@@ carry certified error bounds. LOD surface RMS decreases from @@REC_LOD0_RMS@@ (root model) through @@REC_LOD1_RMS@@, @@REC_LOD2_RMS@@, @@REC_LOD3_RMS@@ to @@REC_RMS@@; transition validation between LOD~3 and~4 is SAFE (surface mean 0.00094, RMS 0.00122, max 0.00602, gradient mean 0.093, normal mean $10.71^\circ$, 0\% sign flips). Ray time is @@REC_RAY@@~ms finest and @@REC_AUTO_RAY@@~ms at auto-LOD (average selected LOD @@REC_AUTO_LOD@@ on $480\times360$); average march steps @@REC_STEPS@@, active non-root model evaluations @@REC_EVALS@@/pixel, traversal steps @@REC_TRAV@@/pixel, estimated evaluator traffic @@REC_TRAFFIC@@~MB/frame (@@REC_BW@@~GB/s estimated from decisions $\times$ record sizes, ignoring caches). The Lipschitz+covering certified bounds are very conservative (near-surface max @@REC_BOUND_NEAR@@, far-field @@REC_BOUND_FAR@@) while empirical leaf maxima are @@REC_BOUND_EMPFAR@@ far and @@REC_BOUND_EMPNEAR@@ near; the threshold report explicitly says measured thresholds SATISFIED and conservative refinement target NOT MET. Runtime rendering is slower than hybrid/wavelet because the smooth octant blending can evaluate multiple child paths near midplanes and because near-hit fallback re-evaluates the finest full-quality model; the evaluator uses a shared-memory per-workgroup stack with bounded traversal and a fast single-path branch. On synthetic sphere/box/thin-slab/two-sphere/repeated/torus cases (48$^3$ reference grid, depth 4, target 0.012) the recursive algorithm preserved component counts and reached IoU 0.926--0.997 with smooth cross-depth boundaries (max query jump $3.8\times10^{-5}$ across a $\pm2\times10^{-5}$ face offset), 8-of-8 quantized coefficients halved payload versus 32-bit, and a 0.03~MiB budget produced a 30.3~KB core with 12 budget-limited leaves.

\begin{table}[htbp]
\centering
\footnotesize
\caption{Rendering performance (GPU hardware timestamps; 640$\times$480, camera distance 2.2, primary rays only, finest LOD, averaged over three frames after warm-up). Auto-LOD columns use $480\times360$ with target 1.0~px.}
\label{tab:perf}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Algorithm & Hit rate & Avg steps & Ray ms finest & Avg auto LOD & Auto ray ms \\
\midrule
@@PERF_ROWS@@
\bottomrule
\end{tabular}}
\end{table}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=\textwidth]{figures/storage_performance.png}
  \caption{Left: core payload size on a log scale with the no-compression baseline line. Right: ray-march GPU time at finest LOD (solid) and automatic 1~px LOD at $480\times360$ (hatched). Dense lookups are the fastest; sparse wavelet traversal, recursive model traversal and CSG/residual evaluation are significantly more expensive (recursive adds branching/additive model corrections along the active path).}
  \label{fig:storage_perf}
\end{figure}

\begin{table}[htbp]
\centering
\footnotesize
\caption{Progressive LOD accuracy for the three multi-LOD representations (finest LOD rows correspond to Table~\ref{tab:accuracy}).}
\label{tab:lod}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Algorithm & LOD & Surface RMS & Surface max & Normal mean ($^\circ$) & IoU \\
\midrule
@@LOD_ROWS@@
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=\textwidth]{figures/lod_progression.png}
  \caption{Measured surface RMS/max and mean normal error versus LOD index for hybrid, recursive and wavelet assets. All reduce geometric error monotonically; hybrid LOD~0 is the analytical CSG root, recursive LOD~0 is its selected root model, and wavelet LODs are cumulative wavelet-level cutoffs.}
  \label{fig:lod_plot}
\end{figure}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=\textwidth]{figures/lod_montage.png}
  \caption{Visual LOD progression (manual global LOD 0--4) for hybrid (top), recursive (middle) and wavelet (bottom). Recursive LOD~0 evaluates only the root model (selected between polynomial/spectral/analytical-root candidates), and higher LODs smoothly activate deeper quantized parent-predicted corrections; wavelet LODs progressively add Haar levels.}
  \label{fig:lod_montage}
\end{figure}

\subsection{Symmetry and repetition}
\label{sec:symmetry}
On the synthetic mirror-symmetric blob (\texttt{assets/symmetric\_blob.obj}), the hybrid compressor detected reflection (axis $Y$, error 0.0002) and rotational symmetry ($N=2$) and applied folded compression. Table~\ref{tab:symmetry} and Figure~\ref{fig:symmetry} show that folding stores about half the residuals and half the core payload at virtually identical surface accuracy; reflected runtime queries agree to $0.00000$ maximum absolute difference. Rotational and translational repetition are detected and reported in metadata; one-sided folded storage is currently applied for the axis-aligned bilateral reflection case only.

\begin{table}[htbp]
\centering
\footnotesize
\caption{Synthetic mirror-symmetric blob: effect of symmetry folding on storage and accuracy.}
\label{tab:symmetry}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
Variant & Nodes & Residuals & Surface RMS & Surface max & Normal $^\circ$ & IoU & Core KB \\
\midrule
Symmetry enabled (folded) & @@SYM_EN_NODES@@ & @@SYM_EN_RES@@ & @@SYM_EN_RMS@@ & @@SYM_EN_MAX@@ & @@SYM_EN_NORM@@ & @@SYM_EN_IOU@@ & @@SYM_EN_KB@@ \\
Symmetry disabled & @@SYM_DIS_NODES@@ & @@SYM_DIS_RES@@ & @@SYM_DIS_RMS@@ & @@SYM_DIS_MAX@@ & @@SYM_DIS_NORM@@ & @@SYM_DIS_IOU@@ & @@SYM_DIS_KB@@ \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.7\textwidth]{figures/symmetry_folding.png}
  \caption{Symmetry folding on the synthetic mirror-symmetric blob reduces stored residual records from @@SYM_DIS_RES@@ to @@SYM_EN_RES@@ and core payload from @@SYM_DIS_KB@@ to @@SYM_EN_KB@@~KB at unchanged accuracy.}
  \label{fig:symmetry}
\end{figure}

\subsection{Real-time multi-algorithm comparison editor}
The interactive editor loads all generated assets from \texttt{assets/algorithms} (or compresses them on demand with the ``Compress all algorithms'' button). Figure~\ref{fig:gui} shows a split-screen screenshot comparing the hybrid and wavelet assets at manual LOD~4 with synchronized camera and runtime settings. The left panel lists core size, ratio, validated surface RMS/max/normal/IoU, live ray time and live average LOD for every algorithm; users assign any row to viewport A or B, swap them, or switch to a wipe view with a slider. Both runtimes render each frame when in split/wipe mode, and live statistics update in real time. The editor also retains the original LOD editor controls plus recursive controls (max depth/LODs, geometric error target, residual/spectral coefficient budgets, prediction strength, subdivision threshold, quantization precision, memory budget, basis selection, evaluation effort and conservative fallback), per-region model inspection (model type, parent, coefficients, empirical/certified bounds, Lipschitz bound, available LODs, memory, eval cost), 17 debug visualization modes (including model type, parent-vs-child contribution, spectral distribution, certified bounds and fallback), primitive expression inspection, and saving/loading assets.

\begin{figure}[htbp]
  \centering
  \includegraphics[width=\textwidth]{figures/gui_comparison.png}
  \caption{Screenshot of the GLFW/Vulkan/ImGui editor in split comparison mode (A: hybrid, B: wavelet, manual LOD~4). The table reports stored size, compression ratio, validated accuracy, IoU, live ray-march time and selected LOD for all algorithms (the screenshot predates addition of the recursive row); the viewport renders both algorithms side by side.}
  \label{fig:gui}
\end{figure}

\section{Discussion and Limitations}
\label{sec:discussion}

\paragraph{Trade-offs.} The measurements show no single winner, which is precisely why exposing multiple algorithms and a live comparison tool matters. Dense FP32/FP16 and deflate give the highest and fastest accuracy at 1--2.57$\times$ reduction versus the grid (and are still larger than the 2.35~MB OBJ file, i.e., ratios vs.\ OBJ of 0.29--0.74$\times$). Narrow-band storage reaches @@NB_RATIO@@$\times$ grid compression with dense-level surface accuracy and fast ray marching; its $32^3$ far-field proxy reduces volume RMS to @@NB_SDF_RMS@@ at the cost of 64~KB and a 5\% conservative scale. Sparse wavelets reach @@WAVE_RATIO@@$\times$ with progressive LODs and good normals (@@WAVE_NORMAL@@$^\circ$) after 26-neighbour detail dilation, at the cost of some residual boundary error and several times slower evaluation (about @@WAVE_DENSE_RATIO@@$\times$ dense at the finest LOD) due to multi-level sparse traversal. The analytical graph is extremely compact but fails geometric thresholds alone; adding adaptive octree residuals (hybrid) restores accuracy and provides five LODs, per-region selection, and rich validation, while increasing payload above wavelet/narrow-band because of FP32 residuals and octree bounds/nodes. The recursive parent-predicted model reaches slightly better surface RMS than hybrid at about half the core payload (3.57~MB vs.\ 6.75~MB) because it stores compact quantized polynomial/spectral coefficients instead of 32-byte residual corner records, but its certified bounds are loose and its GPU traversal is slower due to smooth multi-child blending. A practical deployment could choose per use case: narrow-band/wavelet for compact distribution, recursive for adaptive compact model hierarchies with certified classification/error metadata, hybrid for fastest rich LOD evaluation, and dense FP16/deflate for simple exact-accuracy baking.

\paragraph{Better algorithm candidates and recommended optimizations.} Beyond the fixes applied above, our investigation identifies the following concrete next steps, ordered by expected impact:
\begin{itemize}
  \item \textbf{Predictive/entropy coding of values and topology}~\cite{jones2004distance,ibarra2003outofcore,nielsen2007outofcore}. Our narrow-band and wavelet payloads store coefficients/samples with fixed-width quantization and no entropy stage; in narrow bands, values dominate memory (Nielsen et al.\ report typically over 80\%), and the Lorenzo/vector-transform predictors plus arithmetic coding compress distance fields substantially better than raw storage. Applying tile-local Lorenzo prediction and range/arithmetic coding to brick values and wavelet coefficients could reduce payloads further; decoding could be done per accessed brick or at load time for offline use.
  \item \textbf{B-spline/lifting wavelets and zerotree coding}~\cite{sweldens1998lifting,laney2002multiresolution}. Our first-generation Haar basis plus 26-neighbour dilation is a cheap deblocking strategy; linear/B-spline wavelets or lifted interpolating wavelets are smoother, and zerotree/EZW significance coding encodes coefficient locations more compactly than per-level presence bitsets. Lifting also supports in-place GPU transforms.
  \item \textbf{Compact sparse-brick/trilinear hierarchy for the hybrid method}. Hybrid payload is dominated by octree metadata and per-LOD bounds (4.86~MB of 6.75~MB), not residuals (1.89~MB). Replacing per-node bounds/lattice records with sparse regular bricks, a 32-byte runtime node layout, delta/quantized error bounds, and compact leaf tables could substantially reduce hybrid size while preserving its five-LOD quality.
  \item \textbf{Block-compressed GPU textures (BC4/RGTC)}~\cite{microsoftbc4}. For dense/far-field fields, hardware 4$\times$4 scalar block compression (8-bit endpoints plus indices, 0.5~byte/voxel, 4$\times$ smaller than FP16) with hardware trilinear filtering can make dense evaluation almost free; combined with narrow-band surface bricks or wavelet details, it could replace our custom far-field proxy and accelerate dense lookups.
  \item \textbf{Low-rank tensor decompositions for smooth far fields}~\cite{oseledets2011tensor}. A tensor-train decomposition of a coarse distance grid can represent the far field with very few parameters and fast separable evaluation, leaving sparse residuals for the near-surface band; this is a promising research direction for extreme compression ratios.
  \item \textbf{Neural implicit models}~\cite{park2019deepsdf,mescheder2019occupancy,muller2022instant} are surveyed but not integrated because they require training and do not provide deterministic conservative distance bounds; they are a possible option for approximate, data-driven content pipelines.
\end{itemize}

\paragraph{Honest limitations.}
\begin{itemize}
  \item \textbf{Hybrid and recursive conservative bounds.} Hybrid per-leaf bounds are sampled maxima with a 1.40 safety margin, not a mathematical proof; the report explicitly flags \emph{conservative refinement target NOT met} (0.02327 vs.\ target 0.00400) even though measured thresholds pass. Recursive bounds are valid Lipschitz+covering upper bounds for the non-expression models, but accumulated path Lipschitz constants make them very loose (near-surface max @@REC_BOUND_NEAR@@); the expression root candidate is empirical-only. Recursive construction is CPU-side over the downloaded GPU reference grid, and smooth multi-child blending plus near-hit fallback make its ray-march cost higher than hybrid/wavelet on this integrated GPU.
  \item \textbf{Topology validation} uses a sampled $48^3$ occupancy grid with 144 propagation iterations; sub-voxel/thin structures can be misclassified.
  \item \textbf{Wavelet boundary effects.} Cell-level thresholding with 26-neighbour dilation reduces normal error to $@@WAVE_NORMAL@@^\circ$ and IoU to @@WAVE_IOU@@, but residual discontinuities remain visible in difference maps and coarse LODs; per-coefficient significance maps, zerotree coding, lifting/B-spline wavelets, and edge-aware post-smoothing are natural improvements.
  \item \textbf{Narrow-band far-field approximation.} The $32^3$ coarse proxy is a compromise: volume SDF RMS is @@NB_SDF_RMS@@ (not exact), its 0.95 scale deliberately underestimates far-field distance by about 5\%, and stored bricks are clamped to $\pm0.10$. Narrow-band storage is best for surface-accurate rendering and queries, not exact global distance evaluation.
  \item \textbf{Evaluation LOD scope.} Independent residual-term/precision budgets affect the hybrid octree residual evaluator and truncate recursive model degree/decode precision; grid/brick/wavelet fields ignore residual term counts and reduced-precision flags (documented, not silently claimed). \texttt{maxPrimitiveEval} is plumbed but not yet used for primitive culling.
  \item \textbf{Recursive traversal/branching.} The smooth blending band is small ($\delta=0.04$) but still branches near midplanes; typical single-path points avoid the stack, while warps containing midplane pixels execute multi-child paths, which combined with additive quantized model decoding explains the slower recursive ray time.
  \item \textbf{CPU-side alternative transforms.} The alternative field packing/wavelet transform runs on CPU from the GPU reference grid rather than in compute shaders; runtime, validation, BVH/grid generation, and hybrid compression remain GPU compute.
  \item \textbf{Symmetry/repetition.} Folded storage is implemented for centered axis-aligned bilateral reflection only; rotational/translation repetition is metadata only. Repetition detection on the bunny reports three similar primitive pairs, but exact shared-instance findings depend on threshold.
  \item \textbf{Rendering and timing variance.} Ray timings were measured on an integrated GPU with hardware timestamps and can vary with external load; benchmark renders are primary-ray only unless sampling effort is raised. Images in Figures~\ref{fig:renders}--\ref{fig:diffs} are at 640$\times$480 with a fixed camera; the GUI screenshot uses manual LOD~4.
  \item \textbf{On-disk vs.\ core size.} Each benchmark asset includes ~219--375~KB of validation surface samples and metadata not counted in the core payload; no optional reference grid was embedded in the compared algorithm assets.
  \item \textbf{Neural methods.} DeepSDF/occupancy networks/NeRF-style neural compression was surveyed but not implemented; no neural results are claimed.
\end{itemize}

\section{Conclusion and Future Work}
We implemented and compared eight SDF compression algorithms within one GPU-validated, versioned, LOD-aware system, and fixed the key quality/correctness issues found by benchmarking. On the Stanford bunny, sparse wavelets with detail dilation give the best payload reduction among accurate random-access alternatives (@@WAVE_RATIO@@$\times$ vs.\ the uncompressed grid, RMS @@WAVE_RMS@@, normal @@WAVE_NORMAL@@$^\circ$), narrow-band bricks with a coarse far-field proxy preserve dense surface accuracy at @@NB_RATIO@@$\times$ with much improved volume error and step counts, the hybrid analytical-plus-octree representation delivers five progressive LODs with strong normal accuracy, per-region selection, and safe transitions, and the new recursive parent-predicted representation reaches five LODs with @@REC_CORE@@~KB core, surface RMS @@REC_RMS@@, quantized local polynomial/spectral models, smooth cross-region blending, certified classification/error metadata, and hard memory-budget enforcement, at the cost of slower evaluation and loose certified bounds. The negative results are equally instructive: analytical CSG alone fails thresholds and pure entropy coding requires full runtime inflation. The real-time editor and automated 101-check test suite make the comparison reproducible and interactive.

Future work includes: moving alternative payload construction and recursive fitting to GPU compute or a GPU/warp-cooperative traversal with wider nodes; tighter recursive certified bounds via local interval/trilinear-cell bounds instead of path-sum Lipschitz overestimates; adaptive anisotropic or smoother high-order/neural base models; lifting/B-spline wavelets with zerotree coding; Lorenzo/vector-transform predictive coding plus entropy coding for narrow-band bricks, wavelet and recursive coefficients~\cite{jones2004distance,ibarra2003outofcore,nielsen2007outofcore}; compact sparse-brick hybrid storage and 32-byte runtime nodes; more symmetric folding (rotational/translational); faster sparse wavelet traversal; hardware block-compressed far fields~\cite{microsoftbc4}; low-rank far-field proxies~\cite{oseledets2011tensor}; and multi-mesh benchmarking with statistical variance reporting.

\appendix
\section{Asset Format Summary}
The \texttt{.sdfc} binary format v1.2 contains a 20-byte header (\texttt{SDFC}, version, flags, CRC32, section count) and length-prefixed sections \texttt{INFO}, \texttt{EXPR}, \texttt{OCTREE}, \texttt{BOUNDS}, \texttt{META}, \texttt{VALID}, optional \texttt{REFSURF}, \texttt{REFGRID}, and \texttt{FLDD}, terminated by \texttt{END!}. Algorithm \texttt{FLDD} payloads start with a 16-word header specifying evaluator type (1 FP32 grid, 2 FP16 grid, 3 narrow-band, 4 wavelet, 5 recursive parent-predicted model tree), resolution/parameters, domain bounds, and algorithm fields; recursive assets store 8-word descriptors per octree node followed by packed quantized coefficients in the shared word pool and append recursive statistics to \texttt{META} (v1.2, optional for v1.1 backward compatibility). Dense payloads store raw FP32 words or packed FP16 pairs. Narrow-band payloads store a brick lookup table, a sign bitmap, 365-word FP16 brick blocks ($9^3$ corner values sharing boundary samples), and a trailing $32^3$ FP16 far-field proxy (header word 12 = proxy resolution, word 15 = proxy word offset). Wavelet payloads store a level table at words 16--47 (bitset offset, prefix offset, coefficient byte offset, quantization scale), and packed int8 coefficients. \texttt{Deflate16} stores the 16-word header plus a zlib-compressed packed-FP16 blob and inflates it at load.

\section{Full Per-LOD Validation}
\begin{table}[H]
\centering
\footnotesize
\caption{Full per-LOD validation results for every algorithm (finest rows match Table~\ref{tab:accuracy}).}
\label{tab:full_lod}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Algorithm & LOD & Surface RMS & Surface max & Normal mean ($^\circ$) & IoU \\
\midrule
@@FULL_LOD_ROWS@@
\bottomrule
\end{tabular}
\end{table}

\section{Public-Domain and Generated Figure Credits}
The following figures are included with license/attribution; our own plots, diagrams, renders, benchmark outputs, and editor screenshot were generated by this project from the implementations and measurements described above and are released for reuse with this report.
\begin{itemize}
  \item \textbf{Figure~\ref{fig:sphere_tracing}}: ``2D visualization of ray marching sphere tracing'' by Vyrii, Wikimedia Commons, CC0 1.0 Public Domain Dedication, \url{https://commons.wikimedia.org/wiki/File:2D_visualization_of_ray_marching_sphere_tracing.svg}~\cite{vyrii2026sphere}. Quote from the file description: ``Scheme explaining the principle of operation of steps of tracing spheres.''
  \item \textbf{Figure~\ref{fig:sdf_duck}}: ``Signed distance field duck'' by Drummyfish, Wikimedia Commons, CC0 1.0 Public Domain Dedication, \url{https://commons.wikimedia.org/wiki/File:Signed_distance_field_duck.svg}~\cite{drummyfish2020sdf}. Quote from the file description: ``This is an image visualizing a discrete 2D signed distance field (SDF).''
  \item \textbf{Figures~\ref{fig:pipeline}, \ref{fig:renders}, \ref{fig:diffs}, \ref{fig:scatter}, \ref{fig:storage_perf}, \ref{fig:lod_plot}, \ref{fig:lod_montage}, \ref{fig:symmetry}, \ref{fig:gui}}: generated from measured data and actual runtime renders of this project (scripts in \texttt{docs/report/}).
\end{itemize}
Public-domain files are stored under \texttt{docs/report/figures/public\_domain/} alongside credits (\texttt{PUBLIC\_DOMAIN\_IMAGES.md}); the CC0 deed waives copyright to the extent permitted by law.

\section*{Data and Code Availability}
All source code, shaders, tests, generated assets, benchmark JSON/Markdown, figures, and this report are contained in the project repository. Key reproducibility commands are listed in Section~\ref{sec:method}. The test suite (\texttt{make test}) currently reports 101 passed, 0 failed checks in the reference environment.

\bibliographystyle{plainnat}
\bibliography{references}

\end{document}
"""

repl = {
    "@@STORAGE_ROWS@@": storage_table(),
    "@@ACCURACY_ROWS@@": accuracy_table(),
    "@@PERF_ROWS@@": perf_table(),
    "@@LOD_ROWS@@": lod_table(),
    "@@FULL_LOD_ROWS@@": full_lod_table(),
    "@@SYM_EN_NODES@@": sym["enabled_nodes"], "@@SYM_EN_RES@@": sym["enabled_res"],
    "@@SYM_EN_RMS@@": sym["enabled_rms"], "@@SYM_EN_MAX@@": sym["enabled_max"],
    "@@SYM_EN_NORM@@": sym["enabled_normal"], "@@SYM_EN_IOU@@": sym["enabled_iou"], "@@SYM_EN_KB@@": sym["enabled_kb"],
    "@@SYM_DIS_NODES@@": sym["disabled_nodes"], "@@SYM_DIS_RES@@": sym["disabled_res"],
    "@@SYM_DIS_RMS@@": sym["disabled_rms"], "@@SYM_DIS_MAX@@": sym["disabled_max"],
    "@@SYM_DIS_NORM@@": sym["disabled_normal"], "@@SYM_DIS_IOU@@": sym["disabled_iou"], "@@SYM_DIS_KB@@": sym["disabled_kb"],
    "@@NONE_RAY@@": f"{ALGS['none']['finestRayMs']:.2f}",
    "@@NB_RAY@@": f"{ALGS['narrowband']['finestRayMs']:.2f}",
    "@@WAVE_RAY@@": f"{ALGS['wavelet']['finestRayMs']:.2f}",
    "@@WAVE_AUTO_RAY@@": f"{ALGS['wavelet']['autoRayMs']:.2f}",
    "@@AN_RAY@@": f"{ALGS['analytical']['finestRayMs']:.2f}",
    "@@HYB_RAY@@": f"{ALGS['hybrid']['finestRayMs']:.2f}",
    "@@HYB_AUTO_RAY@@": f"{ALGS['hybrid']['autoRayMs']:.2f}",
    "@@WAVE_DENSE_RATIO@@": f"{ALGS['wavelet']['finestRayMs'] / max(ALGS['none']['finestRayMs'], 1e-3):.1f}",
    "@@NB_RATIO@@": f"{ALGS['narrowband']['ratioVsGrid']:.2f}",
    "@@NB_CORE@@": f"{ALGS['narrowband']['coreBytes']/1024:.1f}",
    "@@NB_FIELD@@": f"{ALGS['narrowband']['storedFieldBytes']/1024:.1f}",
    "@@NB_SDF_RMS@@": f"{ALGS['narrowband']['sdfRms']:.4f}",
    "@@NB_SDF_MAX@@": f"{ALGS['narrowband']['sdfMax']:.4f}",
    "@@NB_STEPS@@": f"{ALGS['narrowband']['avgSteps']:.2f}",
    "@@NONE_STEPS@@": f"{ALGS['none']['avgSteps']:.2f}",
    "@@NB_KEPT@@": f"{int(ALGS['narrowband'].get('keptBricks', 0)):,}".replace(",", "{,}"),
    "@@WAVE_RATIO@@": f"{ALGS['wavelet']['ratioVsGrid']:.2f}",
    "@@WAVE_CORE@@": f"{ALGS['wavelet']['coreBytes']/1024:.1f}",
    "@@WAVE_FIELD@@": f"{ALGS['wavelet']['storedFieldBytes']/1024:.1f}",
    "@@WAVE_RMS@@": f"{ALGS['wavelet']['surfaceRms']:.6f}",
    "@@WAVE_MAX@@": f"{ALGS['wavelet']['surfaceMax']:.6f}",
    "@@WAVE_NORMAL@@": f"{ALGS['wavelet']['normalMeanDeg']:.2f}",
    "@@WAVE_GDEV@@": f"{ALGS['wavelet']['gradDev']:.3f}",
    "@@WAVE_IOU@@": f"{ALGS['wavelet']['iou']:.4f}",
    "@@WAVE_THIN@@": f"{ALGS['wavelet']['thinRecall']:.3f}",
    "@@WAVE_SDF_RMS@@": f"{ALGS['wavelet']['sdfRms']:.6f}",
    "@@WAVE_RMS_SCI@@": sci_tex(ALGS['wavelet']['surfaceRms']),
    "@@WAVE_KEPT@@": f"{int(ALGS['wavelet'].get('keptDetailCells', 0)):,}".replace(",", "{,}"),
    "@@WAVE_AUTO_LOD@@": f"{ALGS['wavelet']['autoAvgLod']:.2f}",
    "@@HYB_AUTO_LOD@@": f"{ALGS['hybrid']['autoAvgLod']:.2f}",
    "@@NB_LOD_RAY@@": f"{ALGS['narrowband']['finestRayMs']:.2f}",
    "@@REC_CORE@@": f"{kb(ALGS['recursive']['coreBytes']):.1f}",
    "@@REC_RATIO@@": f"{ALGS['recursive']['ratioVsGrid']:.2f}",
    "@@REC_FIELD@@": f"{kb(ALGS['recursive']['storedFieldBytes']):.1f}",
    "@@REC_FIELD_KB@@": f"{kb(ALGS['recursive']['storedFieldBytes']):.1f}",
    "@@REC_COEFF_KB@@": f"{kb(ALGS['recursive']['recursiveModelBytes']):.1f}",
    "@@REC_OCT_KB@@": f"{kb(ALGS['recursive'].get('octreeBytes', 0)):.1f}",
    "@@REC_FILE@@": f"{kb(ALGS['recursive']['fileBytes']):.1f}",
    "@@REC_RMS@@": f"{ALGS['recursive']['surfaceRms']:.6f}",
    "@@REC_RMS_SCI@@": sci_tex(ALGS['recursive']['surfaceRms']),
    "@@REC_MAX@@": f"{ALGS['recursive']['surfaceMax']:.6f}",
    "@@REC_NORMAL@@": f"{ALGS['recursive']['normalMeanDeg']:.2f}",
    "@@REC_GDEV@@": f"{ALGS['recursive'].get('gradDev', 0):.3f}",
    "@@REC_IOU@@": f"{ALGS['recursive']['iou']:.4f}",
    "@@REC_THIN@@": f"{ALGS['recursive']['thinRecall']:.3f}",
    "@@REC_SDF_RMS@@": f"{ALGS['recursive']['sdfRms']:.6f}",
    "@@REC_RAY@@": f"{ALGS['recursive']['finestRayMs']:.2f}",
    "@@REC_AUTO_RAY@@": f"{ALGS['recursive']['autoRayMs']:.2f}",
    "@@REC_AUTO_LOD@@": f"{ALGS['recursive']['autoAvgLod']:.2f}",
    "@@REC_STEPS@@": f"{ALGS['recursive']['avgSteps']:.2f}",
    "@@REC_EVALS@@": f"{ALGS['recursive'].get('avgCorrectionEvals', 0):.2f}",
    "@@REC_TRAV@@": f"{ALGS['recursive'].get('avgTraversalSteps', 0):.2f}",
    "@@REC_TRAFFIC@@": f"{ALGS['recursive'].get('estTrafficMB', 0):.1f}",
    "@@REC_BW@@": f"{ALGS['recursive'].get('estBandwidthGBs', 0):.2f}",
    "@@REC_COEFFS@@": f"{int(ALGS['recursive']['recursiveCoeffCount']):,}".replace(",", "{,}"),
    "@@REC_DESCS@@": f"{int(ALGS['recursive'].get('recursiveModelDescriptorCount', 0)):,}".replace(",", "{,}"),
    "@@REC_NODES@@": f"{int(ALGS['recursive'].get('octreeNodeCount', 0)):,}".replace(",", "{,}"),
    "@@REC_LEAVES@@": f"{int(ALGS['recursive'].get('octreeLeafCount', 0)):,}".replace(",", "{,}"),
    "@@REC_CONST@@": f"{int(ALGS['recursive'].get('recursiveConstantNodes', 0)):,}".replace(",", "{,}"),
    "@@REC_LIN@@": f"{int(ALGS['recursive'].get('recursiveLinearNodes', 0)):,}".replace(",", "{,}"),
    "@@REC_QUAD@@": f"{int(ALGS['recursive'].get('recursiveQuadraticNodes', 0)):,}".replace(",", "{,}"),
    "@@REC_SPEC@@": f"{int(ALGS['recursive'].get('recursiveSpectralNodes', 0)):,}".replace(",", "{,}"),
    "@@REC_EXPR@@": f"{int(ALGS['recursive'].get('recursiveExpressionNodes', 0)):,}".replace(",", "{,}"),
    "@@REC_CLASSIFIED@@": f"{int(ALGS['recursive'].get('recursiveClassifiedLeaves', 0)):,}".replace(",", "{,}"),
    "@@REC_CERTIFIED@@": f"{int(ALGS['recursive'].get('recursiveCertifiedLeaves', 0)):,}".replace(",", "{,}"),
    "@@REC_BOUND_NEAR@@": f"{ALGS['recursive'].get('boundNear', 0):.5f}",
    "@@REC_BOUND_FAR@@": f"{ALGS['recursive'].get('boundFar', 0):.5f}",
    "@@REC_BOUND_EMPNEAR@@": f"{ALGS['recursive'].get('boundNearEmpirical', 0):.5f}",
    "@@REC_BOUND_EMPFAR@@": f"{ALGS['recursive'].get('boundFarEmpirical', 0):.5f}",
    "@@REC_LOD0_RMS@@": f"{ALGS['recursive']['perLod'][0]['surfaceRms']:.5f}",
    "@@REC_LOD1_RMS@@": f"{ALGS['recursive']['perLod'][1]['surfaceRms']:.5f}",
    "@@REC_LOD2_RMS@@": f"{ALGS['recursive']['perLod'][2]['surfaceRms']:.5f}",
    "@@REC_LOD3_RMS@@": f"{ALGS['recursive']['perLod'][3]['surfaceRms']:.5f}",
}
for k, v in repl.items():
    tex = tex.replace(k, v)
assert "@@" not in tex
out = os.path.join(HERE, "technical_report.tex")
with open(out, "w") as f:
    f.write(tex)
print("wrote", out)
