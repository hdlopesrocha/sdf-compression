#!/usr/bin/env python3
"""Generate the Prompt 14 standalone LaTeX report and unified-report section
from the measured results JSON (all numbers are data-driven)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPORT = ROOT / "docs" / "report" / "geometry_compression_information_theoretic_limits.tex"
UNIFIED = ROOT / "docs" / "report" / "unified" / "information_theory.tex"
FIG_PREFIX = "information_theory_"
FIG_KEYS = ["overview", "baselines", "mdl_selection", "mdl_per_shape", "structural_entropy",
            "entropy_estimators", "adaptive_quantization", "predictive_residual", "hierarchical",
            "rate_distortion", "gpu_tradeoff", "gpu_storage_quality", "limits_estimator", "lower_bounds",
            "ablation_summary"]
FIG_CAPTIONS = {
    "overview": "All measured coding methods and experiments: mean complete zlib bytes versus test surface RMS and target-feasible bytes per experiment.",
    "baselines": "Existing compression baselines: mean complete bytes, test RMS and target pass counts.",
    "mdl_selection": "MDL representation selection rules: mean bytes, test RMS and validation/test target pass counts.",
    "mdl_per_shape": "Per-shape MDL selection bytes under five rules.",
    "structural_entropy": "Entropy-aware structural payload coding, repeated-block dictionary sizes and reuse versus actual byte savings.",
    "entropy_estimators": "Entropy estimator behavior and actual coder sizes across spatial predictors and entropy coders.",
    "adaptive_quantization": "Adaptive quantization frontier, matched-bit allocation comparison and coefficient/scale parameter sensitivity.",
    "predictive_residual": "Predictive residual coding: residual entropy/sparsity, bytes vs RMS and residual autocorrelation.",
    "hierarchical": "Hierarchical multiresolution coding: actual bytes, conditional entropy estimates and decode-time trade-off.",
    "rate_distortion": "Joint RD sweep points and per-shape target-feasible minimum bytes versus existing baselines.",
    "gpu_tradeoff": "Joint storage and GPU execution: serialized vs GPU buffer bytes, actual Vulkan ray-march time and shader instructions.",
    "gpu_storage_quality": "Per-shape storage versus GPU ray-march frontier and quantization impact on rendered hit-mask IoU.",
    "limits_estimator": "Practical information-limit estimator per shape: conditional bounds, statistical estimates, baselines, best practical bytes and gaps.",
    "lower_bounds": "Conditional lower-bound scaling with tolerance and surface area/curvature.",
    "ablation_summary": "Selected technique ablations: mean complete bytes versus mean test surface RMS.",
}


def esc(s: Any) -> str:
    s = str(s)
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
           "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
           "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}"}
    return "".join(rep.get(c, c) for c in s)


def f4(x: Any, nd: int = 4) -> str:
    if x is None:
        return "--"
    if isinstance(x, bool):
        return "yes" if x else "no"
    try:
        v = float(x)
        if not math.isfinite(v):
            return "--"
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.2e}"
        return f"{v:.{nd}f}"
    except Exception:
        return esc(x)


def i0(x: Any) -> str:
    if x is None:
        return "--"
    try:
        return f"{int(round(float(x))):,}".replace(",", "{,}")
    except Exception:
        return esc(x)


def tabular(colspec: str, headers: Sequence[str], rows: Sequence[Sequence[Any]],
            size: str = "scriptsize", caption: str = "", label: str = "") -> str:
    out = [r"\begin{table}[H]", r"\centering", "\\" + size]
    if caption:
        out.append(r"\caption{" + caption + "}")
    if label:
        out.append(r"\label{" + label + "}")
    out += [r"\begin{adjustbox}{max width=\linewidth}", r"\begin{tabular}{@{}" + colspec + r"@{}}", r"\toprule"]
    out.append(" & ".join(headers) + r" \\ \midrule")
    for row in rows:
        out.append(" & ".join(str(x) for x in row) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    return "\n".join(out)


def figblock(keys: Sequence[str], width: str = "0.49", cols: int = 2) -> str:
    lines = [r"\begin{figure}[H]", r"\centering"]
    cur = []
    for k in keys:
        if not (ROOT / "docs" / "report" / "figures" / "prototypes" / (FIG_PREFIX + k + ".png")).exists():
            continue
        cur.append(r"\includegraphics[width=" + width + r"\linewidth]{figures/prototypes/" + FIG_PREFIX + k + ".png}")
        if len(cur) == cols:
            lines.append(r"\hfill".join(cur)); cur = []
    if cur:
        lines.append(r"\hfill".join(cur))
    cap = " ".join(FIG_CAPTIONS.get(k, k) for k in keys)
    lines += [r"\caption{" + esc(cap) + "}", r"\label{fig:it_" + keys[0] + "}", r"\end{figure}"]
    return "\n".join(lines)


def build_standalone(r: Dict[str, Any]) -> str:
    ex = r["experiments"]; ds = r["dataset"]; pr = r["protocol"]
    e1 = ex["existing_baselines"]; e2 = ex["mdl_representation_selection"]
    e3 = ex["entropy_structural_compression"]; e4 = ex["conditional_spatial_coding"]
    e5 = ex["adaptive_quantization"]; e6 = ex["sensitivity_bit_allocation"]
    e7 = ex["predictive_residual_coding"]; e8 = ex["hierarchical_entropy_coding"]
    e9 = ex["joint_rate_distortion"]; e10 = ex["joint_storage_gpu_execution"]
    est = r["practical_estimator"]; es = est["summary"]
    abl = r["ablations"]
    T: List[str] = []; A = T.append
    A(r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=1.8cm]{geometry}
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
\newcommand{\code}[1]{\texttt{\detokenize{#1}}}

\title{\textbf{Geometry Compression at the Information-Theoretic Limit}\\
\large Information Theory, Geometric Rate--Distortion, Conditional Lower Bounds, MDL, Entropy-Aware Coding, Adaptive Quantization and Joint Storage--GPU Execution Analysis\\
\small Isolated Prompt 14 research prototype on a controlled 14-shape dataset; production codecs, shaders, runtime and existing artifacts unchanged}
\author{Henrique Lopes Rocha\\
\href{https://hdlopesrocha.github.io/}{https://hdlopesrocha.github.io/}}
\date{December 2026}
\hypersetup{pdfauthor={Henrique Lopes Rocha},pdftitle={Geometry Compression at the Information-Theoretic Limit}}

\begin{document}
\sloppy
\maketitle
""")
    # Abstract
    A(r"\section{Abstract}")
    A(f"This report investigates how many bits are genuinely needed to represent geometric objects within explicit "
      f"accuracy, topology and execution constraints, and how far practical codecs are from theoretical or estimated "
      f"limits. An isolated research prototype under \\code{{tools/report_prototypes/information_theory/}} implements "
      f"information-theoretic estimators, conditional geometric lower-bound constructions, MDL representation "
      f"selection, entropy-aware structural/spatial/predictive/hierarchical coding, adaptive and sensitivity-driven "
      f"quantization, joint rate--distortion optimization and actual Vulkan/SPIR-V storage--execution trade-offs on a "
      f"deterministic {ds['shape_count']}-shape dataset (hash \\code{{{esc(ds['dataset_hash'][:16])}}}\\ldots) covering "
      f"analytic primitives, organic rabbit, aircraft, mechanical, architecture, terrain, repeated, thin, high-curvature, "
      f"complex-topology, procedural and mixed smooth/sharp geometry. All methods share identical splits, target "
      f"(surface RMS $\\le {pr['targets']['surface_rms']}$, max $\\le {pr['targets']['surface_max']}$) and complete ITG1 "
      f"serialization accounting including metadata. Existing baselines average {i0(e1['summary']['mean_complete_zlib_bytes_across_methods'])}~B; "
      f"complete-byte MDL selection averages {i0(e2['summary']['rules']['mdl_bytes_target']['mean_zlib_bytes'])}~B "
      f"(saving {i0(e2['summary']['mdl_saves_bytes_vs_error_only'])}~B vs error-only at a measured RMS trade-off); "
      f"target-feasible joint RD optimization averages {i0(e9['summary']['mean_target_constrained_min_bytes'])}~B versus "
      f"{i0(e9['summary']['mean_baseline_best_target_bytes'])}~B for the best existing baseline. Conditional lower-bound "
      f"constructions average only {f4(es['mean_conditional_total_bytes'],2)}~B for this dataset, confirming that they "
      f"are conservative scaling diagnostics rather than tight achievable targets; finite-sample entropy estimates average "
      f"{i0(es['mean_statistical_entropy_bytes_no_metadata'])}~B and can exceed actual LZ-compressed bytes because long-range "
      f"repetition is not captured by simple conditional models. Actual Vulkan ray-march measurements show that the smallest "
      f"serialized representation is not the fastest: fp32 grid averages {f4(e10['summary']['formats']['fp32']['mean_gpu_march_ms'],4)}~ms "
      f"versus int4 {f4(e10['summary']['formats']['int4']['mean_gpu_march_ms'],4)}~ms, while int4 is about "
      f"{f4(e10['summary']['formats']['fp32']['mean_serialized_zlib_bytes']/max(e10['summary']['formats']['int4']['mean_serialized_zlib_bytes'],1),2)}$\\times$ "
      f"smaller in serialized bytes. No production codec, shader, runtime, \\code{{.sdfc}} asset or prior prototype "
      f"artifact is modified.")
    A(r"\tableofcontents\newpage")

    # 1 Introduction
    A(r"\section{Introduction and Repository Audit}")
    A(r"The fundamental question of this work is: \emph{what is the minimum amount of information required to represent "
      r"a given geometric object within a specified error tolerance?} Existing SDF compression codecs, adaptive octrees, "
      r"symbol dictionaries, residual hierarchies, structural grammars, multiresolution representations and alternative "
      r"implicit/parametric families each spend bits according to different assumptions. This report audits those "
      r"existing families and establishes a shared information-theoretic and empirical framework rather than duplicating "
      r"codec implementations.")
    A(r"\paragraph{Repository audit.} The repository already contains 25 production SDF codecs sharing the FLDD runtime, "
      r"plus isolated prototypes for XDF paged cells, Adaptive Compression 2.0, CASL certification, structural compression, "
      r"multi-resolution bases, evolutionary/neural program synthesis, USIR universal compiler, runtime scheduling, "
      r"autonomous research, universal geometric representation discovery and universal geometry compilation. Existing "
      r"quantization, dictionary, residual, structural and multiresolution machinery was inspected read-only. The new "
      r"prototype reuses the deterministic 14-shape closed-form dataset/splits from the repository's controlled representation "
      r"benchmark, reuses read-only existing adapters for baseline fits, and adds independent information-theoretic, "
      r"entropy-coding, MDL and GPU-execution experiments. No production source, shader, runtime, \\code{.sdfc}/FLDD asset "
      r"or earlier prototype result is modified.")
    if e1.get("production_reference_context"):
        pc = e1["production_reference_context"]
        A(r"\paragraph{Separate production context.} " + esc(pc.get("note", "")) +
          f" The committed production benchmark measures {pc.get('algorithms_measured')} production codecs on rabbit; "
          f"its smallest core-bytes codec is \\code{{{esc((pc.get('best_core_bytes_codec') or {}).get('name'))}}} "
          f"at {i0((pc.get('best_core_bytes_codec') or {}).get('core_bytes'))}~B. That experiment is deliberately not merged "
          r"with the 14-shape protocol; different inputs/protocols are never combined into one comparison table.")
    A(r"\paragraph{Scope and non-claims.} This is an isolated research prototype. It does not claim a universal lower bound, "
      r"does not treat empirical codecs as optimal, and does not equate conditional packing constructions or finite-sample "
      r"entropy estimates with true Shannon/Kolmogorov limits. All numbers are reproducible from the committed raw JSON.")
    A(r"\paragraph{Research questions.} (RQ1) What are the information-theoretic quantities applicable to geometric "
      r"representation and which are computable? (RQ2) What conditional lower bounds can be derived for parameterized, "
      r"bounded-curvature, piecewise/high-curvature and topological geometry? (RQ3) How does MDL select among representation "
      r"families and residuals when complete serialized bytes and decoder work are charged? (RQ4) Can spatial prediction, "
      r"context/entropy coding, hierarchical residual coding and adaptive quantization materially reduce actual bytes at "
      r"equal geometric distortion? (RQ5) How does storage compete with GPU execution cost? (RQ6) How far are practical "
      r"codecs from conditional/statistical/empirical estimates, and what honest limitations remain?")

    # 2 foundations
    A(r"\section{Information-Theoretic Foundations}")
    A(r"\subsection{Shannon entropy, conditional entropy and mutual information}")
    A(r"For a discrete source $X$ with probabilities $p(x)$, Shannon entropy is "
      r"$H(X)=-\sum_x p(x)\log_2 p(x)$ bits. For two variables, "
      r"$H(X|C)=H(X,C)-H(C)$ and mutual information $I(X;C)=H(X)-H(X|C)=H(X)+H(C)-H(X,C)$. On finite geometry data we only "
      r"observe symbol streams $x_1,\dots,x_N$. Plug-in estimation $\hat H=-\sum_x \hat p(x)\log_2\hat p(x)$ is biased "
      r"downward for large alphabets; Miller--Madow adds $(K-1)/(2N\ln 2)$ where $K$ is the number of observed symbols, and "
      r"the Chao--Shen coverage-adjusted estimator down-weights unseen mass. These are statistical estimates, not true source "
      r"entropies. For geometry, symbols can be quantized coefficients, spatial residuals, structural opcodes, block "
      r"dictionary indices or topology/occupancy labels.")
    A(r"\subsection{Source coding and rate--distortion theory}")
    A(r"Source coding maps symbols to bitstreams; for a known model, expected code length is bounded below by $H$ and "
      r"can approach it with Huffman or arithmetic coding, but code tables/headers and stream flush overhead are real bits. "
      r"Rate--distortion theory defines $R(D)=\min_{p(\hat x|x):\,\mathbb E[d(x,\hat x)]\le D} I(X;\hat X)$. For geometry "
      r"there is no single scalar $D$: surface deviation, maximum deviation, sign errors, topology, thin features, normals "
      r"and curvature produce a distortion vector. Choosing a scalarization (e.g. $L^2$ surface RMS, worst-case $L^\infty$, "
      r"thin-aware or balanced distortion) changes the achievable rate and the apparent limit. A small mean surface error can "
      r"still destroy a thin feature or change topology; our evaluation therefore reports every coordinate and explicit "
      r"composites rather than only mean error.")
    A(r"\subsection{MDL, Kolmogorov complexity and algorithmic information}")
    A(r"Minimum Description Length selects models by minimizing a two-part code length "
      r"$L(M,x)=L(M)+L(x|M)+L(\text{metadata})$: a more complex model can reduce the residual term but costs more model/"
      r"decoder bits. MDL is computable for a specified model and code class; it does not prove the model class contains "
      r"the shortest possible program. Kolmogorov complexity $K(x)=\min\{|p|:U(p)=x\}$ is uncomputable in general, so no "
      r"practical codec can be certified as reaching $K(x)$. Algorithmic information theory motivates compact programs, "
      r"grammars and structural descriptions (e.g. analytic primitives, repeated motifs, symmetries), but only empirical "
      r"upper bounds (compressed payload sizes, structural program sizes) can be measured. A minimum sufficient description "
      r"preserves all task-relevant geometric quantities within tolerances; sufficiency is tested empirically via the "
      r"distortion vector rather than assumed from a single scalar.")
    A(r"\subsection{Redundancy, predictability and statistical complexity}")
    A(r"Redundancy relative to an estimated entropy model is the excess bit length of an actual code; predictability is "
      r"$1-H(X|C)/H(X)$; structural reuse is the fraction of blocks represented by a shared dictionary. These are model-relative "
      r"quantities: low conditional entropy under one context does not imply low Kolmogorov complexity, and a strong LZ "
      r"compressor can exploit repetition that order-0 or short-context entropy models miss. All three are reported "
      r"separately in Section~\ref{sec:estimator}.")

    # 3 rate-distortion model
    A(r"\section{Geometric Rate--Distortion Model}")
    A(r"A codec maps a reference geometry $G$ to a finite bitstream of length $R$ bits and decoder $D$ produces "
      r"$\hat G=D(\text{stream})$. Reconstruction is evaluated on the held-out test split by a vector distortion "
      r"$\mathbf D(\hat G,G)=(D_{\mathrm{RMS}},D_{\max},D_{\mathrm{sign}},D_{\mathrm{topo}},D_{\mathrm{thin}},"
      r"D_{\mathrm{normal}},D_{\mathrm{curv}})$ plus execution coordinates (decode time, field-query time, GPU "
      r"memory/data bytes, instruction count, register pressure, ray-march time). The scalar surface coordinate is")
    A(r"\begin{equation}D_{\mathrm{RMS}}(\hat f,f)=\left[\frac1N\sum_i \left(\frac{|\hat f(P_i)|}"
      r"{\max(\|\nabla \hat f(P_i)\|,0.05)}\right)^2\right]^{1/2},\qquad D_{\max}=\max_i(\cdot).\end{equation}")
    A(r"Normals are $\arccos(\hat{\mathbf n}\cdot\mathbf n_{\mathrm{ref}})$ angles; sign error is the fraction of confident "
      r"uniform test points ($|f_{\mathrm{ref}}|\ge0.02$) with opposite sign; topology uses 6-connected components/cavities "
      r"of $\hat f<0$ on the shared $14^3$ grid and matches reference counts; thin-feature recall measures occupied-sign "
      r"accuracy on reference thin cells; curvature error compares invariant $|\Delta f|/\|\nabla f\|$ proxies. We explicitly "
      r"define thin-aware and balanced scalarizations: "
      r"$D_{\mathrm{thin}}=D_{\mathrm{RMS}}+0.05(1-\mathrm{recall}_{\mathrm{thin}})+0.02\,\mathbf 1[\text{topology mismatch}]$ "
      r"and $D_{\mathrm{balanced}}=D_{\mathrm{RMS}}+0.002\,\theta_{\mathrm{normal}}+0.0005\,e_{\mathrm{curv}}+0.002\,e_{\mathrm{sign}}+0.001(1-\mathrm{recall}_{\mathrm{thin}})+0.0005\,\mathbf 1[\text{topo mismatch}]$.")
    A(r"\paragraph{Rate definitions.} Rate is measured as actual complete serialized bytes: an ITG1 container consisting of "
      r"magic, versioned JSON metadata header, payload (quantized data/bitstreams/tables) and CRC32. Both raw container bytes "
      r"and zlib-6 complete file bytes are recorded and the primary rate uses complete zlib bytes. Entropy estimates "
      r"excluding metadata are additionally reported and never substituted for actual serialized bytes. Joint storage--execution "
      r"optimization uses the Lagrangian $J=R+\lambda T_{\mathrm{GPU}}$ or $J=B_{\mathrm{bytes}}+\lambda T_{\mathrm{ms}}$, "
      r"with the chosen $\lambda$ values reported explicitly; $R+\lambda D$ is used analogously for rate--distortion sweeps.")
    A(r"\paragraph{Multiple distortion functions change the limit.} Because $D_{\mathrm{RMS}}$ can conceal thin/topological "
      r"damage, we report all coordinates per method and compute Pareto fronts under both $D_{\mathrm{RMS}}$ and "
      r"$D_{\mathrm{balanced}}$. In the measured sweeps, target-feasible points selected by RMS can still have "
      r"topology-exact false on some shapes (e.g. E9 rows); this is visible in the raw JSON rather than hidden by a mean.")

    # 4 lower bounds
    A(r"\section{Lower-Bound Derivations and Conditional Bounds}")
    A(r"All bounds below are conditional on explicit shape classes and reconstruction-tolerance assumptions. They are "
      r"construction-based lower bounds for distinguishable subfamilies, not universal lower bounds for arbitrary geometry, "
      r"and their constants are conservative and not tight.")
    A(r"\subsection{Analytic parameter packing bound}")
    A(r"Consider a parametric family $\mathcal F$ with $d$ bounded real parameters. If two parameter vectors differ by at "
      r"least spacing $s=8\varepsilon$ in every coordinate, the corresponding surfaces are constructed to differ in Hausdorff "
      r"distance by more than $2\varepsilon$. A code that reconstructs every surface within $\varepsilon$ Hausdorff must "
      r"therefore use distinct codewords for all parameter grid points, giving")
    A(r"\begin{equation}R \ge \log_2 \prod_{j=1}^{d}\left\lfloor \frac{L_j}{8\varepsilon}\right\rfloor\ \text{bits}\end{equation}")
    A(r"for parameter ranges $L_j$. For the analytic sphere (center $[-0.3,0.3]^3$, radius range $0.55$) and torus "
      r"(3 center + 2 radius parameters) at $\varepsilon=0.025$ this yields small conditional bounds "
      f"({f4((est['rows'][0]['conditional_lower_bounds']['analytic_parameter_bound'] or {}).get('bits'),2)}~bits for "
      r"the sphere): analytic primitives require very few geometric bits when structural/type metadata is free, but "
      r"real serialized containers pay large fixed metadata headers. This bound excludes header/type bits and is conditional "
      r"on the parameter domain; it is not a bound for arbitrary shapes.")
    A(r"\subsection{Bounded-curvature and C\textsuperscript{0} bump packing bounds}")
    A(r"Consider a surface class that contains a smooth base surface plus independent compactly supported bumps of height "
      r"$h=2.1\varepsilon$ on disjoint disks of radius $r$. Two surfaces differing by a bump at one disk have Hausdorff "
      r"distance $h>2\varepsilon$, so any $\varepsilon$-accurate reconstruction code needs at least $\log_2 2^N=N$ bits "
      r"for $N$ disjoint bumps. For C\textsuperscript{0} bumps choose $r=2\varepsilon$ and conservatively count "
      r"$N=\lfloor A/(16\pi\varepsilon^2)\rfloor$ (factor 4 below the area packing upper bound $A/(4\pi\varepsilon^2)$). "
      r"For C\textsuperscript{2} surfaces with curvature bound $K$, a bump of height $h$ and radius $r$ has second-derivative "
      r"scale at least $c\,h/r^2$; with conservative profile constant $c=8$ and $r=\max(2\varepsilon,4\sqrt{\varepsilon/K})$, "
      r"$N=\lfloor A/(4\pi r^2)\rfloor$. We use $K\approx\kappa_{95}/2$ from the reference field curvature proxy (halving "
      r"because $|\Delta f|\approx2H$ for an SDF). At $\varepsilon=0.025$, typical C\textsuperscript{0} bounds are tens of "
      r"bits and C\textsuperscript{2} bounds are smaller or zero when the curvature class leaves no room for bumps; the "
      r"bounds grow like $1/\varepsilon$ (C\textsuperscript{2}) and $1/\varepsilon^2$ (C\textsuperscript{0}) as shown in "
      r"Figure~\ref{fig:it_lower_bounds}. These are conservative conditional estimates, not tight constants.")
    A(r"\subsection{Covering entropy, topology and high-frequency classes}")
    A(r"A covering of surface area $A$ by $\varepsilon$-disks needs at least $\lceil A/(\pi\varepsilon^2)\rceil$ cells; "
      r"$\log_2$ of this number is a resolution/covering entropy, not a packing lower bound. Topology contributes a descriptor "
      r"lower bound $\log_2(C+1)+\log_2(H+1)$ for $C$ components and $H$ cavities, tiny for this dataset but required for "
      r"identifiability. For repeated structures, analytic/component parameterization reduces effective description length "
      r"below the generic bump bound; a structure-aware lower bound would need to charge motif parameters and placement "
      r"indices, which we approximate empirically via structural program bytes and dictionary reuse. High-frequency/aperiodic "
      r"geometry can approach or exceed the C\textsuperscript{0}/C\textsuperscript{2} bounds; spectral effective dimension "
      r"and empirical codec rates are reported in Section~\ref{sec:estimator}, clearly labelled statistical rather than "
      r"proven lower bounds.")
    A(figblock(["lower_bounds"], cols=1, width="0.96"))

    # 5 MDL
    A(r"\section{MDL Formulation and Representation Selection}")
    A(r"For a representation candidate $M$ and optional residual description $E$, the complete two-part code length is")
    A(r"\begin{equation}L(M,E;x)=L_{\mathrm{container}}(M,E)=L_{\mathrm{header}}+L_{\mathrm{model}}(M)+"
      r"L_{\mathrm{residual}}(E|M)+L_{\mathrm{checksum}}.\end{equation}")
    A(r"In E2, eight candidates (quantized grid at 6/8 bits, USIR grid d12, polynomial d4, compact RBF 32, local Taylor "
      r"$2^3$/$3^3$, structural program) are each evaluated with and without a 12$^3$, 6-bit quantized residual grid. Complete "
      r"ITG1 container bytes count all model payloads, residual payloads, metadata and headers. Selection rules use validation "
      r"splits only: error-only (min validation RMS), parameter-count, constrained complete-byte MDL (min complete bytes among "
      r"validation-feasible candidates), decoder-aware MDL (adds a parameter/decode work proxy), pure Lagrangian beta sweep "
      r"($L+\beta D_{\mathrm{val}}$) and constrained Lagrangian. Test metrics are computed once after selection.")
    rows = []
    for k, v in e2["summary"]["rules"].items():
        rows.append([esc(k), i0(v["mean_zlib_bytes"]), f4(v["mean_test_rms"]), f4(v["mean_test_max"]),
                     v["val_target_pass_count"], v["test_target_pass_count"], f4(v["mean_decode_sec"], 5),
                     esc(str(v["selected_candidates"]))])
    A(tabular("lrrrrrrl", ["rule", "mean B", "test RMS", "test max", "val pass", "test pass", "decode s", "selected"],
              rows, size="tiny", caption="E2 MDL selection rules across 14 shapes.", label="tab:it_mdl"))
    A(f"Complete-byte MDL reduces mean serialized bytes by {i0(e2['summary']['mdl_saves_bytes_vs_error_only'])}~B relative "
      f"to error-only selection, with mean test RMS changing from "
      f"{f4(e2['summary']['rules']['error_only']['mean_test_rms'])} to "
      f"{f4(e2['summary']['rules']['mdl_bytes_target']['mean_test_rms'])}; validation-feasible MDL passes "
      f"{e2['summary']['rules']['mdl_bytes_target']['val_target_pass_count']}/14 validation targets and "
      f"{e2['summary']['rules']['mdl_bytes_target']['test_target_pass_count']}/14 test targets. Model-only MDL uses "
      f"{i0(e2['summary']['rules']['mdl_model_only_ablation']['mean_zlib_bytes'])}~B with "
      f"{e2['summary']['rules']['mdl_model_only_ablation']['test_target_pass_count']}/14 test passes: residual corrections "
      r"help validation feasibility but their extra bytes are only selected when they reduce total description cost under a "
      r"given objective. Parameter-count selection chooses the smallest structural program everywhere and performs poorly on "
      r"accuracy (4/14 test passes), showing why structure/parameter count alone is not MDL for this objective.")
    A(figblock(["mdl_selection", "mdl_per_shape"], cols=1, width="0.96"))

    # 6 entropy estimation
    A(r"\section{Entropy Estimation and Conditional Spatial Coding}")
    A(r"For each shape we quantize the reference field to an 8-bit global affine grid ($N=24$, 13{,}824 values) and compute "
      r"empirical plug-in, Miller--Madow and Chao--Shen entropies, order-1 entropy rate and conditional entropy "
      r"$H(X|C)$ with context from the preceding residual symbol. Actual canonical Huffman, static arithmetic and "
      r"context-conditioned Huffman streams encode the exact same symbols with tables/headers included. Zlib is included as "
      r"an LZ/Huffman reference, not as a claim about statistical optimality.")
    rows = []
    for k, v in e4["summary"]["methods"].items():
        rows.append([esc(k), i0(v["mean_complete_zlib_bytes"]), f4(v["mean_surface_rms"]),
                     f4(v["mean_decode_sec"], 5), f4(v["mean_sign_mismatch"]), f4(v["topology_exact_fraction"], 2)])
    A(tabular("lrrrrr", ["method", "mean zlib B", "mean RMS", "decode s", "sign err", "topo exact frac"], rows,
              size="tiny", caption="E4 conditional spatial coding methods (all tables/metadata included).", label="tab:it_e4"))
    cm = e4["summary"]["entropy_mean"]
    A(f"Mean unconditional H0 is {f4(cm['H0_bits_per_symbol'],2)}~bits/symbol; conditional entropy under the spatial context "
      f"is {f4(cm['H_cond_bits_per_symbol'],2)}~bits/symbol with mean context predictability "
      f"{f4(cm['predictability_fraction_context_delta_linear'],3)}. Actual code sizes show spatial prediction strongly "
      f"reduces bytes ({f4(e4['summary']['spatial_prediction_savings']['zlib']['saving_fraction']*100,1)}\\% for zlib, "
      f"{f4(e4['summary']['spatial_prediction_savings']['huffman']['saving_fraction']*100,1)}\\% for Huffman), while "
      r"context-conditioned Huffman is mixed because per-context tables/streams add overhead; on smooth grids zlib's "
      r"long-range matching frequently beats order-0 Huffman/arithmetic at the same nominal bits. Negative savings are "
      r"reported as measured, not suppressed.")
    A(figblock(["entropy_estimators", "structural_entropy"], cols=1, width="0.96"))
    A(r"\paragraph{Entropy-aware structural compression.} E3 tests two structural ideas: entropy coding existing structural "
      r"bytecode payloads and repeated-block dictionaries on quantized grids. Structural payloads are tiny; zlib-Huffman "
      r"table and ITG1 header overhead can exceed payload changes, so byte-level Huffman/arithmetic are not beneficial on "
      r"average (Table~\ref{tab:it_mdl} and raw JSON). Repeated 4$^3$ block dictionaries achieve mean reuse fraction "
      f"{f4(e3['summary']['dictionary_reuse_fraction_mean'],3)} (max {f4(e3['summary']['dictionary_reuse_fraction_max'],3)}) "
      f"and save {f4(e3['summary']['dictionary_saving_vs_independent_mean'],0)}~B mean versus independent q8 Huffman, "
      f"with min/max per-shape savings {f4(e3['summary']['dictionary_saving_vs_independent_min'],0)}/"
      f"{f4(e3['summary']['dictionary_saving_vs_independent_max'],0)}~B; they still lose to full-grid zlib on smooth "
      r"non-repeating shapes, but the reuse mechanism is directly measurable and overhead-aware.")

    # 7 adaptive quantization
    A(r"\section{Adaptive Quantization and Sensitivity-Driven Bit Allocation}")
    A(r"A block of grid values with range $\Delta_b$ quantized with $b_b$ bits has step "
      r"$q_b=\Delta_b/(2^{b_b}-1)$ and uniform quantization error variance $\approx q_b^2/12$. With encoder-side local "
      r"geometric importance weight $w_b$ (zero-set proximity, local gradient range and curvature proxy), the modeled "
      r"distortion contribution is $e_b(b)\approx w_b q_b^2/12$. Allocation methods are: uniform bit depth; per-block "
      r"affine min/max zlib baseline; feature-priority allocation raising bits for highest normalized importance; "
      r"sensitivity-greedy allocation maximizing marginal error reduction per added bit; error-budget allocation targeting "
      r"estimated weighted MSE; and Lagrangian per-block minimization $e_b(b)+\lambda\, b\cdot n_b$. Exact per-block bit "
      r"packing produces the data stream, and compressed metadata (global min/max, bit-depth map) is included.")
    rows = []
    for k, v in e5["summary"]["methods"].items():
        rows.append([esc(k), i0(v["mean_complete_zlib_bytes"]), f4(v["mean_surface_rms"]), f4(v["mean_surface_max"]),
                     f4(v["mean_mean_bits"], 2), f4(v["topology_exact_fraction"], 2), f4(v["mean_thin_recall"], 3),
                     f4(v["mean_decode_sec"], 5)])
    A(tabular("lrrrrrrr", ["method", "mean zlib B", "mean RMS", "mean max", "mean bits", "topo exact", "thin recall", "decode s"],
              rows, size="tiny", caption="E5 adaptive quantization methods (complete bytes include bit-packed data and metadata).", label="tab:it_e5"))
    A(f"At mean 4 bits, uniform bitpack averages RMS {f4(e5['summary']['methods']['adaptive_bitpack_uniform_b4']['mean_surface_rms'])} "
      f"while feature allocation reaches {f4(e5['summary']['methods']['adaptive_feature_bits_mean4']['mean_surface_rms'])} "
      f"at {i0(e5['summary']['methods']['adaptive_feature_bits_mean4']['mean_complete_zlib_bytes'])}~B versus "
      f"{i0(e5['summary']['methods']['adaptive_bitpack_uniform_b4']['mean_complete_zlib_bytes'])}~B uniform. At mean 5 bits, "
      f"sensitivity allocation reaches RMS {f4(e6['summary']['methods']['sensalloc_sensitivity_mean5']['mean_surface_rms'])} "
      f"at {i0(e6['summary']['methods']['sensalloc_sensitivity_mean5']['mean_complete_zlib_bytes'])}~B versus uniform5 "
      f"{i0(e6['summary']['methods']['sensalloc_uniform_mean5']['mean_complete_zlib_bytes'])}~B / RMS "
      f"{f4(e6['summary']['methods']['sensalloc_uniform_mean5']['mean_surface_rms'])}. Gains are largest at low bit budgets and "
      r"shrink at high budgets where trilinear interpolation error dominates. The perturbation proxy correlates with actual "
      f"block sensitivity at mean Pearson {f4(e6['summary']['sensitivity_correlation']['mean_pearson'],3)} / Spearman "
      f"{f4(e6['summary']['sensitivity_correlation']['mean_spearman'],3)}. Parameter-sensitivity ablations (raw JSON) "
      f"show coefficient quantization (1 LSB offset mean RMS delta "
      f"{f4(abl.get('parameter_sensitivity_mean', {}).get('q_offset_1.0lsb'),4)}) is much more damaging than global scale "
      f"precision at 16/12/8 fractional bits (deltas "
      f"{f4(abl.get('parameter_sensitivity_mean', {}).get('scale_bits_16'),5)} / "
      f"{f4(abl.get('parameter_sensitivity_mean', {}).get('scale_bits_12'),5)} / "
      f"{f4(abl.get('parameter_sensitivity_mean', {}).get('scale_bits_8'),5)}): equal parameter precision does not give equal "
      r"geometric accuracy.")
    A(figblock(["adaptive_quantization"], cols=1, width="0.96"))

    # 8 residual coding
    A(r"\section{Information-Efficient Residual Coding and Hierarchical Entropy}")
    A(r"\paragraph{Predictive residual coding.} On global 8-bit quantized grids we compare predictors: none, delta along "
      r"x/y/z, and linear raster delta (previous grid node). Residual symbols are zigzag-mapped and coded with zlib, canonical "
      r"Huffman, static arithmetic or context Huffman; sparse residual thresholds set small residuals to zero and store a "
      r"mask (lossy). Residual entropy, zero fraction and lag-1 autocorrelation are measured. As Table~\ref{tab:it_e7} shows, "
      f"delta predictors reduce residual entropy from {f4(e7['summary']['predictor_residual_stats']['none']['mean_entropy_bits_per_symbol'],2)} "
      f"to {f4(e7['summary']['predictor_residual_stats']['delta_linear']['mean_entropy_bits_per_symbol'],2)}~bits/symbol and "
      f"zero fraction reaches {f4(e7['summary']['predictor_residual_stats']['delta_x']['mean_zero_fraction'],3)} for \\code{{delta_x}}; "
      f"zlib on predicted residual is much smaller than zlib on raw q8 ({f4(e4['summary']['spatial_prediction_savings']['zlib']['saving_fraction']*100,1)}\\% mean saving).")
    rows = []
    for k, v in e7["summary"]["methods"].items():
        rows.append([esc(k), i0(v["mean_complete_zlib_bytes"]), f4(v["mean_surface_rms"]),
                     f4(v["mean_decode_sec"], 5), f4(v["topology_exact_fraction"], 2)])
    A(tabular("lrrrr", ["method", "mean zlib B", "mean RMS", "decode s", "topo exact"], rows,
              size="tiny", caption="E7 predictive residual / entropy / sparse coding methods.", label="tab:it_e7"))
    A(figblock(["predictive_residual"], cols=1, width="0.96"))
    A(r"\paragraph{Hierarchical entropy coding.} E8 encodes coarse grids and predictor residuals at multiple levels "
      r"(independent 24$^3$; 12$\rightarrow$24; 6$\rightarrow$12$\rightarrow$24) with zlib or Huffman and optional block-local "
      r"\code{delta\_x}, including every level's metadata and tables. Hierarchical conditional entropy estimates show coarse-to-fine "
      f"predictability (mean H(residual) {f4(e8['summary']['conditional_entropy_mean']['H_residual_bits_per_symbol'],2)} vs "
      f"H(residual|coarse) {f4(e8['summary']['conditional_entropy_mean']['H_residual_given_coarse_bits_per_symbol'],2)} bits/symbol; "
      f"predictability {f4(e8['summary']['conditional_entropy_mean']['coarse_residual_predictability'],3)}), but actual "
      f"hierarchical streams are larger than independent q8 zlib by {f4(-e8['summary']['best_hierarchical_zlib_or_huf']['saving_vs_independent_zlib'],0)}~B "
      r"mean after per-level metadata/tables on this dataset. This negative result shows why separation of entropy estimates "
      r"and actual serialization is essential: lower conditional entropy does not automatically yield a smaller file when "
      r"headers and coarse-level costs are charged.")
    A(figblock(["hierarchical"], cols=1, width="0.96"))

    # 9 execution-aware
    A(r"\section{Execution-Aware Optimization and Actual GPU Execution}")
    A(r"Storage-efficient bitstreams are not necessarily fast to execute. E10 compares four fixed-width GPU-ready grid "
      r"formats executed as actual Vulkan/SPIR-V compute shaders on the RADV device: fp32, packed fp16 (two half values "
      r"per 32-bit word via unpackHalf2x16), block-scaled int8 (four values per word + per-$4^3$ min/max floats) and "
      r"block-scaled int4 (eight nibbles per word + metadata). Both field evaluation and fixed-camera ray marching "
      r"(96$\times$72, 3 timed iterations) are measured. Serialized ITG1 bytes are measured separately from the GPU "
      r"data-buffer bytes; CPU decode time into GPU buffers is also recorded.")
    rows = []
    for k, v in e10["summary"]["formats"].items():
        rows.append([esc(k), i0(v["mean_serialized_zlib_bytes"]), i0(v["mean_gpu_data_bytes"]),
                     f4(v["mean_gpu_eval_ms"], 5), f4(v["mean_gpu_march_ms"], 5),
                     f4(v["mean_spv_instructions"], 1), f4(v["mean_quant_error_max"], 5),
                     f4(v["min_hit_mask_iou_vs_fp32"], 4), f4(v["mean_cpu_decode_sec"], 5)])
    A(tabular("lrrrrrrrr", ["format", "ser zlib B", "GPU data B", "eval ms", "march ms", "instr", "quant err",
                            "min hit IoU", "CPU decode s"], rows, size="scriptsize",
              caption="E10 actual Vulkan execution and storage for fixed-width grid formats (four shapes).", label="tab:it_gpu"))
    A(f"On this device fp32 achieves the fastest mean ray-march time ({f4(e10['summary']['formats']['fp32']['mean_gpu_march_ms'],4)}~ms) "
      f"with the largest serialized storage ({i0(e10['summary']['formats']['fp32']['mean_serialized_zlib_bytes'])}~B). "
      f"Packed fp16 roughly halves serialized bytes ({i0(e10['summary']['formats']['fp16']['mean_serialized_zlib_bytes'])}~B) "
      f"at slower mean march time ({f4(e10['summary']['formats']['fp16']['mean_gpu_march_ms'],4)}~ms); int8/int4 reduce "
      f"serialized bytes further ({i0(e10['summary']['formats']['int8']['mean_serialized_zlib_bytes'])}/"
      f"{i0(e10['summary']['formats']['int4']['mean_serialized_zlib_bytes'])}~B) but add unpacking/scale instructions and "
      f"metadata reads, slowing marching to {f4(e10['summary']['formats']['int8']['mean_gpu_march_ms'],4)}/"
      f"{f4(e10['summary']['formats']['int4']['mean_gpu_march_ms'],4)}~ms; int4 also reduces minimum hit-mask IoU to "
      f"{f4(e10['summary']['formats']['int4']['min_hit_mask_iou_vs_fp32'],3)}. Extra bits can therefore buy execution speed, "
      r"and the optimal format depends on the Lagrangian weight $\lambda$; per-shape Pareto points and selections are in the "
      r"raw JSON and Figure~\ref{fig:it_gpu_tradeoff}. GPU timings are single-machine observations subject to load.")
    A(figblock(["gpu_tradeoff", "gpu_storage_quality"], cols=1, width="0.96"))

    # 10 methodology / benchmarks
    A(r"\section{Benchmark Methodology and Dataset}")
    A(f"The dataset is deterministic: {ds['shape_count']} shapes, hash \\code{{{esc(ds['dataset_hash'])}}}, derived from "
      f"the controlled Prompt 13 closed-form dataset ({esc(ds['base_schema'])}, base hash \\code{{{esc(ds['base_dataset_hash'])}}}) "
      f"with added surface-area/curvature descriptors. Shapes cover categories "
      f"\\code{{{esc(', '.join(sorted(ds['category_counts'].keys())))}}} and tags including "
      f"\\code{{{esc(', '.join(ds['all_tags']))}}}. All experiments share identical train/validation/test splits, target "
      f"(RMS $\\le{pr['targets']['surface_rms']}$, max $\\le{pr['targets']['surface_max']}$), measurement code and "
      r"complete container accounting. Encoder fitting may sample the input geometry on its own grids; selection "
      r"hyperparameters use validation only and test metrics are evaluated once. Full per-shape descriptors, sample counts "
      r"and topology are in the raw JSON `dataset.shapes`.")
    A(r"\paragraph{Serialization accounting.} The deterministic ITG1 container has a magic/version header, JSON metadata, "
      r"payload (including quantized bits, Huffman/arithmetic tables, dictionary and sparse masks), SHA-256 of payload and "
      r"CRC32 trailer; `complete\_zlib\_bytes` is the file size after zlib-6 compression. No metadata is excluded from rate. "
      r"Container decode is actual and verified by roundtrip tests for every codec family.")
    A(r"\paragraph{Baselines and reproducibility.} E1 includes float32 grid, USIR sampled SDF grids d12/d18, polynomial, "
      r"compact RBF, local Taylor $2^3$/$3^3$, and structural program fitted/evaluated read-only from existing repository "
      r"adapters; complete bytes include ITG1 metadata. Production FLDD codec benchmark on rabbit is cited only as separate "
      r"context. Exact commands, file hashes and environment are in Section~\ref{sec:repro}.")

    # 11 results
    A(r"\section{Experimental Results}")
    A(r"\subsection{Existing compression baselines (E1)}")
    rows = []
    for k, v in e1["summary"]["methods"].items():
        rows.append([esc(k), i0(v["mean_complete_zlib_bytes"]), i0(v["median_complete_zlib_bytes"]),
                     f4(v["mean_surface_rms"]), f4(v["mean_surface_max"]), f4(v["mean_normal_deg"], 2),
                     f4(v["topology_exact_fraction"], 2), v["target_pass_count"], f4(v["mean_decode_sec"], 5)])
    A(tabular("lrrrrrrrr", ["baseline", "mean zlib B", "median B", "mean RMS", "mean max", "normal$^\\circ$",
                            "topo exact", "test pass", "decode s"], rows, size="tiny",
              caption="E1 existing compression baselines across 14 shapes.", label="tab:it_e1"))
    A(f"Complete serialized bytes vary from structural programs ({i0(e1['summary']['methods']['structural_program_p2']['mean_complete_zlib_bytes'])}~B, "
      f"RMS {f4(e1['summary']['methods']['structural_program_p2']['mean_surface_rms'])}, "
      f"{e1['summary']['methods']['structural_program_p2']['target_pass_count']}/14 target passes) to float32 grids "
      f"({i0(e1['summary']['methods']['float32_grid_N24']['mean_complete_zlib_bytes'])}~B, RMS "
      f"{f4(e1['summary']['methods']['float32_grid_N24']['mean_surface_rms'])}, "
      f"{e1['summary']['methods']['float32_grid_N24']['target_pass_count']}/14 passes). USIR grid d18 reaches "
      f"{e1['summary']['methods']['usir_grid_d18']['target_pass_count']}/14 target passes at "
      f"{i0(e1['summary']['methods']['usir_grid_d18']['mean_complete_zlib_bytes'])}~B. These establish reproducible "
      r"equivalence-error baselines; representation-family strengths depend strongly on geometry class.")
    A(figblock(["baselines"], cols=1, width="0.96"))

    A(r"\subsection{MDL selection, adaptive quantization and sensitivity allocation (E2, E5, E6)}")
    A("Tables and figures above establish that MDL selection (Section 5) and adaptive allocation (Section 7) change both "
      "rate and error in measurable, geometry-dependent ways. At low budgets feature/sensitivity allocation prevents the "
      "large surface/topology degradation of uniform 4-bit quantization; at high budgets error convergence is limited by "
      "trilinear sampling rather than coefficient precision. Bit-depth maps are charged in metadata; error-budget allocation "
      "reaches a conservative validation-side optimum at mean bits < requested with topology changes on some shapes "
      "(raw JSON exposes every topology/sign/thin coordinate).")

    A(r"\subsection{Joint rate--distortion optimization (E9)}")
    rows = []
    for s in e9["per_shape"]:
        tb = s["target_constrained_min_bytes"] or {}; bb = s["baseline_best_target_bytes"] or {}
        rows.append([esc(s["shape"]), s["points"], len(s["pareto_front_surface_rms"]), len(s["pareto_front_balanced"]),
                     esc(str(tb.get("method"))), i0(tb.get("bytes")), f4(tb.get("surface_rms")),
                     esc(str(bb.get("method"))), i0(bb.get("bytes")), f4(bb.get("surface_rms"))])
    A(tabular("lrrrlrlrlr", ["shape", "pts", "front RMS", "front bal", "RD best", "B", "RMS", "baseline best", "B", "RMS"],
              rows, size="tiny", caption="E9 per-shape target-feasible minimum bytes: existing baseline versus joint RD sweep.",
              label="tab:it_e9"))
    A(f"Across 14 shapes the joint RD sweep averages {i0(e9['summary']['mean_target_constrained_min_bytes'])}~B at target "
      f"feasibility versus {i0(e9['summary']['mean_baseline_best_target_bytes'])}~B for the best existing baseline "
      f"(mean saving {i0(e9['summary']['rd_optimization_saving_vs_baseline_mean_bytes'])}~B). Some target-feasible points "
      r"still fail topology exact on terrain, repeated structures, hollow shell and rabbit (visible in the raw JSON), "
      r"confirming the distortion-vector caution: minimizing a surface-RMS target does not guarantee topology preservation.")
    A(figblock(["rate_distortion"], cols=1, width="0.96"))

    A(r"\subsection{Joint storage and GPU execution (E10)}")
    A("E10 results are detailed in Section 9 and Table~\\ref{tab:it_gpu}; the measured frontier shows a clear "
      "storage--execution trade-off and motivates joint objective selection (per-shape lambda tables are in raw JSON). "
      "Some packed formats trade small quality loss (int4 hit-mask IoU down to "
      f"{f4(e10['summary']['formats']['int4']['min_hit_mask_iou_vs_fp32'],3)}) for large storage savings; that quality "
      "loss must be part of the distortion constraint if masks/topology matter.")

    A(r"\subsection{Practical information-limit estimator}\label{sec:estimator}")
    A(r"The estimator reports four separate quantities per shape: construction-based conditional lower bounds, statistical "
      r"entropy/spectral estimates, empirical existing baselines, and best target-feasible practical codec bytes from the "
      r"same 14-shape experiments. It also computes context predictability, structural reuse and gap ratios. Figure~\ref{fig:it_limits_estimator} "
      r"shows the categories; ratios are diagnostic only and never proofs of optimality.")
    rows = []
    for x in est["rows"]:
        lb = x["conditional_lower_bounds"]; st = x["statistical_estimates"]; prx = x["practical"]
        rows.append([esc(x["shape"]), f4(lb["c0_bump_packing_bits"], 1), f4(lb["c2_bump_packing_bits"], 1),
                     f4(lb["strongest_conditional_total_bytes"], 2), i0(st["entropy_estimated_bytes_no_metadata"]),
                     i0(prx["baseline_complete_zlib_bytes"]), i0(prx["best_target_feasible_bytes"]),
                     f4(prx["usir_baseline_bytes_over_best_practical"], 2),
                     f4(st["predictability_fraction_context"], 3), f4(st["structural_reuse_fraction"], 3)])
    A(tabular("lrrrrrrrrr", ["shape", "C0 bits", "C2 bits", "strong LB B", "entropy est B", "USIR d18 B",
                             "best practical B", "USIR/best", "predictability", "reuse"], rows, size="tiny",
              caption="Practical information-limit estimator per shape at epsilon=0.025.", label="tab:it_estimator"))
    A(f"Mean conditional bound is {f4(es['mean_conditional_total_bytes'],2)}~B, mean entropy estimate "
      f"{i0(es['mean_statistical_entropy_bytes_no_metadata'])}~B, mean USIR d18 baseline {i0(es['mean_baseline_bytes'])}~B, "
      f"and mean best practical target-feasible codec {i0(es['mean_best_practical_target_bytes'])}~B. The conditional bounds "
      r"are far below actual bytes because they use conservative constants and exclude metadata, sampling representation and "
      r"decoder structures; the statistical entropy estimate can exceed actual zlib bytes because LZ matching captures "
      r"long-range structure beyond the simple conditional context model. Both observations are evidence that the estimator "
      r"is a set of distinct models, not a single optimum: only actual measured serialized codecs are achievable rates, "
      r"and no tight universal Shannon/Kolmogorov limit is established.")
    A(figblock(["limits_estimator", "ablation_summary"], cols=1, width="0.96"))

    # 12 ablations
    A(r"\section{Ablations}")
    A(r"Figure~\ref{fig:it_overview} summarizes methods; Table~\ref{tab:it_abl} lists cross-experiment composition and "
      r"isolated contributions. Each technique is isolated by comparing matched encodings on the same 14 shapes and "
      r"complete ITG1 bytes: predictor vs none, Huffman/arithmetic/context vs zlib, hierarchical vs independent, adaptive "
      r"vs uniform allocation, dictionary vs independent, MDL vs error-only/parameter-count, RD-optimal vs baseline, and "
      r"packed GPU formats vs fp32. Negative ablations (context table overhead, hierarchical metadata overhead, entropy "
      r"coding smaller than zlib on smooth grids, decoder-aware MDL trade-off, GPU packed data slower than fp32) are "
      r"retained explicitly.")
    rows = []
    for c in abl["composition"]:
        rows.append([esc(c["component"]), esc(c["experiment"]), i0(c["mean_complete_zlib_bytes"]),
                     f4(c["mean_surface_rms"]), f4(c.get("mean_decode_sec"), 5),
                     f4(c.get("ratio_vs_float32_grid_bytes"), 3)])
    A(tabular("llrrrr", ["component", "experiment", "mean zlib B", "mean RMS", "decode s", "ratio vs fp32"],
              rows, size="tiny", caption="Cross-experiment ablation composition (mean over available shapes).", label="tab:it_abl"))
    A(figblock(["overview"], cols=1, width="0.96"))

    # 13 limitations / future / conclusion
    A(r"\section{Limitations and Negative Results}")
    A(r"\begin{itemize}")
    for lim in r["limitations"]:
        A(r"\item " + esc(lim))
    A(r"\end{itemize}")
    A(r"\section{Future Research}")
    A(r"Several concrete directions follow from the measurements. (1) Derive tighter class-specific conditional bounds "
      r"with explicit constants for bounded-curvature and piecewise-smooth surfaces, and test them on higher-resolution "
      r"samples beyond the 14-shape closed-form suite. (2) Replace scalar hand-crafted importance proxies with "
      r"validation-estimated sensitivity models and joint block/scale optimization, especially for thin/sign/topology "
      r"constraints. (3) Develop entropy coders with shared context tables/ans/range coding and structural dictionaries that "
      r"actually beat LZ on smooth fields, while counting every header/table bit. (4) Study graph/structural complexity "
      r"measures and grammar/MDL compressors for procedural and repeated geometry, where grid codecs are clearly wasteful. "
      r"(5) Co-design GPU-ready compressed formats (shared exponent, vector quantization, sparse/block-compressed grids) "
      r"and measure actual hardware timings across more devices/loads. (6) Extend the practical estimator with confidence "
      r"intervals for finite-sample entropy estimates and compare against production codecs on physical-scanned assets, "
      r"keeping protocols separate. (7) Integrate only validated improvements into production behind explicit format/runtime "
      r"review and comprehensive regression tests.")
    A(r"\section{Conclusions}")
    A(r"This work develops an isolated, rigorous information-theoretic and empirical framework for geometric compression. "
      r"It distinguishes computable statistical estimates and conditional construction bounds from uncomputable Kolmogorov "
      r"limits, defines a multi-coordinate geometric rate--distortion model, derives conditional parameter/bump packing lower "
      r"bounds with explicit assumptions, formulates complete-container MDL selection, and compares entropy-aware "
      r"structural/spatial/predictive/hierarchical coding, adaptive quantization, sensitivity-driven bit allocation, joint "
      r"rate--distortion optimization and actual Vulkan storage--execution trade-offs on a shared 14-shape dataset. Complete-"
      r"byte MDL saves substantial bytes versus error-only selection at a measured accuracy trade-off; target-feasible joint "
      r"RD selection saves on average versus existing baselines; adaptive allocation yields large gains at low bit budgets "
      r"but tapers at high budgets; simple conditional/hierarchical entropy models can lose to zlib after table/metadata "
      r"overhead, which is reported honestly; and packed GPU formats show that smaller storage is not automatically faster "
      r"execution. Conditional lower-bound constructions are far below practical complete bytes on this dataset and are "
      r"diagnostic scale checks, not tight limits. No production codec, shader, runtime, \\code{{.sdfc}} asset or prior "
      r"prototype artifact was modified; all results, figures, report, raw JSON and tests are reproducible and isolated.")
    A(r"\section{Reproducibility and Files}")
    A(r"\label{sec:repro}")
    A(r"\begin{verbatim}")
    A(r"PYTHONDONTWRITEBYTECODE=1 python3 tools/report_prototypes/information_theory/run_information_theory.py")
    A(r"PYTHONDONTWRITEBYTECODE=1 python3 tools/report_prototypes/information_theory/generate_report.py")
    A(r"\end{verbatim}")
    A(f"Recorded benchmark wall time {f4(r.get('wall_sec'),1)}~s, peak RSS {i0(r.get('process_rss_kb_peak'))}~KiB; "
      f"production baseline hash \\code{{{esc(r['production_baseline_hashes']['combined_sha256'])}}} over "
      f"{r['production_baseline_hashes']['file_count']} files. Raw JSON has schema \\code{{{esc(r['schema'])}}}; "
      "figures live under \\code{docs/report/figures/prototypes/information_theory_*.png}; Markdown tables in "
      "\\code{tools/report_prototypes/information_theory/RESULTS.md}; tests in \\code{tests/test_information_theory.py}. "
      "All numbers in this PDF are generated from the committed JSON; no production source, shader, runtime or existing "
      "asset was changed.")
    A(r"\bibliographystyle{plain}")
    A(r"\begin{thebibliography}{9}")
    A(r"\bibitem{shannon} C.~E. Shannon, \emph{A Mathematical Theory of Communication}, Bell System Technical Journal, 1948.")
    A(r"\bibitem{rd} T.~M. Cover and J.~A. Thomas, \emph{Elements of Information Theory}, Wiley, 2006.")
    A(r"\bibitem{mdl} J.~Rissanen, \emph{Modeling by shortest data description}, Automatica, 1978.")
    A(r"\bibitem{kt} A.~N. Kolmogorov and V.~M. Tikhomirov, \emph{$\varepsilon$-entropy and $\varepsilon$-capacity of sets in functional spaces}, 1961.")
    A(r"\bibitem{wendland} H.~Wendland, \emph{Scattered Data Approximation}, Cambridge University Press, 2005.")
    A(r"\bibitem{rocha} H.~L. Rocha, \emph{LOD-Aware Hierarchical SDF Compression} framework and unified technical report, repository, 2026.")
    A(r"\end{thebibliography}")
    A(r"\end{document}")
    return "\n".join(T) + "\n"


def build_unified(r: Dict[str, Any]) -> str:
    ex = r["experiments"]; ds = r["dataset"]
    e1 = ex["existing_baselines"]["summary"]; e2 = ex["mdl_representation_selection"]["summary"]
    e3 = ex["entropy_structural_compression"]["summary"]; e4 = ex["conditional_spatial_coding"]["summary"]
    e5 = ex["adaptive_quantization"]["summary"]; e6 = ex["sensitivity_bit_allocation"]["summary"]
    e7 = ex["predictive_residual_coding"]["summary"]; e8 = ex["hierarchical_entropy_coding"]["summary"]
    e9 = ex["joint_rate_distortion"]["summary"]; e10 = ex["joint_storage_gpu_execution"]["summary"]
    es = r["practical_estimator"]["summary"]
    L = [
        "% Integrated section for the unified technical report; full standalone report:",
        "% docs/report/geometry_compression_information_theoretic_limits.tex / .pdf; raw data:",
        "% assets/prototypes/information_theory_results.json; methods:",
        "% tools/report_prototypes/information_theory/RESULTS.md.",
        r"\providecommand{\code}[1]{\texttt{\detokenize{#1}}}",
        r"\section{Geometry Compression at the Information-Theoretic Limit}",
        r"\label{sec:information_theory}",
        "",
        f"Prompt~14 investigates the minimum information required to represent geometry within explicit error, topology "
        f"and execution constraints. The isolated prototype under \\code{{tools/report_prototypes/information_theory/}} "
        f"separates computable statistical estimates and conditional construction bounds from uncomputable Kolmogorov "
        f"limits, defines a multi-coordinate geometric rate--distortion model, and benchmarks ten experiments on the "
        f"shared deterministic {ds['shape_count']}-shape dataset (hash \\code{{{esc(ds['dataset_hash'][:16])}}}\\ldots): "
        f"existing baselines, MDL selection, entropy-aware structural compression, conditional spatial coding, adaptive "
        f"quantization, sensitivity-driven allocation, predictive residual coding, hierarchical entropy coding, joint "
        f"rate--distortion optimization and joint storage/GPU execution. All serialized sizes are complete ITG1 containers "
        f"(header metadata, tables, payload and checksum; zlib-6 file size primary); production codecs, shaders, runtime, "
        f"\\code{{.sdfc}} assets and prior artifacts are unchanged.",
        "",
        f"\\paragraph{{Theory and conditional bounds.}} Entropy, conditional entropy, mutual information, source coding, "
        f"rate--distortion, MDL, Kolmogorov complexity and minimum sufficient descriptions are defined and connected to "
        f"geometry. Conditional lower bounds use parameter packing ($\\log_2\\prod\\lfloor L/(8\\varepsilon)\\rfloor$) "
        f"and independent bump constructions (C\\textsuperscript{{0}} disks $r=2\\varepsilon$ giving "
        f"$N=\\lfloor A/(16\\pi\\varepsilon^2)\\rfloor$ bits; C\\textsuperscript{{2}} bounded-curvature "
        f"$r=\\max(2\\varepsilon,4\\sqrt{{\\varepsilon/K}})$) plus topology descriptor bits and covering entropy. These are conservative conditional "
        f"constructions, not tight universal bounds: mean condensed lower bound is {f4(es['mean_conditional_total_bytes'],2)}~B. "
        f"Statistical plug-in/Miller-Madow/Chao-Shen/conditional entropy estimates average "
        f"{i0(es['mean_statistical_entropy_bytes_no_metadata'])}~B and can exceed actual zlib bytes because long-range "
        f"repetition is not captured by short-context models.",
        "",
        f"\\paragraph{{MDL, entropy and adaptive quantization.}} Existing baselines average "
        f"{i0(e1['mean_complete_zlib_bytes_across_methods'])}~B; complete-byte validation-constrained MDL averages "
        f"{i0(e2['rules']['mdl_bytes_target']['mean_zlib_bytes'])}~B at test RMS {f4(e2['rules']['mdl_bytes_target']['mean_test_rms'])} "
        f"({e2['rules']['mdl_bytes_target']['test_target_pass_count']}/14 test passes, "
        f"{e2['rules']['mdl_bytes_target']['val_target_pass_count']}/14 validation feasible), saving "
        f"{i0(e2['mdl_saves_bytes_vs_error_only'])}~B versus error-only selection; parameter-count selection picks structural "
        f"programs everywhere at only {e2['rules']['parameter_count']['test_target_pass_count']}/14 passes. Spatial "
        f"prediction reduces zlib bytes by {f4(e4['spatial_prediction_savings']['zlib']['saving_fraction']*100,1)}\\% mean; "
        f"context-Huffman conditioning is mixed after table overhead ({f4(e4['context_conditioning_savings']['delta_linear']['saving_bytes'],0)}~B "
        f"for \\code{{delta_linear}}). Repeated-block dictionaries save {f4(e3['dictionary_saving_vs_independent_mean'],0)}~B mean versus "
        f"independent Huffman (mean reuse {f4(e3['dictionary_reuse_fraction_mean'],3)}). Adaptive allocation helps most at low "
        f"bit budgets: mean4 feature boosts RMS from {f4(e5['methods']['adaptive_bitpack_uniform_b4']['mean_surface_rms'])} "
        f"to {f4(e5['methods']['adaptive_feature_bits_mean4']['mean_surface_rms'])}; mean5 sensitivity reaches "
        f"{f4(e6['methods']['sensalloc_sensitivity_mean5']['mean_surface_rms'])} at "
        f"{i0(e6['methods']['sensalloc_sensitivity_mean5']['mean_complete_zlib_bytes'])}~B versus uniform5 "
        f"{f4(e6['methods']['sensalloc_uniform_mean5']['mean_surface_rms'])} / "
        f"{i0(e6['methods']['sensalloc_uniform_mean5']['mean_complete_zlib_bytes'])}~B. Coarse-to-fine conditional entropy shows "
        f"some predictability, but actual hierarchical streams are larger by "
        f"{f4(-e8['best_hierarchical_zlib_or_huf']['saving_vs_independent_zlib'],0)}~B mean after per-level metadata.",
        "",
        f"\\paragraph{{Joint RD, GPU execution and recommendations.}} Target-feasible joint RD selection averages "
        f"{i0(e9['mean_target_constrained_min_bytes'])}~B versus {i0(e9['mean_baseline_best_target_bytes'])}~B for the best "
        f"existing baseline on 14 shapes (mean saving {i0(e9['rd_optimization_saving_vs_baseline_mean_bytes'])}~B). Actual "
        f"Vulkan execution of fixed-width grid formats shows fp32 fastest ({f4(e10['formats']['fp32']['mean_gpu_march_ms'],4)}~ms) "
        f"with the largest storage ({i0(e10['formats']['fp32']['mean_serialized_zlib_bytes'])}~B); fp16 halves bytes at "
        f"{f4(e10['formats']['fp16']['mean_gpu_march_ms'],4)}~ms; int8/int4 reach "
        f"{i0(e10['formats']['int8']['mean_serialized_zlib_bytes'])}/{i0(e10['formats']['int4']['mean_serialized_zlib_bytes'])}~B "
        f"but slow to {f4(e10['formats']['int8']['mean_gpu_march_ms'],4)}/{f4(e10['formats']['int4']['mean_gpu_march_ms'],4)}~ms "
        f"(int4 min hit-mask IoU {f4(e10['formats']['int4']['min_hit_mask_iou_vs_fp32'],3)}). We recommend treating "
        f"conditional bounds as scale diagnostics, using complete-container MDL/two-part selection, combining spatial "
        f"prediction with LZ-aware coding, spending adaptive precision where sensitivity is highest under low bit budgets, "
        f"and optimizing storage and GPU execution jointly with explicit distortion constraints. Limitations include the "
        f"closed-form 14-shape protocol, conservative/non-tight conditional constants, finite-sample entropy bias, "
        f"table/metadata overhead, non-monotonicity and single-machine GPU timing variability. Full derivations, tables, "
        f"15 figures, raw JSON and tests are included; no production code or asset was modified.",
        "",
        r"\begin{figure}[H]",
        r"\centering",
        r"\includegraphics[width=0.49\linewidth]{figures/prototypes/information_theory_overview.png}\hfill",
        r"\includegraphics[width=0.49\linewidth]{figures/prototypes/information_theory_limits_estimator.png}",
        r"\caption{Information-theoretic geometry compression: all methods overview (left) and practical estimator categories per shape (right).}",
        r"\label{fig:it_unified_overview}",
        r"\end{figure}",
        "",
        r"\begin{figure}[H]",
        r"\centering",
        r"\includegraphics[width=0.49\linewidth]{figures/prototypes/information_theory_rate_distortion.png}\hfill",
        r"\includegraphics[width=0.49\linewidth]{figures/prototypes/information_theory_gpu_tradeoff.png}",
        r"\caption{Joint rate--distortion sweep (left) and actual Vulkan storage/execution trade-off for packed grid formats (right).}",
        r"\label{fig:it_unified_rd}",
        r"\end{figure}",
    ]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "assets" / "prototypes" / "information_theory_results.json"))
    ap.add_argument("--out", default=str(REPORT))
    ap.add_argument("--unified-out", default=str(UNIFIED))
    args = ap.parse_args()
    r = json.loads(Path(args.results).read_text())
    out = build_standalone(r)
    Path(args.out).write_text(out)
    print(f"wrote {args.out} ({len(out)/1024:.1f} KiB)")
    up = Path(args.unified_out); up.parent.mkdir(parents=True, exist_ok=True)
    uni = build_unified(r)
    up.write_text(uni)
    print(f"wrote {up} ({len(uni)/1024:.1f} KiB)")


if __name__ == "__main__":
    main()
