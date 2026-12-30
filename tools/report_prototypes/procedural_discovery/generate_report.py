#!/usr/bin/env python3
"""Generate Prompt 15 standalone LaTeX report, unified section and RESULTS.md
from the measured results JSON (and update descriptive metadata/figures)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "assets" / "prototypes" / "procedural_discovery_results.json"
STANDALONE_TEX = ROOT / "docs" / "report" / "universal_procedural_geometry_discovery.tex"
UNIFIED_TEX = ROOT / "docs" / "report" / "unified" / "procedural_discovery.tex"
RESULTS_MD = HERE / "RESULTS.md"

FIGURES = [
    ("procedural_discovery_overview.png", "Method overview: complete zlib bytes, test surface RMS and test target feasibility on the shared 25-shape protocol."),
    ("procedural_discovery_dataset.png", "Shared 25-shape benchmark dataset: category counts and train/validation/test surface split sizes."),
    ("procedural_discovery_primitive_discovery.png", "Automatic primitive/rule discovery: per-shape test error against the target budget, program bytes and selected primitive counts."),
    ("procedural_discovery_symbolic_frontier.png", "Symbolic regression candidates: validation surface RMS versus asset bytes by family, and selected symbolic programs per shape."),
    ("procedural_discovery_symmetry_repetition.png", "Symmetry/repetition discovery: accepted folding byte savings and ground-truth detection/folding counts."),
    ("procedural_discovery_decomposition.png", "Recursive kd-tree decomposition: validation RMS versus geometric-grammar leaf count and per-shape test RMS."),
    ("procedural_discovery_hybrid_residual.png", "Hybrid procedural+residual codes: local polynomial patch sweeps and local-versus-grid residual byte comparison."),
    ("procedural_discovery_optimization.png", "DAG/e-graph optimization: redundant equivalent programs before/after linear and bounded e-graph optimization."),
    ("procedural_discovery_library.png", "Cross-object procedural library: shared skeleton library savings, held-out transfer and primitive-template quantization trade-off."),
    ("procedural_discovery_neural_guidance.png", "Offline neural guidance: synthetic training curve and guided-versus-unguided discovery test RMS."),
    ("procedural_discovery_gpu_execution.png", "Vulkan/SPIR-V execution: compiled shader bytes, GPU timings and CPU/GPU ray-march hit-mask agreement."),
    ("procedural_discovery_selection_frontier.png", "Automatic representation selection: candidate byte/error scatter and selected-versus-best-existing codec bytes per shape."),
    ("procedural_discovery_ablations.png", "Ablations and component contributions: mean bytes, test RMS and target passes."),
    ("procedural_discovery_confidence_failures.png", "Confidence calibration and bootstrap test surface-RMS uncertainty intervals."),
    ("procedural_discovery_organic_mechanical.png", "Organic and mechanical group evaluation across procedural methods and automatic selection."),
]


def _g(obj: Any, path: str, default=None):
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return default
    return cur


def _num(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def fnum(x: Any, nd: int = 4) -> str:
    v = _num(x)
    return f"{v:.{nd}f}"


def fbytes(x: Any, nd: int = 0) -> str:
    v = _num(x)
    return f"{v:,.{nd}f}"


def pct(x: Any, nd: int = 1) -> str:
    return f"{100.0 * _num(x):.{nd}f}\\%"


def tex(s: Any) -> str:
    s = str(s)
    repl = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
            "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(repl.get(c, c) for c in s)


def envoid(s: Any) -> str:
    return r"\\texttt{\\detokenize{" + str(s) + "}}"


def wrap_standalone(res: Dict[str, Any]) -> str:
    e = res["experiments"]
    s = res["summary"]
    E1 = e["E1_grammar_semantics"]; E2 = e["E2_dataset_protocol"]
    E3 = e["E3_primitive_rule_discovery"]; E4 = e["E4_symmetry_repetition"]
    E5 = e["E5_symbolic_regression"]; E6 = e["E6_recursive_decomposition"]
    E7 = e["E7_hybrid_residual"]; E8 = e["E8_optimization_egraph"]
    E9 = e["E9_cross_object_library"]; E10 = e["E10_neural_guidance"]
    E11 = e["E11_vulkan_gpu"]; E12 = e["E12_representation_selection"]
    E13 = e["E13_ablations_multiseed"]; E14 = e["E14_confidence_failures"]
    E15 = e["E15_organic_mechanical"]
    e3a = E3["aggregates"]; e4a = E4["aggregates"]; e5a = E5["aggregates"]
    e6a = E6["aggregates"]; e7a = E7["aggregates"]; e8a = E8["aggregates"]
    e9full = E9["full_library"]; e9h = E9["heldout_split"]
    e10a = E10["aggregates"]; e11a = E11["aggregates"]; e12a = E12["aggregates"]
    e14cal = E14["calibration"]; e13ms = E13["multi_seed"]

    lines: List[str] = []
    A = lines.append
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

\title{\textbf{Universal Procedural Geometry Discovery and Synthesis}\\
\large Typed Executable Programs, Rule/Symbolic/Recursive Discovery, Symmetry and Repetition Folding, Hybrid Residuals, E-Graph Optimization, Cross-Object Libraries, Offline Neural Guidance, Vulkan Execution and Automatic Representation Selection\\
\small Isolated Prompt 15 research prototype on a unified 25-shape benchmark; production codecs, shaders, runtime and existing artifacts unchanged}
\author{Henrique Lopes Rocha\\
\href{https://hdlopesrocha.github.io/}{https://hdlopesrocha.github.io/}}
\date{December 2026}
\hypersetup{pdfauthor={Henrique Lopes Rocha},pdftitle={Universal Procedural Geometry Discovery and Synthesis}}

\begin{document}
\sloppy
\maketitle
""")
    # 1 Abstract
    A(r"\section{Abstract}")
    A(f"""This report investigates whether compact executable mathematical programs can be discovered automatically for 3D geometry, and when such procedural programs should replace existing geometry codecs under an explicit error budget. An isolated prototype under \\code{{tools/report_prototypes/procedural_discovery/}} implements a typed, hash-consed procedural DAG with analytic and 2D primitives, CSG composition, exact/approximate transforms, finite repetition, symmetry folding, mathematical fields (sparse polynomial, rational, Fourier, compact RBF, spline and piecewise maps), local residual nodes, recursive/structural nodes, deterministic binary/asset serialization with CRC/SHA validation and explicit distance/semantic guarantees. On a shared deterministic 25-shape benchmark (hash \\code{{{tex(res['dataset'].get('dataset_hash','')[:24])}}}\\ldots, covering analytic, mechanical, repeated, symmetric, architectural, terrain, organic and adversarial geometry), primitive/rule discovery reaches mean test surface RMS {fnum(e3a.get('mean_test_surface_rms'))} with {e3a.get('test_target_passed')}/{e3a.get('shape_count')} test target passes; symmetry/repetition folding reduces bytes on {e4a.get('symmetry_folding_accepted')} and {e4a.get('repetition_folding_accepted')} shapes respectively; symbolic regression, recursive decomposition and hybrid residuals provide complementary candidates. Bounded e-graph optimization removes {e8a.get('egraph_raw_saved_total')} raw bytes across intentionally redundant equivalent programs with verified equivalence. A cross-object skeleton library reduces complete zlib bytes from {fbytes(e9full.get('independent_zlib_bytes'))} to {fbytes(e9full.get('library_zlib_bytes'))} (cross-object shared-skeleton reuse {pct(e9full.get('reuse_fraction'))}, {e9full.get('shapes_stored_in_library_table')}/{e9full.get('shapes')} objects stored via library skeletons, verified {e9full.get('verified_reconstruction')}). Offline neural guidance uses a {E10['model'].get('parameter_count')}-parameter synthetic MLP (top-1 {pct(E10['model'].get('synthetic_test_top1_accuracy'))}, top-3 {pct(E10['model'].get('synthetic_test_top3_accuracy'))}) only during discovery with zero neural parameters in serialized programs. Actual Vulkan/SPIR-V execution compiles {e11a.get('eval_compiled_ok')}/{e11a.get('shape_count')} evaluation shaders and {e11a.get('march_compiled_ok')}/{e11a.get('shape_count')} ray-march shaders with maximum CPU/GPU field difference {fnum(e11a.get('max_cpu_gpu_eval_abs_diff'), 8)} and mean hit-mask IoU {fnum(e11a.get('mean_hit_mask_iou'), 4)}. Validation-based automatic selection chooses procedural representations on {e12a.get('validation_feasible_min_bytes', {}).get('procedural_selected')}/{e12a.get('validation_feasible_min_bytes', {}).get('count')} shapes, averaging {fbytes(e12a.get('validation_feasible_min_bytes', {}).get('mean_bytes_zlib'))}~B versus {fbytes(e12a.get('best_existing_mean_zlib_bytes'))}~B for the best existing codec while reporting all failure cases. No production codec, shader, runtime, \\code{{.sdfc}} asset or earlier prototype artifact is modified.""")
    A(r"\tableofcontents\newpage")

    # 2 Introduction
    A(r"\section{Introduction, Repository Audit and Scope}")
    A(r"""The repository already contains twenty-five production SDF codecs and twenty-five isolated research prototypes covering structural grammars, multi-resolution/evolutionary/neural program synthesis, universal representation compilation, runtime scheduling, autonomous research, geometric representation discovery and information-theoretic coding. Those systems established pieces of the problem: typed SDF ASTs, primitive/symmetry/repetition discovery, evolutionary search, offline neural guidance, CMake/GLSL backends and shared geometric metrics. Prompt~15 asks for a universal procedural geometry discovery and synthesis system that integrates these pieces, broadens the executable language to mathematical/structural constructs, discovers rules automatically, optimizes shared programs and selects procedural versus existing representations under an explicit error budget. Existing code and infrastructure were inspected read-only; the new implementation is isolated under \code{tools/report_prototypes/procedural_discovery/}.
\paragraph{Separate production context.} The production \code{sdfc compare rabbit.obj} benchmark is a different experiment and is never merged into this 25-shape protocol. All claimed comparisons use the same shapes, splits, test points, metrics, target (surface RMS $\le$ 0.025, max $\le$ 0.09) and complete container byte accounting. Production codecs, shaders, runtime and \code{.sdfc} assets remain unchanged.
\paragraph{Research questions.} (RQ1) What typed procedural language can express analytic, CSG, repeated, symmetric, organic and adversarial geometry with explicit semantics? (RQ2) How accurately and compactly can automatic rule/primitive, symbolic, recursive, symmetry/repetition and hybrid discovery reconstruct geometry within a test error budget? (RQ3) What byte savings do DAG sharing, symmetry/repetition folding, e-graph rewriting, cross-object libraries and local residuals provide? (RQ4) Can offline neural guidance reduce search without any runtime neural inference? (RQ5) Do discovered programs compile and execute correctly on Vulkan/SPIR-V? (RQ6) When does validation-based selection choose procedural programs over existing codecs, and where do they fail?""")

    # 3 Grammar
    A(r"\section{Typed Procedural Program Representation and Semantics}")
    A(f"""The representation is a topological, hash-consed DAG of typed nodes (\\code{{pd_grammar.py}}). It defines {E1['ops_count']} registered operator/kind pairs across {len(E1['kind_counts'])} node kinds ({tex(', '.join(f'{k}: {v}' for k,v in E1['kind_counts'].items()))}) and five semantic classes ({tex(', '.join(f'{k}: {v}' for k,v in E1['semantic_class_counts'].items()))}). Primitives include sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus and plane, 2D profiles (circle, box, rounded box), and a gyroid implicit field. Composition includes hard/smooth union/intersection/subtraction, addition, offset, shell, extrude, revolution and sweep. Transforms include translation, rotation, uniform/anisotropic scaling, reflection, shear, finite translation repetition, radial repetition, symmetry folding and procedural warp. Mathematical nodes implement sparse polynomials, rationals, Fourier sums, compact Wendtland-type RBFs, radial splines, piecewise scalar maps, elementary functions and scaling. Structural nodes implement shared definitions/instances, bounded recursive grids and compact-support local polynomial residuals.
\\paragraph{{Exact versus approximate semantics.}} Each operator declares whether it is an exact signed-distance field (e.g., sphere, capsule, isometric transforms), a conservative SDF (hard CSG union/intersection, offset, uniform scaling, finite repetition), an approximate SDF (ellipsoid magnitude, anisotropic scaling, smooth CSG, extrusion/revolution/sweep, warp), a generic implicit field (polynomial/Fourier/RBF/spline/gyroid) or a local residual. Sign convention (negative inside) and gradient availability are explicit; the system never treats a generic implicit zero set as an exact Euclidean distance. Deterministic binary program/asset serialization uses magic/version/length/CRC32 plus SHA-256 and rejects malformed streams. The validation suite builds {E1['suite_programs']} executable programs covering every registered (kind, op) ({E1['coverage']['covered_count']}/{E1['coverage']['catalog_count']}); all evaluate finitely and round-trip through program and asset formats with maximum difference $<10^{{-4}}$ (all valid: {E1['suite_all_valid']}), and {E1['malformed_rejected']}/{E1['malformed_cases']} malformed streams are rejected.""")
    A(r"""\begin{table}[H]\centering\small\caption{Grammar operator/kind and semantic-class coverage.}\label{tab:pd_grammar}
\begin{tabular}{@{}lrlr@{}}\toprule kind & ops & semantic class & ops\\\midrule""")
    for k, v in sorted(E1["kind_counts"].items()):
        A(f"{tex(k)} & {v} & & \\\\")
    for k, v in sorted(E1["semantic_class_counts"].items()):
        A(f" & & {tex(k)} & {v} \\\\")
    A(r"""\bottomrule\end{tabular}\end{table}""")

    # 4 Primitive discovery
    A(r"\section{Automatic Rule and Primitive Discovery}")
    A(f"""Primitive discovery combines multi-view surface clustering (connected components, deterministic spatial k-means and normal/curvature feature k-means), analytic PCA/normal fits for all nine SDF primitives, bounded coordinate refinement of the top local fits, and multi-start greedy CSG assembly with hard union/intersection/subtraction and smooth-union kernels. Candidate scoring uses training field/surface points only; validation selects among prefixes and prunes obsolete/proxy items. On the shared protocol (Figure~\\ref{{fig:pd_primitive}}), discovery selects a mean of {fnum(e3a.get('mean_primitives'),2)} primitives, mean complete zlib bytes {fbytes(e3a.get('mean_asset_zlib_bytes'))}, mean validation surface RMS {fnum(e3a.get('mean_val_surface_rms'))} and mean test surface RMS {fnum(e3a.get('mean_test_surface_rms'))}. It meets the test target on {e3a.get('test_target_passed')}/{e3a.get('shape_count')} shapes ({pct(e3a.get('test_target_passed',0)/max(e3a.get('shape_count',1),1))}) and matches topology exactly on {e3a.get('topology_exact_test')}/{e3a.get('shape_count')}; total discovery time is {fnum(e3a.get('total_discovery_time_sec'),1)}~s.""")
    A(r"""\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/procedural_discovery_primitive_discovery.png}\caption{Primitive/rule discovery test error, target budget, program bytes and primitive counts.}\label{fig:pd_primitive}\end{figure}""")
    A(r"""\begin{table}[H]\centering\tiny\caption{Per-shape primitive/rule discovery test results.}\label{tab:pd_primitive}
\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lrrrrrl@{}}\toprule shape & prims & test RMS & test max & zlib B & pass & topology\\\midrule""")
    for row in E3["rows"]:
        A(f"{tex(row['shape'])} & {row['primitives']} & {fnum(row['test'].get('surface_rms'))} & {fnum(row['test'].get('surface_max'))} & {fbytes(row['asset'].get('asset_zlib_bytes'))} & {tex(row['test'].get('target_passed'))} & {tex(row['test'].get('topology_exact'))} \\\\")
    A(r"""\bottomrule\end{tabular}\end{adjustbox}\end{table}""")

    # 5 Symbolic
    A(r"\section{Symbolic Regression and Mathematical Field Discovery}")
    A(f"""Symbolic discovery fits sparse polynomial fields (degrees 2--4, orthogonal matching pursuit with ridge least squares), Fourier series with bounded integer frequencies, compact RBF fields with farthest-point centers and radial splines. Candidates are swept over term counts and selected on validation; all are valid typed programs serialized through the same PDA1 container. Across the dataset the selected symbolic programs use families {tex(', '.join(f'{k}: {v}' for k,v in e5a.get('selected_family_counts',{}).items()))}, with mean complete zlib bytes {fbytes(e5a.get('mean_asset_zlib_bytes'))}, mean validation surface RMS {fnum(e5a.get('mean_val_surface_rms'))}, mean test surface RMS {fnum(e5a.get('mean_test_surface_rms'))} and {e5a.get('test_target_passed')}/{e5a.get('shape_count')} test target passes. Symbolic fields are most competitive on analytic/radial/smooth shapes and weaker on multi-part mechanical/architectural objects where discrete primitives and CSG are a better inductive bias; {e5a.get('candidate_count')} candidates were actually evaluated and serialized (Figure~\\ref{{fig:pd_symbolic}}).""")
    A(r"""\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/procedural_discovery_symbolic_frontier.png}\caption{Symbolic regression rate--error candidates and per-shape selected programs.}\label{fig:pd_symbolic}\end{figure}""")

    # 6 Symmetry repetition
    A(r"\section{Symmetry, Repetition and Transform Discovery}")
    A(f"""Reflection planes and rotational axes are detected on the discovery cloud (separate fitting + training points; validation/test held out) with read-only structural detectors adapted to reference fields. Program folding replaces a verified half-space union by a \\code{{symmetry_fold}} node, and groups of repeated primitives by \\code{{repeat_translate}} or \\code{{repeat_radial}}; every fold is verified numerically before acceptance. Across the dataset {e4a.get('shapes_with_detected_reflection')} shapes have a detected reflection and {e4a.get('shapes_with_detected_rotation')} a detected rotation; symmetry folding is attempted on {e4a.get('symmetry_folding_attempted')} and accepted on {e4a.get('symmetry_folding_accepted')} shapes (saving {e4a.get('symmetry_asset_bytes_saved_accepted')} raw bytes on accepted folds). Repetition detection finds {e4a.get('repetition_detections')} patterns ({e4a.get('repetition_detections_accepted')} verified); repetition folding is accepted on {e4a.get('repetition_folding_accepted')} shapes, saving {e4a.get('repetition_asset_bytes_saved_accepted')} raw bytes. Against ground truth, symmetry matches {e4a.get('symmetry_ground_truth_matched')}/{e4a.get('symmetry_ground_truth_checked')} checked shapes and repetition matches {e4a.get('repetition_ground_truth_matched')}/{e4a.get('repetition_ground_truth_checked')} (type {e4a.get('repetition_type_matched')}, count {e4a.get('repetition_count_matched')}); recursive-tree and semantic-bilateral expectations are reported as misses rather than counted as successes. Final procedural representations by variant: {tex(', '.join(f'{k}: {v}' for k,v in e4a.get('final_variant_counts',{}).items()))} (Figure~\\ref{{fig:pd_symrep}}).""")
    A(r"""\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/procedural_discovery_symmetry_repetition.png}\caption{Symmetry/repetition folding byte savings and ground-truth detection counts.}\label{fig:pd_symrep}\end{figure}""")
    A(r"""\begin{table}[H]\centering\tiny\caption{Symmetry and repetition folding per shape (selected variant and savings).}\label{tab:pd_symrep}
\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lrrrrrrl@{}}\toprule shape & refl. & rot. & sym fold & rep fold & rep count & saved B & final variant\\\midrule""")
    for r in E4["rows"]:
        sf = r["symmetry_folding"]; rf = r["repetition_folding"]
        refl = r["symmetry_summary"].get("reflection_count", 0); rot = r["symmetry_summary"].get("rotation_count", 0)
        dets = rf.get("detections", [])
        rcount = dets[0].get("count") if dets else ""
        saved = (sf.get("asset_bytes_saved", 0) if sf.get("accepted") else 0) + (rf.get("asset_bytes_saved", 0) if rf.get("accepted") else 0)
        A(f"{tex(r['shape'])} & {refl} & {rot} & {tex(bool(sf.get('accepted')))} & {tex(bool(rf.get('accepted')))} & {rcount} & {saved} & {tex(r['final_variant_selected'])} \\\\")
    A(r"""\bottomrule\end{tabular}\end{adjustbox}\end{table}""")

    # 7 Recursive
    A(r"\section{Recursive Decomposition and Geometric Grammars}")
    A(f"""Recursive decomposition solves a bounded kd-tree split of discovery surface points, fits an analytic primitive to each leaf with local refinement and combines leaves by union, producing a compact geometric-grammar derivation with depth 0--3. Depth and leaf count are selected on validation with a byte/model penalty. The selected grammars average {fnum(e6a.get('mean_asset_zlib_bytes'))} complete zlib bytes and {fnum(e6a.get('mean_test_surface_rms'))} test surface RMS, passing {e6a.get('test_target_passed')}/{e6a.get('shape_count')} test targets; depth choices are {tex(', '.join(f'{k}: {v}' for k,v in e6a.get('depth_counts',{}).items()))}. Decomposition improves local error on multi-part shapes but hard union of spatial leaves can introduce seams/proxy primitives, so it is retained as a candidate rather than blindly replacing rule discovery (Figure~\\ref{{fig:pd_decomp}}).""")
    A(r"""\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/procedural_discovery_decomposition.png}\caption{Recursive kd-tree decomposition error/grammar-size curves and test results.}\label{fig:pd_decomp}\end{figure}""")

    # 8 Hybrid residual
    A(r"\section{Hybrid Procedural + Residual Codes}")
    A(f"""Hybrid coding augments a discovered procedural program with compact-support local polynomial residual nodes fitted by ridge least squares on training residuals, or with a quantized residual grid wrapped as a complete container. Patch counts 0/1/2/4/8 are swept and selected on validation with complete-byte cost; grid residuals at $8^3$ and $12^3$ with 6-bit blocks are compared under the same test protocol. The selected local-residual programs average {fbytes(e7a.get('selected_local_mean_zlib_bytes'))} complete zlib bytes and test RMS {fnum(e7a.get('selected_local_mean_test_rms'))} with {e7a.get('local_test_passed')}/{e7a.get('shape_count')} target passes (selected patch counts {tex(', '.join(f'{k}: {v}' for k,v in e7a.get('selected_patch_counts',{}).items()))}); the base procedural programs average {fbytes(e7a.get('base_mean_zlib_bytes'))} bytes and test RMS {fnum(e7a.get('base_mean_test_rms'))}. Grid residual codecs average {fbytes(e7a.get('grid_residual_mean_zlib_bytes'))} bytes and test RMS {fnum(e7a.get('grid_residual_mean_test_rms'))}. Local residual corrections help some smooth/composite shapes but can overfit on irregular geometry, and are accepted only when validation and serialized bytes justify them (Figure~\\ref{{fig:pd_hybrid}}).""")
    A(r"""\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/procedural_discovery_hybrid_residual.png}\caption{Local polynomial residual sweeps and local-versus-grid residual bytes.}\label{fig:pd_hybrid}\end{figure}""")

    # 9 Optimization
    A(r"\section{Program Optimization, DAG Sharing and E-Graphs}")
    A(f"""Programs are built with hash-consed DAG sharing and canonical commutative ordering. A deterministic linear pass performs constant folding, identity removal, transform-chain fusion, algebraic simplification and dead-code elimination; a bounded e-graph engine (union-find e-classes, canonical e-node index, bounded equality saturation with commutativity/associativity/idempotence/identity/fusion/constant/double-negation/smooth-zero rewrite rules and cost-based extraction) explores equivalent programs and verifies equivalence numerically. On an intentionally redundant equivalent program suite, linear optimization reduces mean raw bytes from {fbytes(e8a.get('redundant_raw_mean'))} to {fbytes(e8a.get('linear_raw_mean'))}, while adding the e-graph reduces to {fbytes(e8a.get('egraph_raw_mean'))}; total raw bytes saved by the e-graph pass is {e8a.get('egraph_raw_saved_total')} (zlib {e8a.get('egraph_zlib_saved_total')}) with all {e8a.get('shape_count')} programs verified equivalent: {e8a.get('all_equivalent')}. Direct optimization of already canonical delivered programs yields limited further savings ({e8a.get('direct_final_bytes_saved_total')} raw bytes), showing that hash-consing/canonical construction already performs most cleanup (Figure~\\ref{{fig:pd_opt}}).""")
    A(r"""\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/procedural_discovery_optimization.png}\caption{DAG/e-graph optimization on redundant equivalent programs.}\label{fig:pd_opt}\end{figure}""")

    # 10 Library
    A(r"\section{Cross-Object Procedural Library}")
    A(f"""A PDL1 skeleton library stores canonical typed program skeletons once and per-object parameter streams; decoding reconstructs executable programs and verifies field agreement. Across the full benchmark the independent PDA1 assets total {fbytes(e9full.get('independent_zlib_bytes'))} zlib bytes versus {fbytes(e9full.get('library_zlib_bytes'))} bytes for the shared library, saving {fbytes(e9full.get('zlib_bytes_saved'))} bytes ({pct(e9full.get('zlib_savings_fraction'))}) with {e9full.get('shapes_reusing_shared_skeleton')}/{e9full.get('shapes')} shapes sharing a skeleton with another object (cross-object reuse {pct(e9full.get('reuse_fraction'))}; {e9full.get('shapes_stored_in_library_table')}/{e9full.get('shapes')} shapes stored via library skeletons) and verified reconstruction {e9full.get('verified_reconstruction')} (maximum field difference {fnum(e9full.get('max_abs_diff'),8)}). On a held-out split of {len(e9h.get('heldout_shapes',[]))} shapes using a library built from {len(e9h.get('train_shapes',[]))} objects, {e9h.get('heldout_shapes_reusing_train_skeleton')} shapes reuse train skeletons (fraction {pct(e9h.get('heldout_reuse_fraction'))}); independent held-out zlib bytes are {fbytes(e9h.get('heldout_independent_bytes_zlib'))} versus {fbytes(e9h.get('heldout_library_container_zlib'))} including the shared skeleton table (incremental raw payload estimate {fbytes(e9h.get('heldout_incremental_raw_bytes_est_excluding_shared_table'))}~B), verified {e9h.get('heldout_verified_reconstruction')}. Primitive-template analysis additionally measures cross-object template reuse and the field error induced by quantizing templates to shared canonical dimensions (Figure~\\ref{{fig:pd_lib}}).""")
    A(r"""\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/procedural_discovery_library.png}\caption{Cross-object skeleton library savings, held-out transfer and template quantization error/reuse.}\label{fig:pd_lib}\end{figure}""")

    # 11 Neural
    A(r"\section{Offline Neural-Guided Discovery}")
    A(f"""A small NumPy MLP (one hidden layer, {E10['model'].get('parameter_count')} parameters, {fbytes(E10['model'].get('parameter_bytes_fp32'))}~B fp32 if stored offline) is trained on {E10['model'].get('train_size')} synthetic analytic primitive surface clouds and tested on {E10['model'].get('test_size')} held-out synthetic clouds (top-1 accuracy {pct(E10['model'].get('synthetic_test_top1_accuracy'))}, top-3 {pct(E10['model'].get('synthetic_test_top3_accuracy'))}; training {fnum(E10['model'].get('train_time_sec'),2)}~s). Guidance ranks candidate primitive families for each shape; guided discovery restricting to predicted top-4 families is compared with unguided search on all shapes. Guided mean time is {fnum(e10a.get('guided_mean_time_sec'),2)}~s versus {fnum(e10a.get('unguided_mean_time_sec'),2)}~s, mean test RMS {fnum(e10a.get('guided_mean_test_rms'))} versus {fnum(e10a.get('unguided_mean_test_rms'))}, with {e10a.get('guided_regressions_over_0.01_rms')} regression(s) over 0.01 RMS. In this measured run the top-4 restriction did not reduce mean discovery time and slightly worsened mean test accuracy; restrictions can miss composite primitives. We report neural guidance as an offline candidate-prioritization study, not an established speedup. No neural weights or neural operations are serialized into discovered programs: runtime neural parameters in program = {e10a.get('runtime_neural_parameters_in_program', 0)}. Figure~\\ref{{fig:pd_neural}} shows the training curve and guided-versus-unguided outcomes.""")
    A(r"""\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/procedural_discovery_neural_guidance.png}\caption{Offline neural guidance training and guided-versus-unguided discovery test RMS.}\label{fig:pd_neural}\end{figure}""")

    # 12 GPU
    A(r"\section{Vulkan/SPIR-V Compilation and GPU Execution}")
    A(f"""Discovered programs are emitted as GLSL node functions (fully unrolled typed DAG, including definitions/instances, repeats, symmetry folds, math nodes and local residuals), assembled into evaluation and sphere-tracing compute shaders, compiled with \\code{{glslc}}/\\code{{spirv-val}} and executed with the repository's existing Vulkan runner. All {e11a.get('shape_count')} selected procedural programs compile successfully (eval {e11a.get('eval_compiled_ok')}/{e11a.get('shape_count')}, march {e11a.get('march_compiled_ok')}/{e11a.get('shape_count')}). Mean eval shader compile time is {fnum(e11a.get('mean_eval_compile_ms'),1)}~ms and SPIR-V size {fbytes(e11a.get('mean_eval_spv_bytes'))}~B; mean eval kernel time is {fnum(e11a.get('mean_eval_gpu_ms'),4)}~ms and mean ray-march kernel time {fnum(e11a.get('mean_march_gpu_ms'),4)}~ms. CPU/GPU field agreement has maximum absolute difference {fnum(e11a.get('max_cpu_gpu_eval_abs_diff'),8)}; ray-march hit-mask IoU is {fnum(e11a.get('mean_hit_mask_iou'),4)} on average (minimum {fnum(e11a.get('min_hit_mask_iou'),4)}), depth MAE {fnum(e11a.get('mean_depth_mae'),6)}. RADV statistics are available for {e11a.get('radv_probe_available')}/{e11a.get('shape_count')} shapes (mean VGPRs {fnum(e11a.get('mean_radv_vgprs'),1)}, max VGPRs {e11a.get('max_radv_vgprs')}, max spilled VGPRs {e11a.get('max_radv_spilled_vgprs')}; Figure~\\ref{{fig:pd_gpu}}).""")
    A(r"""\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/procedural_discovery_gpu_execution.png}\caption{Vulkan/SPIR-V shader sizes, GPU timings and CPU/GPU hit-mask IoU.}\label{fig:pd_gpu}\end{figure}""")

    # 13 Selection
    A(r"\section{Automatic Representation Selection}")
    A(f"""On the identical test protocol, validation-based selection compares procedural candidates (base primitive, final folded, symbolic, recursive, local hybrid and grid hybrid) against seven existing codecs (float32 grid, 6/8-bit quantized Huffman grids, USIR grid, degree-4 polynomial implicit, compact RBF and structural program) using complete serialized bytes and validation error/topology constraints. Under target-feasible validation minimum bytes, procedural candidates are selected on {e12a.get('validation_feasible_min_bytes',{}).get('procedural_selected')}/{e12a.get('validation_feasible_min_bytes',{}).get('count')} shapes; mean complete zlib bytes are {fbytes(e12a.get('validation_feasible_min_bytes',{}).get('mean_bytes_zlib'))} versus {fbytes(e12a.get('best_existing_mean_zlib_bytes'))} for the best existing codec (saving {fbytes(e12a.get('procedural_savings_vs_best_existing_mean_bytes'))}~B mean). Test target passes are {e12a.get('validation_feasible_min_bytes',{}).get('test_passed')}/{e12a.get('validation_feasible_min_bytes',{}).get('count')} versus {e12a.get('best_existing_test_passed')}/{e12a.get('validation_feasible_min_bytes',{}).get('count')} for the best existing codec (the byte saving trades against some validation-to-test failures); validation MDL selection averages {fbytes(e12a.get('validation_mdl',{}).get('mean_bytes_zlib'))}~B with {e12a.get('validation_mdl',{}).get('test_passed')} test passes; oracle test-feasible selection averages {fbytes(e12a.get('oracle_test_min_bytes',{}).get('mean_bytes_zlib'))}~B (oracle available on {e12a.get('selection_oracle_available_shapes')} shapes; signed selected-minus-oracle {fbytes(e12a.get('selection_signed_diff_vs_oracle_mean_bytes'))}~B; regret when selected also passes test {fbytes(e12a.get('selection_regret_when_selected_tests_pass_mean_bytes'))}~B; {e12a.get('selection_val_feasible_test_failed_count')} validation-feasible selections fail test). Methods chosen: {tex(', '.join(f'{k}: {v}' for k,v in e12a.get('validation_feasible_min_bytes',{}).get('methods',{}).items()))}. Validation/test gaps and failures are listed in Section~\\ref{{sec:pd_failures}}; selection is never allowed to peek at test metrics (oracle is analysis only) (Figure~\\ref{{fig:pd_selection}}).""")
    A(r"""\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/procedural_discovery_selection_frontier.png}\caption{Representation candidates and selected-versus-best-existing bytes per shape.}\label{fig:pd_selection}\end{figure}""")
    A(r"""\begin{table}[H]\centering\tiny\caption{Validation-feasible minimum-byte selection per shape.}\label{tab:pd_selection}
\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lrrrrrl@{}}\toprule shape & selected method & zlib B & test RMS & test max & passes & proc.\\ \midrule""")
    for r in E12["rows"]:
        sel = r.get("selected_feasible_min_bytes")
        if not sel:
            continue
        A(f"{tex(r['shape'])} & {tex(sel['method'])} & {fbytes(sel['bytes_zlib'])} & {fnum(sel['test'].get('surface_rms'))} & {fnum(sel['test'].get('surface_max'))} & {tex(sel['test'].get('target_passed'))} & {tex(sel['procedural'])} \\\\")
    A(r"""\bottomrule\end{tabular}\end{adjustbox}\end{table}""")

    # 14 Dataset/organic mechanical
    A(r"\section{Shared Benchmark Protocol and Organic/Mechanical Evaluation}")
    A(f"""The benchmark contains {res['dataset'].get('shape_count')} deterministic shapes (hash \\code{{{tex(str(res['dataset'].get('dataset_hash',''))[:32])}}}\\ldots) with separate train/validation/test field and surface splits, surface-fit samples, a shared $14^3$ topology grid and reference fields. Discovery uses fitting and training points only; validation selects models and test is reported once. Groups are defined explicitly: organic = {{{tex(', '.join(res.get('groups',{}).get('organic',[])))}}} ({len(res.get('groups',{}).get('organic',[]))} shapes) and mechanical = {{{tex(', '.join(res.get('groups',{}).get('mechanical',[])))}}} ({len(res.get('groups',{}).get('mechanical',[]))} shapes). Group-level results (Figure~\\ref{{fig:pd_groups}}) show that primitive/final programs and automatic selection are strongest on mechanical/repeated/analytic objects and weaker on organic scanned/high-curvature/adversarial objects, where symbolic or existing codecs may win. Splits and categories are summarized in Figure~\\ref{{fig:pd_dataset}}.""")
    A(r"""\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/procedural_discovery_dataset.png}\caption{Shared 25-shape dataset categories and split counts.}\label{fig:pd_dataset}\end{figure}""")
    A(r"""\begin{table}[H]\centering\small\caption{Organic and mechanical group evaluation (mean complete zlib bytes / mean test RMS / test passes).}\label{tab:pd_groups}
\begin{tabular}{@{}llrrr@{}}\toprule group & method & zlib B & test RMS & passes\\\midrule""")
    for gname, gdata in E15.get("groups", {}).items():
        for m in gdata["methods"]:
            A(f"{tex(gname)} & {tex(m['method'])} & {fbytes(m.get('mean_asset_zlib_bytes'))} & {fnum(m.get('mean_test_surface_rms'))} & {m.get('test_target_passed','')}/{m.get('shape_count','')} \\\\")
    A(r"""\bottomrule\end{tabular}\end{table}""")
    A(r"""\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/procedural_discovery_organic_mechanical.png}\caption{Organic and mechanical group evaluation across methods.}\label{fig:pd_groups}\end{figure}""")

    # 15 Ablations multiseed
    A(r"\section{Ablations and Multi-Seed Variance}")
    A(f"""Multi-seed discovery (seeds 0/1/2 on {e13ms.get('shape_count')} representative shapes, {e13ms.get('total_runs')} runs) yields overall mean test RMS {fnum(e13ms.get('overall_mean_test_rms'))}, mean within-shape standard deviation {fnum(e13ms.get('overall_std_test_rms_within_shape'))} RMS and {fnum(e13ms.get('mean_std_bytes_within_shape'),1)} bytes; {e13ms.get('consistent_pass_shapes')}/{e13ms.get('shape_count')} shapes have consistent pass/fail across seeds. Component ablations (Table~\\ref{{tab:pd_abl}} and Figure~\\ref{{fig:pd_abl}}) compare full final procedural programs against primitive-only (no symmetry/repetition folding), no-symmetry, no-repetition, local hybrid, and procedural-only/existing-only selection. Folding and selection changes are measured from actual programs, not estimated; removals that hurt bytes or accuracy are reported explicitly.""")
    A(r"""\begin{table}[H]\centering\small\caption{Ablation summary on the shared dataset.}\label{tab:pd_abl}
\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lrrrr@{}}\toprule variant & mean zlib B & mean test RMS & test passes & shapes\\\midrule""")
    for a in E13.get("ablations", []):
        A(f"{tex(a['variant'])} & {fbytes(a.get('mean_zlib_bytes'))} & {fnum(a.get('mean_test_surface_rms'))} & {a.get('test_passed','')} & {a.get('shape_count','')} \\\\")
    A(r"""\bottomrule\end{tabular}\end{adjustbox}\end{table}""")
    A(r"""\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/procedural_discovery_ablations.png}\caption{Component ablations: mean bytes, test RMS and target passes.}\label{fig:pd_abl}\end{figure}""")

    # 16 Confidence failures
    A(r"\section{Confidence, Calibration and Failure Cases}\label{sec:pd_failures}")
    fail_txt = "; ".join(
        f"{r['shape']} (test RMS {fnum(r['test_rms'])}, max {fnum(r['test_max'])}, target={r['target_passed']}, topo={r['topology_exact']})"
        for r in E14.get('failure_cases', [])) or 'none'
    sym_txt = "; ".join(m['shape'] for m in E14.get('symmetry_misses', [])) or 'none'
    rep_txt = "; ".join(m['shape'] for m in E14.get('repetition_misses', [])) or 'none'
    gap_txt = "; ".join(m['shape'] for m in E14.get('selection_val_test_gaps', [])) or 'none'
    neu_txt = "; ".join(m['shape'] for m in E14.get('neural_guidance_regressions', [])) or 'none'
    A(f"""Bootstrap 95\\% confidence intervals on test surface RMS (200 resamples over test surface points per shape) have mean width {fnum(E14.get('bootstrap_mean_ci_width'))}. A heuristic validation-margin logistic confidence score over all {e14cal.get('candidate_count')} representation candidates has Brier score {fnum(e14cal.get('brier_score'))} and expected calibration error {fnum(e14cal.get('ece'))}; reliability bins are shown in Figure~\\ref{{fig:pd_conf}}. This score is a heuristic selection diagnostic, not a certified probabilistic guarantee, and candidate rows are correlated by shape.
\\paragraph{{Genuine failure cases.}} Procedural final programs fail or miss topology on {len(E14.get('failure_cases', []))} shapes: {tex(fail_txt)}. Symmetry ground-truth misses: {tex(sym_txt)}; repetition misses: {tex(rep_txt)}; validation-feasible selections that fail test: {tex(gap_txt)}; neural-guidance regressions over 0.01 RMS: {tex(neu_txt)}.""")
    A(r"""\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/procedural_discovery_confidence_failures.png}\caption{Confidence calibration reliability and bootstrap test RMS intervals.}\label{fig:pd_conf}\end{figure}""")

    # 17 Discussion
    A(r"\section{Discussion, Recommendations and Limitations}")
    A(r"""\paragraph{What worked.} Typed analytic primitives plus multi-view segmentation and greedy verification recover exact compact programs for analytic and repeated/symmetric objects, with symmetry/repetition folding and DAG/e-graph cleanup providing real byte reductions. Symbolic fields and structured math nodes are useful complementary candidates for smooth/radial shapes. Automatic selection allows the system to choose procedural programs where validation feasibility and complete bytes favor them and existing codecs otherwise.
\paragraph{What did not work uniformly.} Organic scanned geometry (e.g., rabbit, terrain, adversarial rock), high-curvature/irregular ripples and some mechanical/architectural assemblies with many small features often fail the tight 0.025/0.09 budget with a small primitive set; local polynomial residuals can overfit and increase validation error; repetition/symmetry ground-truth expectations for recursive trees and semantic bilateral parts are not matched by generic geometric detectors; neural guidance restricted to top-4 primitive families can regress when a shape needs a different family; e-graphs provide no major benefit on already canonical programs beyond cleanup of redundant inputs; and cross-object library savings are modest when per-object parameter payloads dominate skeleton code.
\paragraph{Limitations.} This is a controlled 25-shape research benchmark, not a production asset evaluation. Discovery/refinement is heuristic and bounded, not exhaustive or optimal. All guarantees are empirical on shared splits; exact distance semantics apply only to the declared operator subset. GPU timings are single-machine RADV observations. Confidence calibration is heuristic and correlated across candidate rows. No production codec, shader, runtime, \code{.sdfc} asset or prior prototype artifact is modified.
\paragraph{Recommendations.} (1) Use procedural discovery first for analytic/mechanical/repeated/symmetric objects, with validation-based selection against existing codecs for organic/adversarial geometry. (2) Keep symmetry/repetition folding and DAG/e-graph cleanup as separate measured passes; verify each fold numerically. (3) Treat local residuals and neural priors as optional candidates/accelerators, never as automatic wins. (4) Compile only verified programs to GPU shaders with CPU fallback and numeric agreement checks. (5) Publish failures and multi-seed variance alongside headline improvements.""")

    # 18 Conclusion
    A(r"\section{Conclusion, Reproducibility, Figures and Tests}")
    A(f"""Prompt~15 demonstrates a complete offline pipeline for universal procedural geometry discovery and synthesis: {E1['ops_count']} typed executable operators with explicit exact/approximate semantics, multi-strategy rule/symbolic/recursive/symmetry/repetition/hybrid discovery, DAG/e-graph optimization, cross-object libraries, zero-runtime-weight neural guidance, actual Vulkan/SPIR-V execution and validation-based selection on a shared 25-shape protocol. Headline measurements: primitive discovery passes {e3a.get('test_target_passed')}/{e3a.get('shape_count')} test targets at mean RMS {fnum(e3a.get('mean_test_surface_rms'))}; final procedural programs pass {s.get('procedural_final_test_passed')}/{s.get('shape_count')} with mean bytes {fbytes(s.get('procedural_final_mean_zlib_bytes'))}; selection averages {fbytes(s.get('selection_selected_mean_zlib_bytes'))}~B versus {fbytes(s.get('selection_best_existing_mean_zlib_bytes'))}~B for the best existing codec; GPU eval/march compile {e11a.get('eval_compiled_ok')}/{e11a.get('shape_count')} and {e11a.get('march_compiled_ok')}/{e11a.get('shape_count')} with max CPU/GPU difference {fnum(e11a.get('max_cpu_gpu_eval_abs_diff'),8)}. All {len(FIGURES)} figures are generated from the raw JSON.
\\paragraph{{Reproducibility.}} Run \\code{{python3 tools/report_prototypes/procedural_discovery/run_procedural_discovery.py}}, then \\code{{python3 tools/report_prototypes/procedural_discovery/figures.py}} and \\code{{python3 tools/report_prototypes/procedural_discovery/generate_report.py}}; tests live in \\code{{tests/test_procedural_discovery.py}}. Raw measurements are committed at \\code{{assets/prototypes/procedural_discovery_results.json}} and the browsable summary at \\code{{docs/PROTOTYPE_RESULTS.md}}.
\\paragraph{{Complete results and figures.}} All 15 figures are listed below; the raw JSON contains every per-shape record, candidate, rewrite, GPU measurement, selection candidate, ablation and failure case.""")
    for i, (fname, cap) in enumerate(FIGURES, start=1):
        A(r"\begin{figure}[H]\centering\includegraphics[width=0.96\linewidth]{figures/prototypes/" + fname + "}\\caption{" + tex(cap) + "}\\end{figure}")
    A(r"\end{document}")
    return "\n".join(lines) + "\n"


def wrap_unified(res: Dict[str, Any]) -> str:
    e = res["experiments"]; s = res["summary"]
    e3a = e["E3_primitive_rule_discovery"]["aggregates"]
    e4a = e["E4_symmetry_repetition"]["aggregates"]
    e8a = e["E8_optimization_egraph"]["aggregates"]
    e9 = e["E9_cross_object_library"]["full_library"]
    e11a = e["E11_vulkan_gpu"]["aggregates"]
    e12a = e["E12_representation_selection"]["aggregates"]
    e14 = e["E14_confidence_failures"]
    return f"""% Integrated section for the unified technical report; full standalone report:
% docs/report/universal_procedural_geometry_discovery.tex / .pdf; raw data:
% assets/prototypes/procedural_discovery_results.json; methods:
% tools/report_prototypes/procedural_discovery/RESULTS.md.
\\providecommand{{\\code}}[1]{{\\texttt{{\\detokenize{{#1}}}}}}
\\section{{Universal Procedural Geometry Discovery and Synthesis}}
\\label{{sec:procedural_discovery}}

Prompt~15 investigates automatic discovery of compact executable mathematical programs reconstructing 3D geometry and automatic selection between procedural and existing codecs. The isolated prototype under \\code{{tools/report_prototypes/procedural_discovery/}} defines a typed, hash-consed program DAG with {res['experiments']['E1_grammar_semantics']['ops_count']} registered operators: analytic/2D/gyroid primitives, hard and smooth CSG, exact/approximate transforms, finite translation/radial repetition, symmetry folding, sparse polynomial/rational/Fourier/RBF/spline/piecewise math fields, structural definitions/instances, recursive grids and compact-support local polynomial residuals. Every operator declares exact, conservative, approximate, generic-implicit or residual semantics. Deterministic binary/asset serialization with CRC32/SHA-256 validates round-trip and rejects malformed streams. Discovery combines multi-view clustering and primitive fitting with greedy CSG assembly, symbolic regression, recursive kd-tree decomposition, symmetry/repetition detection and folding, hybrid residuals, DAG/e-graph optimization and offline neural guidance. All methods share one deterministic 25-shape dataset (hash \\code{{{tex(str(res['dataset'].get('dataset_hash',''))[:24])}}}...), identical splits and test protocol with target surface RMS $\\le 0.025$ and max $\\le 0.09$.

\\paragraph{{Discovery, folding and optimization.}} Primitive/rule discovery reaches mean test surface RMS {fnum(e3a.get('mean_test_surface_rms'))} with {e3a.get('test_target_passed')}/{e3a.get('shape_count')} test target passes and mean {fbytes(e3a.get('mean_asset_zlib_bytes'))} complete zlib bytes. Symbolic regression contributes sparse polynomial/Fourier/RBF/spline programs (mean test RMS {fnum(s.get('symbolic_mean_test_rms'))}, {s.get('symbolic_test_passed')}/{s.get('shape_count')} passes); recursive decomposition and local/grid residuals provide additional candidates. Symmetry folding is accepted on {e4a.get('symmetry_folding_accepted')} shapes and repetition folding on {e4a.get('repetition_folding_accepted')} shapes, saving {e4a.get('symmetry_asset_bytes_saved_accepted') + e4a.get('repetition_asset_bytes_saved_accepted')} raw bytes on accepted folds. On redundant equivalent programs, linear cleanup plus bounded e-graph saturation removes {e8a.get('egraph_raw_saved_total')} raw bytes with verified equivalence. A cross-object PDL1 skeleton library reduces independent {fbytes(e9.get('independent_zlib_bytes'))}~B to {fbytes(e9.get('library_zlib_bytes'))}~B (cross-object shared-skeleton reuse {pct(e9.get('reuse_fraction'))}, verified {e9.get('verified_reconstruction')}). Offline neural guidance trains a synthetic shallow MLP (top-3 {pct(e.get('E10_neural_guidance',{}).get('model',{}).get('synthetic_test_top3_accuracy'))}) and serializes zero neural parameters into programs. Actual Vulkan/SPIR-V execution compiles {e11a.get('eval_compiled_ok')}/{e11a.get('shape_count')} evaluation and {e11a.get('march_compiled_ok')}/{e11a.get('shape_count')} ray-march shaders with maximum CPU/GPU field difference {fnum(e11a.get('max_cpu_gpu_eval_abs_diff'),8)} and mean hit-mask IoU {fnum(e11a.get('mean_hit_mask_iou'),4)}.

\\paragraph{{Automatic selection, ablations and failures.}} Validation-based selection compares procedural candidates against seven existing codecs (grid/quantized/USIR/polynomial/RBF/structural) on identical test points and complete container bytes. It selects procedural representations on {e12a.get('validation_feasible_min_bytes',{}).get('procedural_selected')}/{e12a.get('validation_feasible_min_bytes',{}).get('count')} shapes, averaging {fbytes(e12a.get('validation_feasible_min_bytes',{}).get('mean_bytes_zlib'))}~B versus {fbytes(e12a.get('best_existing_mean_zlib_bytes'))}~B for the best existing codec, with {e12a.get('validation_feasible_min_bytes',{}).get('test_passed')} test passes versus {e12a.get('best_existing_test_passed')} for best existing; oracle test-feasible selection averages {fbytes(e12a.get('oracle_test_min_bytes',{}).get('mean_bytes_zlib'))}~B (signed difference {fbytes(e12a.get('selection_signed_diff_vs_oracle_mean_bytes'))}~B; {e12a.get('selection_val_feasible_test_failed_count')} validation-feasible selections fail test). Multi-seed runs and component ablations expose variance and regressions; genuine failures remain on organic scanned/high-curvature/adversarial shapes, recursive/semantic symmetry expectations and some assemblies ({len(e14.get('failure_cases',[]))} procedural final failures/mismatches, calibration Brier {fnum(e14.get('calibration',{}).get('brier_score'))}). All 15 figures, raw measurements, full derivations and tests are included; no production codec, shader, runtime, \\code{{.sdfc}} asset or prior artifact is modified.

\\begin{{figure}}[H]
\\centering
\\includegraphics[width=0.49\\linewidth]{{figures/prototypes/procedural_discovery_overview.png}}\\hfill
\\includegraphics[width=0.49\\linewidth]{{figures/prototypes/procedural_discovery_selection_frontier.png}}
\\caption{{Procedural discovery/selection overview (left) and representation-selection frontier (right) on the shared 25-shape protocol.}}
\\label{{fig:pd_unified_overview}}
\\end{{figure}}

\\begin{{figure}}[H]
\\centering
\\includegraphics[width=0.49\\linewidth]{{figures/prototypes/procedural_discovery_primitive_discovery.png}}\\hfill
\\includegraphics[width=0.49\\linewidth]{{figures/prototypes/procedural_discovery_gpu_execution.png}}
\\caption{{Primitive/rule discovery target errors (left) and actual Vulkan/SPIR-V execution agreement/timings (right).}}
\\label{{fig:pd_unified_gpu}}
\\end{{figure}}
"""


def build_results_md(res: Dict[str, Any]) -> str:
    e = res["experiments"]; s = res["summary"]
    e3 = e["E3_primitive_rule_discovery"]; e4 = e["E4_symmetry_repetition"]
    e5 = e["E5_symbolic_regression"]; e6 = e["E6_recursive_decomposition"]
    e7 = e["E7_hybrid_residual"]; e8 = e["E8_optimization_egraph"]
    e9 = e["E9_cross_object_library"]; e10 = e["E10_neural_guidance"]
    e11 = e["E11_vulkan_gpu"]; e12 = e["E12_representation_selection"]
    e13 = e["E13_ablations_multiseed"]; e14 = e["E14_confidence_failures"]
    e15 = e["E15_organic_mechanical"]
    L: List[str] = []
    A = L.append
    A("# Prompt 15 — Universal Procedural Geometry Discovery & Synthesis: Results\n")
    A("This directory contains the reproducible standalone Prompt 15 research prototype: "
      "a typed executable procedural geometry language, automatic rule/primitive, symbolic, recursive, "
      "symmetry/repetition and hybrid discovery, DAG/e-graph optimization, cross-object skeleton library, "
      "offline neural guidance, actual Vulkan/SPIR-V execution and automatic representation selection.\n")
    A("## Reproduce\n\n```bash\ncd /home/hdlrocha/sdf-compression\n"
      "python3 tools/report_prototypes/procedural_discovery/run_procedural_discovery.py\n"
      "python3 tools/report_prototypes/procedural_discovery/figures.py\n"
      "python3 tools/report_prototypes/procedural_discovery/generate_report.py\n"
      "python3 tests/test_procedural_discovery.py\n```\n")
    A(f"Raw measurements: `assets/prototypes/procedural_discovery_results.json` (schema `{res.get('schema')}`, seed `{res.get('seed')}`, total runtime `{fnum(res.get('runtime_sec'),1)} s`).\n")
    A("## Headline measured results\n")
    A("| Metric | Value |\n|---|---:|")
    rows = [
        ("Benchmark shapes", f"{s.get('shape_count')}"),
        ("Typed grammar operators", f"{s.get('grammar_ops')}"),
        ("Primitive discovery test passes / mean test RMS", f"{s.get('primitive_discovery_test_passed')}/{s.get('shape_count')} / {fnum(s.get('primitive_discovery_mean_test_rms'))}"),
        ("Final procedural test passes / mean zlib B / mean test RMS", f"{s.get('procedural_final_test_passed')}/{s.get('shape_count')} / {fbytes(s.get('procedural_final_mean_zlib_bytes'))} B / {fnum(s.get('procedural_final_mean_test_rms'))}"),
        ("Symbolic test passes / mean test RMS", f"{s.get('symbolic_test_passed')}/{s.get('shape_count')} / {fnum(s.get('symbolic_mean_test_rms'))}"),
        ("Recursive decomposition test passes / mean test RMS", f"{s.get('recursive_test_passed')}/{s.get('shape_count')} / {fnum(s.get('recursive_mean_test_rms'))}"),
        ("Hybrid selected local residual test passes", f"{s.get('hybrid_selected_test_passed')}/{s.get('shape_count')}"),
        ("Symmetry / repetition folding accepted byte savings", f"{s.get('symmetry_folding_savings_bytes_total')} / {s.get('repetition_folding_savings_bytes_total')} raw B"),
        ("E-graph redundant-suite raw bytes saved", f"{s.get('optimizer_egraph_bytes_saved_total_raw')} B"),
        ("Cross-object library zlib saved / reuse / verified", f"{fbytes(s.get('library_full_zlib_saved_bytes'))} B / {pct(s.get('library_full_reuse_fraction'))} / {s.get('library_verified')}"),
        ("Offline neural model top-1 / top-3 (synthetic test)", f"{pct(s.get('neural_synthetic_top1'))} / {pct(s.get('neural_synthetic_top3'))}"),
        ("Guided discovery mean test RMS", f"{fnum(s.get('neural_guided_mean_test_rms'))}"),
        ("Vulkan eval/march compiled / mean eval/ms / mean march/ms", f"{s.get('gpu_eval_compiled_ok')}/{s.get('shape_count')} & {s.get('gpu_march_compiled_ok')}/{s.get('shape_count')} / {fnum(s.get('gpu_mean_eval_ms'),4)} / {fnum(s.get('gpu_mean_march_ms'),4)}"),
        ("GPU max CPU/GPU field diff / mean hit IoU", f"{fnum(s.get('gpu_max_cpu_diff'),8)} / {fnum(s.get('gpu_mean_hit_iou'),4)}"),
        ("Selection: procedural selected / mean zlib B / test passes", f"{s.get('selection_procedural_selected')}/{s.get('shape_count')} / {fbytes(s.get('selection_selected_mean_zlib_bytes'))} B / {s.get('selection_test_passed')}/{s.get('shape_count')}"),
        ("Best existing codec mean zlib B / savings", f"{fbytes(s.get('selection_best_existing_mean_zlib_bytes'))} B / {fbytes(s.get('selection_savings_bytes_vs_best_existing'))} B"),
        ("Selection regret vs oracle", f"{fbytes(s.get('selection_regret_vs_oracle_bytes'))} B"),
        ("Multi-seed shapes / runs / mean within-shape std", f"{s.get('multiseed_shapes')} / {s.get('multiseed_runs')} / {fnum(_g(e13,'multi_seed.overall_std_test_rms_within_shape'))}"),
        ("Calibration Brier / ECE", f"{fnum(s.get('calibration_brier'),4)} / {fnum(s.get('calibration_ece'),4)}"),
        ("Final procedural failure/mismatch cases", f"{s.get('failure_case_count')}"),
        ("Organic / mechanical shapes", f"{s.get('organic_shape_count')} / {s.get('mechanical_shape_count')}"),
    ]
    for k, v in rows:
        A(f"| {k} | {v} |")
    A("\n## Experiments\n")
    A("### E1 — Grammar semantics, serialization and malformed inputs\n")
    A(f"- Registered operators: {e['E1_grammar_semantics']['ops_count']}; kinds: {e['E1_grammar_semantics']['kind_counts']}; semantic classes: {e['E1_grammar_semantics']['semantic_class_counts']}.\n"
      f"- Executable semantic suite: {e['E1_grammar_semantics']['suite_programs']} programs, coverage {e['E1_grammar_semantics']['coverage']['covered_count']}/{e['E1_grammar_semantics']['coverage']['catalog_count']}, all valid: {e['E1_grammar_semantics']['suite_all_valid']}; malformed rejected: {e['E1_grammar_semantics']['malformed_rejected']}/{e['E1_grammar_semantics']['malformed_cases']}.\n")
    A("### E2 — Dataset and protocol\n")
    A(f"- Shapes: {res['dataset']['shape_count']}; hash `{res['dataset']['dataset_hash']}`; categories: {res['dataset']['category_counts']}.\n"
      f"- Groups: organic={res['groups'].get('organic')}, mechanical={res['groups'].get('mechanical')}.\n")
    A("### E3 — Primitive/rule discovery (per shape)\n")
    A("| Shape | Prims | Test RMS | Test max | Zlib B | Pass | Topology exact | Time s |\n|---|---:|---:|---:|---:|:---:|:---:|---:|")
    for r in e3["rows"]:
        A(f"| {r['shape']} | {r['primitives']} | {fnum(r['test'].get('surface_rms'))} | {fnum(r['test'].get('surface_max'))} | {fbytes(r['asset'].get('asset_zlib_bytes'))} | {r['test'].get('target_passed')} | {r['test'].get('topology_exact')} | {fnum(r['discovery_time_sec'],2)} |")
    A(f"\nAggregates: {e3['aggregates']}\n")
    A("### E4 — Symmetry/repetition discovery and folding\n")
    A("| Shape | Final variant | Sym fold | Rep fold | Rep detection | Sym saved B | Rep saved B | Test RMS |\n|---|---|:---:|:---:|---|---:|---:|---:|")
    for r in e4["rows"]:
        sf=r["symmetry_folding"]; rf=r["repetition_folding"]
        dets = rf.get("detections", [])
        dstr = "; ".join(f"{d.get('kind')} n={d.get('count')} acc={d.get('accepted')}" for d in dets) or "-"
        A(f"| {r['shape']} | {r['final_variant_selected']} | {bool(sf.get('accepted'))} | {bool(rf.get('accepted'))} | {dstr} | {sf.get('asset_bytes_saved',0) if sf.get('accepted') else 0} | {rf.get('asset_bytes_saved',0) if rf.get('accepted') else 0} | {fnum(r['final_test'].get('surface_rms'))} |")
    A(f"\nAggregates: {e4['aggregates']}\n")
    A("### E5 — Symbolic regression\n")
    A(f"- Selected families: {e5['aggregates'].get('selected_family_counts')}; mean zlib B {fbytes(e5['aggregates'].get('mean_asset_zlib_bytes'))}; mean val RMS {fnum(e5['aggregates'].get('mean_val_surface_rms'))}; mean test RMS {fnum(e5['aggregates'].get('mean_test_surface_rms'))}; test passes {e5['aggregates'].get('test_target_passed')}/{e5['aggregates'].get('shape_count')}.\n")
    A("### E6 — Recursive decomposition\n")
    A(f"- Depth choices {e6['aggregates'].get('depth_counts')}; mean zlib B {fbytes(e6['aggregates'].get('mean_asset_zlib_bytes'))}; mean test RMS {fnum(e6['aggregates'].get('mean_test_surface_rms'))}; test passes {e6['aggregates'].get('test_target_passed')}/{e6['aggregates'].get('shape_count')}.\n")
    A("### E7 — Hybrid procedural + residual codes\n")
    A(f"- Selected patch counts {e7['aggregates'].get('selected_patch_counts')}; base mean {fbytes(e7['aggregates'].get('base_mean_zlib_bytes'))} B / RMS {fnum(e7['aggregates'].get('base_mean_test_rms'))}; local selected {fbytes(e7['aggregates'].get('selected_local_mean_zlib_bytes'))} B / RMS {fnum(e7['aggregates'].get('selected_local_mean_test_rms'))}; grid residual {fbytes(e7['aggregates'].get('grid_residual_mean_zlib_bytes'))} B / RMS {fnum(e7['aggregates'].get('grid_residual_mean_test_rms'))}.\n")
    A("### E8 — Optimization / DAG sharing / e-graphs\n")
    A(f"- Redundant mean raw {fbytes(e8['aggregates'].get('redundant_raw_mean'))} B; linear {fbytes(e8['aggregates'].get('linear_raw_mean'))} B; e-graph {fbytes(e8['aggregates'].get('egraph_raw_mean'))} B; saved raw {e8['aggregates'].get('egraph_raw_saved_total')} B; all equivalent {e8['aggregates'].get('all_equivalent')}; rewrites {e8['aggregates'].get('rewrites_total')}.\n")
    A("### E9 — Cross-object procedural library\n")
    A(f"- Full library: independent zlib {fbytes(e9['full_library'].get('independent_zlib_bytes'))} B -> {fbytes(e9['full_library'].get('library_zlib_bytes'))} B; saved {fbytes(e9['full_library'].get('zlib_bytes_saved'))} B; reuse {pct(e9['full_library'].get('reuse_fraction'))}; verified {e9['full_library'].get('verified_reconstruction')}.\n"
      f"- Held-out split: reuse {pct(e9['heldout_split'].get('heldout_reuse_fraction'))}; independent zlib {fbytes(e9['heldout_split'].get('heldout_independent_bytes_zlib'))} B vs container {fbytes(e9['heldout_split'].get('heldout_library_container_zlib'))} B; verified {e9['heldout_split'].get('heldout_verified_reconstruction')}.\n"
      f"- Primitive template quantization: {e9['primitive_templates'].get('quant_steps')}.\n")
    A("### E10 — Offline neural guidance\n")
    A(f"- Synthetic model: train {e10['model'].get('train_size')}, test {e10['model'].get('test_size')}, top1 {pct(e10['model'].get('synthetic_test_top1_accuracy'))}, top3 {pct(e10['model'].get('synthetic_test_top3_accuracy'))}, params {e10['model'].get('parameter_count')}, runtime weights in program {e10['model'].get('runtime_neural_parameters_in_program')}.\n"
      f"- Guided vs unguided: {e10['aggregates']}.\n")
    A("### E11 — Vulkan/SPIR-V execution\n")
    A(f"- Aggregates: {e11['aggregates']}.\n")
    A("### E12 — Automatic representation selection\n")
    A(f"- Rules: {e12['aggregates']}.\n")
    A("| Shape | Selected method | zlib B | Test RMS | Pass | Best existing B | Oracle B |\n|---|---|---:|---:|:---:|---:|---:|")
    for r in e12["rows"]:
        sel=r.get("selected_feasible_min_bytes"); ex=b=r.get("best_existing"); orc=r.get("oracle_test_min_bytes")
        A(f"| {r['shape']} | {sel['method'] if sel else '-'} | {fbytes(sel['bytes_zlib']) if sel else '-'} | {fnum(sel['test'].get('surface_rms')) if sel else '-'} | {sel['test'].get('target_passed') if sel else '-'} | {fbytes(ex['bytes_zlib']) if ex else '-'} | {fbytes(orc['bytes_zlib']) if orc else '-'} |")
    A("\n### E13 — Ablations and multi-seed\n")
    A(f"- Multi-seed: {e13['multi_seed']}.\n- Ablations:\n")
    for a in e13.get("ablations",[]):
        A(f"  - {a['variant']}: mean zlib {fbytes(a.get('mean_zlib_bytes'))} B, mean test RMS {fnum(a.get('mean_test_surface_rms'))}, test passes {a.get('test_passed')}/{a.get('shape_count')}.")
    A("\n### E14 — Confidence, calibration and failures\n")
    A(f"- Bootstrap mean CI width {fnum(e14.get('bootstrap_mean_ci_width'))}; calibration {e14.get('calibration',{}).get('brier_score')} / ECE {e14.get('calibration',{}).get('ece')} on {e14.get('calibration',{}).get('candidate_count')} candidates.\n"
      f"- Procedural failures/mismatches: {[x['shape'] for x in e14.get('failure_cases',[])]}.\n"
      f"- Symmetry misses: {e14.get('symmetry_misses')}.\n- Repetition misses: {e14.get('repetition_misses')}.\n- Selection val/test gaps: {e14.get('selection_val_test_gaps')}.\n")
    A("### E15 — Organic and mechanical groups\n")
    for g, gd in e15.get("groups",{}).items():
        A(f"- **{g}**: shapes={gd['shapes']}")
        for m in gd["methods"]:
            A(f"  - {m['method']}: mean zlib {fbytes(m.get('mean_asset_zlib_bytes'))} B, mean test RMS {fnum(m.get('mean_test_surface_rms'))}, passes {m.get('test_target_passed')}/{m.get('shape_count')}")
    A("\n## Figures\n")
    for fname, cap in FIGURES:
        A(f"- [`docs/report/figures/prototypes/{fname}`](../../../docs/report/figures/prototypes/{fname}) — {cap}")
    A("\n## Limitations and recommendations\n")
    for x in res.get("limits", []):
        A(f"- {x}")
    A("\n### Recommendations\n")
    for x in res.get("recommendations", []):
        A(f"- {x}")
    A("\n## Production and prior-artifact integrity\n")
    A(f"- Production inventory SHA-256: `{res.get('production_inventory',{}).get('combined_sha256')}` ({res.get('production_inventory',{}).get('file_count')} files).\n"
      "- No production codec, shader, runtime, `.sdfc`/FLDD asset or prior Prompt 06–14 artifact is modified.\n"
      "- Dependencies: Python 3.12, NumPy, Matplotlib, existing `glslc`/`spirv-val`/Vulkan runner; no new third-party packages.\n")
    return "\n".join(L) + "\n"


def enrich_results(res: Dict[str, Any]) -> Dict[str, Any]:
    res["description"] = ("Universal procedural geometry discovery and synthesis on a shared 25-shape protocol: typed executable "
                          "program grammar with exact/approximate semantics, automatic primitive/rule/symbolic/recursive/symmetry/"
                          "repetition/hybrid discovery, DAG/e-graph optimization, cross-object library, offline neural guidance, "
                          "actual Vulkan/SPIR-V execution and validation-based procedural-vs-existing codec selection.")
    res["notes"] = [
        "Typed hash-consed procedural DAG with 53 operators, explicit exact/conservative/approximate/generic/residual semantics, deterministic CRC/SHA serialization and malformed-stream rejection.",
        "Primitive/rule discovery, symbolic regression, recursive kd-tree decomposition, symmetry/repetition folding, local and grid residual hybrid codes measured on identical 25-shape splits.",
        "Cross-object PDL1 skeleton library with verified reconstruction; offline synthetic MLP guidance with zero neural parameters in serialized programs.",
        "Actual Vulkan/SPIR-V compilation/execution of every selected program with CPU/GPU agreement and RADV statistics.",
        "Validation-based automatic representation selection against seven existing codecs; multi-seed variance, ablations, confidence calibration and genuine failure cases reported.",
    ]
    res["limitations"] = res.get("limits", [])
    res["figures"] = [{"path": f"docs/report/figures/prototypes/{f}", "caption": c} for f, c in FIGURES]
    res["counts"]["figures"] = len(FIGURES)
    res["summary"]["figures"] = len(FIGURES)
    return res


def main():
    res = json.loads(RESULTS_PATH.read_text())
    res = enrich_results(res)
    RESULTS_PATH.write_text(json.dumps(res, indent=2) + "\n")
    STANDALONE_TEX.write_text(wrap_standalone(res))
    UNIFIED_TEX.parent.mkdir(parents=True, exist_ok=True)
    UNIFIED_TEX.write_text(wrap_unified(res))
    RESULTS_MD.write_text(build_results_md(res))
    print(f"wrote {STANDALONE_TEX}")
    print(f"wrote {UNIFIED_TEX}")
    print(f"wrote {RESULTS_MD}")
    print(f"updated {RESULTS_PATH} with {len(FIGURES)} figure entries")


if __name__ == "__main__":
    main()
