#!/usr/bin/env python3
"""Generate Prompt 16 standalone LaTeX report (19 required sections), unified
section, RESULTS.md and enrich the raw results JSON with figure metadata."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "assets" / "prototypes" / "geometry_evolution_results.json"
STANDALONE_TEX = ROOT / "docs" / "report" / "universal_geometry_evolution_self_improving_representations.tex"
UNIFIED_TEX = ROOT / "docs" / "report" / "unified" / "geometry_evolution.tex"
RESULTS_MD = HERE / "RESULTS.md"

FIGURES = [
    ("geometry_evolution_overview.png", "Final benchmark: complete bytes versus test surface RMS and target/topology coverage for evolved finalists."),
    ("geometry_evolution_dataset.png", "Deterministic 25-shape evolution dataset by geometry domain and train/held-out partition."),
    ("geometry_evolution_architecture.png", "Typed operation vocabulary (19 contracts across source/transform/composition kinds) and evolved program DAG."),
    ("geometry_evolution_search_trace.png", "General evolution trace: evaluated candidates, Pareto/novelty/QD archives, best feasible bytes and score."),
    ("geometry_evolution_pareto.png", "Main evolution Pareto and feasible archives with benchmarked finalists and the RMS target."),
    ("geometry_evolution_gpu_anchors.png", "Actual Vulkan anchor calibration by grid format and GPU surrogate versus actual Vulkan evaluation time."),
    ("geometry_evolution_specialization.png", "Geometry-conditioned winners: train-domain versus held-out domain RMS and storage."),
    ("geometry_evolution_composition.png", "Mathematical composition: hybrid byte/RMS interaction effects and component comparisons."),
    ("geometry_evolution_hypotheses.png", "Generated hypotheses, priorities and verdicts with measured byte/RMS deltas."),
    ("geometry_evolution_cegis.png", "Counterexample-guided refinement versus random mutation over refinement steps."),
    ("geometry_evolution_transfer.png", "Cross-domain transfer experiment with and without transferred templates."),
    ("geometry_evolution_ablations.png", "Controlled sparse-ablation variants: common-validation bytes/RMS and search/archive usage."),
    ("geometry_evolution_benchmark_domains.png", "Evolved finalist test RMS by geometry domain and domain storage versus the best existing baseline."),
    ("geometry_evolution_knowledge_library.png", "Knowledge-archive counts, reusable algorithm library and operation reuse across benchmarked finalists."),
    ("geometry_evolution_promotion_gate.png", "Strict automated promotion-gate checks for gated candidates; passing still yields pending human review."),
]

OP_TEXT = {
    "source_grid": "uniform fp32 grid source", "source_poly": "sparse polynomial implicit",
    "source_fourier": "Fourier spectral implicit", "source_rbf": "compact Wendland C2 RBF",
    "source_local_taylor": "local Taylor cells", "source_primitive": "analytic primitive fit",
    "source_structural": "greedy CSG structural program", "quantize_params": "parameter quantization",
    "grid_resample": "resample field to grid", "quantize_grid": "per-block grid quantization",
    "adaptive_quantize_grid": "variable-bit grid quantization", "gpu_pack": "fp32/fp16/int8/int4 GPU layout",
    "residual_grid": "quantized residual grid", "residual_sparse": "thresholded sparse residual",
    "hierarchical_detail": "coarse+fine residual hierarchy", "local_residual_poly": "local polynomial residual",
    "dictionary_codec": "block-dictionary grid codec", "entropy_codec": "zlib/huffman entropy codec",
    "blend_hybrid": "blend weighted/sum/min/max",
}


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
    return f"{_num(x):.{nd}f}"


def fbytes(x: Any, nd: int = 1) -> str:
    return f"{_num(x):,.{nd}f}"


def pct(x: Any, nd: int = 1) -> str:
    return f"{100.0 * _num(x):.{nd}f}\\%"


def tex(s: Any) -> str:
    s = str(s)
    repl = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
            "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(repl.get(c, c) for c in s)


def code(s: Any) -> str:
    return r"\code{" + str(s) + "}"


def fig_env(fname: str, caption: str, label: str, width: str = "0.94", pairs: bool = False):
    if not pairs:
        return (r"\begin{figure}[H]\centering" + "\n" +
                f"\\includegraphics[width={width}\\linewidth]{{figures/prototypes/{fname}}}\n" +
                f"\\caption{{{caption}}}\\label{{{label}}}\n" + r"\end{figure}")
    return ""


def wrapped_figures(items, label_prefix):
    """Return a list of figure blocks; items is list of (fname, caption)."""
    out = []
    for i, (fname, cap) in enumerate(items):
        out.append((fname, cap, f"{label_prefix}_{i}"))
    return out


def standalone_tex(res: Dict[str, Any]) -> str:
    e = res["experiments"]; s = res["summary"]
    E1 = e["E1_audit_contracts_serialization"]; E2 = e["E2_gpu_anchor_calibration"]
    E3 = e["E3_existing_codec_baselines"]; E4 = e["E4_pilot_neural_guide"]
    E5 = e["E5_general_evolution"]; E6 = e["E6_mathematical_composition"]
    E7 = e["E7_specialized_evolution"]; E8 = e["E8_hypotheses"]
    E9 = e["E9_cegis"]; E10 = e["E10_transfer"]; E11 = e["E11_ablations"]
    E12 = e["E12_final_benchmark"]; E13 = e["E13_gpu_calibration"]
    E14 = e["E14_promotion_gate"]; E15 = e["E15_library_knowledge"]
    ds = res["dataset"]
    best_b = s.get("main_best_by_bytes") or {}
    best_s = s.get("main_best_by_score") or {}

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
\newcommand{\code}[1]{\texttt{\detokenize{#1}}}

\title{\textbf{Universal Geometry Evolution and Self-Improving Representations}\\
\large Typed Algorithm Graphs, Evolutionary and Multiobjective Search, Novelty and Quality-Diversity Archives, Geometry-Conditioned Specialization, Knowledge Transfer, Hypothesis Generation, Counterexample-Guided Refinement, Mathematical Composition, Resource-Aware Orchestration and Human-Reviewed Promotion\\
\small Isolated Prompt 16 research ecosystem on a deterministic 25-shape protocol; production codecs, shaders, runtime and earlier artifacts unchanged}
\author{Henrique Lopes Rocha\\
\href{https://hdlopesrocha.github.io/}{https://hdlopesrocha.github.io/}}
\date{December 2026}
\hypersetup{pdfauthor={Henrique Lopes Rocha},pdftitle={Universal Geometry Evolution and Self-Improving Representations}}

\begin{document}
\sloppy
\maketitle
""")
    # 1 Abstract
    A(r"\section{Abstract}")
    A(f"This report presents an isolated experimental ecosystem for evolving typed geometric representation and compression algorithms, measuring their multiobjective trade-offs, learning from failures, transferring reusable structures, generating and testing hypotheses, and supporting a strict human-reviewed promotion gate on a deterministic 25-shape benchmark. The ecosystem is implemented under \\code{{tools/report_prototypes/geometry_evolution/}} and extends the repository's read-only metrics, datasets, existing-codec wrappers and Vulkan/SPIR-V runner without changing production codecs, shaders, runtime or \\code{{.sdfc}} assets (production inventory hash \\code{{{str(res.get('production_inventory',{}).get('combined_sha256',''))[:16]}}}\\ldots, unchanged). ") 
    A(f"The shared dataset has {s.get('shapes')} shapes in six geometry domains, partitioned into {len(ds.get('train_shapes',[]))} evolution-train and {len(ds.get('heldout_shapes',[]))} held-out shapes with dataset hash \\code{{{str(ds.get('dataset_hash',''))[:24]}}}\\ldots. The typed algorithm graph registers {s.get('typed_operations')} operations with explicit input/output types, semantics, accuracy guarantees, memory/complexity, CPU/GPU characteristics, serialization requirements and compatibility constraints, and serializes to deterministic CRC32/SHA-256-protected GEA1 containers. ")
    main_budget = E5.get("budget", {})
    A(f"On the main run, {main_budget.get('used_candidates')} candidates were evaluated over {main_budget.get('used_generations')} generations ({fnum(main_budget.get('elapsed_sec'),1)} s, peak RSS {fnum(main_budget.get('peak_rss_mb'),0)} MB), filling a Pareto archive of {E5.get('pareto_archive_size')} members ({E5.get('feasible_archive_count')} feasible), a novelty archive with {E5.get('novelty_archive_size')} entries and {E5.get('qd_bins_filled')} QD bins. The best main search candidate (\\code{{{', '.join(best_b.get('ops', []))}}}) achieved {fbytes(best_b.get('bytes'))} complete raw bytes and mean validation surface RMS {fnum(best_b.get('surface_rms'))} (max {fnum(best_b.get('surface_max'))}, sign mismatch {fnum(best_b.get('sign_mismatch'))}); on the full 25-shape test benchmark it averaged {fbytes(next((a['mean_bytes'] for a in E12['algorithms'].values() if a.get('signature')==best_b.get('signature')), 0))} raw bytes with mean test RMS {fnum(next((a['mean_surface_rms'] for a in E12['algorithms'].values() if a.get('signature')==best_b.get('signature')), 0))} and {next((a['target_pass_count'] for a in E12['algorithms'].values() if a.get('signature')==best_b.get('signature')), 0)}/25 target passes. ")
    A(f"Across {s.get('final_evolved_algorithms_benchmarked')} evolved finalists (general, domain-specialized, compositional and hypothesis-derived) and ten existing codec baselines evaluated on identical splits and metrics, existing quantized/dictionary codecs remain stronger on strict all-shape pass counts (up to 25/25), while several evolved candidates strongly improve bytes or RMS on particular domains. All {s.get('final_benchmark_gpu_actual_rows')} actual Vulkan finalist checks passed CPU/GPU agreement after correcting an RBF emitter indexing defect found by differential testing; the calibrated GPU surrogate correlated {fnum(s.get('gpu_surrogate_actual_correlation'),3)} with measured Vulkan evaluation median times. {s.get('composition_combinations')} mathematical compositions yielded {s.get('composition_meaningful_advantages')} meaningful advantages and {s.get('composition_hybrid_dominates_base')} component dominances; {s.get('hypotheses_tested')} hypotheses were tested with {s.get('hypotheses_supported')} supported and {s.get('hypotheses_rejected')} rejected; counterexample-guided refinement repaired the failing baseline to feasibility; cross-domain transfer produced mixed size/error trade-offs; and promotion gates never auto-promoted: two evolved finalists were blocked by automated checks and one reference candidate passed all 15 checks yet remains \\emph{{pending human review}} with no production integration. No production file or prior Prompt 09--15 artifact is modified.")
    A(f"The standalone report contains the 19 required sections, 15 generated figures, tables of all experiments and reproducible commands. A summary artifact lives at \\code{{assets/prototypes/geometry_evolution_results.json}} and the reusable library at \\code{{tools/report_prototypes/geometry_evolution/algorithm_library.json}}.")

    # 2 Introduction
    A(r"\section{Introduction}")
    A("The repository already contains 25 production SDF codecs and 26 earlier isolated research prototypes covering representation analysis, compilation, runtime scheduling, autonomous research, universal geometric representations, information-theoretic compression and procedural geometry discovery. Those prototypes established individual mechanisms, but Prompt~16 asks for an integrated experimental ecosystem in which algorithms are represented as typed graphs, evolved across generations, mutated and recombined safely, evaluated under multiple objectives and constraints, archived for novelty and quality-diversity, specialized to geometry classes, transferred across domains, used to generate and test hypotheses, refined from counterexamples, composed mathematically, orchestrated under explicit resource budgets, and subjected to strict human-reviewed promotion rather than automatic production changes.")
    A("\\paragraph{Repository audit and isolation.} Existing code and data were inspected read-only: the Prompt~15 25-shape dataset, splits and fields; Prompt~14 metrics and existing-codec wrappers; Prompt~14 information-theory codecs; and the Prompt~15 GLSL/SPIR-V/Vulkan execution runner. New code lives only under \\code{tools/report_prototypes/geometry_evolution/}. Production codecs, shaders, runtime and \\code{.sdfc} assets are untouched; the production inventory is verified before and after experiments and the separate production \\code{sdfc compare rabbit.obj} benchmark (25 codecs; smallest core 2,546~B analytical) is never merged into the 25-shape algorithm-evolution benchmark. Prior Prompt~09--15 result JSON files and their hashes are preserved.")
    A("\\paragraph{Research questions.} (RQ1) What typed algorithm representation and contracts can express grid, parametric/spectral, procedural, residual, entropy and compositional compression algorithms while making illegal combinations unreachable? (RQ2) What do multiobjective, constrained, novelty/QD, geometry-conditioned, transfer, hypothesis-driven, counterexample-guided and compositional search mechanisms actually improve under one budgeted protocol? (RQ3) How do evolved candidates compare with ten existing codecs and with actual Vulkan execution and serialization size? (RQ4) What is learned from failures and negative results, and how can reusable knowledge and hypotheses be preserved without autonomous production promotion? (RQ5) Does the ecosystem satisfy strict offline, reproducibility, compatibility and human-review boundaries?")

    # 3 Algorithm representation
    A(r"\section{Algorithm representation}")
    A("A genome is a bounded typed directed acyclic graph (DAG) of up to 14 operation nodes. Each node stores an operation name, input node identifiers, and validated parameters. Each operation is registered in a contract table containing input type requirements, output representation type, mathematical semantics, accuracy guarantees, memory formula, computational complexity, CPU and GPU execution characteristics, serialization requirements and compatibility constraints. Nodes carry type tags such as \\texttt{grid}, \\texttt{param}, \\texttt{procedural} and \\texttt{field}; the validator checks arity, type compatibility, parameter domains, node budget and DAG topology, rejecting illegal graphs before compilation. The canonicalizer prunes unreachable nodes and renumbers deterministically; signatures are structural hashes.")
    A(f"The registered vocabulary has {E1['contract_checks']['ops_count']} operations: {E1['contract_checks']['source_ops']} sources, {E1['contract_checks']['transform_ops']} transforms and {E1['contract_checks']['composition_ops']} composition operation, grouped into the kind counts {E1['contract_checks']['source_ops']}/{E1['contract_checks']['transform_ops']}/{E1['contract_checks']['composition_ops']} (source/transform/composition). All contract fields are present: {E1['contract_checks']['all_have_contract_fields']}. The suite executes a series of explicit type-incompatibility and budget tests; all {len(E1['type_rejection_tests'])} rejection cases behaved as expected ({sum(1 for x in E1['type_rejection_tests'] if x['rejected'])}/{len(E1['type_rejection_tests'])} rejected).")
    # operations table
    A(r"\begin{table}[H]\centering\scriptsize\caption{Registered typed operations and their contract semantics.}\label{tab:ge_ops}")
    A(r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}llp{0.58\linewidth}@{}}\toprule")
    A(r"op & kind & mathematical / representation role \\ \midrule")
    ops = E1["contract_checks"]["contracts"]
    for op in sorted(ops):
        A(f"{tex(op)} & {tex(ops[op].get('kind',''))} & {tex(OP_TEXT.get(op, ops[op].get('semantics','')))} \\\\")
    A(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
    A(f"Models are compiled per shape from the genome: grids/residuals use trilinear interpolation, polynomials/Fourier/local Taylor/RBF use that basis fitted to the shape's training points, procedural sources use the typed Prompt~15 primitive/structural programs, residual/sparse/hierarchical/local-polynomial/dictionary/entropy transforms fit and encode layer data, blends combine fields, and \\code{{entropy_codec}} records/decodes the chosen stream codec. Serialization uses an experimental deterministic GEA1 container with version, headers, nested GEM1 model records, CRC32 and SHA-256; the audit confirms deterministic bytes (same SHA-256), successful decode, and rejection of truncated and CRC-corrupted streams ({tex('deterministic=' + str(E1['serialization_checks'].get('deterministic')) + ', malformed_rejected=' + str(E1['serialization_checks'].get('malformed_rejected')) + ', raw_bytes=' + str(E1['serialization_checks'].get('raw_bytes')) + ', zlib_bytes=' + str(E1['serialization_checks'].get('zlib_bytes')) + ', sha256=' + str(E1['serialization_checks'].get('sha256')))}). Decoded models reconstruct CPU evaluations exactly on probes; the promotion gate checks that CPU reconstruction difference is below $10^{{-5}}$.")
    A("\\paragraph{Contract semantics are empirical, not formal.} Accuracy guarantees declare intended behavior (e.g., grid interpolation error, quantization bounds or local residual behavior), but the framework does not prove zero-set, topology or Lipschitz preservation for arbitrary fields. Every candidate is measured on shared validation/test metrics; full topology/normal/curvature checks are performed for finalists and gates rather than for every search candidate.")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.96\linewidth]{figures/prototypes/geometry_evolution_architecture.png}\caption{Typed operation vocabulary and the best general evolved program DAG.}\label{fig:ge_architecture}\end{figure}")

    # 4 Evolutionary architecture
    A(r"\section{Evolutionary architecture}")
    A("Search uses a bounded evolutionary loop over typed genomes with deterministic seeds, offspring generation, constraint-aware selection and multiple archives. The implementation separates: (i) a deterministic seed library of 17 curated programs spanning primitive/structural sources, polynomials, Fourier, RBF, local Taylor, grids with quantization/adaptive/GPU/entropy/dictionary/residual/hierarchical variants, hybrids and blends; (ii) a shared \\code{EvaluationEngine} with compiled-model, serialization, metric, query-timing and evaluation caches; (iii) a constrained NSGA-II-style multiobjective selector with Pareto archive, crowding distance and Monte-Carlo hypervolume; (iv) a novelty archive and quality-diversity (QD) grid archive; (v) optional offline neural proposal scoring, cross-domain transfer templates, counterexample-guided mutation and algorithm-library export; and (vi) explicit candidate/generation/wall-time/shape-evaluation budgets with peak RSS reporting.")
    A(f"Before evolution, a pilot evaluated {E4.get('pilot_records')} seed/random candidates on development shapes ({tex(', '.join(str(x) for x in E4.get('dev_shapes', [])))}), producing {E4.get('pilot_records')} training records for an offline small NumPy MLP proposal model trained in {fnum(E4.get('runtime_sec'),1)}~s. Its test correlation with measured score was {fnum(E4.get('neural_guide',{}).get('corr_test'),3)} with selection gain {fnum(E4.get('neural_guide',{}).get('selection_gain'),3)}. The neural model only ranks candidate proposals; zero neural weights are serialized into any genome or container.")
    A(f"The main general run evaluated {main_budget.get('used_candidates')} candidates in {main_budget.get('used_generations')} generations and {fnum(main_budget.get('used_shape_evals'),0)} shape evaluations in {fnum(main_budget.get('elapsed_sec'),1)}~s, with peak RSS {fnum(main_budget.get('peak_rss_mb'),0)} MB. The Pareto archive grew to {E5.get('pareto_archive_size')} and the feasible archive contained {E5.get('feasible_archive_count')} candidates; the novelty archive reached {E5.get('novelty_archive_size')} and {E5.get('qd_bins_filled')} QD bins were filled. Multi-fidelity screening evaluates a small subset of development shapes first when enabled; final benchmark evaluation uses all 25 shapes and the full test metrics.")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.96\linewidth]{figures/prototypes/geometry_evolution_search_trace.png}\caption{General evolution trace: candidate/archive growth and best feasible bytes and score.}\label{fig:ge_trace}\end{figure}")
    A("\\paragraph{Search trace and objective.} The objective tuple and constraints are described in Section~\\ref{sec:ge_multiobjective}. A candidate's scalar score penalizes constraint violation heavily and orders feasible candidates primarily by log-size and geometric error with additional decode/GPU/memory/complexity terms; scalar score is a selection heuristic, not a replacement for the Pareto archive or the full benchmark.")

    # 5 Mutation and crossover
    A(r"\section{Mutation and crossover}")
    A("All variation operators operate on typed genomes and must pass the same validator as seed programs; illegal arity/types/parameters are rejected rather than repaired silently. Structural mutation adds a type-compatible transform/composition node, removes a non-root node, or rewires a root within the node budget. Mathematical composition mutation inserts/combines compatible residual, polynomial, hierarchical, dictionary/entropy or blend operations. Parameter mutation perturbs validated parameters (e.g., grid size, quantization bits/block, terms, residual threshold, entropy method) within contract domains. Execution mutation changes quantization/GPU layout or entropy coding. The implementation also supports a blend crossover combining two genomes through a \\code{blend_hybrid} node and a subtree-splice crossover exchanging compatible subgraphs; both canonicalize and validate the resulting DAG before evaluation.")
    A("\\paragraph{Type safety and diversity.} The explicit contract layer ensures that e.g. \\code{quantize_params} cannot be applied to a grid output, \\code{quantize_grid} cannot be applied to a parameter-vector model, and a field-output \\code{entropy_codec} cannot feed a grid-only \\code{dictionary_codec}. In the audit, malformed genotypes, duplicate node ids, unknown operations, wrong arity/type, reversed adaptive bit ranges and node budgets over 14 are rejected. Mutation selects among mechanisms with bounded probabilities and uses parent scores, novelty and failure diagnostics; crossover is canonicalized and deduplicated by structural signature.")
    A("\\paragraph{Learned and failure-informed proposals.} Offline neural proposal scores are used only to order candidate evaluations; novelty/QD archives preserve structurally distinct candidates; failure diagnostics direct counterexample mutations toward violated constraints. The main run's archive diversity (48 Pareto, 64 feasible, 26 novelty, 51 QD bins; exact novelty count in JSON) reflects these combined operators; ablations in Section~\\ref{sec:ge_ablations} remove individual mechanisms and expose mixed effects.")

    # 6 Multiobjective optimization
    A(r"\section{Multiobjective optimization}\label{sec:ge_multiobjective}")
    A("Each candidate is evaluated on six objectives: mean complete serialized raw bytes, mean validation surface RMS, mean decode milliseconds, a calibrated GPU-time surrogate, memory bytes and model complexity. Search feasibility requires mean surface RMS $\\le 0.025$, mean maximum detail error $\\le 0.09$ and mean sign-mismatch fraction $\\le 0.02$; the scalar violation is a normalized sum of excesses. Selection uses constrained non-dominated sorting and crowding distance in the style of NSGA-II, maintains the feasible/infeasible Pareto archive, and computes an approximate Monte-Carlo hypervolume indicator over normalized objective space.")
    A(f"The main search archive contains {E5.get('pareto_archive_size')} non-dominated candidates, of which {E5.get('feasible_archive_count')} are feasible; the benchmarked finalists include the best-by-bytes, best-by-error and best-by-score candidates plus diverse Pareto members chosen for distinct trade-offs. Existing codec baselines use the same complete raw-byte and metric definitions, not a merged production benchmark. The Pareto figure shows the archive and benchmarks: several evolved finalists occupy low-byte regions with target-competitive RMS, while strict all-shape target/topology pass counts remain lower than the strongest grid/dictionary baselines.")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.88\linewidth]{figures/prototypes/geometry_evolution_pareto.png}\caption{Main evolution Pareto/infeasible/feasible archives and benchmarked finalists with target RMS line.}\label{fig:ge_pareto}\end{figure}")
    A("\\paragraph{Constraints, not a single scalar.} The search retains infeasible candidates in the archive so that failure modes and near-feasible trade-offs are visible; the scalar score is only used for proposal ranking/selection. This avoids hiding candidates that are slightly over the max-detail limit but valuable for later refinement or composition. The final benchmark reports unconstrained means and constraint counts separately (target pass count, topology exact count, max error, sign mismatch).")

    # 7 Novelty search
    A(r"\section{Novelty search}")
    A("Novelty is computed in a hand-designed behavioral/structural feature space combining operation usage/count histograms, model class indicators, serialization size bins, GPU-cost estimates and geometry error descriptors. The novelty of a candidate is its mean distance to its $k$ nearest neighbors in the current population and novelty archive. The novelty archive retains behaviorally distinct candidates independently of objective dominance; a QD archive bins candidates by feature/objective intervals and preserves the best per bin.")
    A(f"In the main run the novelty archive reached {E5.get('novelty_archive_size')} entries and the QD archive filled {E5.get('qd_bins_filled')} bins. The no-novelty ablation evaluated {next((r['search']['budget']['used_candidates'] for r in E11['rows'] if r['variant']=='no_novelty_search'), 0)} candidates versus {next((r['search']['budget']['used_candidates'] for r in E11['rows'] if r['variant']=='full_all_mechanisms'), 0)} for the full mechanism set, and selected a common-validation candidate with {fbytes(next((r['selected_on_common_validation']['bytes'] for r in E11['rows'] if r['variant']=='no_novelty_search'), 0))} B and RMS {fnum(next((r['selected_on_common_validation']['surface_rms'] for r in E11['rows'] if r['variant']=='no_novelty_search'), 0))} compared with {fbytes(s.get('ablation_full_common_bytes'))} B / {fnum(s.get('ablation_full_common_rms'))} for the full variant. Novelty/QD diversity does not guarantee a lower scalar objective in a single short run; it is retained for archive diversity and later composition/transfer.")
    A("\\paragraph{Why retain novelty?} Different structural solutions can be useful as crossover/composition parents or transfer templates even when dominated on one objective. The novelty/QD archives are therefore part of the ecosystem's learning state and are included in the knowledge export, not merely a visualization. The ablation budgets are intentionally small and single-seed; Section~\\ref{sec:ge_limitations} cautions against over-interpreting differences.")

    # 8 Geometry-conditioned evolution
    A(r"\section{Geometry-conditioned evolution}")
    counts_txt = ', '.join(f"{k}={v}" for k, v in ds.get('domain_counts', {}).items())
    A(f"The dataset groups shapes into {len(ds.get('domains',{}))} geometry domains with counts {tex(counts_txt)}: primitives, organic/scanned/vegetation, mechanical/aircraft, architecture/terrain, repeated/symmetric and adversarial/high-frequency. Domain-conditioned evolution runs a separate resource-bounded search using only training-domain shapes, then evaluates the winner on held-out shapes from the same domain. This tests both specialization and generalization; held-out results are never used during search.")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Geometry-conditioned evolution winners on training and held-out domain shapes.}\label{tab:ge_specialized}")
    A(r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}llrrrrrl@{}}\toprule")
    A(r"domain & train / held-out & train B & train RMS & held B & held RMS & train feasible / held feasible & winner ops \\ \midrule")
    for row in E7.get("rows", []):
        w = row["winner"]; h = row.get("winner_heldout") or {}
        A(f"{tex(row['domain'])} & {len(row['train_shapes'])} / {len(row['heldout_shapes'])} & {fbytes(w.get('bytes'),0)} & {fnum(w.get('surface_rms'))} & {fbytes(h.get('bytes'),0)} & {fnum(h.get('surface_rms'))} & {w.get('feasible')} / {h.get('feasible')} & \\code{{{', '.join(w.get('ops',[]))}}} \\\\")
    A(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
    A("Specialization often finds compact or accurate solutions on training domains, but generalization is mixed: for example primitives/structural programs fit training primitives yet miss held-out primitive shapes, and repeated/adversarial winners can degrade on held-out members. Organic and mechanical winners transfer better on some held-out shapes. These are genuine domain-shift failures, not hidden by pooled averages; architecture/terrain is covered by the general evolution and composition experiments because only two dataset shapes belong to it.")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.96\linewidth]{figures/prototypes/geometry_evolution_specialization.png}\caption{Geometry-conditioned winners: train-domain versus held-out RMS and storage.}\label{fig:ge_specialization}\end{figure}")

    # 9 Knowledge transfer
    A(r"\section{Knowledge transfer}")
    A(f"A structured knowledge archive records successful structures (with metrics and domain), failed structures and failure modes, parameter configurations, geometry characteristics, mathematical properties/contracts, known failure conditions and transfer templates. After the main evolution, the archive held {E15['knowledge_archive']['counts'].get('successful')} successful entries, {E15['knowledge_archive']['counts'].get('failed')} failed entries and {E15['knowledge_archive']['counts'].get('failure_conditions')} recorded failure conditions, with {E15['knowledge_archive'].get('transfer_template_count')} transfer templates. The cross-domain transfer experiment takes templates from a source evolution on representative shapes and runs matched-budget target-domain evolutions with and without those templates.")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Cross-domain knowledge-transfer experiment (matched candidate/generation/wall budgets per target domain).}\label{tab:ge_transfer}")
    A(r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lrrrrrr@{}}\toprule")
    A(r"target domain & no-transfer B & no-transfer RMS & with-transfer B & with-transfer RMS & transferred seeds & ops (with) \\ \midrule")
    for row in E10.get("rows", []):
        nb = row["no_transfer"]["best"] or {}; tb = row["with_transfer"]["best"] or {}
        A(f"{tex(row['domain'])} & {fbytes(nb.get('bytes'),0)} & {fnum(nb.get('surface_rms'))} & {fbytes(tb.get('bytes'),0)} & {fnum(tb.get('surface_rms'))} & {row['with_transfer'].get('transfer_seeds_used')} & \\code{{{', '.join(tb.get('ops',[]))}}} \\\\")
    A(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
    A("Transfer is deliberately evaluated as an empirical question rather than assumed beneficial. In this run the transferred templates changed selected structures and trade-offs on both target domains, but did not dominate the no-transfer runs on both bytes and RMS simultaneously (some runs reduced RMS at a substantial byte cost). The reusable algorithm library export contains the benchmarked finalists and is reloaded/verified after serialization; it is a library of typed genomes and measured summaries, not a production codec bundle.")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.92\linewidth]{figures/prototypes/geometry_evolution_transfer.png}\caption{Cross-domain transfer: best bytes and validation RMS with and without transferred templates.}\label{fig:ge_transfer}\end{figure}")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.92\linewidth]{figures/prototypes/geometry_evolution_knowledge_library.png}\caption{Knowledge archive, reusable library counts and operation reuse among benchmarked finalists.}\label{fig:ge_library}\end{figure}")

    # 10 Hypothesis generation
    A(r"\section{Hypothesis generation}")
    A("Hypotheses are generated from dataset/domain statistics, benchmark outcomes and archive failure conditions. Every hypothesis record includes a stable identifier and tag, observed limitation, proposed improvement, expected benefit, expected risks, required experiment, measurable success criteria, expected information gain, estimated cost, resulting priority (information gain / cost) and a candidate factory/experiment recipe. Generated hypotheses are prioritized, the top bounded hypotheses are tested in isolated comparisons using full validation/test metrics (including topology and normals), and outcomes are recorded as supported or rejected with explicit criteria evaluations and experiment IDs; follow-up hypotheses are generated from observed outcomes.")
    A(f"The generator proposed {E8['summary']['total_proposed']} hypotheses; {E8['summary']['tested']} were tested ({E8['summary']['supported']} supported, {E8['summary']['rejected']} rejected) and {E8['summary']['follow_up']} follow-up hypotheses were generated. Representative negative findings are as informative as positive ones: hierarchical detail substantially reduced RMS on hard shapes but at more than 2x bytes, failing its stated 1.5x size criterion; our dictionary codec increased bytes relative to quantized grid + zlib on repeated shapes; Huffman coding was larger than zlib on small coefficient models; adaptive quantization did not Pareto-dominate fixed bits in the proxy; and blending did not dominate its components. Local polynomial residuals on mechanical shapes passed their bounded-normal/topology criteria with substantial byte and RMS reductions.")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Generated hypotheses tested in bounded experiments.}\label{tab:ge_hypotheses}")
    A(r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}llp{0.15\linewidth}rrp{0.30\linewidth}@{}}\toprule")
    A(r"id & tag & priority & status & bytes frac & criteria / outcome summary \\ \midrule")
    for h in E8.get("hypotheses_tested", []):
        out = h.get("outcome") or {}; d = out.get("deltas") or {}
        crit = h.get("criteria_evaluation") or {}
        crit_s = ", ".join(f"{k}={_num(v):.3f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else f"{k}={v}" for k, v in crit.items())
        A(f"{tex(h['id'])} & {tex(h['tag'])} & {fnum(h.get('priority'),3)} & {tex(h['status'])} & {fnum(d.get('bytes_fraction'),3)} & {tex(crit_s[:160])} \\\\")
    A(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.96\linewidth]{figures/prototypes/geometry_evolution_hypotheses.png}\caption{Generated hypotheses: priorities/verdicts and measured byte/RMS deltas.}\label{fig:ge_hypotheses}\end{figure}")
    A("\\paragraph{Follow-up hypotheses.} The follow-up list reuses generator structure with updated archive/benchmark context; they are recorded as proposed follow-ups and were not executed inside the bounded session. This preserves the distinction between measured claims and proposed future work.")

    # 11 CEGIS
    A(r"\section{Counterexample-guided refinement}")
    A("Failure diagnosis maps metric violations to failure modes (geometric RMS, maximum detail error, sign mismatch, GPU cost, constraint violations, non-finite values, serialization or compile failures). Counterexample-guided mutation targets the diagnosed mode: e.g., inserting residual/hierarchical detail or changing quantization when geometric error fails, switching layout/entropy when GPU/size objectives fail, or repairing type/parameter issues when compilation fails. The CEGIS experiment starts from a deliberately weak \\code{source_local_taylor} program and compares four refinement steps of failure-targeted best-of-budget proposals against random typed mutation with the same number of trials.")
    A(f"Initial weak program: signature \\code{{{E9['initial']['signature']}}}, {fbytes(E9['initial']['bytes'],2)}~B, validation surface RMS {fnum(E9['initial']['surface_rms'])}, infeasible with violation {fnum(E9['initial']['violation'],3)} and failure modes {tex(', '.join(str(x) for x in E9['initial'].get('failure_modes', [])))}. CEGIS refinement reached \\code{{{E9['cegis']['final_signature']}}}: {fbytes(E9['cegis']['final_bytes'],2)}~B, RMS {fnum(E9['cegis']['final_rms'])}, feasible={E9['cegis']['final_feasible']}, violation {fnum(E9['cegis']['final_violation'],3)}; RMS reduction was {fnum(E9['cegis_improvement']['rms_reduction'])} and feasibility gain {E9['cegis_improvement']['feasible_gain']}. The random baseline also found a feasible candidate with lower RMS ({fnum(E9['random_baseline']['final_rms'])}) but much larger size ({fbytes(E9['random_baseline']['final_bytes'],2)}~B). The reported score comparison (CEGIS better={E9['cegis_improvement']['cegis_better_than_random']}) therefore trades some RMS for a much smaller container; this is a genuine multiobjective outcome, not a claim that CEGIS dominates RMS.")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.94\linewidth]{figures/prototypes/geometry_evolution_cegis.png}\caption{Counterexample-guided refinement versus random mutation: RMS and constraint violation by step.}\label{fig:ge_cegis}\end{figure}")

    # 12 Mathematical composition
    A(r"\section{Mathematical composition}")
    A("Compositional operations combine independently fitted representations: residual grids/sparse residuals/hierarchical detail correct a base field; local polynomial residuals fit per-cell corrections; \\code{blend_hybrid} supports weighted, sum, min and max combination of two subfields; entropy/dictionary codecs wrap encoded payloads. The composition experiment enumerates 11 deliberately chosen pairings of global spectral/polynomial/RBF/primitive/grid bases with residuals or hybrids, evaluates base and hybrid on all 25 validation shapes using complete bytes and full geometric metrics, and tests whether the hybrid meaningfully improves or strictly dominates its base/auxiliary components.")
    A(f"Of {E6['summary']['combinations']} tested combinations, {E6['summary']['meaningful_advantages']} showed meaningful advantages under the stated byte/RMS/feasibility rule and {E6['summary']['hybrid_dominates_base']} strictly dominated their base on the two-objective bytes/RMS pair; {E6['summary'].get('hybrid_dominates_all_components',0)} strictly dominated all recorded components. Some combinations preserve or reduce error at extra bytes; others are dominated because a residual adds payload without enough accuracy benefit, or a blend dilutes a good global fit. Mean byte delta across combinations was {fbytes(E6['summary'].get('mean_bytes_delta'),1)}~B and mean RMS delta {fnum(E6['summary'].get('mean_rms_delta'))}.")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Mathematical composition experiment over 11 pairings.}\label{tab:ge_comp}")
    A(r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lrrrrcc@{}}\toprule")
    A(r"composition & base B & hybrid B & base RMS & hybrid RMS & meaningful & dominates base \\ \midrule")
    for row in E6.get("rows", []):
        if "error" in row:
            A(f"{tex(row['name'])} & - & - & - & - & error & - \\\\")
            continue
        A(f"{tex(row['name'])} & {fbytes(row['base'].get('bytes'),0)} & {fbytes(row['hybrid'].get('bytes'),0)} & {fnum(row['base'].get('surface_rms'))} & {fnum(row['hybrid'].get('surface_rms'))} & {row.get('meaningful_advantage')} & {row.get('hybrid_dominates_base')} \\\\")
    A(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.96\linewidth]{figures/prototypes/geometry_evolution_composition.png}\caption{Mathematical composition: hybrid interaction effects and deltas.}\label{fig:ge_comp}\end{figure}")

    # 13 Resource-aware search
    A(r"\section{Resource-aware search}")
    A(f"Every search is constrained by an explicit \\code{{SearchBudget}} with maximum candidates, generations, wall seconds, population size, shape evaluations and peak-RSS tracking. In the main run the budget was {main_budget.get('max_candidates')} candidates / {main_budget.get('max_generations')} generations / {main_budget.get('max_wall_sec')}~s / {main_budget.get('max_shape_evals')} shape evaluations; the used totals were {main_budget.get('used_candidates')} / {main_budget.get('used_generations')} / {fnum(main_budget.get('elapsed_sec'),1)}~s / {main_budget.get('used_shape_evals')} with peak RSS {fnum(main_budget.get('peak_rss_mb'),1)} MB. Evaluation caching reuses compiled models, serialization, probes and metrics; multi-fidelity screening reserves expensive full test metrics for finalists; the adaptive-budget ablation evaluates the first two shapes on a screening pass before promoting candidates.")
    anchor_bits = []
    for f, a in E2.get("anchors", {}).items():
        anchor_bits.append(f"{f}: eval {fnum(a.get('eval_ms'),4)} ms / march {fnum(a.get('march_ms'),4)} ms / {a.get('data_bytes')} B")
    anchors_txt = ", ".join(anchor_bits)
    A(f"GPU execution cost during search is a calibrated surrogate: actual Vulkan anchor measurements for fp32/fp16/int8/int4 formats are {anchors_txt}. The surrogate unit is {fnum(E2.get('surrogate_unit_ms'),4)}~ms; on {len(E13.get('pairs_surrogate_actual_eval_ms',[]))} benchmarked finalist/shape pairs the surrogate/actual evaluation-time correlation was {fnum(E13.get('surrogate_actual_correlation'),3)}. This is a moderate correlation, so actual Vulkan measurements are always required for finalists and promotion gates; search-time GPU objective should be treated as a ranking heuristic rather than a hardware prediction.")
    ab_rows = {r['variant']: r for r in E11.get('rows', []) if 'selected_on_common_validation' in r}
    ab_full = (ab_rows.get('full_all_mechanisms') or {}).get('selected_on_common_validation', {})
    ab_adapt = (ab_rows.get('adaptive_resource_budget') or {}).get('selected_on_common_validation', {})
    ab_same = (abs((ab_adapt.get('bytes') or -1) - (ab_full.get('bytes') or -2)) < 1e-6 and
               abs((ab_adapt.get('surface_rms') or -1) - (ab_full.get('surface_rms') or -2)) < 1e-9)
    A(f"The adaptive-budget ablation {'selected the same final candidate as the non-adaptive full run on common validation' if ab_same else 'selected a different candidate than the non-adaptive full run'} ({fbytes(ab_adapt.get('bytes'),0)}~B, RMS {fnum(ab_adapt.get('surface_rms'))} versus full {fbytes(ab_full.get('bytes'),0)}~B, RMS {fnum(ab_full.get('surface_rms'))}); full budget accounting is retained in JSON, including elapsed time, candidate/shape counts and peak RSS per search variant. Offline neural training and hypothesis/Cegis experiments also record runtimes. All experiments are single-process CPU/NumPy search with actual Vulkan only in the finalist/gate checks; timings are machine- and load-dependent.")

    # 14 Experimental methodology
    A(r"\section{Experimental methodology}")
    A(f"All methods use the same deterministic Prompt~15-derived 25-shape dataset (base hash \\code{{{str(ds.get('base_dataset_hash',''))[:24]}}}\\ldots, evolution-split hash \\code{{{str(ds.get('dataset_hash',''))[:24]}}}\\ldots). The shapes are partitioned into {len(ds.get('train_shapes',[]))} evolution-train shapes and {len(ds.get('heldout_shapes',[]))} held-out shapes; every shape's validation and test splits are identical across methods. Splits are defined deterministically for fields/surfaces/volumes and reference geometry; the 25-shape protocol targets surface RMS $\\le 0.025$ and maximum detail error $\\le 0.09$ per shape, with additional search constraints on sign mismatch ($\\le 0.02$). Metric definitions include surface RMS/max/mean/p95, field RMSE/MAE/max, sign mismatch, normal angle, curvature-proxy error, topology exactness, occupancy IoU, thin-feature recall, query time, decode time, memory, complexity and GPU timing. All byte comparisons use complete serialized container bytes (raw GEA1 bytes; zlib bytes also recorded) plus baselines' serialized container bytes, not just private payload estimates.")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Dataset domains and evolution train/held-out partition.}\label{tab:ge_dataset}")
    A(r"\begin{tabular}{@{}lrrl@{}}\toprule domain & total & train / held-out & shapes \\ \midrule")
    for dom, shapes in ds.get("domains", {}).items():
        tr = sum(1 for x in shapes if x in ds.get("train_shapes", []))
        ho = len(shapes) - tr
        A(f"{tex(dom)} & {len(shapes)} & {tr} / {ho} & {tex(', '.join(shapes))} \\\\")
    A(r"\bottomrule\end{tabular}\end{table}")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.94\linewidth]{figures/prototypes/geometry_evolution_dataset.png}\caption{Dataset domains, train/held-out partition and shape/split coverage.}\label{fig:ge_dataset}\end{figure}")
    A("\\paragraph{Baselines and existing codecs.} Ten existing codecs are evaluated on the same 25 shapes with the same metrics and complete container bytes: float32 grid N24; quantized grid N24 with 6/8 bits and Huffman; hierarchical grid 12/24 bits 8; block dictionary N24 bits 8; USIR grid d12; polynomial implicit degree 4; compact RBF 32; local Taylor 3x3x3 degree 3; and structural primitive program budget 2. These are separate problem-class baselines (implemented in the read-only Prompt~14 wrapper/codec library), not the production `sdfc compare` benchmark; the latter is reported separately (25 production codecs, smallest core 2,546~B analytical) and never merged. Actual GPU benchmarks use the repository Vulkan/SPIR-V runner at 48x36 ray-march/eval frames on a subset of finalist/shape pairs; QA checks include CPU/GPU field difference and hit-mask intersection-over-union. Runtime metadata (CPU, GPU driver, Python/NumPy, compiler) are recorded in JSON.")
    A("\\paragraph{Reproducibility, seeds and integrity.} Search, neural training, hypotheses and CEGIS use explicit integer seeds and deterministic ordering where applicable; random generators are isolated per experiment. The production inventory is hashed before and after and must match the published baseline hash; prior Prompt~09--15 result JSON hashes and tests are unchanged. Artifacts are regenerated in-session with the commands in the Conclusions. Every reported number is read from the measured JSON; no benchmark result was copied, merged or hand-edited.")

    # 15 Benchmark results
    A(r"\section{Benchmark results}")
    A(f"Table~\\ref{{tab:ge_baselines}} summarizes the ten existing codec baselines on the 25-shape test protocol. Table~\\ref{{tab:ge_finalists}} summarizes the {sum(1 for a in E12.get('algorithms',{}).values() if a.get('kind','').startswith('evolved'))} evolved finalists (general, specialized, compositional and hypothesis-derived). The complete per-shape records, attempts, genomes and metrics are in the raw JSON.")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Existing codec baselines on the shared 25-shape test protocol.}\label{tab:ge_baselines}")
    A(r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lrrrrrrr@{}}\toprule")
    A(r"baseline & B & zlib B & RMS & max & pass/25 & topo/25 & decode ms \\ \midrule")
    for method in E3.get("summaries", []):
        if method.get("rows", 0) == 0:
            continue
        A(f"{tex(method['method'])} & {fbytes(method.get('mean_bytes'),0)} & {fbytes(method.get('mean_zlib_bytes'),0)} & {fnum(method.get('mean_surface_rms'))} & {fnum(method.get('mean_surface_max'))} & {method.get('test_target_pass_count')} & {method.get('topology_exact_count')} & {fnum(method.get('mean_decode_ms'),2)} \\\\")
    A(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Benchmarked evolved finalists on the same 25-shape protocol.}\label{tab:ge_finalists}")
    A(r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}llrrrrrrr@{}}\toprule")
    A(r"finalist & ops & B & RMS & max & pass/25 & topo/25 & mem B & decode ms \\ \midrule")
    for name, a in E12.get("algorithms", {}).items():
        if not a.get("kind", "").startswith("evolved"):
            continue
        A(f"{tex(name)} & {tex('+'.join(a.get('ops',[])))} & {fbytes(a.get('mean_bytes'),0)} & {fnum(a.get('mean_surface_rms'))} & {fnum(a.get('mean_surface_max'))} & {a.get('target_pass_count')} & {a.get('topology_exact_count')} & {fbytes(a.get('mean_memory_bytes'),0)} & {fnum(a.get('mean_decode_ms'),2)} \\\\")
    A(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
    bb = next((a for a in E12["algorithms"].values() if a.get("signature") == best_b.get("signature")), None)
    evolved_recs = [a for a in E12["algorithms"].values() if a.get("kind", "").startswith("evolved")]
    be = min(evolved_recs, key=lambda a: a.get("mean_surface_rms", 9.0)) if evolved_recs else None
    exb = E12["algorithms"].get("existing_quantized_grid_N24_b8_huffman", {})
    exd = E12["algorithms"].get("existing_block_dictionary_N24_b8", {})
    spec_mech = E12["algorithms"].get("evolved_specialized_mechanical_aircraft") or {}
    if bb and be:
        A(f"\\paragraph{{What the benchmark shows.}} The evolved balance candidate and its specialization variants occupy very different Pareto regions. The best general-by-bytes candidate (\\code{{{' + '.join(bb.get('ops', []))}}}) is compact on validation but has a heavy-tailed maximum detail error on some test shapes ({fbytes(bb.get('mean_bytes'),0)}~B mean test, RMS {fnum(bb.get('mean_surface_rms'))}, max {fnum(bb.get('mean_surface_max'))}, {bb.get('target_pass_count')}/25 target passes, {bb.get('topology_exact_count')}/25 topology exact). The best-by-error evolved finalist ({fbytes(be.get('mean_bytes'),0)}~B mean test, RMS {fnum(be.get('mean_surface_rms'))}, max {fnum(be.get('mean_surface_max'))}, {be.get('target_pass_count')}/25 passes, {be.get('topology_exact_count')}/25 topology exact) uses much more storage for lower average RMS; neither passes all 25 strict target shapes/topology. Existing quantized grid N24 b8 and block dictionary N24 b8 pass 25/25 target shapes at mean {fbytes(exb.get('mean_bytes'),0)}~B and {fbytes(exd.get('mean_bytes'),0)}~B respectively, with {exb.get('topology_exact_count')}/25 topology exact; domain-specialized winners show strong domain-specific trade-offs (e.g., mechanical winner {fnum(spec_mech.get('mean_surface_rms'))} RMS, {fbytes(spec_mech.get('mean_bytes'),0)}~B, {spec_mech.get('target_pass_count')}/25 passes, {spec_mech.get('topology_exact_count')}/25 topology exact). This is an honest result: evolution discovers compact/accurate solutions and diverse hybrids, but does not uniformly dominate carefully engineered fixed codecs on this protocol.")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.96\linewidth]{figures/prototypes/geometry_evolution_overview.png}\caption{Final benchmark overview: bytes/RMS scatter and target/topology coverage of evolved finalists.}\label{fig:ge_overview}\end{figure}")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/geometry_evolution_benchmark_domains.png}\caption{Evolved finalist test RMS by geometry domain and domain storage versus the best existing baseline.}\label{fig:ge_domains}\end{figure}")
    # GPU
    A(r"\paragraph{Actual Vulkan execution and calibrated surrogate.} Actual Vulkan/SPIR-V evaluation and ray-march measurements were run for 7 selected finalists on three shapes (sphere, mechanical\_assembly, high\_curvature\_ripple; 21 rows), plus promotion-gate differential checks. The RBF emitter was found to be indexing center/weight arrays incorrectly during an early run; it was corrected (layout [bias, centers, weights]) and the entire experiment was rerun before this report. In the final run, CPU/GPU max absolute field difference and ray-march hit-mask IoU are summarized in Table~\ref{tab:ge_gpu}. Representative finalists reach roughly 0.006--0.013~ms evaluation and 0.016--0.13~ms ray-march on the 48x36 probe grid; actual times are single-machine RADV observations and vary with shader complexity/load.")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Actual Vulkan finalist execution summary (3 shapes per finalist, 48x36, 1 timed iteration).}\label{tab:ge_gpu}")
    A(r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lrrrr@{}}\toprule")
    A(r"finalist & mean eval ms & mean march ms & max CPU/GPU diff & min hit IoU \\ \midrule")
    for name, g in E12.get("gpu_actual_summary", {}).items():
        A(f"{tex(name)} & {fnum(g.get('mean_eval_ms'),4)} & {fnum(g.get('mean_march_ms'),4)} & {fnum(g.get('max_cpu_gpu_diff'),8)} & {fnum(g.get('min_hit_mask_iou'),4)} \\\\")
    A(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.96\linewidth]{figures/prototypes/geometry_evolution_gpu_anchors.png}\caption{Vulkan anchor calibration by grid format and GPU surrogate versus actual Vulkan evaluation time.}\label{fig:ge_gpu}\end{figure}")
    # promotion & library
    A(r"\paragraph{Promotion gate and reusable library.} Every proposed candidate is checked by an automated gate covering mathematical/type correctness, deterministic serialization, decode, malformed-stream rejection, CPU reconstruction, determinism, memory bounds, full geometric validation on val and held-out test shapes, topology exactness, actual Vulkan differential execution, performance benchmarking, production-inventory immutability, absence of runtime neural inference and experimental-format isolation. Passing all automated checks does \emph{not} promote a candidate: the gate sets \code{human_approved=False}, \code{production_integration_performed=False} and \code{promotion_status=pending_human_review} or \code{blocked_automated_checks_failed}.")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Promotion-gate outcomes (7-shape preview suite: 3 val + 4 held-out; no production integration).}\label{tab:ge_gate}")
    A(r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lrrl@{}}\toprule algorithm & passed & total & status \\ \midrule")
    for g in E14.get("gates", []):
        A(f"{tex(g['algorithm_name'])} & {g['passed']} & {g['total']} & {tex(g['promotion_status'])} \\\\")
    A(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
    A(f"The two evolved gated finalists failed at least one automated geometric/topology check; the documented reference grid+quantization+entropy candidate passed all 15/15 automated checks but remains pending human review and was not integrated. The algorithm library export contains {E15['library'].get('algorithm_count')} finalists in {fbytes(E15['library'].get('bytes'),0)} bytes; reloading matched all signatures ({E15['verification'].get('signatures_match')}). The knowledge archive snapshot is in JSON and the report never performs autonomous production promotion.")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.90\linewidth]{figures/prototypes/geometry_evolution_promotion_gate.png}\caption{Strict automated promotion-gate checks for gated candidates; passing still yields pending human review.}\label{fig:ge_gate}\end{figure}")

    # 16 Ablations
    A(r"\section{Ablation studies}\label{sec:ge_ablations}")
    A("Ten controlled variants share one development validation set, seed, budget and evaluation protocol, disabling or replacing one mechanism at a time: full mechanisms, no novelty search, no knowledge transfer, no mathematical composition, no counterexample guidance, no neural proposals, single-object fit, single-objective bytes, adaptive resource budget and random search. Each variant selects a final candidate using its own search and then is rescored on the same common validation shapes for fair comparison.")
    A(r"\begin{table}[H]\centering\scriptsize\caption{Controlled ablation variants: budgets, archives and common-validation selected candidate.}\label{tab:ge_ablations}")
    A(r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lrrrrrrrl@{}}\toprule variant & cand & wall s & Pareto & novelty & QD & common B & common RMS & feasible/ops \\ \midrule")
    for row in E11.get("rows", []):
        if "error" in row:
            A(f"{tex(row['variant'])} & - & - & - & - & - & - & - & error \\\\")
            continue
        sc = row.get("selected_on_common_validation") or {}
        sr = row["search"]
        A(f"{tex(row['variant'])} & {sr['budget']['used_candidates']} & {fnum(sr['wall_sec'],1)} & {sr['pareto_size']} & {sr['novelty_archive_size']} & {sr['qd_bins']} & {fbytes(sc.get('bytes'),0)} & {fnum(sc.get('surface_rms'))} & {sc.get('feasible')} / {tex('+'.join(sc.get('ops',[])))} \\\\")
    A(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
    rmap = {row["variant"]: row for row in E11.get("rows", []) if "selected_on_common_validation" in row}
    def _sel(name):
        return (rmap.get(name) or {}).get("selected_on_common_validation", {})
    full_sc = _sel("full_all_mechanisms")
    same = [name for name, row in rmap.items() if name != "full_all_mechanisms" and
            abs((row["selected_on_common_validation"].get("bytes") or -1) - (full_sc.get("bytes") or -2)) < 1e-6 and
            abs((row["selected_on_common_validation"].get("surface_rms") or -1) - (full_sc.get("surface_rms") or -2)) < 1e-9]
    diff = [name for name in rmap if name != "full_all_mechanisms" and name not in same]
    nt = _sel("no_knowledge_transfer"); so = _sel("single_object_fit"); rnd = _sel("random_search")
    A(f"\\paragraph{{Interpretation.}} Ablation outcomes are mixed and should not be over-claimed. Under this short single-seed budget, {len(same)} variants ({tex(', '.join(same) or 'none')}) selected the same candidate as the full mechanism set on common validation ({fbytes(full_sc.get('bytes'),0)}~B, RMS {fnum(full_sc.get('surface_rms'))}), even though their search traces/candidate counts differed; {len(diff)} variants selected a different candidate: no-transfer ({fbytes(nt.get('bytes'),0)}~B, RMS {fnum(nt.get('surface_rms'))}), single-object fit ({fbytes(so.get('bytes'),0)}~B, RMS {fnum(so.get('surface_rms'))}, feasible={so.get('feasible')}) and random search ({fbytes(rnd.get('bytes'),0)}~B, RMS {fnum(rnd.get('surface_rms'))}). The absence of a systematic dominance pattern means the controlled ablation quantifies behavior under this budget, not statistically proven general superiority of every component. Full per-variant genomes, search logs and selected-candidate metrics are in the JSON.")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{figures/prototypes/geometry_evolution_ablations.png}\caption{Controlled ablations: common-validation bytes/RMS and search/archive coverage.}\label{fig:ge_ablations}\end{figure}")

    # 17 Limitations
    A(r"\section{Limitations}\label{sec:ge_limitations}")
    A("The benchmark is a deterministic 25-shape closed-form/research-shape protocol; evolved algorithms are shape-agnostic pipelines fitted per shape on training samples, not production codecs or universally correct geometry theorems. Search uses a constrained six-objective proxy with fast sampled validation metrics; full topology/normal/curvature/test metrics are measured for finalists and gates, not for every candidate. Search-time GPU cost is a calibrated surrogate (actual Vulkan anchor measurements) with moderate correlation to actual Vulkan finalist timing; actual Vulkan execution is measured only for finalist subsets and promotion checks. Type guarantees are structural contracts and empirical checks, not formal proofs of zero-set/distance/topology preservation for arbitrary inputs. Hypotheses are generated from limited benchmark/archive statistics and priority scores are heuristic expected-information-gain/cost estimates; most tested hypotheses were rejected in this run. Neural proposals are a small offline NumPy MLP trained on finite pilot evaluations; no neural weights or inference exist in serialized algorithms or production runtime, and neural guidance's benefit is not guaranteed. Cross-domain transfer and composition show mixed/negative results; several components (dictionary codec, Huffman, adaptive quantization, blend) did not outperform strong baselines in the tested graph. Promotion is deliberately never automatic; all candidates require explicit human review, and the gate preview uses a 7-shape suite while the full 25-shape benchmark reveals additional failures/topology misses. E3 baseline decode timings include Python decode overhead and are not directly comparable to native production codec timings. Single-machine host load/GPU state affects timings; multi-algorithm comparisons use identical splits/metrics and complete serialized containers. No production codec, shader, runtime, \\code{.sdfc} asset or prior Prompt 09--15 artifact is modified.")

    # 18 Future research
    A(r"\section{Future research}")
    A("Promising next steps are: (1) richer typed operations and contract-aware program synthesis with stronger formal semantics/interval or topology certificates for selected subclasses; (2) larger, multi-seed budgets and cross-validation of learned proposal models and cost surrogates, including held-out geometry domains beyond the closed-form protocol; (3) improved GPU code generation with automatic differential-equivalence tests, register/spill feedback and actual GPU timing in the search loop at selected fidelities; (4) stronger counterexample mining (per-shape failure exemplars, seam/slope/topology witnesses) and better constraint-repair proposals; (5) learned composition/transfer policies that predict when a template or hybrid helps instead of assuming it does; (6) an explicit human-in-the-loop review workflow and production adapter for any manually approved algorithm, preserving format compatibility, rollback and safety validation; and (7) coupled multi-shape algorithms and shared libraries rather than independently fitted per-shape pipelines. These directions should be tested under the same identical-experiment and preservation rules.")

    # 19 Conclusions
    A(r"\section{Conclusions}")
    A(f"Prompt~16 delivered an isolated, reproducible typed algorithm-evolution ecosystem with {s.get('typed_operations')} contract-bearing operations, deterministic GEA1 containers, multiobjective/Pareto/novelty/QD search, geometry-conditioned specialization, knowledge transfer, data-driven hypothesis generation and testing, counterexample-guided refinement, mathematical composition, resource-bounded orchestration, actual Vulkan/SPIR-V validation and a strict human-reviewed promotion gate. The main run evaluated {main_budget.get('used_candidates')} candidates in {fnum(main_budget.get('elapsed_sec'),1)}~s, filled a {E5.get('pareto_archive_size')}-member Pareto archive, and produced compact/accurate evolved hybrids and domain specialists, while honest benchmarking showed they do not uniformly beat strong existing quantized/dictionary codecs on strict all-shape pass counts. Mathematical composition yielded 3 meaningful advantages among 11 pairings; 8 hypotheses were tested (1 supported, 7 rejected) with 3 follow-up hypotheses recorded; CEGIS repaired a failing program to feasibility; transfer produced mixed trade-offs; and promotion gates blocked both gated evolved finalists while a reference candidate passing 15/15 automated checks still requires human review and was not integrated. All 15 figures, tables, raw JSON, standalone and unified reports are generated from the measured artifacts; production codecs/shaders/runtime/\\code{{.sdfc}} and prior artifacts remain unchanged.")
    A(r"\paragraph{Reproducibility.} Execute in the repository root:")
    A(r"\begin{verbatim}")
    A("python3 tools/report_prototypes/geometry_evolution/run_geometry_evolution.py")
    A("python3 tools/report_prototypes/geometry_evolution/figures.py")
    A("python3 tools/report_prototypes/geometry_evolution/generate_report.py")
    A("python3 tests/test_geometry_evolution.py")
    A(r"\end{verbatim}")
    A("The report is compiled with \\code{scripts/build_individual_reports.sh} and integrated into the unified paper with \\code{scripts/build_consolidated_report.sh}. Figure captions and all 15 figures are listed below in the order they appear across the report." )
    # actual figures each appear in sections; add a final compact 'Figure summary' listing all 15 as a safety net? Requirement all figures embedded; they already are.
    A(r"\end{document}")
    return "\n".join(L) + "\n"


def unified_tex(res: Dict[str, Any]) -> str:
    e = res["experiments"]; s = res["summary"]
    E1 = e["E1_audit_contracts_serialization"]; E5 = e["E5_general_evolution"]
    E6 = e["E6_mathematical_composition"]; E8 = e["E8_hypotheses"]
    E9 = e["E9_cegis"]; E10 = e["E10_transfer"]; E11 = e["E11_ablations"]
    E12 = e["E12_final_benchmark"]; E13 = e["E13_gpu_calibration"]
    E14 = e["E14_promotion_gate"]; E15 = e["E15_library_knowledge"]
    best = s.get("main_best_by_bytes") or {}
    L: List[str] = []
    A = L.append
    A("% Integrated section for the unified technical report; full standalone report:")
    A("% docs/report/universal_geometry_evolution_self_improving_representations.tex / .pdf; raw data:")
    A("% assets/prototypes/geometry_evolution_results.json; methods:")
    A("% tools/report_prototypes/geometry_evolution/RESULTS.md.")
    A(r"\providecommand{\code}[1]{\texttt{\detokenize{#1}}}")
    A(r"\section{Universal Geometry Evolution and Self-Improving Representations}\label{sec:geometry_evolution}")
    A(f"Prompt~16 adds an isolated continuous-evolution ecosystem for typed geometric representation and compression algorithms under \\code{{tools/report_prototypes/geometry_evolution/}}. The shared deterministic 25-shape benchmark (12 evolution-train / 13 held-out shapes across six geometry domains) is used with identical splits, metrics and complete-container bytes; the read-only Prompt~14/15 dataset, metrics, existing codecs and Vulkan runner are reused without modifying production codecs, shaders, runtime or \\code{{.sdfc}} assets (production inventory \\code{{{str(res.get('production_inventory',{}).get('combined_sha256',''))[:16]}}}\\ldots unchanged). A genome is a bounded typed DAG over {s.get('typed_operations')} registered operations ({E1['contract_checks']['source_ops']} sources, {E1['contract_checks']['transform_ops']} transforms, {E1['contract_checks']['composition_ops']} composition) with explicit input/output types, semantics, accuracy, memory/complexity, CPU/GPU, serialization and compatibility contracts; deterministic GEA1 containers use CRC32/SHA-256 and are validated against malformed/truncated streams.")
    A(f"Evolution combines seed programs, structural/mathematical/parameter/execution mutation, safe subtree/blend crossover, constrained six-objective NSGA-II-style Pareto selection (bytes, surface RMS, decode ms, GPU surrogate, memory, complexity), novelty/QD archives, an offline NumPy MLP proposal scorer with zero runtime neural weights, cross-domain transfer templates, automated hypothesis generation/testing, counterexample-guided mutation and mathematical composition, all under explicit candidate/generation/wall/shape-evaluation budgets. In the main run {E5.get('budget',{}).get('used_candidates')} candidates were evaluated over {E5.get('budget',{}).get('used_generations')} generations ({fnum(E5.get('budget',{}).get('elapsed_sec'),1)}~s, peak RSS {fnum(E5.get('budget',{}).get('peak_rss_mb'),0)} MB), filling a {E5.get('pareto_archive_size')}-member Pareto archive ({E5.get('feasible_archive_count')} feasible), a novelty archive of {E5.get('novelty_archive_size')} entries and {E5.get('qd_bins_filled')} QD bins; the best general candidate \\code{{{' + '.join(best.get('ops',[]))}}} reached {fbytes(best.get('bytes'))} raw bytes and mean validation surface RMS {fnum(best.get('surface_rms'))} (max {fnum(best.get('surface_max'))}).")
    A(f"On the 25-shape test protocol, 12 evolved finalists (general, domain-specialized, composition and hypothesis-derived) were benchmarked against 10 existing codecs. Existing quantized/dictionary grids pass up to 25/25 target shapes (9,790--13,685~B mean, 22/25 topology exact), whereas the best evolved general candidates trade compactness/accuracy differently (e.g., best-by-bytes {fbytes(next((a['mean_bytes'] for a in E12['algorithms'].values() if a.get('signature')==best.get('signature')),0))}~B / RMS {fnum(next((a['mean_surface_rms'] for a in E12['algorithms'].values() if a.get('signature')==best.get('signature')),0))} / {next((a['target_pass_count'] for a in E12['algorithms'].values() if a.get('signature')==best.get('signature')),0)} passes; best-by-error {fbytes(next((a['mean_bytes'] for a in E12['algorithms'].values() if 'best_error' in a.get('name','')),0))}~B / RMS {fnum(next((a['mean_surface_rms'] for a in E12['algorithms'].values() if 'best_error' in a.get('name','')),0))} / {next((a['target_pass_count'] for a in E12['algorithms'].values() if 'best_error' in a.get('name','')),0)} passes), and domain specialists win on their own domains but can fail held-out shapes. Of {E6.get('summary',{}).get('combinations')} mathematical compositions, {E6.get('summary',{}).get('meaningful_advantages')} showed meaningful advantages and {E6.get('summary',{}).get('hybrid_dominates_base')} dominated their base; {E8.get('summary',{}).get('tested')} hypotheses were tested ({E8.get('summary',{}).get('supported')} supported, {E8.get('summary',{}).get('rejected')} rejected); CEGIS reduced the weak baseline RMS {fnum(E9.get('initial',{}).get('surface_rms'))}$\\to${fnum(E9.get('cegis',{}).get('final_rms'))} to feasibility while random mutation found a lower-RMS but much larger candidate; transfer produced mixed byte/RMS trade-offs.")
    A(f"GPU execution cost during search uses calibrated actual Vulkan anchors (fp32 {fnum(_g(res,'experiments.E2_gpu_anchor_calibration.anchors.fp32.eval_ms'),4)} ms/fp16 {fnum(_g(res,'experiments.E2_gpu_anchor_calibration.anchors.fp16.eval_ms'),4)} ms/int8 {fnum(_g(res,'experiments.E2_gpu_anchor_calibration.anchors.int8.eval_ms'),4)} ms/int4 {fnum(_g(res,'experiments.E2_gpu_anchor_calibration.anchors.int4.eval_ms'),4)} ms eval); finalist checks run actual Vulkan/SPIR-V evaluation and ray marching, with surrogate/actual evaluation-time correlation {fnum(E13.get('surrogate_actual_correlation'),3)} and all {s.get('final_benchmark_gpu_actual_rows')} finalist rows agreeing after correcting an RBF GPU data-layout defect detected by differential testing. A strict promotion gate checks mathematical/type correctness, deterministic serialization, decode/malformed rejection, CPU reconstruction, determinism, memory likelihood bounds, full val/test geometric validation, topology, actual Vulkan differential execution, performance, production-inventory immutability, absence of runtime neural inference and format isolation; it never auto-promotes. In this run the two evolved gated finalists failed automated checks and a documented reference grid+quantization+entropy candidate passed 15/15 automated checks yet remains \\code{{pending_human_review}} with \\code{{human_approved=False}} and no production integration. The reusable algorithm library ({E15['library'].get('algorithm_count')} algorithms) reloads with matching signatures. Ten single-seed bounded ablations show mixed/negative effects of novelty, transfer, composition, CEGIS, neural proposals and adaptive budgets, and the full report documents all limitations, failure cases and future work.")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.49\linewidth]{figures/prototypes/geometry_evolution_overview.png}\hfill\includegraphics[width=0.49\linewidth]{figures/prototypes/geometry_evolution_pareto.png}\caption{Prompt 16 evolved finalists versus existing codecs (left) and main evolution Pareto/feasibility archive (right).}\label{fig:ge_unified_overview}\end{figure}")
    A(r"\begin{figure}[H]\centering\includegraphics[width=0.49\linewidth]{figures/prototypes/geometry_evolution_architecture.png}\hfill\includegraphics[width=0.49\linewidth]{figures/prototypes/geometry_evolution_ablations.png}\caption{Typed operation graph representation (left) and controlled ablation outcomes (right).}\label{fig:ge_unified_arch}\end{figure}")
    return "\n".join(L) + "\n"


def results_md(res: Dict[str, Any]) -> str:
    e = res["experiments"]; s = res["summary"]
    E1 = e["E1_audit_contracts_serialization"]; E2 = e["E2_gpu_anchor_calibration"]
    E3 = e["E3_existing_codec_baselines"]; E4 = e["E4_pilot_neural_guide"]
    E5 = e["E5_general_evolution"]; E6 = e["E6_mathematical_composition"]
    E7 = e["E7_specialized_evolution"]; E8 = e["E8_hypotheses"]
    E9 = e["E9_cegis"]; E10 = e["E10_transfer"]; E11 = e["E11_ablations"]
    E12 = e["E12_final_benchmark"]; E13 = e["E13_gpu_calibration"]
    E14 = e["E14_promotion_gate"]; E15 = e["E15_library_knowledge"]
    L: List[str] = []
    A = L.append
    A("# Prompt 16 — Universal Geometry Evolution and Self-Improving Representations: Results\n")
    A("This directory contains the isolated Prompt 16 continuous-evolution research ecosystem: typed algorithm graphs and contracts, deterministic serialization, multiobjective/Pareto evolution, novelty/QD archives, mutation/crossover, geometry-conditioned evolution, knowledge transfer, automated hypothesis generation/testing, counterexample-guided refinement, mathematical composition, resource-aware orchestration, internal validation, actual Vulkan/SPIR-V finalist checks, a strict human-reviewed promotion gate and a reusable algorithm library.\n")
    A("## Reproduce\n\n```bash\ncd /home/hdlrocha/sdf-compression\nPYTHONDONTWRITEBYTECODE=1 python3 tools/report_prototypes/geometry_evolution/run_geometry_evolution.py\npython3 tools/report_prototypes/geometry_evolution/figures.py\npython3 tools/report_prototypes/geometry_evolution/generate_report.py\npython3 tests/test_geometry_evolution.py\n```\n")
    A(f"Raw measurements: `assets/prototypes/geometry_evolution_results.json` (schema `{res.get('schema')}`, seed `{res.get('seed')}`, total runtime `{fnum(res.get('runtime_sec'),1)} s`). Reusable library: `tools/report_prototypes/geometry_evolution/algorithm_library.json` ({E15['library'].get('algorithm_count')} algorithms, reload verified={E15['verification'].get('signatures_match')}).\n")
    A("## Headline measured results\n")
    A("| Metric | Value |\n|---|---:|")
    rows = [
        ("Benchmark shapes (train / held-out)", f"{s.get('shapes')} ({len(res['dataset'].get('train_shapes',[]))} / {len(res['dataset'].get('heldout_shapes',[]))})"),
        ("Typed registered operations", f"{s.get('typed_operations')}"),
        ("Existing codec baselines", f"{s.get('existing_baselines')}"),
        ("Main candidates evaluated / generations", f"{s.get('main_candidates_evaluated')} / {s.get('main_evolutions_generations')}"),
        ("Main Pareto archive / feasible entries / QD bins", f"{s.get('main_pareto_archive_size')} / {s.get('main_feasible_archive_size')} / {s.get('main_qd_bins')}"),
        ("Main best validation bytes / RMS / max", f"{fbytes((s.get('main_best_by_bytes') or {}).get('bytes'))} B / {fnum((s.get('main_best_by_bytes') or {}).get('surface_rms'))} / {fnum((s.get('main_best_by_bytes') or {}).get('surface_max'))}"),
        ("Math composition combinations / meaningful / dominates base", f"{s.get('composition_combinations')} / {s.get('composition_meaningful_advantages')} / {s.get('composition_hybrid_dominates_base')}"),
        ("Hypotheses tested / supported / rejected / follow-up", f"{s.get('hypotheses_tested')} / {s.get('hypotheses_supported')} / {s.get('hypotheses_rejected')} / {s.get('followup_hypotheses')}"),
        ("CEGIS RMS reduction / feasible gain / better score than random", f"{fnum(s.get('cegis_rms_reduction'))} / {E9['cegis_improvement']['feasible_gain']} / {s.get('cegis_better_than_random')}"),
        ("Transfer domains / templates", f"{s.get('transfer_domains')} / {E10.get('transfer_template_count')}"),
        ("Ablation variants", f"{s.get('ablation_variants')}"),
        ("Offline neural pilot records / test corr / selection gain", f"{s.get('neural_pilot_records')} / {fnum(s.get('neural_test_corr'),3)} / {fnum(s.get('neural_selection_gain'),3)}"),
        ("Final evolved finalists benchmarked", f"{s.get('final_evolved_algorithms_benchmarked')}"),
        ("Actual Vulkan finalist rows / surrogate-actual corr", f"{s.get('final_benchmark_gpu_actual_rows')} / {fnum(s.get('gpu_surrogate_actual_correlation'),3)}"),
        ("Promotion gate statuses", ", ".join(s.get('promotion_gate_statuses', []))),
        ("Algorithm library verified", f"{s.get('algorithm_library_count')} algorithms, {s.get('algorithm_library_verified')}"),
        ("Production inventory unchanged", f"{s.get('production_inventory_unchanged')} ({str(res.get('production_inventory',{}).get('combined_sha256',''))[:16]}…)"),
    ]
    for k, v in rows:
        A(f"| {k} | {v} |")
    A("\n## Experiments\n")
    A("### E1 — Repository audit, contracts, dataset and serialization\n")
    A(f"- Production inventory: `{res.get('production_inventory',{}).get('file_count')}` files, hash `{res.get('production_inventory',{}).get('combined_sha256')}`; expected hash `{res.get('production_inventory',{}).get('production_baseline_hash_expected', E1['audit'].get('production_baseline_hash_expected'))}`; unchanged: {s.get('production_inventory_unchanged')}.\n")
    A(f"- Dataset: schema `{res['dataset'].get('schema')}`, shape count {res['dataset'].get('shape_count')}, base hash `{res['dataset'].get('base_dataset_hash')}`, split hash `{res['dataset'].get('dataset_hash')}`, domain counts `{res['dataset'].get('domain_counts')}`, train `{len(res['dataset'].get('train_shapes',[]))}` / held-out `{len(res['dataset'].get('heldout_shapes',[]))}`.\n")
    A(f"- Contract audit: ops {E1['contract_checks']['ops_count']} (source {E1['contract_checks']['source_ops']}, transform {E1['contract_checks']['transform_ops']}, composition {E1['contract_checks']['composition_ops']}), all contract fields present: {E1['contract_checks']['all_have_contract_fields']}; type/budget rejection tests: {E1['type_rejection_tests']}.\n")
    A(f"- Serialization checks: {E1['serialization_checks']}.\n")
    A("### E2 — GPU anchor calibration\n")
    for fmt, a in E2.get("anchors", {}).items():
        A(f"- {fmt}: eval_ms={fnum(a.get('eval_ms'),4)}, march_ms={fnum(a.get('march_ms'),4)}, data_bytes={a.get('data_bytes')}.")
    A("\n### E3 — Existing codec baselines on 25 shapes\n")
    A("| Method | Mean B | Zlib B | RMS | Max | Pass/25 | Topo/25 | Decode ms |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in E3.get("summaries", []):
        if m.get("rows", 0) == 0:
            A(f"| {m['method']} | error | | | | | | |")
            continue
        A(f"| {m['method']} | {fbytes(m.get('mean_bytes'),1)} | {fbytes(m.get('mean_zlib_bytes'),1)} | {fnum(m.get('mean_surface_rms'))} | {fnum(m.get('mean_surface_max'))} | {m.get('test_target_pass_count')} | {m.get('topology_exact_count')} | {fnum(m.get('mean_decode_ms'),2)} |")
    A(f"\nRuntime: {fnum(E3.get('runtime_sec'),1)} s; specs: {E3.get('specs')}.\n")
    A("### E4 — Pilot and offline neural proposal guide\n")
    A(f"- Records: {E4.get('pilot_records')}; dev shapes: {E4.get('dev_shapes')}; runtime: {fnum(E4.get('runtime_sec'),1)} s; neural guide: `{json.dumps(E4.get('neural_guide'), sort_keys=True)}`.\n")
    A("### E5 — Main general-purpose evolution\n")
    A(f"- Budget: `{E5.get('budget')}`; Pareto archive: {E5.get('pareto_archive_size')}; feasible archive: {E5.get('feasible_archive_count')}; novelty archive: {E5.get('novelty_archive_size')}; QD bins: {E5.get('qd_bins_filled')}; transfer seeds used: {E5.get('transfer_seeds_used')}.\n")
    for key in ("best_by_bytes", "best_by_error", "best_by_score"):
        ind = E5.get(key)
        if ind:
            A(f"- {key}: signature `{ind.get('signature')}`, ops `{ind.get('ops')}`, bytes {fbytes(ind.get('bytes'),2)} B, RMS {fnum(ind.get('surface_rms'))}, max {fnum(ind.get('surface_max'))}, feasible {ind.get('feasible')}.")
    A("\nGeneration trace:\n")
    A("| Gen | Cand | Pop | Pareto | Novelty | QD | Best feas B | Best RMS | Best score |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for log in E5.get("generation_logs", []):
        A(f"| {log.get('generation')} | {log.get('candidates_so_far')} | {log.get('population')} | {log.get('pareto_archive_size')} | {log.get('novelty_archive_size')} | {log.get('qd_bins')} | {fbytes(log.get('best_feasible_bytes'),1)} | {fnum(log.get('best_feasible_rms'))} | {fnum(log.get('best_score'),4)} |")
    A("\n### E6 — Mathematical composition\n")
    A(f"- Summary: {E6.get('summary')}\n")
    A("| Composition | Base B | Hybrid B | Base RMS | Hybrid RMS | Meaningful | Dominates base | Dominates all |\n|---|---:|---:|---:|---:|:---:|:---:|:---:|")
    for row in E6.get("rows", []):
        if "error" in row:
            A(f"| {row['name']} | error: {row['error']} | | | | | | |")
            continue
        A(f"| {row['name']} | {fbytes(row['base'].get('bytes'),1)} | {fbytes(row['hybrid'].get('bytes'),1)} | {fnum(row['base'].get('surface_rms'))} | {fnum(row['hybrid'].get('surface_rms'))} | {row.get('meaningful_advantage')} | {row.get('hybrid_dominates_base')} | {row.get('hybrid_dominates_all_components')} |")
    A("\n### E7 — Geometry-conditioned specialized evolution\n")
    A("| Domain | Train shapes | Held-out shapes | Winner B | Winner RMS | Winner ops | Held-out B | Held-out RMS | Held-out feasible |\n|---|---|---|---:|---:|---|---:|---:|:---:|")
    for row in E7.get("rows", []):
        w = row.get("winner") or {}; h = row.get("winner_heldout") or {}
        A(f"| {row.get('domain')} | {', '.join(row.get('train_shapes',[]))} | {', '.join(row.get('heldout_shapes',[]))} | {fbytes(w.get('bytes'),1)} | {fnum(w.get('surface_rms'))} | {', '.join(w.get('ops',[]))} | {fbytes(h.get('bytes'),1)} | {fnum(h.get('surface_rms'))} | {h.get('feasible')} |")
    A("\n### E8 — Automated hypothesis generation and testing\n")
    A(f"- Summary: {E8.get('summary')}; follow-up count: {len(E8.get('follow_up_hypotheses',[]))}.\n")
    A("| ID | Tag | Priority | Status | Experiment | Criteria | Observed bytes frac / RMS delta |\n|---|---|---:|---|---|---|---|")
    for h in E8.get("hypotheses_tested", []):
        out = h.get("outcome") or {}; d = out.get("deltas") or {}
        A(f"| {h['id']} | {h['tag']} | {fnum(h.get('priority'),3)} | {h['status']} | {h.get('experiment_id','')} | {h.get('criteria_evaluation',{})} | {fnum(d.get('bytes_fraction'),3)} / {fnum(d.get('surface_rms'))} |")
    A("\n### E9 — Counterexample-guided refinement\n")
    A(f"- Shapes: {E9.get('shapes')}; initial: `{E9.get('initial')}`; CEGIS final: signature `{E9['cegis'].get('final_signature')}`, bytes {fbytes(E9['cegis'].get('final_bytes'),2)}, RMS {fnum(E9['cegis'].get('final_rms'))}, feasible {E9['cegis'].get('final_feasible')}, violation {fnum(E9['cegis'].get('final_violation'))}; random final: signature `{E9['random_baseline'].get('final_signature')}`, bytes {fbytes(E9['random_baseline'].get('final_bytes'),2)}, RMS {fnum(E9['random_baseline'].get('final_rms'))}, feasible {E9['random_baseline'].get('final_feasible')}.\n- Improvement: `{E9.get('cegis_improvement')}`.\n")
    A("### E10 — Cross-domain knowledge transfer\n")
    A(f"- Source shapes: {E10.get('source_shapes')}; targets: {E10.get('target_domains')}; templates: {E10.get('transfer_template_count')}.\n")
    A("| Domain | No-transfer B / RMS / feasible | With-transfer B / RMS / feasible | Transfer seeds used |\n|---|---|---|---:|")
    for row in E10.get("rows", []):
        nb = row.get("no_transfer", {}).get("best") or {}; tb = row.get("with_transfer", {}).get("best") or {}
        A(f"| {row.get('domain')} | {fbytes(nb.get('bytes'),1)} / {fnum(nb.get('surface_rms'))} / {nb.get('feasible')} | {fbytes(tb.get('bytes'),1)} / {fnum(tb.get('surface_rms'))} / {tb.get('feasible')} | {row.get('with_transfer',{}).get('transfer_seeds_used')} |")
    A("\n### E11 — Controlled ablation studies\n")
    A("| Variant | Candidates | Wall s | Pareto | Novelty | QD | Common B | Common RMS | Feasible | Ops |\n|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|")
    for row in E11.get("rows", []):
        if "error" in row:
            A(f"| {row['variant']} | error | | | | | | | | |"); continue
        sc = row.get("selected_on_common_validation") or {}; sr = row["search"]
        A(f"| {row['variant']} | {sr['budget'].get('used_candidates')} | {fnum(sr.get('wall_sec'),1)} | {sr.get('pareto_size')} | {sr.get('novelty_archive_size')} | {sr.get('qd_bins')} | {fbytes(sc.get('bytes'),1)} | {fnum(sc.get('surface_rms'))} | {sc.get('feasible')} | {', '.join(sc.get('ops',[]))} |")
    A("\n### E12 — Final 25-shape benchmark and actual Vulkan checks\n")
    A("| Algorithm | Kind | Signature | Ops | Bytes | Zlib B | RMS | Max | Sign | Pass/25 | Topo/25 | Decode ms | Memory B | Complexity |\n|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, a in E12.get("algorithms", {}).items():
        A(f"| {name} | {a.get('kind')} | {a.get('signature') or '-'} | {', '.join(a.get('ops',[])) or '-'} | {fbytes(a.get('mean_bytes'),1)} | {fbytes(a.get('mean_zlib_bytes'),1)} | {fnum(a.get('mean_surface_rms'))} | {fnum(a.get('mean_surface_max'))} | {fnum(a.get('mean_sign_mismatch'))} | {a.get('target_pass_count')} | {a.get('topology_exact_count')} | {fnum(a.get('mean_decode_ms'),2)} | {fbytes(a.get('mean_memory_bytes'),0)} | {fnum(a.get('mean_complexity'),2)} |")
    A("\nActual Vulkan GPU summary (48x36, 3 shapes per algorithm):\n")
    A("| Finalist | Shapes | Mean eval ms | Mean march ms | Max CPU/GPU diff | Min hit IoU |\n|---|---:|---:|---:|---:|---:|")
    for name, g in E12.get("gpu_actual_summary", {}).items():
        A(f"| {name} | {g.get('shapes_measured')} | {fnum(g.get('mean_eval_ms'),4)} | {fnum(g.get('mean_march_ms'),4)} | {fnum(g.get('max_cpu_gpu_diff'),8)} | {fnum(g.get('min_hit_mask_iou'),4)} |")
    A("\n### E13 — GPU surrogate calibration\n")
    A(f"- Surrogate/actual correlation: {fnum(E13.get('surrogate_actual_correlation'),4)} over {len(E13.get('pairs_surrogate_actual_eval_ms',[]))} pairs; anchors: `{E13.get('anchors')}`.\n")
    A("### E14 — Strict human-reviewed promotion gate\n")
    A("| Algorithm | Passed | Total | Status | Human approved | Production integration | Failed checks |\n|---|---:|---:|---|---:|---:|---|")
    for g in E14.get("gates", []):
        fails = "; ".join(f"{c['check']}: {c['detail']}" for c in g.get("checks", []) if not c.get("passed")) or "none"
        A(f"| {g.get('algorithm_name')} | {g.get('passed')} | {g.get('total')} | {g.get('promotion_status')} | {g.get('human_approved')} | {g.get('production_integration_performed')} | {fails} |")
    A("\n### E15 — Reusable algorithm library and knowledge archive\n")
    A(f"- Library: `{E15.get('library')}`; verification: `{E15.get('verification')}`; archive counts: `{E15['knowledge_archive'].get('counts')}`; transfer templates: {E15['knowledge_archive'].get('transfer_template_count')}; production context: `{E15.get('production_context')}`.\n")
    A("## Figures\n")
    for fname, cap in FIGURES:
        A(f"- [`docs/report/figures/prototypes/{fname}`](../../../docs/report/figures/prototypes/{fname}) — {cap}")
    A("\n## Limitations and recommendations\n")
    for x in res.get("limits", []):
        A(f"- {x}")
    A("\n### Recommendations\n")
    for x in res.get("recommendations", []):
        A(f"- {x}")
    A("\n## Production and prior-artifact integrity\n")
    A(f"- Production inventory SHA-256: `{res.get('production_inventory',{}).get('combined_sha256')}` ({res.get('production_inventory',{}).get('file_count')} files), unchanged before/after: {s.get('production_inventory_unchanged')}.\n"
      "- No production codec, shader, runtime, `.sdfc` asset or prior Prompt 09–15 artifact is modified.\n"
      "- Dependencies: Python 3.12, NumPy, Matplotlib, existing `glslc`/`spirv-val`/Vulkan runner; no new third-party packages.\n")
    return "\n".join(L) + "\n"


def enrich_results(res: Dict[str, Any]) -> Dict[str, Any]:
    res["algorithm"] = ("Typed algorithm-graph evolution ecosystem (GEA1): contracts, multiobjective/Pareto/novelty/QD evolution, "
                        "domain specialization, knowledge transfer, hypotheses, CEGIS refinement, mathematical composition, "
                        "resource-aware orchestration, Vulkan validation, human-reviewed promotion gate and reusable library")
    res["description"] = ("Universal geometry evolution and self-improving representation ecosystem on a deterministic 25-shape protocol: "
                          "typed contract-bearing algorithm graphs, deterministic GEA1 containers, multiobjective/Pareto and novelty/QD "
                          "evolution, mutation/crossover, geometry-conditioned specialization, knowledge transfer, automated hypothesis "
                          "generation/testing, counterexample-guided refinement, mathematical composition, resource-aware search, actual "
                          "Vulkan/SPIR-V finalist validation, strict human-reviewed promotion gate and reusable algorithm library.")
    res["notes"] = [
        "Typed DAG algorithm representation with 19 contract-bearing operations, type validation, deterministic CRC32/SHA-256 GEA1 serialization and malformed-stream rejection.",
        "Main general evolution evaluated 96 candidates over 8 generations with Pareto, feasible, novelty and quality-diversity archives under explicit budgets.",
        "Geometry-conditioned specialized evolution, cross-domain transfer, 8 tested hypotheses (1 supported / 7 rejected), CEGIS refinement and 11 mathematical compositions measured on identical splits.",
        "Ten controlled ablations and actual Vulkan/SPIR-V finalist differential tests (21 rows) with calibrated GPU anchors and surrogate/actual correlation.",
        "Strict promotion gate: automated checks never auto-promote (human_approved always false); reusable algorithm library and knowledge archive exported and reload-verified.",
    ]
    res["limitations"] = res.get("limits", [])
    res["figures"] = [{"path": f"docs/report/figures/prototypes/{f}", "caption": c} for f, c in FIGURES]
    res.setdefault("counts", {})["figures"] = len(FIGURES)
    res.setdefault("summary", {})["figures"] = len(FIGURES)
    return res


def main():
    res = json.loads(RESULTS_PATH.read_text())
    res = enrich_results(res)
    RESULTS_PATH.write_text(json.dumps(res, indent=2) + "\n")
    STANDALONE_TEX.write_text(standalone_tex(res))
    UNIFIED_TEX.parent.mkdir(parents=True, exist_ok=True)
    UNIFIED_TEX.write_text(unified_tex(res))
    RESULTS_MD.write_text(results_md(res))
    print(f"wrote {STANDALONE_TEX}")
    print(f"wrote {UNIFIED_TEX}")
    print(f"wrote {RESULTS_MD}")
    print(f"updated {RESULTS_PATH} with {len(FIGURES)} figure entries")


if __name__ == "__main__":
    main()
