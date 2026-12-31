#!/usr/bin/env python3
"""Aggregate measured research-prototype results into the unified paper and a
Markdown results index.

Inputs:  assets/prototypes/<slug>_results.json
         docs/report/figures/prototypes/*.png
Outputs: docs/report/unified/prototype_results.tex
         docs/PROTOTYPE_RESULTS.md
         assets/prototypes/index.json
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROTO = ROOT / "assets" / "prototypes"
FIG = ROOT / "docs" / "report" / "figures" / "prototypes"
TEX_OUT = ROOT / "docs" / "report" / "unified" / "prototype_results.tex"
MD_OUT = ROOT / "docs" / "PROTOTYPE_RESULTS.md"

ORDER = [
    "certified", "mesp", "gldcl", "cpsr", "hrrc", "traversal",
    "perceptual", "compiler", "runtime", "self_refining", "topology",
    "temporal", "xdf", "basis", "adaptive2", "certtopo", "structure", "multiresolution", "evolution",
    "universal_compiler", "runtime_scheduler", "autonomous_research", "universal_geometry",
    "universal_geometry_compiler", "information_theory", "procedural_discovery", "geometry_evolution",
    "matched_rendering",
]
META = {
    "certified": ("CASL", "Certificate-Aware SDF Layer", "certified_sdf_compression.tex",
                  "Interval/Lipschitz certificate generation and audit for local SDF models"),
    "mesp": ("MESP", "Minimal Executable SDF Programs", "evolutionary_minimal_sdf.tex",
             "Typed hash-consed minimal executable SDF program search"),
    "gldcl": ("GLDCL", "Geometric Language Discovery and Compilation", "geometric_language_discovery.tex",
              "Typed operator discovery, compilation and held-out validation"),
    "cpsr": ("CPSR", "Compiled Paged SDF Runtime", "gpu_native_sdf_architecture.tex",
             "Offline page-local compiler and reconstructed-page verification"),
    "hrrc": ("HRRC", "Heterogeneous Regional Representation Compiler", "heterogeneous_sdf_representation.tex",
             "Feature-guided regional portfolio, Pareto selection and shared-dictionary planning"),
    "traversal": ("SAIT", "Surface-Aware Interval Traversal", "intelligent_sdf_traversal.tex",
                  "Conservative octree interval classification and hierarchy-first ray traversal"),
    "perceptual": ("PRDL", "Perceptual Rate-Distortion Layer", "perceptual_sdf_compression.tex",
                   "Multi-view/image/perceptual error measurement and perceptual allocation"),
    "compiler": ("SDF-IR", "SDF Compiler IR, Passes and Derivatives", "sdf_compiler_architecture.tex",
                 "Typed SDF-IR, canonicalization/CSE/DCE/folding and derivative compilation"),
    "runtime": ("OER", "Self-Optimizing Runtime Policy", "self_optimizing_sdf_runtime.tex",
                "Optimized execution representation policy and tensor-train direct/cache A/B"),
    "self_refining": ("SRHP", "Self-Refining Hierarchical Program", "self_refining_sdf_architecture.tex",
                      "Compact foundation plus deterministic staged refinement plan"),
    "topology": ("TACP", "Topology-Aware Compression Policy", "topology_aware_sdf_compression.tex",
                 "Topology metrics, topology-aware sampling and protected-feature analysis"),
    "temporal": ("MVT", "Continuous-Time Temporal SDF Runtime", "temporal_sdf_compression.tex",
                 "Continuous rigid/similarity motion with GPU timestamp/random-access evaluation"),
    "xdf": ("XDF", "Execution-Aware Predictive Cell Hierarchy", "../EXECUTION_AWARE_COMPRESSION.md",
            "State-carrying traversal, calibrated execution cost and compact cell layout"),
    "basis": ("BASIS", "Mathematical Basis Benchmark Laboratory", "mathematical_basis_benchmark.tex",
              "Identical-protocol CPU benchmark of Hermite, Chebyshev/Legendre, Bernstein, compact RBF, low-rank tensor and baseline local SDF representations"),
    "adaptive2": ("ADP2", "Adaptive Compression 2.0", "adaptive_compression_2.tex",
                  "Vulkan-calibrated costs, regional Pareto ablation, execution grouping and search-strategy study"),
    "certtopo": ("CGTP", "Certified Geometry & Topology Preservation", "certified_geometry_topology.tex",
                 "Interval/Bernstein/Taylor/quantization/sign/isotopy certification, topology suite, LOD/GPU checks and ablations A-K"),
    "structure": ("STRC", "Hierarchical Shape Intelligence & Structural Compression", "hierarchical_shape_intelligence.tex",
                  "Geometry discovery, typed structural grammar, composite dictionary, neural-guided search, residual hierarchy and structural LOD"),
    "multiresolution": ("MRSC", "Multi-Resolution SDF Intelligence & Adaptive Cross-Scale Compression", "multiresolution_sdf_intelligence.tex",
                        "Procedural aircraft benchmark, scale-space probes, cross-scale prediction, anisotropic cells, adaptive representation selection, certification-aware allocation and progressive LOD"),
    "evolution": ("NSE", "Neural Structural Evolution", "neural_structural_evolution.tex",
                  "Evolutionary typed-SDF program synthesis with offline neural guidance, failure targeting, multi-fidelity evaluation, transfer, multi-resolution and GPU-calibrated selection (methods A-K)"),
    "universal_compiler": ("USIR", "Universal SDF Representation Compiler", "universal_sdf_representation_compiler.tex",
                           "Contract-preserving multi-family USIR, bounded optimization/e-graph passes, CPU/GLSL/SPIR-V targets, calibrated GPU cost model, error-budget planner and ten controlled experiments/ablations"),
    "runtime_scheduler": ("RSP", "SDF Runtime Scheduler & Execution Planner", "sdf_runtime_scheduler_execution_planner.tex",
                          "Adaptive work decomposition, projected-error LOD, hierarchical pruning, GPU mappings, temporal reuse/invalidation and frame-budget execution planning on ten controlled scenes"),
    "autonomous_research": ("ASRI", "Autonomous SDF Research & Compression Intelligence", "autonomous_sdf_research_compression_intelligence.tex",
                            "Algorithm catalogue, falsifiable hypothesis generation, isolated reversible experiment engine, discovery strategies, failure-informed search, cross-geometry transfer, actual Vulkan validation and strict promotion gate"),
    "universal_geometry": ("UGR", "Universal Geometric Representation Discovery", "universal_geometric_representation_discovery.tex",
                           "Eleven representation families beyond SDFs under one 14-shape equivalent-error protocol: conversions, automatic decomposition, adaptive selection, LOD, joint compression and actual Vulkan execution"),
    "universal_geometry_compiler": ("UGC", "Universal Geometry Compiler & Representation Interoperability", "universal_geometry_compiler_interoperability.tex",
                                    "Typed capability contracts, conversion graph/planning, five-layer IR, hybrid spatial composition/boundaries, automatic region selection with Pareto archives, execution planner, UGC1 serialization, precision/LOD and actual unified vs specialized Vulkan dispatch"),
    "information_theory": ("IT14", "Geometry Compression at the Information-Theoretic Limit", "geometry_compression_information_theoretic_limits.tex",
                           "Conditional geometric lower bounds, MDL selection, entropy-aware structural/spatial/predictive/hierarchical coding, adaptive quantization, joint rate-distortion and actual Vulkan storage/GPU execution limits analysis"),
    "procedural_discovery": ("PDG", "Universal Procedural Geometry Discovery & Synthesis", "universal_procedural_geometry_discovery.tex",
                             "Typed executable procedural programs, automatic rule/symbolic/recursive/symmetry/repetition/hybrid discovery, DAG/e-graph optimization, cross-object library, offline neural guidance, Vulkan execution and validation-based procedural-vs-codec selection"),
    "geometry_evolution": ("GEA", "Universal Geometry Evolution & Self-Improving Representations", "universal_geometry_evolution_self_improving_representations.tex",
                           "Typed contract-bearing algorithm graphs, multiobjective/Pareto/novelty/QD evolution, geometry-conditioned specialization, knowledge transfer, hypothesis generation, CEGIS refinement, mathematical composition, resource-aware search, Vulkan validation and human-reviewed promotion gate"),
    "matched_rendering": ("MCGR", "Matched-Cost GPU Rendering Benchmark", "matched_gpu_rendering_benchmark.tex",
                          "Isolated Vulkan hardware triangle rasterizer versus dense SDF storage-buffer, hardware 3D-texture and analytic SDF execution under matched cameras, shading, resolution, GPU timestamping, memory/upload and image-quality metrics"),
}

# Problem-class organization and one-line comparison question for each prototype.
# Shared by the web showcase index and the merged comparison dataset.
PROTOTYPE_INFO = {
    "certified": (
        "Certification & compiler", "Certified bounds",
        "Interval, corrected-Lipschitz and Bernstein bounds versus dense error and certificate bytes.",
    ),
    "mesp": (
        "Representation synthesis", "Program synthesis",
        "Minimal executable programs versus target size and held-out field and surface error.",
    ),
    "gldcl": (
        "Representation synthesis", "Language discovery",
        "Discovered operator programs versus fixed vocabulary in bytes and held-out error.",
    ),
    "cpsr": (
        "Hierarchical & runtime representation", "Paged runtime",
        "Compiled paged bundles versus original runtime payload and upload bytes across 11 assets.",
    ),
    "hrrc": (
        "Hierarchical & runtime representation", "Regional compression",
        "Feature-guided regional portfolio versus baseline across fixed byte budgets.",
    ),
    "traversal": (
        "Traversal & runtime policy", "Interval traversal",
        "Hierarchy-first versus baseline sphere traversal: field evaluations, steps, agreement and PSNR.",
    ),
    "perceptual": (
        "Perceptual & topology", "Perceptual allocation",
        "Perceptual versus geometric allocation across multi-view and multi-material renders.",
    ),
    "compiler": (
        "Certification & compiler", "Compiler & derivatives",
        "Baseline versus optimized SDF-IR nodes, serialized bytes, equivalence and timing.",
    ),
    "runtime": (
        "Traversal & runtime policy", "Runtime policy",
        "Tensor-train direct versus cached GPU execution: latency, memory and break-even frames.",
    ),
    "self_refining": (
        "Hierarchical & runtime representation", "Self-refining representation",
        "Foundation plus staged detail: bytes versus field and surface RMS and on-demand coverage.",
    ),
    "topology": (
        "Perceptual & topology", "Topology-aware compression",
        "Topology-aware versus uniform refinement: exact Betti matches and semantic score.",
    ),
    "temporal": (
        "Temporal motion", "Continuous-time motion",
        "Rigid/similarity motion: storage, GPU timings, field and normal error with live clips.",
    ),
    "xdf": (
        "Hierarchical & runtime representation", "Execution-aware hierarchy",
        "State-carrying versus ancestor re-evaluation: model evaluations, timing, bytes and cost model.",
    ),
    "basis": (
        "Representation synthesis", "Local mathematical basis lab",
        "Hermite, Chebyshev/Legendre, Bernstein, compact RBF, local tensor-train and baselines under one local/hierarchical/quantization protocol.",
    ),
    "adaptive2": (
        "Hierarchical & runtime representation", "Adaptive 2.0 ablations",
        "Controlled A-G ablations and search strategies on calibrated regional Pareto records for the production adaptive codec.",
    ),
    "certtopo": (
        "Certification & compiler", "Certified geometry & topology",
        "Interval/Bernstein/Taylor bounds, quantization, sign/isotopy conditions, adversarial geometry suite, LOD transitions, GPU numerical checks and ablations A-K.",
    ),
    "structure": (
        "Structural shape intelligence", "Structural compression",
        "Primitive/symmetry/repetition discovery, typed SDF grammar, composite dictionary, neural-guided search, local residual hierarchy and structural LOD ablations F-M.",
    ),
    "multiresolution": (
        "Multi-resolution representation", "Multi-resolution compression",
        "Adaptive structural bases, anisotropic cells, cross-scale prediction, adaptive selection and progressive LOD in methods A-M with aircraft benchmark ablations 1-10.",
    ),
    "evolution": (
        "Evolutionary & neural synthesis", "Neural structural evolution",
        "Methods A-K and ablations: evolved typed SDF programs under one 15-shape protocol, mutation success, Pareto fronts, query savings and held-out accuracy/storage/GPU-surrogate trade-offs.",
    ),
    "universal_compiler": (
        "Certification & compiler", "Universal representation compilation",
        "Multi-family USIR contracts, bounded passes/e-graph, CPU/GLSL/SPIR-V compilation, calibrated GPU cost model, strict semantic error-budget planning and ten controlled experiments.",
    ),
    "runtime_scheduler": (
        "Traversal & runtime policy", "Runtime scheduling & execution planning",
        "Controlled 10-scene benchmark of 10 runtime scheduling strategies with actual Vulkan timestamps, RADV register stats, temporal stability, GPU mapping sweeps and frame-budget planning.",
    ),
    "autonomous_research": (
        "Research & discovery intelligence", "Autonomous research & compression intelligence",
        "Controlled 12-shape comparison of ten discovery strategies with catalogue/hypotheses, failure analysis, transfer, actual Vulkan finalists and strict production promotion gating.",
    ),
    "universal_geometry": (
        "Representation synthesis", "Universal geometric representation families",
        "Eleven representation families beyond SDFs on one 14-shape protocol: equivalent-error accuracy, complete bytes, CPU/GPU execution, conversions, decomposition, LOD and joint compression.",
    ),
    "universal_geometry_compiler": (
        "Certification & compiler", "Universal geometry compilation & interoperability",
        "Typed contracts, conversion planning, multi-level IR, hybrid spatial composition/boundaries, region Pareto selection, execution planner, UGC1 serialization, precision/LOD and actual unified vs specialized Vulkan dispatch on one 14-shape protocol.",
    ),
    "information_theory": (
        "Information-theoretic limits", "Information-theoretic geometry compression",
        "Conditional packing bounds, entropy estimates, MDL selection, entropy-aware structural/spatial/predictive/hierarchical coding, adaptive quantization, joint rate-distortion and actual Vulkan storage/execution trade-offs on one 14-shape protocol.",
    ),
    "procedural_discovery": (
        "Representation synthesis", "Procedural geometry discovery",
        "Typed procedural synthesis, symbolic/recursive/symmetry/repetition/hybrid discovery, e-graph/library/neural offline guidance and actual Vulkan execution versus validation-based procedural-vs-codec selection on one 25-shape protocol.",
    ),
    "geometry_evolution": (
        "Evolutionary & neural synthesis", "Self-improving representation evolution",
        "Typed algorithm-graph evolution under one deterministic 25-shape protocol: multiobjective/Pareto/novelty/QD search, domain specialization, knowledge transfer, hypotheses, CEGIS refinement, composition, resource-aware orchestration, actual Vulkan checks and human-reviewed promotion.",
    ),
    "matched_rendering": (
        "Matched-cost rendering", "Mesh vs executable SDF GPU rendering",
        "Identical-camera/shading Vulkan timestamps for hardware mesh rasterization versus storage-buffer SDF, hardware-texture SDF and analytic SDF executions, with storage, upload, quality and RADV shader statistics.",
    ),
}

# Curated metric keys per prototype (substring matches, first 10 unique leaves).
PREFERRED = {
    "certified": ["covering", "tight", "certificate", "bound", "false", "runtime", "verification", "overhead", "samples", "seconds"],
    "mesp": ["analytic", "rabbit", "node", "bytes", "error", "rms", "time", "seconds", "program", "eval"],
    "gldcl": ["shape_a", "shape_b", "reuse", "bytes", "error", "rms", "time", "seconds", "cost", "validation"],
    "cpsr": ["bytes", "page", "packed", "instruction", "node", "reduc", "exact", "valid", "runtime", "time"],
    "hrrc": ["bytes", "error", "rms", "region", "model", "pareto", "budget", "time", "seconds", "improve"],
    "traversal": ["eval", "step", "reduc", "agreement", "psnr", "hit", "node", "skip", "time", "seconds", "valid"],
    "perceptual": ["view", "psnr", "ssim", "error", "rank", "correl", "bytes", "time", "seconds", "perceptual"],
    "compiler": ["node", "instruction", "bytes", "reduc", "error", "rms", "derivative", "eval", "time", "seconds"],
    "runtime": ["bytes", "ms", "memory", "direct", "cache", "speed", "ratio", "break", "policy", "gpu"],
    "self_refining": ["foundation", "stage", "byte", "error", "rms", "memory", "on_demand", "time", "seconds", "reduction"],
    "topology": ["component", "cavit", "tunnel", "euler", "betti", "recall", "sampling", "error", "time", "seconds"],
    "temporal": ["bytes", "motion", "frame", "ms", "time", "error", "normal", "seek", "memory", "gpu", "random"],
    "xdf": ["eval", "step", "reduc", "cost", "bytes", "region", "time", "seconds", "node", "traversal"],
    "basis": ["geometries", "best", "rabbit", "bytes", "violations", "runtime", "representation", "bound"],
    "adaptive2": ["core", "runtime", "finest", "calibration", "search", "deterministic", "reduction", "speedup", "pareto", "mode"],
    "certtopo": ["geometry", "covering", "certif", "quant", "topology", "isotopy", "gpu", "record", "exact", "runtime"],
    "structure": ["primitive", "symmetry", "repetition", "dictionary", "ablation", "lod", "neural", "residual", "bytes", "runtime"],
    "multiresolution": ["aircraft", "scale", "basis", "method", "ablation", "lod", "anisotropic", "certif", "bytes", "runtime"],
    "evolution": ["field", "combined", "surface", "bytes", "feasible", "pareto", "mutation", "query", "neural", "gpu", "runtime"],
    "universal_compiler": ["families", "pass ablation", "cost-model", "planner", "precision", "topology", "lod", "cache", "end-to-end", "selected", "runtime"],
    "runtime_scheduler": ["strategies", "baseline", "hierarchical", "adaptive", "compaction", "persistent", "wavefront", "temporal", "frame-budget", "cost model", "vgpr", "runtime"],
    "autonomous_research": ["catalogue entries", "benchmark shapes", "shared per-shape", "pilot evaluations", "best development", "manual selection", "hypotheses generated", "cross-geometry transfer", "heldout oracle", "reproducibility", "checkpoint", "actual vulkan", "max cpu/gpu", "production inventory", "total prototype runtime"],
    "universal_geometry": ["shapes", "families", "SDF baseline", "validation/test", "alternative byte", "best non-SDF", "adaptive selection", "patch seams", "shared dictionary", "actual GPU"],
    "universal_geometry_compiler": ["shapes", "contracts", "graph nodes", "E1 SDF-only", "E3 unified", "hybrid boundaries", "boundary links", "cross-rep", "unified GPU", "specialized GPU", "precision LOD", "serialization"],
    "information_theory": ["shapes", "conditional", "statistical", "baseline", "best practical", "MDL", "dictionary", "spatial", "adaptive", "sensitivity", "hierarchical", "rate-distortion", "GPU", "serialization"],
    "procedural_discovery": ["shapes", "operators", "primitive", "folding", "symmetry", "repetition", "symbolic", "recursive", "hybrid", "egraph", "library", "neural", "Vulkan", "selection", "GPU"],
    "geometry_evolution": ["shapes", "operations", "candidates", "Pareto", "QD", "composition", "hypotheses", "CEGIS", "transfer", "neural", "Vulkan", "promotion", "library", "Production"],
    "matched_rendering": ["rabbit", "texture", "buffer", "torus", "mesh raster", "PSNR", "IoU", "crossover", "shader", "upload", "storage", "production"],
}


def tex(s: str) -> str:
    import unicodedata

    s = " ".join(str(s).replace("\r", " ").replace("\n", " ").split())
    # Common scientific glyphs produced by measured-result JSON/Markdown notes.
    for a, b in {
        "±": r"$\pm$", "×": r"$\times$", "→": r"$\to$", "←": r"$\leftarrow$",
        "–": "--", "—": "---", "°": r"$^\circ$", "µ": r"$\mu$",
        "≤": r"$\le$", "≥": r"$\ge$", "≈": r"$\approx$", "≠": r"$\ne$",
        "−": "-", "²": r"$^2$", "³": r"$^3$", "Δ": r"$\Delta$",
        "σ": r"$\sigma$", "λ": r"$\lambda$", "ε": r"$\epsilon$",
        "θ": r"$\theta$", "ϕ": r"$\phi$", "φ": r"$\phi$", "α": r"$\alpha$",
        "β": r"$\beta$", "γ": r"$\gamma$", "ρ": r"$\rho$", "τ": r"$\tau$",
        "…": r"\ldots{}", "∞": r"$\infty$", "∼": r"$\sim$",
    }.items():
        s = s.replace(a, b)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    rep = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(rep.get(c, c) for c in s)


def fmt_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        if not math.isfinite(v):
            return str(v)
        a = abs(v)
        if a >= 1000:
            return f"{v:.1f}"
        if a >= 10:
            return f"{v:.4f}".rstrip("0").rstrip(".")
        if a >= 0.01:
            return f"{v:.4f}".rstrip("0").rstrip(".")
        if a == 0:
            return "0"
        return f"{v:.3e}"
    return str(v)


def flatten_metrics(obj, prefix="", out=None, depth=0):
    if out is None:
        out = []
    if len(out) >= 200 or depth > 5:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix} / {k}" if prefix else str(k)
            if isinstance(v, dict):
                flatten_metrics(v, key, out, depth + 1)
            elif isinstance(v, list):
                continue
            elif v is not None:
                if isinstance(v, str) and len(v) > 160:
                    continue
                out.append((key.replace("_", " "), fmt_value(v), key))
    return out


def select_metrics(slug, all_metrics, limit=12):
    prefs = PREFERRED.get(slug)
    if not prefs:
        return [(k, v) for k, v, _raw in all_metrics[:limit]]
    chosen = []
    used = set()
    for pref in prefs:
        for label, val, raw in all_metrics:
            if raw in used:
                continue
            if pref.lower() in raw.lower():
                used.add(raw)
                chosen.append((label, val))
                if len(chosen) >= limit:
                    return chosen
    for label, val, raw in all_metrics:
        if raw not in used:
            chosen.append((label, val))
            used.add(raw)
            if len(chosen) >= limit:
                break
    return chosen


def gp(data, path, default=None):
    cur = data
    for part in path.split("."):
        if isinstance(cur, dict):
            if part not in cur:
                return default
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except Exception:
                return default
        else:
            return default
    return cur


def curate_metrics(slug, data):
    """Return curated measured key/value pairs; fall back to flattened leaves."""
    m = data.get("metrics", {})
    if slug in ("temporal", "multiresolution", "evolution") and not m:
        m = {k: v for k, v in data.items() if k not in ("notes", "limitations", "figures", "report", "algorithm", "status", "schema")}
    if slug == "temporal" and not m:
        # The temporal prototype writes its measurement blocks at the JSON top level.
        m = {k: v for k, v in data.items() if k not in ("notes", "limitations", "figures", "report", "algorithm", "status")}
    out = []

    def add(label, path_or_value, fmt=True):
        if callable(path_or_value):
            v = path_or_value()
        elif isinstance(path_or_value, str) and ("." in path_or_value or path_or_value in m):
            v = gp(m, path_or_value, None)
        else:
            v = path_or_value
        if v is None:
            return
        if isinstance(v, (list, dict)):
            v = json.dumps(v)[:120]
        out.append((label, fmt_value(v) if fmt and not isinstance(v, str) else str(v)))

    if slug == "matched_rendering":
        s = data.get("summary", {})
        q = data.get("quality", {})
        def bfmt(v):
            try:
                x = float(v)
                return f"{int(round(x)):,} B ({x/1048576.0:.2f} MiB)"
            except Exception:
                return "-"
        def f3(v):
            try:
                return f"{float(v):.3f}"
            except Exception:
                return "-"
        add("Rabbit mesh vertices / triangles", lambda: f"{data.get('mesh_vertices')} / {data.get('mesh_triangles')}")
        add("Rabbit mesh raster 640x480 (ms)", lambda: s.get("rabbit_medium_mesh_ms"))
        add("Rabbit SDF buffer F32 640x480 (ms)", lambda: s.get("rabbit_medium_sdf_buffer_ms"))
        add("Rabbit SDF texture F16 640x480 (ms)", lambda: s.get("rabbit_medium_sdf_texture_f16_ms"))
        add("Texture vs buffer speedup", lambda: f"{float(s.get('rabbit_texture_vs_buffer_speedup', 0)):.2f}x")
        add("Texture SDF vs mesh time ratio", lambda: f"{float(s.get('rabbit_texture_vs_mesh_ratio', 0)):.2f}x")
        add("Rabbit OBJ file bytes", lambda: bfmt(s.get("rabbit_mesh_obj_bytes")))
        add("Rabbit GPU mesh buffers", lambda: bfmt(s.get("rabbit_mesh_gpu_bytes")))
        add("Rabbit dense FP32 grid", lambda: bfmt(s.get("rabbit_dense_grid_bytes")))
        add("Rabbit F16 execution texture", lambda: bfmt(s.get("rabbit_texture_f16_bytes")))
        add("Rabbit texture upload / prep (ms)", lambda: s.get("rabbit_texture_upload_ms"))
        add("Rabbit mesh vs texture PSNR / IoU", lambda: f"{float(q.get('rabbit', {}).get('mesh_vs_sdf_texture_f16', {}).get('psnr_db', 0)):.2f} dB / {float(q.get('rabbit', {}).get('mesh_vs_sdf_texture_f16', {}).get('silhouette_iou', 0)):.4f}")
        add("Rabbit buffer vs texture PSNR", lambda: f"{float(q.get('rabbit', {}).get('sdf_buffer_vs_sdf_texture_f16', {}).get('psnr_db', 0)):.2f} dB")
        add("Torus 1.05M-triangle mesh raster 640x480 (ms)", lambda: s.get("torus_1048576_mesh_ms"))
        add("Torus analytic SDF 640x480 (ms)", lambda: s.get("torus_analytic_grad_ms"))
        add("Torus SDF vs mesh speedup", lambda: f"{float(s.get('torus_1048576_speedup_sdf_vs_mesh', 0)):.2f}x")
        add("Torus 1.05M mesh storage (positions+indices)", lambda: bfmt(s.get("torus_1048576_mesh_storage_bytes")))
        add("Analytic torus parameters", lambda: f"{s.get('torus_analytic_storage_bytes')} B")
        add("Torus 1M mesh vs analytic PSNR / IoU", lambda: f"{float(q.get('torus', {}).get('mesh_1M_vs_sdf_analytic_grad', {}).get('psnr_db', 0)):.2f} dB / {float(q.get('torus', {}).get('mesh_1M_vs_sdf_analytic_grad', {}).get('silhouette_iou', 0)):.4f}")
        add("Torus mesh/SDF crossover at 320 / 640 / 1280 px", lambda: f"{float(s.get('torus_crossover_triangles_320') or 0)/1000:.0f}k / {float(s.get('torus_crossover_triangles_640') or 0)/1000:.0f}k / {float(s.get('torus_crossover_triangles_1280') or 0)/1000:.0f}k tris")
        add("Torus 1.05M mesh upload prep (ms)", lambda: s.get("torus_1M_mesh_prep_ms"))
        add("RADV VGPRs texture / buffer / analytic", lambda: f"{s.get('rab_tex_shader_vgprs')} / {s.get('rab_buf_shader_vgprs')} / {s.get('rab_ana_shader_vgprs')}")
        add("Production inventory unchanged", lambda: data.get("production_inventory_unchanged"))
        return out[:24]
    elif slug == "certified":
        add("Synthetic cells audited", "synthetic_methods.interval_subdiv.cells")
        add("Synthetic interval bound / dense error (median)", "synthetic_methods.interval_subdiv.ratio_bound_over_dense_actual.median")
        add("Synthetic corrected Lipschitz / dense (median)", "synthetic_methods.lipschitz_corrected.ratio_bound_over_dense_actual.median")
        add("Synthetic Bernstein / dense (median)", "synthetic_methods.bernstein.ratio_bound_over_dense_actual.median")
        add("Rabbit surface-band blocks audited", "rabbit_methods.interval_subcell.cells")
        add("Rabbit interval bound / dense (median)", "rabbit_methods.interval_subcell.ratio_bound_over_dense_actual.median")
        add("Rabbit Bernstein bound / dense (median)", "rabbit_methods.bernstein.ratio_bound_over_dense_actual.median")
        add("Covering-radius underbound factor", "asset_audit.source_constants.RecursiveBuilder.cpp.factor_true_over_used")
        add("Rabbit interval generation (ms/block, median)", "rabbit_methods.interval_subcell.generation_ms.median_per_cell")
        add("Rabbit Bernstein generation (ms/block, median)", "rabbit_methods.bernstein.generation_ms.median_per_cell")
        add("Certificate record bytes (runtime/indexed/full)", lambda: f"{gp(m,'certificate_overhead.record_class_bytes.runtime')}/{gp(m,'certificate_overhead.record_class_bytes.indexed')}/{gp(m,'certificate_overhead.record_class_bytes.full')}")
        add("Prototype total runtime (s)", "runtime_seconds.total")
    elif slug == "mesp":
        add("Analytic target program bytes", "analytic.target_serialized_bytes")
        add("Analytic discovered MESP bytes", "analytic.mesp.bytes")
        add("Analytic discovered nodes / params", lambda: f"{gp(m,'analytic.mesp.nodes')} nodes / {gp(m,'analytic.mesp.params')} params")
        add("Analytic field RMS", "analytic.mesp.metrics.field_rms")
        add("Analytic surface RMS", "analytic.mesp.metrics.surface_rms")
        add("Analytic normal mean (deg)", "analytic.mesp.metrics.normal_mean_deg")
        add("Rabbit discovered MESP bytes", "rabbit.mesp.bytes")
        add("Rabbit discovered nodes / params", lambda: f"{gp(m,'rabbit.mesp.nodes')} nodes / {gp(m,'rabbit.mesp.params')} params")
        add("Rabbit field RMS", "rabbit.mesp.metrics.field_rms")
        add("Rabbit surface RMS", "rabbit.mesp.metrics.surface_rms")
        add("Rabbit normal mean (deg)", "rabbit.mesp.metrics.normal_mean_deg")
        add("Rabbit eval cost (us/point)", "rabbit.mesp.metrics.eval_us_per_point")
        add("Search runtime (s)", "runtime_sec")
    elif slug == "gldcl":
        add("Discovered operator family", "discovery_shape_a.selected_family")
        add("Compiled definition bytes", "compiled_shape_a.definition_bytes")
        add("Compiled instance bytes", "compiled_shape_a.instance_bytes")
        add("Shared two-asset bytes", "compiled_shape_a.two_asset_shared_bytes")
        add("Held-out field RMSE", "validation_shape_a.field_and_surface.field.field_rmse")
        add("Held-out surface projection RMS", "validation_shape_a.field_and_surface.surface.surface_proj_rms")
        add("Held-out normal mean (deg)", "validation_shape_a.field_and_surface.surface.normal_mean_deg")
        add("Sign agreement", "validation_shape_a.field_and_surface.sign.sign_agreement")
        add("AD vs FD max abs error", "validation_shape_a.field_and_surface.derivative.ad_vs_fd_max_abs")
        add("Shape B definition reused byte-identical", "reuse_shape_b.definition_reused_byte_identical")
        add("Shape B shared two-asset bytes", "reuse_shape_b.shared_bytes_two_assets")
        add("LSE smooth-union held-out field RMSE", "smooth_union_operator.validation_pair_a.field.field_rmse")
        add("LSE smooth-union recovered k", "smooth_union_operator.validation_pair_a.precision.k_recovered_double")
        add("LSE smooth-union definition bytes", "smooth_union_operator.operator.definition_bytes")
        add("LSE smooth-union pair-B field RMSE", "smooth_union_operator.reuse_pair_b.validation.field.field_rmse")
        add("Prototype total runtime (s)", "runtime_seconds.total")
    elif slug == "hrrc":
        budgets = m.get("budgets") or []
        def be(budget):
            for b in budgets:
                if int(b.get("budget_bytes", -1)) == int(budget):
                    return b
            return None
        b32, b64 = be(32768), be(65536)
        add("Representative budget bytes", "representative_budget")
        add("HRRC 32 KiB surface RMS", lambda: gp(b32, "hrrc.surface.value_rms") if b32 else None)
        add("Baseline 32 KiB surface RMS", lambda: gp(b32, "baseline.surface.value_rms") if b32 else None)
        add("HRRC 32 KiB boundary RMS", lambda: gp(b32, "hrrc.boundary.value_rms") if b32 else None)
        add("HRRC 64 KiB surface RMS", lambda: gp(b64, "hrrc.surface.value_rms") if b64 else None)
        add("Baseline 64 KiB surface RMS", lambda: gp(b64, "baseline.surface.value_rms") if b64 else None)
        add("HRRC candidate evaluations", "prototype.hrrc_candidates_evaluated")
        add("Baseline candidate evaluations", "prototype.baseline_candidates_evaluated")
        add("HRRC candidate-eval time (s)", "prototype.timing_s.hrrc_candidate_eval")
        add("Baseline candidate-eval time (s)", "prototype.timing_s.baseline_candidate_eval")
        add("Mean Pareto frontier per region", "prototype.hrrc_mean_pareto_frontier_per_region")
        add("Octree regions", "prototype.octree_nodes_total")
        add("Feature/probe build time (s)", "prototype.timing_s.node_probe_and_feature_build")
    elif slug == "perceptual":
        cands = m.get("candidates", {})
        def pick(name, path):
            return gp(cands, f"{name}.{path}") if isinstance(cands, dict) and name in cands else None
        add("Rendered images / view-condition pairs", "runtime.render_count")
        add("Reference visibility fraction (mean)", "reference.visibility_and_importance.multi_view.screen_space_visibility_mean_fraction")
        add("Geometric-RMS vs perceptual-PQS Spearman", "ranking.spearman.surfaceRms_vs_mean_pqs")
        add("Candidate codecs ranked", lambda: len(cands) if isinstance(cands, dict) else None)
        add("Block transform mean perceptual quality (PQS)", lambda: pick("block_transform", "perceptual.mean_pqs"))
        add("Block transform mask PSNR (dB)", lambda: pick("block_transform", "perceptual.mean_psnr_mask_db"))
        add("Block transform core (KB)", lambda: pick("block_transform", "storage.coreKB"))
        add("Block transform mean GPU ms", lambda: pick("block_transform", "runtime.measured_gpu_ms_mean"))
        add("Tensor-train mean perceptual quality (PQS)", lambda: pick("tensor_train", "perceptual.mean_pqs"))
        add("Neural LOD Lipschitz-interp mean PQS", lambda: pick("neural_lod_mimic_lipschitz_interp", "perceptual.mean_pqs"))
        add("Neural LOD Lipschitz-interp core (KB)", lambda: pick("neural_lod_mimic_lipschitz_interp", "storage.coreKB"))
        add("Visual comparison lambda", "selection.visual_comparison_lambda")
        add("Geometric RD pick at visual lambda", "selection.visual_geometric_pick")
        add("Perceptual RD pick at visual lambda", "selection.visual_perceptual_pick")
        add("Largest rank disagreement", lambda: (gp(m, "ranking.largest_disagreements.0.candidate", "n/a") + f" ({gp(m,'ranking.largest_disagreements.0.geometric_rank')} -> {gp(m,'ranking.largest_disagreements.0.perceptual_rank')})") if gp(m, "ranking.largest_disagreements") else None)
    elif slug == "adaptive2":
        km = data.get("key_metrics", {})
        def kmv(k):
            return km.get(k)
        add("Mode G core KB", lambda: kmv("adaptive2_g_core_kb"))
        add("Mode A legacy core KB", lambda: kmv("adaptive2_a_core_kb"))
        add("Mode G runtime field KB", lambda: kmv("adaptive2_g_runtime_field_kb"))
        add("Mode A runtime field KB", lambda: kmv("adaptive2_a_runtime_field_kb"))
        add("Mode G finest 640x480 ms", lambda: kmv("adaptive2_g_finest_ms"))
        add("Mode A finest 640x480 ms", lambda: kmv("adaptive2_a_finest_ms"))
        add("Mode G auto-LOD ms", lambda: kmv("adaptive2_g_auto_ms"))
        add("Mode G glass 8+8 ms", lambda: kmv("adaptive2_g_glass_ms"))
        add("Calibration held-out R2", lambda: kmv("adaptive2_calibration_r2"))
        add("Calibration MAE (ns/eval)", lambda: kmv("adaptive2_calibration_mae_ns"))
        add("Best search strategy", lambda: kmv("adaptive2_search_best_strategy"))
        add("Checkpoint resume deterministic", lambda: kmv("adaptive2_search_checkpoint_deterministic"))
    elif slug == "certtopo":
        add("Analytic geometry shapes exact (48^3)", lambda: f"{gp(m,'geometry_suite.summary.exact_match_count')}/{gp(m,'geometry_suite.summary.total_shapes')}")
        add("Simple / topological / adversarial exact", lambda: f"{gp(m,'geometry_suite.summary.simple_exact')}/{gp(m,'geometry_suite.summary.simple_total')}, {gp(m,'geometry_suite.summary.topological_exact')}/{gp(m,'geometry_suite.summary.topological_total')}, {gp(m,'geometry_suite.summary.adversarial_exact')}/{gp(m,'geometry_suite.summary.adversarial_total')}")
        add("Covering witness true / legacy radius (H=1,N=5)", lambda: f"{gp(m,'local_certification.covering_witness.true_covering_radius'):.4f} / {gp(m,'local_certification.covering_witness.legacy_half_radius'):.4f}")
        add("Legacy covering underbound factor", lambda: gp(m,'local_certification.covering_witness.factor_true_over_legacy'))
        add("Bernstein rabbit pass @0.01", "local_certification.methods.bernstein_vs_trilinear.cert_pass_at_target")
        add("Taylor finite / unresolved cells", lambda: f"{gp(m,'local_certification.methods.taylor_model.finite_cells')} / {gp(m,'local_certification.methods.taylor_model.nonfinite_unresolved')}")
        add("Quantization formats dominate measured", lambda: f"{gp(m,'quantization.formats.int8.dominates_measured_count')}/{gp(m,'quantization.formats.int8.cells')} cells each")
        add("LOD endpoints same / intermediate differs", lambda: f"{gp(m,'lod_transition.counterexample.endpoint_topology_equal')} / {gp(m,'lod_transition.counterexample.intermediate_topology_differs')}")
        add("GPU max diff none (world units)", "gpu_numerical.none.gpu_minus_cpu_max")
        add("GPU FP32 budget dominates measured", "gpu_numerical.none.budget_dominates_measured")
        add("Rabbit mesh boundary / non-manifold edges", lambda: f"{gp(m,'mesh_audit.rabbit_mesh.boundary_edges')} / {gp(m,'mesh_audit.rabbit_mesh.nonmanifold_edges')}")
        add("ToBe-unresolved cells (BnB)", "local_certification.methods.interval_adaptive_bnb.toBe_unresolved")
        add("Certificate record bytes (compact)", "certificate_overhead.compact_record_bytes")
        add("Prototype runtime (s)", "runtime_seconds.total")
    elif slug == "basis":
        keys = [
            "Geometries evaluated", "Representations per geometry", "Shared partition leaves",
            "Held-out points per geometry", "Best mean SDF RMS", "Best mean surface RMS",
            "Best mean normal error (deg)", "Rabbit quadratic SDF RMS / bytes",
            "Rabbit Chebyshev SDF RMS / bytes", "Rabbit parent-quadratic hierarchical SDF RMS / bytes",
            "Conservative bound violations (flat)", "Quantization bound violations (flat)",
            "Prototype runtime (s)",
        ]
        for k in keys:
            add(k, k)
    elif slug == "xdf":
        pq = "traversal.state_carrying_vs_ancestor_reeval.point_queries"
        add("Coarse hierarchy nodes / leaves", lambda: f"{gp(m,'hierarchy.nodes')} / {gp(m,'hierarchy.leaves')}")
        add("Random query RMS vs dense grid", "hierarchy.accuracy_float.random_query_rms_vs_dense")
        add("Surface-band RMS vs dense grid", "hierarchy.accuracy_float.surface_band_rms_vs_dense")
        add("State-carrying model evals (5k queries)", f"{pq}.5000.state.counters.model_evals")
        add("Ancestor re-eval model evals (5k queries)", f"{pq}.5000.ancestor.counters.model_evals")
        add("Model-eval reduction factor", f"{pq}.5000.model_eval_reduction")
        add("Query-tree speedup (5k queries)", f"{pq}.5000.time_speedup")
        add("Max field difference state vs ancestor", f"{pq}.5000.max_value_diff")
        add("Analytic-gradient speedup vs 4-tap", "traversal.state_carrying_vs_ancestor_reeval.analytic_gradient_normal.speedup")
        add("Analytic normal mean error (deg)", "traversal.state_carrying_vs_ancestor_reeval.analytic_gradient_normal.normal_error_vs_dense_deg_mean")
        add("Kernel cost-model fit R2", "execution_cost_model.cost_model_fit.op_fit_r2")
        add("Traversal cost-model fit R2", "execution_cost_model.cost_model_fit.traversal_model.r2")
        add("Compact XDF payload (zlib bytes)", "compact_byte_accounting.xdf_proto.zlib_bytes")
        add("Quantized query RMS vs dense", "compact_byte_accounting.xdf_proto.accuracy_quantized.query_rms")
        add("Prototype runtime (s)", lambda: data.get("runtime_sec"))
    elif slug == "compiler":
        add("Baseline field IR nodes", "ir.baseline_field_nodes")
        add("Optimized field IR nodes", "ir.optimized_field_nodes")
        add("Field IR bytes baseline -> optimized", lambda: f"{gp(m,'ir.baseline_field_ir_bytes')} -> {gp(m,'ir.optimized_field_ir_bytes')}")
        add("Field instructions baseline -> optimized", lambda: f"{gp(m,'programs.baseline_field_instructions')} -> {gp(m,'programs.optimized_field_instructions')}")
        add("Field program bytes baseline -> optimized", lambda: f"{gp(m,'programs.baseline_field_program_bytes')} -> {gp(m,'programs.optimized_field_program_bytes')}")
        add("Compiled gradient IR nodes", "ir.optimized_gradient_nodes")
        add("Compiled gradient program instructions", "programs.optimized_gradient_instructions")
        add("Compiled gradient program bytes", "programs.optimized_gradient_program_bytes")
        add("4-tap effective field instructions", "programs.four_tap_effective_field_instructions")
        add("Field equivalence max abs error", "equivalence.field.max_abs")
        add("Field equivalence RMS error", "equivalence.field.rms")
        add("Surface zero residual max abs", "equivalence.surface.surface_zero_residual_max_abs")
        add("Analytic vs central gradient mean angle (deg)", "derivative_validation.analytic_vs_central_surface.angle.mean_deg")
        add("4-tap vs central surface normal mean (deg)", "derivative_validation.four_tap_vs_central_surface.angle.mean_deg")
        add("4-tap vs central surface normal max (deg)", "derivative_validation.four_tap_vs_central_surface.angle.max_deg")
        add("Field eval speedup optimized/baseline", "timing.field_speedup")
        add("Analytic gradient speedup vs 4-tap", "timing.gradient_speedup_vs_4tap")
        add("Pass pipeline compile time (ms)", "compile.pass_pipeline_total_ms")
        add("Derivative compile time (ms)", "compile.derivative_compilation_ms")
        add("Prototype total runtime (s)", "environment.runtime_sec")
    elif slug == "topology":
        shapes = gp(m, "synthetic_analytic_shapes.shapes", {}) or {}
        exact = sum(1 for v in shapes.values() if isinstance(v, dict) and v.get("topology_exact_match"))
        agg = gp(m, "sampling_refinement.aggregate", {}) or {}
        def top(strategy, budget, key):
            return gp(agg, f"{strategy}.{budget}.{key}")
        add("Synthetic shapes with exact topology", lambda: f"{exact} / {len(shapes)}")
        add("Topology-aware 414-leaf exact topology rate", lambda: top("topology_aware", "414", "topology_exact_rate"))
        add("Uniform 414-leaf exact topology rate", lambda: top("uniform", "414", "topology_exact_rate"))
        add("Topology-aware 1023-leaf exact topology rate", lambda: top("topology_aware", "1023", "topology_exact_rate"))
        add("Uniform 1023-leaf exact topology rate", lambda: top("uniform", "1023", "topology_exact_rate"))
        add("Topology-aware 414-leaf semantic score", lambda: top("topology_aware", "414", "mean_semantic_score"))
        add("Uniform 414-leaf semantic score", lambda: top("uniform", "414", "mean_semantic_score"))
        add("Topology-aware 414-leaf occupancy IoU", lambda: top("topology_aware", "414", "mean_occupancy_iou"))
        add("Uniform 414-leaf occupancy IoU", lambda: top("uniform", "414", "mean_occupancy_iou"))
        add("Topology-aware 414-leaf thin recall", lambda: top("topology_aware", "414", "mean_thin_recall"))
        add("Uniform 414-leaf thin recall", lambda: top("uniform", "414", "mean_thin_recall"))
        add("Topology-aware 414-leaf sign mismatch", lambda: top("topology_aware", "414", "mean_sign_mismatch_fraction"))
        add("Uniform 414-leaf sign mismatch", lambda: top("uniform", "414", "mean_sign_mismatch_fraction"))
        add("Sampling oracle queries at 414 leaves", lambda: top("topology_aware", "414", "mean_oracle_queries_leaf_sampling"))
        add("Committed codecs with exact components", "committed_codec_artifact_analysis.summary.n_exact_component_match")
        add("Committed codecs with component mismatch", "committed_codec_artifact_analysis.summary.n_component_mismatch")
        add("Committed codecs with IoU below 1", "committed_codec_artifact_analysis.summary.n_iou_below1")
        add("Committed codecs with cavity/Betti metrics", "committed_codec_artifact_analysis.summary.n_with_cavity_metric")
        add("Python topology time (128^3, s)", "runtime_overhead_estimator.measured_rabbit_none_128_sec")
        add("Feature table 4 entries (bytes)", "runtime_overhead_estimator.byte_accounting.estimated_feature_table_bytes.4_features")
        add("Dense 48^3 protected bitset (bytes)", "runtime_overhead_estimator.byte_accounting.dense_protected_bitset_bytes.48^3")
    elif slug == "structure":
        add("Analytic shapes / benchmark split", lambda: f"{gp(m,'dataset.synthetic_shapes')} + rabbit")
        add("Primitive family detection (simple)", lambda: f"{gp(m,'primitive_discovery.accuracy.correct_single_family')}/{gp(m,'primitive_discovery.accuracy.simple_primitive_shapes')}")
        add("Symmetry detection (explicit checks)", lambda: f"{gp(m,'symmetry.accuracy.correct')}/{gp(m,'symmetry.accuracy.eligible')}")
        add("Repetition detection (explicit classes)", lambda: f"{gp(m,'repetition.accuracy.correct')}/{gp(m,'repetition.accuracy.eligible')}")
        add("Controlled composite dictionary bytes", lambda: f"{gp(m,'dictionary.independent_program_bytes')} -> {gp(m,'dictionary.shared_program_bytes')} B")
        add("Dictionary bytes saved", lambda: f"{gp(m,'dictionary.bytes_saved')} B ({100*gp(m,'dictionary.compression_gain_fraction',0):.1f}%)")
        add("FP16 instance quantization RMSE / residual-corrected", lambda: f"{gp(m,'dictionary.quantized_instance_fp16_field_rmse'):.2e} / {gp(m,'dictionary.quantized_plus_residual_field_rmse'):.2e}")
        add("Neural held-out / benchmark simple-family accuracy", lambda: f"{gp(m,'neural_guidance.training.primitive_heldout_accuracy'):.3f} / {gp(m,'neural_guidance.benchmark_evaluation.single_primitive_expected_accuracy'):.3f}")
        add("Ablation F median field RMSE / bytes", lambda: f"{gp(m,'method_summary.F_primitive_only.field_rmse.median'):.4f} / {gp(m,'method_summary.F_primitive_only.total_bytes.median'):.0f} B")
        add("Ablation M median field RMSE / bytes", lambda: f"{gp(m,'method_summary.M_complete_structure_aware.field_rmse.median'):.4f} / {gp(m,'method_summary.M_complete_structure_aware.total_bytes.median'):.0f} B")
        add("Rabbit M field RMSE / total bytes", lambda: f"{gp(m,'per_shape_methods.rabbit.M_complete_structure_aware.field_rmse'):.4f} / {gp(m,'per_shape_methods.rabbit.M_complete_structure_aware.total_bytes')} B")
        add("Residual-only rabbit field RMSE / bytes", lambda: f"{gp(m,'per_shape_methods.rabbit.residual_only_baseline.field_rmse'):.4f} / {gp(m,'per_shape_methods.rabbit.residual_only_baseline.total_bytes')} B")
        add("Existing production same-point rabbit symbol field RMSE", lambda: gp(m,'existing_production_same_points_rabbit.symbol.field_rmse'))
        add("LOD interpolation pairs finite", lambda: gp(m,'checks.lod_all_interpolations_finite'))
        add("Prototype runtime (s)", lambda: gp(m,'runtime_seconds.total'))
    elif slug == "multiresolution":
        add("Common inputs / aircraft levels", lambda: f"{len(gp(m,'dataset.shapes',[]) or [])} shapes (aircraft low/medium/high + rabbit)")
        add("Aircraft watertight meshes (low/medium/high)", lambda: f"{gp(m,'checks.aircraft_meshes_watertight_all_levels')} (={gp(m,'dataset.aircraft_meshes.high.components')} high components)")
        add("Scale-space component-change shapes", lambda: f"{gp(m,'scale_space.component_change_shapes')}/{len(gp(m,'dataset.shapes',[]) or [])}")
        add("High-freq Hermite cubic median field RMSE / bytes", lambda: f"{gp(m,'high_frequency_basis.aggregate.hermite_cubic.field_rmse.median'):.4f} / {gp(m,'high_frequency_basis.aggregate.hermite_cubic.bytes.median'):.0f} B")
        add("Method A median field RMSE / bytes", lambda: f"{gp(m,'methods.summary.A_single_analytical.field_rmse.median'):.4f} / {gp(m,'methods.summary.A_single_analytical.bytes_total.median'):.0f} B")
        add("Method G median field RMSE / bytes", lambda: f"{gp(m,'methods.summary.G_xdf_multilevel.field_rmse.median'):.4f} / {gp(m,'methods.summary.G_xdf_multilevel.bytes_total.median'):.0f} B")
        add("Method M median field / surface / bytes", lambda: f"{gp(m,'methods.summary.M_complete_adaptive.field_rmse.median'):.4f} / {gp(m,'methods.summary.M_complete_adaptive.surface_rmse.median'):.4f} / {gp(m,'methods.summary.M_complete_adaptive.bytes_total.median'):.0f} B")
        add("M aircraft high field RMSE / bytes", lambda: f"{gp(m,'methods.per_shape.aircraft_high.M_complete_adaptive.field_rmse'):.4f} / {gp(m,'methods.per_shape.aircraft_high.M_complete_adaptive.bytes_total'):.0f} B")
        add("Ablation 2 / 3 median field RMSE", lambda: f"{gp(m,'ablation_summary.2_base_plus_medium.field_rmse.median'):.4f} / {gp(m,'ablation_summary.3_base_plus_fine_residuals.field_rmse.median'):.4f}")
        add("Anisotropic L vs isotropic I median field RMSE", lambda: f"{gp(m,'methods.summary.L_anisotropic_multires.field_rmse.median'):.4f} / {gp(m,'methods.summary.I_spatial_poly_hierarchy.field_rmse.median'):.4f}")
        add("M quantization-certified leaf fraction (median)", lambda: gp(m,'methods.summary.M_complete_adaptive.quantization_certified_fraction.median'))
        add("LOD interpolation finite / monotone shapes", lambda: f"{gp(m,'lod.summary.shapes_all_interpolations_finite')}/{len(gp(m,'dataset.shapes',[]) or [])} finite, {gp(m,'lod.summary.shapes_monotone')} monotone")
        add("Scale-boundary probe max jump", lambda: gp(m,'checks.scale_boundary_continuity_probe.max_jump'))
        add("Prototype runtime (s)", lambda: gp(m,'runtime_seconds.total'))
    elif slug == "evolution":
        add("Shapes / train-held-out split", lambda: f"{len(gp(m,'dataset.shapes',[]))} shapes: {len(gp(m,'dataset.train_shapes',[]))} train / {len(gp(m,'dataset.heldout_shapes',[]))} held-out")
        add("Method A field / combined RMSE (median)", lambda: f"{gp(m,'methods.A_existing_neural_evolutionary.summary.all_shapes.field_rmse.median'):.4f} / {gp(m,'methods.A_existing_neural_evolutionary.summary.all_shapes.combined_error.median'):.4f}")
        add("Method B field / surface / bytes (median)", lambda: f"{gp(m,'methods.B_genetic_programming.summary.all_shapes.field_rmse.median'):.4f} / {gp(m,'methods.B_genetic_programming.summary.all_shapes.surface_rmse.median'):.4f} / {gp(m,'methods.B_genetic_programming.summary.all_shapes.bytes_total.median'):.0f} B")
        add("Method E neural field / mutation success (median)", lambda: f"{gp(m,'methods.E_neural_guidance.summary.all_shapes.field_rmse.median'):.4f} / {gp(m,'methods.E_neural_guidance.summary.all_shapes.mutation_success_rate.median'):.2f}")
        add("Method H transfer field / combined (median)", lambda: f"{gp(m,'methods.H_transfer_archive.summary.all_shapes.field_rmse.median'):.4f} / {gp(m,'methods.H_transfer_archive.summary.all_shapes.combined_error.median'):.4f}")
        add("Method I multires field / combined (median)", lambda: f"{gp(m,'methods.I_multiresolution.summary.all_shapes.field_rmse.median'):.4f} / {gp(m,'methods.I_multiresolution.summary.all_shapes.combined_error.median'):.4f}")
        add("Method K complete field / combined / bytes (median)", lambda: f"{gp(m,'methods.K_complete_hybrid.summary.all_shapes.field_rmse.median'):.4f} / {gp(m,'methods.K_complete_hybrid.summary.all_shapes.combined_error.median'):.4f} / {gp(m,'methods.K_complete_hybrid.summary.all_shapes.bytes_total.median'):.0f} B")
        add("K mutation success / Pareto front / query savings", lambda: f"{gp(m,'methods.K_complete_hybrid.summary.all_shapes.mutation_success_rate.median'):.2f} / {gp(m,'methods.K_complete_hybrid.summary.all_shapes.pareto_front_size.median'):.0f} / {100*gp(m,'methods.K_complete_hybrid.summary.all_shapes.query_savings_fraction.median',0):.0f}%")
        add("K held-out field / combined (median)", lambda: f"{gp(m,'methods.K_complete_hybrid.summary.heldout_shapes.field_rmse.median'):.4f} / {gp(m,'methods.K_complete_hybrid.summary.heldout_shapes.combined_error.median'):.4f}")
        def best_heldout():
            ms = gp(m, 'methods', {}) or {}
            rows = []
            for name, rec in ms.items():
                h = rec.get('summary', {}).get('heldout_shapes', {})
                f = h.get('field_rmse', {}).get('median')
                c = h.get('combined_error', {}).get('median')
                if f is not None and c is not None:
                    rows.append((name.split('_')[0], f, c))
            if not rows:
                return None
            bf = min(rows, key=lambda r: r[1]); bc = min(rows, key=lambda r: r[2])
            return f"{bf[0]} ({bf[1]:.4f}) / {bc[0]} ({bc[2]:.4f})"
        add("Best held-out field / combined method", best_heldout)
        def no_neural_delta():
            kn = gp(m, 'extra_ablations.K_no_neural.summary.all_shapes.field_rmse.median')
            kc = gp(m, 'extra_ablations.K_no_neural.summary.all_shapes.combined_error.median')
            kf = gp(m, 'methods.K_complete_hybrid.summary.all_shapes.field_rmse.median')
            kkc = gp(m, 'methods.K_complete_hybrid.summary.all_shapes.combined_error.median')
            if None in (kn, kc, kf, kkc):
                return None
            return f"{kn-kf:+.4f} / {kc-kkc:+.4f}"
        add("K-no-neural all-shape field / combined Δ vs K", no_neural_delta)
        add("K-no-multifidelity query savings (ablation)", lambda: f"{100*gp(m,'extra_ablations.K_no_multifidelity.summary.all_shapes.query_savings_fraction.median',0):.0f}% (vs {100*gp(m,'methods.K_complete_hybrid.summary.all_shapes.query_savings_fraction.median',0):.0f}%)")
        add("Neural pilot validation acc / search-time acc", lambda: f"{gp(m,'neural_guidance.training.validation.accuracy'):.3f} / {gp(m,'neural_guidance.actual_search_prediction_eval.K_complete_hybrid.weighted_accuracy'):.3f}")
        add("GPU surrogate held-out R2 / MAE ns", lambda: f"{gp(m,'gpu_cost_model.validation_metrics.r2'):.3f} / {gp(m,'gpu_cost_model.validation_metrics.mae_ns'):.3f}")
        add("Finalists valid / type-14 compatible fraction", lambda: f"{gp(m,'checks.final_programs_checked')} / {gp(m,'checks.type14_compatible_fraction'):.3f}")
        add("Determinism / checkpoint-resume equal", lambda: f"{gp(m,'checks.deterministic_fixed_seed_equal')} / {gp(m,'checks.checkpoint_resume_equal')}")
        add("Prototype runtime (s)", lambda: gp(m,'runtime_seconds.total'))
    elif slug == "cpsr":
        s = m.get("summary", {})
        up = m.get("upload_plan_summary", {})
        assets = m.get("assets", {})
        def asset(name, path):
            return gp(assets, f"{name}.{path}") if isinstance(assets, dict) else None
        def pct(a, b):
            try:
                return (1.0 - float(a) / float(b)) * 100.0
            except Exception:
                return None
        add("Existing assets compiled", "summary.assets_processed")
        add("Original runtime payload bytes (total)", "summary.total_original_runtime_field_payload_bytes")
        add("CPSR compiled bundle bytes (total)", "summary.total_cpsr_bundle_bytes")
        add("Total payload reduction (%)", lambda: pct(gp(s, "total_cpsr_bundle_bytes"), gp(s, "total_original_runtime_field_payload_bytes")))
        add("Original runtime upload bytes (total)", "summary.total_original_runtime_upload_bytes")
        add("CPSR upload bytes (total)", "summary.total_cpsr_upload_bytes")
        add("Total upload reduction (%)", lambda: pct(gp(s, "total_cpsr_upload_bytes"), gp(s, "total_original_runtime_upload_bytes")))
        add("All metadata exact", "summary.all_metadata_exact")
        add("Verified metadata items", "summary.total_verified_metadata_items")
        add("Field validation samples / max abs diff", lambda: f"{gp(s,'total_field_samples_scored')} / {gp(s,'max_field_abs_diff')}")
        add("Compile + pack time (ms, total)", "summary.total_compile_pack_ms")
        add("Original per-buffer uploads -> CPSR batches", lambda: f"{gp(up,'original_per_buffer_uploads')} -> {gp(up,'cpsr_batches')}")
        add("CPSR queue waits per buffer", "upload_plan_summary.queue_waits_per_buffer")
        add("Block-transform bundle KB (vs 12288.1 runtime KB)", lambda: round(asset("block_transform", "bundle.bundle_bytes") / 1024.0, 1) if asset("block_transform", "bundle.bundle_bytes") is not None else None)
        add("Tensor-train bundle KB (vs 8192.1 runtime KB)", lambda: round(asset("tensor_train", "bundle.bundle_bytes") / 1024.0, 1) if asset("tensor_train", "bundle.bundle_bytes") is not None else None)
        add("Recursive bundle KB (vs 1235.6 runtime KB)", lambda: round(asset("recursive", "bundle.bundle_bytes") / 1024.0, 1) if asset("recursive", "bundle.bundle_bytes") is not None else None)
        add("Neural-evolutionary bundle KB (vs 229.9 runtime KB)", lambda: round(asset("neural_evolutionary", "bundle.bundle_bytes") / 1024.0, 1) if asset("neural_evolutionary", "bundle.bundle_bytes") is not None else None)
        add("Adaptive bundle KB (vs 1027.9 runtime KB)", lambda: round(asset("adaptive", "bundle.bundle_bytes") / 1024.0, 1) if asset("adaptive", "bundle.bundle_bytes") is not None else None)
    elif slug == "temporal":
        storage = m.get("storage", {}) if isinstance(m, dict) else {}
        gpu = m.get("gpu_timings", {}) if isinstance(m, dict) else {}
        val = m.get("validation", {}) if isinstance(m, dict) else {}
        ra = m.get("random_access", {}) if isinstance(m, dict) else {}
        def fld(asset, scenario, t, field):
            return gp(m, f"validation.field_vs_transformed_reference.{asset}.{scenario}.{t}.{field}")
        def max_field(field):
            vals = []
            fv = gp(val, "field_vs_transformed_reference", {})
            for a in fv.values() if isinstance(fv, dict) else []:
                for s in a.values() if isinstance(a, dict) else []:
                    for t in s.values() if isinstance(s, dict) else []:
                        if isinstance(t, dict) and isinstance(t.get(field), (int, float)):
                            vals.append(float(t[field]))
            return max(vals) if vals else None
        def sum_sign_mismatch():
            total = 0
            fv = gp(val, "field_vs_transformed_reference", {})
            for a in fv.values() if isinstance(fv, dict) else []:
                for s in a.values() if isinstance(a, dict) else []:
                    for t in s.values() if isinstance(s, dict) else []:
                        total += int(t.get("sign_mismatch_count", 0) or 0)
            return total
        def max_normal(field):
            vals = []
            nv = gp(val, "normal_vs_transformed_reference", {})
            for a in nv.values() if isinstance(nv, dict) else []:
                for s in a.values() if isinstance(a, dict) else []:
                    for t in s.values() if isinstance(s, dict) else []:
                        if isinstance(t.get(field), (int, float)):
                            vals.append(float(t[field]))
            return max(vals) if vals else None
        def gpu_t(asset, scenario, t=None):
            node = gpu.get(asset, {}).get(scenario) if isinstance(gpu, dict) else None
            if scenario == "static_baseline":
                return node.get("best_march_ms") if isinstance(node, dict) else None
            if isinstance(node, dict) and t is not None:
                entry = node.get(t)
                return entry.get("best_march_ms") if isinstance(entry, dict) else None
            return None
        add("Measured GPU", lambda: m.get("gpu_device"))
        add("RuntimeParams ABI bytes baseline -> motion (+delta)", lambda: f"{gp(m,'runtime_params_baseline_bytes')} -> {gp(m,'runtime_params_bytes')} (+{gp(m,'runtime_params_motion_abi_delta_bytes')} B)")
        add("Motion sidecar bytes (rigid / similarity)", lambda: f"{gp(m,'sidecars.rigid.file_bytes')} / {gp(m,'sidecars.similarity.file_bytes')}")
        add("Rabbit hybrid asset file bytes", "storage.rabbit_hybrid.core_bytes_from_actual_file_size")
        add("Modeled independent-frame count K", "storage.rabbit_hybrid.k_independent_frames")
        add("Modeled K-frame baseline bytes (rabbit)", "storage.rabbit_hybrid.modeled_baseline_k_core_bytes")
        add("Core + rigid sidecar bytes (rabbit)", "storage.rabbit_hybrid.total_with_rigid_sidecar_bytes")
        add("Modeled K-frame storage reduction factor (rabbit, rigid)", "storage.rabbit_hybrid.total_with_motion_reduction_vs_modeled_k_core.rigid")
        add("Rabbit hybrid static GPU (ms)", lambda: gp(gpu, "rabbit_hybrid.static_baseline.best_march_ms"))
        add("Rabbit hybrid rigid t=0.25 / 0.50 / 0.75 (ms)", lambda: f"{gpu_t('rabbit_hybrid','rigid','0.25')} / {gpu_t('rabbit_hybrid','rigid','0.50')} / {gpu_t('rabbit_hybrid','rigid','0.75')}")
        add("Rabbit hybrid similarity t=0.50 (ms)", lambda: gpu_t("rabbit_hybrid", "similarity", "0.50"))
        add("Analytical primitive static / rigid t=0.50 (ms)", lambda: f"{gp(gpu,'analytical_primitive.static_baseline.best_march_ms')} / {gpu_t('analytical_primitive','rigid','0.50')}")
        add("Field max abs error vs transformed reference", lambda: max_field("max_abs_error"))
        add("Field RMS error max", lambda: max_field("rms_error"))
        add("Sign mismatches across validation points/timestamps", lambda: sum_sign_mismatch())
        add("Normal mean angular error max (deg)", lambda: max_normal("mean_deg"))
        add("Sidecar vs CLI render pixel-identical", "validation.sidecar_vs_cli_pixel_identical")
        add("Identity t=0/t=1 max pixel diff", lambda: max(gp(val, "identity_pixel_checks.motion_t0.max_abs_pixel_diff_vs_static", 0), gp(val, "identity_pixel_checks.motion_t1_identity.max_abs_pixel_diff_vs_static", 0)))
        add("Shuffled timestamp render pixel-identical", "random_access.shuffled_render_pixel_identical")
        add("Reverse-order query max abs diff", "random_access.query_reverse_order_max_abs_diff")
    elif slug == "runtime":
        wl = "workloads.neutral_finest_640x480"
        wl2 = "workloads.neutral_finest_320x240"
        wl3 = "workloads.neutral_auto_480x360"
        wl4 = "workloads.glass_auto_320x240"
        add("Measured GPU", "hardware_gpu")
        add("Direct GPU asset (MiB)", "memory.direct_gpu_asset_mib")
        add("Cache GPU asset (MiB)", "memory.cache_gpu_asset_mib")
        add("GPU asset overhead (MiB)", "memory.gpu_asset_overhead_mib")
        add("Direct runtime field (KB)", "memory.direct_runtime_field_kb")
        add("Cache runtime field (KB)", "memory.cache_runtime_field_kb")
        add("Serialized TT file bytes (direct/cache)", lambda: f"{gp(m,'memory.serialized_file_bytes_direct')} / {gp(m,'memory.serialized_file_bytes_cache')}")
        add("One-time prepare/cold overhead (ms)", "one_time_overhead_ms")
        add("Neutral LOD1 640x480 direct (ms)", f"{wl}.direct.profile.bestMarchMs")
        add("Neutral LOD1 640x480 cache (ms)", f"{wl}.cache.profile.bestMarchMs")
        add("Neutral LOD1 640x480 speedup", f"{wl}.march_speedup")
        add("Break-even frames (640x480, safety 1.25)", "policy.break_even.neutral_finest_640x480.required_frames_safety_1_25")
        add("Neutral LOD1 320x240 direct / cache (ms)", lambda: f"{gp(m,f'{wl2}.direct.profile.bestMarchMs')} / {gp(m,f'{wl2}.cache.profile.bestMarchMs')}")
        add("Neutral auto 480x360 direct / cache (ms)", lambda: f"{gp(m,f'{wl3}.direct.profile.bestMarchMs')} / {gp(m,f'{wl3}.cache.profile.bestMarchMs')}")
        add("Glass auto 320x240 direct / cache (ms)", lambda: f"{gp(m,f'{wl4}.direct.profile.bestMarchMs')} / {gp(m,f'{wl4}.cache.profile.bestMarchMs')}")
        add("Glass auto 320x240 speedup", f"{wl4}.march_speedup")
        add("Random-query 1024 max abs diff", "random_access.value_comparison.max_abs_diff")
        add("Random-query 1024 RMS diff", "random_access.value_comparison.rms_abs_diff")
        add("Visual equiv 640x480 max channel diff", "visual_equivalence.neutral_finest_640x480.max_abs_channel_diff")
    elif slug == "traversal":
        add("Hit-mask agreement (%)", "comparison.hit_mask_agreement_pct")
        add("Rendered-frame PSNR (dB)", "comparison.render_psnr_db")
        add("Baseline field evaluations", "baseline_sphere_trace.total_field_evaluations")
        add("Hierarchy-first field evaluations", "hierarchy_first_traversal.total_field_evaluations")
        add("Field-eval reduction (%)", "comparison.field_eval_reduction_pct")
        add("Avg steps/pixel (baseline)", "baseline_sphere_trace.avg_field_evaluations_all_pixels")
        add("Avg steps/pixel (hierarchy-first)", "hierarchy_first_traversal.avg_field_evaluations_all_pixels")
        add("Root-box miss eval reduction (%)", "work_breakdown.root_box_miss_ray_field_eval_reduction_pct")
        add("Octree nodes / leaves", lambda: f"{gp(m,'octree.node_count')} / {gp(m,'octree.leaf_count')}")
        add("Conservative samples / violations", lambda: f"{gp(m,'conservative_validation.samples')} / {gp(m,'conservative_validation.violations')}")
        add("CPU trace time baseline (s)", "baseline_sphere_trace.cpu_trace_time_sec")
        add("CPU trace time hierarchy-first (s)", "hierarchy_first_traversal.cpu_trace_time_sec")
        add("CPU time ratio hierarchy/base", "comparison.cpu_time_ratio_hierarchy_over_baseline")
        add("AABB slab tests", "hierarchy_first_traversal.aabb_tests")
    elif slug == "self_refining":
        stages = gp(m, "staged_refinement.strategies.surface_energy.stages", [])
        def stage(frac, key):
            for s in stages or []:
                if abs(float(s.get("budget_fraction", -1)) - frac) < 1e-9:
                    if key == "bytes":
                        return gp(s, "payload.payload_zlib_bytes")
                    return gp(s, f"metrics.{key}")
            return None
        add("Foundation zlib bytes", "foundation.payload_zlib_bytes")
        add("Foundation linear field RMS", "foundation.linear_predictor_metrics.field_rms")
        add("Foundation cubic field RMS", "foundation.cubic_predictor_metrics.field_rms")
        add("5% detail payload bytes", lambda: stage(0.05, "bytes"))
        add("5% detail surface RMS", lambda: stage(0.05, "surface_rms"))
        add("10% detail payload bytes", lambda: stage(0.10, "bytes"))
        add("10% detail surface RMS", lambda: stage(0.10, "surface_rms"))
        add("Full INT8 payload bytes", "full_detail_int8.metrics.total_payload_bytes")
        add("Full INT8 field RMS", "full_detail_int8.metrics.field_rms")
        add("Full INT8 surface RMS", "full_detail_int8.metrics.surface_rms")
        add("Full INT8 normal mean (deg)", "full_detail_int8.metrics.normal_mean_deg_vs_refgrid")
        add("Full INT8 IoU", "full_detail_int8.metrics.iou")
        add("Full INT16 payload bytes", "full_detail_int16.metrics.total_payload_bytes")
        add("On-demand surface encoded bytes", "memory_footprint.ondemand_surface_encoded_bytes")
        add("On-demand surface decoded cache bytes", "memory_footprint.ondemand_surface_decoded_bytes")
        add("On-demand blocks materialized (12k queries)", "on_demand.surface_queries.final.blocks_cached_total")
        add("On-demand block nodes generated", "on_demand.surface_queries.final.block_nodes_generated")
        add("Full plan block node generations", "on_demand.full_lattice_node_generations")
        add("Lazy-vs-full max abs diff", "on_demand.max_lazy_vs_full_lattice_abs_diff")
    elif slug == "autonomous_research":
        mm = data.get("metrics", {})
        keys = [
            "Catalogue entries (production + prototypes)",
            "Benchmark shapes (train / heldout)",
            "Shared per-shape search budget",
            "Pilot evaluations / observed failure labels",
            "Best development mean test max error",
            "Manual selection mean test max error / bytes",
            "Hypotheses generated / supported subset / rejected / inconclusive",
            "Cross-geometry transfer heldout mean test error",
            "Heldout oracle portfolio mean test error",
            "Heldout cold search mean test error / evals",
            "Reproducibility selected specs/metrics equal",
            "Checkpoint cancel/resume passed",
            "Actual Vulkan finalists ok",
            "Actual GPU eval mean ns/point / march ms (96x72)",
            "Max CPU/GPU abs diff",
            "Production inventory unchanged",
            "Total prototype runtime (s)",
        ]
        for k in keys:
            if k in mm:
                out.append((k, str(mm[k])))
    elif slug == "runtime_scheduler":
        mm = data.get("metrics", {})
        keys = [
            "Scenes / strategies",
            "Baseline mean GPU ms/frame (frame0)",
            "Best mean GPU frame0 strategy",
            "Best >=40 dB mean GPU strategy",
            "Hierarchical pruning mean GPU / speedup",
            "Adaptive LOD mean GPU / speedup",
            "Active compaction mean GPU / speedup",
            "Persistent queue mean GPU / speedup",
            "Wavefront mean GPU / speedup",
            "Temporal mean GPU / rapid worst",
            "Frame-budget mean GPU / PSNR",
            "Budget sweep compliant / total",
            "Plan cost model heldout R2 / MAE (ms)",
            "Pass cost model heldout R2 / MAE (ms)",
            "Max VGPRs / spilled VGPRs",
            "Adversarial overflow checks passed",
            "Workgroup / persistent mapping rows",
            "Total prototype runtime (s)",
        ]
        for k in keys:
            if k in mm:
                out.append((k, str(mm[k])))
    elif slug == "universal_compiler":
        mm = data.get("metrics", {})
        keys = [
            "Families audited / GPU-supported",
            "Family audit max GPU–CPU diff",
            "Pass ablation repeated nodes",
            "Pass ablation USIR bytes",
            "Pass ablation GPU eval ns/pt",
            "Target modules / variants valid",
            "Cost-model kernels / held-out",
            "Cost-model held-out R² eval / march",
            "Planner budget-feasible runs",
            "Precision mean payload reduction (%)",
            "Selected test topology exact",
            "Selected mean occupancy IoU / thin recall",
            "Selected mean GPU ray hit IoU",
            "LOD trim / GPU LOD levels",
            "Serialization/cache checks",
            "Cache first vs hit wall (ms)",
            "End-to-end budget met",
            "Selected median GPU eval / march",
            "Selected names",
            "Total prototype runtime (s)",
        ]
        for k in keys:
            if k in mm:
                out.append((k, fmt_value(mm[k]) if not isinstance(mm[k], str) else mm[k]))
    elif slug == "information_theory":
        ex = data.get("experiments", {})
        e1 = ex.get("existing_baselines", {}).get("summary", {})
        e2 = ex.get("mdl_representation_selection", {}).get("summary", {})
        e3 = ex.get("entropy_structural_compression", {}).get("summary", {})
        e4 = ex.get("conditional_spatial_coding", {}).get("summary", {})
        e5 = ex.get("adaptive_quantization", {}).get("summary", {})
        e6 = ex.get("sensitivity_bit_allocation", {}).get("summary", {})
        e7 = ex.get("predictive_residual_coding", {}).get("summary", {})
        e8 = ex.get("hierarchical_entropy_coding", {}).get("summary", {})
        e9 = ex.get("joint_rate_distortion", {}).get("summary", {})
        e10 = ex.get("joint_storage_gpu_execution", {}).get("summary", {})
        es = data.get("practical_estimator", {}).get("summary", {})
        add("Benchmark shapes / methods", lambda: f"{data.get('dataset', {}).get('shape_count')} / 10 experiments")
        add("Conditional lower bound mean bytes", lambda: f"{es.get('mean_conditional_total_bytes', 0):.2f} B")
        add("Statistical entropy estimate mean bytes", lambda: f"{es.get('mean_statistical_entropy_bytes_no_metadata', 0):,.0f} B")
        add("USIR d18 baseline mean bytes / best practical", lambda: f"{es.get('mean_baseline_bytes', 0):,.0f} / {es.get('mean_best_practical_target_bytes', 0):,.0f} B")
        add("Predictability / structural reuse", lambda: f"{es.get('mean_predictability_fraction_context', 0)*100:.1f}% / {es.get('mean_structural_reuse_fraction', 0)*100:.1f}%")
        add("E1 existing baselines mean bytes", lambda: f"{e1.get('mean_complete_zlib_bytes_across_methods', 0):,.0f} B")
        add("E2 MDL bytes / test RMS / test pass", lambda: f"{e2.get('rules', {}).get('mdl_bytes_target', {}).get('mean_zlib_bytes', 0):,.0f} B / {e2.get('rules', {}).get('mdl_bytes_target', {}).get('mean_test_rms', 0):.4f} / {e2.get('rules', {}).get('mdl_bytes_target', {}).get('test_target_pass_count')}/{data.get('dataset', {}).get('shape_count')}")
        add("E2 MDL saving vs error-only", lambda: f"{e2.get('mdl_saves_bytes_vs_error_only', 0):,.0f} B")
        add("E3 dictionary saving vs independent", lambda: f"{e3.get('dictionary_saving_vs_independent_mean', 0):,.0f} B (reuse {e3.get('dictionary_reuse_fraction_mean', 0)*100:.1f}%)")
        add("E4 spatial prediction zlib saving / context delta_linear", lambda: f"{e4.get('spatial_prediction_savings', {}).get('zlib', {}).get('saving_fraction', 0)*100:.1f}% / {e4.get('context_conditioning_savings', {}).get('delta_linear', {}).get('saving_bytes', 0):,.0f} B")
        add("E5 adaptive mean4 RMS uniform vs feature", lambda: f"{e5.get('methods', {}).get('adaptive_bitpack_uniform_b4', {}).get('mean_surface_rms', 0):.4f} vs {e5.get('methods', {}).get('adaptive_feature_bits_mean4', {}).get('mean_surface_rms', 0):.4f}")
        add("E6 sensitivity mean5 RMS / bytes vs uniform5", lambda: f"{e6.get('methods', {}).get('sensalloc_sensitivity_mean5', {}).get('mean_surface_rms', 0):.4f} / {e6.get('methods', {}).get('sensalloc_sensitivity_mean5', {}).get('mean_complete_zlib_bytes', 0):,.0f} vs {e6.get('methods', {}).get('sensalloc_uniform_mean5', {}).get('mean_surface_rms', 0):.4f} / {e6.get('methods', {}).get('sensalloc_uniform_mean5', {}).get('mean_complete_zlib_bytes', 0):,.0f}")
        add("E7 best residual method", lambda: str(e7.get("best_method_by_mean_bytes")))
        add("E8 hierarchical saving vs independent zlib", lambda: f"{e8.get('best_hierarchical_zlib_or_huf', {}).get('saving_vs_independent_zlib', 0):,.0f} B")
        add("E9 RD target bytes vs baseline saving", lambda: f"{e9.get('mean_target_constrained_min_bytes', 0):,.0f} vs {e9.get('mean_baseline_best_target_bytes', 0):,.0f} B (save {e9.get('rd_optimization_saving_vs_baseline_mean_bytes', 0):,.0f} B)")
        add("E10 GPU march ms fp32/fp16/int8/int4", lambda: " / ".join(f"{e10.get('formats', {}).get(k, {}).get('mean_gpu_march_ms', 0):.4f}" for k in ("fp32", "fp16", "int8", "int4")))
        add("E10 serialized zlib B fp32/int4", lambda: f"{e10.get('formats', {}).get('fp32', {}).get('mean_serialized_zlib_bytes', 0):,.0f} / {e10.get('formats', {}).get('int4', {}).get('mean_serialized_zlib_bytes', 0):,.0f} B")
        add("Production baseline files / hash", lambda: f"{data.get('production_baseline_hashes', {}).get('file_count')} / {str(data.get('production_baseline_hashes', {}).get('combined_sha256', ''))[:12]}")
        return out[:20]
    elif slug == "procedural_discovery":
        s = data.get("summary", {})
        add("Benchmark shapes / grammar operators", lambda: f"{s.get('shape_count')} / {s.get('grammar_ops')}")
        add("Primitive discovery test pass / mean test RMS", lambda: f"{s.get('primitive_discovery_test_passed')}/{s.get('shape_count')} / {s.get('primitive_discovery_mean_test_rms', 0):.4f}")
        add("Final procedural pass / mean zlib B / mean RMS", lambda: f"{s.get('procedural_final_test_passed')}/{s.get('shape_count')} / {s.get('procedural_final_mean_zlib_bytes', 0):,.1f} B / {s.get('procedural_final_mean_test_rms', 0):.4f}")
        add("Symbolic / recursive test passes", lambda: f"{s.get('symbolic_test_passed')}/{s.get('shape_count')} / {s.get('recursive_test_passed')}/{s.get('shape_count')}")
        add("Symmetry / repetition folding bytes saved", lambda: f"{s.get('symmetry_folding_savings_bytes_total', 0)} / {s.get('repetition_folding_savings_bytes_total', 0)} raw B")
        add("E-graph redundant-suite raw bytes saved", lambda: f"{s.get('optimizer_egraph_bytes_saved_total_raw', 0):,} B")
        add("Cross-object library zlib saved / reuse / verified", lambda: f"{s.get('library_full_zlib_saved_bytes', 0):,.0f} B / {s.get('library_full_reuse_fraction', 0)*100:.1f}% / {s.get('library_verified')}")
        add("Offline neural top1 / top3 / runtime params", lambda: f"{s.get('neural_synthetic_top1', 0)*100:.1f}% / {s.get('neural_synthetic_top3', 0)*100:.1f}% / 0")
        add("Vulkan eval/march compiled / max CPU-GPU diff", lambda: f"{s.get('gpu_eval_compiled_ok')}/{s.get('shape_count')} & {s.get('gpu_march_compiled_ok')}/{s.get('shape_count')} / {s.get('gpu_max_cpu_diff', 0):.2e}")
        add("Selection procedural / mean zlib B / test passes", lambda: f"{s.get('selection_procedural_selected')}/{s.get('shape_count')} / {s.get('selection_selected_mean_zlib_bytes', 0):,.1f} B / {s.get('selection_test_passed')}/{s.get('shape_count')}")
        add("Best existing mean zlib B / selection savings", lambda: f"{s.get('selection_best_existing_mean_zlib_bytes', 0):,.1f} B / {s.get('selection_savings_bytes_vs_best_existing', 0):,.1f} B")
        add("Multi-seed shapes/runs / calibration Brier / failures", lambda: f"{s.get('multiseed_shapes')}/{s.get('multiseed_runs')} / {s.get('calibration_brier', 0):.3f} / {s.get('failure_case_count')}")
        add("Production baseline files / hash", lambda: f"{data.get('production_inventory', {}).get('file_count')} / {str(data.get('production_inventory', {}).get('combined_sha256', ''))[:12]}")
        return out[:20]
    elif slug == "geometry_evolution":
        s = data.get("summary", {})
        ex = data.get("experiments", {})
        def fbytes(v, nd=1):
            try: return f"{float(v):,.{nd}f}"
            except Exception: return "0"
        def fnum(v, nd=4):
            try: return f"{float(v):.{nd}f}"
            except Exception: return "0"
        add("Benchmark shapes / typed operations", lambda: f"{s.get('shapes')} / {s.get('typed_operations')}")
        add("Existing baselines / main candidates", lambda: f"{s.get('existing_baselines')} / {s.get('main_candidates_evaluated')}")
        add("Main Pareto / feasible / QD bins", lambda: f"{s.get('main_pareto_archive_size')} / {s.get('main_feasible_archive_size')} / {s.get('main_qd_bins')}")
        add("Main best bytes / RMS / feasible", lambda: f"{fbytes((s.get('main_best_by_bytes') or {}).get('bytes'),1)} B / {fnum((s.get('main_best_by_bytes') or {}).get('surface_rms'))} / {(s.get('main_best_by_bytes') or {}).get('feasible')}")
        add("Composition combos / meaningful / dominate", lambda: f"{s.get('composition_combinations')} / {s.get('composition_meaningful_advantages')} / {s.get('composition_hybrid_dominates_base')}")
        add("Hypotheses tested / supported / rejected", lambda: f"{s.get('hypotheses_tested')} / {s.get('hypotheses_supported')} / {s.get('hypotheses_rejected')}")
        add("CEGIS RMS reduction / feasible gain", lambda: f"{fnum(s.get('cegis_rms_reduction'))} / {1 if s.get('cegis_better_than_random') else 0}")
        add("Transfer domains / templates", lambda: f"{s.get('transfer_domains')} / {ex.get('E10_transfer',{}).get('transfer_template_count')}")
        add("Offline neural test corr / gain", lambda: f"{fnum(s.get('neural_test_corr'),3)} / {fnum(s.get('neural_selection_gain'),3)}")
        add("Final evolved finalists / ablation variants", lambda: f"{s.get('final_evolved_algorithms_benchmarked')} / {s.get('ablation_variants')}")
        add("Vulkan rows / surrogate-actual corr", lambda: f"{s.get('final_benchmark_gpu_actual_rows')} / {fnum(s.get('gpu_surrogate_actual_correlation'),3)}")
        add("Promotion statuses", lambda: ", ".join(s.get("promotion_gate_statuses", [])))
        add("Algorithm library verified", lambda: f"{s.get('algorithm_library_count')} / {s.get('algorithm_library_verified')}")
        add("Production baseline files / hash", lambda: f"{data.get('production_inventory', {}).get('file_count')} / {str(data.get('production_inventory', {}).get('combined_sha256', ''))[:12]}")
        return out[:16]
    elif slug == "universal_geometry_compiler":
        ex = data.get("experiments", {})
        e1 = ex.get("existing_sdf_only_pipeline", {}).get("summary", {})
        e2 = ex.get("specialized_without_interoperability", {}).get("summary", {})
        e3 = ex.get("unified_representation_graph", {}).get("summary", {})
        e4 = ex.get("hybrid_spatial_decomposition", {}).get("summary", {})
        e5 = ex.get("cross_representation_compilation", {}).get("summary", {})
        e6 = ex.get("automatic_execution_strategy_selection", {}).get("summary", {})
        e7 = ex.get("unified_gpu_dispatch", {}).get("summary", {})
        e8 = ex.get("specialized_gpu_pipelines", {}).get("summary", {})
        e9 = ex.get("representation_specific_lod", {}).get("summary", {})
        e10 = ex.get("combined_universal_system", {}).get("summary", {})
        abl = data.get("ablations", {})
        ser = abl.get("serialization", {})
        add("Benchmark shapes / contract families", lambda: f"{data.get('dataset', {}).get('shape_count')} / {len(data.get('representation_contracts', {}))}")
        add("Conversion graph nodes / edges", lambda: f"{e5.get('graph_nodes')} / {e5.get('graph_edges')} ({e5.get('exact_edges')} exact)")
        add("E1 SDF-only test RMS / mean zlib B / test pass", lambda: f"{e1.get('mean_test_surface_rms', 0):.4f} / {e1.get('mean_container_zlib_bytes', 0):,.0f} B / {e1.get('target_passed_test')}/{e1.get('shapes')}")
        add("E2 specialized winners test pass / val feasible", lambda: f"{e2.get('winners_test_pass')}/{e2.get('shapes')} / {e2.get('winners_validation_feasible')}/{e2.get('shapes')}")
        add("E3 unified graph test pass / mean RMS / mean zlib B", lambda: f"{e3.get('test_target_passed')}/{e3.get('shapes')} / {e3.get('mean_test_surface_rms', 0):.4f} / {e3.get('mean_container_zlib_bytes', 0):,.0f} B")
        add("Canonical hybrid objects with all boundaries passed", lambda: f"{e3.get('hybrid_objects_boundaries_passed')}/{e3.get('hybrid_objects')}")
        add("E4 auto boundary links passed (mean) / all-pass shapes", lambda: f"{e4.get('mean_boundary_links_passed', 0):.2f}/{e4.get('mean_boundary_links_total', 0):.0f} / {e4.get('boundary_all_passed_shapes')}/14")
        add("E5 conversions ok / cross-rep zlib bytes saved", lambda: f"{e5.get('conversion_cases_ok')}/{e5.get('conversion_cases_attempted')} / {e5.get('cross_rep_opt_total_bytes_saved_zlib', 0):,} B on {e5.get('cross_rep_opt_shapes_changed')}/14 shapes")
        add("E6 changed assignments / mean auto-vs-fixed speedup", lambda: f"{e6.get('objects_with_changed_assignment')}/5 / {e6.get('mean_speedup_auto_vs_fixed', 0):.3f}x")
        add("E7 unified GPU mean ms / faster/4", lambda: f"{e7.get('mean_unified_gpu_ms', 0):.4f} / {e7.get('unified_faster_count')}/4")
        add("E8 specialized GPU mean ms / dispatches / faster/4", lambda: f"{e8.get('mean_specialized_total_gpu_ms', 0):.4f} / {e8.get('mean_dispatch_count', 0):.2f} / {e8.get('specialized_faster_count')}/4")
        add("E9 LOD family ladders / transitions measured", lambda: f"{len(e9)} / {sum(int(v.get('mean_rms_improves_rate') is not None) for v in e9.values())} families")
        add("E10 combined test pass / mean RMS / total zlib B", lambda: f"{e10.get('test_target_passed')}/{e10.get('shapes')} / {e10.get('mean_test_surface_rms', 0):.4f} / {e10.get('total_container_zlib_bytes', 0):,} B")
        add("E10 precision LOD changed / feasible / mean bytes saved", lambda: f"{e10.get('precision_lod_fp16_changed')}/16 / {e10.get('precision_lod_fp16_feasible')}/16 / {e10.get('precision_lod_mean_zlib_saved', 0):.1f} B")
        add("UGC1 deterministic / optional / mandatory / corrupt / version checks", lambda: "; ".join(str(ser.get(k)) for k in ("deterministic_repeat_equal", "unknown_optional_region_skipped", "unknown_mandatory_region_rejected", "corrupted_crc_rejected", "newer_minor_forward_compatible", "newer_major_rejected")))
        add("Synthetic pass raw bytes saved / regions removed", lambda: f"{(abl.get('synthetic_cross_representation_optimization') or {}).get('bytes_saved_raw', 0):,} B / 1")
        add("Production baseline files / hash prefix", lambda: f"{data.get('production_baseline_hashes', {}).get('file_count')} / {str(data.get('production_baseline_hashes', {}).get('combined_sha256', ''))[:12]}")
        return out[:20]
    elif slug == "universal_geometry":
        ov = data.get("overall", {})
        fam = {r["family"]: r for r in ov.get("family_summary_rows", [])}
        sdf = fam.get("sdf_baseline", {})
        counts = ov.get("counts", {})
        e2 = data.get("experiments", {}).get("general_implicit_functions", {}).get("summary", {})
        e3 = data.get("experiments", {}).get("parametric_patch_representations", {}).get("summary", {})
        e9 = data.get("experiments", {}).get("adaptive_representation_selection", {}).get("summary", {})
        e11 = data.get("experiments", {}).get("joint_representation_and_compression", {}).get("summary", {})
        add("Benchmark shapes / families / configs", lambda: f"{data.get('dataset', {}).get('shape_count')} / {len(fam)} / {len(data.get('configuration_catalog', []))}")
        add("Shared target RMS / max", lambda: "0.025 / 0.09")
        add("USIR SDF test RMS / complete zlib bytes", lambda: f"{sdf.get('mean_test_surface_rms', 0):.4f} / {sdf.get('mean_zlib_bytes', 0):,.0f} B")
        add("SDF validation / test target pass", lambda: f"{sdf.get('val_pass_count')}/{sdf.get('shapes')} / {sdf.get('test_pass_count')}/{sdf.get('shapes')}")
        add("SDF test Pareto-optimal / alternative byte wins", lambda: f"{counts.get('sdf_pareto_optimal_test')}/{counts.get('shapes')} / {counts.get('non_sdf_validation_bytes_better')}/{counts.get('shapes')}")
        add("Best non-SDF mean test RMS", lambda: (lambda r: f"{r['family']} ({r.get('mean_test_surface_rms', 0):.4f})")(min([r for r in fam.values() if r["family"] != "sdf_baseline" and r.get("mean_test_surface_rms") is not None], key=lambda r: r["mean_test_surface_rms"])) if fam else None)
        add("Fourier / compact RBF / local Hermite mean test RMS", lambda: f"{e2.get('fourier_spectral', {}).get('mean_test_rms', 0):.4f} / {e2.get('compact_rbf', {}).get('mean_test_rms', 0):.4f} / {fam.get('local_hermite', {}).get('mean_test_surface_rms', 0):.4f}")
        add("Bezier mean surface RMS / seam gap / normal deg", lambda: f"{e3.get('mean_test_rms', 0):.4f} / {e3.get('mean_seam_gap_rms', 0):.4f} / {e3.get('mean_seam_normal_deg', 0):.1f}")
        add("Adaptive selection mean test RMS / bytes / boundary RMS", lambda: f"{e9.get('mean_test_rms', 0):.4f} / {e9.get('mean_zlib_bytes', 0):,.0f} B / {e9.get('mean_boundary_surface_rms', 0):.4f}")
        add("Shared dict degree-3 patch saving", lambda: f"{(e11.get('shared_dictionary') or {}).get('dataset_total_saving_fraction', 0) * 100:.1f}%")
        add("Quantization mean byte reduction / pass retention", lambda: f"{(e11.get('quantization_ablation') or {}).get('mean_bytes_reduction_fraction', 0) * 100:.1f}% / {(e11.get('quantization_ablation') or {}).get('pass_retention_count')}/{(e11.get('quantization_ablation') or {}).get('base_pass_count')}")
        add("Actual GPU representative rows / max CPU-GPU diff", lambda: f"{len(data.get('ablations', {}).get('gpu_representative_rows', []))} / {max([g.get('cpu_gpu_max_abs_diff') or 0 for g in data.get('ablations', {}).get('gpu_representative_rows', [])] or [0]):.2e}")
        return out[:16]
    else:
        allm = flatten_metrics(m)
        return select_metrics(slug, allm, 12)
    return out[:20]


def to_list(v):
    if isinstance(v, list):
        return [str(x) for x in v if str(x).strip()]
    if isinstance(v, dict):
        out = []
        for k, x in v.items():
            if isinstance(x, (str, int, float, bool)):
                out.append(f"{k}: {x}")
        return out
    if isinstance(v, str) and v.strip():
        return [v.strip()]
    return []


def normalize_report(report):
    r = str(report or "").strip()
    if r.startswith("docs/report/"):
        r = r[len("docs/report/"):]
    elif r.startswith("docs/"):
        r = "../" + r[len("docs/"):]
    return r


def algorithm_of(data, default):
    alg = data.get("algorithm", default)
    if isinstance(alg, dict):
        return str(alg.get("name") or alg.get("title") or json.dumps(alg)[:160])
    return str(alg)


def flatten_figures(raw):
    out = []
    if isinstance(raw, dict):
        if any(k in raw for k in ("path", "file", "src", "name")):
            out.append(raw)
        else:
            for v in raw.values():
                out.extend(flatten_figures(v))
    elif isinstance(raw, list):
        for v in raw:
            out.extend(flatten_figures(v))
    elif isinstance(raw, str):
        out.append({"path": raw})
    return out


def figures_of(data):
    raw = data.get("figures") or []
    entries = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, str):
                entries.append({"path": v, "caption": k.replace("_", " ")})
            elif isinstance(v, dict):
                vv = dict(v)
                vv.setdefault("caption", k.replace("_", " "))
                entries.append(vv)
            elif isinstance(v, list):
                entries.extend(flatten_figures(v))
    elif isinstance(raw, list):
        entries.extend(flatten_figures(raw))
    out = []
    seen = set()
    for f in entries:
        if not isinstance(f, dict):
            continue
        path = f.get("path") or f.get("file") or f.get("src") or f.get("name") or ""
        stem = Path(str(path)).stem
        if not stem:
            continue
        p = FIG / f"{stem}.png"
        if not p.exists():
            candidates = list(FIG.glob(f"*{stem}*.png")) if FIG.exists() else []
            if candidates:
                p = candidates[0]
            else:
                continue
        real = p.resolve()
        if real in seen:
            continue
        seen.add(real)
        cap = f.get("caption") or f.get("description") or f.get("title") or f.get("kind") or stem.replace("_", " ")
        out.append((p.stem, p, str(cap)))
    return out


def animations_of(data, slug=""):
    """Optional prototype web animation metadata (currently temporal motion clips)."""
    raw = data.get("animations")
    if not raw and slug:
        anim_file = PROTO / f"{slug}_animations.json"
        if anim_file.exists():
            try:
                raw = json.loads(anim_file.read_text()).get("animations", [])
            except Exception:
                raw = []
    if isinstance(raw, dict):
        raw = raw.get("animations", [])
    out = []
    if not isinstance(raw, list):
        return out
    for a in raw:
        if not isinstance(a, dict):
            continue
        path = a.get("path") or a.get("file") or a.get("src") or ""
        if not path:
            continue
        out.append({
            "id": str(a.get("id") or Path(path).stem),
            "title": str(a.get("title") or Path(path).stem.replace("_", " ")),
            "description": str(a.get("description") or a.get("caption") or ""),
            "path": str(path),
            "poster": str(a.get("poster") or ""),
            "width": int(a.get("width") or 480),
            "height": int(a.get("height") or 360),
            "fps": int(a.get("fps") or 24),
            "frames": int(a.get("frames") or 0),
            "duration_sec": float(a.get("duration_sec") or a.get("durationSec") or 0),
            "bytes": int(a.get("bytes") or 0),
            "loop": bool(a.get("loop", True)),
        })
    return out


def load():
    items = []
    seen = set()
    for slug in ORDER:
        p = PROTO / f"{slug}_results.json"
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text())
        except Exception as e:
            print(f"warning: cannot parse {p}: {e}")
            continue
        seen.add(slug)
        short, title, report, blurb = META.get(slug, (slug.upper(), slug, "", ""))
        data["report"] = normalize_report(data.get("report", report))
        data.setdefault("algorithm", title)
        data.setdefault("status", "measured prototype")
        items.append((slug, short, title, report, blurb, data))
    if PROTO.exists():
        for p in sorted(PROTO.glob("*_results.json")):
            slug = p.name.replace("_results.json", "")
            if slug in seen:
                continue
            try:
                data = json.loads(p.read_text())
            except Exception:
                continue
            short, title, report, blurb = META.get(slug, (slug.upper(), slug, "", ""))
            data["report"] = normalize_report(data.get("report", report))
            items.append((slug, short, title, report, blurb, data))
    return items


def build_tex(items):
    lines = [
        r"% Auto-generated by scripts/generate_prototype_report.py; do not edit by hand.",
        r"\section{Research Prototype Algorithms: Measured Results}",
        r"\label{sec:proto_results}",
        f"This section reports implemented, measured prototypes for the {len(items)} research/design "
        "reports that proposed missing algorithms, mathematical-basis studies and runtime layers beyond the twenty-five production "
        "codecs. Each entry is backed by executable source under \\texttt{tools/report\\_prototypes/<slug>/}, "
        r"raw JSON measurements under \texttt{assets/prototypes/} and generated figures under "
        r"\texttt{docs/report/figures/prototypes/}. Offline/CPU prototype timings are explicitly labelled "
        r"as such and are not GPU benchmark claims; GPU timings are hardware-timestamped. The web showcase "
        r"mirrors these results in its Research Prototypes section and \texttt{docs/PROTOTYPE\_RESULTS.md} "
        r"provides the browsable index.",
        "",
        r"{\footnotesize",
        r"\begin{longtable}{@{}p{0.055\linewidth}p{0.17\linewidth}p{0.34\linewidth}p{0.35\linewidth}@{}}",
        r"\toprule Short & Report source & Prototype algorithm & Status / headline measured outcome \\ \midrule",
    ]
    for slug, short, title, report, blurb, data in items:
        status = tex(str(data.get("status", "measured")))
        sel = curate_metrics(slug, data)[:3]
        headline = "; ".join(f"{k}: {v}" for k, v in sel) if sel else blurb
        lines.append(
            rf"\texttt{{{tex(short)}}} & \texttt{{{tex(Path(report).stem)}}} & "
            rf"{tex(title)} & {status}. {tex(headline)} \\"
        )
    lines += [r"\bottomrule", r"\end{longtable}", r"}", ""]

    for idx, (slug, short, title, report, blurb, data) in enumerate(items, start=1):
        status = str(data.get("status", "measured prototype"))
        desc = str(data.get("description", "")).strip() or blurb
        metrics = curate_metrics(slug, data)
        notes = to_list(data.get("notes"))
        limitations = to_list(data.get("limitations"))
        figs = figures_of(data)
        alg = algorithm_of(data, title)
        lines += [
            rf"\subsection{{{idx}. {tex(short)} --- {tex(title)}}}",
            rf"\label{{sec:proto_{slug}}}",
            rf"\noindent\textbf{{Report:}} \texttt{{{tex(Path(report).stem)}}} \quad "
            rf"\textbf{{Status:}} {tex(status)}.",
            "",
            rf"\noindent\textbf{{Algorithm.}} {tex(alg)}",
            "",
            rf"\noindent\textbf{{Method / scope.}} {tex(desc)}",
            "",
        ]
        if notes:
            lines.append(r"\begin{itemize}[leftmargin=1.25em,itemsep=1pt,topsep=2pt]")
            for n in notes[:8]:
                lines.append(r"  \item " + tex(n))
            lines.append(r"\end{itemize}")
            lines.append("")
        if metrics:
            nshow = len(metrics)
            half = (nshow + 1) // 2
            lines += [
                r"{\footnotesize",
                r"\begin{longtable}{@{}p{0.28\linewidth}p{0.19\linewidth}p{0.28\linewidth}p{0.19\linewidth}@{}}",
                r"\toprule Measured metric & Value & Measured metric & Value \\ \midrule",
            ]
            for i in range(half):
                k1, v1 = metrics[i]
                if i + half < nshow:
                    k2, v2 = metrics[i + half]
                    lines.append(rf"{tex(k1)} & {tex(v1)} & {tex(k2)} & {tex(v2)} \\")
                else:
                    lines.append(rf"{tex(k1)} & {tex(v1)} & & \\")
            lines += [r"\bottomrule", r"\end{longtable}", r"}", ""]
        if figs:
            ncols = 2 if len(figs) >= 2 else 1
            w = 0.48 if ncols == 2 else 0.78
            lines += [r"\begin{figure}[H]", r"\centering"]
            for i, (stem, p, cap) in enumerate(figs[:4]):
                rel = p.relative_to(ROOT / "docs" / "report").as_posix()
                lines += [
                    r"\begin{subfigure}[t]{%0.2f\textwidth}" % w,
                    r"\centering",
                    r"\includegraphics[width=\linewidth]{%s}" % rel,
                    r"\caption{%s}" % tex(cap),
                    r"\end{subfigure}%s" % (r"\hfill" if (i % 2 == 0 and ncols == 2) else ""),
                ]
                if ncols == 2 and i % 2 == 1 and i < len(figs) - 1:
                    lines.append(r"\par\vspace{4pt}")
            lines += [
                r"\caption{%s measured prototype figures.}" % tex(short),
                r"\label{fig:proto_%s}" % slug,
                r"\end{figure}",
                "",
            ]
            anims = animations_of(data, slug)
            if anims:
                lines.append(
                    r"\noindent\textbf{Web animation.} "
                    + tex("; ".join(f"{a['title']}: {a['description']} ({a['frames']} GPU frames, {a['fps']} fps, {a['duration_sec']:.1f} s loop)" for a in anims))
                    + r"\par\smallskip"
                )
                lines.append("")
        if limitations:
            lines += [r"\noindent\textbf{Limitations / scope.} " + tex(" ".join(limitations)), ""]
    TEX_OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {TEX_OUT} ({len(items)} prototypes)")


def build_md(items):
    lines = [
        "# SDF Compression — Research Prototype Algorithms: Measured Results",
        "",
        "This index mirrors the Research Prototype section of the unified paper and the live web showcase. "
        "Each entry is an implemented, runnable prototype for a design report that proposed a missing "
        "algorithm/runtime layer beyond the 25 production codecs. Values are measured by the scripts under "
        "`tools/report_prototypes/<slug>/`; `assets/prototypes/<slug>_results.json` holds the raw measurements. "
        "Offline/CPU prototype timings are labelled as such and are not GPU benchmark claims.",
        "",
    ]
    for slug, short, title, report, blurb, data in items:
        lines += [f"## {short} — {title}", ""]
        report_href = report[3:] if report.startswith("../") else f"report/{report}"
        lines += [f"- **Report source:** [`{Path(report).name}`]({report_href})",
                  f"- **Algorithm:** {algorithm_of(data, title)}",
                  f"- **Status:** {data.get('status', 'measured prototype')}",
                  f"- **Method:** {data.get('description', blurb)}"]
        for n in to_list(data.get("notes"))[:8]:
            lines.append(f"- {n}")
        lines += ["", "| Metric | Value |", "|---|---:|"]
        for k, v in curate_metrics(slug, data):
            lines.append(f"| {k} | {v} |")
        lines += [""]
        for stem, p, cap in figures_of(data):
            rel = p.relative_to(ROOT / "docs").as_posix()
            lines += [f"![{cap}]({rel})", "", f"*{cap}*", ""]
        for anim in animations_of(data, slug):
            apath = ROOT / anim["path"]
            rel = os.path.relpath(apath, ROOT / "docs").replace(os.sep, "/") if apath.exists() else anim["path"]
            lines += [f"**Web animation:** [{anim['title']}]({rel}) — {anim['description']} "
                      f"({anim['width']}×{anim['height']}, {anim['fps']} fps, {anim['frames']} frames, "
                      f"{anim['duration_sec']:.1f} s loop).", ""]
        lim = to_list(data.get("limitations"))
        if lim:
            lines += ["**Limitations / scope:** " + " ".join(lim), ""]
        source_dir = "compiler" if slug == "universal_compiler" else ("universal_compiler" if slug == "universal_geometry_compiler" else slug)
        lines += [f"Code/results: [`tools/report_prototypes/{source_dir}/`](../tools/report_prototypes/{source_dir}/) · [`assets/prototypes/{slug}_results.json`](../assets/prototypes/{slug}_results.json)", ""]
    MD_OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {MD_OUT}")


def write_index(items):
    """Curated normalized dataset consumed by the Vue showcase."""
    protos = []
    for slug, short, title, report, blurb, data in items:
        figs = [
            {"path": p.relative_to(ROOT).as_posix(), "caption": cap}
            for _stem, p, cap in figures_of(data)
        ]
        group, problem_class, comparison = PROTOTYPE_INFO.get(
            slug, ("Other problem classes", title, blurb)
        )
        protos.append({
            "slug": slug,
            "short": short,
            "title": title,
            "report": report,
            "group": group,
            "problemClass": problem_class,
            "comparison": comparison,
            "algorithm": algorithm_of(data, title),
            "status": str(data.get("status", "measured prototype")).replace("_", " "),
            "description": str(data.get("description", "")).strip() or blurb,
            "metrics": [{"label": k, "value": v} for k, v in curate_metrics(slug, data)],
            "figures": figs,
            "animations": animations_of(data, slug),
            "notes": to_list(data.get("notes")),
            "limitations": to_list(data.get("limitations")),
        })
    out = PROTO / "index.json"
    out.write_text(json.dumps({"prototypes": protos}, indent=2) + "\n")
    print(f"wrote {out} ({len(protos)} prototypes)")



if __name__ == "__main__":
    items = load()
    if not items:
        print("No prototype results found yet")
    build_tex(items)
    build_md(items)
    write_index(items)
