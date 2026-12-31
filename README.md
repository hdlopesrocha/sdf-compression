# LOD-Aware Hierarchical SDF Compression System

A GPU-accelerated C++20 / Vulkan framework that converts a triangle mesh (default benchmark:
`rabbit.obj`, the Stanford bunny) into a compact, **executable hierarchical signed distance field**
that is ray-marched directly on the GPU without reconstructing the mesh. It implements and compares
**25 production SDF compression algorithms** (including a no-compression baseline), each measured by the same
GPU validation pipeline and available for **real-time side-by-side comparison** in the interactive
editor, plus **28 implemented and measured research-prototype entries** from the follow-on design
reports (including the 10-representation BASIS mathematical-basis laboratory, the Adaptive Compression 2.0 ablation/search study, the Certified Geometry & Topology Preservation study, the Hierarchical Shape Intelligence & Structural Compression study, the Multi-Resolution SDF Intelligence & Adaptive Cross-Scale Compression study, the Neural Structural Evolution study, the Universal SDF Representation Compiler the SDF Runtime Scheduler & Execution Planner and the Matched-Cost GPU Rendering Benchmark; 53 measured codec/prototype entries in total). A single unified scientific paper with one title, abstract, table of contents and bibliography,
literature citations, public-domain figures, measured results, complete individual picture galleries
for every algorithm result and every exported LOD (394 gallery images across all 25 codecs, including
per-LOD difference maps and glass 8+8 renders), 50 continuous L0→Ln→L0 ping-pong linear
field-interpolation MP4 loops (Basic material + Glass 8+8 for all 25 codecs), and all specialist
design and benchmark studies integrated as internal sections is provided in
[`docs/report/technical_report.pdf`](docs/report/technical_report.pdf) (source
[`docs/report/technical_report.tex`](docs/report/technical_report.tex) and
[`docs/report/algorithm_lod_gallery.tex`](docs/report/algorithm_lod_gallery.tex); integrated section
sources in `docs/report/unified/`; gallery generator
[`scripts/generate_report_gallery.py`](scripts/generate_report_gallery.py)). The unified paper
integrates the Neural Evolutionary SDF, Advanced Hybrid Optimization with comparative benchmark,
EHSC design and benchmark, Recursive parent-predicted, Self-optimizing, Symbol dictionary,
Multi-codec v1.5, Adaptive Compression 2.0, Certified Geometry & Topology Preservation, Hierarchical Shape Intelligence & Structural Compression, Multi-Resolution SDF Intelligence & Adaptive Cross-Scale Compression, Neural Structural Evolution, Universal SDF Representation Compiler, SDF Runtime Scheduler & Execution Planner, XDF GPU Runtime Revolution and Photosphere \& Material Lab designs into a conventional paper structure
(introduction, related work, theory, system, methods, rendering/interactive system, methodology,
results, discussion, conclusion, appendices) with one linear table of contents. Original specialist
LaTeX sources remain in `docs/` for reference; `scripts/build_consolidated_report.sh` compiles only
the unified `docs/report/technical_report.tex` and syncs the compact web copy. Standalone PDFs for
each individual report are built by `scripts/build_individual_reports.sh` under `docs/report/` and
`docs/` (39 reports plus the unified paper), including the no-code-change Local SDF Mathematical
Basis Frontier study [`docs/report/local_sdf_basis_research.pdf`](docs/report/local_sdf_basis_research.pdf)
(adaptive Hermite, Chebyshev/Legendre, compact Wendland RBF, Bernstein and low-rank tensor local
residuals), the implemented Mathematical Basis Benchmark Laboratory report
[`docs/report/mathematical_basis_benchmark.pdf`](docs/report/mathematical_basis_benchmark.pdf)
(constant/linear/quadratic/parent-quadratic baselines plus Hermite, Chebyshev, Legendre, Bernstein,
Wendland RBF and local tensor-train under one identical-protocol CPU benchmark), and the production
XDF GPU runtime report [`docs/report/xdf_gpu_runtime.pdf`](docs/report/xdf_gpu_runtime.pdf), the Adaptive Compression 2.0 report
[`docs/report/adaptive_compression_2.pdf`](docs/report/adaptive_compression_2.pdf) the Certified Geometry & Topology Preservation report
[`docs/report/certified_geometry_topology.pdf`](docs/report/certified_geometry_topology.pdf) the Hierarchical Shape Intelligence & Structural Compression report
[`docs/report/hierarchical_shape_intelligence.pdf`](docs/report/hierarchical_shape_intelligence.pdf) and the Multi-Resolution SDF Intelligence & Adaptive Cross-Scale Compression report
[`docs/report/multiresolution_sdf_intelligence.pdf`](docs/report/multiresolution_sdf_intelligence.pdf) and the Neural Structural Evolution report
[`docs/report/neural_structural_evolution.pdf`](docs/report/neural_structural_evolution.pdf), the Universal SDF Representation Compiler report
[`docs/report/universal_sdf_representation_compiler.pdf`](docs/report/universal_sdf_representation_compiler.pdf) the SDF Runtime Scheduler & Execution Planner report [`docs/report/sdf_runtime_scheduler_execution_planner.pdf`](docs/report/sdf_runtime_scheduler_execution_planner.pdf) the Autonomous SDF Research & Compression Intelligence report [`docs/report/autonomous_sdf_research_compression_intelligence.pdf`](docs/report/autonomous_sdf_research_compression_intelligence.pdf), the Universal Geometric Representation Discovery report [`docs/report/universal_geometric_representation_discovery.pdf`](docs/report/universal_geometric_representation_discovery.pdf) and the Universal Geometry Compiler & Representation Interoperability report [`docs/report/universal_geometry_compiler_interoperability.pdf`](docs/report/universal_geometry_compiler_interoperability.pdf), the Geometry Compression at the Information-Theoretic Limit report [`docs/report/geometry_compression_information_theoretic_limits.pdf`](docs/report/geometry_compression_information_theoretic_limits.pdf) and the Universal Procedural Geometry Discovery & Synthesis report [`docs/report/universal_procedural_geometry_discovery.pdf`](docs/report/universal_procedural_geometry_discovery.pdf) the Universal Geometry Evolution & Self-Improving Representations report [`docs/report/universal_geometry_evolution_self_improving_representations.pdf`](docs/report/universal_geometry_evolution_self_improving_representations.pdf) and the Matched-Cost GPU Rendering Benchmark report [`docs/report/matched_gpu_rendering_benchmark.pdf`](docs/report/matched_gpu_rendering_benchmark.pdf) (isolated mesh-rasterization versus SDF ray-marching audit and benchmark design). For an immediately browsable visual comparison of all
algorithms and all LOD levels, see [`docs/RESULTS.md`](docs/RESULTS.md) (25 production codecs and
all 98 exported LODs in basic, difference-map and glass 8+8 views, plus 25 auto-LOD maps and 50 continuous LOD animation MP4 loops (Basic + Glass 8+8), with
metrics, GPU ray-march render times, compression times and estimated FLOPs per frame), and the
measured research-prototype results index [`docs/PROTOTYPE_RESULTS.md`](docs/PROTOTYPE_RESULTS.md)
covering all twenty-eight design reports (CASL, MESP, GLDCL, CPSR, HRRC, SAIT, PRDL, SDF-IR, OER, SRHP,
TACP, MVT, XDF, BASIS, Adaptive 2.0 ablations/search, Certified Geometry & Topology Preservation, Hierarchical Shape Intelligence & Structural Compression, Multi-Resolution SDF Intelligence & Adaptive Cross-Scale Compression, Neural Structural Evolution, Universal SDF Representation Compiler, SDF Runtime Scheduler & Execution Planner, Autonomous SDF Research & Compression Intelligence, Universal Geometric Representation Discovery, Universal Geometry Compiler & Representation Interoperability, Geometry Compression at the Information-Theoretic Limit, Universal Procedural Geometry Discovery & Synthesis, Universal Geometry Evolution & Self-Improving Representations and Matched-Cost GPU Rendering Benchmark) with 218 generated figures, 449 reported metrics, raw JSON measurements and two
live Vulkan GPU motion clips rendered by `tools/report_prototypes/temporal/render_temporal_animation.py`.
The web showcase keeps the original benchmark template: hero, unified viewer, algorithm frontier
charts/table and results for the 25 production codecs, plus one compact problem-class comparison
section for the 28 research prototypes (53 codec/prototype entries total). `assets/algorithms/comparison.json`
remains the single `sdfc compare` experiment for the 25 production codecs; the prototypes cover
different problem classes and keep their own experiments and raw outputs under
`assets/prototypes/*_results.json`, indexed by `assets/prototypes/index.json` and compared by
problem class on the page. Full prototype investigations remain in the unified paper and
`docs/PROTOTYPE_RESULTS.md`.
See also the EHSC usage guide [`docs/EHSC.md`](docs/EHSC.md), the advanced trainer guide [`docs/ADVANCED_OPTIMIZATION.md`](docs/ADVANCED_OPTIMIZATION.md), and the execution-aware compression research/design report [`docs/EXECUTION_AWARE_COMPRESSION.md`](docs/EXECUTION_AWARE_COMPRESSION.md).

**Live showcase:** <https://hdlopesrocha.github.io/sdf-compression/> — a Vue 3 + Vite site describing
the project, rendered from the measured benchmark data (source in [`web/`](web/README.md), published
to the `gh-pages` branch by [`.github/workflows/pages.yml`](.github/workflows/pages.yml)).

LOD is built into the compressed representation:

* **LOD 0** is a genuine analytical SDF expression graph (shared primitive dictionary, transforms,
  boolean and smooth operations, symmetry/repetition folding) — not a voxel grid.
* **Higher LODs** add progressive, sparse, continuous local residual corrections stored on an
  adaptive octree. LODs are cumulative levels of detail, mapped onto octree depth thresholds.
* **Per-region LOD selection** runs on the GPU each frame using screen-space projection error,
  hysteresis, an optional distance fallback, transitions, and manual/per-region overrides.
* **Continuous LOD field interpolation** traverses LOD 0 → LOD N over time: `t` in `[0,1)` s
  linearly blends the LOD 0 and LOD 1 SDF values, `[1,2)` s blends LOD 1 → LOD 2, …, one second
  per adjacent LOD transition (`sdfc render --lod-time T`). The evaluator blends the scalar field
  itself (ray marching, normals and shading all see the interpolated SDF, not a cross-fade of
  images). The editor exposes a Play/Pause/scrub timeline, and `sdfc animate --out file.mp4 --pingpong`
  exports H.264 MP4 loops for every algorithm in both **Basic material** and **Glass 8+8** (8 reflection
  + 8 refraction steps, effort 2): the 50 committed ping-pong MP4s (`L0→Ln→L0`) with Basic and Glass
  storyboards live in `docs/web/media/animations/` and `docs/report/figures/`. In the web viewer,
  **LOD animation is the default mode**: the looping video is the default view for each material,
  and every LOD can be selected by clicking its LOD tick to pause at that frame.
* **Geometric LOD and Evaluation LOD are independent**. Evaluation quality controls (residual term
  budget, reduced precision, step/epsilon/max-step settings, adaptive sampling effort and
  conservative near-hit fallback) are configured separately for primary, secondary, reflection,
  refraction, shadow, collision and physics queries.
* **Every algorithm and LOD is rendered**. The report includes manual per-LOD basic renders,
  reference difference maps and glass 8+8 renders for all 25 benchmark assets — 98 LOD levels
  (92 levels from the nineteen multi-LOD codecs plus LOD 0 for the six single-LOD codecs) in
  three views, plus auto-LOD maps for all 25 codecs (`docs/report/figures/lod/` and
  `docs/report/figures/algorithms/`). The web showcase exposes every image interactively in one
  unified viewer panel with no separate image grids or lists, and remembers each algorithm's
  selected LOD independently so switching codecs preserves the comparison level.

## Build

Requirements: Linux, `g++` (C++20), `make`, `glslc` (shaderc/glslang), Vulkan loader + headers,
GLFW3, zlib (`zlib1g-dev`), X11/Wayland (for the interactive editor), `stb_image_write.h` (system
`stb` package), Python 3 + numpy for the standalone neural trainer and test suite, Pillow for
the automated test suite, and (for regenerating report figures) matplotlib + a LaTeX distribution
with BibTeX. PyTorch is optional for accelerated neural-proposal training; the runtime never
requires Python or PyTorch.

```bash
make -j6              # compiles SPIR-V shaders and build/sdfc (CLI + editor)
make shaders          # shaders only
make test             # builds then runs tests/run_tests.py, test_xdf.py, test_adaptive2.py and test_certification.py
```

The build is self-contained; third-party ImGui sources are vendored under `third_party/imgui`.

## Quick start

```bash
# 1) Compress rabbit.obj -> rabbit.sdfc (analytical + adaptive residual hierarchy + validation)
./build/sdfc compress --input rabbit.obj --output rabbit.sdfc \
    --preset balanced --embed-reference --report docs/COMPRESSION_REPORT.md

# 1b) Recursive parent-predicted models (all algorithms: --algorithm recursive)
./build/sdfc compress --input rabbit.obj --output rabbit_recursive.sdfc \
    --algorithm recursive --preset balanced --recursive-target 0.004 \
    --recursive-quant-bits 16 --recursive-memory 4

# 1c) JPEG-inspired learned SDF symbol dictionary (shared symbols + residual layers)
./build/sdfc compress --input rabbit.obj --output rabbit_symbol.sdfc \
    --algorithm symbol --preset balanced --symbol-target 0.004 \
    --symbol-max-symbols 64 --symbol-max-residual-terms 24 \
    --symbol-max-residual-layers 3 --symbol-memory 6 --symbol-entropy zlib

# 1c2) XDF paged execution-aware predictive cell hierarchy (FLDD type 15, format v1.7)
./build/sdfc compress --input rabbit.obj --output rabbit_xdf.sdfc \
    --algorithm xdf --preset balanced --xdf-error 0.004 --xdf-max-depth 6 \
    --xdf-lods 5 --xdf-quant-bits 16 --xdf-blend 0.04
./build/sdfc query rabbit_xdf.sdfc --manual-lod 3 --gradient \
    --points "-0.13,0.35,0.01;0.11,-0.48,0.28"

# 1c3) Adaptive Compression 2.0: recalibrate GPU cost metadata, then build the default G mode
#      (legacy v1 mode A available via --adaptive-mode A / --adaptive-version 1)
./build/sdfc calibrate-gpu --out assets/calibration/current.json \
    --portable-fallback assets/calibration/portable_fallback.json
./build/sdfc compress --input rabbit.obj --output rabbit_adaptive2.sdfc \
    --algorithm adaptive --preset balanced --adaptive-mode G \
    --adaptive-beam 16 --adaptive-frontier 16 --adaptive-error 0.004 \
    --adaptive-calibration assets/calibration/current.json

# 1c4) Prompt 05 certification subsystem: mathematical selftest, asset audit and profile
./build/sdfc certification-selftest --out /tmp/certification_selftest.json
./build/sdfc certification-audit assets/algorithms/xdf.sdfc --out /tmp/xdf_cert_manifest.json
./build/sdfc compress --input rabbit.obj --output rabbit_certified.sdfc \
    --algorithm adaptive --certification-profile balanced_safe \
    --certification-sidecar /tmp/rabbit_cert_manifest.json

# 1d) Neural-evolutionary hierarchical analytical SDF (standalone trainer -> NEVS -> FLDD type 14)
#     The committed trained model lives in models/rabbit_evolved/ and is used automatically for
#     rabbit.obj unless --builtin-neural is supplied.
PYTHONPATH=tools python3 -m neural_sdf_trainer train --input rabbit.obj \
    --output-dir models/rabbit_evolved --population 10 --generations 5 --seed 42 \
    --samples 1400 --validation-samples 800 --epochs 45 --max-depth 5 --max-nodes 3200 \
    --max-lods 6 --max-primitives 24 --error-target 0.003 --probe-budget 42000
#     Advanced hybrid optimization (opt-in presets/flags; defaults remain the NSGA-II baseline):
#     --preset baseline|accuracy|maximum_compression|balanced|maximum_quality_diversity|hybrid_advanced
#     --evolution nsga2|nsga3|moead  --parameter-optimizer none|cmaes|differential-evolution|adam|lbfgs|hybrid
#     --mutation-policy fixed|ucb1|thompson|contextual  --diversity none|novelty|map-elites|islands
#     --neural-architecture mlp|siren|hash-mlp|ensemble  --evaluation single|multi-fidelity
#     --active-learning true|false --topology-loss true|false --optimize-lods true|false
PYTHONPATH=tools python3 -m neural_sdf_trainer train --input rabbit.obj \
    --output-dir runs/rabbit_advanced --preset balanced --population 10 --generations 5 \
    --samples 1400 --validation-samples 800 --epochs 45 --max-depth 5 --max-nodes 3200 \
    --probe-budget 42000 --checkpoint-interval 1
#     Comparative benchmark (medians/variability across seeds; C++ runtime import verification):
PYTHONPATH=tools python3 -m neural_sdf_trainer benchmark-advanced --shapes torus \
    --seeds 11,23 --verify-runtime --output-dir runs/advanced_benchmark
./build/sdfc inspect-neural --model models/rabbit_evolved/model.nevs
./build/sdfc compress --input rabbit.obj --output rabbit_neural.sdfc \
    --algorithm neural_evolutionary --neural-model models/rabbit_evolved/model.nevs
./build/sdfc train-neural --input rabbit.obj --model models/rabbit_evolved \
    --population 10 --generations 5 --probe-budget 42000 --max-nodes 3200

# 1e) EHSC — Evolved Hierarchical SDF Compression (new independent training strategy,
#     same FLDD type-14 runtime; six profiles, composite dictionary, residual templates,
#     adaptive mixed sampling, rate-distortion pruning and progressive LOD exports)
PYTHONPATH=tools python3 -m neural_sdf_trainer train-ehsc --input rabbit.obj \
    --output-dir models/rabbit_ehsc --profile balanced --population-per-strategy 1 \
    --generations 5 --seed 42 --samples 1400 --validation-samples 800 --epochs 45 \
    --max-depth 6 --max-nodes 5200 --max-lods 6 --max-primitives 24 \
    --max-dictionary 64 --max-instructions 512 --error-target 0.003 --probe-budget 160000 \
    --near-probe-fraction 0.125 --time-limit 1800 --snapshot-interval 32 --root-opt-iters 1500
./build/sdfc train-ehsc --input rabbit.obj --model models/rabbit_ehsc --profile balanced --probe-budget 160000
./build/sdfc inspect-neural --model models/rabbit_ehsc/model.nevs
./build/sdfc compress --input rabbit.obj --output rabbit_ehsc.sdfc \
    --algorithm ehsc --neural-model models/rabbit_ehsc/model.nevs
# The repository ships a measured rabbit EHSC artifact (model.nevs/json, per-profile
# pareto/*.nevs, progressive lods/*.nevs and training_summary.json) under models/rabbit_ehsc.

# 1f) Neural LOD Mimic — per-octree-LOD neural SDF mimic distillation (new 18th codec;
#     commits a model under models/rabbit_lod_mimic/; runtime executes analytical FLDD type 14 only)
PYTHONPATH=tools python3 -m neural_sdf_trainer train-lod-mimic --input rabbit.obj \
    --output-dir models/rabbit_lod_mimic --warm-start models/rabbit_ehsc/model.json \
    --max-depth 6 --max-lods 6 --lod-heads 6 --epochs 60
./build/sdfc compress --input rabbit.obj --output rabbit_lod_mimic.sdfc \
    --algorithm neural_lod_mimic --neural-model models/rabbit_lod_mimic/model.nevs
# On hosts without a working full Vulkan pipeline compiler, assemble the asset from the
# deterministic standalone validation metrics (used for the committed rabbit artifact):
./build/sdfc import-neural --model models/rabbit_lod_mimic/model.nevs \
    --output assets/algorithms/neural_lod_mimic.sdfc \
    --metrics models/rabbit_lod_mimic/validation_metrics.txt \
    --input rabbit.obj --build-time 10.2

# 1g) Neural LOD Mimic + Normal (normal-aware per-LOD distillation, same FLDD type 14 runtime)
PYTHONPATH=tools python3 -m neural_sdf_trainer train-lod-mimic-normal --input rabbit.obj \
    --output-dir models/rabbit_lod_mimic_normal --warm-start models/rabbit_lod_mimic/model.json \
    --max-depth 6 --max-lods 6 --lod-heads 6 --normal-weight 1.0
./build/sdfc compress --input rabbit.obj --output rabbit_lod_mimic_normal.sdfc \
    --algorithm neural_lod_mimic_normal --neural-model models/rabbit_lod_mimic_normal/model.nevs

# 1h) Neural LOD Mimic + Normal + Lipschitz (1-Lipschitz/eikonal-constrained, same FLDD type 14 runtime)
PYTHONPATH=tools python3 -m neural_sdf_trainer train-lod-mimic-lipschitz --input rabbit.obj \
    --output-dir models/rabbit_lod_mimic_lipschitz --warm-start models/rabbit_lod_mimic_normal/model.json \
    --max-depth 6 --max-lods 6 --lod-heads 6 --normal-weight 1.0 --lipschitz-weight 2.0
./build/sdfc compress --input rabbit.obj --output rabbit_lod_mimic_lipschitz.sdfc \
    --algorithm neural_lod_mimic_lipschitz --neural-model models/rabbit_lod_mimic_lipschitz/model.nevs
./build/sdfc import-neural --model models/rabbit_lod_mimic_lipschitz/model.nevs \
    --output assets/algorithms/neural_lod_mimic_lipschitz.sdfc \
    --metrics models/rabbit_lod_mimic_lipschitz/validation_metrics.txt \
    --input rabbit.obj --algorithm neural_lod_mimic_lipschitz --build-time 107.72

# 1i) Interpolation-aware Neural LOD Mimic + Normal + Lipschitz (extends 1h; optimizes the 6-LOD
#     cutoff schedule to 0/2/3/4/5/6, uses smoothstep octree blending, minimizes adjacent-LOD
#     linear interpolation errors during coupled student fine-tuning and a four-pass residual refit)
PYTHONPATH=tools python3 -m neural_sdf_trainer train-lod-mimic-lipschitz-interp --input rabbit.obj \
    --output-dir models/rabbit_lod_mimic_lipschitz_interp \
    --warm-start models/rabbit_lod_mimic_lipschitz/model.json \
    --interp-weight 0.75 --interp-epochs 80 --interp-alphas 5
./build/sdfc compress --input rabbit.obj --output rabbit_lod_mimic_lipschitz_interp.sdfc \
    --algorithm neural_lod_mimic_lipschitz_interp \
    --neural-model models/rabbit_lod_mimic_lipschitz_interp/model.nevs
./build/sdfc import-neural --model models/rabbit_lod_mimic_lipschitz_interp/model.nevs \
    --output assets/algorithms/neural_lod_mimic_lipschitz_interp.sdfc \
    --metrics models/rabbit_lod_mimic_lipschitz_interp/validation_metrics.txt \
    --input rabbit.obj --algorithm neural_lod_mimic_lipschitz_interp --build-time 297.41

# 1j) Neural evolutionary + all NLM techniques (warm-starts models/rabbit_evolved/model.json,
#     distills an NLM multi-ellipsoid root over the evolved octree, then applies normal-aware
#     Lipschitz/eikonal students, smoothstep blending, coupled adjacent-LOD fine-tuning,
#     six-pass interpolation/endpoint refit and descriptor lip)
PYTHONPATH=tools python3 -m neural_sdf_trainer train-neural-evolutionary-lod-mimic --input rabbit.obj \
    --output-dir models/rabbit_neural_evolutionary_lod_mimic
./build/sdfc compress --input rabbit.obj --output rabbit_neural_evolutionary_lod_mimic.sdfc \
    --algorithm neural_evolutionary_lod_mimic \
    --neural-model models/rabbit_neural_evolutionary_lod_mimic/model.nevs
./build/sdfc import-neural --model models/rabbit_neural_evolutionary_lod_mimic/model.nevs \
    --output assets/algorithms/neural_evolutionary_lod_mimic.sdfc \
    --metrics models/rabbit_neural_evolutionary_lod_mimic/validation_metrics.txt \
    --input rabbit.obj --algorithm neural_evolutionary_lod_mimic --build-time 384.05
# 1k) Neural evolutionary + mixed-shape NLM (warm-starts models/rabbit_evolved/model.json,
#     fits a mixed-shape LOD-0 root using all nine basic SDF primitive types with optimized
#     non-uniform scale and quaternion rotations, then applies all NLM techniques)
PYTHONPATH=tools python3 -m neural_sdf_trainer train-neural-evolutionary-mixed-lod-mimic --input rabbit.obj \
    --output-dir models/rabbit_neural_evolutionary_mixed_lod_mimic
./build/sdfc compress --input rabbit.obj --output rabbit_neural_evolutionary_mixed_lod_mimic.sdfc \
    --algorithm neural_evolutionary_mixed_lod_mimic \
    --neural-model models/rabbit_neural_evolutionary_mixed_lod_mimic/model.nevs
./build/sdfc import-neural --model models/rabbit_neural_evolutionary_mixed_lod_mimic/model.nevs \
    --output assets/algorithms/neural_evolutionary_mixed_lod_mimic.sdfc \
    --metrics models/rabbit_neural_evolutionary_mixed_lod_mimic/validation_metrics.txt \
    --input rabbit.obj --algorithm neural_evolutionary_mixed_lod_mimic --build-time 803.23
# 1l) Neural evolutionary + rabbit-skeleton NLM (warm-starts models/rabbit_evolved/model.json,
#     builds the detailed 69-joint/68-bone rabbit skeleton, places 25 shapes around its bones
#     using all nine basic SDF primitive types within 0.12 anchor offset, then applies all NLM
#     techniques; skeleton.json + skeleton.overlay are emitted for render/video visualization)
PYTHONPATH=tools python3 -m neural_sdf_trainer train-neural-evolutionary-skeleton-lod-mimic --input rabbit.obj \
    --output-dir models/rabbit_neural_evolutionary_skeleton_lod_mimic
./build/sdfc compress --input rabbit.obj --output rabbit_neural_evolutionary_skeleton_lod_mimic.sdfc \
    --algorithm neural_evolutionary_skeleton_lod_mimic \
    --neural-model models/rabbit_neural_evolutionary_skeleton_lod_mimic/model.nevs
./build/sdfc import-neural --model models/rabbit_neural_evolutionary_skeleton_lod_mimic/model.nevs \
    --output assets/algorithms/neural_evolutionary_skeleton_lod_mimic.sdfc \
    --metrics models/rabbit_neural_evolutionary_skeleton_lod_mimic/validation_metrics.txt \
    --input rabbit.obj --algorithm neural_evolutionary_skeleton_lod_mimic --build-time 815.67
# Skeleton overlay on a still render or an MP4 animation (69 joints / 68 bones / 11 rules):
./build/sdfc animate --asset assets/algorithms/neural_evolutionary_skeleton_lod_mimic.sdfc \
    --out skeleton_lod.mp4 --skeleton-overlay models/rabbit_neural_evolutionary_skeleton_lod_mimic/skeleton.overlay \
    --width 480 --height 360 --fps 24 --material neutral --sky photosphere --eval-effort 1 --pingpong
# Glass-material profiling of every algorithm variant (8 reflection + 8 refraction steps):
python3 scripts/measure_glass_experiment.py
# Per-LOD difference maps, glass 8+8 renders and missing single-LOD auto-LOD maps:
python3 scripts/render_lod_variants.py

# 2) Inspect the asset (no OBJ needed)
./build/sdfc info rabbit.sdfc

# 3) Validate the asset independently of the mesh (reference data embedded above)
./build/sdfc validate rabbit.sdfc --topology

# 4) Headless rendering with the compressed GPU evaluator (no OBJ needed)
./build/sdfc render --asset rabbit.sdfc --out render.png \
    --width 800 --height 600 --debug 1 --lod auto --target-px 1.0 --eval-effort 2
# Very slow still frames (e.g. the skeleton glass 8+8 640×480 image, ~13.9 s full frame)
# can be rendered as exact horizontal GPU bands to stay below the RADV ~10 s watchdog:
./build/sdfc render --asset assets/algorithms/neural_evolutionary_skeleton_lod_mimic.sdfc \
    --out skeleton_glass.png --width 640 --height 480 --material glass --sky photosphere \
    --reflection-steps 8 --refraction-steps 8 --lod manual --manual-lod 5 --eval-effort 2 \
    --tile-bands 2

# 4a) Continuous linear LOD field interpolation: t in [0,1) s = L0->L1, [1,2) s = L1->L2, ...
./build/sdfc render --asset rabbit.sdfc --out lod_t1p5.png --lod-time 1.5
# Export the full L0 -> Ln -> L0 ping-pong animation to MP4 (H.264; one second per transition):
./build/sdfc animate --asset assets/algorithms/hybrid.sdfc --out hybrid_lod.mp4 \
    --width 480 --height 360 --fps 24 --material neutral --sky photosphere --eval-effort 1 --pingpong
# Glass 8+8 material variant:
./build/sdfc animate --asset assets/algorithms/hybrid.sdfc --out hybrid_lod_glass.mp4 \
    --width 480 --height 360 --fps 24 --material glass --sky photosphere \
    --reflection-steps 8 --refraction-steps 8 --eval-effort 2 --pingpong
# Export all 25 codecs x Basic + Glass 8+8 MP4 loops + metrics + both storyboards (--force re-renders;
# the skeleton codec's slow glass clip automatically uses animate --tile-bands 3 exact horizontal bands):
python3 scripts/render_lod_animations.py
./build/sdfc render --asset rabbit.sdfc --out lod4.png \
    --debug 5 --lod manual --manual-lod 4 --eval-effort 1   # LOD colour map
# Difference map for any asset using the dense FP32 reference grid from none.sdfc:
./build/sdfc render --asset assets/algorithms/hybrid.sdfc \
    --reference-asset assets/algorithms/none.sdfc --out hybrid_diff_lod0.png \
    --debug 11 --lod manual --manual-lod 0 --eval-effort 1

# 4b) Photosphere & Material Lab (render-only; no asset rebuild/recompression)
./build/sdfc render --asset rabbit.sdfc --out rabbit_glass.png \
    --material glass --sky photosphere --width 1280 --height 720
./build/sdfc render --asset rabbit.sdfc --out rabbit_water.png \
    --material water --sky photosphere --eval-effort 3
./build/sdfc render --asset rabbit.sdfc --out rabbit_mixed.png \
    --material stone --material-secondary sand --material-blend 0.4 \
    --material-blend-mode noise --sky photosphere

# 5) Runtime selftest (manual LOD, overrides, hysteresis, transitions, continuous LOD
#    interpolation exactness/clamping, eval LOD, roundtrip)
./build/sdfc selftest rabbit.sdfc

# 6) Automated benchmark report across LODs, resolutions and camera distances
./build/sdfc benchmark --asset rabbit.sdfc --out docs/BENCHMARK.md --synthetic

# 7) Compare all compression algorithms (compresses each, validates, benchmarks, writes images/JSON)
./build/sdfc compare --input rabbit.obj --preset balanced --validation-samples 12000 \
    --out-assets assets/algorithms --out docs/ALGORITHM_BENCHMARK.md \
    --images docs/report/figures/algorithms

# 8) Interactive LOD editor/viewer (GLFW + Vulkan + ImGui)
./build/sdfc view --asset rabbit.sdfc
# or open with real-time multi-algorithm comparison (single / split / wipe views):
./build/sdfc view --compare-dir assets/algorithms --compare-view split \
    --compare-a hybrid --compare-b wavelet --lod manual --manual-lod 4
# or compress + open in one step:
./build/sdfc view --input rabbit.obj --preset balanced

# 9) Regenerate the technical report figures + PDF
#    (technical_report.tex is maintained directly; generate_report.py is a legacy snapshot)
python3 docs/report/generate_figures.py
cd docs/report && pdflatex technical_report && bibtex technical_report && \
    pdflatex technical_report && pdflatex technical_report
```

## Compression algorithms (selectable with `--algorithm`)

| Algorithm | Representation | LODs | Core payload | Ratio vs 128³ grid | Surface RMS | Surface max | Normal mean | Ray ms (finest) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | Uncompressed dense FP32 grid (no compression baseline) | 1 | 8193.1 KB | 1.00× | 0.000300 | 0.004590 | 4.47° | 4.25 |
| `uniform16` | Dense FP16 grid, trilinear lookup | 1 | 4097.1 KB | 2.00× | 0.000300 | 0.004590 | 4.47° | 4.02 |
| `deflate16` | FP16 grid + zlib/DEFLATE on disk, inflated at load | 1 | 3182.5 KB | 2.57× | 0.000300 | 0.004590 | 4.47° | 3.98 |
| `narrowband` | Sparse 8³-cell FP16 bricks in ±0.10 band + 32³ far-field proxy + sign bits | 1 | 2337.1 KB | 3.51× | 0.000300 | 0.004590 | 4.47° | 4.31 |
| `wavelet` | Sparse 3D Haar/WHT with 26-neighbour detail dilation, bitsets + prefix ranks, int8 details | 5 | 1911.1 KB | 4.29× | 0.001057 | 0.006452 | 5.35° | 26.40 |
| `recursive` | Recursive parent-predicted octree of quantized local polynomial/spectral/root-expression models with smooth blending and certified bounds | 5 | 3570.6 KB | 2.29× | 0.001166 | 0.006015 | 10.75° | 62.02 |
| `self_optimizing` | Self-optimizing function discovery: primitives/composed CSG/polynomial/spectral/wavelet cells, Pareto rate-distortion selection, global hierarchy optimization, shared templates, certified bounds | 5 | 4070.8 KB | 2.01× | 0.000922 | 0.006015 | 8.69° | 133.45 |
| `symbol` | JPEG-inspired learned SDF symbol dictionary: 4³ block and sparse 3³ cosine symbols, gradient-aligned quaternion rotations/reflections, offsets, amplitude, sparse 4³ DCT residual layers, local block/polynomial/root fallbacks, global dictionary optimization, certified bounds | 5 | 650.9 KB | 12.58× | 0.001540 | 0.008353 | 9.87° | 150.74 |
| `analytical` | Shared primitive dictionary + CSG expression graph | 1 | 2.5 KB | 3294.82× | 0.028705 | 0.123166 | 42.60° | 10.33 |
| `hybrid` | Analytical CSG base + adaptive octree trilinear residuals | 5 | 6753.2 KB | 1.21× | 0.001511 | 0.013071 | 9.13° | 11.91 |
| `predictive` | Causal/adaptive block vector predictor (first/linear/gradient/second), signed 8–24-bit residuals, RLE/zlib disk streams, progressive layers, per-LOD FP16 runtime cache | 2 | 3256.6 KB stored / 8192.1 KB runtime | 2.52× | 0.000300 | 0.004590 | 4.47° | 4.56 |
| `block_transform` | Block-adaptive 3D DCT-II/Haar/lifting with sparse coefficients, quantization matrix and progressive layers | 3 | 505.4 KB stored / 12288.1 KB runtime | 16.21× | 0.000526 | 0.005066 | 6.08° | 4.27 |
| `gpu_texture` | Direct BC4 4×4 slice-block texture codec with Vulkan format capability query, affine mapping and fallback metadata | 1 | 1025.1 KB stored/runtime | 7.99× | 0.000740 | 0.004749 | 9.27° | 6.09 |
| `lifting_wavelet` | Multilevel CDF 5/3 / CDF 9/7 / Haar lifting wavelet blocks with sparse coefficients and progressive cache layers | 3 | 584.2 KB stored / 12288.1 KB runtime | 14.02× | 0.000670 | 0.005465 | 6.78° | 4.55 |
| `tensor_train` | Per-block TT-SVD with adaptive ranks, quantized cores, rank LODs, direct contraction or cache runtime | 2 | 579.7 KB stored / 8192.1 KB runtime | 14.13× | 0.000430 | 0.005133 | 5.44° | 4.70 |
| `adaptive` | Adaptive 2.0 calibrated multi-objective mixed-codec hierarchy (FLDD type 13 v2; 10-objective Pareto, bounded global beam, grouping, safety, LOD schedule) | 5 | 596.4 KB stored / 506.8 KB runtime | 13.74× | 0.001735 | 0.009043 | 8.81° | 67.57 |
| `neural_evolutionary` | Neural-guided evolutionary hierarchy: root analytical expression tree over primitives/CSG/smooth ops plus local quadratic residuals on an octree (standalone NumPy/PyTorch trainer; runtime executes FLDD type 14 only) | 6 | 471.6 KB | 17.37× | 0.001121 | 0.009030 | 9.45° | 631.91 |
| `neural_lod_mimic` | Per-octree-LOD neural SDF mimic distillation: one neural student per LOD against the original SDF, student-disagreement guided octree refinement + local quadratic residuals (standalone NumPy trainer; runtime executes FLDD type 14 only) | 6 | 345.1 KB | 23.74× | 0.001693 | 0.008400 | 10.92° | 656.78 |
| `neural_lod_mimic_normal` | Normal-aware Neural LOD Mimic: auxiliary surface-normal head per LOD student + normal-constrained leaf quadratic refits (standalone NumPy trainer; runtime executes FLDD type 14 only) | 6 | 345.1 KB | 23.74× | 0.001486 | 0.008984 | 9.79° | 669.69 |
| `neural_lod_mimic_lipschitz` | Lipschitz-constrained normal-aware Neural LOD Mimic: analytic 1-Lipschitz/eikonal student penalties, conservative 1-Lipschitz ellipsoid root, 2,037 node value+normal+Lipschitz hinge refits, linear blending + audited descriptor lip bound (standalone NumPy trainer; FLDD type 14 runtime only) | 6 | 345.1 KB | 23.74× | 0.004765 | 0.017872 | 11.39° | 695.69 |
| `neural_lod_mimic_lipschitz_interp` | Interpolation-aware Lipschitz Neural LOD Mimic: extends the previous mode with an interpolation-optimized six-LOD cutoff schedule (0/2/3/4/5/6), smoothstep C1 octree blending, coupled adjacent-LOD linear interpolation blend loss during student fine-tuning and four-pass endpoint/interpolation residual refits with 1-Lipschitz hinge constraints; continuous interp mean surface RMS 0.006525 (vs 0.011917 Lipschitz NLM), descriptor lip 2.6315 covering interpolated-field gradient audit (standalone NumPy trainer; FLDD type 14 runtime only) | 6 | 345.1 KB | 23.74× | 0.001555 | 0.007987 | 9.09° | 945.57 |
| `neural_evolutionary_lod_mimic` | Neural evolutionary octree warm start + NLM multi-ellipsoid root distillation + all NLM techniques: normal-aware Lipschitz/eikonal per-LOD students, coupled adjacent-LOD blend loss, conservative 1-Lipschitz root projection, smoothstep C1 octree blending, six-pass endpoint/interpolation 1-Lipschitz hinge refits and audited descriptor lip bound covering endpoints and interpolated fields; continuous interp mean surface RMS 0.094379→0.009563 before→after refit (vs evolved baseline 0.025506→0.009563), descriptor lip 6.8820 (standalone NumPy trainer; FLDD type 14 runtime only) | 6 | 472.1 KB | 17.35× | 0.001200 | 0.007047 | 9.22° | 1947.11 |
| `neural_evolutionary_mixed_lod_mimic` | Neural evolutionary octree warm start + mixed-shape LOD-0 root using all nine basic SDF primitive types (ellipsoid, sphere, box, rounded box, capsule, cylinder, cone, torus, plane) with optimized non-uniform scale and quaternion rotations + all NLM techniques: normal-aware Lipschitz/eikonal per-LOD students, coupled adjacent-LOD fine-tuning, conservative 1-Lipschitz root projection, smoothstep C1 blending, six-pass endpoint/interpolation residual refits and audited descriptor lip covering endpoints and interpolated fields; continuous interp mean surface RMS 0.091667→0.007069 before→after refit (vs evolved baseline 0.025506→0.007069), descriptor lip 4.1806 (standalone NumPy trainer; FLDD type 14 runtime only) | 6 | 472.8 KB | 17.33× | 0.001444 | 0.009850 | 10.60° | 2827.02 |
| `neural_evolutionary_skeleton_lod_mimic` | Neural evolutionary octree warm start + detailed 69-joint/68-bone rabbit-skeleton-anchored LOD-0 root (19-vertebra vertebral column, five rib pairs, rotated head/arms/legs; 25 shapes placed around bones using all nine basic SDF primitive types with non-uniform scale and quaternion rotations within a 0.12 bone-anchor radius, loss 2.467e-4) + all NLM techniques; color-coded skeleton overlay drawn in basic renders and embedded in Basic + Glass 8+8 MP4 videos; continuous interp mean surface RMS 0.090009→0.007101 before→after refit (vs evolved baseline 0.025506→0.007101), descriptor lip 3.6118 (standalone NumPy trainer; FLDD type 14 runtime only) | 6 | 473.4 KB | 17.30× | 0.001318 | 0.008707 | 9.90° | 3630.91 |
| `xdf` | Execution-Aware Predictive Cell Hierarchy (FLDD evaluator type 15, format v1.7): parent-predicted sparse quantized quadratic residuals in Morton-ordered 64-cell pages, 24-byte cell records, level bitsets/prefix ranks/page directories, page-shared quantization, packed coefficient pool, bounded state-carrying traversal, blend-gradient-correct smooth sibling blending, analytic gradients reused for normals and certified conservative bounds | 4 | 2875.1 KB | 2.85× | 0.001274 | 0.006283 | 9.58° | 32.62 |

Additional v1.5 algorithms are selectable and benchmarked by `sdfc compare --algorithms all`:
`predictive` (causal block vector prediction + adaptive quantization/RLE/zlib), `block_transform`
(sparse 3D DCT/Haar/lifting), `gpu_texture` (direct BC4_UNORM/BC4_SNORM with Vulkan capability
query), `lifting_wavelet` (CDF 5/3, CDF 9/7, Haar), `tensor_train` (TT-SVD, direct contraction or
cache) and `adaptive` (Adaptive 2.0 FLDD type-13 v2 calibrated multi-objective mixed-codec
hierarchy with regional features, complete 10-objective Pareto records, bounded global beam
search, homogeneous execution pages, dictionary locality, LOD-aware schedules, safety flags and
legacy v1 compatibility). Their generated benchmark rows/JSON report separate disk/runtime sizes
and codec/adaptive statistics without pre-computed claims; debug modes 36–41 visualize adaptive
regions.

Measurements for the v1.5 rows (`predictive`, `block_transform`, `gpu_texture`, `lifting_wavelet`, `tensor_train`, `adaptive`) were produced by `sdfc compare --algorithms all` in the same run and are recorded in `docs/ALGORITHM_BENCHMARK.md` and `assets/algorithms/comparison.json`; Adaptive 2.0 built 3009 regions (2633 leaves) with 82956 candidate evaluations, 79234 local frontier records and 6 dictionary entries (768 B); the selected codec mix is analytical=114, hybrid=348, recursive/XDF-cell=126, predictive=2202, block_transform=1, gpu_texture=200, lifting_wavelet=1, symbol=9, tensor_train=8, with `global_pareto_beam` status (83240 global states, root frontier 16, beam 16), 161 homogeneous pages (8 families, 1054 padding words), calibration R² 0.9830 (MAE 0.0342 ns), certified near-surface bounds 0.31388 vs empirical 0.00597, transition safe and measured thresholds satisfied. The Vulkan device capability query reports BC4_UNORM and BC4_SNORM support on the RADV test device; the benchmark uses `bc4_snorm` directly with no format fallback.

Measurements for the v1.6 `neural_evolutionary` row come from importing the committed
`models/rabbit_evolved/model.nevs` artifact in the same `sdfc compare --algorithms all` run:
FLDD evaluator type 14, 2,801 nodes (2,451 leaves, 350 subdivided), depth 5, 6 LODs, 2,803
instructions (2 root primitives plus one local quadratic residual per non-root node), 16-bit
parameter pool, 229.9 KB FLDD field + 240.7 KB octree/bounds = 471.6 KB core (17.37× vs grid),
surface RMS 0.001121 / max 0.009030, normal mean 9.45°, IoU 0.9910, measured thresholds
SATISFIED (topology component count is 2/1 while IoU stays above 0.99; conservative bounds are
labelled empirical/loose, and validated transition blending is unsafe so discrete LOD switching
is used). The standalone trainer ran 5 generations (population 10, 50 candidates, 7 Pareto
solutions) for 218.6 s CPU with neural guidance ablation Δ = 1.835, and debug modes 42–48
visualize neural expression family, complexity, dictionary reuse, error heatmap, candidate/Pareto
count, storage and evaluation-cost/bound status. FLDD type 14 supports 16-bit half and 32-bit
float parameter pools; `neural_evolutionary` is selectable with `--algorithm neural_evolutionary`
(or aliases `neural`, `neuroevolution`, `evoneural`) and `--neural-model` / `--neural-pareto` /
`--builtin-neural`.

Measurements for the v1.6 per-LOD `neural_lod_mimic` row come from the committed
`models/rabbit_lod_mimic/` artifact (warm-started hierarchy from the EHSC balanced prior while
retraining one neural student per octree LOD against the original exact-triangle SDF and
revalidating every LOD): FLDD evaluator type 14, 16-feature two-tanh-hidden-layer MLPs (width 32,
60 epochs, 6 LOD depth cutoffs 0/1/2/4/5/6; average student validation surface RMS 0.02341),
2,049 nodes (1,793 leaves, 256 subdivided), 4 shared root primitives, 2,044 instructions, 16-bit
parameters, 168.0 KB FLDD field + 176.1 KB octree/bounds = 345.1 KB core (23.74× vs grid, 6.82×
vs OBJ; 349.7 KB on disk), training 10.16 s CPU. Standalone deterministic CPU/dense-surface
validation (3,000 exact surface samples, 800 validation samples) gives surface RMS 0.001693, max
0.008400, mean 0.001278, normal mean 10.92°, grad deviation 0.095, IoU 0.9983, thin recall 0.969,
components 2/2, SDF RMS 0.003358 / max 0.032630, measured thresholds SATISFIED; per-LOD surface RMS
decreases 0.025758 → 0.025210 → 0.012021 → 0.002273 → 0.001717 → 0.001693. Fresh full-raymarch ray times are 47.73/85.54/213.00/567.72/641.80/644.64 ms per LOD, with
auto-LOD 443.01 ms at 480×360 (avg LOD 3.55) and 644.52 ms at 640×480 (est. ~1.27 GFLOP finest frame); FLDD type-14 renders use an extended convergence budget (at least 1024 primary iterations and up to 256 secondary steps).
The committed artifact's validation metrics were produced with the standalone deterministic CPU/dense-surface evaluator; GPU runtime imagery and hardware timestamp timings were generated with the full raymarch pipeline on the RADV device. Full GPU validation can be regenerated with `sdfc compare --algorithms all` on a working Vulkan host. `neural_lod_mimic` is selectable with
`--algorithm neural_lod_mimic` (aliases `neural_lod`, `lod_mimic`, `neural_mimic`, `nlm`) and
`--neural-model` / `--neural-pareto`; `train-lod-mimic`/`lod-mimic` train models, and
`import-neural` builds assets offline from validated NEVS artifacts. The standalone trainer now has
54 tests (9 legacy, 11 EHSC, 23 advanced and 11 Neural LOD Mimic tests).

**Normal-aware Neural LOD Mimic.** `neural_lod_mimic_normal` adds an auxiliary four-output
normal head (SDF + unit normal) to every per-LOD neural student with a normal-vector MSE term,
then warm-starts the 2,049-node hierarchy from `models/rabbit_lod_mimic/model.json` and refits
leaf local quadratic residuals with value-plus-gradient constraints against 60,000 exact surface
samples and 30,000 near-surface probes (850 leaves accepted, 66 rejected, 363 skipped). The
exported artifact keeps the same 345.1 KB core, 2,049 nodes, 4 primitives and 6 LODs, while
improving finest surface RMS from 0.001693 to 0.001486, max error from 0.008400 to 0.008984,
normal mean error from 10.92° to 9.79°, thin recall to 0.990 and IoU to 1.0000; training takes
37.80 s CPU and fresh basic ray time is 669.89 ms finest / 455.18 ms auto-LOD. It is selectable
with `--algorithm neural_lod_mimic_normal` (aliases `neural_lod_normal`, `lod_mimic_normal`,
`nlm_normal`) and `train-lod-mimic-normal`.

**Lipschitz-constrained Neural LOD Mimic.** `neural_lod_mimic_lipschitz` extends the normal-aware
mode with explicit 1-Lipschitz/eikonal constraints. Each four-output per-LOD student adds an
analytic input-gradient hinge on the scalar SDF output (`||grad f|| <= 1`, weight 2.0) and an
eikonal term pulling the gradient toward unit norm (0.35), plus a unit-normal-head penalty (0.1).
The LOD-0 smooth-union root is projected to conservative 1-Lipschitz ellipsoid primitives
(`(||q/r|| - 1) * min(r)`, exact zero surface, gradient norm <= 1 everywhere; four ellipsoids
audited at max 0.9999). All 2,037 internal and leaf quadratic residual nodes are then refit
top-down against 60,000 exact surface samples, 30,000 near-surface probes, the balanced training
set and a deterministic 15-point per-node lattice/domain set (30,555 points) with value +
reference-normal-gradient rows and an iterative damped-Newton 1-Lipschitz hinge on the total field
gradient over 343 local probes per node; all 2,037 nodes fitted (0 rejects) with analytic
non-blended gradient max 1.0019, p99 0.9984 and violation fraction 0 on 121,955 samples. The
exported hierarchy uses linear octree blend weights, a 0.15 blend half-band and a 0.80 residual
safety scale; its conservative descriptor Lipschitz bound is 1.7133 (empirical blended field
gradient max 1.6634 across LODs and 1.3553 at the finest LOD, p99 1.1465, >1.05 fraction 4.65%),
so sphere tracing steps are conservatively bounded by `d / lip` with no overshoot. The asset keeps
the same 345.1 KB core (23.74× vs grid), 2,049 nodes, 4 root primitives and six LODs
(`models/rabbit_lod_mimic_lipschitz/`, 107.72 s CPU training). Standalone dense-surface validation
gives finest surface RMS 0.004765, max 0.017872 (limit 0.025), normal mean 11.39° (limit 35°),
gradient deviation 0.130, IoU 0.9884, thin recall 0.854; fresh GPU ray times are 696.29 ms finest /
460.61 ms auto-LOD (480×360) and 3113.12 ms glass 8+8. The trainer exposes
`train-lod-mimic-lipschitz` (alias `lod-mimic-lipschitz`), `--lipschitz-weight`,
`--lipschitz-eikonal-weight`, `--lipschitz-cap`, `--lipschitz-refit-weight`,
`--lipschitz-blend-delta`, `--lipschitz-residual-scale`, `--lipschitz-linear-blend` and
ablation flags (`--lipschitz-window`, `--no-lipschitz-window`, `--no-lipschitz-lattice`,
`--no-lipschitz-root-ellipsoid`); the codec accepts `--algorithm neural_lod_mimic_lipschitz`
(aliases `neural_lod_lipschitz`, `lod_mimic_lipschitz`, `nlm_lipschitz`, `nlml`) and
`--neural-model`. Full per-LOD validation and the blended-gradient audit are in
`docs/report/technical_report.tex` and `models/rabbit_lod_mimic_lipschitz/`.

**Interpolation-aware Lipschitz Neural LOD Mimic.** `neural_lod_mimic_lipschitz_interp` extends the
Lipschitz-constrained mode rather than replacing it, adding explicit optimization of the
continuous LOD timeline and residual fitting for it. Three changes work together (all
training-time; runtime still executes the analytical FLDD type-14 hierarchy):
(1) the six LOD slots use an interpolation-optimized octree cutoff schedule
**0, 2, 3, 4, 5, 6** instead of 0, 1, 2, 4, 5, 6 — the near-redundant depth-1 refinement
(8 octants, which barely changed the root field) is dropped so every later LOD is closer to the
reference and every rendered transition is smoother; (2) the hierarchy uses **smoothstep C1
octree blending** (`blend_delta = 0.15`, `linear_blend = false`) instead of linear spatial blend
weights, reducing surface error at the same blend width while the temporal adjacent-LOD field
blend stays exactly linear; (3) every per-LOD four-output student keeps its SDF + normal +
analytic 1-Lipschitz/eikonal loss, and all six heads are then fine-tuned jointly for 80 epochs
with a coupled adjacent-LOD linear interpolation blend loss (`--interp-weight 0.75`, lr 0.01,
five fractional α samples, exact analytic gradients verified against finite differences), lowering
validation mean student interpolation surface RMS from 0.042957 to 0.040699 and SDF RMS from
0.098993 to 0.094719. The internal/leaf residual refit runs **four passes** over the dense 60,000
surface + 30,000 near-surface + 30,555 lattice/domain probes, reference-normal gradient rows and
damped-Newton 1-Lipschitz hinge, with lower lattice value weight (0.85) and explicit endpoint-LOD
(`--interp-endpoint-weight 1.0`) and adjacent-LOD (`--interp-refit-weight 0.5`) blend constraints
over five α samples; all 2,037 nodes are fitted in each pass (8,148 fits, 0 rejects), with
analytic non-blended gradient max 1.0020, p99 0.9984 and 0% >1.05 over 121,955 samples. The
conservative 1-Lipschitz root, residual scale 1.0 and the same 345.1 KB / 2,049-node /
4-primitive / 2,044-instruction hierarchy are preserved; only the 2,037 residual polynomials,
LOD cutoffs and metadata change. Continuous validation over every adjacent pair and nine α
samples improves mean surface RMS from 0.009104 to **0.006525** before→after refit on the
optimized schedule (−28.3%), and versus the previous committed Lipschitz NLM
(0.011917→0.006525, **−45.2%**); mean SDF RMS improves 0.016004→**0.010589** (versus
0.021797, −51.4%). Per-pair surface RMS on the new cutoffs drops 0.017457→0.015759 (L0→L1 at
depths 0→2), 0.010872→0.008263 (2→3), 0.006704→0.004067 (3→4), 0.005379→0.002423 (4→5) and
0.005109→0.002113 (5→6). The exported conservative descriptor lip is **2.6315** (1.03 × the
audited endpoint maximum 2.5549 at LOD 1; finest endpoint max 2.0583, interpolated-field max
2.3614 with p99 1.5624 and >1.05 fraction 13.89%), so sphere tracing remains conservatively
bounded by `d/lip` for both endpoints and interpolated fields. Standalone dense-surface validation
gives finest surface RMS **0.001555**, max **0.007987**, mean 0.001140, normal **9.09°**, grad
deviation 0.1110, IoU **0.9983**, thin recall 0.969, SDF RMS 0.003988 / max 0.028996, thresholds
SATISFIED; per-LOD surface RMS is 0.020528, 0.011090, 0.004110, 0.002047, 0.001544, 0.001555 with
normal error 34.40°, 25.43°, 16.59°, 12.27°, 10.38°, 9.09° at cutoffs 0, 2, 3, 4, 5, 6. Training
takes 297.41 s CPU (2.9 s mesh/BVH, 24.7 s students including coupled fine-tuning, 167.6 s
four-pass refit, 62.5 s evaluation); fresh GPU ray times are 119.92, 369.23, 612.51, 841.53,
945.31 and 945.63 ms per LOD, 944.92 ms finest render, 628.43 ms auto-LOD at 480×360 (avg LOD
3.43), 945.81 ms auto 640×480, and 3763.39 ms glass 8+8. The trainer exposes
`train-lod-mimic-lipschitz-interp` (alias `lod-mimic-lipschitz-interp`) with defaults
`--interp-refit-weight 0.5`, `--interp-endpoint-weight 1.0`, `--interp-refit-passes 4`,
`--lipschitz-domain-weight 0.85` and smoothstep blend for the interpolation-aware variant; the
codec accepts `--algorithm neural_lod_mimic_lipschitz_interp` (aliases
`neural_lod_lipschitz_interp`, `lod_mimic_lipschitz_interp`, `nlm_lipschitz_interp`, `nlml_interp`,
`nlmli`) and `--neural-model`; full metrics are in
`models/rabbit_lod_mimic_lipschitz_interp/` and the unified paper.

**Neural evolutionary + all NLM techniques.** `neural_evolutionary_lod_mimic` is a new codec built
on top of Neural Evolutionary: it warm-starts the committed evolved octree hierarchy
(`models/rabbit_evolved/model.json`; 2,801 nodes, 6 LODs at depth cutoffs 0/1/2/3/4/5) and distills
an NLM multi-ellipsoid LOD-0 root (8 conservative 1-Lipschitz ellipsoids; root gradient max
0.9985, p99 0.9309, violation fraction 0) while retaining the evolved residual octree. It applies
every Neural LOD Mimic technique on top of it (all training-time; runtime executes analytical
FLDD type 14 only): six four-output per-LOD students with SDF + unit-normal heads, analytic
1-Lipschitz/eikonal and unit-normal penalties trained for 300 epochs, 120 epochs of coupled
adjacent-LOD linear interpolation fine-tuning (student validation mean interpolation surface RMS
0.039445→0.037547 and SDF RMS 0.091439→0.088006), smoothstep C1 octree blending
(`blend_delta = 0.08`, `linear_blend = false`) while temporal LOD blending stays linear, and
six-pass internal/leaf residual refits with value + reference-normal-gradient + 1-Lipschitz hinge
rows plus endpoint/interpolation blend constraints over 90,000 surface, 45,000 near-surface and
42,000 lattice/domain probes (lattice weight 0.85, endpoint weight 1.0, interpolation weight 0.5,
five α samples). The six passes fit 2,795/2,798/2,800/2,800/2,800/2,800 of the 2,800 residual nodes
(5/2/0/0/0/0 rejected; 16,793 fits, 7 rejects) in 302.0 s; the analytic non-blended audit after
refit has gradient max 1.0020, p99 0.9978 and 0% >1.05 over 178,400 samples. Dense-surface
validation reaches surface RMS **0.001200**, max **0.007047**, mean 0.000903, normal **9.22°**,
grad deviation 0.1495, IoU **1.0000**, thin recall 0.958, SDF RMS 0.004636 / max 0.052065,
thresholds SATISFIED; per-LOD surface RMS is 0.017003, 0.015748, 0.009016, 0.003943, 0.001921,
0.001200 with max 0.061877, 0.065607, 0.038635, 0.018126, 0.021090, 0.007047 and normal error
42.54°, 39.35°, 32.01°, 22.42°, 13.46°, 9.22°. Continuous interpolation validation over every
adjacent pair and nine α samples improves mean surface RMS from 0.094379 to **0.009563**
before→after refit (−89.9%) and mean SDF RMS 0.105135→0.022883 (−78.2%); versus the pure evolved
baseline (mean surface RMS 0.025506, SDF RMS 0.029240) the final model improves interpolation
surface RMS by 62.5% and SDF RMS by 21.7%. Per-pair after-refit mean surface RMS is 0.018209
(L0→L1), 0.014463 (1→2), 0.008429 (2→3), 0.004362 (3→4) and 0.002350 (4→5). Endpoint blended
gradient audit max is 6.6816 (LOD 2; finest 3.9879) and interpolated-field audit max is 5.5961
(p99 2.0795), covered by the exported conservative descriptor lip **6.8820**, so sphere tracing
remains bounded by `d/lip` for endpoints and interpolated fields. Training takes 384.05 s CPU
(2.9 s mesh/BVH, 33.4 s students, 2.8 s NLM root fit, 302.0 s six-pass refit, 23.7 s evaluation);
fresh GPU basic ray times are 684.11, 719.21, 931.08, 1311.86, 1740.81 and 1948.09 ms per LOD,
1947.56 ms finest, 1301.55 ms auto-LOD at 480×360 (avg LOD 4.28), 1945.74 ms auto 640×480, and
5489.62 ms glass 8+8. The trainer exposes `train-neural-evolutionary-lod-mimic` (aliases
`neural-evolutionary-lod-mimic`, `train-evolved-nlm`, `evolved-nlm`); the codec accepts
`--algorithm neural_evolutionary_lod_mimic` (aliases `neural_evolutionary_nlm`,
`evolved_lod_mimic`, `evolved_nlm`, `nevo_lod_mimic`, `nevo_nlm`, `nelm`) and `--neural-model`;
artifacts are in `models/rabbit_neural_evolutionary_lod_mimic/`.

**Neural evolutionary + mixed-shape NLM.** `neural_evolutionary_mixed_lod_mimic` is the 23rd codec:
it warm-starts the evolved octree (`models/rabbit_evolved/model.json`; 2,801 nodes, depth 5, 6 LODs
at cutoffs 0/1/2/3/4/5) and fits a mixed-shape LOD-0 root with all nine basic SDF primitive types
— 3 ellipsoids, 2 spheres, 3 rounded boxes, 2 boxes, 2 capsules, 1 cylinder, 2 cones, 1 torus and
1 smooth-subtracted plane (17 primitives; 17 non-uniform scales and 16 rotated quaternions; 20,000
deterministic iterations, k 0.0576, loss 2.827e-4). The root is projected conservatively (3 flagged
`FOLD_LIPSCHITZ_ELLIPSOID` ellipsoids plus 14 exact 1-Lipschitz basic primitives, root audit
gradient max 1.0000, violation fraction 0), then all NLM techniques are applied: 300-epoch
normal-aware 1-Lipschitz/eikonal students, 120-epoch coupled adjacent-LOD fine-tuning (student
interp surface RMS 0.039445→0.037547), smoothstep C1 blending (`blend_delta = 0.08`; temporal LOD
blending stays linear), and six-pass endpoint/interpolation residual refits over 90,000 surface +
45,000 near-surface + 42,000 lattice/domain probes (2,796/2,798/2,799/2,799/2,799/2,799 fitted,
4/2/1/1/1/1 rejected, 16,790 fits, 10 rejects, 447.1 s; post-refit non-blended analytic audit max
1.6779, p99 0.9984, violation 0.0003). Dense-surface validation reaches surface RMS **0.001444**,
max **0.009850**, mean 0.001036, normal **10.60°**, grad dev 0.1197, IoU **1.0000**, thin recall
0.969, SDF RMS 0.003443 / max 0.029453, thresholds SATISFIED; per-LOD surface RMS is 0.010257,
0.010499, 0.007876, 0.004200, 0.002050 and 0.001444 at cutoffs 0/1/2/3/4/5 (coarse LODs improve
over Nevo + NLM; LOD 1 is slightly above LOD 0 rather than strictly monotone), with normal error
23.84°, 23.90°, 23.07°, 22.44°, 16.94° and 10.60° and IoU 0.9203, 0.9103, 0.9369, 0.9751, 0.9934
and 1.0000. Continuous interpolation over five pairs and nine α samples improves mean surface RMS
0.091667→0.007069 before→after refit (−92.3%) and mean SDF RMS 0.095762→0.011358 (−88.1%); versus
the pure evolved baseline (0.025506 surface, 0.029240 SDF) final surface RMS is 72.3% lower and SDF
RMS 61.2% lower; per-pair after-refit surface RMS is 0.011645, 0.010215, 0.006949, 0.004084 and
0.002451. Endpoint blended audit max 4.0588 (LOD 4/5) and interpolated-field audit max 4.0588
(p99 1.6016, >1.05 fraction 9.82%) are covered by the exported conservative descriptor lip
**4.1806**. The 17-primitive mixed root raises per-step GPU cost: fresh basic ray times are 597.37,
879.66, 1299.48, 1919.10, 2498.25 and 2828.03 ms per LOD; 2827.50 ms finest, 1889.84 ms auto-LOD
at 480×360 (avg LOD 4.28), 2828.04 ms auto 640×480, and 9846.28 ms glass 8+8. Training takes
803.23 s CPU (3.0 s mesh/BVH, 52.0 s students, 212.9 s mixed root fit, 447.1 s six-pass refit,
46.7 s evaluation). The trainer exposes `train-neural-evolutionary-mixed-lod-mimic` (aliases
`neural-evolutionary-mixed-lod-mimic`, `train-evolved-mixed-nlm`, `evolved-mixed-nlm`,
`train-nevo-mixed-nlm`, `nevo-mixed-nlm`); the codec accepts
`--algorithm neural_evolutionary_mixed_lod_mimic` (aliases `neural_evolutionary_mixed_nlm`,
`evolved_mixed_lod_mimic`, `evolved_mixed_nlm`, `nevo_mixed_lod_mimic`, `nevo_mixed_nlm`,
`mixed_shape_nlm`, `mixed_nlm`, `nevo_mixed_shapes`) and `--neural-model`; artifacts are in
`models/rabbit_neural_evolutionary_mixed_lod_mimic/`.

**Neural evolutionary + rabbit-skeleton NLM.** `neural_evolutionary_skeleton_lod_mimic` is the
24th codec: it warm-starts the evolved octree (`models/rabbit_evolved/model.json`; 2,801 nodes,
depth 5, 6 LODs at cutoffs 0/1/2/3/4/5) and uses a detailed articulated rabbit skeleton — 69
joints, 68 bones, a 19-vertebra vertebral column (3 sacral, 5 lumbar, 7 thoracic, 4 cervical), five
rib pairs, skull/jaw/snout, two 3-joint ears, four-joint forelimbs (shoulder/elbow/wrist/paw),
five-joint hindlimbs (hip/knee/hock/foot/toe) and a tail, with stored pose quaternions for head
yaw 12°/pitch −6°/roll 4°, shoulder/elbow/wrist and hip/knee/hock rotations plus 11 animation
rules. Twenty-five shapes are anchored around named bones/joints using all nine basic SDF primitive
types — 4 ellipsoids, 3 rounded boxes, 9 capsules, 1 sphere, 3 cones, 1 cylinder, 2 boxes, 1 torus
and 1 smooth-subtracted ground plane — with 24 non-unit scales and 24 rotated quaternions. A
deterministic 12,000-iteration hill climb keeps every shape center within 0.12 of its bone anchor
(25/25 anchored; mean offset 0.0426, max 0.119999; loss 4.369e-3 → 2.467e-4, k 0.03594; 1,000
dense surface samples plus the training set; 69.0 s). The root is projected conservatively (4
flagged `FOLD_LIPSCHITZ_ELLIPSOID` ellipsoids plus 21 exact 1-Lipschitz basic primitives, root
audit gradient max 1.0000, violation 0), then all NLM techniques run: 300-epoch normal-aware
1-Lipschitz/eikonal per-LOD students, 120-epoch coupled adjacent-LOD fine-tuning, smoothstep C1
spatial blending (`blend_delta = 0.08`; temporal LOD blending stays linear), and six-pass
endpoint/interpolation residual refits over 90,000 surface + 45,000 near-surface + 42,000
lattice/domain probes (2,797/2,800/2,800/2,800/2,800/2,800 fitted, 3/0/0/0/0/0 rejected, 16,797
fits, 3 rejects, 582.6 s). The non-blended post-refit analytic audit has gradient max 1.0019,
p99 0.9992 and violation 0; endpoint blended audit max is 3.5066 at LOD 3 (finest 3.2070, p99
2.0410) and interpolated-field audit max 3.2070 (p99 1.7011, 9.90% >1.05), covered by the exported
conservative descriptor lip **3.6118**. Dense-surface validation reaches surface RMS **0.001318**,
max **0.008707**, mean 0.000953, normal **9.90°**, grad dev 0.1245, IoU **0.9983**, thin recall
0.958, SDF RMS 0.003763 / max 0.049114, thresholds SATISFIED; per-LOD surface RMS is 0.010341,
0.009794, 0.007477, 0.004152, 0.001917 and 0.001318 with max 0.042944, 0.043815, 0.036469,
0.025180, 0.017316 and 0.008707, normal error 22.64°, 22.84°, 21.33°, 19.08°, 13.95° and 9.90° and
IoU 0.9186, 0.9219, 0.9402, 0.9801, 0.9934 and 0.9983 at cutoffs 0/1/2/3/4/5. Continuous
interpolation over five pairs and nine α samples improves mean surface RMS 0.090009→0.007101
before→after refit (−92.1%) and mean SDF RMS 0.093140→0.010683 (−88.5%); versus the pure evolved
baseline (0.025506 surface, 0.029240 SDF) final surface RMS is 72.2% lower and SDF RMS 63.5%
lower; per-pair after-refit surface RMS is 0.011621, 0.010023, 0.007115, 0.004221 and 0.002525.
The skeleton is serialized as `skeleton.json` + `skeleton.overlay`; `sdfc render/animate
--skeleton-overlay PATH` projects the 69 joints, 68 bones and 11 rules with the exact camera basis
and draws a color-coded, dark-outlined skeleton over the frames, and the skeleton codec's Basic and
Glass 8+8 MP4s embed the overlay on every frame. Fresh basic ray times are 767.20, 1153.54, 1650.97, 2279.72, 3256.36, 3631.75 ms per
LOD, 3632.32 ms finest, 2448.64 ms auto-LOD 480×360 (avg LOD 4.28) and
3631.46 ms auto 640×480; glass 8+8 is 14805.70 ms. Training takes 815.67 s CPU
(2.9 s mesh/BVH, 34.2 s students, 69.1 s skeleton root fit, 582.6 s six-pass refit, 67.5 s
evaluation). The trainer exposes `train-neural-evolutionary-skeleton-lod-mimic` (aliases
`neural-evolutionary-skeleton-lod-mimic`, `train-evolved-skeleton-nlm`, `evolved-skeleton-nlm`,
`train-nevo-skeleton-nlm`, `nevo-skeleton-nlm`, `train-neural-evolutionary-skeleton-nlm`,
`neural-evolutionary-skeleton-nlm`); the codec accepts `--algorithm
neural_evolutionary_skeleton_lod_mimic` (aliases `neural_evolutionary_skeleton_nlm`,
`evolved_skeleton_lod_mimic`, `evolved_skeleton_nlm`, `nevo_skeleton_lod_mimic`,
`nevo_skeleton_nlm`, `skeleton_shape_nlm`, `rabbit_skeleton_nlm`, `skeleton_nlm`, `nesm`) and
`--neural-model`; artifacts are in `models/rabbit_neural_evolutionary_skeleton_lod_mimic/`.

- `xdf` is the 25th production codec (FLDD evaluator type 15, format v1.7): a Morton-ordered paged sparse hierarchy of parent-predicted quantized sparse quadratic residuals with fixed 24-byte cell records, level presence bitsets/prefix ranks, sparse page directories, page-shared 8/16/32-bit quantization scales, packed coefficient pool and cold `OCTREE`/`BOUNDS` selection metadata. On the shared rabbit run it has 27,289 cells (3,411 internal, 23,878 leaves) in 1,007 pages, 80,469 active 16-bit coefficients in 49,134 pool words, 848.7 KB FLDD payload (847.2 KB hot LOD cells) plus ~1,918.8 KB cold metadata, 2,875.1 KB core (2.85× vs grid, 0.82× vs OBJ), 4 LODs at depth cutoffs 3/4/5/6, build 1.392 s, certified outside/inside leaves 15,029/4,464, surface RMS 0.001274 / max 0.006283, SDF RMS 0.001161 / max 0.005536, normal 9.58°, grad dev 0.071, IoU 0.9889, thin recall 0.987, components 2/1, thresholds SATISFIED and transition blending SAFE (0% sign flips). Certified leaf near/far bounds 0.010578/0.016105 vs empirical 0.010392/0.015935 (conservative refinement target NOT met, reported separately). Finest basic render 32.87 ms (auto 22.79 ms at 480×360, avg LOD 2.53), 6.31 field evaluations/pixel, 48.77 node visits/pixel, 410.00 coefficient loads/pixel, 6.31 analytic-gradient evaluations/pixel (one traversal per normal), 1.06 uncertain-bound steps/pixel, max visited depth 6, load/upload 4.76 ms and 3,162,792 B GPU asset buffers. The dedicated test suite `tests/test_xdf.py` adds 20 checks for synthetic geometry/topology, type-15 layout/mask/page/scale/child/bound invariants, deterministic serialization, malformed-payload rejection, 8/16/32-bit quantization, node budgets, classified-leaf safety, finite-difference gradients, LOD interpolation, debug modes, glass secondary rays and serialized re-validation; the main suite exercises XDF in compare/query/LOD/gallery checks.

The glass material experiment renders all 25 algorithm variants with 8 reflection steps and 8
refraction steps (basic vs glass toggle in the web showcase); glass ray times range from 13.84 ms
(deflate16) to 14798.19 ms (neural_evolutionary_skeleton_lod_mimic),
with neural_evolutionary_mixed_lod_mimic at 9840.01 ms,
neural_evolutionary_lod_mimic at 5484.74 ms, neural_lod_mimic_lipschitz_interp at 3759.04 ms,
neural_lod_mimic_lipschitz at 3113.32 ms, neural_lod_mimic_normal at 2077.16 ms, Hybrid at 93.69 ms,
Neural LOD mimic at 2062.72 ms, Neural evolutionary at 1648.89 ms and
XDF paged runtime at 131.00 ms.

**Advanced hybrid evolutionary trainer.** The standalone trainer was redesigned as a modular
training-time optimization framework under `tools/neural_sdf_trainer/advanced/`: NSGA-II,
NSGA-III and MOEA/D; CMA-ES, Differential Evolution (rand/1/bin and best/1/bin), Adam, L-BFGS
and CMA-ES+L-BFGS continuous parameter refinement; fixed, UCB1, Thompson Sampling and
contextual LinUCB adaptive mutation; MAP-Elites, novelty search, ring-island migration and a
persistent historical Pareto archive with hypervolume monitoring; MLP, SIREN, multi-resolution
hash-MLP and ensemble neural architectures with explicit SDF/normal/eikonal/sign/surface loss
components, primitive-classifier-guided proposals, active learning with ensemble uncertainty,
multi-fidelity staged evaluation with cache/promotion, quantization-aware exact compiled
FLDD/NEVS fitness, genuine dihedral curvature and BVH ray thickness sampling, empirical
topology diagnostics, LOD-aware objectives, compression-aware simplification and versioned
checkpoints preserving RNG/optimizer/archive/bandit/dataset state with deterministic
continuation tests. The exported runtime representation remains purely analytical FLDD
type 14; no neural or Python dependency is added to Vulkan. The reference baseline remains the
default configuration; experimental strategies are enabled through the documented flags and
presets (`baseline`, `accuracy`, `maximum_compression`, `balanced`,
`maximum_quality_diversity`, `hybrid_advanced`). Training fits solid and surface volumes jointly:
sampler version 3 balances interior/exterior solid-volume and surface samples with a 35% volume
weight share, all neural architectures use balanced SDF + near-surface + sign-margin geometry
losses, and local refinement caps dense zero-level surface weights against solid-volume/probe
constraints with sign-guarded weighted fits. `evaluate_metrics()` reports volume RMS and
interior/exterior sign-mismatch metrics that enter fitness, Pareto and multi-fidelity selection,
preventing surface-only shells that leave interior holes or phantom exterior solids. Multi-generation
evolution now evaluates offspring before survivor selection, preserves error/accuracy/balanced/
fewest-primitive/size champion elites, records monotonic per-generation best error/parsimony/fitness
history, includes explicit accuracy and parsimony challengers plus simplification every generation,
and feeds per-offspring mutation outcomes back to the mutation learner. See
[`docs/ADVANCED_OPTIMIZATION.md`](docs/ADVANCED_OPTIMIZATION.md) for CLI usage, component
interfaces, checkpoint semantics, visualization controls and benchmark methodology.

Measurements: Stanford bunny, balanced preset, 12,000 validation samples, AMD Radeon (RADV
Rembrandt), 640×480 primary rays, camera distance 2.2, finest LOD. See
[`docs/ALGORITHM_BENCHMARK.md`](docs/ALGORITHM_BENCHMARK.md),
[`docs/ALGORITHMS.md`](docs/ALGORITHMS.md), [`assets/algorithms/comparison.json`](assets/algorithms/comparison.json),
and the technical report for full tables, LOD progression, difference maps, and honest limitations
(`analytical` fails thresholds; `narrowband` uses a 32³ conservative far-field proxy; `wavelet` uses
26-neighbour detail dilation; `recursive` and `self_optimizing` reach five LODs with smooth blending
and separate certified vs empirical bounds; `symbol` reaches five LODs with the smallest accurate
core payload: 650.9 KB = 12.58× vs grid, 5.5× smaller than recursive, 2.9× smaller than wavelet and
6.3× smaller than self-optimizing, with surface RMS 0.001540, max 0.008353, normal 9.87°, IoU 0.9870,
components 2/2 and thin recall 0.982, while its certified bounds are valid but loose and its
Lipschitz-safe stepping + near-hit fallback make ray time slower; `hybrid` meets measured thresholds
but reports the conservative refinement target as not met). Runtime timings on the shared benchmark
machine vary with external load; recursive/self-optimizing/symbol ray times include near-hit
fallback and multi-region blending. The symbol dictionary asset uses 52 learned symbols (30 block +
22 sparse cosine) referenced by 1,391 tree nodes plus 1,200 local block/root-block and 1,154 quadratic
fallbacks; global optimization split 16 codebooks, pruned 12 unused entries and reassigned 15 regions;
stored disk payload is zlib-compressed (358.4 KB stored vs 445.6 KB inflated runtime words).
## Compression presets

| Preset | Max prims | LODs | Max depth | Residual target | Residual memory | Half residuals | Geometry / normal threshold |
|---|---:|---:|---:|---:|---:|---|---|
| `extreme` | 5 | 4 | 5 | 0.010 | 0.5 MB | validated FP16 | 0.045 / 50° |
| `balanced` (default) | 10 | 5 | 6 | 0.004 | 8 MB | off | 0.025 / 35° |
| `high` | 16 | 6 | 7 | 0.0015 | 16 MB | off | 0.010 / 25° |
| `reference` | 16 | 8 | 8 | 0.0005 | 32 MB | off, embedded reference grid (160³) | 0.004 / 15° |

All CLI options (`--max-primitives`, `--max-lods`, `--max-depth`, `--target`, `--residual-memory`,
`--geometry-threshold`, `--normal-threshold`, `--spectral-*`, `--half-residuals`, weights, etc.) are
also exposed as live controls in the interactive editor.

## Pipeline

```
rabbit.obj
 -> mesh preprocessing (normalization, winding check, hole closing, area-weighted surface samples)
 -> GPU BVH (Morton codes -> GPU bitonic sort -> balanced AABB tree) + GPU reference SDF grid
 -> GPU spectral analysis (3D FFT power spectrum + 3D Haar wavelet detail energy)
 -> GPU symmetry / repetition detection (reference SDF correlation)
 -> GPU analytical primitive discovery / fitting (batched GPU evaluation + reductions)
 -> GPU adaptive octree (prefix-sum child allocation, no global atomics)
 -> hybrid: hierarchical shared-vertex trilinear residual fields per depth
    (per-cell least squares -> vertex averaging -> gradient limiting -> smoothing)
 -> recursive: CPU recursion over cached GPU reference SDF + spectral/primitive guidance
    (per-node constant/linear/quadratic/spectral/root-expression model selection ->
     quantization -> conservative classification/bounds -> hard memory budget)
 -> self_optimizing: modular candidate discovery (primitives/composed CSG/linear/quadratic/
    spectral/Haar-WHT cell/root expression/parent residual) -> consistent multi-metric evaluation
    -> hard safety constraints + Pareto frontier + configurable objective -> bounded global hierarchy
    DP/branch-and-bound -> canonical template sharing/dedup -> certified/empirical bounds
 -> symbol: normalize/center reference SDF patches -> deterministic k-means + adaptive splitting ->
    block (4^3) and sparse cosine (3^3) dictionary candidates -> gradient-aligned quaternion + signed
    permutation + offset/amplitude symbol matching -> sparse 4^3 DCT progressive residual layers ->
    local block / quadratic / root coarse-block fallbacks -> bounded global dictionary prune/merge/
    reassign/frequency-order -> type-7 FLDD packing -> certified/empirical bounds
 -> GPU per-leaf / per-LOD conservative error bounds + bottom-up aggregation
 -> GPU validation (geometry, normals, topology, transition blending)
 -> versioned compact .sdfc serialization
 -> GPU runtime: LOD selection + activation + octree/expression/residual evaluator + ray marcher
```

See `docs/ARCHITECTURE.md` for details, `docs/FORMAT.md` for the binary format,
`docs/ALGORITHMS.md` for the algorithm survey and comparison, `docs/ALGORITHM_BENCHMARK.md` for
per-algorithm benchmarks, `docs/BENCHMARK.md` for the hybrid/LOD benchmark,
`docs/COMPRESSION_REPORT.md` for the generated hybrid asset report,
`docs/EXECUTION_AWARE_COMPRESSION.md` for the execution-aware compression research/design report,
`docs/PROTOTYPE_RESULTS.md` for the measured results/figures of all twenty-eight research-prototype entries (including the BASIS mathematical-basis laboratory, Adaptive 2.0 ablations/search, Certified Geometry & Topology Preservation, Hierarchical Shape Intelligence & Structural Compression, Multi-Resolution SDF Intelligence & Adaptive Cross-Scale Compression, Neural Structural Evolution, Universal SDF Representation Compiler, SDF Runtime Scheduler & Execution Planner, Autonomous SDF Research & Compression Intelligence, Universal Geometric Representation Discovery and Universal Geometry Compiler & Representation Interoperability and Geometry Compression at the Information-Theoretic Limit, Universal Procedural Geometry Discovery & Synthesis, Universal Geometry Evolution & Self-Improving Representations and the Matched-Cost GPU Rendering Benchmark),
`docs/TESTING.md` / `docs/PHASES.md` for test coverage and phase status, and
`docs/report/technical_report.pdf` for the single unified scientific paper with citations, all specialist
designs and benchmarks integrated as internal sections, complete algorithm/all-LOD picture galleries,
public-domain figures, and plots.

## Compressed representation

* **Primitive dictionary / expression graph**: sphere, ellipsoid, box, rounded box, capsule,
  cylinder, cone, torus, plane; shared definitions; affine transforms, reflection and repetition
  folds; union / intersection / subtraction and smooth variants.
* **Adaptive octree**: level-order nodes, GPU prefix-sum child allocation, per-node depth, bounds,
  parent/child links, flags, max available LOD, primitive overlap count, gradient/curvature/detail
  statistics, explanation class, per-LOD conservative bounds and measured RMS.
* **Progressive residuals**: for each depth level, a continuous piecewise-trilinear correction field
  defined by corner values shared across active cells at lattice vertices. Boundary faces exposed to
  coarser leaves are constrained to zero; refinement is dilated by one face-neighbour so high-error
  regions are not adjacent to zero-constrained interfaces. Values are fitted per cell with least
  squares (ridge + edge smoothness + gradient clamping), averaged at shared vertices, checked
  against parent gradient (local Lipschitz limiting + smoothing), and stored sparsely only for cells
  with non-negligible correction.
* **LOD hierarchy**: LOD 0 is analytical-only; LOD `k` activates residual depths `<= lodDepth[k]`
  (thresholds are configurable; default spacing pushes early LODs to depths where measured gains
  start and always reaches the max depth at the highest LOD).
* **Per-region LOD continuity**: the activation pass writes a per-node activation weight from the
  leaves that need it; residual nodes are weighted uniformly over their cell, so LOD cuts and
  temporal transitions remain continuous across neighbouring regions.
* **Recursive parent-predicted models**: root/child models $S_{child}=S_{parent}+R_{child}$ built
  from constant/linear/quadratic/windowed-cosine/root-CSG candidates, 8/16/32-bit quantized with
  per-node step, conservative outside/inside classification with Lipschitz covering margin, separate
  empirical vs Lipschitz+covering certified bounds, hard memory budget, and smooth octant weights
  over a blend band crossing adaptive-depth boundaries and LOD transitions. The flattened payload is
  `FLDD` evaluator type 5 (16-word header + 32-byte model descriptors + shared coefficient pool);
  the GPU evaluator uses a bounded iterative traversal with a shared-memory per-workgroup stack,
  fast single-path descent, and full-quality/finer near-hit fallback.
* **Self-optimizing models:** per-region automatic selection among constant/linear/quadratic,
  windowed cosine spectral, Haar/WHT trilinear wavelet cells, local analytical primitives,
  two-primitive composed analytical functions and the root expression; candidates are quantified
  (8/16/32 bit), scored for geometric/near-surface/normal/gradient/boundary error, exact serialized
  bytes and estimated GPU cost, filtered by hard constraints and ranked on a Pareto frontier with
  configurable weights/presets. A bounded global hierarchy optimizer compares leaf vs parent+children
  alternatives under depth/node/memory/evaluation-cost/fit-time/time budgets and reports bounded-DP
  vs bounded-heuristic status. Coefficients are canonicalized/deduplicated across shared templates
  with local axis-flip transforms. `FLDD` evaluator type 6 stores a 16-word header, 10-word
  descriptors and a deduplicated coefficient pool; safe ray stepping uses Lipschitz/error metadata
  with empirical/finest fallback. Format v1.3 appends self-optimizing statistics and remains
  backward-compatible with v1.2/v1.1 assets.
* **Symbol dictionary models:** reference SDF patches are extracted at multiple octree scales,
  centered by local zero-plane translation, and clustered deterministically (farthest-first k-means
  with adaptive splits). Each cluster yields both a reconstructed quantized 4³ block symbol
  (Approach A) and a sparse 3³ tensor-cosine transform-domain symbol (Approach B), stored once in a
  shared dictionary. Each octree region references a symbol through a compact descriptor with
  signed-axis-permutation transform, gradient-aligned quaternion rotation (4 signed bytes), local
  offset, quantized amplitude, and optional sparse 4³ DCT-II residual layers (64-bit mode mask,
  up to 64 coefficients, 1–3 progressive layers) plus local 4³ block, quadratic, or root coarse
  block (8³ on tight memory, 16³ normally) fallbacks. The objective combines geometric error,
  storage, GPU evaluation cost and boundary error with presets/weights; bounded global dictionary
  optimization splits clusters, merges near-duplicate templates, prunes unused symbols, sorts by
  usage frequency and reassigns leaves. The GPU evaluator (`FLDD` type 7) uses iterative shared-stack
  traversal with smooth octant blending and temporal coarse/fine mixing, no recursion, and conservative
  Lipschitz-aware stepping with empirical/finest fallback. Format v1.4 appends symbol statistics and
  keeps v1.1–v1.3 assets loadable; raw or zlib-compressed on-disk payloads are supported while runtime
  words remain random-access.

## Photosphere & Material Lab (render-only)

The normal viewport now renders in front of a procedural cosmic environment and supports a live
material laboratory without modifying compressed geometry or `.sdfc` assets:

* **Procedural environment:** deep-space gradients, deterministic multi-layer stars, domain-warped
  fBm nebula, dust lanes, and a luminous photosphere with limb darkening, convection/granulation,
  warm colour variation, multi-scale corona and limb prominences. Background modes: Photosphere,
  Deep Space, Simple Gradient, Solid Background. `evaluateSky()` is reused by primary misses,
  reflection misses, transmission lookups and environment specular contribution.
* **13 material presets:** Neutral, Glass, Water, Stone, Earth/Soil, Sand, Mud, Metal, Wood, Ceramic,
  Ice, Snow and Grass/Vegetation. Each is a physically based metallic/dielectric material (GGX +
  Smith + Schlick, clearcoat, anisotropy, subsurface, emission) with its own 3D world-space
  procedural pattern (no UVs, tangents, textures or extra SDF evaluations). All parameters remain
  editable; the geometric SDF normal is kept separate from the perturbed shading normal.
* **Refraction and reflection:** The neutral/basic material is strictly opaque (transmission 0,
  no object-to-background distance blend); Glass uses transmission 1.0, IOR 1.50 and clearcoat.
  Glass, Water and Ice use Fresnel reflection/transmission, Snell refraction, bounded interior
  traversal to the exit surface, oriented exit normals, total-internal-reflection handling,
  Beer–Lambert coloured absorption and an absorbed environment fallback for failed exits/step
  limits. Refraction steps are configurable 0–8 (0 disabled, 1 single step, 2–8 multi-step
  interfaces; TIR stays inside the medium within loop/step caps), and reflections trace a
  configurable 0–32 bounce path so smooth/glass surfaces can reflect themselves. A wide tetrahedral
  normal stencil and normal-biased secondary-ray origins keep approximate LOD fields smooth for
  refraction/reflection and free of dark self-shadow patches. Reflection/transmission quality and
  maximum secondary-ray steps (default 96) remain independently configurable.
* **Material Mixer:** primary + secondary layers with Uniform, Height, Slope, Curvature and
  Procedural-noise masks, smooth transition width, blend weight, mask scale/contrast/threshold,
  world-height threshold, slope threshold and noise seed.
* **GPU integration:** one persistent 528-byte `RenderSettingsGpu` buffer at descriptor binding 14
  (verified by `static_assert` against the GLSL layout), refreshed on all descriptor update paths and
  shared by A/B comparison runtimes. `RuntimeParams` (656 bytes) and the `.sdfc` format are unchanged.
* **Editor:** Environment / Photosphere, Material Library, Material Mixer, Lighting and Rendering
  Quality panels in the existing ImGui sidebar, with reset buttons, 0–8 refraction-step and 0–32
  reflection-step sliders and live secondary-ray/TIR counters.
* **Tests and measurements:** `make test` reports **1581 passed, 0 failed** (including Adaptive Compression 2.0 calibration/fallback/Pareto/grouping/dictionary/legacy-v1 checks, Prompt 05 certification math/audit/profile/topology/GPU checks, Prompt 06 structure/grammar/dictionary/residual/LOD checks, Prompt 07 multi-resolution aircraft/scale-space/cross-scale/anisotropic/serialization checks, Prompt 08 evolutionary/neural/transfer/multifidelity/serialization checks, Prompt 09 universal compiler IR/passes/CPU+Vulkan alias/contract/planner/cache/artifact checks, Prompt 10 runtime scheduler scene/LOD/priority/GPU mapping/temporal/budget/artifact checks, Prompt 11 autonomous research catalogue/dataset/candidate validation/isolation/budget/checkpoint-resume/archive/failure/Pareto/strategy/transfer/Vulkan/promotion/artifact checks, Prompt 12 universal-geometry 14-shape/11-family zero-set/field/conversion/decomposition/LOD/compression/GPU/artifact checks, Prompt 13 universal geometry compiler typed-contract/conversion-graph/IR-pass/hybrid-boundary/Pareto-selection/UGC1-serialization/unified-vs-specialized-Vulkan/artifact checks, Prompt 14 information-theory entropy/conditional-bound/MDL/adaptive-bit-allocation/residual/hierarchical/GPU-execution/artifact checks, Prompt 15 procedural-geometry grammar/discovery/symmetry-repetition/symbolic/recursive/hybrid/e-graph/library/neural-guidance/Vulkan/selection/artifact checks, Prompt 16 geometry-evolution typed contracts/serialization/mutation-crossover/Pareto-novelty-QD/transfer/hypotheses/CEGIS/composition/Vulkan/promotion-gate/library/artifact checks, matched-cost GPU rendering protocol/measurement/quality/RADV/WebP/report/prototype checks, all twenty-five codecs, XDF paged runtime, continuous LOD interpolation, ping-pong MP4 export, normal-aware, Lipschitz-constrained, interpolation-aware Lipschitz, evolutionary all-NLM, mixed-shape evolutionary all-NLM and rabbit-skeleton NLM Neural LOD Mimic, skeleton-overlay render/video checks and glass 8+8 rendering, v1.5 multi-codec/adaptive checks and expanded lab coverage), and the standalone trainer suite reports **54 passed** (9 legacy + 11 EHSC + 23 advanced optimization + 11 Neural LOD Mimic tests); full details, CLI flags,
  screenshots and measured performance are in [`docs/PHOTOSPHERE_MATERIAL_LAB.md`](docs/PHOTOSPHERE_MATERIAL_LAB.md)
  all included in the single unified [`docs/report/technical_report.pdf`](docs/report/technical_report.pdf).
  Measured multi-bounce performance on the reference GPU is tabulated in that document.

## Runtime evaluator

* Compute shader `lod_select.comp`: screen-space error
  `err * viewportHeight / (2 * distance * tan(fov/2))` (perspective) or
  `err * viewportHeight / orthoHeight` (orthographic), lowest satisfying LOD, min/max clamps,
  manual global LOD, distance fallback, hysteresis (separate refine/coarsen thresholds), per-node
  overrides along ancestor paths, temporal transitions.
* Compute shader `lod_activate.comp`: per-node residual activation weights (progressive activation
  for transitions, uniform per node).
* Compute shader `raymarch.comp`: sphere tracing with expression graph, octree traversal,
  weighted residual composition, recursive/self-optimizing/symbol/neural-evolutionary FLDD model traversal with smooth
  blending, evaluation term/precision budget, near-hit full evaluation/finer fallback, geometric
  tetrahedral normals, render-only Photosphere & Material Lab shading (procedural sky, PBR materials,
  bounded reflection/transmission, mixer; binding 14), picking buffer, runtime counters (including
  reflection/transmission/shadow rays, steps, fallbacks, blended/material-shaded pixels) and 48 debug
  visualization modes. Material/environment settings apply only to normal mode 1; debug modes
  preserve their diagnostic colours/backgrounds.
* `field_query.comp` / `GpuRuntime::evaluateQueries`: arbitrary SDF / inside-outside queries using
  the collision or physics evaluation configs.

## Debug visualization modes

1 normal shaded SDF · 2 analytical primitive base / LOD0 root (recursive/self-optimizing/symbol) ·
3 octree wireframe overlay · 4 octree depth · 5 LOD index · 6 per-region empirical error · 7
residual/correction magnitude · 8 primitive/coefficient count per region · 9 screen-space error · 10
symmetry / repetition · 11 reference vs compressed difference (embedded/supplied reference grid;
unavailable regions magenta) · 12 LOD transition highlight · 13 selected representation family
(recursive/self-optimizing) · 14 parent vs child contribution · 15 local spectral/wavelet
distribution · 16 conservative certified bounds · 17 uncertain-hit fallback · 18 candidate/Pareto
count · 19 shared/transform reuse · 20 hierarchy optimization decision · 21 estimated GPU evaluation
cost · 22 per-region memory usage · 23 symbol index per region · 24 symbol frequency distribution ·
25 dictionary entry visualization · 26 symbol reconstruction error · 27 original vs reconstructed
patch indicator · 28 residual magnitude · 29 quantization error · 30 symbol boundaries · 31 dictionary
reuse · 32 per-region encoded storage · 33 per-region evaluation cost · 34 certified vs empirical
error · 35 active refinement level · 36 adaptive codec per region · 37 adaptive candidate/Pareto
count · 38 adaptive per-region storage · 39 adaptive evaluation cost · 40 adaptive certified vs
empirical error · 41 adaptive decision/fallback/blend · 42 neural primitive/operator family ·
43 neural active expression complexity · 44 neural dictionary reuse · 45 neural refinement/error
heatmap · 46 neural candidate/Pareto count · 47 neural per-region storage · 48 neural evaluation
cost/bound status.

## Interactive LOD editor

`./build/sdfc view --asset rabbit.sdfc` opens a GLFW/Vulkan/ImGui editor with:

* Global LOD controls (auto / manual / distance, min/max LOD, target pixel error, hysteresis,
  transition duration, transitions toggle gated by validated safety, ortho camera, symmetry toggle).
* Evaluation LOD controls per operation (residual terms, reduced precision, max steps, step scale,
  epsilon, sampling effort, conservative near-hit fallback).
* Recursive algorithm controls: geometric error target, max depth/LODs, residual/spectral coefficient
  budgets, parent prediction strength, subdivision threshold, blend delta, 8/16/32-bit quantization,
  memory budget, basis enable toggles, and analytical-root candidate toggle.
* Self-optimizing controls: max hierarchy depth/nodes/candidates/primitives, polynomial order,
  spectral/wavelet budgets, fitting iterations, candidate evaluation budget, primitive fitting depth,
  memory/evaluation-cost/time/fit-time budgets, symmetry tolerance, Pareto preset, objective weights
  (error/storage/evaluation/memory/boundary), parent-prediction/boundary/sharing/global-optimization
  toggles, candidate-family enables, quantization and blend delta.
* Neural-evolutionary controls: NEVS model path, Pareto selection preset, error target, max depth/nodes/LODs/dictionary, blend delta, 16/32-bit parameter quantization, search time budget and trainer guidance/dictionary toggles; node inspector shows model kind, flags, instruction/primitive/dictionary counts, empirical/certified bounds, Lip/cost/storage, candidate/Pareto/decision metadata, expression opcodes and dictionary entries.
* Symbol-dictionary controls: maximum dictionary symbols, training patches, patch min/max depth,
  discovery iterations, shortlist size, coefficients per symbol, residual terms/layers, hierarchy
  max depth/nodes, quantization bits, memory/normal/evaluation-optimization/fit-time budgets, blend
  band delta, merge tolerance, entropy mode (raw/zlib), global optimization and classification
  toggles, block/cosine family toggles, residual/fallback toggles, Pareto preset and objective weights.
* Compression controls (preset, primitive count, LOD count, depth, target error, residual memory,
  time budget, geometry/normal thresholds, reference grid resolution, spectral quality, symmetry /
  repetition / discovery toggles, fit samples/iterations, validation samples, half residuals,
  embedded reference data, progressive stop-after-LOD, objective weights, root extent) and
  Compress & Load / Load Asset / Save Asset buttons.
* Per-region inspection: click the rendered surface to pick the octree leaf; inspect current LOD,
  available LODs, per-LOD empirical bounds and measured RMS, primitive overlap count, memory,
  residual/coefficient size, eval cost, gradient/curvature/detail stats, residual corner values, and
  for recursive assets the model type, parent, quantized coefficient count/values, quant step,
  local/path Lipschitz bounds, empirical and certified error bounds, classification flags, spectral
  mode mask, ancestor path selection, lock/unlock region LOD, compare LODs, and the primitive
  expression graph. For self-optimizing assets it shows representation family, parent, aux/flags,
  transform mask, candidate/Pareto counts, optimization decision, bound type/values, shared offset,
  field/model Lipschitz estimates, coefficient values, memory and evaluation cost. For `symbol`
  assets it shows the assigned symbol/dictionary entry (family, coefficient count, usage, step,
  entry error/Lipschitz, mask), transform/rotation/offset/amplitude, residual layers/terms/step,
  boundary/certified/empirical errors, decision/shortlist counts and coefficient values.
* Live runtime statistics: selected-LOD distribution, primitive/node/residual counts, memory and
  compression ratios, GPU buffer usage, ray-march hit rate, average iterations/steps, residual and
  octree accesses, GPU pass times, validation surface/normal/topology metrics, threshold status.
* **Real-time algorithm comparison** panel: list of all algorithms with core size, ratio,
  validated RMS/max/normal/IoU, live ray-march time and live average LOD; assign any algorithm to
  viewport A or B, swap them, choose Single A / Split A|B / Wipe A↔B (with wipe slider), or click
  "Compress all algorithms" / "Run all & compare side-by-side" to rebuild every representation from
  the current input and compare them live. Both runtimes render every frame in split/wipe mode with
  synchronized camera and runtime settings.
* Viewport camera drag-orbit, wheel zoom, render scale and continuous-render toggle.
* **Photosphere & Material Lab panels:** Environment / Photosphere (background modes, nebula, dust,
  stars, photosphere direction/radius/intensity/tint/limb/granulation/contrast, corona/prominence,
  exposure/tone mapping/background intensity/environment brightness, reset); Material Library
  (edit primary/secondary layer, 13 presets, all physical/procedural/transmission/emission/clearcoat/
  anisotropy/subsurface parameters, reset-to-preset); Material Mixer (primary/secondary, blend weight,
  Uniform/Height/Slope/Curvature/Noise, transition width, mask scale/contrast/threshold, height/slope
  thresholds, noise seed, reset); Lighting (key direction/colour/intensity, shadow strength/enable,
  ambient colour/environment contribution, reset); Rendering Quality (detail/reflection/transmission
  quality 0–2, refraction steps 0–8, reflection steps 0–32, maximum secondary-ray steps,
  material/detail/reflection/transmission toggles, live counters). All edits mark the viewport dirty and re-render immediately without recompression, and
  apply to both A/B comparison runtimes. `sdfc view` accepts initial lab flags too.

## Notes and limitations

* Conservative per-leaf error bounds for hybrid are sampled maxima over the leaf lattice multiplied
  by a 1.40 safety margin; recursive models instead store a valid Lipschitz+covering upper bound
  computed from local lattice error, reference-grid Lipschitz bound and accumulated model Lipschitz
  path (the expression-root candidate is explicitly empirical-only). Recursive certified bounds are
  valid but intentionally loose; they are validated against mesh samples, reported separately from
  empirical errors/RMS, and the threshold report explicitly says `conservative refinement target NOT
  met` when they exceed the target.
* Recursive, self-optimizing and symbol-dictionary construction are CPU-side over the downloaded
  GPU reference grid (reference BVH/SDF, spectral analysis, validation, LOD selection, primitive
  discovery and runtime remain GPU compute). Self-optimizing and symbol fitting take several seconds
  and their certified Lipschitz+covering bounds are valid but very loose (symbol near 0.256 vs
  empirical leaf max 0.004, so the refinement target is reported NOT met). Symbol construction is a
  mixed representation: on the bunny 1,391 dictionary nodes share 52 symbols, while 1,200 local/root
  block fallbacks and 1,154 quadratic fallbacks handle irregular/far-field cells; symbol ray marching
  is slower than hybrid/wavelet due to multi-family evaluation, conservative stepping and near-hit
  fallback. Dictionary merging is exact/near-duplicate within a configurable tolerance and dictionary
  learning is deterministic for a fixed input/configuration.
  Smooth multi-child blending near node midplanes and near-hit finest fallback make recursive
  ray-marching slower than hybrid/wavelet on the integrated test GPU; model evaluation and
  traversal counts/estimated bandwidth are reported in `sdfc compare`.
* Topology validation uses a sampled 48³ occupancy grid with GPU connected-component labelling
  (144 iterations); component counts on very thin features can depend on that sampling resolution.
* The interactive editor renders `rabbit.obj`-scale assets at interactive rates on the test GPU
  (RADV). Normal mode 1 now includes the procedural environment/material lab; sampling effort 1 is
  a primary-only reflection/shadow preview (no shadows/traced reflections), effort 2 (default)
  enables shadows, environment specular and traced reflections for smooth/metallic/transmissive
  materials, and effort 3 adds full reflection tracing for all materials. Opaque materials avoid
  transmission; glass/water use bounded multi-step refraction (0–8) and multi-bounce self-reflection
  (0–32) loops, continuing outside to opaque hits or additional transmissive interfaces while
  refraction steps remain, while TIR stays inside the medium within loop/step caps. Basic/neutral
  renders are strictly opaque with no sky show-through or distance fade. Transmission quality 2
  assumes a reasonably closed field; open/failed exits use the absorbed environment approximation,
  and secondary reflection/transmission hits evaluate raw mixed materials at detail quality 0
  without procedural noise or secondary shadows. See
  `docs/PHOTOSPHERE_MATERIAL_LAB.md` for measured performance and limitations.
* Symmetry folding is applied automatically for axis-aligned mirror planes through the domain
  centre when the reference field correlation error is below `symmetryThreshold`. Rotational and
  translation repetition are detected and reported; the compact folded storage path is implemented
  for bilateral reflection. Repeated primitive definitions/components are detected and shared
  definitions are deduplicated in the expression graph.
* Optional embedded reference data increases the on-disk `.sdfc` size (8 MB for a 128³ grid);
  the core compressed payload excludes it and is reported separately.
* Alternative grid/brick/wavelet field payload construction currently runs on CPU from the
  GPU-computed reference grid; BVH/reference-SDF generation, hybrid compression, validation, LOD
  selection and runtime rendering are GPU compute; recursive model fitting/recursion also runs CPU-side over the cached GPU reference grid. See `docs/ALGORITHMS.md` and the technical report
  for all measured trade-offs and limitations.
