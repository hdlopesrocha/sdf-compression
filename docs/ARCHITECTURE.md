# Architecture — LOD-Aware Hierarchical SDF Compression

## Goals

* Compressed asset is a **hierarchical executable geometry representation**, ray-marched on the GPU
  without reconstructing the source mesh.
* LOD is fundamental to the representation:
  * **Geometric LOD** controls how much residual geometry is evaluated, independently per octree
    region (leaf selection).
  * **Evaluation LOD** controls evaluation effort (residual terms, reduced precision, step/epsilon/
    max-step settings, sampling effort, conservative cull/fallback), configured independently for
    primary, secondary, reflection, refraction, shadow, collision and physics operations.
* LOD 0 is a genuine analytical expression graph; higher LODs are progressive residual corrections
  in an adaptive octree. Errors are always measured (RMS and conservative max are separate).

## GPU pipeline

```
OBJ preprocessing (normalization, winding check, boundary-loop hole closing, surface samples)
 -> GPU BVH: Morton codes -> GPU bitonic sort -> balanced AABB tree (compute)
 -> GPU reference SDF grid: closest-point distance + 3-ray majority parity sign
 -> GPU spectral analysis: sampled SDF -> 3D Stockham-style line FFT (shared-memory radix-2)
    -> power spectrum reductions; 3D Haar DWT detail energy per scale
 -> GPU symmetry/repetition detection: SDF correlation over candidate mirrors, rotations, periods
 -> GPU analytical primitive discovery:
       initial volumetric ellipsoid candidates -> greedy union/subtraction candidate generation
       from error clusters (ellipsoid/capsule/sphere/rounded-box/cylinder variants) ->
       batched GPU candidate evaluation with workgroup reductions -> random pattern-search
       optimization -> objective-weighted primitive acceptance -> pruning -> dictionary dedupe
 -> GPU adaptive octree:
       per-level analyze -> per-cell residual LS fit -> occurrence generation & GPU sort ->
       shared-vertex averaging -> local Lipschitz limiting + smoothing -> error finalize ->
       prefix-sum residual compaction -> split decision (+1 face-neighbour dilation) ->
       prefix-sum child allocation (no global atomics)
 -> leaf error bounds (all LODs) + bottom-up node aggregation
 -> GPU validation: volume SDF error, surface displacement, normal/gradient error,
    topology (48^3 occupancy, component labelling, thin-feature recall), transition blending test
 -> .sdfc serialization
 -> runtime: lod_select -> lod_activate -> raymarch / field queries
```

## Multi-algorithm compression frontier

`CompressionConfig::algorithm` selects one of twenty-five representations stored in the same `.sdfc`
container and evaluated by the same GPU runtime. Codec metadata, names, parsing, config
validation, builders, disk validation and runtime preparation live in one central
`CodecRegistry` (`Codec.hpp` / `CodecRegistry.cpp`); legacy algorithms are adapters in the
same registry. New codecs separate compact on-disk payloads (`AlgorithmData::diskWords`) from
deterministically reconstructed GPU runtime caches/direct layouts (`gpuWords`) and write
optional `CDEC` metadata and backward-compatible appended `META` fields (format v1.7) while preserving older reads:

* `hybrid` — analytical CSG expression graph + adaptive octree shared-vertex trilinear residuals
  with progressive LODs (the original pipeline described below).
* `recursive` — parent-predicted adaptive octree: each node stores a compact local correction model
  (constant/linear/quadratic/windowed spectral/root CSG expression) relative to the inherited parent
  field, quantized with 8/16/32-bit fixed point/FP32; conservative classification, certified
  Lipschitz+covering bounds separate from empirical errors, hard memory budget, and smooth octant
  blending with bounded shared-memory iterative GPU traversal. Payload: `FLDD` evaluator type 5
  (16-word header + 32-byte model descriptors + shared coefficient pool) plus existing
  `OCTREE`/`BOUNDS`/`EXPR` sections. Implemented in `src/compression/RecursiveBuilder.*` and
  `shaders/common/recursive_field.glsl`; recursion runs CPU-side over the cached GPU reference grid.
* `self_optimizing` — automatic mathematical function discovery and rate-distortion hierarchy
  optimization: modular candidate families (local analytical primitives, two-primitive composed CSG,
  constant/linear/quadratic, local cosine spectral, Haar/WHT trilinear wavelet cell, root expression),
  consistent multi-metric evaluation with hard validity constraints, Pareto frontier + configurable
  objective, bounded global hierarchy DP comparing optimized leaves vs simpler parents with children,
  canonical template sharing with local axis-flip transforms, symmetry/repetition metadata reuse,
  separated empirical vs certified Lipschitz+covering bounds, and conservative Lipschitz-aware ray
  stepping with finest near-hit fallback. Implemented in `src/compression/SelfOptimizingBuilder.*`
  and `shaders/common/self_opt_field.glsl`; payload is `FLDD` evaluator type 6 (16-word header,
  10-word type-tagged descriptors, deduplicated quantized coefficient pool) plus v1.3 metadata.
* `symbol` — JPEG-inspired learned SDF symbol dictionary: deterministic multi-scale normalized patch
  extraction and farthest-first $K$-means with adaptive splits train a shared codebook containing
  both reconstructed 4³ block symbols and sparse 3³ tensor-cosine transform-domain symbols. Regions
  reference shared symbols via compact descriptors with signed-axis-permutation transforms,
  gradient-aligned continuous quaternion rotation, analytic + local-search offset, quantized amplitude,
  optional sparse 4³ DCT-II progressive residual layers (64-bit mode mask, up to 64 coefficients/1–3
  layers), and mixed local 4³ block, quadratic, constant/root coarse-block (8³ tight-memory / 16³
  normal) fallbacks. A configurable weighted objective and five presets drive selection; bounded
  global optimization performs adaptive splitting, near-duplicate merging, unused-symbol pruning,
  frequency ordering and bounded leaf reassignment. Absolute regional models replace coarse regions
  at higher LOD with smooth product-octant spatial blending and forced fine-field temporal transition
  mixing; certified and empirical bounds are separate with conservative Lipschitz-aware stepping and
  finest/full-quality near-hit fallback. Implemented in `src/compression/SymbolBuilder.*` and
  `shaders/common/symbol_field.glsl`; payload is `FLDD` evaluator type 7 (16-word header, 12-word
  descriptors, 8-word dictionary entries, shared packed coefficient pool) plus v1.4 metadata. Disk
  payloads support raw and zlib entropy modes; zlib is inflated once into random-access runtime words.
* `predictive` — causal/adaptive block predictor codec (`FLDD` type 8): first-order, fitted
  linear, gradient and second-order predictors, signed adaptive quantization/bias, 8/10/12/16/24-bit
  residual streams, sparse/RLE and zlib disk modes, progressive layers and deterministic per-LOD
  FP16 runtime cache.
* `block_transform` — block-adaptive 3D DCT-II/Haar/lifting codec (`FLDD` type 9) with frequency
  quantization matrix, sparse index/coefficient streams, progressive layers and runtime cache.
* `gpu_texture` — hardware BC4_UNORM/BC4_SNORM 4×4 slice-block codec (`FLDD` type 10) with
  Vulkan format-capability query, affine mapping/fallback metadata and direct shader block decoding.
* `lifting_wavelet` — multilevel CDF 5/3, CDF 9/7 or Haar lifting wavelet codec (`FLDD` type 11)
  with symmetric/periodic boundaries, sparse quantized coefficients and per-LOD runtime cache.
* `tensor_train` — block TT-SVD low-rank codec (`FLDD` type 12) using deterministic Jacobi
  decomposition, adaptive ranks, quantized cores, progressive rank LODs and direct GPU contraction
  or cache runtime.
* `adaptive` — Adaptive Compression 2.0 per-region multi-codec hierarchy (`FLDD` type 13 v2,
  legacy v1 compatible) selecting analytical, hybrid, parent-predicted recursive/XDF-style
  constant/linear/quadratic, predictive, block transform, BC4 texture, lifting wavelet, shared
  symbol dictionary, local tensor-train or fallback models with measurable 14-field regional
  features, a bounded diverse portfolio, Vulkan-timestamp calibrated 12-feature GPU cost model
  (`src/compression/AdaptiveCalibration.*`, `src/runtime/Calibration.*`, `shaders/calibration.comp`),
  complete 10-objective local Pareto records, deterministic bounded-beam global hierarchical
  optimization over child frontiers and internal models, shared dictionary pruning/frequency-sorted
  lookup, homogeneous 256-word execution pages with layout metadata and hot/cold accounting,
  LOD-aware schedules and gradient/blending/topology/quantization safety bounds. Implemented in
  `AdaptiveBuilder.*`, `AdaptiveCalibration.*` and `shaders/common/adaptive_field.glsl`; runtime
  preparation stores grouped per-node compact payloads/lattices in the persistent GPU buffer.
* `neural_evolutionary` — neural-guided evolutionary hierarchical analytical SDF (`FLDD` type 14):
  a standalone Python trainer (NumPy MLP with optional Torch backend, exact triangle-BVH
  signed-distance datasets, coordinate/SDF+normal proposal field, NSGA-II multi-objective
  evolution of hierarchical postfix expression trees over the nine analytical primitives,
  CSG/smooth operators, primitive-template shape dictionary and local quadratic residuals,
  adaptive exact-probe + dense-surface-constrained octree refinement, Pareto/LOD exports) writes
  `.nevs`/JSON artifacts. The C++ builder validates and imports NEVS (or constructs a built-in
  hierarchical model from the GPU reference grid), packs 12-word node descriptors, 4-word
  instructions, 8-word dictionary entries and a 16/32-bit parameter pool into FLDD type 14, and
  reuses `OCTREE`/`BOUNDS`. The GPU evaluator (`shaders/common/neural_field.glsl`) has bounded
  non-recursive expression, dictionary and traversal loops with shared-memory stacks, smooth
  octant blending and LOD activation; the neural network is training-time only. Built-in
  hierarchy, trainer import, payload validation, metadata statistics, CLI (`train-neural`,
  `inspect-neural`, `--neural-model`, `--neural-pareto`, `--builtin-neural`), editor controls,
  node/dictionary inspector and debug modes 42–48 are included. The committed rabbit artifact is
  `models/rabbit_evolved/` and is auto-selected for the default rabbit benchmark.
* `neural_lod_mimic` — per-octree-LOD neural SDF mimic distillation (`FLDD` type 14): the
  standalone trainer (`tools/neural_sdf_trainer/lod_mimic.py`, CLI `train-lod-mimic`/`lod-mimic`)
  trains one compact coordinate MLP student per octree LOD against the original exact-triangle
  SDF using LOD-progressive near-surface weighting and balanced solid-volume MSE, uses
  per-LOD student disagreement to raise adaptive octree split priority, and distills local
  quadratic residuals into a standard NEVS v1 / FLDD type-14 analytical hierarchy with per-LOD
  NEVS/JSON variants (no runtime neural inference). The C++ codec is the distinct 18th registry
  algorithm (enum `NeuralLodMimic = 17`, aliases `neural_lod`, `lod_mimic`, `neural_mimic`, `nlm`),
  imports the trainer artifact via `--neural-model` or the offline `import-neural` command, and
  is auto-selected from `models/rabbit_lod_mimic/model.nevs` for the default rabbit benchmark.
  The committed rabbit artifact has 2,049 nodes, 4 primitives, 6 LODs and 345.1 KB core
  (23.74x vs grid); its validation was computed with the standalone CPU/dense-surface evaluator
  on the build host and GPU imagery/timings with the FLDD type-14 evaluator on RADV.
* `neural_lod_mimic_normal` — normal-aware per-octree-LOD neural SDF mimic (`FLDD` type 14): the
  trainer (`train-lod-mimic-normal` or `train-lod-mimic --normal-weight > 0`) gives every per-LOD
  student an auxiliary surface-normal head minimizing a normal-vector MSE alongside SDF MSE, then
  warm-starts the Neural LOD Mimic hierarchy and refits leaf local quadratic residuals with
  value-plus-gradient constraints against dense exact surface and near-surface probes. The 19th
  registry codec keeps the same 345.1 KB core, 2,049 nodes and 6 LODs while reducing normal error
  from 11.40° to 9.63° and surface RMS from 0.001700 to 0.001477; no neural inference runs at
  runtime. Its committed model is `models/rabbit_lod_mimic_normal/model.nevs`.
* `neural_lod_mimic_lipschitz` — Lipschitz-constrained normal-aware per-octree-LOD neural SDF
  mimic (`FLDD` type 14, 20th registry codec, enum 19): every four-output student adds an
  analytic 1-Lipschitz/eikonal input-gradient penalty and unit-normal-head penalty; the LOD-0
  root smooth-union is projected onto conservative 1-Lipschitz ellipsoid primitives (fold bit
  128); all 2,037 internal/leaf quadratic residuals are refit with value + normal-gradient +
  1-Lipschitz hinge constraints on 60,000 surface, 30,000 near-surface and 30,555 lattice/domain
  probes; linear octree blending (header flag bit 2) and residual damping are paired with an
  audited conservative descriptor Lipschitz bound so sphere tracing never overshoots. Trainer
  `train-lod-mimic-lipschitz` (alias `lod-mimic-lipschitz`) produces the committed
  `models/rabbit_lod_mimic_lipschitz/` artifact (345.1 KB core, 2,049 nodes, 6 LODs, 0.004779
  surface RMS, 0.017240 max, 12.70° normal, thresholds satisfied); no neural inference runs at
  runtime.
* `neural_lod_mimic_lipschitz_interp` — interpolation-aware extension of
  `neural_lod_mimic_lipschitz` (`FLDD` type 14, 21st registry codec, enum 20): optimizes the
  six-LOD cutoff schedule to 0/2/3/4/5/6 (dropping the near-redundant depth-1 level), uses
  smoothstep C1 octree blending at blend delta 0.15, jointly fine-tunes the same per-LOD
  SDF+normal+1-Lipschitz/eikonal students for 80 epochs with a coupled adjacent-LOD linear
  interpolation blend loss, and runs a four-pass internal/leaf refit adding endpoint-LOD and
  adjacent-LOD interpolation blend constraints (endpoint weight 1.0, interpolation weight 0.5,
  lattice weight 0.85) to the value+normal-gradient+1-Lipschitz hinge rows while keeping
  conservative ellipsoid root projection and an audited conservative descriptor lip covering
  endpoints and interpolated fields. Continuous validation interpolation mean surface RMS drops
  from 0.011917 (previous Lipschitz NLM) to 0.006525 and mean SDF RMS 0.021797→0.010589;
  dense-surface finest validation reaches 0.001547 surface RMS, 0.007482 max, 10.36° normal and
  IoU 0.9983 in the same 345.1 KB / 2,049-node / 6-LOD hierarchy with no runtime neural inference.
* `neural_evolutionary_lod_mimic` — evolved-octree + NLM-root + all-NLM-techniques codec (`FLDD`
  type 14, 22nd registry codec, enum 21): warm-starts the committed `neural_evolutionary` octree
  hierarchy (`models/rabbit_evolved/model.json`, 2,801 nodes, 6 LODs at cutoffs 0–5), distills an
  NLM multi-ellipsoid LOD-0 root (8 conservative 1-Lipschitz ellipsoids; root gradient max 0.9985,
  p99 0.9309), and applies normal-aware per-LOD students (300 epochs) with 1-Lipschitz/eikonal
  penalties, 120-epoch coupled adjacent-LOD interpolation fine-tuning, smoothstep C1 octree
  blending (delta 0.08), six-pass endpoint/interpolation Lipschitz-hinge residual refits
  (2,795–2,800 fitted nodes per pass; 16,793 fits, 7 rejects) and an audited descriptor lip of
  6.8820 covering endpoint and interpolated fields. Dense-surface finest validation: 0.001244
  surface RMS, 0.009887 max, 9.67° normal, IoU 1.0000, thresholds satisfied; continuous
  interpolation mean surface RMS 0.094379→0.009563 before→after refit and vs the pure evolved
  baseline 0.025506→0.009563 surface (−62.5%) / 0.029240→0.022883 SDF (−21.7%); trainer
  `train-neural-evolutionary-lod-mimic`, aliases `neural_evolutionary_nlm`/`evolved_lod_mimic`/
  `evolved_nlm`/`nevo_lod_mimic`/`nevo_nlm`/`nelm`; no runtime neural inference.
* `neural_evolutionary_mixed_lod_mimic` — evolved-octree + mixed-shape all-NLM-techniques codec
  (`FLDD` type 14, 23rd registry codec, enum 22): warm-starts the committed Neural Evolutionary
  octree hierarchy (`models/rabbit_evolved/model.json`, 2,801 nodes, 6 LODs at cutoffs 0–5) and
  fits a mixed-shape LOD-0 root using all nine basic SDF primitive types (3 ellipsoids, 2 spheres,
  3 rounded boxes, 2 boxes, 2 capsules, 1 cylinder, 2 cones, 1 torus, 1 smooth-subtracted plane;
  17 primitives with optimized non-uniform scales and quaternion rotations — 20,000 deterministic
  hill-climb iterations, k=0.0576, loss 2.827e-4). The root is projected conservatively (3 flagged
  1-Lipschitz ellipsoids + 14 exact 1-Lipschitz basic primitives; root gradient max 1.0000,
  violation fraction 0), then all NLM techniques are applied: 300-epoch normal-aware
  1-Lipschitz/eikonal students, 120-epoch coupled adjacent-LOD fine-tuning, smoothstep C1 blending
  (delta 0.08), six-pass endpoint/interpolation residual refits (2,796–2,799 fitted nodes per pass;
  16,790 fits, 10 rejects, 447.1 s) and an audited conservative descriptor lip of 4.1806 covering
  endpoint and interpolated fields. Dense-surface finest validation: 0.001441 surface RMS,
  0.008127 max, 12.94° normal, IoU 1.0000, thresholds satisfied; coarse LOD 0–2 improve over
  Nevo + NLM (0.010257/0.010499/0.007876 RMS) and continuous interpolation mean surface RMS
  0.091667→0.007069 before→after refit (vs evolved baseline 0.025506→0.007069 surface, −72.3% /
  0.029240→0.011358 SDF, −61.2%); trainer `train-neural-evolutionary-mixed-lod-mimic` (aliases
  `neural-evolutionary-mixed-lod-mimic`/`train-evolved-mixed-nlm`/`evolved-mixed-nlm`/
  `train-nevo-mixed-nlm`/`nevo-mixed-nlm`); codec aliases `neural_evolutionary_mixed_nlm`/
  `evolved_mixed_lod_mimic`/`evolved_mixed_nlm`/`nevo_mixed_lod_mimic`/`nevo_mixed_nlm`/
  `mixed_shape_nlm`/`mixed_nlm`/`nevo_mixed_shapes`; no runtime neural inference.
* `neural_evolutionary_skeleton_lod_mimic` — evolved-octree + rabbit-skeleton-anchored
  all-NLM-techniques codec (`FLDD` type 14, 24th registry codec, enum 23): warm-starts the
  committed Neural Evolutionary octree hierarchy (`models/rabbit_evolved/model.json`, 2,801 nodes,
  6 LODs at cutoffs 0–5), constructs the detailed articulated rabbit skeleton (69 joints, 68 bones:
  19-vertebra vertebral column with 3 sacral/5 lumbar/7 thoracic/4 cervical segments, five rib pairs,
  skull/jaw/snout, two 3-joint ears, forelimbs with shoulder/elbow/wrist rotations, hindlimbs with
  hip/knee/hock rotations and a tail), places 25 shapes around the skeleton bones using all nine
  basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus,
  smooth-subtracted ground plane) with non-uniform scales and quaternion rotations, and refines the
  LOD-0 root with bounded bone-anchor offsets (≤ 0.12) plus a soft anchor prior. The root is
  projected conservatively (4 flagged 1-Lipschitz ellipsoids + 21 exact 1-Lipschitz basic
  primitives) and then all NLM techniques run (300-epoch normal-aware Lipschitz/eikonal students,
  120-epoch coupled adjacent-LOD fine-tuning, smoothstep C1 blending at delta 0.08, six-pass
  endpoint/interpolation residual refits over 90,000 surface + 45,000 near + 42,000 lattice/domain
  probes and an audited descriptor lip). The trainer writes `skeleton.json` + `skeleton.overlay`;
  `sdfc render/animate --skeleton-overlay PATH` draws the color-coded skeleton over frames (the
  animation script embeds it in the skeleton codec's Basic and Glass videos). Trainer
  `train-neural-evolutionary-skeleton-lod-mimic` (aliases `neural-evolutionary-skeleton-lod-mimic`,
  `train-evolved-skeleton-nlm`, `evolved-skeleton-nlm`, `train-nevo-skeleton-nlm`,
  `nevo-skeleton-nlm`, `train-neural-evolutionary-skeleton-nlm`,
  `neural-evolutionary-skeleton-nlm`); codec aliases `neural_evolutionary_skeleton_nlm`,
  `evolved_skeleton_lod_mimic`, `evolved_skeleton_nlm`, `nevo_skeleton_lod_mimic`,
  `nevo_skeleton_nlm`, `skeleton_shape_nlm`, `rabbit_skeleton_nlm`, `skeleton_nlm`, `nesm`; no
  runtime neural inference.
* `xdf` — production Execution-Aware Predictive Cell Hierarchy (`FLDD` evaluator type 15, format
  v1.7): parent-predicted sparse quantized quadratic residual hierarchy stored directly in a
  Morton-ordered paged layout with 24-byte fixed cell records, level presence bitsets/prefix
  ranks, sparse page directories, page-shared 8/16/32-bit quantization scales, packed coefficient
  pool and cold `OCTREE`/`BOUNDS` selection metadata. `XdfBuilder.*` constructs it over the shared
  reference grid with a $5^3$ training lattice, independent $4^3$ validation, greedy sparse masks,
  adaptive subdivision/budget stops, expanded-cell certified error/Lipschitz bounds and interval
  sign classification. `shaders/common/xdf_field.glsl` provides a bounded state-carrying iterative
  traversal, smoothstep sibling blending with blend-gradient terms, bounded $C^1$ local extension,
  analytic gradients reused for normals, conservative safe stepping and instrumentation;
  `raymarch_xdf.comp` and `field_query_xdf.comp` are lazily compiled only for type-15 assets.
* `analytical` — expression graph only, single LOD.
* `none` — uncompressed dense FP32 128³ grid, serving as the no-compression baseline.
* `uniform16` — dense FP16 grid.
* `deflate16` — dense FP16 grid with zlib/DEFLATE storage, inflated at load time.
* `narrowband` — sparse 8³-cell bricks around the ±band surface with FP16 corner values, brick
  sign bits, and a 32³ FP16 far-field distance proxy sampled conservatively (0.95 scale) for absent
  bricks; fixes constant-band far-field error and reduces ray-march steps.
* `wavelet` — sparse 3D Haar/Walsh–Hadamard transform with 26-neighbour detail-cell dilation,
  per-level presence bitsets, popcount prefix ranks, per-level int8 quantized detail coefficients,
  two guard words, and progressive LOD cutoffs; dilation removes most cell-boundary artifacts.

Algorithm payloads are packed into a single GPU word buffer (`FLDD` chunk) with a 16-word header;
the raymarch, field-query and validation shaders branch on the evaluator type (`common/alg_field.glsl`
for grid/brick/wavelet fields; `common/block_field.glsl` for types 8–12 including BC4 and direct
tensor-train contraction; `common/recursive_field.glsl` for type 5 recursive models;
`common/self_opt_field.glsl` for type 6; `common/symbol_field.glsl` for type 7 symbol dictionaries;
`common/adaptive_field.glsl` for type 13 mixed-codec traversal; `common/neural_field.glsl` for type 14 neural-evolutionary and neural-LOD-mimic analytical trees; `common/xdf_field.glsl` for type 15 XDF paged traversal).
Validation, LOD selection, picking, debug modes, serialization CRC/versioning, and reports work
uniformly across algorithms. `sdfc compare` compresses every algorithm with shared reference data,
writes per-algorithm assets/JSON/renders/difference maps and a Markdown benchmark; the interactive
editor loads the generated assets and renders any two side by side in real time (single/split/wipe).
Alternative grid/brick/wavelet transforms are currently constructed CPU-side from the downloaded GPU
reference grid (documented limitation; reference SDF, validation, LOD and rendering are GPU compute).
See `docs/ALGORITHMS.md` and `docs/report/technical_report.pdf`.

## Standalone neural-evolutionary trainer (`tools/neural_sdf_trainer/`)

The trainer is independent of Vulkan and the C++ runtime. `mesh.py` loads/normalizes/caps OBJ
meshes, computes SHA-256 mesh identity, area-weighted vertex normals and dihedral-angle
triangle curvature, estimates wall/gap thickness with bounded exact ray-BVH intersections, and
generates deterministic multi-strategy datasets (uniform, surface, near-band, genuine-curvature,
thin-feature and interior/cavity strata; cached `.npz` with mesh hash/sampling-version metadata).
`neural.py` implements the pure-NumPy Adam MLP (16 geometric/Fourier features, two tanh hidden
layers, outputs SDF + auxiliary normal head), optional Torch training, analytic input-gradient
surface projection and a synthetic-patch primitive-family classifier trained on rotated,
translated, anisotropic-scaled and noisy examples. `model.py` defines primitive/dictionary-
reference/polynomial/operator expression trees, vectorized and spatial-hierarchy evaluation,
FLDD compiler/validator, NEVS writer and JSON import/export (unchanged binary format).
`evolution.py` retains the public configuration/operators/refinement/export API and delegates
training to `advanced/driver.py`; `model_stats()` now measures exact compiled FLDD/NEVS bytes and
`_prepare_individual()` evaluates quantized candidates with normal, gradient/Lipschitz, optional
LOD and topology diagnostics plus solid-volume RMS and interior/exterior sign-mismatch metrics.
Neural losses co-fit solid and surface volumes (balanced SDF, near-surface, sign-margin, normal,
eikonal) and refinement uses weighted sign-guarded local fits with capped dense surface mass.
Multi-generation evolution evaluates offspring before survivor selection, preserves error/accuracy/
parsimony/size champion elites, records monotonic best-so-far history and learns mutation outcomes
from evaluated offspring. The modular `advanced/` package provides:
`optimizers.py` (tree parameter codec plus CMA-ES, DE/rand/1/bin, DE/best/1/bin, Adam, L-BFGS
and hybrid continuous optimization), `nsga3.py`, `moead.py`, `pareto.py` (persistent bounded
historical archive, exact 2-D/approximate high-dimensional hypervolume, coverage),
`map_elites.py`, `novelty.py`, `islands.py`, `mutation.py` (UCB1/Thompson/contextual LinUCB
mutation bandits and normalized rewards), `neural_architectures.py` (SIREN, multi-resolution
hash-MLP, ensemble uncertainty and explicit SDF/normal/eikonal loss components),
`active_learning.py`, `evaluation.py` (quantization-aware exact-size evaluation, multi-fidelity
promotion/early rejection/cache with solid sign/volume guards), `lod.py`, `topology.py`,
`simplification.py`, `checkpoint.py`
(versioned atomic checkpoints with RNG/optimizer/archive/bandit/dataset state and compatibility
checks), `synthetic.py`, `benchmark.py`, and `driver.py`. `visualize.py` serves the existing
stdlib-only dashboard with extended controls and panels for optimizer progress, mutation
bandit statistics, archives/coverage, multi-fidelity statistics and geometry/topology/LOD
diagnostics. `lod_mimic.py` implements the per-octree-LOD neural SDF mimic student ensemble (including coupled adjacent-LOD interpolation fine-tuning and multi-pass endpoint/interpolation residual refits), neural-guided
distillation and warm-start export. `tests/test_trainer.py`, `tests/test_ehsc.py`,
`tests/test_advanced.py` and `tests/test_lod_mimic.py` cover legacy, EHSC, advanced and
Neural LOD Mimic, interpolation-aware, evolutionary + all-NLM, mixed-shape and rabbit-skeleton root components end to end (54 tests), including the normal-aware student head, conservative mixed-shape root projection and
normal-constrained leaf refit mode. `scripts/measure_glass_experiment.py` renders and profiles all
algorithm variants with glass material and 8 reflection/8 refraction steps; the showcase exposes a
Basic material / Glass 8+8 toggle. Very slow still frames (notably the skeleton codec's 640×480
glass 8+8 frame, ~13.9 s full frame) can exceed the RADV ~10 s per-submission watchdog; `sdfc
render --tile-bands N` splits a perspective still into exact horizontal off-axis-frustum bands
(C++-computed band camera basis, no shader change) and composites them before PNG/overlay output,
with both glass measurement scripts retrying via two bands and recording the measurement note. See `docs/ADVANCED_OPTIMIZATION.md` and
the unified `docs/report/technical_report.pdf`.

## Analytical representation (`Expression`)

* Shared primitive dictionary: sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus,
  plane. Each cell stores compact type + shape params (40 B); instances store world→local affine
  inverse, conservative distance scale, local fold flags/params (reflection, repetition grid,
  radial fold) (76 B).
* Postfix instruction stream: `PRIM`, `UNION`, `INTERSECT`, `SUBTRACT`, `SMOOTH_UNION`,
  `SMOOTH_SUBTRACT`, `SMOOTH_INTERSECT`.
* Expression optimizer deduplicates primitive definitions and instances, prunes primitives with
  low benefit relative to objective weights, and compares cost estimates.

## Adaptive octree & residual field

Node record (CPU/serialized compact form derives bounds from lattice coordinates):

* bounds center/half, parent, first child (children allocated contiguously in octant order),
  depth, flags (`leaf`, `hasResidual`, `nearSurface`, `mirrorSkip`), residual index, max available
  LOD, primitive overlap count, explanation class.
* gradient/curvature statistics, local detail score (wavelet/curvature guidance), surface
  proximity, fit error before/after, memory, eval cost.
* per-node per-LOD conservative error bound and measured RMS (flat arrays `nodes × maxLods`).

### Progressive shared-vertex trilinear residuals

For each octree depth `d >= 1`, active depth-`d` cells define a continuous piecewise-trilinear
correction field `C_d(p)` with 8 corner values per cell. Corner values at shared lattice vertices
are averaged across all incident active cells, so adjacent cells agree exactly (C0 continuity) and
trilinear gradients are well behaved.

* Faces of active cells adjacent to a coarser leaf (or outside the root) are **exposed**; their
  four corner values are constrained to zero during the per-cell least-squares fit, so `C_d` matches
  the coarser field on the interface.
* Refinement is dilated by one face-neighbour so cells next to high-error cells share vertex values
  rather than ending up with zero-constrained interfaces near the surface.
* Per-cell fit: 4³ lattice samples, trilinear basis, ridge + cube-edge smoothness regularization,
  edge-difference clamp to bound local gradients, solve 8×8 normal equations.
* Shared-vertex averaging then 2 rounds of per-cell Lipschitz limiting + vertex re-averaging and one
  light smoothing pass; exposed zero constraints remain enforced.
* Sparse storage: cells whose correction is negligible are omitted; coefficients can be stored as
  FP16 only when GPU re-validation shows error is preserved (else FP32 is kept and reported).
* Distance-field protection: local gradient limiting against parent-field gradients and smoothing
  keep sampled `|∇D|` near 1; validation reports gradient magnitude deviation.

Field: `D_k(p) = base(p) + Σ_{path nodes depth <= lodDepth[k]} C_d(p)`.

### LOD hierarchy

* Configurable LOD count (1..8). LOD 0 = base expression only (no octree residual).
* `lodDepth[k]` are strictly increasing depth thresholds; default spacing uses
  `sqrt(l/(L-1)) * maxDepth` rounded/clamped, ensuring early levels land where measured gains begin
  and the final level always reaches `maxDepth`. Depth levels deeper than the finest threshold are
  still available if configured.
* Per-leaf error bounds are measured on a 4³ lattice over each leaf region for every LOD truncated
  field, multiplied by a 1.40 safety margin (stored separately from measured RMS). Internal nodes
  aggregate as max of children; max-available-LOD propagates bottom-up.

### Symmetry folding & repetition

* GPU correlation detection compares reference SDF samples in the surface band under candidate
  mirror planes (3 axes × offsets), rotation counts (2,3,4,6,8 around Y), and translation periods.
* When reflection error is below the configured threshold and the plane is axis-aligned through the
  root centre, compression folds the domain: the octree only refines the positive half, negative
  depth-1 nodes are mirror-skipped, and the runtime evaluator mirrors points before evaluation.
  This halves residual records/nodes on symmetric meshes (measured in tests/benchmark).
* Rotational and translation repetition are detected and stored in metadata; repeated primitive
  definitions/components are detected and shared/deduplicated.

### Spectral guidance

* 3D FFT (line-per-workgroup radix-2 with shared memory, three axis passes) gives dominant
  frequency, low/high band ratios, spectral centroid and anisotropy.
* 3D Haar wavelet decomposition gives detail energy per scale.
* Guidance enters compression: a wavelet/curvature local detail score is stored per octree node and
  a spectral guidance weight tightens the refinement threshold where detail is high (mark-split),
  affecting adaptive subdivision decisions; spectral metadata is serialized and displayed.

## Recursive parent-predicted model tree (`RecursiveBuilder` + `recursive_field.glsl`)

* **Construction:** CPU recursion over the downloaded GPU reference SDF grid
  (`GpuReference::sampleGridCPU`); optional GPU-discovered CSG expression root candidate; GPU
  spectral statistics modulate the local spectral budget. Nodes fit regularized least-squares
  constant/linear/quadratic/windowed-cosine models on a 5³ local lattice; coefficients are quantized
  (8/16/32-bit step) and all errors are recomputed from decoded values. A region is a leaf if a
  candidate meets the geometric error target (cheapest qualifying model) or is conservatively
  classified outside/inside using the lattice covering radius and reference Lipschitz bound;
  otherwise it subdivides until max depth or the hard memory budget (overloads flagged
  `budgetLimited`). Child models fit only `reference - parentTotal`; every active node's model is
  stored so descendants refine an increasingly accurate parent.
* **Error bounds:** `empError`/`rmsError` (lattice samples) drive selection and per-LOD effective
  bounds (`BOUNDS`); `certifiedBound = emp + (L_ref + pathLip) * r_cov + eps` is stored in
  descriptor word 6 with a certified flag (expression-root candidate is empirical-only). Path
  Lipschitz sums are conservative, so certified bounds are valid but loose and reported separately.
* **Flattened layout:** existing `OCTREE` `GpuNode` array stores hierarchy/centers; `FLDD` type 5
  stores a 16-word header, 8-word model descriptors per node (type/flags, coefficient offset/count,
  step, local Lipschitz, spectral mode mask, certified and empirical bounds) and a shared pool of
  packed quantized coefficients. `residualIndex=-1`; `explanation=10..14` encodes recursive model
  type; `gradientMagMean/Max` store local/path Lipschitz values. No per-region dense volumes exist.
* **Runtime:** `evalRecursiveField` traverses the tree iteratively with a per-workgroup shared-memory
  stack (bounded depth/capacity/visited count) and a fast single-path descent away from midplanes.
  Points within blend band `delta` of node midplanes evaluate up to 8 octant children with smoothstep
  product weights (partition of unity). Inactive/lower-LOD children inherit the parent total; the
  existing activation buffer (`lod_activate` with a recursive-algorithm flag in `RuntimeParams`) and
  validation depth-cutoff mode both control LOD/temporal transitions. `recursiveTerms` 0/1/2 truncates
  model degree (constant/linear/full spectral), `reducedPrecision` half-quantizes decoded coefficients.
  Near candidate hits, reduced evaluation quality or near-final internal models trigger full-quality
  finest-hierarchy fallback (controlled by `conservativeFallback`); ray steps use a conservative
  0.85 scale. Debug modes 13–16 inspect recursive model type, parent-vs-child contribution, local
  spectral distribution and certified bounds; mode 17 highlights fallback hits. The editor exposes
  recursive construction controls and per-region decoded model/coefficient/bound/Lipschitz inspection.

## Self-optimizing algorithm architecture (`SelfOptimizingBuilder` + `self_opt_field.glsl`)

* **Discovery pipeline:** CPU sampling over the cached GPU reference SDF (`sampleGridCPU`) fits the
  modular `CandidateFamily` implementations relative to ancestor models: `ConstantFamily`,
  `LinearFamily`, `QuadraticFamily`, `SpectralFamily` (energy-ranked cosine modes, global GPU FFT
  statistics modulate the budget, truncated-spectrum prediction recorded), `WaveletFamily`
  (Haar/WHT-equivalent multilinear modes with sparse selection), `PrimitiveFamily` (bounded coordinate
  fitting for all nine primitive types with local translation/scale), `ComposedFamily` (two-primitive
  sum/union/smooth-union compositions) and `ExpressionFamily` (existing GPU-discovered CSG graph at
  root). A new family only implements the `CandidateFamily` interface; evaluation, quantization,
  Pareto selection, packing and GPU dispatch are shared.
* **Candidate evaluation and selection:** candidates are quantized first, then evaluated on the same
  5³ active-sampling lattice and gradient probes for volume/near-surface/zero error, normal and
  gradient deviation, boundary error, exact serialized bytes (octree node + bounds + descriptor +
  coefficients), and estimated evaluation cost. Hard constraints include finite parameters, max
  error, gradient/Lipschitz stability, sign safety away from the zero crossing and boundary limits.
  Non-dominated candidates in (error, bytes, evaluation cost, boundary error) form a Pareto frontier;
  the weighted objective (error/storage/evaluation/memory/boundary weights with balanced/accuracy/
  size/speed/memory presets) picks the selected model.
* **Global hierarchy and budgets:** a bounded depth-first DP compares optimized leaf options against a
  simpler parent plus optimized children, chooses internal models by objective, and stops on maximum
  depth/nodes/memory/evaluation-cost/fit-time/total-time budgets with explicit decision codes and
  `bounded_dp` / `bounded_heuristic` status. Parent prediction can be disabled for absolute leaf
  fitting. A post-pass canonicalizes polynomial/spectral/wavelet coefficients under local axis
  flips and deduplicates identical templates in the coefficient pool (shared flag, transform mask,
  bytes saved); unique templates keep their own coefficients. Symmetry/repetition metadata from the
  existing GPU detector uses the configured tolerance; repeated/mirrored templates share through
  canonicalization without altering world-space gradients.
* **Bounds and ray safety:** empirical max/RMS, per-family model Lipschitz bounds, path Lipschitz
  bounds and Lipschitz+covering certified upper bounds are stored; classification uses the covering
  margin so zero-crossing regions are never classified inside/outside. The descriptor packs an FP16
  local field-Lipschitz estimate for stepping; ray marching uses a conservative error-margin step
  with the certified bound when usable and an empirical margin with fallback flag otherwise, plus
  full-quality/finer hierarchy fallback at uncertain hits. `FLDD` type 6 validation rejects invalid
  ids, ranges, counts, steps, bounds, parent/child cycles and expression inconsistencies.
* **Editor/debug:** algorithm selector includes `self_optimizing`; controls cover candidate-family
  toggles, budgets, weights, Pareto preset, sharing, global optimization, quantization, blending,
  symmetry tolerance and LOD; per-region inspection shows family, parent, transform/shared state,
  candidate/Pareto counts, decision, coefficients, bound type/values, Lipschitz, memory and eval cost.
  Debug modes 13–22 visualize representation family, parent/child contribution, spectral/wavelet
  frequency, certified vs empirical bounds, fallback, candidate/Pareto count, sharing/transforms,
  optimization decisions, estimated evaluation cost and per-region memory.

## Symbol dictionary architecture (`SymbolBuilder` + `symbol_field.glsl`)

* **Patch extraction and dictionary learning:** reference SDF patches are sampled at octree scales
  (default depths 2–5) as normalized 4×4×4 values, filtered to near-surface cells, clipped to a
  bounded normalized range and centered at the local zero plane using mean/gradient translation.
  Patches are capped deterministically and clustered with farthest-first initialization, surface-aware
  distance weights, plain-mean centroid updates, deterministic load-balanced tie-breaking and adaptive
  cluster splitting (recording split count). Each cluster yields both a quantized 4³ block entry
  (Approach A) and an energy-selected sparse 3×3×3 cosine entry (Approach B); quantized templates are
  deduplicated/merged (exact, plus configurable near-duplicate tolerance during global optimization).
  Spectral analysis modulates cosine coefficient budget; symmetry/repetition detection tolerance is
  wired into metadata; no bunny-specific patterns are hardcoded.
* **Region matching and objective:** each node samples a 4³ lattice, interior 3³ evaluation points and
  7 gradient probes. Rotation-invariant descriptors prefilter dictionary entries; all 48 signed
  axis-permutation transforms are tested with gradient-aligned quaternion rotation, analytic
  zero-plane translation offset and local offset refinement, quantized amplitudes, and amplitude-
  compensated weighted least squares. Candidates include symbol-only, symbol+progressive sparse 4³
  DCT residual layers (best base symbol, up to 3 layers truncated by importance-selected mask modes),
  local 4³ block fallback, quadratic polynomial fallback, and root coarse block fallback (8³ or16³
  depending on memory budget; chosen by lowest error at root to stabilize LOD0/transitions). Each
  candidate is evaluated for world max/RMS error, boundary error, normal/gradient probe deviation,
  exact serialized bytes (including amortized dictionary entry cost) and estimated GPU evaluation cost;
  the objective weights geometric error, storage, evaluation cost and boundary penalty with presets.
  Hard budgets cover memory, node count, evaluation cost, fit time and optimization time; failure to
  expand marks budget/depth-limited leaves and deterministic `bounded_heuristic` status.
* **Global dictionary optimization:** after construction, usage counts drive near-duplicate merging
  (remapping node symbol references), unused-symbol pruning, frequency-descending ordering, and a
  bounded reassignment pass that resamples leaf regions and compares alternative dictionary/fallback
  models including amortized dictionary cost. Status (`bounded_greedy`, `bounded_heuristic`,
  `budget_limited`, `disabled`) and split/prune/merge/reassign counters are stored in metadata.
* **Bounds and ray safety:** every family derives a derivative/Lipschitz bound (finite differences for
  blocks; frequency-weighted mask sums for cosine symbols; DCT derivative bounds for sparse residuals;
  analytic quadratic bounds; root/local block slopes) plus empirical error and a Lipschitz+covering
  certified bound; classification uses the covering margin so zero-crossing cells are never classified.
  The descriptor packs an FP16 field-Lipschitz estimate; ray marching uses certified bounds when
  usable, otherwise empirical margins with explicit fallback flags and finest/full-quality near-hit
  fallback. `FLDD` type 7 validation checks header layout, dictionary families/counts/masks, descriptor
  kinds/flags/transforms/quaternion normalization, coefficient ranges, residual masks, bounds, node
  count/parents and expression consistency.
* **Hierarchy/LOD:** each node stores an absolute normalized local model (not an additive child
  residual): higher LODs replace coarse regional models with deeper active models. Spatial product-
  octant smoothstep blending near midplanes provides cross-depth continuity, and temporal transitions
  linearly mix the coarse node field with the forced fine-field subtree at the first fractional
  activation boundary. LOD depth cutoffs are filled from the finer depths backward (e.g. 0,3,4,5,6 for
  maxDepth 6 / 5 LODs) so quality improves monotonically across LODs; evaluation `terms` 0/1/2
  truncates residual layers/poly fallback independently of geometric LOD.
* **Editor/debug:** algorithm selector/comparison includes `symbol`; controls cover dictionary size,
  patches/depths, iterations, shortlist, coefficients, residual terms/layers, quantization, budgets,
  merge tolerance, entropy mode (raw/zlib), objective preset/weights, family/fallback/global toggles
  and LOD; per-region inspection shows model kind, dictionary entry metadata/usage/mask, transform/
  quaternion/offset/amplitude, residual layers/step, bounds/errors, decision/shortlist counts and
  coefficients. Debug modes 23–35 visualize symbol index, frequency, dictionary entry, reconstruction
  error, original-vs-reconstructed patch, residual magnitude, quantization error, boundaries, reuse,
  encoded storage, evaluation cost, certified-vs-empirical error and active refinement level.

## Runtime

### GPU LOD selection (`lod_select.comp` + `lod_activate.comp`)

Per leaf, each frame:

* override search along ancestors (manual per-region lock);
* selection mode: auto SSE, manual global LOD, or distance fallback;
* auto: `SSE = errorBound[k] * H / (2 * dist * tan(fov/2))` perspective, or
  `errorBound[k] * H / orthoHeight` orthographic; pick the lowest LOD satisfying target pixel error,
  clamped by min/max LOD and node/available LOD caps;
* hysteresis: refine only when the previous LOD's SSE exceeds `target*(1+h)`, coarsen only when a
  lower LOD satisfies `target*(1-h)`;
* temporal transitions: `selectedLod`, `prevLod`, `transition` progression over `transitionDuration`;
  activation pass computes per-node blend weight (uniform over each node's cell) for continuous
  progressive residual activation;
* safe fallback: transitions are only enabled when the asset's transition blend validation passed;
  otherwise the UI disables transitions and the runtime switches discretely.
* continuous LOD interpolation mode (mode `3`): the host maps time `t` in seconds to adjacent LOD
  indices `A = floor(t)`, `B = min(A+1, N-1)` and `alpha = t - A` (one second per transition) and
  packs `A/B` into the reserved `lodInfo.w` lane and `alpha` into unused `refInfo.y` (keeping
  `RuntimeParams` at 656 bytes). `lod_select.comp` writes `prevLod=A`, `selectedLod=B`, and
  `transition=alpha`; the existing evaluation paths then produce an exact linear blend of the two
  adjacent SDF fields: additive/hybrid residual nodes in `(cutoffA, cutoffB]` receive activation
  weight `alpha`, absolute-model evaluators (symbol/adaptive/neural) use their fractional
  parent/fine activation blend, and progressive grid/wavelet/block/TT evaluators `mix` the two LOD
  field values by `alpha` (including in `field_query.comp`). Ray marching, normals, shadows and
  reflections therefore see the interpolated field, not an image cross-fade. Single-LOD assets hold
  LOD 0. The editor adds a linear-interpolation timeline with Play/Pause/Reset/Ln and LOD-time
  scrub controls; `sdfc render --lod-time T` renders one interpolated frame and
  `sdfc animate --out file.mp4 [--pingpong]` pipes RAW RGBA frames to ffmpeg
  (H.264/yuv420p/faststart). With `--pingpong` on a multi-LOD asset it renders the forward frames
  once (including both endpoints) and pipes forward + reversed frames (2F frames) for a seamless
  L0→Ln→L0 loop in which geometry, shading and glass reflections/refractions reverse in sync.
  `scripts/render_lod_animations.py` exports all twenty-four codecs in both **Basic material** (neutral,
  effort 1) and **Glass 8+8** (material glass, 8 reflection + 8 refraction steps, effort 2) =
  50 MP4 clips, writes `assets/algorithms/lod_animation_metrics.json` (per-material entries), and
  generates Basic and Glass storyboard figures. The web viewer defaults to the LOD animation tab:
  the looping video is the default view for each material, and clickable LOD ticks pause at each
  LOD frame with a Play loop button to resume.

### Runtime evaluator optimizations

The ray marcher uses a tetrahedral four-tap gradient normal estimator (instead of six central-difference
samples). Reflected rays evaluate the normal at the corrected reflected hit point
(`rayOrigin + rdir * rr.t`). Chain CSG expressions (validated at load time) are evaluated with a two-register chain
evaluator instead of a dynamically indexed stack; ellipsoid primitive definitions precompute inverse
radii in unused parameter lanes; the FP32 residual path avoids copying the corner array. The sparse
wavelet evaluator uses a shared-child fast path (adding coarse-level contributions once when all eight
trilinear corners share the wavelet child cell), a 3-word vectorized int8 coefficient decoder, and two
payload guard words. Benchmark timings use 5-frame batched GPU timestamp averages with best-of-three
selection to reduce shared-machine load sensitivity. See `docs/ALGORITHMS.md` and the technical report
for measured A/B speed-ups.

### Evaluator / ray marcher (`raymarch.comp`, `field_query.comp`)

* Fetches activation-weighted residuals along the octree path (or base only for LOD 0); folds world
  point for symmetry domains.
* Evaluation config fields per operation: residual terms (0 const / 1 linear / 2 quadratic-free
  trilinear), reduced precision (half-quantized corner values), max steps, step scale, epsilon,
  sampling effort, max primitive evaluation budget.
* Conservative fallback: when a reduced-term/precision evaluation is near the surface, hit
  classification re-evaluates with full terms and FP32; ray steps are scaled conservatively during
  validated transitions.
* Primary rays use operation config 0; the lab uses shadow config 4 and bounded reflection/
  refraction configs 2/3 with a `maxSecondarySteps` cap. Sampling effort 1 is primary-only preview;
  effort 2 enables shadows/env-reflection/traced reflections for smooth/metallic/transmissive
  materials; effort 3 traces reflections for all materials. Transmission/refraction follows its
  quality and step settings independently of the reflection effort gate. Reflection and refraction
  are iterative bounded loops: 0–32 reflection bounces via `--reflection-steps` and 0–8 refraction
  interfaces via `--refraction-steps`; TIR stays inside the medium within the fixed loop and
  `maxSecondarySteps` (default 96) field-step cap. Neutral/basic is strictly opaque (transmission 0,
  no artificial background blend); glass uses transmission 1.0 with smooth normal estimation and
  normal-biased secondary-ray origins.
  Collision/physics queries use `field_query.comp` through the same parameter buffer and never bind
  render settings.
* Outputs: packed RGBA8 image SSBO, 32-bit picking buffer (node id + selected LOD), 64-byte runtime
  counters (hits, steps, converged, residual accesses, octree steps, fallback hits, reflection rays/
  steps, transmission rays/steps/fallbacks/bounces, material-shaded, shadow rays/steps, blended pixels);
  GPU timestamps for select/activate/march.

## Photosphere & Material Lab (render-only, binding 14)

Rendering is kept strictly separate from compressed geometry. Normal mode 1 uses a render-only
`RenderSettingsGpu` structure (528 bytes) stored in one persistent host-visible storage buffer at
descriptor binding 14 (`shaders/common/render_settings.glsl`, `src/render/RenderSettings.hpp` with
`static_assert` size/offset checks; two 96-byte material rows). `GpuRuntime::init` creates the
buffer and pipeline binding, `destroy` releases it, and `loadAsset`, `ensureRenderTargets` and
`updateLodDescriptors` all refresh binding 14; `renderFrame` uploads packed settings only when
they change. `RuntimeConfig::render` (`RenderLabConfig`) is shared by CLI headless rendering and the
editor, and both A/B runtimes receive identical settings. The Material Lab is render-only and leaves
`RuntimeParams` (656 bytes), `field_query.comp` semantics, compression and the `.sdfc` format
untouched; geometry queries never see material/environment data.

Shader modules: `common/proc_noise.glsl` (deterministic hash value noise, analytic-gradient fBm and
ridged noise), `common/sky.glsl` (`evaluateSky(rayDirection, SkySettings)` deep space, stars, nebula,
dust, photosphere, corona, prominences), `common/materials.glsl` (13 material presets' PBR +
procedural detail patterns + GGX/Smith/Schlick), and `common/material_lab.glsl` (two-layer mixer,
iterative multi-bounce reflection and multi-step refraction with interior exit search/TIR/
Beer-Lambert absorption, lighting, tone mapping and lab statistics). The reserved `info2.w` and
`starParams.w` lanes of the 528-byte layout carry refraction steps (0–8) and reflection steps
(0–32). Material parameters include linear albedo, roughness, metallic,
specular, IOR, transmission, absorption colour/strength, detail strength/scale/intensity, emission
colour/strength, clearcoat/roughness, anisotropy and subsurface. Procedural detail operates on 3D
world/object coordinates with analytic gradients and perturbed shading normals only; the geometric
four-tap normal remains the source for SDF marching, picking, classification, queries and
transmission entry/exit.

Sampling effort (operation 0) gates lab secondary effects: effort 1 is a primary-only preview
(no environment specular/shadows/traced reflections), effort 2 (default) enables shadows,
environment specular Fresnel response and traced reflections for smooth/metallic/transmissive
materials, and effort 3 traces reflections for all materials. Transmission quality 1 is a one-step
thin-surface preview; quality 2 uses the configured refraction step count (0 disabled, 1 single
step, 2–8 interfaces), performing bounded interior marching with
the refraction evaluation config and `maxSecondarySteps` cap, oriented exit refraction/TIR,
Beer–Lambert absorption, optional outside re-entry through additional transmissive surfaces and
an absorbed environment approximation on failed exits (incrementing the fallback counter). Reflection quality 2 uses the configured 0–32 bounce count for an
iterative reflection path that evaluates secondary material surfaces, adds local shading and thin
transmission for transmissive hits, and keeps reflecting until the budget or throughput cutoff;
step 0 keeps the environment-only approximation. Rough or opaque materials use procedural sky
lookups for unfollowed paths; no shader recursion is used. A 64-byte statistics buffer extends
runtime counters with reflection rays/steps, transmission rays/steps/fallbacks/TIR bounces, shadow
rays/steps, blended pixels and material-shaded pixels. Debug modes 2-35 bypass material/sky shading
and preserve their diagnostic colours and backgrounds.

## Debug visualization modes

Implemented in `raymarch.comp` (35 modes): modes 1–22 cover normal shading, LOD0/root surface,
wireframe/depth/LOD palettes, empirical error, residual/correction magnitude, coefficient counts,
screen-space error, symmetry/repetition, reference-vs-compressed difference, LOD transition, model
family, parent/child contribution, local spectral/wavelet distribution, certified vs empirical bounds,
fallback/ray-safety, candidate/Pareto count, shared/transform reuse, hierarchy optimization decision,
evaluation cost and per-region memory; symbol-specific modes 23–35 cover symbol index, frequency,
dictionary entry visualization, reconstruction error, original-vs-reconstructed patch indicator,
residual magnitude, quantization error, symbol boundaries, dictionary reuse, encoded storage,
evaluation cost, certified vs empirical bounds and active refinement level; adaptive modes 36–41 cover
per-region codec, candidate/Pareto count, storage, evaluation cost, bounds and decision/fallback;
neural modes 42–48 cover primitive/operator family, active expression complexity, dictionary reuse,
refinement/error heatmap, candidate/Pareto count, storage and evaluation cost/bound status.

## Interactive editor

GLFW + Vulkan swapchain + ImGui panel; see README for control list. Every control mutates the live
`RuntimeConfig`, `CompressionConfig`, or runtime node override buffer and marks the viewport dirty
(re-render with updated GPU state). Clicking the viewport reads the picking buffer and selects an
octree node for per-region inspection/override.

The editor also owns a second `GpuRuntime` for real-time algorithm comparison: it loads assets from
`--compare-dir` (default `assets/algorithms`), displays a table of size/accuracy/live timing/LOD for
all representations, and renders A or A+B side by side in single/split/wipe modes. Both runtimes
share the same camera, runtime LOD/evaluation config, render lab settings (`rcfg.render`, uploaded
to binding 14 on both runtimes), and optional external reference grid (from the `none` asset) so
debug mode 11 difference views work for every algorithm. New Environment/Photosphere, Material
Library, Material Mixer, Lighting and Rendering Quality panels edit `rcfg.render` live without
recompressing or reloading assets.

## Geometry & topology certification subsystem (`Certification.*`)

Prompt 05 adds a shared C++20 certification module
(`src/compression/Certification.hpp/.cpp`) used by tests, the CLI audit and
builder profiles. It implements outward-rounded binary64 `CertInterval`
arithmetic (`std::nextafter`), degree-2 tensor Bernstein conversion/elevation,
rigorous Taylor-model polynomial+interval-remainder arithmetic with square-root
composition, conservative covering geometry (`certTrueCoveringRadius(H,N) =
sqrt(3)*H/(N-1)`), quantization-aware decoded coefficients for FP32/FP16/INT16/
INT8, conservative sign classification, conservative safe stepping,
blending-gradient and LOD interpolation bounds, an explicit zero-set isotopy
sufficient condition, a 32-byte cold `CertRecord`, explicit status levels and
six profiles (`fast_empirical` default, `balanced_safe`, `strict_certified`,
`topology_preserving`, `maximum_accuracy`, `custom_certification`). Adaptive
and XDF builders honor the selected profile and can write an optional
per-region sidecar manifest; unresolved strict-profile regions cause the build
to fail explicitly. The recursive and self-optimizing builders now call the
shared true covering radius (fixing the previous half-radius constant).
`sdfc certification-selftest` and `sdfc certification-audit` expose
machine-readable proof checks and stored-descriptor audit manifests. No hot
`.sdfc` layout change was made; certificates are cold metadata/sidecars. The
full mathematical scope, measured geometry/topology/GPU results and limitations
are in `docs/report/certified_geometry_topology.pdf`; empirical grid Betti
metrics are never promoted to global topology proofs.

## Validation

GPU validation stages: volume SDF errors (strided reference grid), surface displacement & normal
deviation at area-weighted surface samples, gradient magnitude deviation, topology (occupancy,
connected components, thin-feature recall on a 48³ grid), and transition blending (average of last
two LODs: zero-isosurface displacement, gradient deviation, normal deviation, sampled sign
flips). Runtime selftest validates manual LOD, per-region overrides, hysteresis, temporal
transitions + ray-march stability, continuous LOD interpolation exactness and endpoint clamping,
evaluation LOD independence and file roundtrip. The automated suite adds cross-codec query-blend
checks (hybrid/recursive/self-optimizing/symbol/adaptive/neural/wavelet/block-transform), rendered
midpoint checks and ping-pong MP4 export checks for multi-LOD and single-LOD assets.

## Limitations / honest notes

* Hybrid conservative bounds are sampled maxima with margin, not a proof; recursive non-expression
  models store a valid Lipschitz+covering upper bound (expression root is empirical-only), but
  accumulated path Lipschitz constants make it loose. Symbol-dictionary certified bounds are likewise
  valid but very loose due to covering radii and accumulated derivative bounds. The threshold report
  explicitly flags when the conservative refinement target is not met and never conflates empirical
  and certified bounds.
* Neural-evolutionary training (exact BVH probes/evolution) is Python/CPU-side and can take minutes;
  the exported model is pure FLDD type 14 and the runtime never invokes Python. Its certified leaf
  bounds are loose/empirical-labelled, transition blending on the rabbit hierarchy is marked unsafe
  (discrete LOD switching), and cold RADV compilation of the unified analytical shader is slow.
* Recursive, self-optimizing and symbol-dictionary construction run on CPU over the cached GPU
  reference grid; near-midplane smooth blending, conservative Lipschitz stepping and near-hit finest
  fallback make their rendering slower than hybrid/wavelet on the integrated test GPU (traversal/
  evaluation counts and estimated bandwidth are reported by compare). Symbol rendering is the slowest
  measured due to multi-family dispatch, 4³ residual/DCT evaluation and near-hit fallback. Certified
  bounds are loose; dictionary sharing/merging is exact or tolerance-based duplicate matching, and
  the root coarse-block fallback (16³, or 8³ under tight memory) adds ~8 KB to ensure stable LOD0
  and temporal transitions.
* Topology metrics depend on the 48³ occupancy sampling; very thin disconnected regions below that
  scale may be misclassified.
* Photosphere/Material Lab is render-only; secondary reflection/transmission surface hits evaluate
  mixed raw materials at detail quality 0 (no secondary procedural noise or shadow rays), refraction
  is iterative and bounded (0–8 interfaces) rather than recursive, reflection is iterative and
  bounded (0–32 bounces), and open/inexact fields fall back gracefully to the thin-surface
  approximation. See `docs/PHOTOSPHERE_MATERIAL_LAB.md` for measured costs and limitations.
* Repetition detection is reported in metadata; folded one-sided storage is implemented for
  bilateral reflection only.
* Evaluation `maxPrimitiveEval` is stored in runtime params but the current evaluator does not yet
  skip primitives from the expression graph; reduced term/precision fallback and step budgets are
  the active evaluation-quality controls.

* Prompt 06 structural prototype (`tools/report_prototypes/structure/`) is intentionally
  isolated from the production runtime: its grammar, discovery, dictionary, search, residual
  hierarchy, LOD and compiler passes are Python/NumPy research code with symbolic type-14
  lowering analysis, not a deployed codec. Production integration remains gated on same-experiment
  evidence and full GPU validation; existing production codecs, `.sdfc` format/version and the
  25-codec benchmark are unchanged.

* Prompt 07 multi-resolution prototype (`tools/report_prototypes/multiresolution/`) is likewise
  isolated from production runtime: scale-space probes, global/structural bases, cross-scale
  polynomial transport, anisotropic kd-tree cells with overlapping smooth leaf support,
  adaptive basis/quantization selection, certification-aware precision bounds, progressive packed
  LOD and the procedural aircraft benchmark are Python/NumPy research code with deterministic
  serialization tests. No production codec, shader, `.sdfc` format/version or 25-codec benchmark
  changed; production integration is gated on full GPU validation and same-experiment evidence.
