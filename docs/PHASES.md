# Implementation Phases & Status

### Phase 1 — Foundation (implemented)
* OBJ preprocessing: normalization, consistent winding check, boundary-loop hole closing (Stanford
  bunny's 5 holes capped with 223 triangles), area-weighted surface samples.
* GPU BVH: Morton codes, in-place GPU bitonic sort, balanced bottom-up AABB tree; exact mesh SDF
  queries via closest point + 3-ray majority parity sign.
* GPU reference SDF grid (`sdf_grid.comp`), adaptive octree with prefix-sum child allocation.
* Headless renderer + PNG export; interactive viewer foundation.

### Phase 2 — Analytical SDF representation (implemented)
* Primitive dictionary and instance transforms (sphere, ellipsoid, box, rounded box, capsule,
  cylinder, cone, torus, plane), folds/repetition, boolean + smooth ops.
* GPU greedy primitive discovery from error clusters with batched candidate evaluation and
  workgroup reductions, pattern-search optimization, objective-weighted acceptance, pruning and
  definition/instance deduplication.
* LOD 0 validation metrics (surface RMS/max, normals, topology).

### Phase 3 — Hierarchical LOD (implemented)
* Progressive shared-vertex trilinear residual fields per octree depth, continuity constraints,
  face-neighbour split dilation, per-cell LS fit, shared vertex averaging, local gradient limiting
  and smoothing, sparse residual compaction.
* Configurable LOD count and depth thresholds; per-node per-LOD conservative bounds and RMS;
  bottom-up aggregation; explanation classes.
* GPU validation of geometry, normals, topology and simulation of all LODs; thresholds and
  conservative-target warnings reported.

### Phase 4 — Automatic LOD selection (implemented)
* GPU `lod_select.comp`: perspective/orthographic screen-space error, min/max LOD, manual global
  LOD, distance fallback, per-node overrides along ancestor paths, hysteresis, transitions.
* GPU `lod_activate.comp`: per-node activation weights with progressive residual activation.
* Operation-specific evaluation configs (primary/secondary/reflection/refraction/shadow/collision/
  physics) with residual term budget, reduced precision, step/epsilon/step limits, sampling effort
  and conservative near-hit fallback.
* Selftest verifies manual LOD, overrides, hysteresis, transition progress + ray-march stability,
  evaluation LOD independence.

### Phase 5 — Compression optimization (implemented)
* GPU symmetry detection with folded half-domain compression (validated on a mirror-symmetric
  synthetic mesh: ~50% fewer residuals, smaller file), rotational/translation repetition detection,
  repeated primitive component detection/sharing.
* GPU 3D FFT power spectrum and 3D Haar wavelet analysis; spectral guidance weight and local
  detail scores influence adaptive subdivision thresholds.
* Expression graph optimization/dedupe; residual memory budget, max depth, time budget and
  objective weights exposed and wired.

### Phase 6 — GPU runtime (implemented)
* GPU evaluator with expression graph, octree traversal, residual composition, activation weights,
  symmetry folding, evaluation budgets and conservative fallback.
* Compute ray marcher with primary/shadow/reflection traces, picking buffer, runtime counters, GPU
  timestamp profiling; debug visualization modes (12 originally, expanded to 17 in Phase 12); headless rendering; arbitrary field queries.

### Phase 7 — Interactive editor (implemented)
* GLFW + Vulkan swapchain + ImGui viewer/editor: global LOD controls, compression controls,
  per-region inspection & override, expression/residual inspection, live statistics, debug mode
  selection, camera orbit/zoom/pick.
* Verified with smoke launch (`view --frames 3`).

### Phase 8 — Validation, benchmarking & serialization (implemented)
* Versioned compact `.sdfc` format with CRC32, section extensibility, major/minor version handling,
  FP16 options, embedded optional reference data.
* Automated test suite (`tests/run_tests.py`) and runtime selftest (`sdfc selftest`).
* Benchmark command producing measured comparison tables across representations, LODs, viewport
  resolutions, camera distances, evaluation configs, and synthetic symmetry test.

### Phase 9 — Multi-algorithm comparison & technical report (implemented)
* Added six alternative compression paths selectable via `--algorithm`: `none` (dense FP32
  baseline), `uniform16`, `deflate16` (zlib), `narrowband` (sparse 8³ bricks), `wavelet` (sparse 3D
  Haar/WHT with bitset/prefix-rank indexing and int8 quantization, 5 LODs), and `analytical`
  (CSG expression only), alongside existing `hybrid`.
* Extended the `.sdfc` format to v1.1 with optional `FLDD` field chunk and algorithm metadata;
  extended runtime/validator shaders with a GPU field evaluator for dense/narrow-band/wavelet fields.
* Added `sdfc compare` command: compresses all algorithms, writes assets, `comparison.json`,
  `docs/ALGORITHM_BENCHMARK.md`, and per-algorithm render/difference/LOD images.
* Extended the interactive editor with a real-time algorithm comparison panel: live stats table,
  A/B selection, split-screen and wipe viewports, "Compress all algorithms"/"Run all & compare
  side-by-side" buttons, and synced camera/runtime settings across two GPU runtimes.
* Added automated tests for all algorithms, report/JSON/images, runtime query agreement, wavelet LOD
  selection, FLDD corruption rejection, and split-view editor smoke (69 checks passing).
* Wrote a 21-page LaTeX technical report (`docs/report/technical_report.pdf`) with related-work
  citations, equations, public-domain CC0 figures (with attribution/license records), measured
  tables, plots, renders/difference maps, GUI screenshot, and honest limitations.

### Phase 10 — Runtime optimization pass (implemented)
* Tetrahedral 4-tap normal gradient replaces six central differences.
* Sparse wavelet shared-child fast path + vectorized 3-word int8 coefficient decoding (2 guard
  words in wavelet payload); benchmark fixed to use best-of-three 5-frame timestamp batches.
* Chain expression evaluator (two registers, no indexed stack), load-time chain validation,
  precomputed ellipsoid inverse radii, direct FP32 residual path.
* Measured A/B improvements: wavelet 10.19 -> 6.23 ms (1.6x), hybrid 4.15 -> 2.47 ms (1.7x),
  analytical 3.45 -> 1.86 ms (1.9x), narrow-band 0.57 -> 0.50 ms; clean benchmark finest-LOD
  ray times now 0.48-6.61 ms at 640x480. Technical report, figures, and docs updated; 69 tests pass.

### Phase 11 — Algorithm investigation, quality fixes and recommendations (implemented)
* Investigated better SDF compression candidates in the literature (Lorenzo/vector-transform
  predictive coding, B-spline/lifting wavelets, zerotree coding, compact sparse-brick ADFs,
  BC4/RGTC hardware block textures, tensor-train low-rank far fields, neural implicit models) and
  added discussion/recommendations to `docs/ALGORITHMS.md` and the technical report with citations.
* **Narrow-band far-field fix:** added a 32³ FP16 coarse distance proxy (64 KB) evaluated with a
  0.95 conservative scale for absent bricks; volume SDF RMS 0.1906 -> 0.0201, max 0.6638 -> 0.1323,
  avg ray steps 6.22 -> 3.94; far-field queries now track the dense field.
* **Wavelet quality fix:** added one 26-neighbour dilation pass per wavelet level over significant
  detail cells; surface RMS 0.00187 -> 0.00106, max 0.01360 -> 0.00645, normal mean 16.34° -> 5.35°,
  gradient deviation 0.183 -> 0.031, IoU 0.9839 -> 0.9907; payload 1.51 -> 1.91 MB (4.29x vs grid).
* **Reflection bug fix:** reflected normal now evaluated at `rOrigin + rdir * rr.t`; added
  sampling-effort-3 render regression test.
* Benchmarking uses best-of-three 5-frame timestamp batches; tests expanded to 73 checks (all pass).

### Phase 12 — Recursive parent-predicted SDF compression (implemented)
* Wrote the initial LaTeX design report (`docs/report/recursive_design_report.pdf`) before code.
* Added `CompressionAlgorithm::Recursive` (enum 7, CLI `recursive`/`parent_predicted`) with a new
  `RecursiveBuilder` building over the cached GPU reference grid + spectral/primitive guidance:
  constant/linear/quadratic/windowed-cosine/root-expression candidates, 8/16/32-bit quantization,
  conservative outside/inside classification via Lipschitz covering margin, separate empirical and
  certified Lipschitz+covering bounds, hard memory-budget enforcement with budget-limited flags,
  and smooth octant blending (`delta 0.04` default) over a flattened octree.
* Extended format to v1.2 (`FLDD` evaluator type 5: 16-word header, 8-word descriptors/node,
  shared quantized coefficient pool; recursive META statistics; v1.1 backward-compatible loading).
* Added `shaders/common/recursive_field.glsl`: bounded shared-memory iterative traversal with
  fast single-path descent, smooth octant weights, terms/reduced-precision evaluation, LOD and
  temporal activation, conservative stepping, near-hit full-quality/finer fallback, and integration
  into raymarch/field-query/validation shaders.
* Runtime/editor/CLI: recursive controls (depth/LODs, target, coefficient/spectral budgets,
  prediction strength, subdivision threshold, quantization, memory budget, basis toggles, eval
  effort, conservative fallback), per-region model/coefficient/bound/Lipschitz inspection, debug
  modes 13–17, compare integration (bounds/transitions/traversal/evaluations/bandwidth/sensitivity),
  and updated figures/report.
* Tests expanded to 101 checks: recursive bunny format/FLDD parsing/bounds, selftest, debug modes,
  comparison metrics, seven synthetic SDF cases (smooth, sharp, thin, disconnected, symmetric,
  repeated, high-curvature), cross-depth continuity, classification zero-crossing safety, quant
  precision, memory-budget enforcement, reload validation, and v1.1 compatibility.

### Phase 13 — Self-optimizing SDF (experimental, implemented)
* Wrote the initial design report `docs/report/self_optimizing_sdf.tex` (compiled PDF) before code.
* Added independent `CompressionAlgorithm::SelfOptimizing` (enum 8, CLI `self_optimizing`/aliases)
  with modular candidate families (`src/compression/SelfOptimizingBuilder.*`): analytical primitives,
  composed two-primitive CSG, constant/linear/quadratic, adaptive cosine spectral modulated by GPU FFT
  statistics, Haar/WHT trilinear wavelet cells, root analytical expression, and parent-predicted
  residuals. Candidates are quantized (8/16/32 bit), evaluated consistently for volume/near/normal/
  gradient/boundary/size/evaluation cost, filtered by hard safety constraints and ranked on a Pareto
  frontier with configurable multi-objective weights and presets.
* Implemented bounded global hierarchy optimization with explicit leaf/subdivision/global decision
  codes, hard depth/node/memory/evaluation-cost/fit-time/time budgets, deterministic
  bounded-heuristic status, parent-prediction toggle, canonical axis-flip template sharing and
  symmetry/repetition metadata reuse.
* Added certified Lipschitz+covering bounds with per-family model derivative bounds, separate
  empirical bounds/classification, FP16 field-Lipschitz metadata, and conservative Lipschitz-aware
  ray stepping with empirical fallback and finest near-hit fallback.
* Added `FLDD` evaluator type 6 (16-word header, 10-word descriptors, deduplicated coefficient pool)
  in `shaders/common/self_opt_field.glsl`, integrated in field_eval/raymarch/field_query/validation,
  updated format to v1.3 with backward-compatible v1.2/v1.1 loading and descriptive payload validation.
* Added CLI/format/compare/benchmark integration, editor controls, per-region recursive inspection,
  and debug modes 13–22. Final bunny compare: 4,070.8 KB core (2.01× grid), 5 LODs, surface RMS
  0.000922, max 0.006015, normal 8.69°, IoU 0.9930, thresholds satisfied, transitions safe; model mix
  includes quadratic/spectral/wavelet/primitive/composed/expression; certified bounds 0.090438 near /
  0.099843 far vs empirical 0.010421 / 0.009432; fit 6.94 s, optimize 3.28 s, `bounded_dp`.
* Tests expanded to 125 checks: self-optimizing bunny format/FLDD parsing/metadata/bounds/selftest/
  debug modes 13–22/evaluation LOD/LOD0-vs-finest, seven synthetic cases (smooth, sharp, thin,
  disconnected, symmetric, repeated, torus), shared-template reuse, continuity, classification
  safety, hard memory & node-count budgets with bounded-heuristic status, 8/32-bit quantization,
  v1.2/v1.1 compatibility and malformed FLDD rejection.

### Known gaps / possible future work
* `maxPrimitiveEval` is plumbed through runtime params but the expression evaluator does not yet
  cull primitives from a plain-union graph.
* Recursive/self-optimizing certified bounds are valid but loose due to accumulated path Lipschitz
  constants and 5³ lattice covering radius; local interval/trilinear bounds and denser adaptive
  validation could tighten them. Both construct on CPU over the cached GPU reference grid; smooth
  blending/fallback traversal is slower than hybrid/wavelet. Self-optimizing shared-template reuse is
  exact/canonical; approximate inter-node symmetry sharing and more aggressive global subtree
  optimization (multi-parent branching) are future work.
* Topology validation is sampled on a 48³ grid and connected-component propagation runs a fixed 144
  iterations.
* Rotational/translation repetition folding in the evaluator exists as domain-fold code but
  one-sided compression folding is only enabled for bilateral reflection.
* Reference preset with depth 8 is supported in configuration but not exercised in the default
  benchmark due to memory/time.
* Alternative grid/brick/wavelet field payload construction runs on CPU from the downloaded GPU
  reference grid; porting these packers/transforms to GPU compute is future work.
* Wavelet cell-thresholding causes visible boundary artifacts and high per-sample runtime cost;
  per-coefficient significance, lifting/B-spline wavelets, or block caches could improve it.
* Neural implicit compression methods (DeepSDF, NeRF-style, Instant NGP) were surveyed in the
  report but not implemented.
* Recommended next steps: Lorenzo/vector-transform prediction + entropy coding for narrow-band
  bricks/wavelet coefficients; B-spline/lifting wavelets + zerotree coding; compact sparse-brick
  hybrid storage (hybrid is dominated by 4.86 MB octree metadata/bounds); BC4/RGTC texture
  compression or low-rank tensor-train far fields; compact 32-byte runtime node layout.
