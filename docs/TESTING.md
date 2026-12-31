# Testing

Run the complete suite from the repository root:

```bash
make test
# equivalent to: make app shaders && python3 tests/run_tests.py
#                && python3 tests/test_xdf.py && python3 tests/test_adaptive2.py
#                && python3 tests/test_certification.py
#                && python3 tests/test_structure.py
#                && python3 tests/test_multiresolution.py
#                && python3 tests/test_evolution.py
#                && python3 tests/test_universal_compiler.py
#                && python3 tests/test_runtime_scheduler.py
#                && python3 tests/test_autonomous_research.py
#                && python3 tests/test_universal_geometry.py
#                && python3 tests/test_universal_geometry_compiler.py
#                && python3 tests/test_information_theory.py
#                && python3 tests/test_procedural_discovery.py
#                && python3 tests/test_geometry_evolution.py
```

The suite builds/runs the real CLI and checks:

1. End-to-end compression of `rabbit.obj` produces a 5-LOD asset, measured per-LOD surface RMS
   decreases with LOD, finest topology IoU > 0.95 and a markdown report is written.
2. The saved `.sdfc` asset is copied to an empty directory (no OBJ) and still validates with
   embedded reference data and renders a PNG through the GPU runtime.
3. File format integrity: corrupted payload rejected by CRC32; newer major version rejected with a
   clear message; newer minor version accepted.
4. All 12 core debug visualization modes render non-trivial images; modes 4/5 and reference-difference
   mode differ as expected. Recursive debug modes 13–17, self-optimizing debug modes 13–22 and symbol
   debug modes 23–35 (symbol index, frequency, dictionary entry visualization, reconstruction error,
   original-vs-reconstructed patch indicator, residual magnitude, quantization error, boundaries,
   dictionary reuse, encoded storage, evaluation cost, certified-vs-empirical error, active refinement
   level), adaptive modes 36–41 and neural-evolutionary modes 42–48 are exercised, including fallback
   differences.
5. Runtime LOD selection: manual global LOD (LOD 0 has zero residual accesses; highest LOD uses
   residuals), screen-space target error, camera distance, orthographic camera and distance fallback
   all change selected LOD distribution appropriately.
6. `sdfc selftest <asset>`: manual LOD, per-region override lock/release, evaluation LOD
   independence, hysteresis near a threshold, temporal transitions to completion, ray-march
   stability during blending, continuous LOD interpolation exactness (t=0.5 and t=1.25 match
   linear blends of adjacent LOD queries, and out-of-range times clamp to LOD 0/finest), and
   save/load roundtrip.
7. Collision/physics field queries change with residual term budget at fixed geometric LOD.
7b. Continuous LOD interpolation timeline: `sdfc query --lod-time T` matches exact linear blends of
   adjacent manual-LOD queries across nine evaluator families (wavelet, block_transform, hybrid,
   recursive, self_optimizing, symbol, adaptive, neural_lod_mimic_lipschitz, neural_lod_mimic_lipschitz_interp, neural_evolutionary_lod_mimic, neural_evolutionary_mixed_lod_mimic, neural_evolutionary_skeleton_lod_mimic), clamps at LOD 0 and
   finest, rendered midpoint images differ from both endpoints, `sdfc animate --pingpong` writes a
   valid H.264 MP4 with doubled ping-pong frame count/duration for multi-LOD assets and a static 1 s
   clip for single-LOD assets (no ping-pong). `scripts/render_lod_animations.py` exports all 25
   committed codecs in Basic material and Glass 8+8 (50 MP4 loops), the per-material metrics JSON and
   both storyboard figures.
8. Synthetic mirror-symmetric blob: reflection detection + folded compression stores roughly half
   the residuals and a smaller asset, reflected runtime queries match, rotational symmetry detected,
   and accuracy is preserved.
9. Presets: extreme payload smaller than balanced; extreme uses 4 LODs; validated FP16 residuals
   enabled; an intentionally under-provisioned configuration reports `UNSATISFIED`.
10. Progressive asset: `--progressive --stop-after-lod 1` publishes `available: 2` and the runtime
    caps auto selection to the available LODs.
11. `sdfc benchmark` writes a report with progressive-improvement PASS, multiple resolutions and
    camera distances, all representation rows, evaluation LOD table and operation config table.
12. Interactive editor smoke test launches the GLFW/Vulkan/ImGui window when `DISPLAY` is set,
    renders 3 frames and exits cleanly (`view --asset ... --frames 3`).
13. Multi-algorithm comparison (`sdfc compare`): all twenty-five algorithms including the uncompressed
    `none` baseline produce assets, JSON, Markdown report, per-algorithm renders, reference-difference
    maps and LOD maps; every compressed representation is smaller than the uncompressed grid;
    wavelet/recursive/self-optimizing/symbol have 5 LODs; `deflate16` stored payload is smaller than its inflated runtime field;
    all assets reload with algorithm metadata; near-surface and far-field queries agree across all
    runtime evaluators; manual LOD0 vs finest renders differ for hybrid, wavelet, recursive,
    self-optimizing and symbol; auto-LOD responds to target pixel error including symbol; corrupted
    field chunks fail checksum validation. Recursive/self-optimizing comparisons verify certified vs
    empirical bounds, transitions, traversal/evaluation/bandwidth metrics, bounds/resolution/distance
    sections and LOD images; symbol comparisons verify thresholds, dictionary/cosine/block node
    diversity, residual layers, fallbacks, global optimization status and LOD map generation;
    neural-evolutionary comparison verifies FLDD type 14, trainer metadata/guidance ablation and
    measured threshold satisfaction.
14. Interactive editor split-screen comparison smoke test loads two algorithm assets, renders 4
    frames with both runtimes, and exits cleanly (`view --compare-dir ... --compare-view split ...`).
15. Algorithm quality regression checks: narrow-band coarse proxy volume SDF RMS < 0.05 and ray steps
    < 5; narrow-band far-field query agrees with the dense field; wavelet 26-neighbour dilation keeps
    surface max < 0.01 and normal error < 10 degrees; sampling-effort-3 reflection/shadow rendering
    succeeds and differs from primary-only rendering.
16. Recursive bunny asset checks: info metadata, FLDD type-5 header/descriptors/coefficient pool
    consistency, certified bounds >= empirical errors, runtime selftest (LOD/override/transition/eval
    LOD/roundtrip), evaluation-term changes, debug views 13–17, LOD0 zero residual accesses vs higher
    LOD corrections, cross-depth adaptive-boundary continuity, and zero-crossing classification
    safety against the embedded reference grid.
17. Recursive synthetic SDF cases generated in-test (smooth sphere, sharp box, thin slab,
    disconnected/two-sphere, symmetric pair, repeated row, high-curvature torus; 48³ reference grid,
    depth 4, 3 LODs): threshold satisfaction, component-count/IoU/thin-recall preservation, model
    candidate diversity, LOD error decrease, cross-depth face continuity at LOD0/finest, 8- vs 32-bit
    quantization payload/precision behavior, hard memory-budget enforcement with budget-limited
    flags, reload validation with embedded reference, and v1.1/v1.2 backward-compatible loading by
    stripping trailing metadata fields.
18. Self-optimizing bunny asset: info metadata, FLDD type-6 header/10-word descriptors/coefficient
    pool/metadata consistency, certified>=empirical bounds and field-Lipschitz metadata, runtime
    selftest, debug modes 13–22 with fallback differential, evaluation-term truncation, LOD0 vs finest
    activation, far-field/near-surface query agreement, and family/candidate/Pareto/global/model
    diversity recorded by compare.
19. Self-optimizing synthetic SDF cases (smooth sphere, sharp box, thin slab, disconnected/symmetric
    pair, repeated row, torus; 48³ grid, depth 4, 3 LODs): threshold/topology satisfaction, model
    family diversity, primitive discovery on a box, shared-template reuse across repeated/symmetric
    regions, cross-depth boundary continuity at LOD0/finest, certified classification safety, hard
    memory-budget and max-node enforcement with bounded-heuristic status and budget-limited leaves,
    8-vs-32-bit quantization payload difference, reload/validation, v1.2/v1.1 compatibility, and
    malformed FLDD header/descriptor rejection.

20. Symbol-dictionary bunny asset: info metadata, FLDD type-7 header/12-word descriptors/8-word
    dictionary entries/coefficient pool consistency, mask popcounts, certified>=empirical bounds,
    field-Lipschitz and transform/quaternion metadata, root coarse block, shared dictionary usage
    and duplicate-symbol uniqueness; runtime selftest; debug modes 23–35 with fallback differential;
    evaluation-term truncation (terms 0 vs 2); LOD0 zero residual accesses vs finest refinement;
    far-field/near-surface query agreement; rotation/reflection/offset transforms and shared-symbol
    reuse; monotone per-LOD validation and safe temporal transitions.
21. Symbol synthetic geometry suite (sphere, box, rounded box, capsule, cylinder, torus, thin slab,
    high-curvature torus, disconnected/symmetric pair, repeated row, irregular smooth; 48³ grid,
    depth 4, 3 LODs): threshold satisfaction, component/IoU/thin-recall preservation, cross-depth
    boundary continuity, zero-crossing classification safety with embedded reference grid, and
    aggregate dictionary block/cosine families, residual layers 1–3, fallbacks, transformed nodes and
    shared-symbol reuse.
22. Symbol dictionary operations and format/safety: configurable merge tolerance actually merges
    near-duplicate templates and remaps references; hard memory and max-node budgets enforce
    budget-limited leaves and `bounded_heuristic` status; 8- vs 32-bit quantization payload/precision;
    raw vs zlib disk-vs-runtime representation; byte-identical deterministic FLDD/OCTREE across runs;
    empty/single/capacity-4 dictionaries; residual/cosine/block/global toggles; v1.3/v1.2/v1.1
    compatibility; malformed header/descriptor/kind/step/symbol-index/dictionary-family/CRC payloads
    rejected descriptively.

The load path also validates expression-chain structure, self-optimizing FLDD payload ids/counts/
coefficient ranges/steps/bounds/transforms/hierarchy/expression consistency, and symbol FLDD header
math/dictionary families/masks/descriptors/quaternions/residual masks/bounds/coefficient ranges.
The optimized raymarch shaders, recursive field evaluator, self-optimizing field evaluator and
symbol-dictionary field evaluator are exercised by all render, query, validation, comparison and
selftest checks above.

## Neural-evolutionary trainer and codec coverage (v1.6)

* **Standalone trainer tests** (`PYTHONPATH=tools python3 -m unittest discover -s tools/neural_sdf_trainer/tests`,
  **54 tests**, all passing: 9 legacy tests, 11 EHSC tests, **23 advanced optimization tests** and **11 Neural LOD Mimic tests**):
  the 9 legacy trainer tests cover OBJ load/normalization/hole capping and exact triangle-BVH
  signed distance + 3-ray parity; deterministic dataset generation and `.npz` caching;
  primitive/operator evaluation; MLP input-gradient finite-difference correctness, neural
  training loss improvement, surface projection and synthetic primitive classifier; all
  structural/continuous mutations, crossover, mirror/repetition folds, dictionary
  extraction/reuse/merge/prune and reference evaluation; adaptive refinement/error-map/bounded
  polynomial fitting, Pareto sorting/crowding/selection and independent LOD generation;
  JSON/NEVS export/import, 16- vs 32-bit FLDD validation, malformed payload rejection,
  deterministic datasets/training, checkpoint resume, compact Pareto/LOD artifacts, no-neural
  baseline and visualization state payload. The 23 advanced tests cover: CMA-ES/DE/Adam/L-BFGS
  convergence and stability; tree parameter codec bounds/quaternion normalization/structure
  preservation and real-tree optimization; NSGA-III reference points/normalization/association;
  MOEA/D decompositions/replacement/state; historical Pareto archive dominance/duplicate/
  capacity/hypervolume/serialization; MAP-Elites insertion/replacement/pruning/restore; novelty
  structural distances/archive; island migration/deep copy; UCB1/Thompson/contextual bandits,
  reward normalization and adaptive mutation; compression-aware simplification; SIREN/hash-MLP/
  ensemble training, loss components, gradients and uncertainty; primitive classifier topology
  guidance and augmentation; genuine curvature/thin-feature sampling; active learning bounds and
  dataset hash; multi-fidelity promotion/early rejection/cache; quantization-aware exact FLDD/NEVS
  size accounting; LOD objectives and empirical topology diagnostics; versioned checkpoint
  compatibility and deterministic continue-vs-resume equivalence; invalid configuration/budget
  exhaustion; dashboard advanced payload; existing rabbit artifact compatibility and export
  round-trip; synthetic shape generation and benchmark summary/report tools; balanced solid-volume
  dataset weights, interior/exterior sign & volume evaluation metrics, neural solid-sign fidelity,
  refinement sign/solid-volume preservation on a deliberately wrong plane root, and multi-generation
  learning with evaluated offspring, non-worsening champion elites, monotonic error/parsimony
  history, mutation-bandit reward feedback and real improvement across generations. The trainer also
  ships the stdlib-only HTTP dashboard (`neural_sdf_trainer visualize`) with start/pause/resume/
  stop/save/load/export/config endpoints and advanced experiment controls/panels.
* **C++ neural integration** (section 11i of `tests/run_tests.py`): built-in C++ hierarchy emits a
  valid FLDD type-14 header/descriptors/instructions with stack-balanced trees; info/report metadata;
  GPU query + runtime selftest; 16-bit half and 32-bit float parameter pools both execute and agree;
  malformed NEVS magic/length and CRC-fixed FLDD header validity/descriptor kind/opcode corruptions
  are rejected descriptively; committed trainer artifact imports (`source=trainer`, `format=nevs-v1`,
  `selection=balanced`), `inspect-neural` reports header/metadata, and GPU queries agree with the
  standalone Python evaluator across LODs 0/3/5; debug modes 42–48 render; `sdfc train-neural` runs
  the standalone trainer and produces NEVS/JSON/checkpoint/Pareto/LOD artifacts that import cleanly; the committed `assets/algorithms/neural_lod_mimic.sdfc` is checked for `algorithm: neural_lod_mimic`, `Neural LOD mimic:`, six LODs at cutoffs 0/1/2/4/5/6, student-distillation metadata and `source=trainer`, and `sdfc import-neural` is round-tripped from `models/rabbit_lod_mimic/model.nevs` + `validation_metrics.txt`; the normal-aware `neural_lod_mimic_normal` asset is checked for algorithm metadata, six LODs, normal-aware distillation metadata and an offline `import-neural --algorithm neural_lod_mimic_normal` round-trip; the Lipschitz-constrained `neural_lod_mimic_lipschitz` asset is checked for `algorithm: neural_lod_mimic_lipschitz`, `Neural LOD mimic + normal + Lipschitz:`, six LODs, `1-Lipschitz` metadata, an offline `import-neural --algorithm neural_lod_mimic_lipschitz` round-trip and compare JSON geometry/normal thresholds; the interpolation-aware `neural_lod_mimic_lipschitz_interp` asset is checked for `algorithm: neural_lod_mimic_lipschitz_interp`, interpolation-aware/Lipschitz metadata, six LODs at cutoffs 0/2/3/4/5/6, smoothstep spatial blend metadata, four-pass refit statistics and an offline `import-neural --algorithm neural_lod_mimic_lipschitz_interp` round-trip, compare JSON checks lowered surface error versus the Lipschitz variant, and a Python interpolation check verifies continuously interpolated surface/SDF errors are lower than `neural_lod_mimic_lipschitz` with the conservative descriptor lip covering endpoints and interpolations; the 22nd evolved+NLM asset is checked for `algorithm: neural_evolutionary_lod_mimic`, `Neural evolutionary + NLM (all NLM techniques):`, six LODs at cutoffs 0/1/2/3/4/5, smoothstep/descriptor metadata and an offline `import-neural --algorithm neural_evolutionary_lod_mimic` round-trip, and compare/Python checks verify six-pass all-NLM refit metrics and lower interpolation surface/SDF error than the pure evolved hierarchy; the 23rd mixed-shape evolved+NLM asset is checked for `algorithm: neural_evolutionary_mixed_lod_mimic`, `Neural evolutionary + mixed-shape NLM (all NLM techniques):`, six LODs, mixed-shape/scale/rotation/root metadata and an offline `import-neural --algorithm neural_evolutionary_mixed_lod_mimic` round-trip, and compare/Python checks verify all nine basic SDF primitive types with non-uniform scale and quaternion rotation, six-pass refit metrics and lower interpolation surface/SDF error than the pure evolved hierarchy; the 24th rabbit-skeleton evolved+NLM asset is checked for `algorithm: neural_evolutionary_skeleton_lod_mimic`, `Neural evolutionary + rabbit-skeleton NLM (all NLM techniques):`, six LODs, 69-joint/68-bone/19-vertebra/5-rib-pair skeleton metadata, 25 anchored shapes around bones using all nine basic SDF types with bounded anchor deviations, stored head/arm/leg pose rotations and an offline `import-neural --algorithm neural_evolutionary_skeleton_lod_mimic` round-trip, and Python checks verify six-pass refit metrics and lower interpolation surface/SDF error than the pure evolved hierarchy; all eight neural codecs are also rendered against a solid sky and checked for a complete silhouette (no raymarch step-budget gaps). The skeleton codec additionally tests `sdfc render --skeleton-overlay` (projected 69 joints, 68 bones and 11 rules change the frame) and `sdfc animate --skeleton-overlay` (embedded overlay reports `skeleton=1`).
* **Neural LOD Mimic trainer** (`tools/neural_sdf_trainer/tests/test_lod_mimic.py`, 11 tests): per-LOD student dataset augmentation and near-surface weighting, `LodMimicStudentEnsemble` spread/sdf/lod/state APIs, training-loss decrease, tiny end-to-end `train-lod-mimic` output (NEVS/JSON/training summary, independently validated `lods/lodX.*` FLDD models, monotone validation improvement from LOD 0 to finest), the warm-start path (`root_fit.method == warm_start_prior`) with retrained students and revalidated LODs, the normal-aware mode (4-output students with auxiliary normal head, normal-constrained leaf refit statistics, normal metadata and FLDD validation), and the Lipschitz-constrained mode (numeric finite-difference verification of the analytic MLP 1-Lipschitz/eikonal gradient penalty, conservative 1-Lipschitz ellipsoid root projection, windowed residual flag/FLDD validation, Lipschitz refit statistics and model metadata). Three additional tests cover the interpolation-aware extension: the interpolation-optimized LOD cutoff schedule helper (`0/2/3/4/5/6` for six LODs over depths 0–6), finite-difference verification of the coupled adjacent-LOD interpolation blend objective across multiple heads (with normal, unit-normal, Lipschitz/eikonal and interpolation terms), and tiny end-to-end `train-lod-mimic` interpolation-mode training (multi-pass refit statistics, student before/after interpolation metrics, continuous interpolation before/after validation metrics, per-pair/alpha records, interpolated-field Lipschitz audit, smoothstep/metadata fields and exact `evaluate_lod_time` linear-blend/clamp identities); the evolutionary-NLM test trains a tiny evolved warm-start hierarchy with `evolutionary_nlm=True` and verifies algorithm/strategy labels, `base_model`/all-NLM/smoothstep metadata, multi-pass refit fields, conservative descriptor-lip coverage and exact continuous linear field blends; the mixed-shape test trains a tiny evolved hierarchy with `evolutionary_mixed_nlm=True` and verifies the 17-primitive LOD-0 root uses all nine basic SDF types with non-uniform scales, quaternion rotations, conservative ellipsoid flags, root projection metadata, algorithm labels and FLDD validity; the rabbit-skeleton test builds the detailed 69-joint/68-bone skeleton (19 vertebrae, five rib pairs, head/forelimb/hindlimb pose rotations and animation rules), trains a tiny evolved hierarchy with `evolutionary_skeleton_nlm=True` and verifies the 25 skeleton-anchored shapes use all nine basic SDF types within bounded anchor offsets, writes `skeleton.json` + `skeleton.overlay`, and exports skeleton metadata, conservative ellipsoid flags, algorithm labels and FLDD validity. Compare JSON/Markdown and the per-LOD gallery also include the 18th–24th codecs (`neural_lod_mimic`, `neural_lod_mimic_normal`, `neural_lod_mimic_lipschitz`, `neural_lod_mimic_lipschitz_interp`, `neural_evolutionary_lod_mimic`, `neural_evolutionary_mixed_lod_mimic`, `neural_evolutionary_skeleton_lod_mimic` FLDD type 14, evaluator metadata, satisfied thresholds, LOD maps and per-LOD renders).
* **EHSC training strategy** (`tools/neural_sdf_trainer/tests/test_ehsc.py`, 11 tests):
  canonicalization/structural hashing/simplification; composite dictionary extraction,
  serialization round-trip and cost-aware pruning; structural mutations and primitive fitting;
  residual inheritance/template references and quantization; symmetry/repetition detection;
  training-time multi-target neural scout and adaptive sampling; Pareto profiles/hard
  constraints/objectives; progressive pruning/LOD serialization; malformed dictionary/opcode
  rejection; tiny end-to-end EHSC training artifacts; edge-case geometries. C++ section 11j adds
  composite dictionary (kind 1) and residual template (kind 2) plus opcode 10 import/validation,
  GPU-vs-Python numerical agreement on those payloads, and descriptive malformed-kind rejection.
* **Documentation/format:** FLDD type 14 layout (including composite/residual dictionary entries
  and opcode 10 runtime lowering), 16/32-bit parameter pools, `.nevs` v1 header/records,
  v1.6 optional metadata, CLI aliases (`--neural-model`, `--neural-pareto`, `--builtin-neural`,
  `train-neural`, `train-ehsc`, `ehsc`, `inspect-neural`) and editor neural controls/inspector/debug modes are covered.

## Feature-region coverage

* **Smooth surfaces**: analytical base fits large smooth ellipsoid regions accurately; smooth
  regions stop refining early (leaf depth histogram/explanation classes in benchmark report).
* **Sharp features / thin structures** (bunny ears, paws, tail): high-curvature/thin regions are
  refined deeper; thin-feature recall and component counts are reported per LOD.
* **High-curvature areas**: benchmark section 4 compares average leaf depth in high vs low
  curvature near-surface regions.
* **Symmetrical geometry and repeated features**: `assets/symmetric_blob.obj` tests automatic
  reflection detection, one-sided folded storage, reflected evaluation equivalence, and radial
  rotational repetition detection; primitive dictionary dedupe/similar-component analysis for
  repeated primitives; symbol dictionary tests synthetic repeated/symmetric rows and pairs with
  shared-symbol usage up to 112 regions and confirms dictionary rotation/reflection/offset/quaternion
  matching across scales.
* **Complex irregular surface**: `rabbit.obj` full pipeline and benchmarks across viewports and
  camera distances.

## XDF dedicated test coverage (format v1.7, FLDD evaluator type 15)

`make test` now runs both `tests/run_tests.py` and `tests/test_xdf.py`. The dedicated 20-check XDF
suite covers six synthetic geometries (smooth sphere, sharp box, thin slab, disconnected spheres,
capsule, high-curvature torus) with thresholds/transitions/topology/component checks; FLDD type-15
header, fixed 24-byte cell records, shared page scales, contiguous child links, sparse masks,
certified dominance and header maxima; deterministic byte-identical `OCTREE`/`FLDD`/`BOUNDS`;
runtime selftest; `info` metadata; malformed layout version/empty term mask/invalid child base
rejection after CRC correction; 8/16/32-bit quantization validity and payload-size ordering;
node-budget-limited leaves; certified outside/inside leaf interval safety against the embedded
reference grid; rabbit sparse-mask variety; analytic gradient versus independent central finite
differences; continuous LOD time interpolation exactness and end clamping; GPU instrumentation
(field/residual/node/page/coefficient/active-term/gradient/uncertain-step counters, load timing,
memory accounting); debug diagnostic modes; LOD0 versus finest render difference; glass secondary
reflection/refraction rays; and serialized re-validation. The main suite adds XDF compare JSON,
certified-bound/transition/instrumentation checks, near-surface query agreement, manual LOD0 versus
finest difference, auto-LOD target adaptation and gallery/LOD-map coverage, while fixing the
backward-compatibility fixture helper to strip the new 96-byte v1.7 XDF `META` tail before
constructing v1.1--v1.6 fixtures.

## Adaptive Compression 2.0 dedicated test coverage (FLDD type 13 v2)

`make test` also runs `tests/test_adaptive2.py` (19 checks). It covers: `sdfc calibrate-gpu`
Vulkan timestamp microbenchmark metadata (device/driver identity, timestamp period, warm-up and
repeats, separate GPU/host timings, 19 op families, multiple batches and working-set sizes),
held-out validation fit reproducibility and quality; missing/invalid calibration file fallback to
the portable metadata and validated asset; v2 FLDD layout header/metadata/grouped pages,
10-objective regional Pareto dump with measurable 14-field features, nondominated frontier
records and variant diversity; safety flags and grouping metadata serialized consistently;
256-word homogeneous page packing, payload containment, shared-scale counts and padding
accounting; dictionary pruning, usage ordering and FLDD accounting; smoothstep partition-of-unity
gradient identity and C1/gradient-safe flags; 8/16/32-bit quantization; malformed v2 magic/page
metadata rejection; deterministic OCTREE/FLDD bytes; multi-LOD validation and safe transitions;
controlled ablation modes A--G with grouping enabled from E; legacy FLDD type-13 v1
load/render compatibility; and consistency of the committed ablation/search/checkpoint raw JSON.
The main suite's adaptive checks were updated to the new status/accounting semantics while
retaining all legacy v1 regressions.

## Certified geometry & topology dedicated test coverage (Prompt 05)

`make test` also runs `tests/test_certification.py` (22 checks). It covers the
native C++ `sdfc certification-selftest` (outward-rounded intervals, Bernstein
range/elevation, Taylor remainder, corrected covering witness, quantization for
FP32/FP16/INT16/INT8, conservative sign/safe step, gradient/FP32 budget,
blending derivative, LOD interpolation, zero-set isotopy, profiles and 32-byte
record); independent Python interval/Bernstein/Taylor/quantization/sign/blending/
LOD/isotopy probes; production covering-radius source audit (no legacy
half-radius expression, shared `certTrueCoveringRadius` in recursive/self-
optimizing, correct symbol/adaptive/XDF formulas); `sdfc certification-audit`
manifests on adaptive/XDF/recursive assets with no topology overclaim; adaptive
and XDF `--certification-profile` integration and sidecar files; strict
unresolved-region rejection; unknown profile rejection; direct synthetic
geometry Betti checks; and consistency of the committed Prompt 05 raw JSON
(`assets/prototypes/certtopo_results.json`) including GPU, LOD, mesh-audit and
ablation evidence.

## Hierarchical shape intelligence dedicated test coverage (Prompt 06)

`make test` also runs `tests/test_structure.py` (34 checks) for the standalone
structural prototype. It covers typed grammar construction, hash-consing,
canonicalization/commutative determinism, analytic gradients for all nine
primitives and a composed transform/anisotropic/residual chain, deterministic
serialization with truncated/CRC rejection, definition-call consistency,
cycle/non-topological/invalid-scale/invalid-radius/excessive-depth rejection,
primitive detection, transform/plane normalization, bilateral and rotational
symmetry discovery, approximate-symmetry outlier/domain reporting, circular/
grid/varying-scale repetition detection, hierarchical segmentation, controlled
composite dictionary extraction/merge/prune/reference accounting, synthesized
repetition programs, deterministic mutations/search, program validation,
compiler folding/CSE/DCE/derivative metrics/type-14 compatibility, compiled
binary CRC roundtrip, quantization plus residual correction, local residual
hierarchy reconstruction, sign/topology metrics, structural LOD truncation and
interpolation finiteness, malformed compiled bytes, neural guidance probability
bounds, and consistency of the committed `assets/prototypes/structure_results.json`.

## Multi-resolution SDF intelligence dedicated test coverage (Prompt 07)

`make test` also runs `tests/test_multiresolution.py` (34 checks) for the standalone multi-resolution prototype. It covers procedural aircraft watertightness/manifoldness/components across low/medium/high levels, deterministic marching-tetrahedra regeneration, feature-part presence, common normalized splits, Gaussian scale-space constant-field identity and separate band/sign/topology probes, analytic gradients and exact fits for linear/quadratic/cubic/Hermite/Chebyshev/Bernstein/Wendland bases, FP16/int16/int8 quantization, exact cross-scale polynomial transport and Hessian diagnostics, anisotropic kd-tree addressing/partition uniqueness, oriented PCA frame derivative propagation, overlapping smooth support boundary continuity versus hard-cell jumps, base-plus-residual reconstruction, progressive truncated-tree equivalence, stored-field certification bounds (explicitly not reference-fit certificates), deterministic CRC-protected serialization and rejection of corrupt/truncated/malformed payloads, shared leaf dictionary savings/roundtrip, topology component/cavity/thin-feature metrics, deterministic rebuilds, analytic gradient finite-difference agreement, aircraft feature preservation under bounded compression, progressive LOD interpolation finiteness, existing production Vulkan/CPU evaluator agreement, and committed `assets/prototypes/multiresolution_results.json` consistency.

## Runtime selftest details

`sdfc selftest <asset.sdfc>` prints PASS/FAIL lines and exits non-zero on failure. It uses the same
GPU runtime as the renderer/editor (no CPU reimplementation).

`python3 tests/test_universal_compiler.py` (90 checks) covers the Prompt 09 standalone Universal SDF Representation Compiler prototype: typed USIR metadata and validation; deterministic CRC-protected USIR1 roundtrip/hash including dead nodes; canonicalization/commutative sorting; analytic primitive/transform/CSG/smooth/scalar/poly/gradient/repetition CPU gradients against finite differences; all data-family builders (grid/wavelet/symbol/tensor/RBF/region/neural-compiled); grid [z,y,x] linear exactness; region outside-domain clamping and LOD; adapters preserving analytic CSG values plus MESP/GLDCL/sdf_grammar evaluators; deterministic disjoint splits; canonicalize/algebraic/CSE-DCE/structural factoring/precision/trim/bounded e-graph passes with equivalence and metadata checks; CPU USC1 header/CRC; actual Vulkan GLSL/SPIR-V compilation, GPU--CPU agreement for expression/grid/region data shaders and ray-march execution; explicit gradient/constant-budget target rejection; geometry/topology/ray/LOD metrics; cost-model fitting/scaling/save-load; strict formal-contract vs explicit empirical-downgrade planning, actual small GPU planner measurement and cache hits; cache key sensitivity/corruption detection; and committed `assets/prototypes/universal_compiler_results.json`, cost-model JSON, Markdown, figures and preserved preceding compiler results consistency.

`python3 tests/test_runtime_scheduler.py` (78 checks) covers the Prompt 10 standalone SDF Runtime Scheduler & Execution Planner prototype: deterministic SCHD1 scene construction and header/type packing; all six primitive SDF types; leaf-local primitive-list coverage; conservative 1-Lipschitz interval bounds and pruning classification; projected-error LOD selector thresholds/hysteresis/max cap; deterministic priority/dependency queue ordering, invalid work-item rejection, optional eviction and mandatory overflow deferral; priority plan catalog and budget planner high/low/exhausted/mid-budget semantics; temporal cache invalid/valid rules for scene, moving geometry, parameters, camera and malformed state; GLSL/SPIR-V compilation of all 14 kernels plus workgroup-size variants and C++ runner compilation; actual Vulkan baseline RGB-D output and bit-determinism; CPU versus GPU baseline depth agreement on sampled pixels; visibility/quality validation across all eight non-budget strategies; persistent exactness; active-compaction and wavefront queue-overflow inline fallback; wavefront per-type queue execution; temporal static reuse and rapid-camera invalidation; frame-budget mandatory transmission and deferral of optional queries; full budget-plan quality; smooth-camera LOD hysteresis suppression; workgroup-32 and persistent-pool output equivalence; malformed scene/unknown strategy rejection; existing production `sdfc render` regression and `.sdfc` compatibility; and committed results/cost-model/RESULTS.md/index/figures/report consistency (including required report author/URL/PDF metadata and no email).

`python3 tests/test_evolution.py` (82 checks) covers the Prompt 08 standalone neural structural evolution prototype: the 15-shape dataset and disjoint train/test splits; canonical typed SDF ASTs and compiled bounded DAGs; analytic-gradient finite-difference agreement; parameterized templates and local residuals; invalid/oversized/deep/malformed/adversarial candidate rejection; deterministic CRC32 EVO1 serialization/hash/dedup and corrupt-payload rejection; DAG cycle/node-count limits; structural and numerical mutation operators; safe AST crossover; Pareto dominance, NSGA-II sorting/crowding/selection and MAP-Elites archives; persistent JSON archive save/load and valid genome recovery; failure classification/policy/targeting/counterexamples; multi-fidelity promotion and exact query-savings accounting; offline neural training, save/load prediction equality and valid mutation/family proposals; diverse deterministic population initialization and transfer seed augmentation; fixed-seed evolution determinism and exact checkpoint/resume equivalence; multi-fidelity empirical savings; NSGA-II/MAP-Elites/hybrid search completion; transfer split invariants and geometry-scaled template adaptation; FLDD type-14 compatibility diagnostics and no-neural export contents; and the committed `assets/prototypes/evolution_results.json` schema, methods A-K, ablations, checks and figures.

## Latest automated run (reference environment: AMD RADV Rembrandt, Mesa 25.2.8)

`python3 tests/test_autonomous_research.py` (85 checks) covers the Prompt 11 standalone Autonomous SDF Research & Compression Intelligence prototype: catalogue provenance/counts and registry consistency; experiment schema/sample validation; deterministic 12-shape 8/4 dataset; malformed and incompatible candidate rejection; valid grid/analytic/residual-composition USIR evaluation, deterministic serialization and round-trip field equality; PathGuard isolation/no writes outside workspace; oracle cache physical-vs-logical accounting and budget enforcement; cancellation, checkpoint/resume with fresh-oracle history fallback, pre-cancelled token, malformed experiment rejection and failed-experiment archival; append-only archive duplicates/revisions/conflict/tamper integrity; deterministic SplitMix64 RNG, grammar enumeration, failure-hinted mutation, Pareto front/NSGA-II/objective vector, ridge and MLP utilities; failure-informed, Pareto, combined, neural-proposal and transfer strategy smoke/unit checks; actual Vulkan/SPIR-V CPU/GPU consistency and timing; promotion gate positive/negative/review/proposal paths and production inventory immutability; committed results/archive/figures/RESULTS.md/standalone report (author/URL on separate lines, pdfauthor, no email, >=16 sections)/unified-report metadata; and final production immutability.

`python3 tests/test_universal_geometry.py` (212 checks) covers the Prompt 12 isolated Universal Geometric Representation Discovery prototype: deterministic 14-shape dataset coverage/split integrity/reference normals; all 11 representation families (existing USIR SDF baseline, polynomial, rational, Fourier spectral, compact Wendland RBF, local Hermite, sparse octree, Bezier patches, structural CSG programs, hybrids and adaptive region selection) fit, finite fields/gradients vs finite differences, zero-set vs distance-field semantics, bounds, surface/normal error, serialization/deserialization round-trips and complete byte accounting; curvature/continuity/sign/topology metrics; fp16/int16 quantization and malformed-input rejection; implicit-to-mesh and mesh-to-field conversion audits plus fitted-model zero-set exports; automatic segmentation, adaptive planner candidate mixes and boundary residuals; Pareto utility, shared patch dictionary encoding and degree mismatch rejection; LOD ladders, transitions, topology and silhouette evidence; actual Vulkan/SPIR-V CPU/GPU consistency and RADV shader stats for polynomial, Hermite, structural, hybrid, patch ray-triangle and composite adaptive kernels; committed raw results, RESULTS.md, 15 figures, standalone report (author/URL on separate lines, pdfauthor, no email, >=15 sections)/unified-report integration, Prompt 11 artifact preservation and production immutability.

`python3 tests/test_universal_geometry_compiler.py` (172 checks) covers the Prompt 13 isolated Universal Geometry Compiler & Representation Interoperability prototype: deterministic 14-shape interoperability dataset coverage/splits and custom parametric-wave/mixed-smooth-sharp challenges; typed capability contracts, explicit quantity/semantics/guarantee results and CapabilityError rejection for surface-only field/topology/gradient/inside queries; analytic exact SDF/ray results, adapter serialization round-trips, gradients vs finite differences, bounds, NURBS orientation and fp16 precision lowering; conversion graph metadata/edge coverage, direct zero-step capability plans vs conversion-required plans with budget feasibility, exact analytic->structural and approximate field/patch conversions, surface->implicit conversion and explicit failure paths; comprehensive extraction and four-region hybrid sphere boundaries, mismatch failure detection, coverage/disjointness, composite ray/analytic consistency and hard/overlap/smoothstep reconciliation; five-layer IR, validated compiler passes (shared-storage/zero-residual/boundary folding, error propagation, precision specialization, unsupported-capability rejection), ten-stage pipeline and planner; validation-constrained automatic region selection with candidate archives/Pareto fronts; deterministic UGC1 serialization, shared payload dedup, partial load, unknown optional/mandatory features, CRC/header/section-hash corruption and major/minor version handling; actual Vulkan unified vs specialized execution with hit-mask/depth agreement, CPU sampled-ray consistency, repeat determinism and surface-overlay shaders; representation-specific LOD/precision; adversarial non-finite/negative-radius/malformed/empty inputs; committed ten-experiment raw JSON, 15 figures, RESULTS.md, standalone report (author/URL on separate lines, pdfauthor, no email, >=15 sections)/unified-report integration, Prompt 09/11/12 artifact preservation and production immutability.

`python3 tests/test_information_theory.py` (128 checks) covers the Prompt 14 isolated Geometry Compression at the Information-Theoretic Limit prototype: entropy estimators (Shannon plug-in/Miller-Madow/Chao-Shen/conditional/order-1/LZ proxy), canonical Huffman/static arithmetic/context-Huffman roundtrips and malformed streams, conditional parameter/C0-C2 bump packing bounds/scaling, covering/topological/spectral estimator distinctions, uniform/per-block/global-adaptive quantization error bounds, bit allocation targets/Lagrangian monotonicity/error-budget behavior, predictor transforms/inverses, grid/hierarchical/dictionary/bit-packed codec deterministic roundtrips and complete metadata accounting, ITG1 container malformed/corruption/hash rejection, high-precision reference geometry, distortion-vector/sign/topology/thin behavior, actual Vulkan/SPIR-V fp32/fp16/int8/int4 GPU execution/CPU consistency and repeat determinism, Pareto/rate-distortion helper validation, committed ten-experiment raw JSON/estimator categories/ablations, 15 figures, RESULTS.md, standalone report (author/URL/pdfauthor/no email/>=15 sections)/unified integration, prior Prompt 09/12/13 artifacts/tests and production immutability.

`python3 tests/test_procedural_discovery.py` (162 checks) covers the Prompt 15 isolated Universal Procedural Geometry Discovery & Synthesis prototype: typed hash-consed procedural DAG grammar with 53 registered operators and full semantic-suite coverage, explicit exact/conservative/approximate/generic-implicit/residual classes, deterministic PDG1/PDA1 serialization/roundtrip and malformed-stream/CRC/truncation/invalid-parameter rejection, primitive/CSG/transform/math/structural/local-residual semantics, hash-consing and commutative canonicalization, linear constant-folding/identity/transform-fusion/DCE optimization, bounded e-graph commutativity/associativity/idempotence/identity/fusion/constant/double-negation/smooth-zero rewrite extraction and equivalence, dataset split/protocol integrity, live primitive/rule and symbolic/recursive/hybrid discovery, synthetic symmetry/repetition folding verification, PDL1 cross-object skeleton library reconstruction/reuse/malformed rejection and primitive template snapping, offline neural training/normalized guidance/zero runtime neural weights, actual Vulkan/SPIR-V field and ray-march CPU/GPU agreement, committed 15-experiment raw JSON/invariants/NaN-free measurements/selection-rule and oracle checks, all 15 figures/WebP derivatives, standalone 18-section report (author/URL/pdfauthor/no email)/unified-report integration, prototype RESULTS.md/index/web integration, prior Prompt 09/12/13/14 artifacts unchanged and production immutability.

`python3 tests/test_geometry_evolution.py` (131 checks) covers the Prompt 16 isolated Universal Geometry Evolution & Self-Improving Representations ecosystem: 25-shape domain/split dataset integrity; 19 typed contract-bearing operations with input/output/semantics/accuracy/memory/complexity/CPU/GPU/serialization/compatibility fields and type/budget/parameter rejection; deterministic GEA1 CRC32/SHA-256 serialization, decode/reconstruction and malformed/tampered/truncated/version rejection across 13 model chains including blend composition; typed seed/mutation/crossover/canonicalization/novelty/structural features; constrained six-objective evaluation with caching/limits/violation and synthetic Pareto/crowding/hypervolume checks; offline neural proposal training with zero runtime neural weights; resource-budgeted evolution and diagnostics/counterexample mutation; knowledge archive and structured/ranked hypothesis fields; full-metric hypothesis evaluation; strict promotion-gate checks (GPU-disabled blocks, actual Vulkan differential path, never auto-approves/integrates, reference candidate pending human review); reusable algorithm-library export/reload; actual Vulkan/SPIR-V CPU/GPU agreement including the corrected RBF layout; committed E1-E15 raw JSON invariants/no-NaN/baselines/finalists/GPU rows/promotion gates/library; all 15 PNG figures and WebP derivatives, RESULTS.md, 19-section standalone report (author/URL/pdfauthor/no email), unified-report integration, prototype index/web integration, prior Prompt 09-15 artifact hashes and production immutability.

`python3 tests/test_matched_rendering.py` (67 checks) covers the isolated matched-cost GPU rendering benchmark and report: production-immutability guard; tool/shader/source/script presence; 256-frame protocol and five-camera metadata; finite/positive rabbit mesh/buffer/texture measurements and >5x hardware-texture speedup; mesh-vs-SDF PSNR/IoU and buffer-vs-texture agreement; 1.05M-triangle torus analytic-SDF speedup, 32 B vs 18.9 MB storage and resolution-dependent crossover ordering; 25 production codec context rows with explicit Material Lab shading caveat; RADV compiler stats and zero register spills; focused PNG figures and optimized WebP derivatives; standalone LaTeX report author/URL/pdfauthor/no-email metadata, section/topic coverage, embedded figures and PDF metadata; web public PDF copy consistency; unified section and technical-report integration; prototype index/web/Markdown integration (28 prototypes), Makefile target and documentation; and unchanged production inventory.

`python3 tests/run_tests.py` reported **245 passed, 0 failed** checks in the main suite, **20 passed, 0 failed** dedicated XDF checks (`tests/test_xdf.py`), **19 passed, 0 failed** Adaptive Compression 2.0 checks (`tests/test_adaptive2.py`), **22 passed, 0 failed** certification checks (`tests/test_certification.py`), **34 passed, 0 failed** structural checks (`tests/test_structure.py`), **34 passed, 0 failed** multi-resolution checks (`tests/test_multiresolution.py`), **82 passed, 0 failed** neural-structural-evolution checks (`tests/test_evolution.py`), **90 passed, 0 failed** universal-compiler checks (`tests/test_universal_compiler.py`), **78 passed, 0 failed** runtime-scheduler checks (`tests/test_runtime_scheduler.py`) and **85 passed, 0 failed** autonomous-research checks (`tests/test_autonomous_research.py`) **212 passed, 0 failed** universal-geometry checks (`tests/test_universal_geometry.py`), **172 passed, 0 failed** universal-geometry-compiler checks (`tests/test_universal_geometry_compiler.py`), **128 passed, 0 failed** information-theory checks (`tests/test_information_theory.py`), **162 passed, 0 failed** procedural-discovery checks (`tests/test_procedural_discovery.py`) **131 passed, 0 failed** geometry-evolution checks (`tests/test_geometry_evolution.py`) and **67 passed, 0 failed** matched-rendering checks (`tests/test_matched_rendering.py`) in the current full run (1581 checks total; shared-machine runtime varies with load), including all twenty-five algorithms, Adaptive 2.0 calibration/fallback/Pareto/grouping/dictionary/legacy-v1 checks, Prompt 05 certification/audit/topology/GPU/profile checks, the XDF paged runtime, continuous LOD field interpolation and MP4 export/selftest checks, neural-LOD-mimic, normal-aware and
Lipschitz-constrained Neural LOD Mimic compare/asset/import checks, glass 8+8 rendering, and a strict neutral/basic opacity regression (zero transmission rays and zero foreground background-leak against changing skies). Coverage includes: end-to-end compression, progressive LOD accuracy, asset-only validation/render,
format integrity/versioning and v1.1–v1.6 compatibility, all core/recursive/self-optimizing/symbol
debug modes, manual/auto/ortho/distance LOD selection, runtime selftest for hybrid/recursive/
self-optimizing/symbol (override, evaluation LOD, hysteresis, temporal transitions with ray-march
stability, roundtrip), collision query precision, symmetric folded compression and repetition
detection, presets/FP16/unsatisfiable thresholds, progressive LOD cap, benchmark reporting,
ten-algorithm comparison benchmark/JSON/images/rendering sensitivity/bounds/transitions/traversal/
bandwidth metrics, runtime agreement across algorithms, auto-LOD selection, FLDD corruption rejection,
narrow-band far-field proxy and wavelet dilation quality, reflection/shadow ray path, seven recursive
synthetic SDF cases, seven self-optimizing synthetic cases, eleven symbol synthetic geometry classes
plus memory/node budgets/quantization/entropy/determinism/empty-capacity/mixed toggles/merge/
compatibility/corruption tests, interactive editor single and split-view comparison smoke launches,
and the Photosphere & Material Lab suite: miss-ray procedural sky modes (photosphere/deep-space/
gradient/solid), environment toggle/determinism/control differences, all 13 material presets
rendering distinct finite images, query/asset invariance under render settings, custom physical/
emission parameter edits, glass reflection/transmission toggles, water IOR/absorption, bounded
secondary-step refraction/fallback termination, refraction steps 0/1/2..8 progression, high-IOR
TIR bounce accounting and open-field safety, multi-bounce reflection controls for glass/metal
(including 0=environment-only and alias), uniform/height/slope/curvature/noise mixer determinism and
thresholds, preserved debug output, unchanged geometric LOD selection, secondary-ray/material
counters, and interactive `view` initial lab/A-B comparison settings. Lab performance measurements and CLI flags are documented in
`docs/PHOTOSPHERE_MATERIAL_LAB.md` and the design/implementation report.
Regenerate figures/report with `docs/report/generate_figures.py` and `docs/report/generate_report.py`.

## Multi-codec and adaptive test coverage (v1.5)

The suite exercises the registry-backed codecs and adaptive hierarchy in addition to the full
legacy regression set:

* Each new codec (`predictive`, `block_transform`, `gpu_texture`, `lifting_wavelet`,
  `tensor_train`, `adaptive`) compresses the synthetic/rabbit inputs, serializes a v1.5 `.sdfc`
  asset with typed `FLDD` and `CDEC`, reloads deterministically, passes runtime query/render/
  selftest checks and exposes codec metadata in `info` and `compare` JSON/report.
* FLDD structural validation rejects corrupted/truncated headers, descriptor ranges, non-finite
  step/bounds, invalid masks/offsets and bad CRC with descriptive errors; old v1.1–v1.4 assets
  load without `CDEC` and remain byte-compatible in `META`.
* Encoder/decoder consistency checks cover predictive predictor/quantization/layer and zlib
  separation; DCT/Haar/lifting forward-inverse, sparse selection and layer progression; BC4
  palette/decode/format fallback and capability metadata; CDF 5/3, CDF 9/7 and Haar lifting
  boundaries/reconstruction; TT rank/LOD quantization and direct vs cache runtime; and
  predictive/block/lifting/TT runtime cache agreement with GPU validation.
* Adaptive checks cover candidate fitting across enabled families, Pareto frontiers, bottom-up
  hierarchy optimization, shared dictionary training/usage pruning/byte amortization, error-target
  and budget-limited/depth-limited/fallback status accounting, mixed-codec dispatch, deterministic
  FLDD/OCTREE output, boundary continuity across cross-depth faces, conservative classification/
  bounds, and debug visualization modes 36–41 (and neural 42–48) in the editor/CLI.
* The comparison report/JSON includes all twenty-five algorithms and per-codec disk/runtime,
  descriptor/payload, texture/format, tensor-rank and adaptive region/candidate/codec-family
  statistics. Interactive split/wipe comparison and editor smokes cover assets produced by the
  new codecs.
* Visual results index: `docs/RESULTS.md` (generated by `scripts/generate_results_page.py`)
  embeds the full all-algorithm comparison table, every basic/glass render, difference map,
  auto-LOD map, all 98 per-LOD levels in basic, difference-map and glass 8+8 views (394 images),
  and the 50 continuous LOD interpolation ping-pong MP4 loops (25 Basic material + 25 Glass 8+8) with timeline/fps/clip/size metadata directly on GitHub.
* Per-image cost metrics: `scripts/generate_image_metrics.py` derives render-time/FLOPs estimates
  from `assets/algorithms/comparison.json` into `assets/algorithms/image_metrics.json`; the web
  asset sync, report gallery and results index all consume that file.
* Unified paper: `docs/report/technical_report.tex` (with integrated specialist section sources in
  `docs/report/unified/`) and the generated `docs/report/algorithm_lod_gallery.tex` (from
  `scripts/generate_report_gallery.py`) build the single `docs/report/technical_report.pdf` via
  `scripts/build_consolidated_report.sh`. The paper has one title, abstract, table of contents and
  bibliography, a conventional structure (introduction, related work, theory, system, codec methods,
  rendering/interactive system, experimental methodology, results, discussion, conclusion,
  appendices), the continuous LOD interpolation section, storyboards (including the skeleton-overlay
  codec) and 50-clip table, all 394 individual gallery images (all results for all 25 algorithms and
  all 98 exported LODs in basic, difference-map and glass 8+8 views, plus 25 auto-LOD maps), and all
  specialist design/benchmark studies integrated as internal sections.
* Advanced optimization reports/artifacts (integrated into `docs/report/technical_report.pdf`):
  source `docs/neural_evolution_advanced_optimization.tex`, `docs/neural_evolution_advanced_benchmark.md/.json`, `docs/ADVANCED_OPTIMIZATION.md` and
  `tools/neural_sdf_trainer/tests/test_advanced.py` (23 tests covering optimizers,
  multi-objective/Q-D algorithms, mutation bandits, neural architectures, active learning,
  multi-fidelity, quantization/LOD/topology, checkpoints and deterministic continuation).
