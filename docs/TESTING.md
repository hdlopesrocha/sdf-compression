# Testing

Run the complete suite from the repository root:

```bash
make test
# equivalent to: make app shaders && python3 tests/run_tests.py
```

The suite builds/runs the real CLI and checks:

1. End-to-end compression of `rabbit.obj` produces a 5-LOD asset, measured per-LOD surface RMS
   decreases with LOD, finest topology IoU > 0.95 and a markdown report is written.
2. The saved `.sdfc` asset is copied to an empty directory (no OBJ) and still validates with
   embedded reference data and renders a PNG through the GPU runtime.
3. File format integrity: corrupted payload rejected by CRC32; newer major version rejected with a
   clear message; newer minor version accepted.
4. All 12 core debug visualization modes render non-trivial images; modes 4/5 and reference-difference
   mode differ as expected. Recursive debug modes 13–17 and self-optimizing debug modes 13–22
   (representation family, parent/child, spectral/wavelet distribution, certified vs empirical
   bounds, fallback, candidate/Pareto count, shared/transform reuse, optimization decision,
   estimated evaluation cost, per-region memory) are exercised, including a fallback difference.
5. Runtime LOD selection: manual global LOD (LOD 0 has zero residual accesses; highest LOD uses
   residuals), screen-space target error, camera distance, orthographic camera and distance fallback
   all change selected LOD distribution appropriately.
6. `sdfc selftest <asset>`: manual LOD, per-region override lock/release, evaluation LOD
   independence, hysteresis near a threshold, temporal transitions to completion, ray-march
   stability during blending, and save/load roundtrip.
7. Collision/physics field queries change with residual term budget at fixed geometric LOD.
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
13. Multi-algorithm comparison (`sdfc compare`): all nine algorithms including the uncompressed
    `none` baseline produce assets, JSON, Markdown report, per-algorithm renders, reference-difference
    maps and LOD maps; every compressed representation is smaller than the uncompressed grid;
    wavelet/recursive/self-optimizing have 5 LODs; `deflate16` stored payload is smaller than its inflated runtime field;
    all assets reload with algorithm metadata; near-surface and far-field queries agree across
    runtime evaluators; manual LOD0 vs finest renders differ for hybrid, wavelet and recursive;
    wavelet and recursive auto-LOD respond to target pixel error; corrupted field chunks fail
    checksum validation. Recursive comparisons verify certified vs empirical bounds, transitions,
    traversal/evaluation/bandwidth metrics, bounds/resolution/distance sections and LOD images.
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

The load path also validates expression-chain structure and self-optimizing FLDD payload ids, counts,
coefficient ranges, steps, bounds, transforms, hierarchy relationships and expression consistency.
The optimized raymarch shaders, recursive field evaluator and self-optimizing field evaluator are
exercised by all render, query, validation, comparison, and selftest checks above.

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
  repeated primitives.
* **Complex irregular surface**: `rabbit.obj` full pipeline and benchmarks across viewports and
  camera distances.

## Runtime selftest details

`sdfc selftest <asset.sdfc>` prints PASS/FAIL lines and exits non-zero on failure. It uses the same
GPU runtime as the renderer/editor (no CPU reimplementation).

## Latest automated run (reference environment: AMD RADV Rembrandt, Mesa 25.2.8)

`python3 tests/run_tests.py` reports **125 passed, 0 failed** checks (shared-machine runtime varies
with load), covering: end-to-end compression, progressive LOD accuracy, asset-only validation/render,
format integrity/versioning and v1.1 compatibility, all core and recursive debug modes,
manual/auto/ortho/distance LOD selection, runtime selftest for hybrid/recursive/self-optimizing (override,
evaluation LOD, hysteresis, temporal transitions with ray-march stability, roundtrip), collision
query precision, symmetric folded compression and repetition detection, presets/FP16/unsatisfiable
thresholds, progressive LOD cap, benchmark reporting, eight-algorithm comparison benchmark/JSON/
images/rendering sensitivity/bounds/transitions/traversal/bandwidth metrics, runtime agreement across
algorithms, wavelet and recursive auto-LOD selection, FLDD corruption rejection, narrow-band
far-field proxy and wavelet dilation quality, reflection/shadow ray path, seven recursive synthetic
SDF cases plus seven self-optimizing synthetic cases with continuity/classification-safety/bounds/
sharing/quantization/memory/node-budget/back-compat/corruption tests, and the interactive editor
single and split-view comparison smoke launches. Regenerate figures/report with
`docs/report/generate_figures.py` and `docs/report/generate_report.py`.
