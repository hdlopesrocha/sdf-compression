# LOD-Aware Hierarchical SDF Compression System

A GPU-accelerated C++20 / Vulkan framework that converts a triangle mesh (default benchmark:
`rabbit.obj`, the Stanford bunny) into a compact, **executable hierarchical signed distance field**
that is ray-marched directly on the GPU without reconstructing the mesh. It implements and compares
**eight SDF compression algorithms** (including a no-compression baseline), each measured by the same
GPU validation pipeline and available for **real-time side-by-side comparison** in the interactive
editor. A LaTeX technical report with literature citations, public-domain figures, and measured
results is provided in [`docs/report/technical_report.pdf`](docs/report/technical_report.pdf)
(source [`docs/report/technical_report.tex`](docs/report/technical_report.tex)). The initial design
report for the recursive representation is in
[`docs/report/recursive_design_report.pdf`](docs/report/recursive_design_report.pdf).

LOD is built into the compressed representation:

* **LOD 0** is a genuine analytical SDF expression graph (shared primitive dictionary, transforms,
  boolean and smooth operations, symmetry/repetition folding) — not a voxel grid.
* **Higher LODs** add progressive, sparse, continuous local residual corrections stored on an
  adaptive octree. LODs are cumulative levels of detail, mapped onto octree depth thresholds.
* **Per-region LOD selection** runs on the GPU each frame using screen-space projection error,
  hysteresis, an optional distance fallback, transitions, and manual/per-region overrides.
* **Geometric LOD and Evaluation LOD are independent**. Evaluation quality controls (residual term
  budget, reduced precision, step/epsilon/max-step settings, adaptive sampling effort and
  conservative near-hit fallback) are configured separately for primary, secondary, reflection,
  refraction, shadow, collision and physics queries.

## Build

Requirements: Linux, `g++` (C++20), `make`, `glslc` (shaderc/glslang), Vulkan loader + headers,
GLFW3, zlib (`zlib1g-dev`), X11/Wayland (for the interactive editor), `stb_image_write.h` (system
`stb` package), Python 3 + numpy + Pillow for the automated test suite, and (for regenerating the
report figures) matplotlib + a LaTeX distribution with BibTeX.

```bash
make -j6              # compiles SPIR-V shaders and build/sdfc (CLI + editor)
make shaders          # shaders only
make test             # builds then runs tests/run_tests.py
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

# 2) Inspect the asset (no OBJ needed)
./build/sdfc info rabbit.sdfc

# 3) Validate the asset independently of the mesh (reference data embedded above)
./build/sdfc validate rabbit.sdfc --topology

# 4) Headless rendering with the compressed GPU evaluator (no OBJ needed)
./build/sdfc render --asset rabbit.sdfc --out render.png \
    --width 800 --height 600 --debug 1 --lod auto --target-px 1.0 --eval-effort 2
./build/sdfc render --asset rabbit.sdfc --out lod4.png \
    --debug 5 --lod manual --manual-lod 4 --eval-effort 1   # LOD colour map

# 5) Runtime selftest (manual LOD, overrides, hysteresis, transitions, eval LOD, roundtrip)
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

# 9) Regenerate the LaTeX technical report (figures + tables + PDF)
python3 docs/report/generate_figures.py
python3 docs/report/generate_report.py
cd docs/report && pdflatex technical_report && bibtex technical_report && \
    pdflatex technical_report && pdflatex technical_report
```

## Compression algorithms (selectable with `--algorithm`)

| Algorithm | Representation | LODs | Core payload | Ratio vs 128³ grid | Surface RMS | Surface max | Normal mean | Ray ms (finest) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | Uncompressed dense FP32 grid (no compression baseline) | 1 | 8193.1 KB | 1.00× | 0.000300 | 0.004590 | 4.47° | 2.11 |
| `uniform16` | Dense FP16 grid, trilinear lookup | 1 | 4097.1 KB | 2.00× | 0.000300 | 0.004590 | 4.47° | 2.10 |
| `deflate16` | FP16 grid + zlib/DEFLATE on disk, inflated at load | 1 | 3182.5 KB | 2.57× | 0.000300 | 0.004590 | 4.47° | 2.06 |
| `narrowband` | Sparse 8³-cell FP16 bricks in ±0.10 band + 32³ far-field proxy + sign bits | 1 | 2337.1 KB | 3.51× | 0.000300 | 0.004590 | 4.47° | 3.34 |
| `wavelet` | Sparse 3D Haar/WHT with 26-neighbour detail dilation, bitsets + prefix ranks, int8 details | 5 | 1911.1 KB | 4.29× | 0.001057 | 0.006452 | 5.35° | 24.77 |
| `recursive` | Recursive parent-predicted octree of quantized local polynomial/spectral/root-expression models with smooth blending and certified bounds | 5 | 3573.2 KB | 2.29× | 0.001164 | 0.006015 | 10.75° | 52.78 |
| `analytical` | Shared primitive dictionary + CSG expression graph | 1 | 2.5 KB | 3294.82× | 0.028705 | 0.123166 | 42.60° | 11.94 |
| `hybrid` | Analytical CSG base + adaptive octree trilinear residuals | 5 | 6753.2 KB | 1.21× | 0.001511 | 0.013071 | 9.13° | 13.63 |

Measurements: Stanford bunny, balanced preset, 12,000 validation samples, AMD Radeon (RADV
Rembrandt), 640×480 primary rays, camera distance 2.2, finest LOD. See
[`docs/ALGORITHM_BENCHMARK.md`](docs/ALGORITHM_BENCHMARK.md),
[`docs/ALGORITHMS.md`](docs/ALGORITHMS.md), [`assets/algorithms/comparison.json`](assets/algorithms/comparison.json),
and the technical report for full tables, LOD progression, difference maps, and honest limitations
(`analytical` fails thresholds; `narrowband` uses a 32³ conservative far-field proxy that cuts
volume SDF RMS from 0.1906 to 0.0201; `wavelet` uses 26-neighbour detail dilation to reduce normal
error from 16.34° to 5.35°; `recursive` reaches five LODs with 2.29× grid reduction, smooth
parent-child blending, certified conservative classification/bounds and hard memory budgets, with
looser certified bounds and slower traversal; `hybrid` meets measured thresholds but reports the
conservative refinement target as not met). Runtime timings on the shared benchmark machine vary
with external load; recursive ray time includes near-hit finest fallback and multi-child blending.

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
 -> GPU per-leaf / per-LOD conservative error bounds + bottom-up aggregation
 -> GPU validation (geometry, normals, topology, transition blending)
 -> versioned compact .sdfc serialization
 -> GPU runtime: LOD selection + activation + octree/expression/residual evaluator + ray marcher
```

See `docs/ARCHITECTURE.md` for details, `docs/FORMAT.md` for the binary format,
`docs/ALGORITHMS.md` for the algorithm survey and comparison, `docs/ALGORITHM_BENCHMARK.md` for
per-algorithm benchmarks, `docs/BENCHMARK.md` for the hybrid/LOD benchmark,
`docs/COMPRESSION_REPORT.md` for the generated hybrid asset report,
`docs/TESTING.md` / `docs/PHASES.md` for test coverage and phase status, and
`docs/report/technical_report.pdf` for the full LaTeX technical report with citations,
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

## Runtime evaluator

* Compute shader `lod_select.comp`: screen-space error
  `err * viewportHeight / (2 * distance * tan(fov/2))` (perspective) or
  `err * viewportHeight / orthoHeight` (orthographic), lowest satisfying LOD, min/max clamps,
  manual global LOD, distance fallback, hysteresis (separate refine/coarsen thresholds), per-node
  overrides along ancestor paths, temporal transitions.
* Compute shader `lod_activate.comp`: per-node residual activation weights (progressive activation
  for transitions, uniform per node).
* Compute shader `raymarch.comp`: sphere tracing with expression graph, octree traversal,
  weighted residual composition, recursive FLDD model tree traversal with smooth blending,
  evaluation term/precision budget, near-hit full evaluation/finer fallback, normals, shadow and
  reflection rays using their own operation configs, picking buffer, runtime counters and 17 debug
  visualization modes.
* `field_query.comp` / `GpuRuntime::evaluateQueries`: arbitrary SDF / inside-outside queries using
  the collision or physics evaluation configs.

## Debug visualization modes

1 normal shaded SDF · 2 analytical primitive base (LOD 0 for recursive) · 3 octree wireframe overlay
· 4 octree depth · 5 LOD index · 6 per-region empirical approximation error · 7 residual/correction
magnitude · 8 primitive/coefficient count per region · 9 screen-space error · 10 symmetry /
repetition · 11 reference vs compressed difference (uses embedded or supplied reference grid;
unavailable regions shown as a magenta pattern) · 12 LOD transition highlight · 13 recursive model
type · 14 parent vs child contribution · 15 local spectral distribution · 16 conservative certified
bounds · 17 uncertain-hit fallback.

## Interactive LOD editor

`./build/sdfc view --asset rabbit.sdfc` opens a GLFW/Vulkan/ImGui editor with:

* Global LOD controls (auto / manual / distance, min/max LOD, target pixel error, hysteresis,
  transition duration, transitions toggle gated by validated safety, ortho camera, symmetry toggle).
* Evaluation LOD controls per operation (residual terms, reduced precision, max steps, step scale,
  epsilon, sampling effort, conservative near-hit fallback).
* Recursive algorithm controls: geometric error target, max depth/LODs, residual/spectral coefficient
  budgets, parent prediction strength, subdivision threshold, blend delta, 8/16/32-bit quantization,
  memory budget, basis enable toggles, and analytical-root candidate toggle.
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
  expression graph.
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

## Notes and limitations

* Conservative per-leaf error bounds for hybrid are sampled maxima over the leaf lattice multiplied
  by a 1.40 safety margin; recursive models instead store a valid Lipschitz+covering upper bound
  computed from local lattice error, reference-grid Lipschitz bound and accumulated model Lipschitz
  path (the expression-root candidate is explicitly empirical-only). Recursive certified bounds are
  valid but intentionally loose; they are validated against mesh samples, reported separately from
  empirical errors/RMS, and the threshold report explicitly says `conservative refinement target NOT
  met` when they exceed the target.
* Recursive construction is CPU-side over the downloaded GPU reference grid (reference BVH/SDF,
  spectral analysis, validation, LOD selection, primitive discovery and runtime remain GPU compute).
  Smooth multi-child blending near node midplanes and near-hit finest fallback make recursive
  ray-marching slower than hybrid/wavelet on the integrated test GPU; model evaluation and
  traversal counts/estimated bandwidth are reported in `sdfc compare`.
* Topology validation uses a sampled 48³ occupancy grid with GPU connected-component labelling
  (144 iterations); component counts on very thin features can depend on that sampling resolution.
* The interactive editor renders `rabbit.obj`-scale assets at interactive rates on the test GPU
  (RADV) with primary rays only; enabling shadows/reflections (sampling effort ≥2/3) is slower.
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
