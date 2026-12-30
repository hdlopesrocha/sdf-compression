# Execution-Aware SDF Compression — Research and Design

Status: research/design report against repository HEAD `0306aa5` (2026-12-27).
No codec behaviour, serialized format or benchmark data was changed for that study.
The production implementation of this design is now available as the `xdf` codec
(FLDD evaluator type 15, format v1.7); see `docs/report/xdf_gpu_runtime.pdf` and
`docs/FORMAT.md` for measured results and the serialized paged layout. The follow-on
Adaptive Compression 2.0 evolution of the `adaptive` codec (FLDD type 13 v2) implements
Vulkan-calibrated costs, regional features, complete 10-objective Pareto records, bounded
global beam optimization, homogeneous execution pages, safety certificates and LOD-aware
schedules; see `docs/report/adaptive_compression_2.pdf`, `docs/FORMAT.md` and
`assets/calibration/current.json`.

The goal is a compressed representation that is **compact to store, cheap to execute, cache-friendly,
predictable in cost, progressively refinable, and accurate around the zero isosurface**. This report
first verifies what the current implementation actually does and measures, then diagnoses why compact
representations are currently slow, and finally specifies an execution-aware architecture and an
evaluation plan that can be implemented incrementally on top of the existing framework.

---

## 1. Inspection summary: what exists at this HEAD

### 1.1 Codecs and registry

All 24 algorithms are resolved through `CodecRegistry` (`src/compression/Codec.hpp`,
`src/compression/CodecRegistry.cpp`). Existing representations use a 16-word `FLDD` header with
evaluator types `1..14`; `FLDD` type `0` is the legacy expression/octree path used by `hybrid` (and an
empty payload is used for `analytical`). The evaluator families currently present are:

| Evaluator type | Codec(s) | Runtime payload / execution shape |
|---:|---|---|
| 0 | `hybrid`, `analytical` | `EXPR` graph + `OCTREE`/residual records; analytic chain + up to 12 visited tree nodes |
| 1, 2 | `none`, `uniform16`, `deflate16` | dense 128³ FP32 / FP16 grid; trilinear sample |
| 3 | `narrowband` | sparse 8³ bricks (9³ FP16 corners) + sign bits + 32³ far-field proxy |
| 4 | `wavelet` | sparse Haar/WHT detail cells, bitmask + prefix ranks + packed int8 coefficients |
| 5 | `recursive` | parent-predicted local polynomial/spectral/expression models; 8-word descriptors, shared pool |
| 6 | `self_optimizing` | per-region models (polynomial/spectral/wavelet/primitive/composed/expression); 10-word descriptors |
| 7 | `symbol` | shared learned symbol dictionary + sparse cosine residuals + fallbacks; 12-word descriptors |
| 8–12 | `predictive`, `block_transform`, `gpu_texture`, `lifting_wavelet`, `tensor_train` | block codecs; except direct BC4, they reconstruct per-LOD FP16 grids into runtime caches |
| 13 | `adaptive` | mixed per-region codecs (analytical/hybrid/recursive/predictive/DCT/BC4/lifting/symbol/TT/direct); 16-word descriptors |
| 14 | `neural_evolutionary` + six neural-LOD-mimic variants | postfix instruction trees over primitives/composites/polynomial residuals; 12-word descriptors, 4-word instructions, dictionary and parameter pool |

`AlgorithmData` has two distinct word arrays (`src/compression/Representation.hpp:207-226`):

* `diskWords` — compact serialized payload when it differs from the runtime layout (block/adaptive
  codecs, plus zlib stream for `deflate16`); written into the `FLDD` section.
* `gpuWords` — the random-access GPU payload reconstructed deterministically on load
  (`prepare*Runtime` functions) and uploaded as one device-local storage buffer (`algBuf`).

The distinction is real but does **not** guarantee a compact GPU footprint: several “compact disk”
codecs expand into dense per-LOD FP16 grids before upload (section 3.1).

Serialization is format v1.6 (`docs/FORMAT.md`): 20-byte header, section folder (`INFO`, `EXPR`,
`OCTREE`, `BOUNDS`, `META`, `VALID`, optional `REFSURF`/`REFGRID`, `FLDD`, `CDEC`, `END!`), CRC32 and
version validation; the loader reconstructs derived fields and validates all payload layouts.
`packAlgWordsForAsset` (`src/compression/Algorithms.cpp:41-52`) uploads `gpuWords` when present and
else `diskWords`; type-14 payloads are lowered on load into runtime words.

### 1.2 Runtime pipeline

`GpuRuntime::loadAsset` (`src/runtime/Runtime.cpp:46-109`) creates device-local buffers for expression
definitions/instances/ops, `GpuNode` records (48 bytes), residual records (32 bytes), per-node/LOD
error bounds, LOD state, activation, and the algorithm payload. `renderFrame` runs, per frame:

1. `lod_select.comp` — per leaf, choose `selectedLod` from error bound and pixel-error target with
   hysteresis; transitions/continuous interpolation update `prevLod`/`transition`.
2. `lod_activate.comp` — compute per-node activation weights.
3. `raymarch.comp` — one shader binary contains **all** evaluators (`raymarch.comp:20-25` includes
   `recursive_field.glsl`, `self_opt_field.glsl`, `symbol_field.glsl`, `adaptive_field.glsl`,
   `neural_field.glsl` plus `alg_field.glsl`/`block_field.glsl`), dispatched by `gAlg[0]`.
4. `field_query.comp` — same evaluators for collision/physics/editor queries.

`marchRay` (`shaders/raymarch.comp:172-295`) evaluates `evalField` once per march step. At a candidate
hit (`d < eps`) it may re-evaluate the full field / finest hierarchy according to `terms`,
`reducedPrecision`, recursive/internal-node heuristics, and conservative bounds. `evalNormal`
(`shaders/raymarch.comp:297-318`) then performs **four full field evaluations** at tetrahedral offsets
with fixed world epsilon `0.03`, full terms and no reduced precision. Normals, shadows, reflections
and refraction re-enter the same evaluator; per-operation configs live in `EvalQualityConfig`
(`src/core/Config.hpp:106-125`).

### 1.3 Adaptive construction, objective and Pareto selection

`AdaptiveBuilder.cpp` fits per-region candidates from ten codec families (analytical, hybrid,
recursive, predictive, block transform, BC4 texture, lifting wavelet, symbol, tensor train, direct
fallback) on a 4³ lattice plus interior cell-center probes.

* Each model records weighted RMS/max, empirical max/RMS, boundary error, normal error, estimated
  local Lipschitz, certified bound, disk/runtime payload bytes, and a hand-assigned `evalCost`
  (e.g. hybrid `8`, recursive `10`, DCT `8 + 0.9K`, TT `10 + 2*r1*r2`; `AdaptiveBuilder.cpp:876-1336`).
* Per-node Pareto domination uses five local axes: empirical max, `64 + payloadDiskBytes`,
  `evalCost`, `64 + payloadRuntimeBytes`, boundary error (`AdaptiveBuilder.cpp:1403-1427`). The
  frontier is only counted (`paretoCount`), not transported to the global stage.
* Objective is a weighted scalar sum of error/disk/runtime/eval/boundary with normalised weights
  (`AdaptiveBuilder.cpp:718-730, 1454-1464`): `E + ...`, disk bytes `/65536`, runtime bytes `/65536`,
  `evalCost / 100`; presets change weights only.
* Global hierarchy optimization is a bounded bottom-up DP comparing a locked internal coarse model
  with the sum of optimized children (`AdaptiveBuilder.cpp:1672-1760`); dictionary usage is pruned and
  re-run three times. No measured GPU cost enters the optimisation. `evalCost` is never calibrated
  against hardware timings.

`SelfOptimizingBuilder`, `SymbolBuilder`, `RecursiveBuilder` and the type-14 neural codecs similarly
store empirical error and a separate, much looser “Lipschitz + covering” certified bound; adaptive
and symbol layouts are documented in `docs/FORMAT.md` sections 5–7.

### 1.4 Expression / hierarchical payload costs in the shader

Source checks identify several execution-relevant structural facts:

* Adaptive and neural traversal evaluate a node by walking **ancestors** from the current node back
  to the root when evaluating that node. `adaptiveNodeAbsoluteValue`
  (`shaders/common/adaptive_field.glsl`) builds `path[]` and calls `adaptiveModelRaw` for every
  ancestor along the chain; `neuralModelValue` (`shaders/common/neural_field.glsl`) loops up to 16
  ancestor descriptors and evaluates instruction trees along the way. The outer traversal also
  visits nodes; this makes work roughly `O(visited nodes × depth)` rather than `O(visited nodes)`.
* `adaptiveDescriptorIsRelative` and the model switch dispatch up to ten codec families inside the
  inner loop. `recursive_field.glsl`, `self_opt_field.glsl`, `symbol_field.glsl` and
  `neural_field.glsl` use per-thread shared-memory stacks (`kRecStack = 16`, 64 threads). All
  families coexist in the same compiled shader, increasing register pressure and branch paths.
* Spectral and symbol cosine evaluators call `cos()` three times per evaluation and loop over
  modes/coefficients (`adaptive_field.glsl:81-84`, `recursive_field.glsl:80-99`,
  `symbol_field.glsl:93-95,127-129`, `self_opt_field.glsl:156-159`).
* Ray-march bounds for types `6/7/13/14` are checked against `lastCert < 0 || lastCert > 0.05 ||
  lastCert > 8*lastErr + 2e-4` (`raymarch.comp:210-212`). When bounds are loose, steps use empirical
  margins and hits trigger full-quality fallback; type `5` uses a separate conservative 0.85 step and
  internal-node fallback path.

### 1.5 Benchmark definitions and gaps found in source

`cmdCompare` (`src/app/main.cpp:1796-2300`) runs all codecs on the rabbit, validates against 12,000
surface samples, renders 640×480 at camera distance 2.2 with primary rays only (sampling effort 1),
finest LOD, and separately auto-LOD at 480×360 target 1 px and glass 8+8 profiles.
`assets/algorithms/comparison.json` is the authoritative published measurement set for this HEAD;
`docs/ALGORITHM_BENCHMARK.md` and `docs/RESULTS.md` are generated from it.

Important measurement caveats verified in code:

1. `gpuAssetBuffersBytes` (`GpuRuntime::gpuAssetMemoryBytes`) sums allocated representation buffers
   and runtime state, **excluding render targets and optional reference grid**, and includes the
   runtime cache expansion (section 3.1). `runtimeFieldBytes` is the algorithm payload accounting
   and can exclude expression/octree buffers for legacy codecs, so compare `gpuAssetBuffersBytes`
   for real per-asset GPU memory.
2. `avgSteps` counts march loop iterations over all pixels; `avgTraversalSteps` and
   `avgCorrectionEvals` increment inside `evalField`, including fallback evaluations because
   `r.octSteps`/`r.resAcc` are passed into the fallback call. **`evalNormal` passes local `acc`/`oct`
   counters instead of `r.resAcc`/`r.octSteps`**, so its four full field evaluations are missing
   from both counters. The `fieldEvalsPerPixel` estimate in `image_metrics.json` does include
   `4*hitRate + hitRate*fallbackHitFrac`, but the runtime traversal/correction counters do not.
3. `estTrafficMB` is a heuristic formula (`avgTraversalSteps*48 + avgCorrectionEvals*bytesPerModel`,
   with `bytesPerModel` defaulting to 32 B for type 13 rather than its 64 B descriptor, and without
   normal/shadow/reflection traffic or cache effects). It is a relative proxy, not a bandwidth
   counter.
4. `compressSec` is end-to-end wall time for build + validation (+ artifact import/training for
   neural models); the compare JSON does not expose build-vs-validation phase split even though
   `META` stores some stage times. Runtime rendering is measured separately with GPU timestamps
   (3 batches of 5 frames, best batch, warm).
5. All baseline timings are on RADV Rembrandt (`AMD Radeon Graphics (RADV REMBRANDT)`) on one
   scene/camera; no cross-vendor or cold-cache measurement is recorded.

---

## 2. Baseline at this HEAD

Source: `assets/algorithms/comparison.json` (`source: rabbit.obj`, uncompressed 128³ FP32 grid =
8,388,608 B = 8192 KiB; 24 algorithms). “Build s” is `compressSec`; “finest ms” is the GPU-timestamp
ray march at 640×480, finest LOD, primary only; “auto ms” is 480×360 target 1 px; “glass” is the
glass 8+8 render profile.

### 2.1 Storage, GPU memory and build time

| Algorithm | Core KB | ×grid | Stored field KB | Runtime field KB | Runtime / stored | GPU asset MB | Build s | LODs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 8193.1 | 1.00× | 8192.1 | 8192.1 | 1.00× | 8.00 | 1.23 | 1 |
| `uniform16` | 4097.1 | 2.00× | 4096.1 | 4096.1 | 1.00× | 4.00 | 1.13 | 1 |
| `deflate16` | 3182.5 | 2.57× | 3181.5 | 4096.1 | 1.29× | 4.00 | 1.31 | 1 |
| `narrowband` | 2337.1 | 3.51× | 2336.1 | 2336.1 | 1.00× | 2.28 | 1.17 | 1 |
| `wavelet` | 1911.1 | 4.29× | 1910.1 | 1910.1 | 1.00× | 1.87 | 1.33 | 5 |
| `recursive` | 3573.2 | 2.29× | 1235.6 | 1235.6 | 1.00× | 3.66 | 5.67 | 5 |
| `self_optimizing` | 4070.8 | 2.01× | 1691.5 | 1691.5 | 1.00× | 4.15 | 12.73 | 5 |
| `symbol` | 650.9 | 12.58× | 350.0 | 435.1 | 1.24× | 0.74 | 4.59 | 5 |
| `analytical` | 2.5 | 3294.82× | 0.0 | 0.0 | 0.00× | 0.00 | 1.12 | 1 |
| `hybrid` | 6753.2 | 1.21× | 0.0 | 0.0 | 0.00× | 6.94 | 1.61 | 5 |
| `predictive` | 3256.6 | 2.52× | 3255.5 | 8192.1 | 2.52× | 8.00 | 2.76 | 2 |
| `block_transform` | 505.4 | 16.21× | 504.3 | 12288.1 | 24.37× | 12.00 | 3.78 | 3 |
| `gpu_texture` | 1025.1 | 7.99× | 1024.1 | 1024.1 | 1.00× | 1.00 | 1.61 | 1 |
| `lifting_wavelet` | 584.2 | 14.02× | 583.1 | 12288.1 | 21.07× | 12.00 | 6.95 | 3 |
| `tensor_train` | 579.7 | 14.13× | 578.6 | 8192.1 | 14.16× | 8.00 | 1.85 | 2 |
| `adaptive` | 1239.0 | 6.61× | 719.5 | 1027.9 | 1.43× | 1.55 | 20.37 | 5 |
| `neural_evolutionary` | 471.6 | 17.37× | 229.9 | 229.9 | 1.00× | 0.47 | 15.87 | 6 |
| `neural_lod_mimic` | 345.1 | 23.74× | 168.0 | 168.0 | 1.00× | 0.35 | 10.16 | 6 |
| `neural_lod_mimic_normal` | 345.1 | 23.74× | 168.0 | 168.0 | 1.00× | 0.35 | 37.80 | 6 |
| `neural_lod_mimic_lipschitz` | 345.1 | 23.74× | 168.0 | 168.0 | 1.00× | 0.35 | 107.72 | 6 |
| `neural_lod_mimic_lipschitz_interp` | 345.1 | 23.74× | 168.0 | 168.0 | 1.00× | 0.35 | 297.41 | 6 |
| `neural_evolutionary_lod_mimic` | 472.1 | 17.35× | 230.4 | 230.4 | 1.00× | 0.47 | 384.05 | 6 |
| `neural_evolutionary_mixed_lod_mimic` | 472.8 | 17.33× | 231.1 | 231.1 | 1.00× | 0.47 | 803.23 | 6 |
| `neural_evolutionary_skeleton_lod_mimic` | 473.4 | 17.30× | 231.7 | 231.7 | 1.00× | 0.47 | 815.67 | 6 |

Notes: for legacy expression/octree codecs (`hybrid`, `analytical`) `storedFieldBytes` is 0 because
the payload lives in `EXPR`/`OCTREE`/`BOUNDS`; their actual core is the `coreBytes` column. Runtime
field bytes for cached-grid evaluators are the inflated FP16 layers (`dim³×2 B` per LOD: 4 MiB per
LOD at 128³).

### 2.2 Accuracy and rendering

| Algorithm | SDF RMS | Surface RMS | Surface max | Normal° | IoU | Finest ms | Auto ms | Auto avg LOD | Glass 8+8 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 0.000000 | 0.000300 | 0.004590 | 4.47 | 1.0000 | 5.32 | 3.13 | 0.00 | 23.63 |
| `uniform16` | 0.000056 | 0.000300 | 0.004590 | 4.47 | 1.0000 | 6.00 | 3.28 | 0.00 | 18.28 |
| `deflate16` | 0.000056 | 0.000300 | 0.004590 | 4.47 | 1.0000 | 5.35 | 2.90 | 0.00 | 18.02 |
| `narrowband` | 0.020101 | 0.000300 | 0.004590 | 4.47 | 1.0000 | 6.28 | 4.01 | 0.00 | 24.79 |
| `wavelet` | 0.002284 | 0.001057 | 0.006452 | 5.35 | 0.9907 | 39.76 | 25.76 | 4.00 | 130.64 |
| `recursive` | 0.000967 | 0.001164 | 0.006015 | 10.75 | 0.9887 | 93.24 | 61.48 | 3.24 | 391.27 |
| `self_optimizing` | 0.000813 | 0.000922 | 0.006015 | 8.69 | 0.9930 | 202.19 | 134.29 | 3.25 | 595.82 |
| `symbol` | 0.001218 | 0.001540 | 0.008353 | 9.87 | 0.9870 | 239.18 | 166.31 | 1.83 | 404.02 |
| `analytical` | 0.034996 | 0.028705 | 0.123166 | 42.60 | 0.6900 | 25.02 | 14.95 | 0.00 | 53.66 |
| `hybrid` | 0.014710 | 0.001511 | 0.013071 | 9.13 | 0.9898 | 28.78 | 13.93 | 3.09 | 98.09 |
| `predictive` | 0.000060 | 0.000300 | 0.004590 | 4.47 | 0.9999 | 10.89 | 6.87 | 1.00 | 19.96 |
| `block_transform` | 0.000501 | 0.000526 | 0.005066 | 6.08 | 0.9964 | 14.16 | 6.95 | 2.00 | 19.44 |
| `gpu_texture` | 0.001148 | 0.000740 | 0.004749 | 9.27 | 0.9942 | 17.40 | 9.37 | 0.00 | 34.54 |
| `lifting_wavelet` | 0.000580 | 0.000670 | 0.005465 | 6.78 | 0.9955 | 14.44 | 9.69 | 2.00 | 23.56 |
| `tensor_train` | 0.001250 | 0.000430 | 0.005133 | 5.44 | 0.9984 | 13.68 | 7.13 | 1.00 | 22.98 |
| `adaptive` | 0.001011 | 0.001116 | 0.005866 | 7.56 | 0.9898 | 134.37 | 83.24 | 3.17 | 232.69 |
| `neural_evolutionary` | 0.002938 | 0.001121 | 0.009030 | 9.45 | 0.9910 | 618.76 | 417.57 | 4.28 | 1636.48 |
| `neural_lod_mimic` | 0.003358 | 0.001700 | 0.007521 | 11.40 | 0.9983 | 644.73 | 433.91 | 3.55 | 2049.63 |
| `neural_lod_mimic_normal` | 0.003955 | 0.001477 | 0.006808 | 9.63 | 1.0000 | 655.23 | 444.90 | 3.55 | 2064.60 |
| `neural_lod_mimic_lipschitz` | 0.010335 | 0.004779 | 0.017240 | 12.70 | 0.9884 | 693.97 | 459.27 | 3.55 | 3122.59 |
| `neural_lod_mimic_lipschitz_interp` | 0.003988 | 0.001547 | 0.007482 | 10.36 | 0.9983 | 944.73 | 628.06 | 3.43 | 3776.49 |
| `neural_evolutionary_lod_mimic` | 0.004636 | 0.001244 | 0.009887 | 9.67 | 1.0000 | 1947.22 | 1299.68 | 4.28 | 5520.04 |
| `neural_evolutionary_mixed_lod_mimic` | 0.003443 | 0.001441 | 0.008127 | 12.94 | 1.0000 | 2828.75 | 1889.59 | 4.28 | 9878.38 |
| `neural_evolutionary_skeleton_lod_mimic` | 0.003763 | 0.001323 | 0.007760 | 10.08 | 0.9983 | 3629.60 | 2450.73 | 4.28 | 13858.14 |

### 2.3 Execution counters and relative cost

`Field evals/px*` is the benchmark's own estimate `avgSteps + 4*hitRate +
hitRate*fallbackHitFrac` (`assets/algorithms/image_metrics.json`), i.e. march steps plus four normal
taps and one fallback evaluation per hit. Traversal/correction columns are the runtime counters as
defined in section 1.5 (and therefore omit normal evaluation). “Est. traffic” is the heuristic proxy.

| Algorithm | Field evals/px* | Avg march steps | Traversal steps/px | Correction/model evals/px | Fallback hit frac | Est. traffic MB | Ray time vs `none` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | 4.35 | 3.77 | 1.58 | 0.00 | 0.00 | 22.3 | 1.0× |
| `uniform16` | 4.35 | 3.77 | 1.58 | 0.00 | 0.00 | 22.3 | 1.1× |
| `deflate16` | 4.35 | 3.77 | 1.58 | 0.00 | 0.00 | 22.3 | 1.0× |
| `narrowband` | 4.52 | 3.94 | 1.62 | 0.00 | 0.00 | 22.8 | 1.2× |
| `wavelet` | 4.35 | 3.77 | 1.59 | 0.00 | 0.00 | 22.3 | 7.5× |
| `recursive` | 5.10 | 4.52 | 16.15 | 14.18 | 0.00 | 407.3 | 17.5× |
| `self_optimizing` | 9.09 | 8.36 | 38.13 | 33.66 | 1.00 | 1032.7 | 38.0× |
| `symbol` | 17.89 | 17.18 | 61.20 | 15.70 | 1.00 | 1334.3 | 44.9× |
| `analytical` | 4.70 | 4.10 | 1.75 | 0.00 | 0.00 | 24.6 | 4.7× |
| `hybrid` | 4.38 | 3.80 | 10.29 | 8.74 | 0.00 | 226.7 | 5.4× |
| `predictive` | 4.35 | 3.77 | 1.58 | 0.00 | 0.00 | 22.3 | 2.0× |
| `block_transform` | 4.35 | 3.77 | 1.58 | 0.00 | 0.00 | 22.2 | 2.7× |
| `gpu_texture` | 4.32 | 3.74 | 1.58 | 0.00 | 0.00 | 22.2 | 3.3× |
| `lifting_wavelet` | 4.35 | 3.76 | 1.58 | 0.00 | 0.00 | 22.3 | 2.7× |
| `tensor_train` | 4.35 | 3.77 | 1.58 | 0.00 | 0.00 | 22.2 | 2.6× |
| `adaptive` | 19.51 | 18.79 | 59.50 | 14.63 | 1.00 | 974.0 | 25.2× |
| `neural_evolutionary` | 36.84 | 36.11 | 148.51 | 36.78 | 1.00 | 4287.4 | 116.2× |
| `neural_lod_mimic` | 32.02 | 31.29 | 118.52 | 31.37 | 1.00 | 3541.2 | 121.1× |
| `neural_lod_mimic_normal` | 32.09 | 31.37 | 118.80 | 31.45 | 1.00 | 3549.9 | 123.1× |
| `neural_lod_mimic_lipschitz` | 15.33 | 14.62 | 111.51 | 40.81 | 1.00 | 4006.7 | 130.3× |
| `neural_lod_mimic_lipschitz_interp` | 20.92 | 20.19 | 149.43 | 54.00 | 1.00 | 5328.1 | 177.4× |
| `neural_evolutionary_lod_mimic` | 40.44 | 39.71 | 203.96 | 58.75 | 1.00 | 6383.4 | 365.7× |
| `neural_evolutionary_mixed_lod_mimic` | 26.96 | 26.23 | 143.47 | 41.17 | 1.00 | 4483.7 | 531.2× |
| `neural_evolutionary_skeleton_lod_mimic` | 23.75 | 23.02 | 127.07 | 36.42 | 1.00 | 3971.5 | 681.6× |

### 2.4 Baseline assessment by objective

**Pareto frontier over (serialized core bytes, finest ray time, surface RMS)** is
`none`, `deflate16`, `narrowband`, `analytical`, `block_transform`, `tensor_train`,
`neural_evolutionary`, `neural_lod_mimic`, `neural_lod_mimic_normal`. Not on that frontier:
`uniform16`, `wavelet`, `recursive`, `self_optimizing`, `symbol`, `hybrid`, `predictive`,
`gpu_texture`, `lifting_wavelet`, `adaptive`, and the four later neural variants — each is dominated
in size/time/error by a combination of `block_transform`/`tensor_train`/`neural_lod_mimic`.

* **Minimum storage:** `analytical` is 2.5 KB (3,295× vs grid) but is unusable (surface RMS
  0.0287, IoU 0.69, normal 42.6°, thresholds unsatisfied). Among assets passing measured thresholds,
  the neural-LOD-mimic family is smallest at **345.1 KB core / 168 KB runtime field / 0.35 MB GPU**
  (23.7× vs grid), followed by `block_transform` 505.4 KB, `tensor_train` 579.7 KB,
  `lifting_wavelet` 584.2 KB, `symbol` 650.9 KB.
* **Minimum rendering time:** `none`/`deflate16` at ~5.3 ms; among assets smaller than the
  uncompressed grid, `deflate16` (5.35 ms, 3.18 MB), `block_transform` (14.16 ms, 505 KB disk but
  **12 MB GPU**), `tensor_train` (13.68 ms, 580 KB disk, 8 MB GPU), `lifting_wavelet` (14.44 ms,
  584 KB disk, 12 MB GPU). All fast compressed grid/transform codecs depend on giant GPU caches.
* **Best size/performance compromise on current metrics:** `tensor_train` (580 KB disk, 8 MB GPU,
  13.68 ms, RMS 0.000430, IoU 0.9984) and `block_transform` (505 KB disk, 12 MB GPU, 14.16 ms,
  RMS 0.000526, IoU 0.9964). If GPU memory is also constrained, `gpu_texture` (1.0 MB disk/GPU,
  17.4 ms, RMS 0.000740) and `neural_lod_mimic_normal` (0.35 MB GPU, but 655 ms) are the only small
  ones, and the latter is far too slow for real-time use.
* **Best geometric accuracy among compressed assets:** `tensor_train` surface RMS 0.000430 /
  IoU 0.9984, `block_transform` 0.000526 / 0.9964, `lifting_wavelet` 0.000670 / 0.9955,
  `gpu_texture` 0.000740 / 0.9942; IoU 1.0000 is reported for `neural_lod_mimic_normal`,
  `neural_evolutionary_lod_mimic`, `neural_evolutionary_mixed_lod_mimic` (at much larger render
  costs), and for the uncompressed/dense baselines.
* **Best LOD behaviour:** multi-LOD trees give 5–6 progressive LODs, but coarse LODs are not cheap
  enough (auto still uses significant work) and finest-LOD trees are slow. `block_transform` has
  3 LODs; `tensor_train` 2; `wavelet` 5. Median/coarse accuracy is monotone in the published
  tables for all multi-LOD codecs, and the interpolation-aware neural variant has dedicated
  continuity work, but none of the hierarchical codecs is simultaneously small, GPU-memory-light
  and fast.

---

## 3. Actual bottlenecks (source + measurements)

### 3.1 Compact disk currently buys speed with dense GPU caches

`block_transform` is 504 KB on disk but 12,288 KB runtime (24.4× expansion); `lifting_wavelet`
21.1×; `tensor_train` 14.2×; `predictive` 2.5×; `deflate16` 1.3×. At 128³, every LOD FP16 grid is
4 MiB (`128³ × 2 B`), so each extra LOD layer multiplies GPU memory. These caches turn expensive
decode/reconstruction into a trilinear sample and dominate the current speed ranking, but they
violate the stated objective of a compact, GPU-friendly representation: the runtime representation
is not the compressed representation, and `gpuAssetBuffersBytes` for `block_transform` is 12 MB
versus 0.35 MB for neural-LOD-mimic. Any new design must report and optimize **disk bytes and GPU
bytes jointly**, not disk alone.

### 3.2 Hierarchical/adaptive evaluators pay a large traversal and dispatch cliff

Compare `adaptive` with `block_transform`: adaptive has 4.5× more field evaluations per pixel
(19.5 vs 4.35) and 59.5 tree visits/pixel, but is **9.5× slower** (134.4 vs 14.2 ms) at 2.5× the
stored field bytes; its LoD count is 5 vs 3, but finest-LOD cost is already far worse. Neural LOD
mimic has 118–204 tree visits/pixel and 645–3629 ms. The causes are in the evaluator:

* Every visited node is looked up through global `gNodes`/`gAlg` (48 B node + 32–64 B descriptor
  plus coefficient pool, pointer-chased through parent/firstChild/word offsets).
* Adaptive/neural `*NodeAbsoluteValue`/`*ModelValue` re-walk and re-evaluate ancestors for each
  visited node (O(visited × depth)); the outer traversal stack is shared-memory bounded, but local
  model evaluation is repeated.
* A single shader contains all evaluator bodies and a per-node switch over ten families. Different
  pixels/rays in a warp traverse different codec families and different depths → divergence and
  register pressure; spectral paths execute trig functions in loops.
* Mixed per-region codecs (`adaptive` selected 4,351 predictive, 1,581 hybrid, 288 recursive and 237
  BC4 regions in this run) save some storage over one global family, but destroy warp-uniform
  execution. The 1,029 KB runtime field is still larger than `block_transform`'s 504 KB disk, and
  the runtime cannot coalesce descriptor/payload loads across a warp.

### 3.3 Conservative bounds and near-hit fallback trigger on every hit

All conservative tree/neural codecs in the baseline have `fallbackHitFrac = 1.00`:
`self_optimizing`, `symbol`, `adaptive`, and every type-14 neural codec. Source explains why:
`raymarch.comp` treats types 6/7/13/14 as `isSopt`; `soptBoundInsufficient` fires when
`lastCert < 0` or `lastCert > 0.05` or `lastCert > 8*lastErr + 2e-4`. Measured certified bounds are
0.09–0.26 while empirical errors are 0.004–0.010, so the threshold is exceeded constantly. At a
candidate hit, `fullFallback` re-evaluates the same point at full quality/finest hierarchy (and
sometimes repeatedly if it does not hit). The bounds are valid but so loose (path Lipschitz + global
grid `Lref` + covering radius) that they are useless for both stepping and fallback decisions.
Even `recursive` (`fallbackHitFrac = 0`) still uses a fixed 0.85 conservative step scale and
internal-node near-hit fallback logic. This wastes a full duplicate evaluation on every hit and
inflates ray steps (adaptive 18.8 vs 3.8 for dense).

### 3.4 Normal reconstruction is expensive and invisible in counters

`evalNormal` performs four full `evalField` calls with `terms=2`, full precision, and a fixed
`e = 0.03` world offset; it never derives a gradient from the local model. Those four calls traverse
the entire hierarchy and decode coefficients again, and pass local `acc`/`oct` counters so
runtime statistics under-report them. For 14.5% hit pixels that is 0.58 extra field evaluations per
pixel (about 15% of dense evals), and for hierarchical codecs each is a full tree query. For
linear/quadratic/cell models the gradient is available analytically in the same traversal, which
would eliminate four full queries per hit and improve consistency across cell boundaries (the fixed
0.03 offset is intentionally large and blurs small features).

### 3.5 Metadata and memory layout dominate “compact” payloads

In `hybrid`, `octreeBytes = 4,972,562` of `coreBytes = 6,915,242` (~72%); in `self_optimizing`,
`octreeBytes = 2,433,842` plus `selfOptModelBytes = 544,816` plus descriptor/variant overhead in
`storedFieldBytes = 1,732,120`; adaptive has `octreeBytes = 529,474`, `descriptorBytes = 413,248`
and `runtimeFieldBytes = 1,052,584` for 6,457 nodes. Each 48 B `GpuNode` + 32–64 B descriptor +
per-node/per-LOD bounds (FP32/FP16 flat arrays) makes metadata the majority of the payload and
forces random scattered loads. This is the dominant compressibility opportunity, even before adding
more expressive per-region basis functions.

### 3.6 “Execution cost” is a hand-written number, not a measurement

`AdaptiveBuilder.cpp` assigns `evalCost` constants per family and uses `evalCost/100` in the
objective; the Pareto axes include that constant, not measured GPU cost. There is no term for cache
line count, memory traffic, warp divergence, register pressure, stack depth, fallback probability,
or normal reconstruction. The benchmark's traffic estimate is also heuristic (section 1.5). This is
why adaptive selects mixed families and produces a payload that is both larger and much slower than
a uniform block transform on the same data: the objective does not know what the GPU will do.

### 3.7 What is genuinely good and should be preserved

* The file format, versioning, CRC and loader validation are disciplined and backward-compatible;
  `diskWords`/`gpuWords` separation is the right seam for execution-aware lowering.
* GPU reference sampling, GPU validation (surface/normal/topology/transition) and LOD
  select/activate are already complete and should be reused as the safety oracle.
* Empirical/certified bound separation, conservative classification (never classify a zero-crossing
  cell) and near-hit fallback are the right safety principles; they need tighter bounds and
  selective triggers, not removal.
* `block_transform`/`tensor_train` demonstrate that rate-distortion coding can reach 0.0004–0.0007
  RMS at ~500–600 KB disk; the missing piece is a compact *runtime* executable representation.
* `wavelet`'s shared-corner level path, two-register expression chain and hardware BC4 capability
  query show the value of evaluator-specific, architecture-aware code paths.

---

## 4. Proposed architecture: Execution-Aware Predictive Cell Hierarchy (XDF)

### 4.1 Design principle

Make the **runtime representation itself** the compressed, executable geometry description:
a small base program plus a **sparse hierarchy of uniform predictive correction cells** with a
canonical local operator, carried state, analytic gradients, tight local bounds, compact page
records, and a calibrated execution-cost model driving the compressor. No dense per-LOD GPU grid
cache, no per-node interpreter switch, no re-evaluating ancestor chains per node, no automatic
full-quality fallback on every hit.

Write the field as

```
D(p) = B(p)  +  Σ_{k=1..K}  A_k(p) · R_k(p)
```

* `B(p)` — compact **base executable program** evaluated once per query (and once at stage entry):
  either a small CSG expression of the nine existing primitives (existing type-0 chain evaluator),
  a coarse low-rank/trilinear macro cell, or a small tensor-train polynomial root. One strategy per
  asset, selected by the cost model.
* `R_k(p)` — **local correction field** at hierarchy level `k` (octree depth/local page), defined
  relative to the inherited field. Its cell model is a canonical local polynomial/cell operator
  (`constant`, `linear`, `quadratic`, optionally a sparse higher-order/basis correction) in local
  coordinate `u = (p - c)/h`. The child is fitted to `D_exact - D_inherited`, so residual magnitude
  and dynamic range are small and progressive detail is additive by construction.
* `A_k(p)` — spatial partition-of-unity / octant blending weights near midplanes and temporal LOD
  activation, carried through the same traversal. Spatial blending is C1 (smoothstep) and applied
  to the *correction* and its gradient, not by replacing an absolute model.

LOD is simply truncation of the level sum (`k <= d_LOD`) or of basis terms/precision, so LOD 0 is the
base program (`B`), LOD `k` adds levels up to cutoff `d_k`, and every extra level is a sparse
correction. This makes monotone refinement structural, avoids absolute-model replacement and
cross-depth discontinuities, and lets the march use a cheap coarse LOD far from the surface then
activate fine levels only near candidate hits.

### 4.2 State-carrying traversal (fix O(V·depth) and ancestor re-evaluation)

One traversal carries a small **field state**:

```
state = { value, gradient, errorBound, lipBound, weight, cellId/depth }
```

At each node, evaluate its local correction **once** and combine into the inherited state; pass the
combined state to children. Do not climb ancestor chains from a node. For a single-path query this
is `O(depth)` nodes; near a midplane, the bounded stack visits at most the 2×2×2 octant partition,
each child receiving the already computed parent state. Cache the top levels in shared memory per
workgroup if a page/block layout makes it compact (e.g., root + upper level cells fit in LDS).

Normal reconstruction becomes **forward-mode automatic differentiation** in the same pass:
polynomial terms differentiate analytically (`∂/∂u`), base primitives/CSG have analytic gradients
(reuse primitive gradient code; smooth-min derivative chain), blending weights use analytic
derivatives. Value-only steps can skip gradient work with a compile-time bool/early branch; at a
hit (or near-hit normal query) run the gradient path once. This replaces four full field evaluations
with tiny extra ALU and no extra memory loads, and the resulting normal is consistent with the field
actually marched.

### 4.3 Compact, GPU-friendly memory layout

Replace scattered per-node descriptors with **pages / levels**:

* **Level tables**: one compact table per octree level, Morton-ordered (or keyed by level/local
  coordinates), with sparse presence bitset and prefix rank or a small two-level hash/page table.
  Resolve a path by `(depth, Morton code)` without parent pointers; no linked lists.
* **Cell pages**: groups of `4³` (or `8³`) sibling cells in one cache-line-aligned page. Page
  header (`16–32 B`) holds shared level/quantization/transform/lipschitz/base flags, followed by
  fixed-size cell records (`8–16 B` each for the common polynomial case, inline coefficients when
  they fit, otherwise a 32-bit offset into a separate aligned coefficient pool). Most cells need
  only a few coefficients; fixed-size inline records make address generation uniform and coalesce
  across nearby rays. Absent/classified far-field cells are represented by header bits + bounds, no
  payload; they are skipped without decoding unrelated regions.
* **Cold data separated**: per-cell/path bounds needed for ray stepping live next to hot cells in a
  compact FP16/quantized form (or are derived from coefficient magnitudes + stored safety margin);
  optional full validation/editor metadata lives in cold sections, not in the per-pixel read path.
  Avoid per-node full FP32 `BOUNDS` arrays for all LODs in the GPU hot buffer.
* **GPU footprint target**: one compact random-access representation, not a dense FP16 grid per LOD.
  Keep disk→runtime expansion near 1× (only the page/level/lowering overhead); optional
  per-LOD dense caches remain a separate opt-in codec for GPUs where memory is cheaper than ALU,
  never the default definition of “execution-aware”.
* **Optional hardware/accelerated path**: where supported, a BC4/BC6H or RGTC block representation
  may back a leaf page and be sampled through hardware texture filtering (capability-query gated,
  fallback to the canonical cell path). This is a leaf data representation choice, not a different
  traversal architecture.

### 4.4 Specialized execution without code explosion

Define a small closed **Execution IR (XIR)** over the existing 9 primitives, arithmetic, min/smooth
ops, and the canonical local cell operators. Compile it in two tiers:

1. **Template evaluator (always available, portable):** a few fixed compute pipelines / shader
   variants, each containing one uniform cell kernel (e.g., polynomial-cell, sparse-cell,
   macro-grid) plus optional base program. Within an asset all cells use the same variant; region
   variation is data (coefficient count/mask/precision), not a ten-way family switch. The variant
   choice is per asset (or per spatially grouped region only if the cost model proves it wins),
   so shaders stay small, register pressure is bounded and warps stay coherent.
2. **Optional asset-specialized micro-kernel:** compile the base program (and, if profiling shows a
   dominant path, a fused residual+base operator) from XIR to portable SPIR-V at build time or load
   time (using an offline shader compiler) under hard limits on instruction count, registers and
   no register spills. Cache it keyed by IR+backend; always retain the template fallback. Do not
   generate per-region code or unbounded shader permutations. Result: the generic expression
   interpreter is removed from the hot path for common assets, while a closed set of micro-kernels
   keeps compile time, register pressure and architecture portability under control.

Evaluation is table-driven only for `(cell → coefficients/precision)`; coefficient accesses are
linear contiguous pool loads with a count/mask, not a dynamic opcode VM. Base CSG chains can keep
the existing two-register chain evaluator as the canonical template. Sparse basis variants should
bound active terms (`K<=8` default, higher only when cost model says) and avoid trig in the hot path
by using monomial/Walsh-Hadamard or precomputed recurrence bases.

### 4.5 Surface-aware computation

* **Tighter bounds:** derive per-cell error bound from decoded coefficient magnitude + quantization
  half-step + local Lipschitz/derivative bound on the cell's basis over its box (not a global path
  Lipschitz×covering radius), plus a **conservative remainder bound for all deeper levels** stored
  per page/level (or accumulated with tight local sums). Compute interval bounds for a query point
  (`D_lower, D_upper`, and sign enclosure) from the local cell model. Use them to:
  - skip deeper levels / terminate early when the remaining possible correction is below the pixel
    error target or when the point is provably far from the zero set;
  - march with `(d - bound)/lip` where `bound` is tight (typically a fraction of `d`), not
    automatic empirical fallback;
  - refine LOD/evaluation terms only when the bound overlaps the surface or the pixel footprint
    requires it; near-hit full fallback only when the bound actually fails to certify a hit/sign.
* **Coarse-to-fine marching:** evaluate base + coarse cells during far steps; activate deep cells
  only near the surface (based on the bound vs desired `epsilon`). This attacks the current 18–40
  average steps and 60–204 traversal steps per pixel.
* **Sign safety:** keep conservative classification (inside/outside) for cells whose interval does
  not contain zero; never classify an uncertified cell. For cells containing zero, keep evaluating
  the additive model rather than clamping aggressively.
* **Normals / secondaries:** analytic gradients as above; operation configs (`primary`, `shadow`,
  `reflection`, `refraction`, etc.) choose max depth/terms/precision with explicit error budgets;
  shadows/reflections can use cheaper coarse levels unless their own bound fails. Continuous LOD
  interpolation blends the field state and gradient with the same weights.

### 4.6 Hierarchical prediction that reduces both storage and evaluation

Parent prediction is more than “fit residual”: it should make the child basis cheaper and more
quantizable.

1. **Parent-state prediction:** carry parent field value and gradient (already needed for analytic
   normals) and, if cheap, parent curvature/Hessian. At a child cell center, the parent Taylor
   expansion predicts the constant and linear terms. Fit the child residual in the local scaled
   basis; store primarily higher-order terms (quadratic/cubic/cross terms or a sparse correction),
   with the predicted value/linear contribution reconstructed as constants at build time. In the
   common smooth case a child needs only ~4–6 significant coefficients rather than 10, reducing
   both pool size and evaluation count. (If prediction error is large, the optimizer falls back to
   storing the constant/linear residual explicitly; the cost/error test decides.)
2. **Sparse residual storage:** quantize with an adaptive per-cell step; omit cells/terms whose
   contribution is below tolerance and whose omission is covered by the certified remainder bound.
   Store presence/term masks compactly in the page header and a small aligned coefficient stream;
   absent terms cost one masked skip, not a branch to another codec.
3. **Shared data where useful, without runtime indirection:** per-asset shared coefficient
   templates/axis transforms can remain for symbol-like/repetitive geometry, but only if the cost
   model includes the extra lookup and warp divergence; default to inline/contiguous coefficients
   for locality. Similarly, symmetry folding can apply at query level as today without duplicating
   records.
4. **Predictive bounds:** use parent error + local cell derivative/quantization to bound the child;
   store a compact per-page error/lip pair. Avoid storing 5–6 LODs × per-node FP32 bounds on the hot
   path; compute effective LOD bounds from level aggregates or a small LOD table.

### 4.7 Joint optimization and calibrated execution-cost model

Replace the hand-assigned `evalCost` and local-only Pareto count with a joint rate–distortion–compute
optimizer.

**Objectives (keep all axes; never collapse to one score during search):**

* `diskBytes` — exact serialized bytes including page/pool/entropy coding;
* `runtimeBytes` / `peakGpuAssetBytes` — exact GPU buffer layout after lowering;
* `gpuCost` — calibrated predicted execution time (or cycles/bytes) for primary + normal + selected
  secondaries at fixed resolution/camera/quality; later replace top candidates with measured GPU
  timestamps;
* `error` — surface/volume weighted RMS and empirical max; separate boundary continuity and normal
  error;
* safety constraints — certified local error bound, sign safety, max Lipschitz/gradient deviation,
  max traversal/depth, max fallback fraction, determinism.

**Cost model features (per asset and per candidate cell/level):**

* exact bytes and cache-line/pages touched per query path (node/page headers, coefficient loads,
  precision width, coalescing layout);
* operation counts: adds/muls/mins, transcendental/exp calls (penalize heavily; keep them out of
  hot cells), coefficient count, loop iterations, branch points;
* traversal depth, expected visited pages/nodes, midplane blend probability, stack max, expected
  fallback probability (from a bound-vs-error sample);
* warp-level divergence proxy: family tag entropy / neighbor homogeneity in spatially coherent rays,
  number of distinct paths; measured divergence counters on calibration runs;
* register pressure/occupancy estimate from shader compiler reflection (e.g., SPIR-V stats / pipeline
  limits), local-memory/spill presence, shared-memory stack usage;
* normal cost: incremental gradient ops vs full extra traversals (the design should make normal cost
  a small fraction of value cost).

**Calibration:**

1. Microbenchmark each primitive/page/operator on the target GPU with synthetic compute shaders and
   varying working set / warp coherence; measure with GPU timestamp queries, repeat/best-of batches;
   record bytes/cache-line accesses where hardware counters are available.
2. Fit coefficients of `gpuCost = Σ w_i · feature_i` (separate weights for primary/shadow/reflection
   if their configs differ) with held-out calibration assets; report prediction error and refit per
   GPU architecture/device profile. Where no hardware counters exist, use controlled working-set
   sweeps plus GPU timestamps to infer cache penalty/divergence penalties.
3. During compression, use the calibrated model inside a **multiobjective DP/beam search** over
   cells, quantization/precision, basis order, sparsity and depth, with a hard budget on total
   bytes/GPU bytes/time. Keep a Pareto archive rather than one leaf; allow global parent-vs-children
   comparisons under additive error budgets. Periodically validate the top-K candidate assets with
   a short GPU ray-march (e.g., 64×48 warm-up + timestamped batch) and feed measured cost back into
   the model/search (surrogate refinement).
4. Export multiple Pareto operating points (or record the frontier metadata and allow preset
   selection) so users choose size/speed/accuracy/memory explicitly; default `balanced` chooses a
   point with certified safety and bounded fallback.

This directly fixes the current adaptive failure: it will not choose a mixed-family cell if the
predicted branch/descriptor cost outweighs its byte savings, and `evalCost` will track actual GPU
time rather than a constant.

### 4.8 Serialization and runtime integration

* Add a new `FLDD` evaluator type (next free type `15`; new algorithm enum after the 24 existing
  entries) for the XDF payload. Keep `diskWords` as the compact page/level/pool/entropy stream and
  `gpuWords` as the independent lowered runtime image (compact pages + optional compiled kernel
  section). Document the layout in `docs/FORMAT.md`, bump minor format version, and keep v1.1–v1.6
  assets loadable.
* Payload sections: base program (`XIR` or existing `EXPR` binding) and constants; level/page table
  with quant/precision/masks; packed coefficient pool (quantized 8/16-bit, align to 32-bit);
  compact bounds/LOD table; optional `SPV` specialized kernel metadata/blob; optional `XPRM`
  metadata for cost-model provenance (`CDEC`/`META` additions for stats and calibration version).
* Loader validation: range-check all page/level offsets, counts, masks, quantization steps, bounds,
  parent/level consistency, sign/class flags, base program validity, SPIR-V module hash/feature
  requirements, and ensure template fallback exists. Keep deterministic reconstruction and
  no-allocation-failure on malformed input.
* Runtime: base pipeline + one cell pipeline variant; optional specialized pipeline created at load
  and cached; upload compact arrays; no dense grid caches. `lod_select`/`lod_activate` can operate
  on per-page/LOD bounds using the same fields; evaluation uses the state-carrying traversal and
  analytic gradient; `field_query.comp` shares the evaluator.
* `CDEC`/`META` report disk bytes, runtime bytes, GPU asset buffers, per-stage build time
  (build/fit/optimize/validation), predicted vs measured GPU cost and model version so future
  benchmarks can verify the cost model.

### 4.9 Why this satisfies each mission requirement

| Requirement | Mechanism |
|---|---|
| Compact storage | sparse predictive cells with parent-state prediction, adaptive quantization, page-packed records, entropy/USD disk stream |
| Cheap evaluation | uniform small cell kernel, no per-node family switch, compact inline/page loads, bounded basis size, trig-free default |
| Efficient traversal | Morton-indexed level/page lookup, no pointer chasing, single state-carrying pass, no ancestor re-evaluation, coarse-to-fine surface gating |
| GPU-friendly memory | page/SoA layout, cache-line coalescing, compact 8–32 B cells, 1× disk→runtime expansion, hot/cold separation |
| Predictable cost | closed op set, bounded loops/depth/terms, calibrated features (bytes/pages/ops/divergence/registers), no automatic fallback |
| Progressive refinement | additive LOD correction levels, truncation/terms/precision controls, smooth C1 blending at boundaries |
| Accurate near surface | adaptive residual cells near zero, interval/local certified bounds, sign-safe classification, analytic normal |
| Not a conventional codec | executable program + predictive cell hierarchy + compiled specialized kernels + measured execution objective, not a smaller sampled grid |

---

## 5. Validation and measurement plan

### 5.1 Instrumentation to add first (no format break)

Before changing codecs, extend runtime counters and benchmark JSON:

* **True work counters:** count every field evaluation with a reason (`march`, `fallback`,
  `normal`, `shadow`, `reflection`, `refraction`, `query`); pass the same counters into `evalNormal`
  so normal traversal/correction work is visible; report per-pixel evals split by reason and total
  coefficient loads/page loads/bytes fetched.
* **Fallback reasons:** separate counters for bound-insufficient, reduced-quality, internal-node,
  sign-uncertain, terms truncation; record fraction of steps/hits triggering each.
* **Traversal statistics:** visited nodes/pages, max stack depth, nodes per depth, midplane-blend
  frequency, active coefficient count/term mask distribution.
* **Divergence/occupancy:** per-warp/subgroup active-lane masks for traversal and model dispatch
  (ballot/popc counts into a small stats array), warp-uniform vs divergent evaluation counts;
  register/occupancy metadata is device/pipeline-level and should be recorded alongside.
* **Timing:** keep GPU timestamps per pass (`lod_select`, `activate`, `march`) and add wall-clock
  build-stage separation in compare JSON: reference build, fit/search, lower/upload, validation.
  Measure cold load / first frame vs steady-state batches.
* **GPU memory:** report both `runtimeFieldBytes` and actual `gpuAssetBuffersBytes`, plus peak
  device allocation and disk→runtime expansion ratio in the tables.

### 5.2 Microbenchmarks and cost-model validation

* Build a small compute-shader microbenchmark suite (`sdfc` subcommand or test harness) varying:
  working-set size vs L2 cache, coherent vs scattered page loads, polynomial degree/terms,
  divergent family switches vs uniform cell kernel, branch/transcendental cost, normal dual-path
  cost, stack usage. Timestamp each with the existing GPU timestamp path; run best-of batches after
  warm-up.
* Fit the cost model on a diverse calibration set (synthetic fields + rabbit variants, different
  depth/quantization mixes). Validate on held-out shapes/cameras; report per-feature weights,
  prediction MAE/RMS vs measured ms, and R²; ensure refitting is available per device.
* Verify the model predicts ordering of key design choices correctly (uniform cell vs mixed-family,
  analytic gradient vs 4-tap normal, tight vs loose bounds) before relying on it in compression.

### 5.3 Benchmark matrix

Use the existing harness but expand:

* Scenes: rabbit plus synthetic shapes (sphere, box, capsule, torus, thin slab, disconnected parts,
  high-curvature/noise) and at least two cameras/distances/resolutions; report per-scene and aggregate.
* LOD: finest LOD, auto-LOD at 1 px and 2.5 px, fixed coarse LODs, and continuous interpolation
  midpoint; record auto average LOD and work per LOD.
* Materials/operations: primary only, glass 8+8, plus shadow/reflection/collision query profile
  using existing effort settings.
* Report separate build/fit/validation/load times; do not fold trainer/import time into runtime.
* Statistics: median/IQR across repeated runs plus best-of batches; keep single-machine noise
  visible; document GPU/driver.
* Correctness/safety regressions: the existing validation thresholds (surface/volume RMS and max,
  normal, IoU, thin features, connectivity, transition continuity) plus explicit sign-safety,
  certified-bound coverage, LOD monotonicity, deterministic rebuild and malformed-payload rejection.
  Never trade certified zero-crossing safety for speed.

### 5.4 Quantitative acceptance targets (design goals, to verify by measurement)

These are targets for the first XDF prototype, benchmarked against current HEAD:

1. **Block-transform-class accuracy without its GPU cache:** surface RMS ≤0.0007, surface max
   ≤0.006, normal ≤7°, IoU ≥0.995, disk ≤600 KB, GPU asset memory ≤2 MB (vs 12 MB for
   `block_transform`) and finest ray time ≤15 ms.
2. **Neural-LOD-mimic-class compactness at interactive speed:** disk ≤350 KB, GPU ≤1 MB, surface
   RMS ≤0.0015, IoU ≥0.998, finest ray time ≤40–50 ms (vs 645–655 ms), and fallback fraction <5%
   (vs 100%).
3. **Hierarchical efficiency:** average traversal steps per field evaluation reduced by ≥3× and
   field evaluations per pixel reduced by ≥2× vs `adaptive`/neural at comparable error; full-hit
   fallback eliminated for ≥95% of hits by tighter local bounds.
4. **Normal cost:** analytic-gradient normal path ≤1.5× the value-only field evaluation cost
   (instead of four extra traversal calls); total normal work included in reported counters.
5. **GPU memory discipline:** disk→runtime payload expansion ≤2× for XDF assets (excluding
   optional opt-in cache codecs); report and enforce a GPU memory budget.
6. **Cost-model quality:** predicted render cost within ~20% relative error on held-out assets at
   fixed camera/resolution (or rank correlation high enough to select optimal Pareto candidates),
   with calibration data/version recorded.

### 5.5 Implementation phases (mapped to current files)

1. **Measurement foundation (no payload change):** fix normal-eval counters and fallback reasons in
   `shaders/raymarch.comp`; extend `_stats`/JSON in `Runtime.cpp`/`src/app/main.cpp`; add build-stage
   split and memory metrics; add microbenchmark harness. Add tests for counter consistency.
2. **State-carrying traversal + analytic gradient prototype:** refactor shared traversal in
   `shaders/common/recursive_field.glsl`, `adaptive_field.glsl`, `neural_field.glsl`,
   `self_opt_field.glsl`, `symbol_field.glsl` to pass inherited state and compute gradients from
   local models (starting with recursive/adaptive; A/B against current shaders). This isolates the
   largest low-risk speed win and gives real execution data for the cost model.
3. **Tighter bounds and selective fallback:** compute local interval/derivative bounds in builders
   and shaders; replace unconditional fallback heuristics in `raymarch.comp` with bound-gated
   refinement; measure fallback/ray steps/accuracy across codecs.
4. **XDF codec v1:** add `XdfBuilder`/`xdf_field.glsl` (evaluator type 15), compact page/level
   payload, canonical polynomial/sparse cell kernel, base program, additive LODs, loader validation
   and format documentation; start with one uniform cell variant and CPU-built hierarchy from the
   GPU reference grid; integrate into `CodecRegistry`, compare/info/editor/debug modes.
5. **Joint optimizer and GPU lowering:** add cost-model module and calibrated search replacing
   adaptive-style scalar evalCost; add Pareto output/preset selection; generate compact `gpuWords`
   lowering; add optional SPIR-V specialization path with template fallback and pipeline cache.
6. **Benchmark, docs and web sync:** regenerate `assets/algorithms/comparison.json` and report
   figures only after final parameters; update `docs/FORMAT.md`, `docs/ALGORITHMS.md`,
   `docs/ARCHITECTURE.md`, `docs/ALGORITHM_BENCHMARK.md`, web copy/links and run `cd web && npm run
   build` per `AGENTS.md`. Keep all old codecs and v1.1–v1.6 assets functional.

---

## 6. Risks, constraints and non-goals

* **Safety vs speed:** tighter bounds must remain conservative; do not remove sign classification or
  certified coverage to chase milliseconds. Validate on boundary-thin/high-curvature synthetic cases
  and keep fallback as a rare correctness escape hatch, not a routine path.
* **Shader specialization risk:** per-asset SPIR-V must be bounded (instruction/register budgets),
  portable and optional; verify compilation on RADV and at least one other backend / llvmpipe
  fallback, with the template evaluator as default. Never generate per-region kernels.
* **Cost-model overfitting:** calibrate across shapes and hardware; re-fit per device; validate
  held-out prediction; keep actual measured spot-checks in the loop. Do not present estimated FLOPs
  or heuristic traffic as measured time.
* **Uniformity vs expressiveness:** a single canonical cell kernel may need more cells/coefficients
  than an ideal per-region family mix on some geometry. The optimizer should choose the cheapest
  representation under the true cost model; if mixed families are genuinely needed, allow a small
  number of spatially grouped variants, not an unbounded family switch.
* **No dense runtime caches by default:** if a user explicitly selects a cache-based codec, report
  its GPU memory/expansion honestly; XDF's compactness claim applies to its lowered runtime.
* **Cross-architecture:** avoid vendor intrinsics in the canonical path; gate hardware texture/BC4
  or subgroup acceleration through existing capability queries; keep a portable fallback; report
  per-device calibration/measurements.
* **Non-goals:** neural inference at runtime, mesh reconstruction, offline entropy decoding per
  pixel, hand-tuned scene-specific functions, or tuning to a single bunny/camera.

---

## 7. Bottom line

The current repository already has a strong *safety, validation and format* foundation and a large
algorithm zoo, but its measured Pareto frontier exposes the core problem: the fastest compact codecs
(`block_transform`, `tensor_train`, `lifting_wavelet`, `predictive`) buy speed with **8–12 MB dense
FP16 runtime caches** (14–24× disk expansion), while the truly compact executable hierarchies
(`adaptive`, `symbol`, `self_optimizing`, neural type-14) are **25–680× slower than dense** because of
descriptor-heavy traversal, ancestor re-evaluation, mixed-family dispatch, loose bounds with 100%
hit fallback, and four-tap normal reconstruction. The current adaptive optimizer cannot see this
because its `evalCost` is a hand-written constant and its Pareto frontier is local-only and not tied
to measured execution.

The proposed next step is therefore not a new transform or a better entropy coder; it is to make
execution structure a first-class compressed asset property: **a base program plus a sparse,
page-packed, additive predictive cell hierarchy, evaluated by a uniform state-carrying kernel with
analytic gradients, tight local bounds, surface-gated LOD, no dense GPU cache, and a GPU-calibrated
multi-objective compressor**. This directly targets both representation size and GPU rendering time
while keeping the existing validation, safety and `.sdfc` evolution path intact.


## Prompt 05 certification integration

XDF supports the shared `--certification-profile` selection: by default
`fast_empirical` preserves the committed behavior. Non-empirical profiles leave
quantization/expanded-cell headroom in leaf fitting, count post-quantization
leaves whose conservative `certBound` exceeds the profile target, write
explicit unresolved counts and can fail a build when the unresolved fraction
exceeds the profile limit. `--certification-sidecar manifest.json` writes
32-byte per-cell certificate records; `sdfc certification-audit` can generate
the same manifest from a committed asset. The XDF expanded-cell voxel-clipped
certificate remains relative to the declared trilinear reference grid; see
`docs/report/certified_geometry_topology.pdf`.
