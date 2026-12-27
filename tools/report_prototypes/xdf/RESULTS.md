# XDF offline/CPU prototype — results

Standalone, reproducible prototype for the research design in
`docs/EXECUTION_AWARE_COMPRESSION.md` (Execution-Aware Predictive Cell Hierarchy).
This is a **CPU/offline Python + NumPy prototype**; it does not add a GPU codec/shader
and does **not** change existing source, report, web assets, or benchmark data.

- Code: `tools/report_prototypes/xdf/xdf_prototype.py`
- Machine-readable results: `assets/prototypes/xdf_results.json`
- Figures:
  - `docs/report/figures/prototypes/xdf_traversal.png`
  - `docs/report/figures/prototypes/xdf_cost_model.png`
  - `docs/report/figures/prototypes/xdf_byte_accounting.png`
  - `docs/report/figures/prototypes/xdf_selection.png`

## Reproduce

From the repository root:

```bash
python3 tools/report_prototypes/xdf/xdf_prototype.py
```

Measured wall time of the final run: **6.4 s** (budget < 5 min), Python 3.12.4,
NumPy 2.5.3. All timings below are from that run; CPU timings naturally vary
slightly between runs.

## Method

1. **Decode the reference grid.** The dense `128^3` FP32 rabbit grid is parsed
   directly from the `FLDD` section of `assets/algorithms/none.sdfc`
   (2,097,152 floats; bounds `[-0.62, 0.62]^3`). Dense trilinear sampling follows
   `evalDenseGridAlg` in `shaders/common/alg_field.glsl`.
2. **Build an XDF-style hierarchy.** A sparse parent-predictive octree is built
   with a canonical local quadratic cell basis
   `[1, x, y, z, x², xy, xz, y², yz, z²]` in local `u ∈ [-1,1]³`. Each node fits an
   additive correction to the residual `D_exact - D_inherited`, using 27 fixed
   fit samples and 64 interior validation samples per cell. Cells subdivide when
   validation max error > `0.0015` up to depth 5. Result: **20,433 nodes**,
   **17,879 leaves**, level counts `[1, 8, 64, 512, 3728, 16120]`; build time
   **0.47 s**. Accuracy vs dense trilinear reference:
   - random query (20,000 points): RMS **0.000567**, max **0.007008**, p99 |err| **0.002167**
   - surface-band lattice points (12,000, `|g| < 0.01`): RMS **0.000956**, max **0.008981**
3. **(a) State-carrying traversal vs ancestor re-evaluation.**
   - *State-carrying*: one root-to-leaf pass; each node correction evaluated once
     and combined with inherited state (`O(depth)` model evaluations per field query).
   - *Ancestor re-evaluation* (baseline matching the current adaptive shader
     structure): the outer traversal visits every node on the path and each visited
     node recomputes its absolute value by walking and re-evaluating all its
     ancestors, giving `(D+1)(D+2)/2` model evaluations per field query.
   - Counters include field evals, model evals, node visits and coefficient loads;
     times are measured CPU wall-clock medians of repeated runs.
   - A 160×120 camera (distance 2.2, 45° FOV) is sphere-traced for 48 steps max
     with the same ray-march loop using hierarchy evaluator vs dense trilinear
     reference. A 10,000-point surface-band benchmark compares analytic-gradient
     normals computed in the same state-carrying pass against four full field
     evaluations (the current `evalNormal` pattern).
4. **(b) Calibrated execution-cost model.**
   - Microbenchmarks measure CPU/offline per-evaluation timings (median and min
     over 15 repeats plus warm-up, 160,000 synthetic evaluations) for constant,
     linear, quadratic, trilinear, and spectra-K4/K8/K12 kernels with per-node
     coefficient gathers.
   - A non-negative least-squares op-feature model (`const_base`, `coeff_load`,
     `arith_term`, `trig_call`) is fit to those measured kernel timings; a second
     linear model (`intercept`, `field_evals`, `model_evals`, `outer_calls`) is
     fit to the measured query/ray runs with leave-one-out validation.
   - The actual hand-cost encoded payloads are parsed from
     `assets/algorithms/adaptive.sdfc` (FLDD type 13, 16-word descriptors, word 9
     = `evalCost`) and `assets/algorithms/self_optimizing.sdfc` (FLDD type 6,
     10-word descriptors, word 8 = `evalCost`). Their per-family hand costs are
     compared with measured-kernel-unit costs (anchored to quadratic = 5) and
     with **GPU** ray times read from `assets/algorithms/comparison.json`.
   - A per-leaf model-order selection experiment compares the source hand
     constants (`constant=1, linear=2, quadratic=5`) against calibrated units
     using the source `SelfOptimizingBuilder`-style objective with speed-preset
     weights (`wE=0.5, wS=0.25, wC=0.6, wM=0.05, wB=0.1`) and target error 0.004.
5. **Compact byte accounting.** The hierarchy is quantized to int16 coefficients
   with a per-cell float32 scale. A concrete compact layout is serialized and
   measured: 32-B global header, per-level 16-B header + sparse presence bitset,
   4×4×4-cell pages with 16-B page header + 8-B presence mask + 8-B directory entry,
   12-B cell records (`offset f32 scale flags err`) and 4-B-aligned int16 pool
   coefficients. Both raw runtime bytes and `zlib`-compressed stream size are measured.
   Existing codec byte statistics are read from `assets/algorithms/comparison.json`.

## Key measured results

### (a) Traversal

| Workload | Metric | State-carrying | Ancestor re-eval | Reduction / speedup |
|---|---|---:|---:|---:|
| 20k point batch | model evals / field | 5.40 | 17.48 | **3.24× fewer** |
| 20k point batch | model evals total | 107,953 | 349,546 | 3.24× |
| 20k point batch | measured CPU ms | **10.55** | **23.48** | **2.23× faster** |
| 40k point batch | measured CPU ms | 23.82 | 49.52 | 2.08× faster |
| ray march 96×72 | field evals | 23,849 | 23,849 | equal |
| ray march 96×72 | model evals / field | 5.56 | 18.42 | 3.31× fewer |
| ray march 96×72 | measured CPU ms | 26.53 | 55.02 | 2.07× faster |
| ray march 160×120 | field evals | 66,254 | 66,254 | — |
| ray march 160×120 | model evals | 368,080 | 1,218,689 | **3.31× fewer** |
| ray march 160×120 | measured CPU ms | **48.18** | **110.48** | **2.29× faster** |
| ray march 160×120 | hit rate / agreement vs dense | 0.1549 / **99.93%** | 0.1549 / 99.93% | dense: 0.1550, 14.68 ms CPU |

- Mean path length on random queries: **5.40 nodes**; both evaluators return identical
  field values (max difference `0.0`), confirming the additive model is unchanged.
- Analytic-gradient normals (10,000 surface-band points): **8.05 ms** vs **21.09 ms**
  for four full field evaluations (**2.62× faster**, 1 vs 4 field evals);
  normal angle error vs dense central differences: mean **4.32°**, median **2.70°**,
  p90 **9.46°** (surface-band sample includes sharp/near-boundary points).
- The denser CPU trilinear dense baseline (14.68 ms at 160×120) is shown as an
  offline reference, not a GPU comparison.

### (b) Calibrated execution-cost model

Measured CPU/offline kernel timings (160k synthetic evaluations, per eval):

| Kernel | ns/eval (median) | Calibrated units (quadratic = 5) | Hand constant in source |
|---|---:|---:|---:|
| constant | 1.16 | **0.09** | 1.0 (`SelfOptimizingBuilder`) |
| linear | 17.43 | **1.36** | 2.0 |
| quadratic | 64.18 | **5.00** (anchor) | 5.0 |
| trilinear | 50.86 | **3.96** | 12.0 (adaptive predictive) |
| spectral K=8 | 81.52 | **6.35** | 21.0 |
| spectral K=4 / K=12 | 49.96 / 124.10 | — | 5+2K |

- Op-feature NNLS fit over 7 kernel families: weights
  `[base=0.0, coeff_load=2.21, arith_term=1.96, trig_call=6.81]` ns,
  **R² = 0.984**, **MAE = 4.28 ns**. Leave-one-out relative errors range
  `-24.6% … +100%` (constant is corner case at ~1 ns; non-constant families
  within about ±25%).
- Traversal/ray cost model over 10 measured query/ray runs:
  `time_ms = -0.262 + 9.56e-5*field_evals + 6.95e-5*model_evals + 0.385*outer_calls`,
  **R² = 0.992**, **MAE = 2.33 ms**; leave-one-out relative errors `-33% … +22%`.
  This is a CPU offline model, not a GPU calibration.
- **Existing encoded hand-cost payload comparison** (GPU timings are from
  `assets/algorithms/comparison.json` and are explicitly **GPU**, single RADV device):
  - `adaptive.sdfc`: 6,457 nodes; hand evalCost mean **10.785**, total **69,636**
    (hybrid 1,581 @ 8; recursive 288 @ 10; predictive 4,351 @ 12; gpu_texture 237 @ 8).
    Calibrated CPU units: mean **4.263**, total **27,526**.
  - `self_optimizing.sdfc`: 29,681 nodes; hand evalCost mean **7.005**, total **207,914**
    (constant 138 @ 1; linear 840 @ 2; quadratic 19,440 @ 5; spectral 3,219 @ 21;
    wavelet/trilinear 6,011 @ 6.8; primitive/expression/composed 33 nodes).
    Calibrated CPU units: mean **4.811**, total **142,782**.
  - Measured **GPU** finest ray time ratio `self_optimizing / adaptive`:
    **1.50×** (202.19 ms vs 134.37 ms).
  - Hand *mean* per-node cost ranks `adaptive/self_optimizing = 1.54×` (opposite
    direction to measured GPU time), while hand *total* node cost ratio is
    `0.335×` (self/adaptive 2.99×). Calibrated CPU total ratio is `0.193×`
    (self/adaptive **5.19×**). The gap is explained by node count (4.6× more
    self-optimizing nodes), traversal/correction/fallback differences and the fact
    that hand constants do not model traversal or GPU hardware; this is the
    intended evidence that hand `evalCost` is not calibrated execution cost.

### Model-order selection experiment (fixed 17,879 rabbit leaves)

Speed-preset objective, target error 0.004, constrained candidates const/linear/quadratic:

| Selection | const / linear / quadratic leaves | raw bytes | zlib bytes | query RMS vs dense | measured CPU query (20k) |
|---|---:|---:|---:|---:|---:|
| hand cost (1/2/5) | 2,477 / 7,346 / 8,056 | 545,698 | 403,781 | 0.000657 | 13.23 ms |
| calibrated cost (0.09/1.36/5) | 3,398 / 7,752 / 6,729 | **526,090 (-3.59%)** | **380,717** | 0.000699 | **12.92 ms (1.025×)** |

Calibrated selection shifts low-order coefficients cheaper, reducing raw bytes by
3.59% and predicted calibrated work by 1.35%, at a small accuracy cost
(0.000657 → 0.000699 RMS). The measured CPU speedup (1.025×) is small and near
run-to-run timing noise, so it is reported as a modest measured improvement rather
than a strong claim.

### Compact cell/metadata byte accounting

Main quadratic hierarchy: **20,433 nodes**, **17,879 leaves**, **463 pages**.

| Component | Bytes | % of raw |
|---|---:|---:|
| global header (32 B) | 32 | 0.00% |
| level tables + sparse presence bitsets | 4,778 | 0.71% |
| page directory (8 B × 463) | 3,704 | 0.55% |
| page headers (16 B × 463) | 7,408 | 1.10% |
| page presence masks (8 B × 463) | 3,704 | 0.55% |
| cell records (12 B × 20,433) | 245,196 | 36.41% |
| int16 coefficient pool (aligned 4 B) | 408,660 | 60.68% |
| **raw runtime image** | **673,482 B (32.96 B/node)** | 100% |
| **zlib-compressed stream** | **537,266 B** | raw/zlib = 1.25× |

Int16 per-cell quantization leaves accuracy essentially unchanged:
random-query RMS **0.0005674** (float 0.0005674), surface-band RMS **0.0009563**
(float 0.0009564); max surface error 0.008982 vs 0.008981 float.

Existing payload comparison (from `assets/algorithms/comparison.json`; GPU memory
and runtime bytes are existing published measurements, not this prototype):

| Codec | stored field B | runtime field B | runtime/ stored | runtime B/node | GPU asset B | GPU finest ms |
|---|---:|---:|---:|---:|---:|---:|
| adaptive (6,457 nodes) | 736,740 | 1,052,584 | 1.43× | 163.0 | 1,623,512 | 134.37 |
| self_optimizing (29,681) | 1,732,120 | 1,732,120 | 1.00× | 58.4 | 4,346,760 | 202.19 |
| symbol (3,745) | 358,449 | 445,552 | 1.24× | 119.0 | 776,492 | 239.18 |
| block_transform (1) | 516,396 | 12,582,976 | **24.37×** | 12.58 MB | 12,584,452 | 14.16 |
| tensor_train (1) | 592,496 | 8,388,672 | **14.16×** | 8.39 MB | 8,390,148 | 13.68 |
| gpu_texture (1) | 1,048,640 | 1,048,640 | 1.00× | 1.05 MB | 1,050,116 | 17.40 |
| neural_lod_mimic (2,049) | 172,052 | 172,052 | 1.00× | 84.0 | 361,984 | 644.73 |
| **XDF proto raw** | — | **673,482** | **1.25× vs zlib** | **32.96** | n/a (CPU) | n/a (CPU) |

The prototype's compact cell/metadata layout is **4.9× fewer runtime bytes/node
than adaptive** (33.0 vs 163.0 B/node) and **1.77× fewer than self_optimizing**
(33.0 vs 58.4 B/node), with coefficient pool + cell records = 97% of raw bytes and
page/level overhead < 4%. Raw runtime is 673 KB (zlib 537 KB); disk→runtime
expansion is 1.25× raw/zlib, well under the design target of ≤ 2×, while the raw
673 KB is slightly above the 600 KB design target and zlib 537 KB is within it.
These are prototype CPU bytes, not an integrated GPU payload.

## Limitations / caveats

- All prototype timings are **CPU/offline Python/NumPy**, not GPU timings; they
  do not capture GPU warp divergence, register pressure, cache coalescing,
  instruction throughput, or hardware texture filtering. Calibrated weights are an
  offline surrogate and must be re-fitted on GPU using timestamp queries.
- The prototype hierarchy uses one quadratic model family and local validation
  samples only; it does not implement certified conservative bounds, sign-safe
  classification, smooth C1 midplane blending, temporal LOD activation, XIR/SPIR-V
  specialization, or FLDD serialization/loader validation.
- The ray marcher is a simple CPU sphere tracer with a synthetic camera, not the
  repository's GPU renderer; hit agreement is against dense trilinear CPU marching
  under the same camera/eps/steps.
- Existing adaptive/self_optimizing decoded hand-cost payloads are real assets at
  this HEAD, but mapping their model families (including primitive/expression/
  composed and BC4/predictive details) to measured kernels uses proxies; these
  unmapped families are a tiny fraction (<4% adaptive, <0.2% self_optimizing).
- Selection uses one scene, one fixed hierarchy, one target error, and one weight
  preset; tie-breaking/measurement noise is visible and conclusions should be
  validated across shapes, tolerances, objectives, and actual GPU render passes.
- No existing source/report/web files were modified, and no web rebuild was run,
  per the task's new-directory-only constraint; this prototype is not registered
  as a benchmark codec and does not alter `assets/algorithms/comparison.json`.
