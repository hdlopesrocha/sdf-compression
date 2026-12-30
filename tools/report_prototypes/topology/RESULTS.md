# Topology-Aware SDF Compression Prototype Results

- Report: `docs/report/topology_aware_sdf_compression.tex`
- Status: **completed**
- Reproduce from repository root: `python3 tools/report_prototypes/topology/run_prototype.py`
- Measured total prototype wall time: **49.17 s** (CPU Python 3.12.4, NumPy 2.5.3; no GPU numbers).
- Dependencies: Python 3 + NumPy + Matplotlib only; no SciPy/skimage/trimesh required.
- All prototype measurements below are clearly separated from committed artifact values read from `assets/algorithms/comparison.json`.

## Method

1. **SDFC decoding.** `topology_core.decode_sdfc_field` parses SDFC v1.6 FLDD sections: `none.sdfc` evaluator type 1 (FP32 dense grid) and `uniform16.sdfc` evaluator type 2 (FP16 dense grid), both 128^3 over [-0.62, 0.62]^3. `rabbit.sdfc` RGRD reference grid is parsed only as a cross-check (max abs diff 0.0 vs `none`).
2. **Voxel topology metrics.** Convergent DFS component labeling for 6- and 26-connectivity; bounded cavities as empty 6-connected components on a padded grid; Euler characteristic of the closed cubical complex via V-E+F-C; Betti tuple β0 = 26-connected components, β2 = cavities, β1 = β0 + β2 - χ. Thin proxy matches the repository's ±2-voxel axis heuristic plus a two-sided thin-core variant for sampling strata. All are empirical grid-resolution estimates, not certificates.
3. **Synthetic analytic suite.** Sphere, torus, two disconnected spheres, nested cavity/shell, thin bridge, thin wall, near-contact pair; expected β tuples: (1,0,0), (1,1,0), (2,0,0), (1,0,1), (1,0,0), (1,0,0), (2,0,0).
4. **Sampling/refinement prototype.** Dyadic adaptive octree on [-1,1]^3 with one exact analytic oracle sample at each leaf centre; budgets are exact leaf counts 127/414/1023 (=1+7k), max depth 6, held-out evaluation on R=64 dyadic grid, offline reference profile at R=32 (32^3 oracle queries per shape, reported separately). Uniform splits shallowest leaves; curvature splits highest curvature-weighted surface profile cells; topology-aware splits leaves with topology-weighted missing/spurious profile occupancy then thin/gap/cavity/component feature cells. Reconstructed field is piecewise-constant per leaf; evaluated on the independent 64^3 grid.
5. **Committed artifact analysis.** Reads all 24 entries and topology-relevant fields from `assets/algorithms/comparison.json`; no artifact file is modified.
6. **Runtime/overhead.** CPU Python timing of `voxel_topology()` on sphere grids R=16..80 and rabbit 128^3; linear least-squares estimator; deterministic byte accounting for optional feature records/bitsets. No fabricated GPU timings.

## 1. Prototype-measured synthetic and rabbit topology metrics

### Synthetic analytic shapes at 64^3 (all 7 match expected Betti tuples)

| shape | expected β | measured β | comp6 | comp26 | cavities | χ | thin-proxy vox |
|---|---|---|---:|---:|---:|---:|---:|
| sphere | (1, 0, 0) | (1, 0, 0) | 1 | 1 | 0 | 1 | 5960 |
| torus | (1, 1, 0) | (1, 1, 0) | 1 | 1 | 0 | 0 | 4600 |
| two_components | (2, 0, 0) | (2, 0, 0) | 2 | 2 | 0 | 2 | 2100 |
| nested_cavity_shell | (1, 0, 1) | (1, 0, 1) | 1 | 1 | 1 | 2 | 10136 |
| thin_bridge | (1, 0, 0) | (1, 0, 0) | 1 | 1 | 0 | 1 | 2576 |
| thin_wall | (1, 0, 0) | (1, 0, 0) | 1 | 1 | 0 | 1 | 3136 |
| near_contact | (2, 0, 0) | (2, 0, 0) | 2 | 2 | 0 | 2 | 3560 |

Resolution sensitivity: at R=16 only `thin_bridge` fails expected topology (splits into 2 components); it resolves from R=24 onward. Thin-proxy voxel count grows with resolution (e.g. 80→2576 for thin_bridge, 112→3560 for near_contact from 16→64), demonstrating resolution sensitivity of the heuristic.

### Decoded rabbit grids (`none.sdfc` / `uniform16.sdfc`)

- Decoded grid: 128^3, bounds [-0.6200000047683716, -0.6200000047683716, -0.6200000047683716] .. [0.6200000047683716, 0.6200000047683716, 0.6200000047683716], node spacing 0.009764. `none` stored field bytes 8,388,672; `uniform16` 4,194,368. `rabbit.sdfc` reference grid max abs diff vs `none`: **0.0**.
- `rabbit.obj` face connectivity: **1 face component**, 69451 triangles, 35947 vertices (used-vertex components 1).
- CPU trilinear reproduction of `topo_mask.comp` at 48^3 (cell centres):

| resolution | reference comp6 / comp26 / cavities | reference β | uniform16 comp6 / comp26 / cavities | uniform16 β | IoU | sign mismatch | thin recall / prec. | SDF RMS / max (world) |
|---|---|---|---|---|---:|---:|---:|---|
| 48^3 | 2 / 1 / 0 | (1, 0, 0) | 2 / 1 / 0 | (1, 0, 0) | 1.0000 | 0.00e+00 | 1.0000 / 1.0000 | 3.03e-05 / 2.30e-04 |
| 64^3 | 1 / 1 / 0 | (1, 0, 0) | 1 / 1 / 0 | (1, 0, 0) | 1.0000 | 0.00e+00 | 1.0000 / 1.0000 | 3.46e-05 / 2.37e-04 |
| 128^3 | 1 / 1 / 1 | (1, 0, 1) | 1 / 1 / 1 | (1, 0, 1) | 1.0000 | 0.00e+00 | 1.0000 / 1.0000 | 5.60e-05 / 2.44e-04 |

Key observation: the committed artifact reports reference components 2/2 at 48^3. The prototype reproduces **2** under 6-connectivity at 48^3, but the second 6-connected component has only **2 voxels**; under 26-connectivity at 48^3, and under both connectivities at 64^3 and native 128^3, it is **1** component. The native 128^3 reference occupancy also has one single-voxel grid cavity (β=(1,0,1)), likely a voxelization/sampling artifact. `uniform16` is occupancy-identical to `none` at all tested resolutions (IoU 1.0, thin recall 1.0, sign mismatch 0); its field difference RMS/max is 5.60e-5 / 2.44e-4 world units at native 128^3.

## 2. Sampling / refinement budget comparison (prototype-measured)

Setup: 7 synthetic shapes, dyadic adaptive octree leaf budgets 127/414/1023 (exact leaf counts = 1+7k), held-out 64^3 validation grid; offline 32^3 reference profile per shape (32,768 oracle queries) is reported separately from leaf-sampling queries (1+8·splits ≈ 8/7·leaves).

| strategy | leaves | exact topology | mean semantic score | mean sign mismatch | mean IoU | mean thin recall | mean leaf-oracle queries | mean build s | mean eval s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 127 | 2/7 | 0.374 | 0.0280 | 0.274 | 0.286 | 145.0 | 0.001 | 0.405 |
| uniform | 414 | 4/7 | 0.441 | 0.0249 | 0.386 | 0.397 | 473.0 | 0.002 | 0.411 |
| uniform | 1023 | 5/7 | 0.485 | 0.0216 | 0.492 | 0.518 | 1169.0 | 0.008 | 0.423 |
| curvature | 127 | 2/7 | 0.411 | 0.0268 | 0.289 | 0.296 | 145.0 | 0.001 | 0.400 |
| curvature | 414 | 2/7 | 0.472 | 0.0222 | 0.447 | 0.507 | 473.0 | 0.003 | 0.419 |
| curvature | 1023 | 5/7 | 0.836 | 0.0182 | 0.627 | 0.684 | 1169.0 | 0.009 | 0.424 |
| topology-aware | 127 | 5/7 | 0.502 | 0.0214 | 0.494 | 0.513 | 145.0 | 0.002 | 0.411 |
| topology-aware | 414 | 7/7 | 0.945 | 0.0153 | 0.681 | 0.789 | 473.0 | 0.005 | 0.419 |
| topology-aware | 1023 | 7/7 | 0.960 | 0.0084 | 0.828 | 0.846 | 1169.0 | 0.014 | 0.427 |

Per-shape critical features at budget 1023 (semantic score in parentheses):

| shape | uniform | curvature | topology-aware |
|---|---|---|---|
| sphere | β=(1, 0, 0) sem=0.95 mis=0.031 | β=(1, 0, 0) sem=0.95 mis=0.030 | β=(1, 0, 0) sem=0.94 mis=0.011 |
| torus | β=(1, 1, 0) sem=0.79 mis=0.029 | β=(1, 1, 0) sem=0.84 mis=0.015 | β=(1, 1, 0) sem=0.89 mis=0.010 |
| two_components | β=(2, 0, 0) sem=0.80 mis=0.011 | β=(2, 0, 0) sem=0.92 mis=0.011 | β=(2, 0, 0) sem=0.93 mis=0.002 |
| nested_cavity_shell | β=(1, 0, 1) sem=0.83 mis=0.039 | β=(1, 0, 0) sem=0.47 mis=0.048 | β=(1, 0, 1) sem=0.95 mis=0.025 |
| thin_bridge | β=(2, 0, 0) sem=0.00 mis=0.011 | β=(1, 0, 0) sem=1.00 mis=0.006 | β=(1, 0, 0) sem=1.00 mis=0.003 |
| thin_wall | β=(1, 0, 0) sem=0.03 mis=0.012 | β=(1, 1, 0) sem=0.67 mis=0.009 | β=(1, 0, 0) sem=1.00 mis=0.004 |
| near_contact | β=(1, 0, 0) sem=0.00 mis=0.018 | β=(2, 0, 0) sem=1.00 mis=0.008 | β=(2, 0, 0) sem=1.00 mis=0.005 |

Topology-aware refinement reaches 7/7 exact Betti matches at leaf budgets 414 and 1023 (5/7 at 127), versus uniform 2/4/5 and curvature 2/2/5 for 127/414/1023. Mean semantic protected-feature score at 1023 is 0.960 (topology-aware) vs 0.836 (curvature) vs 0.485 (uniform); mean thin recall 0.846 vs 0.684 vs 0.518; mean sign mismatch 0.0084 vs 0.0182 vs 0.0216. Curvature sampling does well on high-curvature thin features (thin_bridge) but misses the flat thin wall and fills/breaks the nested cavity; uniform misses the thin bridge and near-contact gap at 1023; topology-aware rebuilds all protected features in this suite.

## 3. Committed 24-codec artifact analysis (committed values, not prototype-measured)

Source: `assets/algorithms/comparison.json`. All values in this section are **committed artifact quantities**; the prototype only parses/derives summary flags from them.

| check | count (of 24) |
|---|---:|
| thresholdSatisfied true | 23 |
| exact component count match | 21 |
| component count mismatch | 3 |
| thresholdSatisfied true despite component mismatch | 2 |
| IoU < 1 | 17 |
| thresholdSatisfied true despite IoU < 1 | 16 |
| thinRecall < 1 | 20 |
| thresholdSatisfied true despite thinRecall < 1 | 19 |
| entries with cavity metric field | 0 |
| entries with Betti/Euler metric field | 0 |
| entries with signMismatch field | 0 |
| entries with per-LOD component metric | 0 |
| entries with per-LOD thinRecall metric | 7 |
| entries with per-LOD cavity/Betti metric | 0 |

Component-mismatch entries:

| codec | components ref/comp | IoU | thinRecall | thresholdSatisfied |
|---|---:|---:|---:|---|
| recursive | 2/3 | 0.9887 | 0.9880 | True |
| analytical | 2/5 | 0.6900 | 0.7045 | False |
| neural_evolutionary | 2/1 | 0.9910 | 0.9918 | True |

`recursive` (2/3) and `neural_evolutionary` (2/1) are marked thresholdSatisfied true; only `analytical` (2/5) is UNSATISFIED (geometry/normal failure). Median IoU is 0.9974 (min 0.6900); median thinRecall 0.9902 (min 0.7045). The artifact contains no cavity, Betti, Euler or sign-mismatch fields; per-LOD fields observed are depthCutoff, gradDev, iou, lod, normalMeanDeg, renderEstimated, renderMs, sdfRms, surfaceMax, surfaceMean, surfaceRms, thinRecall, with per-LOD thinRecall only in 7 LOD-mimic entries and no per-LOD component/cavity/Betti fields.

## 4. Runtime estimator and overhead accounting (measured CPU prototype; no GPU numbers)

- Method: CPU Python 3 prototype voxel_topology() timing on analytic sphere grids; linear least-squares fit total_sec = slope*voxels + intercept. Python 3.12.4, NumPy 2.5.3, platform `Linux-6.8.0-155-generic-x86_64-with-glibc2.39`.
- Linear fit: `total_sec ≈ 1.682e-06 * voxels + 5.843e-03` (seconds).
- Predicted pure-Python topology time: 48^3 = 0.192 s, 64^3 = 0.447 s, 128^3 = 3.532 s; measured rabbit 128^3 `none` = **3.648 s** (1.74 s/Mvox).
- Context only (not a like-for-like GPU/CPU comparison): committed `compressSec` for none/uniform16/symbol/block_transform/neural_evolutionary = {'none': 1.2331, 'uniform16': 1.1334, 'symbol': 4.5859, 'block_transform': 3.7835, 'neural_evolutionary': 15.8674}.
- Byte accounting (estimated, no runtime timing claim): 64 B/feature record → 256 B for 4 features = 0.0061% of uniform16 core bytes (4,195,392 B); dense 48^3 bitset = 13,824 B = 0.33% of uniform16 core bytes; dense 128^3 bitset = 262,144 B = 6.25%. Committed core bytes range min 2,546 B, median 632,394 B, uniform16 4,195,392 B.

## Figures

- `docs/report/figures/prototypes/topology_rabbit_slices.png`
- `docs/report/figures/prototypes/topology_synthetic_slices.png`
- `docs/report/figures/prototypes/topology_metric_table.png`
- `docs/report/figures/prototypes/topology_resolution_sensitivity.png`
- `docs/report/figures/prototypes/topology_sampling_budget.png`
- `docs/report/figures/prototypes/topology_sampling_features.png`
- `docs/report/figures/prototypes/topology_codec_artifact.png`
- `docs/report/figures/prototypes/topology_runtime_overhead.png`

## Limitations

- Voxel-grid topology metrics are empirical estimates at the stated resolution; they are not mathematical certificates and are sensitive to resolution/connectivity and reference sampling.
- The adaptive-octree prototype uses exact analytic SDF oracle samples and piecewise-constant leaf reconstruction on a dyadic 64^3 evaluation grid; it is not a polished surface-fitted codec and does not optimize bytes/RMS jointly.
- The offline reference profile (32^3 analytic oracle queries per shape) is counted separately from leaf-sampling queries; uniform sampling does not use it while curvature and topology-aware strategies share it.
- Thin-feature proxy recall follows the repository's +/-2-voxel axis heuristic; semantic thin/gap/cavity metrics are shape-specific analytic regions.
- Committed codec topology fields are taken from assets/algorithms/comparison.json and are distinct from prototype measurements; the comparison artifact contains no cavity/Betti/Euler fields and no per-LOD component/cavity/Betti fields.
- Runtime numbers are CPU Python wall-clock measurements/estimators only; no GPU timings are fabricated or claimed.

## Prompt 05 addendum (certified geometry & topology preservation)

The Prompt 05 experiment extends these grid topology measurements with adaptive
certification methods, quantization-induced topology stress tests, reach and
zero-set isotopy conditions, LOD interpolation counterexamples, 0D persistent
homology diagnostics and a robust OBJ topology audit. See
`tools/report_prototypes/certtopo/run_certtopo.py`,
`assets/prototypes/certtopo_results.json` and
`docs/report/certified_geometry_topology.tex`. All voxel Betti/Euler/component
metrics remain empirical grid-resolution estimates, never topology certificates.
