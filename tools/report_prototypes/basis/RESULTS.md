# Mathematical Basis Benchmark Laboratory — Results

Standalone, reproducible CPU/offline research prototype for `docs/report/mathematical_basis_benchmark.tex`.
It implements and benchmarks genuinely different local SDF representations under the same geometry, partition, training, held-out, quantization and hierarchical-residual protocol. It does **not** modify production codecs, shaders, FLDD types, `.sdfc` serialization, the 24-codec benchmark or any existing algorithm.

- Code: `tools/report_prototypes/basis/` (`common.py`, `models.py`, `serialization.py`, `experiment.py`, `mesh_bvh.py`, `run_basis.py`, `test_basis.py`)
- Machine-readable results: `assets/prototypes/basis_results.json`
- Figures: `docs/report/figures/prototypes/basis_*.png` (10 figures)
- Implementation plan: `docs/BASIS_LAB_PLAN.md`

## Reproduce

From the repository root:

```bash
python3 tools/report_prototypes/basis/run_basis.py
python3 -m unittest discover -s tools/report_prototypes/basis -p 'test_*.py' -v
```

The full run is deterministic (base seed `20261230`) and took **244.0 s** in the recorded environment. The quick smoke run is `python3 tools/report_prototypes/basis/run_basis.py --quick` (not the reported dataset).

## Environment

- Python 3.12.4, NumPy 2.5.3, Matplotlib/Pillow available in the environment.
- Platform: `Linux-6.8.0-155-generic-x86_64-with-glibc2.39` (`x86_64`).
- Recorded UTC timestamp: `2026-12-30T00:42:57Z`.
- All timings are **CPU Python/NumPy offline prototype wall-clock** measurements; no GPU/Vulkan timing is claimed.

## Methods

- **constant** — 1 coefficient; exact zero gradient.
- **linear** — 4 monomial coefficients; analytic constant gradient.
- **quadratic** — 10 total-degree-2 monomial terms matching the production local quadratic; analytic gradient.
- **hermite_shared** — 32 shared corner values+gradients per cell (shared vertex pool across siblings), reconstructed as a 64-term tensor-product cubic Hermite patch with finite-difference mixed/third derivatives; analytic gradient.
- **hermite_tricubic** — 64-term full tensor-product cubic Hermite least-squares fit; analytic gradient.
- **chebyshev** — Total-degree Chebyshev recurrence, adaptive degree 1–4 selected per cell, sparse term masks, analytic derivative recurrence.
- **legendre** — Total-degree Legendre recurrence, adaptive degree 1–4, sparse term masks, analytic derivative recurrence.
- **bernstein** — Tensor-product Bernstein, adaptive degree 1–3, de Casteljau evaluation, derivative control-net analytic gradient, convex-hull value bounds and difference-net derivative bounds.
- **wendland_rbf** — Compact Wendland φ_{3,1} with 9 shared centres (8 inset corners + origin), adaptive support radius from 4 candidates, linear polynomial reproduction, sparse per-query active-centre masks, analytic gradient.
- **tensor_train** — 5³ local tensor-train SVD, adaptive rank 1–3, factored separable multilinear evaluation and analytic gradient.

All methods use the same error-driven partition (127 leaves, 145 nodes per geometry), the same 5³ uniform local training lattice (125 scalar reference samples per cell), and the same held-out validation/test sets. Hermite estimates corner gradients from those same scalar samples via deterministic five-point Lagrange differentiation (no external gradient values used in fitting).

## Protocol summary

- Domain `[-0.62,0.62]³`; geometries: rabbit, sphere, box, torus, capsule, thin_slab, disconnected, high_curvature (7 exact analytic SDFs + Stanford rabbit trilinear 128³ reference grid with 12,000 RSFC surface samples).
- 2000 uniform volume + 2000 near-surface held-out points per geometry; 13824 occupancy grid points; deterministic seeds.
- Storage modes: `fp32, fp16, int16, int8, sparse_int16, sparse_int8`; sparse relative threshold `0.01`. Primary mode for main tables: `int16`.
- Serialization: deterministic binary blobs include a shared tree, method metadata, cell records, shared dictionaries/pools, quantization scales/masks and coefficients; import validates magic/version/ranges/length and is checked against the fitted/decoded model.
- Hierarchical experiment: same tree, root absolute + child additive residual `D_child = D_parent + R_child`; same 125 local samples per node; leaf-only flat assets compared against all-node hierarchical assets.
- Safety: empirical fit-sample error, held-out maximum, conservative approximation bound `e_fit + (L_ref + L_model_path) r_cov` with corrected 5³ covering radius `r_cov = sqrt(3)/4 · cell_half` under the stated Lipschitz assumption on the reference field and real-arithmetic evaluation; separate quantization bounds; boundary value/normal jumps on adjacent leaf faces. 0 conservative-bound violations and 0 quantization-bound violations across the checked flat records.

## Headline findings

- **Best mean SDF RMS:** hermite_tricubic (0.0024322)
- **Best mean surface RMS:** hermite_tricubic (0.0029615)
- **Best mean normal error (deg):** hermite_tricubic (5.477)
- **Rabbit quadratic SDF RMS / bytes:** 0.012351 / 7441
- **Rabbit Chebyshev SDF RMS / bytes:** 0.0063453 / 13828
- **Rabbit parent-quadratic hierarchical SDF RMS / bytes:** 0.012351 / 7999
- **Conservative bound violations (flat):** 0
- **Quantization bound violations (flat):** 0

Hierarchical residual fitting did **not** reduce total coefficient count or bytes at equal error for the closed polynomial bases on this fixed partition: for quadratic, hierarchical parent-predicted total equals flat quadratic error but adds root/internal models (`7,441 → 7,799` B on rabbit); Chebyshev hierarchical increases bytes (`13,828 → 15,304` B) with essentially unchanged error; Bernstein/Hermite/TT/RBF hierarchical also increase bytes. Flat leaf-only remains more compact on this partition, while hierarchical assets provide multi-level LOD reconstruction (e.g. rabbit Chebyshev depth 0→3 SDF RMS 0.0419→0.00635 at 35→5030 active coefficients).

## Aggregate comparison (mean across 8 geometries, int16 primary mode)

| Method | SDF RMS | Surface RMS | Normal mean° | Sign mismatch | IoU | Bytes | zlib B | Coeffs | Compression vs 8MiB | Value ops | Grad ops | Coeff loads | CPU value µs | CPU grad µs | Conservative bound | Bound/heldout ratio | Boundary jump RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| constant | 0.09148 | 0.10210 | 90.00 | 0.1884 | 0.3376 | 5155 | — | 127 | 1627.3× | 0.0 | 0.0 | 1.0 | 2.3 | 3.4 | 0.343 | 1.4 | 0.1121 |
| linear | 0.01883 | 0.02180 | 23.51 | 0.0733 | 0.7123 | 5917 | — | 508 | 1417.7× | 6.0 | 3.0 | 4.0 | 2.8 | 4.0 | 0.231 | 3.1 | 0.0166 |
| quadratic | 0.00710 | 0.00874 | 12.21 | 0.0283 | 0.9166 | 7441 | — | 1270 | 1127.3× | 25.0 | 20.0 | 10.0 | 4.3 | 7.2 | 0.236 | 9.3 | 0.0057 |
| hermite_shared | 0.01469 | 0.01766 | 11.97 | 0.0574 | 0.7992 | 8469 | — | 1018 | 990.6× | 180.0 | 400.0 | 32.0 | 20.3 | 40.5 | 0.342 | 6.8 | 0.0069 |
| hermite_tricubic | 0.00243 | 0.00296 | 5.48 | 0.0081 | 0.9872 | 21157 | — | 8128 | 396.5× | 126.0 | 336.0 | 64.0 | 19.3 | 38.5 | 0.492 | 73.8 | 0.0012 |
| chebyshev | 0.00284 | 0.00326 | 6.37 | 0.0098 | 0.9765 | 12308 | — | 3640 | 685.3× | 129.3 | 387.8 | 28.3 | 18.9 | 52.9 | 0.246 | 33.4 | 0.0020 |
| legendre | 0.00284 | 0.00326 | 6.37 | 0.0098 | 0.9765 | 12308 | — | 3640 | 685.3× | 129.5 | 388.5 | 28.4 | 20.8 | 58.8 | 0.246 | 33.3 | 0.0021 |
| bernstein | 0.00246 | 0.00297 | 5.51 | 0.0081 | 0.9872 | 18088 | — | 6530 | 469.4× | 323.7 | 665.5 | 56.0 | 10.4 | 31.1 | 0.492 | 41.2 | 0.0012 |
| wendland_rbf | 0.00911 | 0.01023 | 16.20 | 0.0322 | 0.9250 | 8547 | — | 1651 | 981.5× | 141.0 | 213.0 | 13.0 | 6.0 | 12.2 | 0.377 | 9.5 | 0.0093 |
| tensor_train | 0.00407 | 0.00504 | 8.40 | 0.0153 | 0.9595 | 19439 | — | 7142 | 445.0× | 54.5 | 163.6 | 23.2 | 13.4 | 26.3 | 0.196 | 11.7 | 0.0022 |

## Rabbit per-method measurements (int16, flat)

| Method | SDF RMS | SDF max | Surface RMS | Surface max | Normal mean° | Normal max° | Sign mismatch | IoU | Bytes | Coeffs | Nonzero | Value/Grad ops | Loads | CPU value/grad µs | Cons. bound | Boundary jump RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| constant | 0.08197 | 0.25008 | 0.08369 | 0.27096 | 90.00 | 180.00 | 0.2070 | 0.4520 | 5,155 | 127 | 127 | 0.0/0.0 | 1.0 | 1.7/2.6 | 0.404 | 0.1075 |
| linear | 0.02282 | 0.11745 | 0.02634 | 0.14058 | 36.17 | 176.22 | 0.1057 | 0.7779 | 5,917 | 508 | 508 | 6.0/3.0 | 4.0 | 3.4/5.5 | 0.310 | 0.0222 |
| quadratic | 0.01235 | 0.06444 | 0.01467 | 0.07948 | 24.57 | 177.29 | 0.0558 | 0.8823 | 7,441 | 1,270 | 1,270 | 25.0/20.0 | 10.0 | 6.7/9.6 | 0.320 | 0.0110 |
| hermite_shared | 0.02421 | 0.14892 | 0.03042 | 0.13982 | 26.58 | 166.91 | 0.0823 | 0.8256 | 8,617 | 1,092 | 1,092 | 180.0/400.0 | 32.0 | 26.5/51.6 | 0.469 | 0.0131 |
| hermite_tricubic | 0.00594 | 0.04011 | 0.00709 | 0.03692 | 15.91 | 177.99 | 0.0253 | 0.9352 | 21,157 | 8,128 | 8,128 | 126.0/336.0 | 64.0 | 21.5/45.7 | 1.009 | 0.0028 |
| chebyshev | 0.00635 | 0.03760 | 0.00736 | 0.02952 | 16.70 | 176.00 | 0.0275 | 0.9391 | 13,828 | 4,400 | 4,389 | 157.5/472.6 | 34.9 | 26.8/82.8 | 0.416 | 0.0047 |
| legendre | 0.00635 | 0.03760 | 0.00736 | 0.02953 | 16.70 | 176.00 | 0.0275 | 0.9391 | 13,828 | 4,400 | 4,397 | 157.7/473.2 | 34.9 | 27.5/104.1 | 0.416 | 0.0047 |
| bernstein | 0.00594 | 0.04011 | 0.00709 | 0.03692 | 15.91 | 177.98 | 0.0253 | 0.9352 | 21,062 | 8,017 | 8,017 | 377.6/782.1 | 63.9 | 9.8/38.6 | 1.009 | 0.0028 |
| wendland_rbf | 0.01374 | 0.07596 | 0.01532 | 0.06725 | 27.77 | 170.97 | 0.0568 | 0.8781 | 8,547 | 1,651 | 1,651 | 141.0/213.0 | 13.0 | 9.0/19.8 | 0.545 | 0.0167 |
| tensor_train | 0.00619 | 0.03717 | 0.00740 | 0.03237 | 16.60 | 170.18 | 0.0267 | 0.9327 | 23,925 | 9,385 | 9,379 | 71.8/215.4 | 29.9 | 20.0/39.7 | 0.261 | 0.0043 |

## Hierarchical residual experiment (rabbit, int16)

| Method | Flat bytes | Hier bytes | Flat SDF RMS | Hier SDF RMS | Hier coefficients | Hier boundary jump | LOD depth 0→max SDF RMS |
|---|---:|---:|---:|---:|---:|---:|---|
| constant | 5,155 | 5,389 | 0.08197 | 0.08197 | 145 | 0.1075 | 0.26553 → 0.18236 → 0.08806 → 0.08197 |
| linear | 5,917 | 6,259 | 0.02282 | 0.02282 | 580 | 0.0222 | 0.25029 → 0.07388 → 0.02775 → 0.02282 |
| quadratic | 7,441 | 7,999 | 0.01235 | 0.01235 | 1,450 | 0.0110 | 0.06966 → 0.03556 → 0.01458 → 0.01235 |
| parent_quadratic | — | 7,999 | — | 0.01235 | 1,450 | 0.0110 | 0.06966 → 0.03556 → 0.01458 → 0.01235 |
| hermite_shared | 8,617 | 10,799 | 0.02421 | 0.02783 | 1,976 | 0.0164 | 0.14380 → 0.05975 → 0.03190 → 0.02783 |
| hermite_tricubic | 21,157 | 23,659 | 0.00594 | 0.00594 | 9,280 | 0.0028 | 0.03903 → 0.01837 → 0.00681 → 0.00594 |
| chebyshev | 13,828 | 15,304 | 0.00635 | 0.00635 | 5,030 | 0.0047 | 0.04192 → 0.01990 → 0.00751 → 0.00635 |
| legendre | 13,828 | 15,304 | 0.00635 | 0.00635 | 5,030 | 0.0047 | 0.04192 → 0.01990 → 0.00751 → 0.00635 |
| bernstein | 21,062 | 23,656 | 0.00594 | 0.00594 | 9,206 | 0.0028 | 0.03903 → 0.01837 → 0.00681 → 0.00594 |
| wendland_rbf | 8,547 | 9,231 | 0.01374 | 0.01258 | 1,885 | 0.0151 | 0.06287 → 0.02668 → 0.01402 → 0.01258 |
| tensor_train | 23,925 | 27,139 | 0.00619 | 0.00600 | 10,875 | 0.0042 | 0.05591 → 0.01921 → 0.00711 → 0.00600 |

## Quantization sensitivity (rabbit, flat)

| Method | fp32 B/RMS | fp16 B/RMS | int16 B/RMS | int8 B/RMS | sparse_int16 B/RMS | sparse_int8 B/RMS |
|---|---:|---:|---:|---:|---:|---:|
| constant | 4,901/0.08197 | 4,647/0.08197 | 5,155/0.08197 | 5,028/0.08201 | 5,790/0.08197 | 5,663/0.08201 |
| linear | 6,425/0.02282 | 5,409/0.02282 | 5,917/0.02282 | 5,409/0.02288 | 6,550/0.02282 | 6,043/0.02288 |
| quadratic | 9,473/0.01235 | 6,933/0.01235 | 7,441/0.01235 | 6,171/0.01239 | 8,039/0.01237 | 6,851/0.01241 |
| hermite_shared | 10,797/0.02421 | 8,613/0.02421 | 8,617/0.02421 | 7,525/0.02441 | 8,602/0.02415 | 7,588/0.02441 |
| hermite_tricubic | 36,905/0.00594 | 20,649/0.00594 | 21,157/0.00594 | 13,029/0.00612 | 21,609/0.00612 | 14,017/0.00628 |
| chebyshev | 22,120/0.00635 | 13,320/0.00635 | 13,828/0.00635 | 9,428/0.00647 | 10,907/0.00663 | 8,536/0.00668 |
| legendre | 22,120/0.00635 | 13,320/0.00635 | 13,828/0.00635 | 9,428/0.00638 | 11,567/0.00644 | 8,866/0.00646 |
| bernstein | 36,588/0.00594 | 20,554/0.00594 | 21,062/0.00594 | 13,045/0.00595 | 22,444/0.00594 | 14,492/0.00595 |
| wendland_rbf | 11,341/0.01374 | 8,039/0.01374 | 8,547/0.01374 | 6,896/0.01375 | 9,195/0.01375 | 7,601/0.01375 |
| tensor_train | 42,187/0.00619 | 23,417/0.00619 | 23,925/0.00619 | 14,540/0.00694 | 22,857/0.00700 | 14,885/0.00741 |

FP16 often stores fewer bytes than int16 at nearly identical error because per-cell fixed-point scales add 4 B per model while FP16 has no scale header; 8-bit and sparse modes reduce bytes further with modest error increases for well-scaled bases (notably Bernstein and Chebyshev) and larger degradation for TT cores. All checked quantization error bounds dominate the measured decode error (0 violations).

## Progressive coefficient/rank activation (rabbit, flat, sparse_int16 stages)

| Method | Rules | Active fraction → (bytes, held-out SDF RMS) |
|---|---|---|
| chebyshev | sorted coefficient magnitude prefix | 25% → (8,427 B, 0.01150), 50% → (10,689 B, 0.00735), 75% → (12,951 B, 0.00644), 100% → (14,965 B, 0.00635) |
| bernstein | sorted coefficient magnitude prefix | 25% → (10,550 B, 0.12025), 50% → (14,560 B, 0.07306), 75% → (18,570 B, 0.03413), 100% → (22,574 B, 0.00594) |
| tensor_train | sorted core-entry magnitude prefix (approximate rank activation) | 25% → (11,667 B, 0.13290), 50% → (16,421 B, 0.02254), 75% → (21,175 B, 0.00941), 100% → (25,683 B, 0.00619) |

## Rabbit exact-triangle-mesh validation subset

Exact BVH closest-triangle distance on a deterministic held-out subset (512 volume points + 512 RSFC points; sign from reference grid): reference-grid signed-distance error vs exact = RMS 0.000185, max 0.002203; exact unsigned distance of the RSFC subset = median 1.088e-08, mean 2.103e-04, max 0.02952. The few RSFC outliers explain the nonzero mean while the median confirms points lie on the mesh to ~1e-8.

| Method | Exact-mesh volume RMS vs signed exact | Exact-mesh volume max | Surface-sample |value| RMS | Surface-sample |value| max |
|---|---:|---:|---:|---:|
| constant | 0.08024 | 0.20585 | 0.08330 | 0.27096 |
| linear | 0.01813 | 0.06340 | 0.02585 | 0.08824 |
| quadratic | 0.00937 | 0.03362 | 0.01432 | 0.05658 |
| hermite_shared | 0.01761 | 0.11130 | 0.03042 | 0.11626 |
| hermite_tricubic | 0.00359 | 0.01796 | 0.00695 | 0.03034 |
| chebyshev | 0.00460 | 0.02370 | 0.00732 | 0.02612 |
| legendre | 0.00460 | 0.02369 | 0.00732 | 0.02612 |
| bernstein | 0.00359 | 0.01796 | 0.00695 | 0.03034 |
| wendland_rbf | 0.01051 | 0.04571 | 0.01535 | 0.06200 |
| tensor_train | 0.00411 | 0.01969 | 0.00723 | 0.02872 |

Exact-mesh confirmation agrees with the 128³ grid ordering (Hermite tricubic/Bernstein lowest error, Chebyshev close, quadratic larger; RBF/Hermite-shared dominated by quadratic on this protocol).

## Safety, boundary continuity and certification notes

- **Conservative local approximation bounds:** computed with corrected 5³ covering radius and computed model Lipschitz bounds; all 80 flat primary records satisfy bound ≥ held-out max (0 violations), but bounds are loose (ratio 1.4× for constant up to 73.8× for Hermite tricubic). These are bounds on the stored polynomial/model under real arithmetic and the stated reference Lipschitz constant, not a GPU binary32 proof and not a bound on exact mesh SDF beyond the reference.
- **Quantization bounds:** 0 of 480 flat mode checks have bound below measured decode error; bounds remain conservative.
- **Boundary continuity:** no basis is continuous across cell faces without blending/shared constraints; measured adjacent-leaf value-jump RMS ranges from ~0.00117 (Hermite tricubic) and ~0.00123 (Bernstein) to ~0.00570 (quadratic), ~0.00931 (RBF), ~0.112 (constant). Shared Hermite vertices still require face compatibility/blending; their value jump ~0.00690 is not automatically below quadratic.
- **Certification potential:** Bernstein has the most direct mathematical certification path (convex-hull range, difference-net derivative bounds, tight control-coefficient quantization bounds, subdivision/degree reduction); Chebyshev/Legendre convert to Bernstein controls offline; Hermite is most valuable for smooth normals/geometry but has expensive conservative bounds; RBF/TT have derivative/interval bounds but no stored native-space approximation certificate.

## Final ranked comparison (per requested categories)

1. **Best geometric accuracy (SDF/surface):** `hermite_tricubic` (mean SDF RMS 0.00243; rabbit 0.00594) followed by `bernstein` (0.00246), with `chebyshev` best among lower-complexity polynomials (0.00284).
2. **Best compression ratio:** simplest baselines `constant`/`linear`/`quadratic` have the smallest bytes but higher error; among accurate candidates, **Chebyshev/Legendre** is the most compact (mean 12,308 B, 685× vs dense) versus Bernstein 18,088 B and Hermite tricubic 21,157 B; TT is 19,439 B with worse error.
3. **Best evaluation efficiency:** `constant`/`linear`/`quadratic` lowest arithmetic and CPU time; among high-accuracy families **Tensor train** has lowest theoretical value ops (54.5/query) but Bernstein/Hermite/Cheb differ in loads/CPU (Bernstein de Casteljau is fast in vectorized NumPy but 324 ops; Cheb 129 ops). For a uniform GPU kernel, quadratic remains the efficiency reference; Chebyshev is the cheapest high-accuracy polynomial (129 value ops, 28 loads).
4. **Best normal accuracy:** `hermite_tricubic` (mean 5.48°), narrowly `bernstein` (5.51°), then Chebyshev (6.37°), all far better than quadratic (12.21°); RBF/shared Hermite are worse.
5. **Best hierarchical residual representation:** no family reduced total bytes/coefficients at equal error on the fixed partition; `parent_quadratic` exactly matches flat quadratic error with extra internal coefficients; Cheb/Legendre hierarchical has same error but 10% more bytes. If LOD multi-level reconstruction is required, hierarchical Chebyshev/Bernstein/Hermite provide useful cutoff ladders at measured cost.
6. **Best mathematical certification potential:** **Bernstein** (direct convex-hull/difference-net/quantization bounds/subdivision), with Chebyshev/Legendre convertible to Bernstein; Hermite cubic convertibility second; TT corner interval bounds limited; RBF lacks a stored native-space fit certificate.
7. **Best candidate for Vulkan implementation:** **Chebyshev (total-degree adaptive, sparse mask, analytic recurrence gradient)** among the high-accuracy candidates, with Bernstein as the certification companion/alternative if tighter bounds justify its 39/126 lerp cost. Hermite tricubic is a later candidate for normal-critical rendering if storage budget allows; RBF and local TT are not recommended as first GPU paths from these measurements.

The winning candidate over the existing parent-predicted quadratic baseline is **Chebyshev/Legendre (Pareto improvement, not strict all-axis dominance)**: on rabbit int16 it reduces SDF RMS 0.01235→0.00635, surface RMS 0.01467→0.00736 and normal error 24.57°→16.70° at 1.86× bytes (7,441→13,828 B), and remains the most compact accurate representation; however its theoretical arithmetic (~5× quadratic) and CPU time are higher and it does not reduce byte count. Strict byte dominance by any candidate was not observed. The unresolved gaps are per-cell quantization metadata, fixed-cell-partition evaluation (no adaptive cell budget in this lab), and lack of GPU implementation/timing; these must be tested before a production XDF codec decision. The report recommends Chebyshev as the primary XDF integration candidate and Bernstein as a certificate layer/evaluation alternative, subject to those limitations.

![Held-out SDF RMS (int16 primary storage) for every representation and geometry.](../../../docs/report/figures/prototypes/basis_error_comparison.png)

*Held-out SDF RMS (int16 primary storage) for every representation and geometry.*

![Surface RMS and mean normal angular error (int16 primary storage), averaged across geometries.](../../../docs/report/figures/prototypes/basis_surface_normal.png)

*Surface RMS and mean normal angular error (int16 primary storage), averaged across geometries.*

![Serialized size versus held-out SDF RMS (int16): memory/accuracy Pareto comparison.](../../../docs/report/figures/prototypes/basis_memory_accuracy_pareto.png)

*Serialized size versus held-out SDF RMS (int16): memory/accuracy Pareto comparison.*

![Coefficient counts, non-zero decoded counts and actual serialized bytes (int16).](../../../docs/report/figures/prototypes/basis_sparsity_storage.png)

*Coefficient counts, non-zero decoded counts and actual serialized bytes (int16).*

![Quantization sensitivity across fp32, fp16, int16, int8 and sparse int16/int8 storage modes.](../../../docs/report/figures/prototypes/basis_quantization_sensitivity.png)

*Quantization sensitivity across fp32, fp16, int16, int8 and sparse int16/int8 storage modes.*

![Flat leaf-only versus additive parent-predicted hierarchical residual representations (int16).](../../../docs/report/figures/prototypes/basis_hierarchical_residual.png)

*Flat leaf-only versus additive parent-predicted hierarchical residual representations (int16).*

![Theoretical arithmetic operations, coefficient loads and CPU evaluation time (not GPU timing).](../../../docs/report/figures/prototypes/basis_evaluation_complexity.png)

*Theoretical arithmetic operations, coefficient loads and CPU evaluation time (not GPU timing).*

![Adjacent-cell value jumps and held-out empirical maxima versus conservative local bounds.](../../../docs/report/figures/prototypes/basis_safety_boundary.png)

*Adjacent-cell value jumps and held-out empirical maxima versus conservative local bounds.*

![Spatial error distribution on the rabbit z=0 slice across representative representations (int16).](../../../docs/report/figures/prototypes/basis_spatial_error_maps.png)

*Spatial error distribution on the rabbit z=0 slice across representative representations (int16).*

![Progressive coefficient/rank activation error versus active fraction on the rabbit.](../../../docs/report/figures/prototypes/basis_progressive_activation.png)

*Progressive coefficient/rank activation error versus active fraction on the rabbit.*

