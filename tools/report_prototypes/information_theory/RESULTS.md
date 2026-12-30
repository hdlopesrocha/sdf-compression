# Prompt 14 — Geometry Compression at the Information-Theoretic Limit

Generated: `2026-12-30T18:39:49.374109+00:00` · schema `it-geometry-compression-results-v1` · wall time `120.1 s` · dataset hash `81b1ed720ebc7a2a5f6aa51a6a8f79fccc692c362b1c06c808e47163df02daff` (base `ea132138d3ad20e20fd5cba35f4308c49ec18d666d125d65d7d2a1d7ff0df6af`). Peak RSS `111,080` KiB.

All numbers below come from `assets/prototypes/information_theory_results.json`. The prototype separates **conditional mathematical lower bounds**, **statistical estimates**, **empirical codec baselines** and **actual achievable codecs**; empirical estimates are never presented as proven information-theoretic limits. All serialized sizes are complete ITG1 containers (header metadata + payload + CRC) with zlib-6 file size reported alongside raw container bytes.

## Executive summary

- **Dataset/protocol:** deterministic 14-shape dataset (analytical, organic rabbit, aircraft, mechanical, architecture, terrain, repeated, thin, high-curvature, complex topology, procedural and mixed smooth/sharp), identical train/val/test splits and target (surface RMS ≤ 0.025, max ≤ 0.09). Actual complete container bytes, CPU decode/eval time, full geometry metrics and actual Vulkan/SPIR-V execution measured.
- **Existing baselines (E1):** mean complete zlib bytes `4061 B` across 8 baselines; float32 grid `17,653 B` / RMS `0.0087`; USIR grid d18 `6,684 B` / RMS `0.0129`; structural program `340 B` / RMS `0.0452`.
- **MDL selection (E2):** complete-byte MDL selects {'compact_rbf_32': 1, 'compact_rbf_32+residual12_b6': 1, 'grid_b6': 3, 'local_taylor_2x2x2_d3+residual12_b6': 1, 'local_taylor_3x3x3_d3': 1, 'polynomial_implicit_d4+residual12_b6': 1, 'structural_program_p2': 4, 'structural_program_p2+residual12_b6': 2} and averages `1,577 B` at test RMS `0.0171` (9/14 test target passes, 14/14 validation feasible) versus error-only `5,097 B` at `0.0076`: saves `3,519 B` mean for a small measured RMS trade-off. Parameter-count selection picks structural programs everywhere (`340 B`, RMS `0.0452`, only 4/14 pass).
- **Entropy estimators/coding (E4):** plug-in/Miller-Madow/Chao-Shen and conditional entropy/mutual information computed on identical quantized symbols; spatial prediction cuts mean bytes by `31.1%` (zlib), while simple context-Huffman conditioning is mixed: `-260.07142857142935` B for none, `370` B for delta_x, `-158` B for delta_linear (negative = overhead exceeds gain).
- **Structural entropy (E3):** structural bytecode payloads are tiny; zlib/Huffman/arithmetic byte coding can be dominated by ITG1 header/table overhead (mean structural raw 324 B vs zlib 345 B vs Huffman 378 B). Repeated-block dictionary saves `1650 B` mean vs independent Huffman (reuse fraction mean `0.083`, max `0.370`), but zlib on the full q8 grid is still smaller on average (`5,449 B`).
- **Adaptive quantization (E5/E6):** at mean 4 bits/block, uniform bitpack averages RMS `0.0334`; feature allocation reaches `0.0088` at `3,185 B` vs uniform `2,484 B`; sensitivity allocation at mean5 uses `3,841 B` (uniform5 `4,185 B`) with RMS `0.0090` vs uniform5 `0.0130`. Importance-proxy correlation mean Pearson `0.652` / Spearman `0.279`.
- **Predictive residual coding (E7):** delta_linear reduces residual entropy from `7.22` to `4.58` bits/symbol; best mean-bytes method `res_delta_linear_zlib_sparse3`. Sparse residual thresholds trade measured error for additional byte savings.
- **Hierarchical coding (E8):** conditional residual entropy estimates show some coarse-to-fine predictability (mean H_residual|coarse `4.86` vs H_fine `7.22` bits/symbol), but actual hierarchical streams are larger than independent q8 zlib by `1820 B` on average after per-level metadata/tables—an explicit negative result for this grid hierarchy.
- **Joint rate-distortion (E9):** 27 sampled configurations/shape produce Pareto fronts of mean size `5.86` (surface RMS). Target-constrained RD minimum averages `1,196 B` vs existing baseline best target `3,136 B`, saving `1,940 B` mean on the same shapes.
- **Joint storage/GPU execution (E10):** actual Vulkan ray-march mean times fp32 `0.0853 ms`, fp16 `0.0719 ms`, int8 `0.1645 ms`, int4 `0.4477 ms`; serialized bytes respectively `21,436 / 10,713 / 9,434 / 4,596 B`. Extra bytes buy speed on this device: fp32 is the fastest marching format here despite the largest file; int4 minimizes bytes but is slower and loses minimal hit-mask IoU `0.949`.
- **Practical estimator:** mean conditional lower bound `9.40 B`, mean statistical conditional-entropy estimate `5,879 B`, mean USIR d18 baseline `6,684 B`, mean best target-feasible practical codec `1,033 B`; context predictability `0.242`, structural reuse `0.083`. Ratios (e.g. USIR/best-practical `10.9×`–`9.5×`) are empirical gaps, not proofs of distance to optimality.

## 1. Information-theoretic foundations and scope

- **shannon entropy:** H(X)=-sum p(x) log2 p(x); empirical plug-in/Miller-Madow/Chao-Shen estimators used for symbol streams; true source entropy not directly observable from finite data.
- **conditional entropy mutual information:** H(X|C) and I(X;C)=H(X)-H(X|C) measure predictable spatial/hierarchical structure; context tables and stream overhead must be charged to actual serialized bits.
- **source coding:** Huffman/arithmetic code lengths approach log2(1/p) for known/estimated static models; model tables/headers are part of the code length.
- **rate distortion:** R(D)=min I(X;Y) over reconstructions with distortion <=D; geometric D is a vector (surface/normal/sign/topology/thin/curvature), so scalarization or constrained optimization is an explicit modeling choice.
- **mdl:** Two-part description L(model)+L(data|model)+metadata; model/residual trade-off evaluated with actual bytes and decoder work; full Kolmogorov/MDL optimum uncomputable.
- **kolmogorov algorithmic:** K(x) is uncomputable; shortest effective descriptions are bounded empirically by concrete coders/grammars/zlib and by structural/analytic parameterizations; no claim of computable optimality.
- **minimum sufficient description:** Representations that preserve all geometric/test-relevant quantities within tolerance; sufficiency tested via multiple distortion coordinates including sign/topology/thin features.
- **statistical complexity redundancy:** Predictability fraction 1-H(X|C)/H(X), structural reuse fraction, and compression redundancy relative to empirical/statistical estimates.

**Computable vs theoretical:** Shannon entropy, mutual information and conditional entropy are well-defined for random variables but only estimated from finite samples; rate-distortion R(D) requires a source distribution and distortion measure; Kolmogorov complexity is uncomputable; MDL is a computable code-length criterion for a specified model/code class. This report labels every number as conditional bound, statistical estimate, or measured codec.

## 2. Protocol, dataset, metrics and distortion functions

- **Dataset:** `it-geometry-compression-dataset-v1` (base `ugc-interoperability-dataset-v1`), hash `81b1ed720ebc7a2a5f6aa51a6a8f79fccc692c362b1c06c808e47163df02daff`, base hash `ea132138d3ad20e20fd5cba35f4308c49ec18d666d125d65d7d2a1d7ff0df6af`, `14` shapes, topology grid 14^3.
- **Splits:** identical deterministic train/val/test/surface_fit splits; encoder is given the reference geometry; hyperparameter/selection uses validation only; test metrics computed once for every method
- **Targets:** surface RMS ≤ `0.025`, max ≤ `0.09`.
- **surface_deviation:** |f_hat(P)| / max(||grad f_hat(P)||, 0.05) at reference test surface points; finite-difference gradient eps=1e-4
- **surface_rms:** RMS of surface deviation; surface_max = maximum; surface_mean/p95 reported
- **sign_errors:** fraction of confident uniform test points (|f_ref|>=0.02) with opposite sign
- **topology:** occupied cells f_hat<0 on the shared 14^3 grid; components/cavities via 6-connected flood fill; topology_exact if both counts match reference
- **thin_features:** fraction of reference thin-mask grid cells classified with the correct occupied sign
- **normal_error:** angle between normalized predicted gradient and reference surface normal, degrees
- **curvature_error:** mean absolute invariant curvature proxy |Laplacian f|/||grad f|| difference at test surface points
- **serialized_bytes:** complete ITG1 container (magic, header JSON metadata, payload, CRC32); raw container bytes and zlib-6 complete file bytes both reported; primary rate uses complete zlib bytes
- **entropy_estimates:** plug-in Shannon entropy, Miller-Madow, Chao-Shen, order-1 and conditional entropy/mutual information computed on finite symbol streams; statistical estimates, not lower bounds

### 2.1 Dataset shapes and descriptors
| shape | category | tags | area | curv p95 | components | cavities | thin frac | occupied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | analytical_smooth | smooth, analytical, primitive, convex | 2.644 | 4.35 | 1 | 0 | 0.105 | 552 |
| torus | analytical_curved | smooth, analytical, curved, genus1 | 1.804 | 9.27 | 1 | 0 | 0.093 | 184 |
| mechanical_assembly | mechanical_csg | mechanical, sharp, repeated, cavity, csg | 1.667 | 1696.68 | 1 | 0 | 0.101 | 132 |
| aircraft_assembly | aircraft_csg | aircraft, multiscale, thin, structural, csg | 0.779 | 307.20 | 3 | 0 | 0.087 | 54 |
| repeated_architecture | architecture_csg | architecture, repeated, structural, thin, csg | 6.575 | 403.35 | 1 | 0 | 0.332 | 448 |
| terrain | terrain | terrain, multiscale, rough, large_distant | 3.695 | 118.04 | 2 | 0 | 0.183 | 281 |
| sharp_box | sharp_mechanical | sharp, mechanical, bore, csg | 1.868 | 1414.21 | 1 | 0 | 0.087 | 168 |
| repeated_structures | repetition | repeated, symmetry, smooth, structural | 0.635 | 22.48 | 4 | 0 | 0.034 | 33 |
| thin_concavity | thin_deep_concavity | thin, deep_concavity, high_curvature, csg | 1.824 | 85.40 | 1 | 0 | 0.099 | 148 |
| hollow_shell | complex_topology | topology, cavity, complex_topology | 4.140 | 5.88 | 1 | 1 | 0.187 | 344 |
| curved_ripple | high_curvature_frequency | high_curvature, high_frequency, curved, adversarial | 2.323 | 68.28 | 1 | 0 | 0.103 | 374 |
| rabbit | organic_scanned | organic, scanned, irregular, high_detail | 2.154 | 94.33 | 3 | 0 | 0.124 | 270 |
| parametric_wave | smooth_parametric_surface | smooth, parametric, curved, high_frequency_mild, surface | 1.608 | 27.80 | 1 | 0 | 0.076 | 240 |
| mixed_smooth_sharp | mixed_smooth_sharp | mixed, smooth, sharp, thin, repeated, csg, interoperability | 0.961 | 1414.06 | 1 | 0 | 0.056 | 120 |

All tags: `adversarial, aircraft, analytical, architecture, bore, cavity, complex_topology, convex, csg, curved, deep_concavity, genus1, high_curvature, high_detail, high_frequency, high_frequency_mild, interoperability, irregular, large_distant, mechanical, mixed, multiscale, organic, parametric, primitive, repeated, rough, scanned, sharp, smooth, structural, surface, symmetry, terrain, thin, topology`. Category counts: `{'aircraft_csg': 1, 'analytical_curved': 1, 'analytical_smooth': 1, 'architecture_csg': 1, 'complex_topology': 1, 'high_curvature_frequency': 1, 'mechanical_csg': 1, 'mixed_smooth_sharp': 1, 'organic_scanned': 1, 'repetition': 1, 'sharp_mechanical': 1, 'smooth_parametric_surface': 1, 'terrain': 1, 'thin_deep_concavity': 1}`.

### 2.2 Distortion functions

| distortion | definition/role |
| --- | --- |
| D_L2_surface_rms | surface RMS |
| D_Linf_surface_max | maximum surface deviation |
| D_thin_aware | surface RMS + 0.05*(1-thin_recall) + 0.02*(1-topology_exact) |
| D_balanced | surface RMS + 0.002*normal_rad + 0.0005*curvature_error + 0.002*sign_mismatch + 0.001*(1-thin_recall) + 0.0005*topology_penalty |
| note | Multiple distortion functions are reported individually and as explicit composites; a small mean error can still hide thin-feature/topology destruction. |

## 3. E1 — Existing compression baselines

Eight existing/repository baselines (float32 grid, USIR sampled SDF grids at dimensions 12/18, polynomial implicit, compact RBF, local Taylor cells 2^3/3^3, structural program) fitted/evaluated on identical splits; complete ITG1 container bytes (header + payload, zlib-6 file size) and full test metrics measured. Production rabbit benchmark is separate context only.

| shape | method | raw B | zlib B | payload B | RMS | max | normal° | sign err | IoU | thin recall | topo exact | decode s | fit/encode s | params | CPU µs/pt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | float32_grid_N24 | 55,560 | 4,239 | 55,296 | 0.0011 | 0.0016 | 2.01 | 0.0000 | 1.000 | 1.000 | True | 7.811e-05 | 6.390e-04 | 13824 | 0.37 |
| sphere | usir_grid_d12 | 15,565 | 1,465 | 15,284 | 0.0047 | 0.0069 | 4.53 | 0.0000 | 1.000 | 1.000 | True | 4.684e-04 | 0.0011 | 1735 | 1.42 |
| sphere | usir_grid_d18 | 48,397 | 2,941 | 48,116 | 0.0019 | 0.0029 | 2.97 | 0.0000 | 1.000 | 1.000 | True | 5.112e-04 | 0.0011 | 5839 | 1.62 |
| sphere | polynomial_implicit_d4 | 1,523 | 788 | 1,225 | 0.0023 | 0.0051 | 0.77 | 0.0000 | 0.958 | 0.917 | True | 7.869e-05 | 7.120e-04 | 140 | 0.99 |
| sphere | compact_rbf_32 | 1,646 | 1,165 | 1,348 | 0.0065 | 0.0176 | 3.81 | 0.0000 | 0.948 | 0.896 | True | 9.582e-05 | 0.0021 | 133 | 1.81 |
| sphere | local_taylor_2x2x2_d3 | 1,980 | 681 | 1,677 | 0.0043 | 0.0106 | 2.02 | 0.0000 | 0.920 | 0.833 | True | 7.512e-05 | 0.0019 | 268 | 1.00 |
| sphere | local_taylor_3x3x3_d3 | 3,965 | 1,764 | 3,662 | 7.432e-04 | 0.0020 | 0.87 | 0.0000 | 1.000 | 1.000 | True | 8.275e-05 | 0.0043 | 762 | 0.95 |
| sphere | structural_program_p2 | 362 | 287 | 51 | 8.345e-09 | 8.345e-09 | 3.175e-07 | 0.0000 | 1.000 | 1.000 | True | 1.059e-04 | 0.1975 | 4 | 0.15 |
| torus | float32_grid_N24 | 55,559 | 5,881 | 55,296 | 0.0021 | 0.0034 | 4.11 | 0.0000 | 1.000 | 1.000 | True | 9.661e-05 | 6.434e-04 | 13824 | 0.27 |
| torus | usir_grid_d12 | 15,564 | 1,803 | 15,284 | 0.0093 | 0.0175 | 8.81 | 0.0000 | 0.696 | 0.781 | True | 3.540e-04 | 8.301e-04 | 1735 | 1.21 |
| torus | usir_grid_d18 | 48,388 | 4,499 | 48,108 | 0.0038 | 0.0065 | 6.13 | 0.0000 | 1.000 | 1.000 | True | 4.711e-04 | 0.0011 | 5839 | 2.17 |
| torus | polynomial_implicit_d4 | 1,521 | 801 | 1,224 | 0.0259 | 0.0959 | 15.73 | 0.0073 | 0.664 | 0.805 | True | 9.283e-05 | 6.846e-04 | 140 | 1.29 |
| torus | compact_rbf_32 | 1,644 | 1,165 | 1,347 | 0.0176 | 0.0515 | 11.86 | 0.0000 | 0.741 | 0.805 | True | 9.981e-05 | 0.0027 | 133 | 2.30 |
| torus | local_taylor_2x2x2_d3 | 1,977 | 718 | 1,675 | 0.0307 | 0.0532 | 16.33 | 0.0438 | 0.667 | 0.750 | True | 8.117e-05 | 0.0024 | 268 | 1.06 |
| torus | local_taylor_3x3x3_d3 | 3,964 | 1,869 | 3,662 | 0.0121 | 0.0264 | 7.13 | 0.0000 | 0.913 | 0.938 | True | 0.00654 | 0.0059 | 762 | 0.72 |
| torus | structural_program_p2 | 386 | 320 | 76 | 0.0012 | 0.0022 | 0.32 | 0.0000 | 1.000 | 1.000 | True | 1.733e-04 | 0.3183 | 9 | 0.39 |
| mechanical_assembly | float32_grid_N24 | 55,573 | 11,901 | 55,296 | 0.0106 | 0.0365 | 9.38 | 0.0000 | 0.970 | 0.986 | True | 7.108e-05 | 0.0027 | 13824 | 0.27 |
| mechanical_assembly | usir_grid_d12 | 15,578 | 2,158 | 15,284 | 0.0814 | 0.5542 | 23.41 | 0.0147 | 0.545 | 0.783 | True | 4.080e-04 | 0.0016 | 1735 | 1.40 |
| mechanical_assembly | usir_grid_d18 | 48,410 | 4,665 | 48,116 | 0.0165 | 0.0481 | 14.07 | 0.0000 | 0.939 | 0.971 | True | 4.986e-04 | 0.0025 | 5839 | 1.64 |
| mechanical_assembly | polynomial_implicit_d4 | 1,549 | 802 | 1,238 | 0.0927 | 0.2753 | 41.30 | 0.0956 | 0.503 | 0.728 | True | 7.651e-05 | 5.614e-04 | 140 | 1.00 |
| mechanical_assembly | compact_rbf_32 | 1,672 | 1,172 | 1,361 | 0.0879 | 0.3220 | 46.55 | 0.0809 | 0.554 | 0.775 | True | 8.598e-05 | 0.0020 | 133 | 1.84 |
| mechanical_assembly | local_taylor_2x2x2_d3 | 2,004 | 842 | 1,688 | 0.0697 | 0.1133 | 36.77 | 0.1471 | 0.061 | 0.551 | False | 7.598e-05 | 0.0140 | 268 | 1.00 |
| mechanical_assembly | local_taylor_3x3x3_d3 | 3,988 | 2,104 | 3,672 | 0.0921 | 0.6277 | 34.19 | 0.0294 | 0.882 | 0.942 | True | 7.434e-05 | 0.0449 | 762 | 0.94 |
| mechanical_assembly | structural_program_p2 | 445 | 389 | 120 | 0.0537 | 0.1504 | 33.97 | 0.0294 | 0.694 | 0.841 | True | 3.153e-04 | 0.4432 | 15 | 0.95 |
| aircraft_assembly | float32_grid_N24 | 55,571 | 26,161 | 55,296 | 0.0252 | 0.0886 | 25.10 | 0.0000 | 0.897 | 0.975 | True | 8.923e-05 | 0.0129 | 13824 | 0.36 |
| aircraft_assembly | usir_grid_d12 | 15,576 | 3,329 | 15,284 | 0.1148 | 0.2533 | 43.83 | 0.0625 | 0.667 | 0.924 | False | 4.369e-04 | 0.0043 | 1735 | 1.44 |
| aircraft_assembly | usir_grid_d18 | 48,400 | 8,330 | 48,108 | 0.0469 | 0.1224 | 32.25 | 0.0000 | 0.889 | 0.975 | False | 5.028e-04 | 0.0079 | 5839 | 1.61 |
| aircraft_assembly | polynomial_implicit_d4 | 1,545 | 805 | 1,236 | 0.0549 | 0.1453 | 48.95 | 0.0547 | 0.303 | 0.664 | False | 7.527e-05 | 5.475e-04 | 140 | 0.99 |
| aircraft_assembly | compact_rbf_32 | 1,668 | 1,174 | 1,359 | 0.0884 | 0.5351 | 49.82 | 0.0781 | 0.227 | 0.571 | False | 8.340e-05 | 0.0020 | 133 | 1.90 |
| aircraft_assembly | local_taylor_2x2x2_d3 | 2,000 | 1,180 | 1,686 | 0.0738 | 0.1620 | 37.95 | 0.0625 | 0.494 | 0.836 | False | 7.097e-05 | 0.0466 | 268 | 0.95 |
| aircraft_assembly | local_taylor_3x3x3_d3 | 3,986 | 2,496 | 3,672 | 0.1495 | 0.5962 | 41.66 | 0.1016 | 0.074 | 0.790 | False | 8.370e-05 | 0.1537 | 762 | 0.96 |
| aircraft_assembly | structural_program_p2 | 403 | 343 | 81 | 0.0450 | 0.1418 | 44.16 | 0.1094 | 0.209 | 0.580 | False | 4.010e-04 | 0.3849 | 10 | 0.74 |
| repeated_architecture | float32_grid_N24 | 55,575 | 4,321 | 55,296 | 0.0086 | 0.0261 | 12.08 | 0.0000 | 0.679 | 0.842 | True | 1.019e-04 | 0.0238 | 13824 | 0.37 |
| repeated_architecture | usir_grid_d12 | 15,580 | 1,600 | 15,284 | 0.0598 | 0.1859 | 64.84 | 0.1017 | 0.298 | 0.649 | True | 4.445e-04 | 0.0050 | 1735 | 1.47 |
| repeated_architecture | usir_grid_d18 | 48,412 | 2,819 | 48,116 | 0.0166 | 0.0476 | 14.08 | 0.0085 | 0.589 | 0.798 | False | 4.984e-04 | 0.0102 | 5839 | 1.65 |
| repeated_architecture | polynomial_implicit_d4 | 1,553 | 810 | 1,240 | 0.1359 | 0.5008 | 50.84 | 0.1017 | 0.406 | 0.641 | False | 7.499e-05 | 5.521e-04 | 140 | 0.96 |
| repeated_architecture | compact_rbf_32 | 1,676 | 1,166 | 1,363 | 0.1243 | 0.4280 | 66.01 | 0.2203 | 0.168 | 0.455 | True | 8.652e-05 | 0.0020 | 133 | 1.76 |
| repeated_architecture | local_taylor_2x2x2_d3 | 2,008 | 841 | 1,690 | 0.1831 | 0.6154 | 51.11 | 0.1441 | 0.094 | 0.535 | False | 7.488e-05 | 0.0356 | 268 | 0.96 |
| repeated_architecture | local_taylor_3x3x3_d3 | 3,994 | 2,086 | 3,676 | 0.0602 | 0.2713 | 37.03 | 0.1017 | 0.257 | 0.632 | False | 7.851e-05 | 0.1178 | 762 | 0.96 |
| repeated_architecture | structural_program_p2 | 411 | 329 | 85 | 0.1164 | 0.2570 | 75.64 | 0.2203 | 0.050 | 0.508 | False | 1.711e-04 | 0.3833 | 8 | 0.33 |
| terrain | float32_grid_N24 | 55,561 | 20,383 | 55,296 | 0.0115 | 0.0689 | 7.85 | 0.0000 | 0.972 | 0.984 | False | 7.764e-05 | 0.0401 | 13824 | 0.27 |
| terrain | usir_grid_d12 | 15,566 | 3,192 | 15,284 | 0.0161 | 0.0414 | 17.22 | 0.0161 | 0.870 | 0.926 | False | 3.714e-04 | 0.0078 | 1735 | 1.23 |
| terrain | usir_grid_d18 | 48,390 | 7,119 | 48,108 | 0.0221 | 0.1540 | 12.49 | 0.0081 | 0.969 | 0.982 | True | 6.816e-04 | 0.0257 | 5839 | 1.69 |
| terrain | polynomial_implicit_d4 | 1,525 | 792 | 1,226 | 0.0879 | 0.4104 | 23.14 | 0.0403 | 0.670 | 0.791 | False | 7.528e-05 | 5.573e-04 | 140 | 1.00 |
| terrain | compact_rbf_32 | 1,648 | 1,166 | 1,349 | 0.0618 | 0.2290 | 42.02 | 0.0806 | 0.405 | 0.620 | False | 8.954e-05 | 0.0021 | 133 | 1.74 |
| terrain | local_taylor_2x2x2_d3 | 1,980 | 1,235 | 1,676 | 0.0774 | 0.3352 | 21.28 | 0.1371 | 0.486 | 0.714 | False | 8.072e-05 | 0.0646 | 268 | 0.94 |
| terrain | local_taylor_3x3x3_d3 | 3,966 | 2,738 | 3,662 | 0.0451 | 0.1710 | 18.89 | 0.0484 | 0.735 | 0.841 | False | 7.837e-05 | 0.2148 | 762 | 0.92 |
| terrain | structural_program_p2 | 397 | 326 | 85 | 0.0467 | 0.1468 | 22.17 | 0.0565 | 0.717 | 0.823 | False | 2.278e-04 | 0.4144 | 8 | 0.24 |
| sharp_box | float32_grid_N24 | 55,563 | 5,264 | 55,296 | 0.0088 | 0.0284 | 11.24 | 0.0000 | 0.952 | 0.967 | True | 8.379e-05 | 0.0025 | 13824 | 0.27 |
| sharp_box | usir_grid_d12 | 15,560 | 1,502 | 15,276 | 0.0282 | 0.0805 | 20.53 | 0.0000 | 0.818 | 0.867 | True | 3.489e-04 | 0.0012 | 1735 | 1.30 |
| sharp_box | usir_grid_d18 | 48,400 | 2,662 | 48,116 | 0.0066 | 0.0193 | 5.39 | 0.0000 | 1.000 | 1.000 | True | 4.188e-04 | 0.0019 | 5839 | 1.28 |
| sharp_box | polynomial_implicit_d4 | 1,529 | 790 | 1,228 | 0.0453 | 0.1919 | 28.90 | 0.0625 | 0.812 | 0.854 | True | 5.886e-05 | 4.305e-04 | 140 | 0.78 |
| sharp_box | compact_rbf_32 | 1,652 | 1,158 | 1,351 | 0.0454 | 0.1243 | 33.84 | 0.0547 | 0.728 | 0.808 | True | 1.186e-04 | 0.0020 | 133 | 2.48 |
| sharp_box | local_taylor_2x2x2_d3 | 1,985 | 835 | 1,679 | 0.0646 | 0.1258 | 31.53 | 0.1250 | 0.457 | 0.617 | True | 1.048e-04 | 0.0083 | 268 | 1.39 |
| sharp_box | local_taylor_3x3x3_d3 | 3,970 | 1,976 | 3,664 | 0.0453 | 0.2272 | 28.78 | 0.0234 | 0.833 | 0.867 | True | 1.051e-04 | 0.0200 | 762 | 1.24 |
| sharp_box | structural_program_p2 | 399 | 329 | 85 | 0.0832 | 0.1848 | 61.83 | 0.1562 | 0.166 | 0.546 | False | 2.038e-04 | 0.3556 | 8 | 0.30 |
| repeated_structures | float32_grid_N24 | 55,573 | 46,189 | 55,296 | 0.0055 | 0.0089 | 10.41 | 0.0000 | 0.939 | 0.979 | True | 7.159e-05 | 0.0025 | 13824 | 0.28 |
| repeated_structures | usir_grid_d12 | 15,570 | 4,581 | 15,276 | 0.0351 | 0.0770 | 24.19 | 0.0652 | 0.486 | 0.809 | False | 3.696e-04 | 0.0013 | 1735 | 1.36 |
| repeated_structures | usir_grid_d18 | 48,410 | 12,841 | 48,116 | 0.0103 | 0.0171 | 15.82 | 0.0000 | 0.939 | 0.979 | True | 4.937e-04 | 0.0021 | 5839 | 1.41 |
| repeated_structures | polynomial_implicit_d4 | 1,549 | 802 | 1,238 | 0.0275 | 0.1070 | 28.20 | 0.0290 | 0.527 | 0.745 | False | 6.904e-05 | 4.573e-04 | 140 | 0.72 |
| repeated_structures | compact_rbf_32 | 1,672 | 1,175 | 1,361 | 0.0350 | 0.1392 | 30.51 | 0.0362 | 0.419 | 0.660 | False | 7.442e-05 | 0.0017 | 133 | 1.49 |
| repeated_structures | local_taylor_2x2x2_d3 | 2,005 | 1,236 | 1,689 | 0.0651 | 0.0947 | 30.04 | 0.1304 | 0.179 | 0.670 | False | 7.154e-05 | 0.0069 | 268 | 0.85 |
| repeated_structures | local_taylor_3x3x3_d3 | 3,991 | 2,769 | 3,675 | 0.0486 | 0.0859 | 24.75 | 0.1304 | 0.211 | 0.681 | False | 6.951e-05 | 0.0209 | 762 | 0.77 |
| repeated_structures | structural_program_p2 | 480 | 422 | 155 | 0.0225 | 0.0722 | 24.41 | 0.0145 | 0.455 | 0.649 | False | 3.094e-04 | 0.3449 | 22 | 0.92 |
| thin_concavity | float32_grid_N24 | 55,568 | 4,007 | 55,296 | 0.0081 | 0.0211 | 13.06 | 0.0000 | 0.946 | 0.971 | True | 6.616e-05 | 0.0046 | 13824 | 0.26 |
| thin_concavity | usir_grid_d12 | 15,573 | 1,340 | 15,284 | 0.1385 | 0.2100 | 63.70 | 0.1032 | 0.000 | 0.456 | False | 3.429e-04 | 0.0017 | 1735 | 1.13 |
| thin_concavity | usir_grid_d18 | 48,405 | 2,440 | 48,116 | 0.0084 | 0.0259 | 8.45 | 0.0079 | 0.892 | 0.941 | True | 4.240e-04 | 0.0031 | 5839 | 1.29 |
| thin_concavity | polynomial_implicit_d4 | 1,539 | 797 | 1,233 | 0.0153 | 0.0447 | 23.10 | 0.0159 | 0.613 | 0.768 | False | 5.689e-05 | 4.084e-04 | 140 | 0.65 |
| thin_concavity | compact_rbf_32 | 1,662 | 1,164 | 1,356 | 0.0396 | 0.2147 | 26.41 | 0.0317 | 0.519 | 0.710 | False | 6.684e-05 | 0.0017 | 133 | 1.43 |
| thin_concavity | local_taylor_2x2x2_d3 | 1,995 | 986 | 1,684 | 0.0307 | 0.0796 | 28.65 | 0.0476 | 0.392 | 0.669 | False | 5.750e-05 | 0.0099 | 268 | 0.69 |
| thin_concavity | local_taylor_3x3x3_d3 | 3,980 | 2,098 | 3,669 | 0.0807 | 0.2629 | 28.61 | 0.0952 | 0.000 | 0.456 | False | 6.736e-05 | 0.0321 | 762 | 0.70 |
| thin_concavity | structural_program_p2 | 400 | 336 | 81 | 0.0124 | 0.0287 | 17.76 | 0.0238 | 0.213 | 0.526 | True | 1.696e-04 | 0.3254 | 10 | 0.51 |
| hollow_shell | float32_grid_N24 | 55,566 | 4,250 | 55,296 | 0.0013 | 0.0021 | 2.20 | 0.0000 | 1.000 | 1.000 | True | 6.678e-05 | 9.345e-04 | 13824 | 0.27 |
| hollow_shell | usir_grid_d12 | 15,571 | 1,474 | 15,284 | 0.0091 | 0.0214 | 10.43 | 0.0000 | 0.791 | 0.859 | True | 3.551e-04 | 8.636e-04 | 1735 | 1.11 |
| hollow_shell | usir_grid_d18 | 48,403 | 2,954 | 48,116 | 0.0027 | 0.0044 | 3.97 | 0.0000 | 1.000 | 1.000 | True | 4.155e-04 | 0.0011 | 5839 | 1.28 |
| hollow_shell | polynomial_implicit_d4 | 1,535 | 808 | 1,231 | 0.0391 | 0.1044 | 16.86 | 0.1654 | 0.408 | 0.629 | False | 5.833e-05 | 4.131e-04 | 140 | 0.69 |
| hollow_shell | compact_rbf_32 | 1,658 | 1,167 | 1,354 | 0.0226 | 0.0517 | 11.57 | 0.0236 | 0.742 | 0.816 | False | 6.658e-05 | 0.0017 | 133 | 1.41 |
| hollow_shell | local_taylor_2x2x2_d3 | 1,992 | 686 | 1,683 | 0.0678 | 0.1232 | 40.92 | 0.2835 | 0.143 | 0.484 | False | 6.326e-05 | 0.0018 | 268 | 0.70 |
| hollow_shell | local_taylor_3x3x3_d3 | 3,977 | 1,763 | 3,668 | 0.0348 | 0.1098 | 12.22 | 0.0079 | 0.878 | 0.906 | True | 5.906e-05 | 0.0048 | 762 | 0.79 |
| hollow_shell | structural_program_p2 | 368 | 290 | 51 | 0.0680 | 0.1251 | 58.01 | 0.1732 | 0.595 | 0.809 | False | 1.689e-04 | 0.2267 | 4 | 0.15 |
| curved_ripple | float32_grid_N24 | 55,567 | 35,587 | 55,296 | 0.0086 | 0.0357 | 12.91 | 0.0000 | 0.979 | 0.972 | True | 6.948e-05 | 0.0012 | 13824 | 0.26 |
| curved_ripple | usir_grid_d12 | 15,572 | 4,262 | 15,284 | 0.0211 | 0.0552 | 19.26 | 0.0000 | 0.932 | 0.908 | True | 3.480e-04 | 9.424e-04 | 1735 | 1.11 |
| curved_ripple | usir_grid_d18 | 48,396 | 12,045 | 48,108 | 0.0126 | 0.0464 | 16.13 | 0.0000 | 0.984 | 0.979 | True | 4.197e-04 | 0.0012 | 5839 | 1.29 |
| curved_ripple | polynomial_implicit_d4 | 1,537 | 800 | 1,232 | 0.0305 | 0.0810 | 27.79 | 0.0365 | 0.846 | 0.775 | True | 6.286e-05 | 4.273e-04 | 140 | 0.70 |
| curved_ripple | compact_rbf_32 | 1,660 | 1,173 | 1,355 | 0.0344 | 0.1024 | 28.78 | 0.0438 | 0.850 | 0.789 | True | 6.768e-05 | 0.0017 | 133 | 1.44 |
| curved_ripple | local_taylor_2x2x2_d3 | 1,993 | 997 | 1,683 | 0.0329 | 0.0869 | 27.40 | 0.0438 | 0.856 | 0.817 | True | 6.826e-05 | 0.0020 | 268 | 0.78 |
| curved_ripple | local_taylor_3x3x3_d3 | 3,979 | 2,190 | 3,669 | 0.0280 | 0.0738 | 26.09 | 0.0146 | 0.879 | 0.831 | True | 6.102e-05 | 0.0053 | 762 | 0.72 |
| curved_ripple | structural_program_p2 | 403 | 328 | 85 | 0.0298 | 0.0664 | 27.66 | 0.0219 | 0.855 | 0.792 | True | 1.496e-04 | 0.2518 | 8 | 0.31 |
| rabbit | float32_grid_N24 | 55,560 | 50,105 | 55,296 | 0.0066 | 0.0256 | 11.84 | 0.0000 | 0.938 | 0.950 | True | 7.085e-05 | 0.0017 | 13824 | 0.27 |
| rabbit | usir_grid_d12 | 15,565 | 5,214 | 15,284 | 0.0311 | 0.1565 | 22.41 | 0.0157 | 0.865 | 0.891 | False | 3.748e-04 | 0.0012 | 1735 | 1.24 |
| rabbit | usir_grid_d18 | 48,389 | 14,847 | 48,108 | 0.0078 | 0.0245 | 13.36 | 0.0000 | 0.920 | 0.935 | True | 4.823e-04 | 0.0021 | 5839 | 1.40 |
| rabbit | polynomial_implicit_d4 | 1,523 | 792 | 1,225 | 0.0642 | 0.2204 | 36.43 | 0.0866 | 0.655 | 0.727 | False | 7.290e-05 | 4.706e-04 | 140 | 0.73 |
| rabbit | compact_rbf_32 | 1,646 | 1,163 | 1,348 | 0.0370 | 0.1170 | 30.52 | 0.0315 | 0.742 | 0.780 | False | 7.117e-05 | 0.0017 | 133 | 1.56 |
| rabbit | local_taylor_2x2x2_d3 | 1,979 | 1,221 | 1,676 | 0.0680 | 0.2350 | 28.19 | 0.0787 | 0.732 | 0.762 | False | 5.829e-05 | 0.0051 | 268 | 0.72 |
| rabbit | local_taylor_3x3x3_d3 | 3,965 | 2,731 | 3,662 | 0.0394 | 0.1380 | 25.81 | 0.0157 | 0.836 | 0.859 | False | 6.155e-05 | 0.0148 | 762 | 0.74 |
| rabbit | structural_program_p2 | 422 | 361 | 110 | 0.0778 | 0.1770 | 46.07 | 0.1339 | 0.562 | 0.660 | False | 2.396e-04 | 0.2959 | 13 | 0.49 |
| parametric_wave | float32_grid_N24 | 55,569 | 16,107 | 55,296 | 0.0036 | 0.0118 | 5.68 | 0.0000 | 0.983 | 0.981 | True | 6.744e-05 | 0.0012 | 13824 | 0.26 |
| parametric_wave | usir_grid_d12 | 15,574 | 3,995 | 15,284 | 0.0107 | 0.0237 | 11.14 | 0.0000 | 0.933 | 0.923 | True | 3.709e-04 | 9.932e-04 | 1735 | 1.18 |
| parametric_wave | usir_grid_d18 | 48,398 | 11,509 | 48,108 | 0.0067 | 0.0179 | 7.70 | 0.0000 | 0.983 | 0.981 | True | 4.017e-04 | 0.0012 | 5839 | 1.36 |
| parametric_wave | polynomial_implicit_d4 | 1,541 | 793 | 1,234 | 0.0272 | 0.0609 | 20.11 | 0.0148 | 0.869 | 0.851 | True | 6.929e-05 | 4.349e-04 | 140 | 0.72 |
| parametric_wave | compact_rbf_32 | 1,664 | 1,167 | 1,357 | 0.0272 | 0.0667 | 18.29 | 0.0148 | 0.856 | 0.832 | True | 6.802e-05 | 0.0017 | 133 | 1.38 |
| parametric_wave | local_taylor_2x2x2_d3 | 1,998 | 914 | 1,686 | 0.0286 | 0.0518 | 20.15 | 0.0296 | 0.857 | 0.827 | True | 6.345e-05 | 0.0021 | 268 | 0.75 |
| parametric_wave | local_taylor_3x3x3_d3 | 3,983 | 1,889 | 3,671 | 0.0219 | 0.0491 | 13.59 | 0.0074 | 0.921 | 0.904 | True | 1.980e-04 | 0.0053 | 762 | 0.69 |
| parametric_wave | structural_program_p2 | 371 | 299 | 51 | 0.0276 | 0.0519 | 21.16 | 0.0148 | 0.819 | 0.793 | True | 8.883e-05 | 0.2336 | 4 | 0.16 |
| mixed_smooth_sharp | float32_grid_N24 | 55,572 | 12,747 | 55,296 | 0.0201 | 0.0696 | 15.11 | 0.0000 | 1.000 | 1.000 | True | 6.964e-05 | 0.0024 | 13824 | 0.28 |
| mixed_smooth_sharp | usir_grid_d12 | 15,577 | 1,930 | 15,284 | 0.0713 | 0.1965 | 24.27 | 0.0075 | 0.767 | 0.818 | True | 4.539e-04 | 0.0012 | 1735 | 1.09 |
| mixed_smooth_sharp | usir_grid_d18 | 48,409 | 3,904 | 48,116 | 0.0177 | 0.0562 | 19.60 | 0.0000 | 0.867 | 0.896 | True | 4.175e-04 | 0.0019 | 5839 | 1.31 |
| mixed_smooth_sharp | polynomial_implicit_d4 | 1,547 | 799 | 1,237 | 0.0370 | 0.1321 | 29.47 | 0.0149 | 0.766 | 0.786 | True | 5.883e-05 | 4.105e-04 | 140 | 0.67 |
| mixed_smooth_sharp | compact_rbf_32 | 1,670 | 1,169 | 1,360 | 0.0329 | 0.1321 | 27.98 | 0.0149 | 0.729 | 0.753 | True | 6.575e-05 | 0.0016 | 133 | 1.40 |
| mixed_smooth_sharp | local_taylor_2x2x2_d3 | 2,003 | 961 | 1,688 | 0.0461 | 0.0949 | 27.49 | 0.0149 | 0.594 | 0.662 | True | 5.857e-05 | 0.0044 | 268 | 0.70 |
| mixed_smooth_sharp | local_taylor_3x3x3_d3 | 3,989 | 2,174 | 3,674 | 0.0416 | 0.1381 | 24.78 | 0.0000 | 0.867 | 0.896 | True | 6.211e-05 | 0.0132 | 762 | 0.78 |
| mixed_smooth_sharp | structural_program_p2 | 469 | 408 | 145 | 0.0481 | 0.1007 | 32.51 | 0.0149 | 0.709 | 0.779 | True | 2.520e-04 | 0.3034 | 20 | 0.84 |

| baseline | mean zlib B | median zlib B | mean RMS | mean max | normal° | topo exact frac | target pass /14 | decode s | CPU µs/pt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| float32_grid_N24 | 17,653 | 12,324 | 0.0087 | 0.0306 | 10.21 | 0.93 | 13 | 7.716e-05 | 0.29 |
| usir_grid_d12 | 2,703 | 2,044 | 0.0451 | 0.1343 | 25.61 | 0.64 | 6 | 3.891e-04 | 1.26 |
| usir_grid_d18 | 6,684 | 4,582 | 0.0129 | 0.0424 | 12.31 | 0.86 | 12 | 4.741e-04 | 1.50 |
| polynomial_implicit_d4 | 798 | 800 | 0.0490 | 0.1696 | 27.97 | 0.50 | 2 | 7.004e-05 | 0.85 |
| compact_rbf_32 | 1,167 | 1,166 | 0.0472 | 0.1808 | 30.57 | 0.57 | 3 | 8.144e-05 | 1.71 |
| local_taylor_2x2x2_d3 | 952 | 938 | 0.0602 | 0.1558 | 28.56 | 0.43 | 1 | 7.175e-05 | 0.89 |
| local_taylor_3x3x3_d3 | 2,189 | 2,101 | 0.0500 | 0.1985 | 23.17 | 0.57 | 3 | 5.442e-04 | 0.85 |
| structural_program_p2 | 340 | 329 | 0.0452 | 0.1075 | 33.26 | 0.50 | 4 | 2.126e-04 | 0.46 |

**Separate production context (not merged into the 14-shape protocol):** {'note': 'Production sdfc compare rabbit.obj benchmark is a separate experiment/protocol; shown only as context and never merged into the 14-shape Prompt 14 comparison.', 'algorithms_measured': 25, 'best_core_bytes_codec': {'name': 'analytical', 'core_bytes': 2546, 'surface_rms': 0.0287045, 'compression_ratio': 3294.8186}, 'smallest_10_codecs': [{'name': 'analytical', 'core_bytes': 2546, 'surface_rms': 0.0287045, 'compression_ratio': 3294.8186}, {'name': 'neural_lod_mimic', 'core_bytes': 353388, 'surface_rms': 0.0016933, 'compression_ratio': 23.7377}, {'name': 'neural_lod_mimic_normal', 'core_bytes': 353388, 'surface_rms': 0.0014855, 'compression_ratio': 23.7377}, {'name': 'neural_lod_mimic_lipschitz', 'core_bytes': 353388, 'surface_rms': 0.0047647, 'compression_ratio': 23.7377}, {'name': 'neural_lod_mimic_lipschitz_interp', 'core_bytes': 353388, 'surface_rms': 0.0015548, 'compression_ratio': 23.7377}, {'name': 'neural_evolutionary', 'core_bytes': 482968, 'surface_rms': 0.0011208, 'compression_ratio': 17.3689}, {'name': 'neural_evolutionary_lod_mimic', 'core_bytes': 483448, 'surface_rms': 0.0012005, 'compression_ratio': 17.3516}, {'name': 'neural_evolutionary_mixed_lod_mimic', 'core_bytes': 484168, 'surface_rms': 0.0014441, 'compression_ratio': 17.3258}, {'name': 'neural_evolutionary_skeleton_lod_mimic', 'core_bytes': 484808, 'surface_rms': 0.0013177, 'compression_ratio': 17.3029}, {'name': 'block_transform', 'core_bytes': 517490, 'surface_rms': 0.0005262, 'compression_ratio': 16.2102}]}

## 4. E2 — MDL-based representation selection

Eight representation candidates (two quantized grid rates, USIR grid, polynomial, RBF, two local Taylor resolutions, structural program) with optional class-two-part quantized residual corrections (12^3 residual grid, 6 bits). Validation-only description selection compared across error-only, parameter-count, complete-byte constrained MDL, decoder-aware MDL and beta-sweep rate-distortion MDL. All complete serialized container bytes include model, residual, metadata and headers.

| selection rule | mean complete zlib B | mean test RMS | mean test max | val pass /14 | test pass /14 | decode s | selected candidates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| error_only | 5,097 | 0.0076 | 0.0299 | 13 | 13 | 0.00129 | {'grid_b6': 3, 'grid_b6+residual12_b6': 2, 'grid_b8': 1, 'grid_b8+residual12_b6': 6, 'structural_program_p2+residual12_b6': 2} |
| parameter_count | 340 | 0.0452 | 0.1075 | 4 | 4 | 2.126e-04 | {'structural_program_p2': 14} |
| mdl_bytes_target | 1,577 | 0.0171 | 0.0612 | 14 | 9 | 8.141e-04 | {'compact_rbf_32': 1, 'compact_rbf_32+residual12_b6': 1, 'grid_b6': 3, 'local_taylor_2x2x2_d3+residual12_b6': 1, 'local_taylor_3x3x3_d3': 1, 'polynomial_implicit_d4+residual12_b6': 1, 'structural_program_p2': 4, 'structural_program_p2+residual12_b6': 2} |
| mdl_decoder_aware | 1,635 | 0.0167 | 0.0566 | 14 | 10 | 7.208e-04 | {'compact_rbf_32': 1, 'compact_rbf_32+residual12_b6': 1, 'grid_b6': 3, 'local_taylor_2x2x2_d3+residual12_b6': 1, 'local_taylor_3x3x3_d3': 1, 'structural_program_p2': 4, 'structural_program_p2+residual12_b6': 2, 'usir_grid_d12': 1} |
| mdl_model_only_ablation | 2,141 | 0.0135 | 0.0437 | 14 | 12 | 3.407e-04 | {'compact_rbf_32': 1, 'grid_b6': 6, 'local_taylor_3x3x3_d3': 1, 'structural_program_p2': 4, 'usir_grid_d12': 2} |
| mdl_rate_distortion_beta1e4 | 376 | 0.0408 | 0.1006 | 5 | 5 | 3.030e-04 | {'structural_program_p2': 13, 'structural_program_p2+residual12_b6': 1} |
| mdl_rate_distortion_constrained_beta1e4 | 1,583 | 0.0161 | 0.0597 | 14 | 9 | 9.151e-04 | {'compact_rbf_32': 1, 'compact_rbf_32+residual12_b6': 1, 'grid_b6': 3, 'local_taylor_2x2x2_d3+residual12_b6': 1, 'polynomial_implicit_d4+residual12_b6': 1, 'structural_program_p2': 4, 'structural_program_p2+residual12_b6': 3} |

MDL two-part description length is `L(model) + L(residual) + metadata`; residual entries add a 12^3 quantized correction grid. `mdl_bytes_target` minimizes complete bytes among validation-feasible descriptions; `mdl_decoder_aware` adds a decoder-work proxy constrained to feasible descriptions; beta-sweep rules show pure Lagrangian trade-offs at selected beta values.

| shape | candidates | val feasible | error-only | B | MDL target | B | MDL test RMS | model-only | B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | 16 | 16 | structural_program_p2+residual12_b6 | 596 | structural_program_p2 | 287 | 8.345e-09 | structural_program_p2 | 287 |
| torus | 16 | 14 | structural_program_p2+residual12_b6 | 1,711 | structural_program_p2 | 320 | 0.0012 | structural_program_p2 | 320 |
| mechanical_assembly | 16 | 5 | grid_b6+residual12_b6 | 3,031 | local_taylor_2x2x2_d3+residual12_b6 | 1,820 | 0.0266 | grid_b6 | 2,195 |
| aircraft_assembly | 16 | 4 | grid_b6 | 4,685 | grid_b6 | 4,685 | 0.0269 | grid_b6 | 4,685 |
| repeated_architecture | 16 | 4 | grid_b8+residual12_b6 | 2,835 | grid_b6 | 1,692 | 0.0091 | grid_b6 | 1,692 |
| terrain | 16 | 10 | grid_b6 | 3,971 | polynomial_implicit_d4+residual12_b6 | 2,387 | 0.0215 | usir_grid_d12 | 3,192 |
| sharp_box | 16 | 2 | grid_b6 | 1,520 | grid_b6 | 1,520 | 0.0100 | grid_b6 | 1,520 |
| repeated_structures | 16 | 11 | grid_b8+residual12_b6 | 13,117 | structural_program_p2 | 422 | 0.0225 | structural_program_p2 | 422 |
| thin_concavity | 16 | 10 | grid_b8+residual12_b6 | 2,102 | structural_program_p2 | 336 | 0.0124 | structural_program_p2 | 336 |
| hollow_shell | 16 | 11 | grid_b8 | 2,826 | structural_program_p2+residual12_b6 | 788 | 0.0072 | usir_grid_d12 | 1,474 |
| curved_ripple | 16 | 11 | grid_b8+residual12_b6 | 8,583 | structural_program_p2+residual12_b6 | 2,014 | 0.0203 | grid_b6 | 4,047 |
| rabbit | 16 | 6 | grid_b8+residual12_b6 | 14,956 | compact_rbf_32+residual12_b6 | 2,753 | 0.0268 | grid_b6 | 6,742 |
| parametric_wave | 16 | 12 | grid_b8+residual12_b6 | 6,636 | local_taylor_3x3x3_d3 | 1,889 | 0.0219 | local_taylor_3x3x3_d3 | 1,889 |
| mixed_smooth_sharp | 16 | 1 | grid_b6+residual12_b6 | 4,783 | compact_rbf_32 | 1,169 | 0.0329 | compact_rbf_32 | 1,169 |

## 5. E3 — Entropy-aware structural compression

Existing structural program raw serialized payloads coded with raw, zlib, canonical Huffman and static arithmetic byte coders inside identical ITG1 containers (roundtrip verified); repeated 4x4x4 quantized grid blocks encoded with a shared dictionary plus Huffman/arithmetic index maps and per-block metadata on all 14 shapes. Complete serialized bytes include headers, dictionaries, tables and metadata.

| shape | method | raw B | zlib B | payload B | RMS | max | normal° | sign err | IoU | thin recall | topo exact | decode s | encode s | coded payload B | source payload B | dict size | reuse | saved vs indep |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | structural_payload_raw | 373 | 269 | 51 | 8.345e-09 | 8.345e-09 | 3.175e-07 | 0.0000 | 1.000 | 1.000 | True | 2.515e-05 | 8.881e-05 | 51 | 51 |  | — |  |
| sphere | structural_payload_zlib | 371 | 295 | 47 | 8.345e-09 | 8.345e-09 | 3.175e-07 | 0.0000 | 1.000 | 1.000 | True | 1.468e-05 | 6.943e-05 | 47 | 51 |  | — |  |
| sphere | structural_payload_huffman | 402 | 306 | 72 | 8.345e-09 | 8.345e-09 | 3.175e-07 | 0.0000 | 1.000 | 1.000 | True | 9.200e-05 | 3.414e-04 | 72 | 51 |  | — |  |
| sphere | structural_payload_arithmetic | 408 | 306 | 72 | 8.345e-09 | 8.345e-09 | 3.175e-07 | 0.0000 | 1.000 | 1.000 | True | 2.386e-04 | 5.375e-04 | 72 | 51 |  | — |  |
| sphere | grid_q8_huffman_independent | 12,820 | 5,177 | 12,491 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.02285 | 0.0231 |  |  |  | — |  |
| sphere | grid_q8_dictionary_huffman | 6,833 | 4,491 | 6,553 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.00114 | 0.0035 |  |  | 216 | 0.000 | 686 |
| sphere | grid_q8_dictionary_arithmetic | 6,838 | 4,488 | 6,552 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.00188 | 0.0047 |  |  | 216 | 0.000 |  |
| torus | structural_payload_raw | 397 | 305 | 76 | 0.0012 | 0.0022 | 0.32 | 0.0000 | 1.000 | 1.000 | True | 2.242e-05 | 9.087e-05 | 76 | 76 |  | — |  |
| torus | structural_payload_zlib | 398 | 325 | 75 | 0.0012 | 0.0022 | 0.32 | 0.0000 | 1.000 | 1.000 | True | 1.363e-05 | 7.554e-05 | 75 | 76 |  | — |  |
| torus | structural_payload_huffman | 460 | 350 | 130 | 0.0012 | 0.0022 | 0.32 | 0.0000 | 1.000 | 1.000 | True | 1.273e-04 | 5.023e-04 | 130 | 76 |  | — |  |
| torus | structural_payload_arithmetic | 466 | 363 | 130 | 0.0012 | 0.0022 | 0.32 | 0.0000 | 1.000 | 1.000 | True | 3.311e-04 | 6.696e-04 | 130 | 76 |  | — |  |
| torus | grid_q8_huffman_independent | 13,903 | 5,538 | 13,575 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.02241 | 0.0236 |  |  |  | — |  |
| torus | grid_q8_dictionary_huffman | 6,693 | 4,584 | 6,414 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.00105 | 0.0032 |  |  | 216 | 0.000 | 954 |
| torus | grid_q8_dictionary_arithmetic | 6,698 | 4,583 | 6,413 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.00157 | 0.0037 |  |  | 216 | 0.000 |  |
| mechanical_assembly | structural_payload_raw | 457 | 368 | 120 | 0.0537 | 0.1504 | 33.97 | 0.0294 | 0.694 | 0.841 | True | 1.493e-05 | 6.872e-05 | 120 | 120 |  | — |  |
| mechanical_assembly | structural_payload_zlib | 456 | 384 | 117 | 0.0537 | 0.1504 | 33.97 | 0.0294 | 0.694 | 0.841 | True | 1.184e-05 | 6.641e-05 | 117 | 120 |  | — |  |
| mechanical_assembly | structural_payload_huffman | 555 | 440 | 210 | 0.0537 | 0.1504 | 33.97 | 0.0294 | 0.694 | 0.841 | True | 1.830e-04 | 5.299e-04 | 210 | 120 |  | — |  |
| mechanical_assembly | structural_payload_arithmetic | 560 | 434 | 209 | 0.0537 | 0.1504 | 33.97 | 0.0294 | 0.694 | 0.841 | True | 4.663e-04 | 9.451e-04 | 209 | 120 |  | — |  |
| mechanical_assembly | grid_q8_huffman_independent | 13,801 | 7,612 | 13,459 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.02063 | 0.0193 |  |  |  | — |  |
| mechanical_assembly | grid_q8_dictionary_huffman | 5,624 | 4,346 | 5,331 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 8.350e-04 | 0.0046 |  |  | 164 | 0.241 | 3266 |
| mechanical_assembly | grid_q8_dictionary_arithmetic | 5,629 | 4,351 | 5,330 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.00141 | 0.0054 |  |  | 164 | 0.241 |  |
| aircraft_assembly | structural_payload_raw | 414 | 327 | 81 | 0.0450 | 0.1418 | 44.16 | 0.1094 | 0.209 | 0.580 | False | 1.328e-05 | 6.316e-05 | 81 | 81 |  | — |  |
| aircraft_assembly | structural_payload_zlib | 419 | 349 | 84 | 0.0450 | 0.1418 | 44.16 | 0.1094 | 0.209 | 0.580 | False | 1.100e-05 | 6.035e-05 | 84 | 81 |  | — |  |
| aircraft_assembly | structural_payload_huffman | 489 | 371 | 147 | 0.0450 | 0.1418 | 44.16 | 0.1094 | 0.209 | 0.580 | False | 1.265e-04 | 3.857e-04 | 147 | 81 |  | — |  |
| aircraft_assembly | structural_payload_arithmetic | 495 | 381 | 147 | 0.0450 | 0.1418 | 44.16 | 0.1094 | 0.209 | 0.580 | False | 3.192e-04 | 6.490e-04 | 147 | 81 |  | — |  |
| aircraft_assembly | grid_q8_huffman_independent | 14,199 | 12,325 | 13,859 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.02156 | 0.0203 |  |  |  | — |  |
| aircraft_assembly | grid_q8_dictionary_huffman | 11,936 | 9,940 | 11,644 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.00105 | 0.0150 |  |  | 216 | 0.000 | 2385 |
| aircraft_assembly | grid_q8_dictionary_arithmetic | 11,941 | 9,934 | 11,643 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.00158 | 0.0145 |  |  | 216 | 0.000 |  |
| repeated_architecture | structural_payload_raw | 422 | 312 | 85 | 0.1164 | 0.2570 | 75.64 | 0.2203 | 0.050 | 0.508 | False | 1.439e-05 | 6.492e-05 | 85 | 85 |  | — |  |
| repeated_architecture | structural_payload_zlib | 418 | 340 | 79 | 0.1164 | 0.2570 | 75.64 | 0.2203 | 0.050 | 0.508 | False | 1.146e-05 | 6.162e-05 | 79 | 85 |  | — |  |
| repeated_architecture | structural_payload_huffman | 478 | 371 | 132 | 0.1164 | 0.2570 | 75.64 | 0.2203 | 0.050 | 0.508 | False | 1.178e-04 | 3.646e-04 | 132 | 85 |  | — |  |
| repeated_architecture | structural_payload_arithmetic | 484 | 371 | 132 | 0.1164 | 0.2570 | 75.64 | 0.2203 | 0.050 | 0.508 | False | 3.059e-04 | 6.215e-04 | 132 | 85 |  | — |  |
| repeated_architecture | grid_q8_huffman_independent | 12,434 | 5,407 | 12,090 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.01828 | 0.0174 |  |  |  | — |  |
| repeated_architecture | grid_q8_dictionary_huffman | 4,325 | 3,492 | 4,030 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 8.366e-04 | 0.0186 |  |  | 165 | 0.236 | 1915 |
| repeated_architecture | grid_q8_dictionary_arithmetic | 4,330 | 3,488 | 4,029 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.00140 | 0.0198 |  |  | 165 | 0.236 |  |
| terrain | structural_payload_raw | 408 | 311 | 85 | 0.0467 | 0.1468 | 22.17 | 0.0565 | 0.717 | 0.823 | False | 1.466e-05 | 6.379e-05 | 85 | 85 |  | — |  |
| terrain | structural_payload_zlib | 405 | 333 | 80 | 0.0467 | 0.1468 | 22.17 | 0.0565 | 0.717 | 0.823 | False | 1.677e-05 | 6.661e-05 | 80 | 85 |  | — |  |
| terrain | structural_payload_huffman | 472 | 374 | 140 | 0.0467 | 0.1468 | 22.17 | 0.0565 | 0.717 | 0.823 | False | 1.243e-04 | 3.792e-04 | 140 | 85 |  | — |  |
| terrain | structural_payload_arithmetic | 478 | 364 | 140 | 0.0467 | 0.1468 | 22.17 | 0.0565 | 0.717 | 0.823 | False | 3.069e-04 | 6.461e-04 | 140 | 85 |  | — |  |
| terrain | grid_q8_huffman_independent | 14,373 | 9,934 | 14,043 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.02174 | 0.0195 |  |  |  | — |  |
| terrain | grid_q8_dictionary_huffman | 8,731 | 8,087 | 8,450 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 9.770e-04 | 0.0385 |  |  | 216 | 0.000 | 1847 |
| terrain | grid_q8_dictionary_arithmetic | 8,736 | 8,084 | 8,449 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.00164 | 0.0401 |  |  | 216 | 0.000 |  |
| sharp_box | structural_payload_raw | 410 | 312 | 85 | 0.0832 | 0.1848 | 61.83 | 0.1562 | 0.166 | 0.546 | False | 1.503e-05 | 6.623e-05 | 85 | 85 |  | — |  |
| sharp_box | structural_payload_zlib | 407 | 333 | 80 | 0.0832 | 0.1848 | 61.83 | 0.1562 | 0.166 | 0.546 | False | 1.147e-05 | 6.812e-05 | 80 | 85 |  | — |  |
| sharp_box | structural_payload_huffman | 471 | 369 | 137 | 0.0832 | 0.1848 | 61.83 | 0.1562 | 0.166 | 0.546 | False | 1.194e-04 | 3.715e-04 | 137 | 85 |  | — |  |
| sharp_box | structural_payload_arithmetic | 476 | 365 | 136 | 0.0832 | 0.1848 | 61.83 | 0.1562 | 0.166 | 0.546 | False | 3.001e-04 | 6.318e-04 | 136 | 85 |  | — |  |
| sharp_box | grid_q8_huffman_independent | 12,780 | 3,710 | 12,448 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.02001 | 0.0190 |  |  |  | — |  |
| sharp_box | grid_q8_dictionary_huffman | 3,887 | 2,834 | 3,604 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 8.401e-04 | 0.0049 |  |  | 148 | 0.315 | 876 |
| sharp_box | grid_q8_dictionary_arithmetic | 3,891 | 2,850 | 3,602 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.00137 | 0.0049 |  |  | 148 | 0.315 |  |
| repeated_structures | structural_payload_raw | 492 | 395 | 155 | 0.0225 | 0.0722 | 24.41 | 0.0145 | 0.455 | 0.649 | False | 2.290e-05 | 1.072e-04 | 155 | 155 |  | — |  |
| repeated_structures | structural_payload_zlib | 491 | 416 | 152 | 0.0225 | 0.0722 | 24.41 | 0.0145 | 0.455 | 0.649 | False | 1.568e-05 | 8.839e-05 | 152 | 155 |  | — |  |
| repeated_structures | structural_payload_huffman | 610 | 473 | 265 | 0.0225 | 0.0722 | 24.41 | 0.0145 | 0.455 | 0.649 | False | 2.995e-04 | 8.579e-04 | 265 | 155 |  | — |  |
| repeated_structures | structural_payload_arithmetic | 615 | 469 | 264 | 0.0225 | 0.0722 | 24.41 | 0.0145 | 0.455 | 0.649 | False | 6.797e-04 | 0.0014 | 264 | 155 |  | — |  |
| repeated_structures | grid_q8_huffman_independent | 14,076 | 13,113 | 13,734 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.02511 | 0.0245 |  |  |  | — |  |
| repeated_structures | grid_q8_dictionary_huffman | 14,242 | 13,576 | 13,948 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.00122 | 0.0060 |  |  | 216 | 0.000 | -463 |
| repeated_structures | grid_q8_dictionary_arithmetic | 14,247 | 13,577 | 13,947 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.00182 | 0.0068 |  |  | 216 | 0.000 |  |
| thin_concavity | structural_payload_raw | 411 | 322 | 81 | 0.0124 | 0.0287 | 17.76 | 0.0238 | 0.213 | 0.526 | True | 1.867e-05 | 8.281e-05 | 81 | 81 |  | — |  |
| thin_concavity | structural_payload_zlib | 416 | 343 | 84 | 0.0124 | 0.0287 | 17.76 | 0.0238 | 0.213 | 0.526 | True | 1.412e-05 | 7.890e-05 | 84 | 81 |  | — |  |
| thin_concavity | structural_payload_huffman | 486 | 376 | 147 | 0.0124 | 0.0287 | 17.76 | 0.0238 | 0.213 | 0.526 | True | 1.629e-04 | 5.064e-04 | 147 | 81 |  | — |  |
| thin_concavity | structural_payload_arithmetic | 492 | 377 | 147 | 0.0124 | 0.0287 | 17.76 | 0.0238 | 0.213 | 0.526 | True | 3.101e-04 | 7.211e-04 | 147 | 81 |  | — |  |
| thin_concavity | grid_q8_huffman_independent | 11,639 | 2,795 | 11,302 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.01939 | 0.0195 |  |  |  | — |  |
| thin_concavity | grid_q8_dictionary_huffman | 2,844 | 2,288 | 2,556 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 7.912e-04 | 0.0069 |  |  | 136 | 0.370 | 507 |
| thin_concavity | grid_q8_dictionary_arithmetic | 2,849 | 2,301 | 2,555 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.00133 | 0.0070 |  |  | 136 | 0.370 |  |
| hollow_shell | structural_payload_raw | 379 | 281 | 51 | 0.0680 | 0.1251 | 58.01 | 0.1732 | 0.595 | 0.809 | False | 1.537e-05 | 6.680e-05 | 51 | 51 |  | — |  |
| hollow_shell | structural_payload_zlib | 381 | 297 | 51 | 0.0680 | 0.1251 | 58.01 | 0.1732 | 0.595 | 0.809 | False | 1.183e-05 | 5.817e-05 | 51 | 51 |  | — |  |
| hollow_shell | structural_payload_huffman | 415 | 320 | 79 | 0.0680 | 0.1251 | 58.01 | 0.1732 | 0.595 | 0.809 | False | 7.175e-05 | 2.509e-04 | 79 | 51 |  | — |  |
| hollow_shell | structural_payload_arithmetic | 421 | 317 | 79 | 0.0680 | 0.1251 | 58.01 | 0.1732 | 0.595 | 0.809 | False | 1.899e-04 | 4.033e-04 | 79 | 51 |  | — |  |
| hollow_shell | grid_q8_huffman_independent | 12,732 | 5,835 | 12,397 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.01902 | 0.0179 |  |  |  | — |  |
| hollow_shell | grid_q8_dictionary_huffman | 6,847 | 4,500 | 6,561 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 9.390e-04 | 0.0031 |  |  | 216 | 0.000 | 1335 |
| hollow_shell | grid_q8_dictionary_arithmetic | 6,852 | 4,494 | 6,560 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.00155 | 0.0040 |  |  | 216 | 0.000 |  |
| curved_ripple | structural_payload_raw | 414 | 314 | 85 | 0.0298 | 0.0664 | 27.66 | 0.0219 | 0.855 | 0.792 | True | 1.257e-05 | 5.935e-05 | 85 | 85 |  | — |  |
| curved_ripple | structural_payload_zlib | 409 | 338 | 78 | 0.0298 | 0.0664 | 27.66 | 0.0219 | 0.855 | 0.792 | True | 1.081e-05 | 5.817e-05 | 78 | 85 |  | — |  |
| curved_ripple | structural_payload_huffman | 475 | 364 | 137 | 0.0298 | 0.0664 | 27.66 | 0.0219 | 0.855 | 0.792 | True | 1.179e-04 | 3.721e-04 | 137 | 85 |  | — |  |
| curved_ripple | structural_payload_arithmetic | 480 | 360 | 136 | 0.0298 | 0.0664 | 27.66 | 0.0219 | 0.855 | 0.792 | True | 2.965e-04 | 6.121e-04 | 136 | 85 |  | — |  |
| curved_ripple | grid_q8_huffman_independent | 13,738 | 13,156 | 13,402 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.02096 | 0.0192 |  |  |  | — |  |
| curved_ripple | grid_q8_dictionary_huffman | 10,057 | 8,396 | 9,770 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 9.534e-04 | 0.0034 |  |  | 216 | 0.000 | 4760 |
| curved_ripple | grid_q8_dictionary_arithmetic | 10,062 | 8,391 | 9,769 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.00157 | 0.0043 |  |  | 216 | 0.000 |  |
| rabbit | structural_payload_raw | 434 | 342 | 110 | 0.0778 | 0.1770 | 46.07 | 0.1339 | 0.562 | 0.660 | False | 1.335e-05 | 6.148e-05 | 110 | 110 |  | — |  |
| rabbit | structural_payload_zlib | 431 | 361 | 105 | 0.0778 | 0.1770 | 46.07 | 0.1339 | 0.562 | 0.660 | False | 1.067e-05 | 6.170e-05 | 105 | 110 |  | — |  |
| rabbit | structural_payload_huffman | 515 | 399 | 183 | 0.0778 | 0.1770 | 46.07 | 0.1339 | 0.562 | 0.660 | False | 1.587e-04 | 4.674e-04 | 183 | 110 |  | — |  |
| rabbit | structural_payload_arithmetic | 520 | 402 | 182 | 0.0778 | 0.1770 | 46.07 | 0.1339 | 0.562 | 0.660 | False | 4.023e-04 | 8.061e-04 | 182 | 110 |  | — |  |
| rabbit | grid_q8_huffman_independent | 13,856 | 13,200 | 13,527 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.02017 | 0.0189 |  |  |  | — |  |
| rabbit | grid_q8_dictionary_huffman | 15,401 | 14,776 | 15,120 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 9.989e-04 | 0.0042 |  |  | 216 | 0.000 | -1576 |
| rabbit | grid_q8_dictionary_arithmetic | 15,406 | 14,773 | 15,119 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.00159 | 0.0050 |  |  | 216 | 0.000 |  |
| parametric_wave | structural_payload_raw | 382 | 285 | 51 | 0.0276 | 0.0519 | 21.16 | 0.0148 | 0.819 | 0.793 | True | 1.396e-05 | 6.037e-05 | 51 | 51 |  | — |  |
| parametric_wave | structural_payload_zlib | 386 | 305 | 53 | 0.0276 | 0.0519 | 21.16 | 0.0148 | 0.819 | 0.793 | True | 1.044e-05 | 5.550e-05 | 53 | 51 |  | — |  |
| parametric_wave | structural_payload_huffman | 423 | 319 | 84 | 0.0276 | 0.0519 | 21.16 | 0.0148 | 0.819 | 0.793 | True | 7.306e-05 | 2.491e-04 | 84 | 51 |  | — |  |
| parametric_wave | structural_payload_arithmetic | 429 | 323 | 84 | 0.0276 | 0.0519 | 21.16 | 0.0148 | 0.819 | 0.793 | True | 1.923e-04 | 4.054e-04 | 84 | 51 |  | — |  |
| parametric_wave | grid_q8_huffman_independent | 13,878 | 11,305 | 13,540 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.02028 | 0.0192 |  |  |  | — |  |
| parametric_wave | grid_q8_dictionary_huffman | 10,811 | 8,050 | 10,521 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 9.683e-04 | 0.0035 |  |  | 216 | 0.000 | 3255 |
| parametric_wave | grid_q8_dictionary_arithmetic | 10,816 | 8,044 | 10,520 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.00154 | 0.0043 |  |  | 216 | 0.000 |  |
| mixed_smooth_sharp | structural_payload_raw | 481 | 387 | 145 | 0.0481 | 0.1007 | 32.51 | 0.0149 | 0.709 | 0.779 | True | 1.333e-05 | 6.854e-05 | 145 | 145 |  | — |  |
| mixed_smooth_sharp | structural_payload_zlib | 482 | 409 | 144 | 0.0481 | 0.1007 | 32.51 | 0.0149 | 0.709 | 0.779 | True | 1.108e-05 | 8.285e-05 | 144 | 145 |  | — |  |
| mixed_smooth_sharp | structural_payload_huffman | 590 | 460 | 246 | 0.0481 | 0.1007 | 32.51 | 0.0149 | 0.709 | 0.779 | True | 2.189e-04 | 6.123e-04 | 246 | 145 |  | — |  |
| mixed_smooth_sharp | structural_payload_arithmetic | 595 | 464 | 245 | 0.0481 | 0.1007 | 32.51 | 0.0149 | 0.709 | 0.779 | True | 5.540e-04 | 0.0011 | 245 | 145 |  | — |  |
| mixed_smooth_sharp | grid_q8_huffman_independent | 13,730 | 11,188 | 13,389 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.02010 | 0.0190 |  |  |  | — |  |
| mixed_smooth_sharp | grid_q8_dictionary_huffman | 10,186 | 7,842 | 9,894 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 9.567e-04 | 0.0047 |  |  | 216 | 0.000 | 3346 |
| mixed_smooth_sharp | grid_q8_dictionary_arithmetic | 10,191 | 7,837 | 9,893 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.00157 | 0.0056 |  |  | 216 | 0.000 |  |

| method | mean zlib B | mean RMS | mean decode s |
| --- | --- | --- | --- |
| grid_q8_dictionary_arithmetic | 6,942 | 0.0086 | 0.00156 |
| grid_q8_dictionary_huffman | 6,943 | 0.0086 | 9.681e-04 |
| grid_q8_huffman_independent | 8,592 | 0.0086 | 0.02089 |
| structural_payload_arithmetic | 378 | 0.0452 | 3.495e-04 |
| structural_payload_huffman | 378 | 0.0452 | 1.424e-04 |
| structural_payload_raw | 324 | 0.0452 | 1.643e-05 |
| structural_payload_zlib | 345 | 0.0452 | 1.254e-05 |

## 6. E4 — Conditional spatial coding and entropy estimation

8-bit global trilinear grid fields encoded with predictors none/delta_x/delta_linear and zlib, canonical Huffman, static arithmetic or context-conditioned Huffman (contexts from previous residual symbol in spatial scan order); actual byte sizes include tables/metadata and decode time is measured. Plug-in, Miller-Madow, Chao-Shen, order-1 and conditional entropy/mutual information estimates are computed for each shape.

| shape | method | raw B | zlib B | payload B | RMS | max | normal° | sign err | IoU | thin recall | topo exact | decode s | encode s | symbol stream B | table B | residual H0 bits/sym |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | q8_none_zlib | 3,014 | 2,796 | 2,692 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 5.794e-04 | 0.0019 | 2559 | 0 | 6.949 |
| sphere | q8_none_huffman | 12,820 | 5,177 | 12,491 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.01977 | 0.0181 | 12355 | 294 | 6.949 |
| sphere | q8_none_arithmetic | 12,819 | 12,682 | 12,484 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.05394 | 0.0433 | 12345 | 328 | 6.949 |
| sphere | q8_none_context_huffman | 12,875 | 6,156 | 12,530 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.02783 | 0.0273 | 12386 | 333 | 6.949 |
| sphere | q8_delta_x_zlib | 3,534 | 3,412 | 3,206 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 5.875e-04 | 0.0024 | 3070 | 0 | 4.993 |
| sphere | q8_delta_x_huffman | 9,347 | 5,426 | 9,013 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.01583 | 0.0160 | 8874 | 180 | 4.993 |
| sphere | q8_delta_x_arithmetic | 9,326 | 8,887 | 8,986 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.04412 | 0.0374 | 8844 | 207 | 4.993 |
| sphere | q8_delta_x_context_huffman | 7,589 | 4,974 | 7,239 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.01503 | 0.0160 | 7092 | 236 | 4.993 |
| sphere | q8_delta_linear_zlib | 2,180 | 2,029 | 1,842 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 5.404e-04 | 0.0018 | 1701 | 0 | 4.696 |
| sphere | q8_delta_linear_huffman | 8,743 | 4,093 | 8,399 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.01284 | 0.0135 | 8255 | 62 | 4.696 |
| sphere | q8_delta_linear_arithmetic | 8,709 | 8,615 | 8,359 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.04292 | 0.0332 | 8212 | 89 | 4.696 |
| sphere | q8_delta_linear_context_huffman | 7,782 | 5,238 | 7,422 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.01549 | 0.0159 | 7270 | 161 | 4.696 |
| torus | q8_none_zlib | 2,898 | 2,765 | 2,577 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 5.750e-04 | 0.0020 | 2444 | 0 | 7.486 |
| torus | q8_none_huffman | 13,903 | 5,538 | 13,575 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.02222 | 0.0202 | 13439 | 444 | 7.486 |
| torus | q8_none_arithmetic | 13,880 | 13,681 | 13,546 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.06100 | 0.0489 | 13407 | 462 | 7.486 |
| torus | q8_none_context_huffman | 13,874 | 6,524 | 13,530 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.02599 | 0.0241 | 13386 | 518 | 7.486 |
| torus | q8_delta_x_zlib | 4,261 | 4,123 | 3,934 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 6.655e-04 | 0.0024 | 3798 | 0 | 5.150 |
| torus | q8_delta_x_huffman | 9,713 | 6,480 | 9,380 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.01518 | 0.0158 | 9241 | 279 | 5.150 |
| torus | q8_delta_x_arithmetic | 9,697 | 9,272 | 9,358 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.04521 | 0.0356 | 9216 | 308 | 5.150 |
| torus | q8_delta_x_context_huffman | 7,665 | 6,247 | 7,316 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.01486 | 0.0159 | 7169 | 370 | 5.150 |
| torus | q8_delta_linear_zlib | 2,286 | 2,183 | 1,949 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 4.663e-04 | 0.0017 | 1808 | 0 | 4.732 |
| torus | q8_delta_linear_huffman | 8,808 | 5,326 | 8,465 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.01292 | 0.0130 | 8321 | 78 | 4.732 |
| torus | q8_delta_linear_arithmetic | 8,792 | 8,683 | 8,443 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.04295 | 0.0332 | 8296 | 111 | 4.732 |
| torus | q8_delta_linear_context_huffman | 7,746 | 5,423 | 7,387 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.01517 | 0.0157 | 7235 | 219 | 4.732 |
| mechanical_assembly | q8_none_zlib | 3,344 | 3,156 | 3,009 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 5.387e-04 | 0.0018 | 2876 | 0 | 7.402 |
| mechanical_assembly | q8_none_huffman | 13,801 | 7,612 | 13,459 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.02088 | 0.0199 | 13323 | 472 | 7.402 |
| mechanical_assembly | q8_none_arithmetic | 13,775 | 13,606 | 13,427 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.06102 | 0.0471 | 13288 | 488 | 7.402 |
| mechanical_assembly | q8_none_context_huffman | 13,709 | 7,965 | 13,351 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.02474 | 0.0237 | 13207 | 524 | 7.402 |
| mechanical_assembly | q8_delta_x_zlib | 3,897 | 3,728 | 3,556 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 5.241e-04 | 0.0019 | 3420 | 0 | 4.149 |
| mechanical_assembly | q8_delta_x_huffman | 8,069 | 6,066 | 7,722 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.01157 | 0.0126 | 7583 | 328 | 4.149 |
| mechanical_assembly | q8_delta_x_arithmetic | 8,022 | 7,736 | 7,669 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.03948 | 0.0297 | 7527 | 349 | 4.149 |
| mechanical_assembly | q8_delta_x_context_huffman | 6,677 | 5,634 | 6,314 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.01311 | 0.0151 | 6167 | 544 | 4.149 |
| mechanical_assembly | q8_delta_linear_zlib | 2,798 | 2,699 | 2,447 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 4.798e-04 | 0.0017 | 2306 | 0 | 4.902 |
| mechanical_assembly | q8_delta_linear_huffman | 9,163 | 5,792 | 8,806 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.01596 | 0.0172 | 8662 | 112 | 4.902 |
| mechanical_assembly | q8_delta_linear_arithmetic | 9,133 | 9,065 | 8,770 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.04464 | 0.0343 | 8623 | 144 | 4.902 |
| mechanical_assembly | q8_delta_linear_context_huffman | 8,179 | 6,204 | 7,806 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.01601 | 0.0163 | 7654 | 313 | 4.902 |
| aircraft_assembly | q8_none_zlib | 8,404 | 8,228 | 8,071 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 5.828e-04 | 0.0023 | 7938 | 0 | 7.620 |
| aircraft_assembly | q8_none_huffman | 14,199 | 12,325 | 13,859 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.02193 | 0.0198 | 13723 | 490 | 7.620 |
| aircraft_assembly | q8_none_arithmetic | 14,153 | 14,011 | 13,807 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.06068 | 0.0518 | 13668 | 492 | 7.620 |
| aircraft_assembly | q8_none_context_huffman | 14,185 | 12,372 | 13,829 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.02658 | 0.0239 | 13685 | 574 | 7.620 |
| aircraft_assembly | q8_delta_x_zlib | 5,488 | 5,420 | 5,149 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 5.254e-04 | 0.0022 | 5013 | 0 | 4.829 |
| aircraft_assembly | q8_delta_x_huffman | 9,306 | 7,664 | 8,961 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.01322 | 0.0136 | 8822 | 404 | 4.829 |
| aircraft_assembly | q8_delta_x_arithmetic | 9,278 | 9,065 | 8,927 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.04299 | 0.0329 | 8785 | 432 | 4.829 |
| aircraft_assembly | q8_delta_x_context_huffman | 7,515 | 6,811 | 7,154 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.01583 | 0.0157 | 7007 | 562 | 4.829 |
| aircraft_assembly | q8_delta_linear_zlib | 5,993 | 5,911 | 5,644 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 5.323e-04 | 0.0023 | 5503 | 0 | 4.806 |
| aircraft_assembly | q8_delta_linear_huffman | 9,027 | 7,945 | 8,672 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.01345 | 0.0137 | 8528 | 162 | 4.806 |
| aircraft_assembly | q8_delta_linear_arithmetic | 9,011 | 8,919 | 8,650 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.04558 | 0.0350 | 8503 | 190 | 4.806 |
| aircraft_assembly | q8_delta_linear_context_huffman | 8,632 | 7,813 | 8,261 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.01714 | 0.0177 | 8109 | 441 | 4.806 |
| repeated_architecture | q8_none_zlib | 2,079 | 1,970 | 1,742 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 5.691e-04 | 0.0020 | 1609 | 0 | 6.666 |
| repeated_architecture | q8_none_huffman | 12,434 | 5,407 | 12,090 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.01873 | 0.0198 | 11954 | 366 | 6.666 |
| repeated_architecture | q8_none_arithmetic | 12,416 | 12,293 | 12,066 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.05695 | 0.0472 | 11927 | 399 | 6.666 |
| repeated_architecture | q8_none_context_huffman | 11,904 | 5,268 | 11,544 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.02204 | 0.0213 | 11400 | 420 | 6.666 |
| repeated_architecture | q8_delta_x_zlib | 3,179 | 3,002 | 2,836 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 5.214e-04 | 0.0018 | 2700 | 0 | 4.722 |
| repeated_architecture | q8_delta_x_huffman | 9,014 | 5,324 | 8,665 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.01330 | 0.0135 | 8526 | 280 | 4.722 |
| repeated_architecture | q8_delta_x_arithmetic | 8,964 | 8,720 | 8,609 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.04309 | 0.0341 | 8467 | 299 | 4.722 |
| repeated_architecture | q8_delta_x_context_huffman | 8,134 | 5,896 | 7,769 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.01617 | 0.0166 | 7622 | 672 | 4.722 |
| repeated_architecture | q8_delta_linear_zlib | 2,265 | 2,154 | 1,912 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 5.307e-04 | 0.0019 | 1771 | 0 | 4.624 |
| repeated_architecture | q8_delta_linear_huffman | 8,792 | 4,595 | 8,433 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.01308 | 0.0139 | 8289 | 241 | 4.624 |
| repeated_architecture | q8_delta_linear_arithmetic | 8,767 | 8,648 | 8,402 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.04439 | 0.0328 | 8255 | 257 | 4.624 |
| repeated_architecture | q8_delta_linear_context_huffman | 7,926 | 4,856 | 7,551 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.01582 | 0.0164 | 7399 | 461 | 4.624 |
| terrain | q8_none_zlib | 7,047 | 6,949 | 6,724 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 6.167e-04 | 0.0023 | 6591 | 0 | 7.715 |
| terrain | q8_none_huffman | 14,373 | 9,934 | 14,043 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.02359 | 0.0216 | 13907 | 514 | 7.715 |
| terrain | q8_none_arithmetic | 14,342 | 14,188 | 14,006 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.06496 | 0.0521 | 13867 | 527 | 7.715 |
| terrain | q8_none_context_huffman | 13,735 | 9,895 | 13,389 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.02683 | 0.0254 | 13245 | 615 | 7.715 |
| terrain | q8_delta_x_zlib | 4,542 | 4,491 | 4,213 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 6.266e-04 | 0.0024 | 4077 | 0 | 3.103 |
| terrain | q8_delta_x_huffman | 6,303 | 4,827 | 5,968 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.00916 | 0.0107 | 5829 | 422 | 3.103 |
| terrain | q8_delta_x_arithmetic | 6,290 | 5,939 | 5,949 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.03391 | 0.0254 | 5807 | 436 | 3.103 |
| terrain | q8_delta_x_context_huffman | 5,304 | 4,342 | 4,953 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.01153 | 0.0134 | 4806 | 551 | 3.103 |
| terrain | q8_delta_linear_zlib | 4,975 | 4,877 | 4,636 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 5.702e-04 | 0.0025 | 4495 | 0 | 2.935 |
| terrain | q8_delta_linear_huffman | 5,746 | 5,100 | 5,401 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.00830 | 0.0102 | 5257 | 138 | 2.935 |
| terrain | q8_delta_linear_arithmetic | 5,729 | 5,645 | 5,378 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.03297 | 0.0241 | 5231 | 150 | 2.935 |
| terrain | q8_delta_linear_context_huffman | 5,705 | 5,194 | 5,344 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.01228 | 0.0138 | 5192 | 340 | 2.935 |
| sharp_box | q8_none_zlib | 2,111 | 1,993 | 1,786 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 5.671e-04 | 0.0019 | 1653 | 0 | 6.868 |
| sharp_box | q8_none_huffman | 12,780 | 3,710 | 12,448 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.01975 | 0.0189 | 12312 | 374 | 6.868 |
| sharp_box | q8_none_arithmetic | 12,761 | 12,616 | 12,423 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.05676 | 0.0455 | 12284 | 407 | 6.868 |
| sharp_box | q8_none_context_huffman | 12,676 | 4,298 | 12,328 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.02333 | 0.0228 | 12184 | 424 | 6.868 |
| sharp_box | q8_delta_x_zlib | 2,098 | 2,029 | 1,767 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 5.317e-04 | 0.0018 | 1631 | 0 | 3.756 |
| sharp_box | q8_delta_x_huffman | 7,201 | 3,221 | 6,864 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.01034 | 0.0116 | 6725 | 196 | 3.756 |
| sharp_box | q8_delta_x_arithmetic | 7,208 | 6,512 | 6,865 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.03619 | 0.0277 | 6723 | 223 | 3.756 |
| sharp_box | q8_delta_x_context_huffman | 5,644 | 3,575 | 5,291 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.01200 | 0.0135 | 5144 | 342 | 3.756 |
| sharp_box | q8_delta_linear_zlib | 1,711 | 1,591 | 1,370 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 4.820e-04 | 0.0017 | 1229 | 0 | 4.286 |
| sharp_box | q8_delta_linear_huffman | 8,051 | 3,550 | 7,704 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.01207 | 0.0127 | 7560 | 82 | 4.286 |
| sharp_box | q8_delta_linear_arithmetic | 8,027 | 7,918 | 7,674 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.04162 | 0.0310 | 7527 | 113 | 4.286 |
| sharp_box | q8_delta_linear_context_huffman | 6,519 | 3,735 | 6,156 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.01370 | 0.0146 | 6004 | 259 | 4.286 |
| repeated_structures | q8_none_zlib | 11,642 | 11,535 | 11,306 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 6.408e-04 | 0.0025 | 11173 | 0 | 7.556 |
| repeated_structures | q8_none_huffman | 14,076 | 13,113 | 13,734 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.02233 | 0.0206 | 13598 | 490 | 7.556 |
| repeated_structures | q8_none_arithmetic | 14,047 | 13,903 | 13,699 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.06134 | 0.0490 | 13560 | 494 | 7.556 |
| repeated_structures | q8_none_context_huffman | 14,169 | 13,133 | 13,811 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.02628 | 0.0245 | 13667 | 566 | 7.556 |
| repeated_structures | q8_delta_x_zlib | 6,313 | 6,263 | 5,972 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 5.562e-04 | 0.0025 | 5836 | 0 | 4.670 |
| repeated_structures | q8_delta_x_huffman | 8,994 | 6,995 | 8,647 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.01378 | 0.0137 | 8508 | 360 | 4.670 |
| repeated_structures | q8_delta_x_arithmetic | 8,955 | 8,781 | 8,602 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.04401 | 0.0340 | 8460 | 381 | 4.670 |
| repeated_structures | q8_delta_x_context_huffman | 7,131 | 6,267 | 6,768 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.01454 | 0.0158 | 6621 | 455 | 4.670 |
| repeated_structures | q8_delta_linear_zlib | 6,248 | 6,152 | 5,897 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 5.332e-04 | 0.0024 | 5756 | 0 | 4.830 |
| repeated_structures | q8_delta_linear_huffman | 9,006 | 7,410 | 8,649 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.01356 | 0.0139 | 8505 | 74 | 4.830 |
| repeated_structures | q8_delta_linear_arithmetic | 8,969 | 8,909 | 8,606 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.04396 | 0.0341 | 8459 | 105 | 4.830 |
| repeated_structures | q8_delta_linear_context_huffman | 8,461 | 7,199 | 8,088 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.01720 | 0.0172 | 7936 | 205 | 4.830 |
| thin_concavity | q8_none_zlib | 1,500 | 1,418 | 1,170 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 5.795e-04 | 0.0020 | 1037 | 0 | 6.244 |
| thin_concavity | q8_none_huffman | 11,639 | 2,795 | 11,302 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.01791 | 0.0180 | 11166 | 308 | 6.244 |
| thin_concavity | q8_none_arithmetic | 11,609 | 11,503 | 11,266 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.05344 | 0.0450 | 11127 | 329 | 6.244 |
| thin_concavity | q8_none_context_huffman | 11,422 | 3,073 | 11,069 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.02176 | 0.0219 | 10925 | 374 | 6.244 |
| thin_concavity | q8_delta_x_zlib | 1,490 | 1,421 | 1,154 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 5.343e-04 | 0.0018 | 1018 | 0 | 1.736 |
| thin_concavity | q8_delta_x_huffman | 4,191 | 1,782 | 3,849 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.00572 | 0.0080 | 3710 | 201 | 1.736 |
| thin_concavity | q8_delta_x_arithmetic | 3,707 | 3,316 | 3,359 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.02431 | 0.0172 | 3217 | 208 | 1.736 |
| thin_concavity | q8_delta_x_context_huffman | 3,687 | 1,806 | 3,329 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.00930 | 0.0114 | 3182 | 331 | 1.736 |
| thin_concavity | q8_delta_linear_zlib | 1,308 | 1,206 | 963 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 4.696e-04 | 0.0017 | 822 | 0 | 3.649 |
| thin_concavity | q8_delta_linear_huffman | 6,923 | 2,495 | 6,571 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.01069 | 0.0125 | 6427 | 90 | 3.649 |
| thin_concavity | q8_delta_linear_arithmetic | 6,921 | 6,831 | 6,563 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.03719 | 0.0287 | 6416 | 103 | 3.649 |
| thin_concavity | q8_delta_linear_context_huffman | 6,423 | 2,601 | 6,055 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.01323 | 0.0146 | 5903 | 221 | 3.649 |
| hollow_shell | q8_none_zlib | 3,027 | 2,826 | 2,699 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 5.391e-04 | 0.0019 | 2566 | 0 | 6.898 |
| hollow_shell | q8_none_huffman | 12,732 | 5,835 | 12,397 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.01918 | 0.0188 | 12261 | 288 | 6.898 |
| hollow_shell | q8_none_arithmetic | 12,736 | 12,598 | 12,395 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.05568 | 0.0453 | 12256 | 328 | 6.898 |
| hollow_shell | q8_none_context_huffman | 12,457 | 6,206 | 12,106 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.02335 | 0.0221 | 11962 | 420 | 6.898 |
| hollow_shell | q8_delta_x_zlib | 4,313 | 4,216 | 3,979 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 5.613e-04 | 0.0022 | 3843 | 0 | 5.546 |
| hollow_shell | q8_delta_x_huffman | 10,337 | 6,963 | 9,997 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.01595 | 0.0155 | 9858 | 215 | 5.546 |
| hollow_shell | q8_delta_x_arithmetic | 10,336 | 9,874 | 9,990 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.04663 | 0.0380 | 9848 | 256 | 5.546 |
| hollow_shell | q8_delta_x_context_huffman | 8,648 | 6,728 | 8,292 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.01685 | 0.0173 | 8145 | 363 | 5.546 |
| hollow_shell | q8_delta_linear_zlib | 2,363 | 2,233 | 2,019 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 5.063e-04 | 0.0018 | 1878 | 0 | 5.268 |
| hollow_shell | q8_delta_linear_huffman | 9,757 | 5,486 | 9,407 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.01437 | 0.0146 | 9263 | 90 | 5.268 |
| hollow_shell | q8_delta_linear_arithmetic | 9,746 | 9,625 | 9,390 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.04664 | 0.0361 | 9243 | 131 | 5.268 |
| hollow_shell | q8_delta_linear_context_huffman | 8,845 | 6,292 | 8,479 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.01688 | 0.0167 | 8327 | 295 | 5.268 |
| curved_ripple | q8_none_zlib | 7,584 | 7,530 | 7,255 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 6.251e-04 | 0.0023 | 7122 | 0 | 7.372 |
| curved_ripple | q8_none_huffman | 13,738 | 13,156 | 13,402 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.02137 | 0.0202 | 13266 | 468 | 7.372 |
| curved_ripple | q8_none_arithmetic | 13,722 | 13,561 | 13,380 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.05954 | 0.0482 | 13241 | 494 | 7.372 |
| curved_ripple | q8_none_context_huffman | 13,807 | 13,210 | 13,455 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.02598 | 0.0241 | 13311 | 501 | 7.372 |
| curved_ripple | q8_delta_x_zlib | 7,990 | 7,946 | 7,655 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 5.954e-04 | 0.0028 | 7519 | 0 | 5.172 |
| curved_ripple | q8_delta_x_huffman | 9,794 | 8,535 | 9,453 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.01415 | 0.0147 | 9314 | 313 | 5.172 |
| curved_ripple | q8_delta_x_arithmetic | 9,775 | 9,316 | 9,428 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.04644 | 0.0359 | 9286 | 340 | 5.172 |
| curved_ripple | q8_delta_x_context_huffman | 8,716 | 7,854 | 8,359 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.01684 | 0.0173 | 8212 | 525 | 5.172 |
| curved_ripple | q8_delta_linear_zlib | 4,800 | 4,740 | 4,455 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 5.166e-04 | 0.0021 | 4314 | 0 | 4.777 |
| curved_ripple | q8_delta_linear_huffman | 8,895 | 7,684 | 8,544 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.01279 | 0.0130 | 8400 | 96 | 4.777 |
| curved_ripple | q8_delta_linear_arithmetic | 8,890 | 8,819 | 8,533 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.04440 | 0.0337 | 8386 | 123 | 4.777 |
| curved_ripple | q8_delta_linear_context_huffman | 8,477 | 7,764 | 8,110 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.01901 | 0.0190 | 7958 | 279 | 4.777 |
| rabbit | q8_none_zlib | 13,380 | 13,322 | 13,057 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 6.617e-04 | 0.0032 | 12924 | 0 | 7.441 |
| rabbit | q8_none_huffman | 13,856 | 13,200 | 13,527 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.02168 | 0.0215 | 13391 | 488 | 7.441 |
| rabbit | q8_none_arithmetic | 13,838 | 13,686 | 13,503 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.05934 | 0.0483 | 13364 | 497 | 7.441 |
| rabbit | q8_none_context_huffman | 13,939 | 13,219 | 13,594 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.02609 | 0.0236 | 13450 | 555 | 7.441 |
| rabbit | q8_delta_x_zlib | 7,820 | 7,778 | 7,492 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 5.714e-04 | 0.0027 | 7356 | 0 | 5.006 |
| rabbit | q8_delta_x_huffman | 9,481 | 8,365 | 9,147 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.01391 | 0.0147 | 9008 | 301 | 5.006 |
| rabbit | q8_delta_x_arithmetic | 9,469 | 9,323 | 9,129 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.04466 | 0.0351 | 8987 | 328 | 5.006 |
| rabbit | q8_delta_x_context_huffman | 8,209 | 7,565 | 7,859 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.01606 | 0.0169 | 7712 | 426 | 5.006 |
| rabbit | q8_delta_linear_zlib | 8,510 | 8,455 | 8,172 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 5.496e-04 | 0.0028 | 8031 | 0 | 4.927 |
| rabbit | q8_delta_linear_huffman | 9,251 | 8,590 | 8,907 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.01416 | 0.0140 | 8763 | 186 | 4.927 |
| rabbit | q8_delta_linear_arithmetic | 9,232 | 9,131 | 8,882 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.04646 | 0.0358 | 8735 | 213 | 4.927 |
| rabbit | q8_delta_linear_context_huffman | 8,669 | 8,213 | 8,309 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.01699 | 0.0179 | 8157 | 345 | 4.927 |
| parametric_wave | q8_none_zlib | 5,448 | 5,383 | 5,117 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 6.362e-04 | 0.0023 | 4984 | 0 | 7.455 |
| parametric_wave | q8_none_huffman | 13,878 | 11,305 | 13,540 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.02197 | 0.0204 | 13404 | 470 | 7.455 |
| parametric_wave | q8_none_arithmetic | 13,866 | 13,651 | 13,522 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.05921 | 0.0479 | 13383 | 492 | 7.455 |
| parametric_wave | q8_none_context_huffman | 13,913 | 11,458 | 13,559 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.02636 | 0.0249 | 13415 | 511 | 7.455 |
| parametric_wave | q8_delta_x_zlib | 6,824 | 6,768 | 6,487 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 6.083e-04 | 0.0027 | 6351 | 0 | 5.141 |
| parametric_wave | q8_delta_x_huffman | 9,751 | 7,819 | 9,408 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.01500 | 0.0150 | 9269 | 315 | 5.141 |
| parametric_wave | q8_delta_x_arithmetic | 9,726 | 9,515 | 9,377 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.04546 | 0.0361 | 9235 | 342 | 5.141 |
| parametric_wave | q8_delta_x_context_huffman | 8,558 | 7,147 | 8,199 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.01813 | 0.0193 | 8052 | 477 | 5.141 |
| parametric_wave | q8_delta_linear_zlib | 4,195 | 4,118 | 3,848 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 8.025e-04 | 0.0031 | 3707 | 0 | 4.740 |
| parametric_wave | q8_delta_linear_huffman | 8,849 | 6,782 | 8,496 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.01373 | 0.0142 | 8352 | 78 | 4.740 |
| parametric_wave | q8_delta_linear_arithmetic | 8,812 | 8,747 | 8,453 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.04559 | 0.0368 | 8306 | 106 | 4.740 |
| parametric_wave | q8_delta_linear_context_huffman | 7,969 | 6,753 | 7,600 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.01835 | 0.0175 | 7448 | 211 | 4.740 |
| mixed_smooth_sharp | q8_none_zlib | 6,776 | 6,420 | 6,442 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.00108 | 0.0046 | 6309 | 0 | 7.370 |
| mixed_smooth_sharp | q8_none_huffman | 13,730 | 11,188 | 13,389 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.04289 | 0.0455 | 13253 | 458 | 7.370 |
| mixed_smooth_sharp | q8_none_arithmetic | 13,715 | 13,560 | 13,368 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.07349 | 0.1003 | 13229 | 485 | 7.370 |
| mixed_smooth_sharp | q8_none_context_huffman | 13,795 | 11,159 | 13,438 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.02743 | 0.0270 | 13294 | 507 | 7.370 |
| mixed_smooth_sharp | q8_delta_x_zlib | 3,848 | 3,768 | 3,508 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 5.882e-04 | 0.0027 | 3372 | 0 | 4.508 |
| mixed_smooth_sharp | q8_delta_x_huffman | 8,514 | 6,004 | 8,168 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.01419 | 0.0147 | 8029 | 192 | 4.508 |
| mixed_smooth_sharp | q8_delta_x_arithmetic | 8,508 | 8,264 | 8,156 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.04617 | 0.0487 | 8014 | 217 | 4.508 |
| mixed_smooth_sharp | q8_delta_x_context_huffman | 6,692 | 5,441 | 6,330 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.01544 | 0.0162 | 6183 | 324 | 4.508 |
| mixed_smooth_sharp | q8_delta_linear_zlib | 4,330 | 4,221 | 3,980 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 9.020e-04 | 0.0038 | 3839 | 0 | 4.898 |
| mixed_smooth_sharp | q8_delta_linear_huffman | 9,170 | 7,027 | 8,814 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.01556 | 0.0172 | 8670 | 140 | 4.898 |
| mixed_smooth_sharp | q8_delta_linear_arithmetic | 9,153 | 9,070 | 8,791 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.04856 | 0.0418 | 8644 | 171 | 4.898 |
| mixed_smooth_sharp | q8_delta_linear_context_huffman | 8,213 | 6,802 | 7,841 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.02567 | 0.0177 | 7689 | 267 | 4.898 |

| shape | predictor | H0 bits/sym | MM bits/sym | CS bits/sym | H(X|C) bits/sym | predictability | order1 H bits | MI bits | residual zero frac |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | none | 6.9493 | 6.9568 | 6.9493 | 6.9293 | 0.0029 | 47694.8990 | 276.1 | 5.787e-04 |
| sphere | delta_x | 4.9931 | 4.9977 | 4.9931 | 3.8976 | 0.2194 | 47694.8990 | 15145.0 | 0.042 |
| sphere | delta_linear | 4.6960 | 4.6975 | 4.6961 | 4.0629 | 0.1348 | 47694.8990 | 8751.7 | 0.043 |
| torus | none | 7.4861 | 7.4976 | 7.4861 | 7.3932 | 0.0124 | 35932.4510 | 1284.3 | 0.001 |
| torus | delta_x | 5.1504 | 5.1575 | 5.1504 | 3.8621 | 0.2501 | 35932.4510 | 17809.3 | 0.096 |
| torus | delta_linear | 4.7318 | 4.7337 | 4.7319 | 3.9936 | 0.1560 | 35932.4510 | 10204.7 | 0.047 |
| mechanical_assembly | none | 7.4023 | 7.4145 | 7.4023 | 7.2831 | 0.0161 | 30699.3147 | 1648.5 | 2.894e-04 |
| mechanical_assembly | delta_x | 4.1490 | 4.1575 | 4.1490 | 3.0398 | 0.2673 | 30699.3147 | 15333.4 | 0.413 |
| mechanical_assembly | delta_linear | 4.9020 | 4.9049 | 4.9021 | 4.1858 | 0.1461 | 30699.3147 | 9901.4 | 0.049 |
| aircraft_assembly | none | 7.6200 | 7.6327 | 7.6204 | 7.5304 | 0.0118 | 51238.9116 | 1238.7 | 0.004 |
| aircraft_assembly | delta_x | 4.8288 | 4.8393 | 4.8325 | 3.6537 | 0.2434 | 51238.9116 | 16244.9 | 0.189 |
| aircraft_assembly | delta_linear | 4.8056 | 4.8098 | 4.8059 | 4.3795 | 0.0887 | 51238.9116 | 5890.7 | 0.027 |
| repeated_architecture | none | 6.6661 | 6.6755 | 6.6661 | 6.2869 | 0.0569 | 17007.1968 | 5241.4 | 0.003 |
| repeated_architecture | delta_x | 4.7219 | 4.7291 | 4.7219 | 3.8374 | 0.1873 | 17007.1968 | 12227.2 | 0.402 |
| repeated_architecture | delta_linear | 4.6237 | 4.6299 | 4.6239 | 3.8563 | 0.1660 | 17007.1968 | 10607.6 | 0.300 |
| terrain | none | 7.7148 | 7.7281 | 7.7150 | 7.2563 | 0.0594 | 30730.7017 | 6338.2 | 0.003 |
| terrain | delta_x | 3.1035 | 3.1144 | 3.1099 | 2.2031 | 0.2901 | 30730.7017 | 12446.2 | 0.538 |
| terrain | delta_linear | 2.9353 | 2.9388 | 2.9375 | 2.6753 | 0.0886 | 30730.7017 | 3593.3 | 0.522 |
| sharp_box | none | 6.8681 | 6.8777 | 6.8681 | 6.7457 | 0.0178 | 24750.6640 | 1692.6 | 5.787e-04 |
| sharp_box | delta_x | 3.7564 | 3.7614 | 3.7564 | 2.2988 | 0.3880 | 24750.6640 | 20149.3 | 0.502 |
| sharp_box | delta_linear | 4.2856 | 4.2877 | 4.2858 | 3.1859 | 0.2566 | 24750.6640 | 15203.2 | 0.289 |
| repeated_structures | none | 7.5564 | 7.5691 | 7.5573 | 7.5329 | 0.0031 | 58804.1773 | 325.7 | 7.234e-05 |
| repeated_structures | delta_x | 4.6703 | 4.6796 | 4.6715 | 3.4941 | 0.2518 | 58804.1773 | 16259.5 | 0.082 |
| repeated_structures | delta_linear | 4.8296 | 4.8314 | 4.8297 | 4.4287 | 0.0830 | 58804.1773 | 5542.3 | 0.021 |
| thin_concavity | none | 6.2438 | 6.2517 | 6.2438 | 6.0339 | 0.0336 | 19093.6284 | 2900.8 | 0.001 |
| thin_concavity | delta_x | 1.7361 | 1.7413 | 1.7361 | 0.9795 | 0.4358 | 19093.6284 | 10458.8 | 0.801 |
| thin_concavity | delta_linear | 3.6486 | 3.6508 | 3.6487 | 3.2159 | 0.1186 | 19093.6284 | 5982.0 | 0.068 |
| hollow_shell | none | 6.8976 | 6.9050 | 6.8976 | 6.6225 | 0.0399 | 48423.9191 | 3801.9 | 0.007 |
| hollow_shell | delta_x | 5.5461 | 5.5517 | 5.5461 | 4.4272 | 0.2017 | 48423.9191 | 15467.6 | 0.042 |
| hollow_shell | delta_linear | 5.2683 | 5.2705 | 5.2684 | 4.5863 | 0.1294 | 48423.9191 | 9427.2 | 0.043 |
| curved_ripple | none | 7.3717 | 7.3838 | 7.3717 | 7.3640 | 0.0010 | 55397.8916 | 106.5 | 1.447e-04 |
| curved_ripple | delta_x | 5.1720 | 5.1801 | 5.1742 | 4.3939 | 0.1505 | 55397.8916 | 10757.1 | 0.059 |
| curved_ripple | delta_linear | 4.7770 | 4.7794 | 4.7771 | 4.3872 | 0.0816 | 55397.8916 | 5387.4 | 0.030 |
| rabbit | none | 7.4413 | 7.4539 | 7.4424 | 7.4222 | 0.0026 | 59922.2149 | 264.1 | 1.447e-04 |
| rabbit | delta_x | 5.0059 | 5.0136 | 5.0083 | 4.1453 | 0.1719 | 59922.2149 | 11896.6 | 0.048 |
| rabbit | delta_linear | 4.9270 | 4.9318 | 4.9276 | 4.4689 | 0.0930 | 59922.2149 | 6333.6 | 0.029 |
| parametric_wave | none | 7.4553 | 7.4675 | 7.4553 | 7.4232 | 0.0043 | 50334.5587 | 443.9 | 8.681e-04 |
| parametric_wave | delta_x | 5.1413 | 5.1494 | 5.1427 | 4.3286 | 0.1581 | 50334.5587 | 11234.2 | 0.023 |
| parametric_wave | delta_linear | 4.7401 | 4.7420 | 4.7403 | 4.1446 | 0.1256 | 50334.5587 | 8232.5 | 0.027 |
| mixed_smooth_sharp | none | 7.3701 | 7.3819 | 7.3701 | 7.3515 | 0.0025 | 51183.8958 | 256.5 | 2.894e-04 |
| mixed_smooth_sharp | delta_x | 4.5075 | 4.5124 | 4.5075 | 3.2605 | 0.2767 | 51183.8958 | 17238.5 | 0.255 |
| mixed_smooth_sharp | delta_linear | 4.8985 | 4.9020 | 4.8987 | 4.2336 | 0.1357 | 51183.8958 | 9191.8 | 0.115 |

| method | mean zlib B | mean RMS | decode s | mean sign err | topo exact frac |
| --- | --- | --- | --- | --- | --- |
| q8_delta_linear_arithmetic | 8,473 | 0.0086 | 0.04342 | 0.0000 | 0.93 |
| q8_delta_linear_context_huffman | 6,006 | 0.0086 | 0.01664 | 0.0000 | 0.93 |
| q8_delta_linear_huffman | 5,848 | 0.0086 | 0.01311 | 0.0000 | 0.93 |
| q8_delta_linear_zlib | 3,755 | 0.0086 | 5.630e-04 | 0.0000 | 0.93 |
| q8_delta_x_arithmetic | 8,180 | 0.0086 | 0.04162 | 0.0000 | 0.93 |
| q8_delta_x_context_huffman | 5,735 | 0.0086 | 0.01469 | 0.0000 | 0.93 |
| q8_delta_x_huffman | 6,105 | 0.0086 | 0.01295 | 0.0000 | 0.93 |
| q8_delta_x_zlib | 4,598 | 0.0086 | 5.712e-04 | 0.0000 | 0.93 |
| q8_none_arithmetic | 13,253 | 0.0086 | 0.05981 | 0.0000 | 0.93 |
| q8_none_context_huffman | 8,853 | 0.0086 | 0.02533 | 0.0000 | 0.93 |
| q8_none_huffman | 8,592 | 0.0086 | 0.02244 | 0.0000 | 0.93 |
| q8_none_zlib | 5,449 | 0.0086 | 6.280e-04 | 0.0000 | 0.93 |

## 7. E5 — Adaptive quantization

24^3 grid fields quantized with uniform per-block bit packing (4/6/8 bits), block-affine quantized coefficients + zlib, curvature/surface-density feature allocation, greedy sensitivity allocation and error-budget allocation at matched mean bit depths; complete ITG1 bytes include bit-packed data and compressed bit-depth/min/max metadata; full geometric metrics measured on test splits.

| shape | method | raw B | zlib B | payload B | RMS | max | normal° | sign err | IoU | thin recall | topo exact | decode s | encode s | mean bits | packed B | meta B | hist |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | adaptive_bitpack_uniform_b4 | 7,277 | 2,773 | 6,957 | 0.0100 | 0.0158 | 23.57 | 0.0000 | 0.852 | 0.667 | True | 0.01394 | 0.0545 | 4.0 | 6912 | 29 | {'4': 216} |
| sphere | adaptive_bitpack_uniform_b6 | 10,734 | 4,528 | 10,413 | 0.0030 | 0.0070 | 7.50 | 0.0000 | 0.958 | 0.917 | True | 0.02012 | 0.0718 | 6.0 | 10368 | 29 | {'6': 216} |
| sphere | adaptive_bitpack_uniform_b8 | 14,190 | 5,104 | 13,869 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.01833 | 0.0695 | 8.0 | 13824 | 29 | {'8': 216} |
| sphere | adaptive_block_affine_zlib_b6 | 3,195 | 2,973 | 2,873 | 0.0011 | 0.0019 | 2.34 | 0.0000 | 1.000 | 1.000 | True | 0.00161 | 0.0066 | 6.0 |  | 2873 |  |
| sphere | adaptive_block_affine_zlib_b8 | 3,554 | 3,362 | 3,232 | 0.0012 | 0.0016 | 2.01 | 0.0000 | 1.000 | 1.000 | True | 0.00166 | 0.0071 | 8.0 |  | 3232 |  |
| sphere | adaptive_feature_bits_mean4 | 7,344 | 3,218 | 7,024 | 0.0030 | 0.0070 | 6.98 | 0.0000 | 0.968 | 0.938 | True | 0.01037 | 0.0379 | 4.0 | 6912 | 96 | {'2': 88, '4': 48, '6': 72, '8': 8} |
| sphere | adaptive_sensitivity_bits_mean4 | 7,303 | 3,050 | 6,983 | 0.0096 | 0.0158 | 21.13 | 0.0000 | 0.880 | 0.740 | True | 0.01560 | 0.0534 | 4.0 | 6912 | 55 | {'2': 8, '4': 200, '6': 8} |
| sphere | adaptive_feature_bits_mean5 | 9,092 | 4,267 | 8,771 | 0.0011 | 0.0019 | 2.29 | 0.0000 | 1.000 | 1.000 | True | 0.01617 | 0.0633 | 5.0 | 8640 | 115 | {'2': 88, '4': 45, '6': 3, '8': 47, '10': 33} |
| sphere | adaptive_sensitivity_bits_mean5 | 9,049 | 4,163 | 8,729 | 0.0030 | 0.0070 | 7.50 | 0.0000 | 0.958 | 0.917 | True | 0.02162 | 0.0741 | 5.0 | 8640 | 73 | {'4': 108, '6': 108} |
| sphere | adaptive_feature_bits_mean6 | 10,796 | 4,208 | 10,474 | 0.0012 | 0.0017 | 2.10 | 0.0000 | 1.000 | 1.000 | True | 0.02469 | 0.0895 | 6.0 | 10368 | 90 | {'2': 72, '4': 16, '6': 48, '10': 80} |
| sphere | adaptive_sensitivity_bits_mean6 | 10,760 | 4,874 | 10,439 | 0.0030 | 0.0070 | 7.23 | 0.0000 | 0.970 | 0.941 | True | 0.01415 | 0.0500 | 6.0 | 10368 | 55 | {'4': 8, '6': 200, '8': 8} |
| sphere | adaptive_error_budget_target_mean | 10,721 | 4,783 | 10,386 | 0.0030 | 0.0070 | 7.20 | 0.0000 | 0.965 | 0.931 | True | 0.01302 | 0.0471 | 5.972222222222222 | 10320 | 50 | {'4': 8, '6': 203, '8': 5} |
| torus | adaptive_bitpack_uniform_b4 | 7,276 | 2,496 | 6,957 | 0.0086 | 0.0258 | 20.86 | 0.0000 | 0.840 | 0.875 | True | 0.01489 | 0.0541 | 4.0 | 6912 | 29 | {'4': 216} |
| torus | adaptive_bitpack_uniform_b6 | 10,733 | 4,063 | 10,413 | 0.0031 | 0.0068 | 6.28 | 0.0000 | 0.870 | 0.906 | True | 0.01763 | 0.0656 | 6.0 | 10368 | 29 | {'6': 216} |
| torus | adaptive_bitpack_uniform_b8 | 14,189 | 5,000 | 13,869 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.02163 | 0.0764 | 8.0 | 13824 | 29 | {'8': 216} |
| torus | adaptive_block_affine_zlib_b6 | 3,186 | 3,010 | 2,865 | 0.0021 | 0.0046 | 4.27 | 0.0000 | 1.000 | 1.000 | True | 0.00206 | 0.0080 | 6.0 |  | 2865 |  |
| torus | adaptive_block_affine_zlib_b8 | 3,757 | 3,598 | 3,436 | 0.0021 | 0.0034 | 4.10 | 0.0000 | 1.000 | 1.000 | True | 0.00209 | 0.0085 | 8.0 |  | 3436 |  |
| torus | adaptive_feature_bits_mean4 | 7,325 | 2,988 | 7,005 | 0.0020 | 0.0035 | 4.14 | 0.0000 | 1.000 | 1.000 | True | 0.01340 | 0.0485 | 4.0 | 6912 | 77 | {'2': 149, '4': 3, '6': 16, '8': 11, '10': 37} |
| torus | adaptive_sensitivity_bits_mean4 | 7,318 | 2,847 | 6,999 | 0.0047 | 0.0218 | 8.38 | 0.0000 | 0.860 | 0.898 | True | 0.01323 | 0.0483 | 4.0 | 6912 | 71 | {'2': 48, '4': 120, '6': 48} |
| torus | adaptive_feature_bits_mean5 | 9,039 | 3,217 | 8,719 | 0.0021 | 0.0035 | 4.12 | 0.0000 | 1.000 | 1.000 | True | 0.01547 | 0.0559 | 5.0 | 8640 | 63 | {'2': 104, '4': 28, '6': 20, '10': 64} |
| torus | adaptive_sensitivity_bits_mean5 | 9,030 | 3,470 | 8,711 | 0.0031 | 0.0068 | 6.28 | 0.0000 | 0.870 | 0.906 | True | 0.01540 | 0.0558 | 5.0 | 8640 | 55 | {'4': 108, '6': 108} |
| torus | adaptive_feature_bits_mean6 | 10,776 | 3,845 | 10,455 | 0.0021 | 0.0035 | 4.12 | 0.0000 | 1.000 | 1.000 | True | 0.01759 | 0.0629 | 6.0 | 10368 | 71 | {'2': 80, '4': 24, '6': 16, '8': 8, '10': 88} |
| torus | adaptive_sensitivity_bits_mean6 | 10,758 | 4,101 | 10,438 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.01367 | 0.0484 | 6.0 | 10368 | 54 | {'4': 64, '6': 88, '8': 64} |
| torus | adaptive_error_budget_target_mean | 10,009 | 3,947 | 9,676 | 0.0029 | 0.0068 | 5.93 | 0.0000 | 0.913 | 0.938 | True | 0.01213 | 0.0432 | 5.555555555555555 | 9600 | 60 | {'4': 72, '6': 120, '8': 24} |
| mechanical_assembly | adaptive_bitpack_uniform_b4 | 7,290 | 1,918 | 6,957 | 0.0148 | 0.0466 | 17.58 | 0.0000 | 0.909 | 0.957 | True | 0.01758 | 0.0594 | 4.0 | 6912 | 29 | {'4': 216} |
| mechanical_assembly | adaptive_bitpack_uniform_b6 | 10,747 | 3,210 | 10,413 | 0.0118 | 0.0362 | 9.96 | 0.0000 | 0.970 | 0.986 | True | 0.01324 | 0.0557 | 6.0 | 10368 | 29 | {'6': 216} |
| mechanical_assembly | adaptive_bitpack_uniform_b8 | 14,203 | 4,198 | 13,869 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.01754 | 0.0645 | 8.0 | 13824 | 29 | {'8': 216} |
| mechanical_assembly | adaptive_block_affine_zlib_b6 | 3,747 | 3,586 | 3,412 | 0.0107 | 0.0356 | 9.38 | 0.0000 | 0.970 | 0.986 | True | 0.00150 | 0.0065 | 6.0 |  | 3412 |  |
| mechanical_assembly | adaptive_block_affine_zlib_b8 | 4,451 | 4,294 | 4,116 | 0.0107 | 0.0371 | 9.35 | 0.0000 | 0.970 | 0.986 | True | 0.00160 | 0.0068 | 8.0 |  | 4116 |  |
| mechanical_assembly | adaptive_feature_bits_mean4 | 7,314 | 2,087 | 6,980 | 0.0106 | 0.0361 | 9.35 | 0.0000 | 0.970 | 0.986 | True | 0.01056 | 0.0403 | 4.0 | 6912 | 52 | {'2': 136, '4': 32, '8': 8, '10': 40} |
| mechanical_assembly | adaptive_sensitivity_bits_mean4 | 7,334 | 2,221 | 7,001 | 0.0128 | 0.0362 | 12.12 | 0.0000 | 0.917 | 0.960 | False | 0.01112 | 0.0404 | 4.0 | 6912 | 73 | {'2': 28, '4': 160, '6': 28} |
| mechanical_assembly | adaptive_feature_bits_mean5 | 9,047 | 2,578 | 8,713 | 0.0106 | 0.0361 | 9.36 | 0.0000 | 0.970 | 0.986 | True | 0.01381 | 0.0475 | 5.0 | 8640 | 57 | {'2': 84, '4': 44, '6': 32, '8': 8, '10': 48} |
| mechanical_assembly | adaptive_sensitivity_bits_mean5 | 9,037 | 2,701 | 8,704 | 0.0118 | 0.0362 | 9.96 | 0.0000 | 0.970 | 0.986 | True | 0.01417 | 0.0527 | 5.0 | 8640 | 48 | {'4': 108, '6': 108} |
| mechanical_assembly | adaptive_feature_bits_mean6 | 10,777 | 3,107 | 10,442 | 0.0106 | 0.0361 | 9.36 | 0.0000 | 0.970 | 0.986 | True | 0.01402 | 0.0661 | 6.0 | 10368 | 58 | {'2': 72, '4': 24, '6': 32, '8': 8, '10': 80} |
| mechanical_assembly | adaptive_sensitivity_bits_mean6 | 10,784 | 3,428 | 10,450 | 0.0107 | 0.0344 | 9.54 | 0.0000 | 0.970 | 0.986 | True | 0.01545 | 0.0576 | 6.0 | 10368 | 66 | {'4': 40, '6': 136, '8': 40} |
| mechanical_assembly | adaptive_error_budget_target_mean | 10,356 | 3,324 | 10,007 | 0.0109 | 0.0344 | 9.67 | 0.0000 | 0.970 | 0.986 | True | 0.01226 | 0.0471 | 5.7407407407407405 | 9920 | 71 | {'4': 62, '6': 120, '8': 34} |
| aircraft_assembly | adaptive_bitpack_uniform_b4 | 7,288 | 3,085 | 6,957 | 0.0249 | 0.0612 | 34.68 | 0.0000 | 0.931 | 0.983 | True | 0.01307 | 0.0610 | 4.0 | 6912 | 29 | {'4': 216} |
| aircraft_assembly | adaptive_bitpack_uniform_b6 | 10,745 | 6,263 | 10,413 | 0.0269 | 0.1125 | 24.66 | 0.0000 | 0.800 | 0.950 | True | 0.01725 | 0.0744 | 6.0 | 10368 | 29 | {'6': 216} |
| aircraft_assembly | adaptive_bitpack_uniform_b8 | 14,201 | 9,202 | 13,869 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.02113 | 0.0877 | 8.0 | 13824 | 29 | {'8': 216} |
| aircraft_assembly | adaptive_block_affine_zlib_b6 | 9,171 | 9,032 | 8,838 | 0.0245 | 0.0862 | 25.63 | 0.0000 | 0.931 | 0.983 | True | 0.00202 | 0.0086 | 6.0 |  | 8838 |  |
| aircraft_assembly | adaptive_block_affine_zlib_b8 | 12,087 | 11,940 | 11,753 | 0.0255 | 0.0900 | 25.19 | 0.0000 | 0.862 | 0.966 | True | 0.00220 | 0.0091 | 8.0 |  | 11753 |  |
| aircraft_assembly | adaptive_feature_bits_mean4 | 7,341 | 3,914 | 7,009 | 0.0257 | 0.0943 | 25.21 | 0.0000 | 0.897 | 0.975 | True | 0.01319 | 0.0609 | 4.0 | 6912 | 81 | {'2': 148, '4': 10, '6': 9, '8': 8, '10': 41} |
| aircraft_assembly | adaptive_sensitivity_bits_mean4 | 7,349 | 3,692 | 7,018 | 0.0290 | 0.0927 | 29.89 | 0.0000 | 0.879 | 0.971 | True | 0.01320 | 0.0609 | 4.0 | 6912 | 90 | {'2': 44, '4': 128, '6': 44} |
| aircraft_assembly | adaptive_feature_bits_mean5 | 9,078 | 5,123 | 8,746 | 0.0253 | 0.0874 | 25.14 | 0.0000 | 0.897 | 0.975 | True | 0.01468 | 0.0673 | 5.0 | 8640 | 90 | {'2': 108, '4': 28, '6': 6, '8': 12, '10': 62} |
| aircraft_assembly | adaptive_sensitivity_bits_mean5 | 9,062 | 4,985 | 8,731 | 0.0270 | 0.1125 | 24.84 | 0.0000 | 0.800 | 0.950 | True | 0.01154 | 0.0546 | 5.0 | 8640 | 75 | {'4': 112, '6': 100, '8': 4} |
| aircraft_assembly | adaptive_feature_bits_mean6 | 10,814 | 6,354 | 10,481 | 0.0253 | 0.0874 | 25.14 | 0.0000 | 0.897 | 0.975 | True | 0.01276 | 0.0595 | 6.0 | 10368 | 97 | {'2': 69, '4': 39, '6': 11, '8': 17, '10': 80} |
| aircraft_assembly | adaptive_sensitivity_bits_mean6 | 10,792 | 6,315 | 10,460 | 0.0247 | 0.0874 | 25.46 | 0.0000 | 0.897 | 0.975 | True | 0.02366 | 0.0940 | 6.0 | 10368 | 76 | {'4': 58, '6': 100, '8': 58} |
| aircraft_assembly | adaptive_error_budget_target_mean | 10,054 | 5,815 | 9,709 | 0.0245 | 0.0959 | 25.92 | 0.0000 | 0.800 | 0.950 | True | 0.02137 | 0.0934 | 5.564814814814815 | 9616 | 77 | {'4': 79, '6': 105, '8': 32} |
| repeated_architecture | adaptive_bitpack_uniform_b4 | 7,292 | 1,935 | 6,957 | 0.0095 | 0.0397 | 11.76 | 0.0000 | 0.875 | 0.939 | True | 0.01294 | 0.0654 | 4.0 | 6912 | 29 | {'4': 216} |
| repeated_architecture | adaptive_bitpack_uniform_b6 | 10,749 | 2,790 | 10,413 | 0.0091 | 0.0271 | 12.48 | 0.0000 | 0.679 | 0.842 | True | 0.01720 | 0.0803 | 6.0 | 10368 | 29 | {'6': 216} |
| repeated_architecture | adaptive_bitpack_uniform_b8 | 14,205 | 3,229 | 13,869 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.02120 | 0.0943 | 8.0 | 13824 | 29 | {'8': 216} |
| repeated_architecture | adaptive_block_affine_zlib_b6 | 2,580 | 2,465 | 2,243 | 0.0086 | 0.0255 | 12.34 | 0.0000 | 0.679 | 0.842 | True | 0.00198 | 0.0080 | 6.0 |  | 2243 |  |
| repeated_architecture | adaptive_block_affine_zlib_b8 | 2,845 | 2,698 | 2,508 | 0.0086 | 0.0262 | 12.06 | 0.0000 | 0.679 | 0.842 | True | 0.00209 | 0.0087 | 8.0 |  | 2508 |  |
| repeated_architecture | adaptive_feature_bits_mean4 | 7,354 | 2,250 | 7,019 | 0.0095 | 0.0271 | 12.61 | 0.0000 | 0.721 | 0.863 | False | 0.01148 | 0.0563 | 4.0 | 6912 | 91 | {'2': 60, '4': 97, '6': 58, '8': 1} |
| repeated_architecture | adaptive_sensitivity_bits_mean4 | 7,292 | 1,935 | 6,957 | 0.0095 | 0.0397 | 11.76 | 0.0000 | 0.875 | 0.939 | True | 0.01050 | 0.0563 | 4.0 | 6912 | 29 | {'4': 216} |
| repeated_architecture | adaptive_feature_bits_mean5 | 9,076 | 2,627 | 8,741 | 0.0092 | 0.0271 | 12.80 | 0.0000 | 0.679 | 0.842 | True | 0.01756 | 0.0888 | 5.0 | 8640 | 85 | {'2': 42, '4': 42, '6': 114, '8': 18} |
| repeated_architecture | adaptive_sensitivity_bits_mean5 | 9,057 | 2,538 | 8,722 | 0.0097 | 0.0397 | 12.84 | 0.0000 | 0.783 | 0.894 | False | 0.01684 | 0.0808 | 5.0 | 8640 | 66 | {'4': 108, '6': 108} |
| repeated_architecture | adaptive_feature_bits_mean6 | 10,804 | 2,936 | 10,467 | 0.0086 | 0.0257 | 12.13 | 0.0000 | 0.679 | 0.842 | True | 0.01810 | 0.0856 | 6.0 | 10368 | 83 | {'2': 16, '4': 60, '6': 54, '8': 80, '10': 6} |
| repeated_architecture | adaptive_sensitivity_bits_mean6 | 10,749 | 2,790 | 10,413 | 0.0091 | 0.0271 | 12.48 | 0.0000 | 0.679 | 0.842 | True | 0.01330 | 0.0865 | 6.0 | 10368 | 29 | {'6': 216} |
| repeated_architecture | adaptive_error_budget_target_mean | 10,749 | 2,790 | 10,413 | 0.0091 | 0.0271 | 12.48 | 0.0000 | 0.679 | 0.842 | True | 0.01406 | 0.0664 | 6.0 | 10368 | 29 | {'6': 216} |
| terrain | adaptive_bitpack_uniform_b4 | 7,278 | 1,729 | 6,957 | 0.0757 | 0.1104 | 20.18 | 0.0403 | 0.712 | 0.823 | True | 0.01122 | 0.0804 | 4.0 | 6912 | 29 | {'4': 216} |
| terrain | adaptive_bitpack_uniform_b6 | 10,735 | 4,064 | 10,413 | 0.0087 | 0.0354 | 9.52 | 0.0000 | 0.903 | 0.940 | False | 0.01274 | 0.0885 | 6.0 | 10368 | 29 | {'6': 216} |
| terrain | adaptive_bitpack_uniform_b8 | 14,191 | 7,079 | 13,869 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.01540 | 0.0942 | 8.0 | 13824 | 29 | {'8': 216} |
| terrain | adaptive_block_affine_zlib_b6 | 8,771 | 8,698 | 8,448 | 0.0106 | 0.0591 | 7.95 | 0.0000 | 0.966 | 0.980 | False | 0.00143 | 0.0071 | 6.0 |  | 8448 |  |
| terrain | adaptive_block_affine_zlib_b8 | 11,298 | 11,220 | 10,974 | 0.0114 | 0.0684 | 7.95 | 0.0000 | 0.972 | 0.984 | False | 0.00265 | 0.0113 | 8.0 |  | 10974 |  |
| terrain | adaptive_feature_bits_mean4 | 7,332 | 2,441 | 7,010 | 0.0090 | 0.0420 | 8.50 | 0.0000 | 0.940 | 0.964 | False | 0.01760 | 0.1144 | 4.0 | 6912 | 82 | {'2': 139, '4': 4, '6': 17, '8': 46, '10': 10} |
| terrain | adaptive_sensitivity_bits_mean4 | 7,323 | 2,138 | 7,002 | 0.0105 | 0.0354 | 11.44 | 0.0081 | 0.820 | 0.881 | False | 0.01055 | 0.0875 | 4.0 | 6912 | 74 | {'2': 70, '4': 76, '6': 70} |
| terrain | adaptive_feature_bits_mean5 | 9,038 | 3,128 | 8,716 | 0.0121 | 0.0748 | 7.84 | 0.0000 | 0.953 | 0.972 | False | 0.01880 | 0.1068 | 5.0 | 8640 | 60 | {'2': 117, '4': 22, '6': 2, '8': 2, '10': 73} |
| terrain | adaptive_sensitivity_bits_mean5 | 9,027 | 2,810 | 8,706 | 0.0084 | 0.0276 | 9.47 | 0.0000 | 0.915 | 0.948 | False | 0.01883 | 0.1149 | 5.0 | 8640 | 50 | {'4': 111, '6': 102, '8': 3} |
| terrain | adaptive_feature_bits_mean6 | 10,776 | 4,287 | 10,453 | 0.0121 | 0.0748 | 7.84 | 0.0000 | 0.953 | 0.972 | False | 0.01420 | 0.0937 | 6.0 | 10368 | 69 | {'2': 96, '4': 12, '6': 2, '8': 8, '10': 98} |
| terrain | adaptive_sensitivity_bits_mean6 | 10,768 | 3,975 | 10,446 | 0.0094 | 0.0459 | 8.11 | 0.0000 | 0.946 | 0.968 | False | 0.01541 | 0.0911 | 6.0 | 10368 | 62 | {'4': 76, '6': 64, '8': 76} |
| terrain | adaptive_error_budget_target_mean | 9,528 | 3,399 | 9,193 | 0.0083 | 0.0276 | 9.76 | 0.0000 | 0.966 | 0.980 | False | 0.01218 | 0.0814 | 5.268518518518518 | 9104 | 73 | {'4': 104, '6': 87, '8': 25} |
| sharp_box | adaptive_bitpack_uniform_b4 | 7,280 | 1,501 | 6,957 | 0.0188 | 0.1035 | 12.71 | 0.0000 | 1.000 | 1.000 | True | 0.01472 | 0.0638 | 4.0 | 6912 | 29 | {'4': 216} |
| sharp_box | adaptive_bitpack_uniform_b6 | 10,737 | 2,404 | 10,413 | 0.0100 | 0.0307 | 11.18 | 0.0000 | 1.000 | 1.000 | True | 0.01744 | 0.0661 | 6.0 | 10368 | 29 | {'6': 216} |
| sharp_box | adaptive_bitpack_uniform_b8 | 14,193 | 2,761 | 13,869 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.02119 | 0.0774 | 8.0 | 13824 | 29 | {'8': 216} |
| sharp_box | adaptive_block_affine_zlib_b6 | 2,711 | 2,580 | 2,386 | 0.0088 | 0.0283 | 11.32 | 0.0000 | 0.952 | 0.967 | True | 0.00194 | 0.0079 | 6.0 |  | 2386 |  |
| sharp_box | adaptive_block_affine_zlib_b8 | 3,113 | 2,959 | 2,788 | 0.0088 | 0.0281 | 11.26 | 0.0000 | 0.952 | 0.967 | True | 0.00205 | 0.0085 | 8.0 |  | 2788 |  |
| sharp_box | adaptive_feature_bits_mean4 | 7,301 | 1,547 | 6,977 | 0.0090 | 0.0289 | 11.31 | 0.0000 | 0.952 | 0.967 | True | 0.01308 | 0.0493 | 4.0 | 6912 | 49 | {'2': 152, '6': 8, '8': 24, '10': 32} |
| sharp_box | adaptive_sensitivity_bits_mean4 | 7,307 | 1,683 | 6,984 | 0.0182 | 0.1035 | 13.55 | 0.0000 | 1.000 | 1.000 | True | 0.01312 | 0.0496 | 4.0 | 6912 | 56 | {'2': 8, '4': 200, '6': 8} |
| sharp_box | adaptive_feature_bits_mean5 | 9,035 | 1,973 | 8,711 | 0.0090 | 0.0288 | 11.19 | 0.0000 | 0.952 | 0.967 | True | 0.01521 | 0.0568 | 5.0 | 8640 | 55 | {'2': 116, '4': 4, '6': 32, '10': 64} |
| sharp_box | adaptive_sensitivity_bits_mean5 | 9,027 | 2,081 | 8,704 | 0.0100 | 0.0307 | 11.18 | 0.0000 | 1.000 | 1.000 | True | 0.01514 | 0.0567 | 5.0 | 8640 | 48 | {'4': 108, '6': 108} |
| sharp_box | adaptive_feature_bits_mean6 | 10,782 | 2,323 | 10,457 | 0.0090 | 0.0288 | 11.19 | 0.0000 | 0.952 | 0.967 | True | 0.01736 | 0.0638 | 6.0 | 10368 | 73 | {'2': 49, '4': 71, '8': 23, '10': 73} |
| sharp_box | adaptive_sensitivity_bits_mean6 | 10,783 | 2,666 | 10,459 | 0.0098 | 0.0300 | 11.77 | 0.0000 | 0.988 | 0.992 | True | 0.01247 | 0.0566 | 6.0 | 10368 | 75 | {'4': 24, '6': 168, '8': 24} |
| sharp_box | adaptive_error_budget_target_mean | 10,701 | 2,704 | 10,363 | 0.0098 | 0.0300 | 11.81 | 0.0000 | 0.988 | 0.992 | True | 0.01222 | 0.0568 | 5.944444444444445 | 10272 | 75 | {'4': 28, '6': 166, '8': 22} |
| repeated_structures | adaptive_bitpack_uniform_b4 | 7,291 | 3,018 | 6,958 | 0.0110 | 0.0203 | 22.23 | 0.0000 | 0.733 | 0.872 | False | 0.01321 | 0.0498 | 4.0 | 6912 | 30 | {'4': 216} |
| repeated_structures | adaptive_bitpack_uniform_b6 | 10,748 | 6,483 | 10,414 | 0.0059 | 0.0105 | 11.46 | 0.0000 | 0.939 | 0.979 | True | 0.01742 | 0.0641 | 6.0 | 10368 | 30 | {'6': 216} |
| repeated_structures | adaptive_bitpack_uniform_b8 | 14,204 | 11,328 | 13,870 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.02123 | 0.0774 | 8.0 | 13824 | 30 | {'8': 216} |
| repeated_structures | adaptive_block_affine_zlib_b6 | 12,919 | 12,852 | 12,583 | 0.0055 | 0.0099 | 10.58 | 0.0000 | 0.939 | 0.979 | True | 0.00201 | 0.0088 | 6.0 |  | 12583 |  |
| repeated_structures | adaptive_block_affine_zlib_b8 | 18,803 | 18,752 | 18,467 | 0.0055 | 0.0091 | 10.35 | 0.0000 | 0.939 | 0.979 | True | 0.00223 | 0.0094 | 8.0 |  | 18467 |  |
| repeated_structures | adaptive_feature_bits_mean4 | 7,343 | 5,037 | 7,009 | 0.0055 | 0.0091 | 10.42 | 0.0000 | 0.939 | 0.979 | True | 0.01317 | 0.0498 | 4.0 | 6912 | 81 | {'2': 135, '4': 28, '6': 11, '8': 2, '10': 40} |
| repeated_structures | adaptive_sensitivity_bits_mean4 | 7,316 | 3,568 | 6,983 | 0.0059 | 0.0105 | 11.46 | 0.0000 | 0.939 | 0.979 | True | 0.01320 | 0.0496 | 4.0 | 6912 | 55 | {'2': 24, '4': 168, '6': 24} |
| repeated_structures | adaptive_feature_bits_mean5 | 9,081 | 6,667 | 8,747 | 0.0055 | 0.0091 | 10.42 | 0.0000 | 0.939 | 0.979 | True | 0.01518 | 0.0568 | 5.0 | 8640 | 91 | {'2': 100, '4': 28, '6': 23, '8': 10, '10': 55} |
| repeated_structures | adaptive_sensitivity_bits_mean5 | 9,048 | 5,185 | 8,715 | 0.0054 | 0.0092 | 10.73 | 0.0000 | 0.970 | 0.989 | True | 0.01188 | 0.0535 | 5.0 | 8640 | 59 | {'4': 122, '6': 80, '8': 14} |
| repeated_structures | adaptive_feature_bits_mean6 | 10,814 | 8,309 | 10,479 | 0.0055 | 0.0091 | 10.42 | 0.0000 | 0.939 | 0.979 | True | 0.01363 | 0.0493 | 6.0 | 10368 | 95 | {'2': 38, '4': 84, '6': 6, '8': 16, '10': 72} |
| repeated_structures | adaptive_sensitivity_bits_mean6 | 10,790 | 7,032 | 10,456 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.02241 | 0.0727 | 6.0 | 10368 | 72 | {'4': 33, '6': 150, '8': 33} |
| repeated_structures | adaptive_error_budget_target_mean | 10,006 | 6,311 | 9,659 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.01852 | 0.0670 | 5.537037037037037 | 9568 | 75 | {'4': 74, '6': 118, '8': 24} |
| thin_concavity | adaptive_bitpack_uniform_b4 | 7,285 | 1,031 | 6,957 | 0.0125 | 0.0277 | 17.92 | 0.0000 | 0.973 | 0.985 | True | 0.01311 | 0.0522 | 4.0 | 6912 | 29 | {'4': 216} |
| thin_concavity | adaptive_bitpack_uniform_b6 | 10,742 | 1,452 | 10,413 | 0.0086 | 0.0241 | 13.02 | 0.0000 | 0.946 | 0.971 | True | 0.01719 | 0.0665 | 6.0 | 10368 | 29 | {'6': 216} |
| thin_concavity | adaptive_bitpack_uniform_b8 | 14,198 | 1,905 | 13,869 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.02089 | 0.0801 | 8.0 | 13824 | 29 | {'8': 216} |
| thin_concavity | adaptive_block_affine_zlib_b6 | 2,032 | 1,947 | 1,702 | 0.0081 | 0.0209 | 12.95 | 0.0000 | 0.946 | 0.971 | True | 0.00194 | 0.0078 | 6.0 |  | 1702 |  |
| thin_concavity | adaptive_block_affine_zlib_b8 | 2,608 | 2,519 | 2,278 | 0.0082 | 0.0213 | 13.05 | 0.0000 | 0.946 | 0.971 | True | 0.00206 | 0.0086 | 8.0 |  | 2278 |  |
| thin_concavity | adaptive_feature_bits_mean4 | 7,338 | 1,433 | 7,009 | 0.0081 | 0.0216 | 13.16 | 0.0000 | 0.946 | 0.971 | True | 0.01247 | 0.0515 | 4.0 | 6912 | 81 | {'2': 144, '4': 10, '6': 14, '8': 14, '10': 34} |
| thin_concavity | adaptive_sensitivity_bits_mean4 | 7,290 | 1,127 | 6,962 | 0.0086 | 0.0241 | 13.02 | 0.0000 | 0.946 | 0.971 | True | 0.01020 | 0.0408 | 4.0 | 6912 | 34 | {'2': 72, '4': 72, '6': 72} |
| thin_concavity | adaptive_feature_bits_mean5 | 9,042 | 1,359 | 8,713 | 0.0081 | 0.0210 | 13.08 | 0.0000 | 0.946 | 0.971 | True | 0.01165 | 0.0455 | 5.0 | 8640 | 57 | {'2': 108, '4': 36, '10': 72} |
| thin_concavity | adaptive_sensitivity_bits_mean5 | 9,038 | 1,390 | 8,710 | 0.0086 | 0.0241 | 13.18 | 0.0000 | 0.946 | 0.971 | True | 0.02172 | 0.0602 | 5.0 | 8640 | 54 | {'4': 110, '6': 104, '8': 2} |
| thin_concavity | adaptive_feature_bits_mean6 | 10,748 | 1,478 | 10,418 | 0.0081 | 0.0210 | 13.08 | 0.0000 | 0.946 | 0.971 | True | 0.01796 | 0.1030 | 6.0 | 10368 | 34 | {'2': 72, '6': 72, '10': 72} |
| thin_concavity | adaptive_sensitivity_bits_mean6 | 10,747 | 1,468 | 10,418 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.01697 | 0.0656 | 6.0 | 10368 | 34 | {'4': 72, '6': 72, '8': 72} |
| thin_concavity | adaptive_error_budget_target_mean | 9,990 | 1,568 | 9,648 | 0.0087 | 0.0241 | 13.52 | 0.0000 | 0.946 | 0.971 | True | 0.01622 | 0.0629 | 5.537037037037037 | 9568 | 64 | {'4': 72, '6': 122, '8': 22} |
| hollow_shell | adaptive_bitpack_uniform_b4 | 7,283 | 2,951 | 6,957 | 0.0086 | 0.0211 | 19.73 | 0.0000 | 0.860 | 0.906 | True | 0.01306 | 0.0481 | 4.0 | 6912 | 29 | {'4': 216} |
| hollow_shell | adaptive_bitpack_uniform_b6 | 10,740 | 4,609 | 10,413 | 0.0018 | 0.0050 | 4.34 | 0.0000 | 1.000 | 1.000 | True | 0.01724 | 0.0623 | 6.0 | 10368 | 29 | {'6': 216} |
| hollow_shell | adaptive_bitpack_uniform_b8 | 14,196 | 5,070 | 13,869 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.02118 | 0.0760 | 8.0 | 13824 | 29 | {'8': 216} |
| hollow_shell | adaptive_block_affine_zlib_b6 | 3,211 | 3,016 | 2,883 | 0.0013 | 0.0023 | 2.58 | 0.0000 | 1.000 | 1.000 | True | 0.00136 | 0.0055 | 6.0 |  | 2883 |  |
| hollow_shell | adaptive_block_affine_zlib_b8 | 3,551 | 3,349 | 3,223 | 0.0013 | 0.0022 | 2.18 | 0.0000 | 1.000 | 1.000 | True | 0.00146 | 0.0059 | 8.0 |  | 3223 |  |
| hollow_shell | adaptive_feature_bits_mean4 | 7,340 | 3,560 | 7,014 | 0.0018 | 0.0050 | 4.42 | 0.0000 | 1.000 | 1.000 | True | 0.00922 | 0.0341 | 4.0 | 6912 | 86 | {'2': 80, '4': 60, '6': 72, '8': 4} |
| hollow_shell | adaptive_sensitivity_bits_mean4 | 7,305 | 3,125 | 6,979 | 0.0086 | 0.0211 | 19.26 | 0.0000 | 0.860 | 0.906 | True | 0.01413 | 0.0606 | 4.0 | 6912 | 51 | {'2': 8, '4': 200, '6': 8} |
| hollow_shell | adaptive_feature_bits_mean5 | 9,078 | 4,068 | 8,751 | 0.0013 | 0.0022 | 2.15 | 0.0000 | 1.000 | 1.000 | True | 0.01654 | 0.0607 | 5.0 | 8640 | 95 | {'2': 80, '4': 48, '6': 1, '8': 74, '10': 13} |
| hollow_shell | adaptive_sensitivity_bits_mean5 | 9,046 | 4,287 | 8,720 | 0.0018 | 0.0050 | 4.34 | 0.0000 | 1.000 | 1.000 | True | 0.01150 | 0.0468 | 5.0 | 8640 | 64 | {'4': 108, '6': 108} |
| hollow_shell | adaptive_feature_bits_mean6 | 10,804 | 4,746 | 10,476 | 0.0014 | 0.0022 | 2.21 | 0.0000 | 1.000 | 1.000 | True | 0.01333 | 0.0481 | 6.0 | 10368 | 92 | {'2': 80, '6': 48, '8': 16, '10': 72} |
| hollow_shell | adaptive_sensitivity_bits_mean6 | 10,762 | 4,774 | 10,435 | 0.0018 | 0.0050 | 4.35 | 0.0000 | 1.000 | 1.000 | True | 0.01278 | 0.0465 | 6.0 | 10368 | 51 | {'4': 8, '6': 200, '8': 8} |
| hollow_shell | adaptive_error_budget_target_mean | 10,726 | 4,775 | 10,385 | 0.0018 | 0.0050 | 4.34 | 0.0000 | 1.000 | 1.000 | True | 0.01286 | 0.0463 | 5.972222222222222 | 10320 | 49 | {'4': 8, '6': 203, '8': 5} |
| curved_ripple | adaptive_bitpack_uniform_b4 | 7,284 | 2,946 | 6,957 | 0.0677 | 0.4977 | 30.33 | 0.0073 | 0.893 | 0.845 | True | 0.01015 | 0.0368 | 4.0 | 6912 | 29 | {'4': 216} |
| curved_ripple | adaptive_bitpack_uniform_b6 | 10,741 | 5,512 | 10,413 | 0.0096 | 0.0386 | 14.42 | 0.0000 | 0.968 | 0.958 | True | 0.01217 | 0.0462 | 6.0 | 10368 | 29 | {'6': 216} |
| curved_ripple | adaptive_bitpack_uniform_b8 | 14,197 | 7,640 | 13,869 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.01562 | 0.0564 | 8.0 | 13824 | 29 | {'8': 216} |
| curved_ripple | adaptive_block_affine_zlib_b6 | 7,858 | 7,811 | 7,529 | 0.0083 | 0.0346 | 13.08 | 0.0000 | 0.979 | 0.972 | True | 0.00137 | 0.0064 | 6.0 |  | 7529 |  |
| curved_ripple | adaptive_block_affine_zlib_b8 | 10,307 | 10,239 | 9,978 | 0.0085 | 0.0354 | 12.92 | 0.0000 | 0.973 | 0.965 | True | 0.00152 | 0.0061 | 8.0 |  | 9978 |  |
| curved_ripple | adaptive_feature_bits_mean4 | 7,348 | 3,682 | 7,021 | 0.0084 | 0.0343 | 12.98 | 0.0000 | 0.973 | 0.965 | True | 0.00940 | 0.0342 | 4.0 | 6912 | 93 | {'2': 121, '4': 24, '6': 21, '8': 50} |
| curved_ripple | adaptive_sensitivity_bits_mean4 | 7,325 | 3,429 | 6,998 | 0.0674 | 0.4977 | 26.19 | 0.0073 | 0.910 | 0.873 | True | 0.00924 | 0.0347 | 4.0 | 6912 | 70 | {'2': 26, '4': 164, '6': 26} |
| curved_ripple | adaptive_feature_bits_mean5 | 9,076 | 4,811 | 8,748 | 0.0086 | 0.0361 | 12.99 | 0.0000 | 0.979 | 0.972 | True | 0.01072 | 0.0398 | 5.0 | 8640 | 92 | {'2': 104, '4': 30, '6': 11, '8': 12, '10': 59} |
| curved_ripple | adaptive_sensitivity_bits_mean5 | 9,043 | 4,529 | 8,716 | 0.0096 | 0.0386 | 14.42 | 0.0000 | 0.968 | 0.958 | True | 0.01109 | 0.0402 | 5.0 | 8640 | 60 | {'4': 108, '6': 108} |
| curved_ripple | adaptive_feature_bits_mean6 | 10,800 | 5,836 | 10,471 | 0.0086 | 0.0361 | 12.98 | 0.0000 | 0.979 | 0.972 | True | 0.01237 | 0.0452 | 6.0 | 10368 | 87 | {'2': 70, '4': 34, '6': 20, '8': 10, '10': 82} |
| curved_ripple | adaptive_sensitivity_bits_mean6 | 10,797 | 5,926 | 10,469 | 0.0089 | 0.0343 | 13.54 | 0.0000 | 0.971 | 0.961 | True | 0.01201 | 0.0447 | 6.0 | 10368 | 85 | {'4': 44, '6': 128, '8': 44} |
| curved_ripple | adaptive_error_budget_target_mean | 10,500 | 5,756 | 10,158 | 0.0091 | 0.0343 | 14.19 | 0.0000 | 0.960 | 0.947 | True | 0.01229 | 0.0439 | 5.824074074074074 | 10064 | 78 | {'4': 45, '6': 145, '8': 26} |
| rabbit | adaptive_bitpack_uniform_b4 | 7,277 | 3,183 | 6,957 | 0.0742 | 0.5448 | 25.29 | 0.0000 | 0.884 | 0.906 | True | 0.00966 | 0.0349 | 4.0 | 6912 | 29 | {'4': 216} |
| rabbit | adaptive_bitpack_uniform_b6 | 10,734 | 7,635 | 10,413 | 0.0060 | 0.0195 | 15.06 | 0.0000 | 0.925 | 0.938 | False | 0.01243 | 0.0452 | 6.0 | 10368 | 29 | {'6': 216} |
| rabbit | adaptive_bitpack_uniform_b8 | 14,190 | 12,315 | 13,869 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.01469 | 0.0537 | 8.0 | 13824 | 29 | {'8': 216} |
| rabbit | adaptive_block_affine_zlib_b6 | 14,292 | 14,234 | 13,969 | 0.0068 | 0.0268 | 11.81 | 0.0000 | 0.938 | 0.950 | True | 0.00142 | 0.0067 | 6.0 |  | 13969 |  |
| rabbit | adaptive_block_affine_zlib_b8 | 19,512 | 19,475 | 19,189 | 0.0066 | 0.0255 | 11.84 | 0.0000 | 0.938 | 0.950 | True | 0.00155 | 0.0068 | 8.0 |  | 19189 |  |
| rabbit | adaptive_feature_bits_mean4 | 7,356 | 5,076 | 7,035 | 0.0064 | 0.0251 | 12.62 | 0.0000 | 0.927 | 0.941 | True | 0.01067 | 0.0362 | 4.0 | 6912 | 107 | {'2': 116, '4': 31, '6': 24, '8': 43, '10': 2} |
| rabbit | adaptive_sensitivity_bits_mean4 | 7,328 | 3,801 | 7,008 | 0.0741 | 0.5448 | 22.80 | 0.0000 | 0.891 | 0.912 | True | 0.00917 | 0.0362 | 4.0 | 6912 | 80 | {'2': 25, '4': 166, '6': 25} |
| rabbit | adaptive_feature_bits_mean5 | 9,084 | 7,371 | 8,763 | 0.0066 | 0.0251 | 11.89 | 0.0000 | 0.938 | 0.950 | True | 0.01115 | 0.0417 | 5.0 | 8640 | 107 | {'2': 106, '4': 28, '6': 13, '8': 6, '10': 63} |
| rabbit | adaptive_sensitivity_bits_mean5 | 9,049 | 5,804 | 8,729 | 0.0060 | 0.0195 | 15.06 | 0.0000 | 0.925 | 0.938 | False | 0.01116 | 0.0411 | 5.0 | 8640 | 73 | {'4': 108, '6': 108} |
| rabbit | adaptive_feature_bits_mean6 | 10,816 | 9,245 | 10,494 | 0.0066 | 0.0251 | 11.88 | 0.0000 | 0.938 | 0.950 | True | 0.01300 | 0.0470 | 6.0 | 10368 | 110 | {'2': 74, '4': 32, '6': 12, '8': 16, '10': 82} |
| rabbit | adaptive_sensitivity_bits_mean6 | 10,800 | 8,095 | 10,479 | 0.0060 | 0.0192 | 13.77 | 0.0000 | 0.939 | 0.950 | False | 0.01236 | 0.0463 | 6.0 | 10368 | 95 | {'4': 36, '6': 144, '8': 36} |
| rabbit | adaptive_error_budget_target_mean | 10,504 | 7,654 | 10,169 | 0.0061 | 0.0192 | 14.35 | 0.0000 | 0.928 | 0.941 | False | 0.01236 | 0.0468 | 5.824074074074074 | 10064 | 89 | {'4': 42, '6': 151, '8': 23} |
| parametric_wave | adaptive_bitpack_uniform_b4 | 7,286 | 3,465 | 6,957 | 0.0092 | 0.0387 | 23.81 | 0.0000 | 0.919 | 0.904 | True | 0.00961 | 0.0353 | 4.0 | 6912 | 29 | {'4': 216} |
| parametric_wave | adaptive_bitpack_uniform_b6 | 10,743 | 7,150 | 10,413 | 0.0043 | 0.0147 | 7.94 | 0.0000 | 0.983 | 0.981 | True | 0.01310 | 0.0465 | 6.0 | 10368 | 29 | {'6': 216} |
| parametric_wave | adaptive_bitpack_uniform_b8 | 14,199 | 8,631 | 13,869 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.01648 | 0.0577 | 8.0 | 13824 | 29 | {'8': 216} |
| parametric_wave | adaptive_block_affine_zlib_b6 | 5,434 | 5,371 | 5,103 | 0.0035 | 0.0120 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.00168 | 0.0058 | 6.0 |  | 5103 |  |
| parametric_wave | adaptive_block_affine_zlib_b8 | 6,654 | 6,566 | 6,323 | 0.0036 | 0.0117 | 5.72 | 0.0000 | 0.983 | 0.981 | True | 0.00153 | 0.0062 | 8.0 |  | 6323 |  |
| parametric_wave | adaptive_feature_bits_mean4 | 7,349 | 4,034 | 7,019 | 0.0036 | 0.0119 | 5.77 | 0.0000 | 0.988 | 0.986 | True | 0.00949 | 0.0357 | 4.0 | 6912 | 91 | {'2': 141, '4': 19, '8': 27, '10': 29} |
| parametric_wave | adaptive_sensitivity_bits_mean4 | 7,339 | 4,115 | 7,010 | 0.0059 | 0.0208 | 11.39 | 0.0074 | 0.958 | 0.952 | True | 0.00934 | 0.0344 | 4.0 | 6912 | 82 | {'2': 46, '4': 124, '6': 46} |
| parametric_wave | adaptive_feature_bits_mean5 | 9,082 | 4,813 | 8,752 | 0.0036 | 0.0119 | 5.65 | 0.0000 | 0.983 | 0.981 | True | 0.01088 | 0.0400 | 5.0 | 8640 | 96 | {'2': 104, '4': 28, '6': 12, '8': 16, '10': 56} |
| parametric_wave | adaptive_sensitivity_bits_mean5 | 9,059 | 5,464 | 8,730 | 0.0043 | 0.0147 | 7.94 | 0.0000 | 0.983 | 0.981 | True | 0.01078 | 0.0397 | 5.0 | 8640 | 74 | {'4': 108, '6': 108} |
| parametric_wave | adaptive_feature_bits_mean6 | 10,807 | 6,136 | 10,476 | 0.0036 | 0.0119 | 5.65 | 0.0000 | 0.983 | 0.981 | True | 0.01229 | 0.0445 | 6.0 | 10368 | 92 | {'2': 60, '4': 52, '6': 12, '8': 12, '10': 80} |
| parametric_wave | adaptive_sensitivity_bits_mean6 | 10,774 | 6,847 | 10,444 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.01220 | 0.0446 | 6.0 | 10368 | 60 | {'4': 56, '6': 104, '8': 56} |
| parametric_wave | adaptive_error_budget_target_mean | 10,298 | 6,681 | 9,955 | 0.0037 | 0.0111 | 6.84 | 0.0000 | 0.983 | 0.981 | True | 0.01162 | 0.0436 | 5.703703703703703 | 9856 | 83 | {'4': 68, '6': 112, '8': 36} |
| mixed_smooth_sharp | adaptive_bitpack_uniform_b4 | 7,289 | 2,742 | 6,957 | 0.1224 | 0.3251 | 23.22 | 0.0000 | 0.500 | 0.610 | True | 0.00916 | 0.0354 | 4.0 | 6912 | 29 | {'4': 216} |
| mixed_smooth_sharp | adaptive_bitpack_uniform_b6 | 10,746 | 5,465 | 10,413 | 0.0178 | 0.0603 | 15.73 | 0.0000 | 0.968 | 0.974 | True | 0.01215 | 0.0453 | 6.0 | 10368 | 29 | {'6': 216} |
| mixed_smooth_sharp | adaptive_bitpack_uniform_b8 | 14,202 | 7,820 | 13,869 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.01499 | 0.0548 | 8.0 | 13824 | 29 | {'8': 216} |
| mixed_smooth_sharp | adaptive_block_affine_zlib_b6 | 6,897 | 6,543 | 6,563 | 0.0193 | 0.0678 | 15.04 | 0.0000 | 1.000 | 1.000 | True | 0.00136 | 0.0058 | 6.0 |  | 6563 |  |
| mixed_smooth_sharp | adaptive_block_affine_zlib_b8 | 8,626 | 8,240 | 8,292 | 0.0200 | 0.0700 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.00149 | 0.0062 | 8.0 |  | 8292 |  |
| mixed_smooth_sharp | adaptive_feature_bits_mean4 | 7,342 | 3,318 | 7,009 | 0.0209 | 0.0729 | 15.14 | 0.0000 | 1.000 | 1.000 | True | 0.00919 | 0.0355 | 4.0 | 6912 | 81 | {'2': 124, '4': 48, '6': 4, '10': 40} |
| mixed_smooth_sharp | adaptive_sensitivity_bits_mean4 | 7,325 | 3,221 | 6,993 | 0.0178 | 0.0603 | 15.73 | 0.0000 | 0.968 | 0.974 | True | 0.00925 | 0.0354 | 4.0 | 6912 | 65 | {'2': 36, '4': 144, '6': 36} |
| mixed_smooth_sharp | adaptive_feature_bits_mean5 | 9,068 | 4,396 | 8,735 | 0.0209 | 0.0729 | 15.14 | 0.0000 | 1.000 | 1.000 | True | 0.01076 | 0.0408 | 5.0 | 8640 | 79 | {'2': 110, '4': 10, '6': 30, '8': 10, '10': 56} |
| mixed_smooth_sharp | adaptive_sensitivity_bits_mean5 | 9,040 | 4,367 | 8,708 | 0.0177 | 0.0603 | 15.51 | 0.0000 | 1.000 | 1.000 | True | 0.01087 | 0.0410 | 5.0 | 8640 | 52 | {'4': 112, '6': 100, '8': 4} |
| mixed_smooth_sharp | adaptive_feature_bits_mean6 | 10,814 | 5,561 | 10,480 | 0.0209 | 0.0729 | 15.14 | 0.0000 | 1.000 | 1.000 | True | 0.01217 | 0.0453 | 6.0 | 10368 | 96 | {'2': 66, '4': 50, '6': 4, '8': 10, '10': 86} |
| mixed_smooth_sharp | adaptive_sensitivity_bits_mean6 | 10,795 | 5,693 | 10,462 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.01206 | 0.0446 | 6.0 | 10368 | 78 | {'4': 40, '6': 136, '8': 40} |
| mixed_smooth_sharp | adaptive_error_budget_target_mean | 10,154 | 5,285 | 9,809 | 0.0193 | 0.0664 | 15.23 | 0.0000 | 1.000 | 1.000 | True | 0.01164 | 0.0431 | 5.62037037037037 | 9712 | 81 | {'4': 76, '6': 105, '8': 35} |

| method | mean zlib B | mean RMS | mean max | mean bits | topo exact frac | thin recall | decode s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adaptive_bitpack_uniform_b4 | 2,484 | 0.0334 | 0.1342 | 4.00 | 0.93 | 0.877 | 0.01259 |
| adaptive_bitpack_uniform_b6 | 4,688 | 0.0090 | 0.0306 | 6.00 | 0.86 | 0.953 | 0.01552 |
| adaptive_bitpack_uniform_b8 | 6,520 | 0.0086 | 0.0288 | 8.00 | 0.93 | 0.973 | 0.01868 |
| adaptive_block_affine_zlib_b6 | 6,008 | 0.0085 | 0.0297 | 6.00 | 0.93 | 0.973 | 0.00169 |
| adaptive_block_affine_zlib_b8 | 7,801 | 0.0087 | 0.0307 | 8.00 | 0.93 | 0.971 | 0.00187 |
| adaptive_error_budget_target_mean | 4,628 | 0.0088 | 0.0284 | 5.72 | 0.86 | 0.960 | 0.01377 |
| adaptive_feature_bits_mean4 | 3,185 | 0.0088 | 0.0299 | 4.00 | 0.86 | 0.967 | 0.01167 |
| adaptive_feature_bits_mean5 | 4,028 | 0.0089 | 0.0313 | 5.00 | 0.93 | 0.971 | 0.01418 |
| adaptive_feature_bits_mean6 | 4,884 | 0.0088 | 0.0312 | 6.00 | 0.93 | 0.971 | 0.01525 |
| adaptive_sensitivity_bits_mean4 | 2,854 | 0.0202 | 0.1089 | 4.00 | 0.86 | 0.925 | 0.01156 |
| adaptive_sensitivity_bits_mean5 | 3,841 | 0.0090 | 0.0309 | 5.00 | 0.79 | 0.960 | 0.01447 |
| adaptive_sensitivity_bits_mean6 | 4,856 | 0.0087 | 0.0288 | 6.00 | 0.86 | 0.970 | 0.01492 |

## 8. E6 — Sensitivity-driven bit allocation and parameter sensitivity

Block perturbation response on validation surface points correlates with the local importance proxy; coefficient LSB and scale-precision perturbations isolate parameter sensitivity; uniform/feature/sensitivity/error-budget allocation compared at mean bit budgets 4/5/6/7 with actual bit-packed bytes and full geometry metrics.

| shape | method | raw B | zlib B | payload B | RMS | max | normal° | sign err | IoU | thin recall | topo exact | decode s | encode s | mean bits | packed B | meta B | hist |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | sensalloc_uniform_mean4 | 7,277 | 2,773 | 6,957 | 0.0100 | 0.0158 | 23.57 | 0.0000 | 0.852 | 0.667 | True | 0.00924 | 0.0622 | 4.0 | 6912 | 29 | {'4': 216} |
| sphere | sensalloc_feature_mean4 | 7,344 | 3,218 | 7,024 | 0.0030 | 0.0070 | 6.98 | 0.0000 | 0.968 | 0.938 | True | 0.00916 | 0.0336 | 4.0 | 6912 | 96 | {'2': 88, '4': 48, '6': 72, '8': 8} |
| sphere | sensalloc_sensitivity_mean4 | 7,303 | 3,050 | 6,983 | 0.0096 | 0.0158 | 21.13 | 0.0000 | 0.880 | 0.740 | True | 0.00915 | 0.0335 | 4.0 | 6912 | 55 | {'2': 8, '4': 200, '6': 8} |
| sphere | sensalloc_error_budget_mean4 | 7,299 | 3,025 | 6,965 | 0.0097 | 0.0158 | 21.43 | 0.0000 | 0.876 | 0.729 | True | 0.00904 | 0.0335 | 3.990740740740741 | 6896 | 53 | {'2': 8, '4': 201, '6': 7} |
| sphere | sensalloc_uniform_mean5 | 9,005 | 4,499 | 8,685 | 0.0045 | 0.0123 | 11.20 | 0.0000 | 1.000 | 1.000 | True | 0.01056 | 0.0389 | 5.0 | 8640 | 29 | {'5': 216} |
| sphere | sensalloc_feature_mean5 | 9,092 | 4,267 | 8,771 | 0.0011 | 0.0019 | 2.29 | 0.0000 | 1.000 | 1.000 | True | 0.01078 | 0.0387 | 5.0 | 8640 | 115 | {'2': 88, '4': 45, '6': 3, '8': 47, '10': 33} |
| sphere | sensalloc_sensitivity_mean5 | 9,049 | 4,163 | 8,729 | 0.0030 | 0.0070 | 7.50 | 0.0000 | 0.958 | 0.917 | True | 0.01062 | 0.0388 | 5.0 | 8640 | 73 | {'4': 108, '6': 108} |
| sphere | sensalloc_error_budget_mean5 | 7,299 | 3,025 | 6,965 | 0.0097 | 0.0158 | 21.43 | 0.0000 | 0.876 | 0.729 | True | 0.00924 | 0.0336 | 3.990740740740741 | 6896 | 53 | {'2': 8, '4': 201, '6': 7} |
| sphere | sensalloc_uniform_mean6 | 10,734 | 4,528 | 10,413 | 0.0030 | 0.0070 | 7.50 | 0.0000 | 0.958 | 0.917 | True | 0.01220 | 0.0438 | 6.0 | 10368 | 29 | {'6': 216} |
| sphere | sensalloc_feature_mean6 | 10,796 | 4,208 | 10,474 | 0.0012 | 0.0017 | 2.10 | 0.0000 | 1.000 | 1.000 | True | 0.01223 | 0.0438 | 6.0 | 10368 | 90 | {'2': 72, '4': 16, '6': 48, '10': 80} |
| sphere | sensalloc_sensitivity_mean6 | 10,760 | 4,874 | 10,439 | 0.0030 | 0.0070 | 7.23 | 0.0000 | 0.970 | 0.941 | True | 0.01232 | 0.0441 | 6.0 | 10368 | 55 | {'4': 8, '6': 200, '8': 8} |
| sphere | sensalloc_error_budget_mean6 | 10,721 | 4,783 | 10,386 | 0.0030 | 0.0070 | 7.20 | 0.0000 | 0.965 | 0.931 | True | 0.01206 | 0.0433 | 5.972222222222222 | 10320 | 50 | {'4': 8, '6': 203, '8': 5} |
| sphere | sensalloc_uniform_mean7 | 12,462 | 6,271 | 12,141 | 0.0011 | 0.0028 | 3.29 | 0.0000 | 1.000 | 1.000 | True | 0.01361 | 0.0489 | 7.0 | 12096 | 29 | {'7': 216} |
| sphere | sensalloc_feature_mean7 | 12,511 | 4,590 | 12,189 | 0.0012 | 0.0017 | 2.10 | 0.0000 | 1.000 | 1.000 | True | 0.01398 | 0.0498 | 7.0 | 12096 | 77 | {'2': 56, '4': 32, '8': 4, '10': 124} |
| sphere | sensalloc_sensitivity_mean7 | 12,506 | 5,609 | 12,185 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.01416 | 0.0492 | 7.0 | 12096 | 73 | {'6': 108, '8': 108} |
| sphere | sensalloc_error_budget_mean7 | 10,721 | 4,783 | 10,386 | 0.0030 | 0.0070 | 7.20 | 0.0000 | 0.965 | 0.931 | True | 0.01216 | 0.0439 | 5.972222222222222 | 10320 | 50 | {'4': 8, '6': 203, '8': 5} |
| torus | sensalloc_uniform_mean4 | 7,276 | 2,496 | 6,957 | 0.0086 | 0.0258 | 20.86 | 0.0000 | 0.840 | 0.875 | True | 0.00918 | 0.0330 | 4.0 | 6912 | 29 | {'4': 216} |
| torus | sensalloc_feature_mean4 | 7,325 | 2,988 | 7,005 | 0.0020 | 0.0035 | 4.14 | 0.0000 | 1.000 | 1.000 | True | 0.02259 | 0.0544 | 4.0 | 6912 | 77 | {'2': 149, '4': 3, '6': 16, '8': 11, '10': 37} |
| torus | sensalloc_sensitivity_mean4 | 7,318 | 2,847 | 6,999 | 0.0047 | 0.0218 | 8.38 | 0.0000 | 0.860 | 0.898 | True | 0.00924 | 0.0359 | 4.0 | 6912 | 71 | {'2': 48, '4': 120, '6': 48} |
| torus | sensalloc_error_budget_mean4 | 6,808 | 2,617 | 6,474 | 0.0059 | 0.0218 | 10.73 | 0.0000 | 0.839 | 0.879 | True | 0.00871 | 0.0319 | 3.7037037037037037 | 6400 | 58 | {'2': 72, '4': 104, '6': 40} |
| torus | sensalloc_uniform_mean5 | 9,004 | 3,906 | 8,685 | 0.0044 | 0.0088 | 9.38 | 0.0000 | 0.913 | 0.938 | True | 0.01062 | 0.0385 | 5.0 | 8640 | 29 | {'5': 216} |
| torus | sensalloc_feature_mean5 | 9,039 | 3,217 | 8,719 | 0.0021 | 0.0035 | 4.12 | 0.0000 | 1.000 | 1.000 | True | 0.01056 | 0.0383 | 5.0 | 8640 | 63 | {'2': 104, '4': 28, '6': 20, '10': 64} |
| torus | sensalloc_sensitivity_mean5 | 9,030 | 3,470 | 8,711 | 0.0031 | 0.0068 | 6.28 | 0.0000 | 0.870 | 0.906 | True | 0.01535 | 0.0537 | 5.0 | 8640 | 55 | {'4': 108, '6': 108} |
| torus | sensalloc_error_budget_mean5 | 6,808 | 2,617 | 6,474 | 0.0059 | 0.0218 | 10.73 | 0.0000 | 0.839 | 0.879 | True | 0.02155 | 0.0697 | 3.7037037037037037 | 6400 | 58 | {'2': 72, '4': 104, '6': 40} |
| torus | sensalloc_uniform_mean6 | 10,733 | 4,063 | 10,413 | 0.0031 | 0.0068 | 6.28 | 0.0000 | 0.870 | 0.906 | True | 0.01230 | 0.0449 | 6.0 | 10368 | 29 | {'6': 216} |
| torus | sensalloc_feature_mean6 | 10,776 | 3,845 | 10,455 | 0.0021 | 0.0035 | 4.12 | 0.0000 | 1.000 | 1.000 | True | 0.01754 | 0.0518 | 6.0 | 10368 | 71 | {'2': 80, '4': 24, '6': 16, '8': 8, '10': 88} |
| torus | sensalloc_sensitivity_mean6 | 10,758 | 4,101 | 10,438 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.01169 | 0.0436 | 6.0 | 10368 | 54 | {'4': 64, '6': 88, '8': 64} |
| torus | sensalloc_error_budget_mean6 | 10,009 | 3,947 | 9,676 | 0.0029 | 0.0068 | 5.93 | 0.0000 | 0.913 | 0.938 | True | 0.01190 | 0.0416 | 5.555555555555555 | 9600 | 60 | {'4': 72, '6': 120, '8': 24} |
| torus | sensalloc_uniform_mean7 | 12,461 | 5,656 | 12,141 | 0.0029 | 0.0059 | 4.22 | 0.0000 | 0.913 | 0.938 | True | 0.01537 | 0.0619 | 7.0 | 12096 | 29 | {'7': 216} |
| torus | sensalloc_feature_mean7 | 12,504 | 4,344 | 12,183 | 0.0021 | 0.0035 | 4.12 | 0.0000 | 1.000 | 1.000 | True | 0.01380 | 0.0504 | 7.0 | 12096 | 71 | {'2': 52, '4': 28, '6': 8, '8': 16, '10': 112} |
| torus | sensalloc_sensitivity_mean7 | 12,487 | 4,769 | 12,167 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.01482 | 0.0693 | 7.0 | 12096 | 55 | {'6': 108, '8': 108} |
| torus | sensalloc_error_budget_mean7 | 10,009 | 3,947 | 9,676 | 0.0029 | 0.0068 | 5.93 | 0.0000 | 0.913 | 0.938 | True | 0.01219 | 0.0430 | 5.555555555555555 | 9600 | 60 | {'4': 72, '6': 120, '8': 24} |
| mechanical_assembly | sensalloc_uniform_mean4 | 7,290 | 1,918 | 6,957 | 0.0148 | 0.0466 | 17.58 | 0.0000 | 0.909 | 0.957 | True | 0.02833 | 0.1034 | 4.0 | 6912 | 29 | {'4': 216} |
| mechanical_assembly | sensalloc_feature_mean4 | 7,314 | 2,087 | 6,980 | 0.0106 | 0.0361 | 9.35 | 0.0000 | 0.970 | 0.986 | True | 0.00951 | 0.0400 | 4.0 | 6912 | 52 | {'2': 136, '4': 32, '8': 8, '10': 40} |
| mechanical_assembly | sensalloc_sensitivity_mean4 | 7,334 | 2,221 | 7,001 | 0.0128 | 0.0362 | 12.12 | 0.0000 | 0.917 | 0.960 | False | 0.00943 | 0.0377 | 4.0 | 6912 | 73 | {'2': 28, '4': 160, '6': 28} |
| mechanical_assembly | sensalloc_error_budget_mean4 | 7,133 | 2,223 | 6,785 | 0.0128 | 0.0362 | 12.16 | 0.0000 | 0.917 | 0.960 | False | 0.00919 | 0.0360 | 3.8703703703703702 | 6688 | 81 | {'2': 38, '4': 154, '6': 24} |
| mechanical_assembly | sensalloc_uniform_mean5 | 9,018 | 2,969 | 8,685 | 0.0106 | 0.0374 | 10.77 | 0.0000 | 0.868 | 0.928 | True | 0.01395 | 0.0491 | 5.0 | 8640 | 29 | {'5': 216} |
| mechanical_assembly | sensalloc_feature_mean5 | 9,047 | 2,578 | 8,713 | 0.0106 | 0.0361 | 9.36 | 0.0000 | 0.970 | 0.986 | True | 0.02107 | 0.0740 | 5.0 | 8640 | 57 | {'2': 84, '4': 44, '6': 32, '8': 8, '10': 48} |
| mechanical_assembly | sensalloc_sensitivity_mean5 | 9,037 | 2,701 | 8,704 | 0.0118 | 0.0362 | 9.96 | 0.0000 | 0.970 | 0.986 | True | 0.01090 | 0.0474 | 5.0 | 8640 | 48 | {'4': 108, '6': 108} |
| mechanical_assembly | sensalloc_error_budget_mean5 | 7,133 | 2,223 | 6,785 | 0.0128 | 0.0362 | 12.16 | 0.0000 | 0.917 | 0.960 | False | 0.00911 | 0.0360 | 3.8703703703703702 | 6688 | 81 | {'2': 38, '4': 154, '6': 24} |
| mechanical_assembly | sensalloc_uniform_mean6 | 10,747 | 3,210 | 10,413 | 0.0118 | 0.0362 | 9.96 | 0.0000 | 0.970 | 0.986 | True | 0.01601 | 0.0514 | 6.0 | 10368 | 29 | {'6': 216} |
| mechanical_assembly | sensalloc_feature_mean6 | 10,777 | 3,107 | 10,442 | 0.0106 | 0.0361 | 9.36 | 0.0000 | 0.970 | 0.986 | True | 0.03433 | 0.0967 | 6.0 | 10368 | 58 | {'2': 72, '4': 24, '6': 32, '8': 8, '10': 80} |
| mechanical_assembly | sensalloc_sensitivity_mean6 | 10,784 | 3,428 | 10,450 | 0.0107 | 0.0344 | 9.54 | 0.0000 | 0.970 | 0.986 | True | 0.01472 | 0.0750 | 6.0 | 10368 | 66 | {'4': 40, '6': 136, '8': 40} |
| mechanical_assembly | sensalloc_error_budget_mean6 | 10,356 | 3,324 | 10,007 | 0.0109 | 0.0344 | 9.67 | 0.0000 | 0.970 | 0.986 | True | 0.01192 | 0.0470 | 5.7407407407407405 | 9920 | 71 | {'4': 62, '6': 120, '8': 34} |
| mechanical_assembly | sensalloc_uniform_mean7 | 12,475 | 4,396 | 12,141 | 0.0100 | 0.0320 | 9.26 | 0.0000 | 0.970 | 0.986 | True | 0.02700 | 0.0778 | 7.0 | 12096 | 29 | {'7': 216} |
| mechanical_assembly | sensalloc_feature_mean7 | 12,511 | 3,537 | 12,176 | 0.0106 | 0.0361 | 9.36 | 0.0000 | 0.970 | 0.986 | True | 0.01371 | 0.1038 | 7.0 | 12096 | 64 | {'2': 44, '4': 36, '6': 16, '8': 8, '10': 112} |
| mechanical_assembly | sensalloc_sensitivity_mean7 | 12,494 | 3,765 | 12,160 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.01376 | 0.0509 | 7.0 | 12096 | 48 | {'6': 108, '8': 108} |
| mechanical_assembly | sensalloc_error_budget_mean7 | 10,356 | 3,324 | 10,007 | 0.0109 | 0.0344 | 9.67 | 0.0000 | 0.970 | 0.986 | True | 0.01159 | 0.0448 | 5.7407407407407405 | 9920 | 71 | {'4': 62, '6': 120, '8': 34} |
| aircraft_assembly | sensalloc_uniform_mean4 | 7,288 | 3,085 | 6,957 | 0.0249 | 0.0612 | 34.68 | 0.0000 | 0.931 | 0.983 | True | 0.00938 | 0.0463 | 4.0 | 6912 | 29 | {'4': 216} |
| aircraft_assembly | sensalloc_feature_mean4 | 7,341 | 3,914 | 7,009 | 0.0257 | 0.0943 | 25.21 | 0.0000 | 0.897 | 0.975 | True | 0.00941 | 0.0467 | 4.0 | 6912 | 81 | {'2': 148, '4': 10, '6': 9, '8': 8, '10': 41} |
| aircraft_assembly | sensalloc_sensitivity_mean4 | 7,349 | 3,692 | 7,018 | 0.0290 | 0.0927 | 29.89 | 0.0000 | 0.879 | 0.971 | True | 0.01207 | 0.0844 | 4.0 | 6912 | 90 | {'2': 44, '4': 128, '6': 44} |
| aircraft_assembly | sensalloc_error_budget_mean4 | 6,875 | 3,323 | 6,529 | 0.0281 | 0.0927 | 30.16 | 0.0000 | 0.931 | 0.983 | True | 0.00973 | 0.0498 | 3.7222222222222223 | 6432 | 81 | {'2': 62, '4': 122, '6': 32} |
| aircraft_assembly | sensalloc_uniform_mean5 | 9,016 | 5,505 | 8,685 | 0.0240 | 0.0723 | 25.58 | 0.0000 | 0.828 | 0.958 | True | 0.01121 | 0.0541 | 5.0 | 8640 | 29 | {'5': 216} |
| aircraft_assembly | sensalloc_feature_mean5 | 9,078 | 5,123 | 8,746 | 0.0253 | 0.0874 | 25.14 | 0.0000 | 0.897 | 0.975 | True | 0.01199 | 0.0546 | 5.0 | 8640 | 90 | {'2': 108, '4': 28, '6': 6, '8': 12, '10': 62} |
| aircraft_assembly | sensalloc_sensitivity_mean5 | 9,062 | 4,985 | 8,731 | 0.0270 | 0.1125 | 24.84 | 0.0000 | 0.800 | 0.950 | True | 0.01190 | 0.0548 | 5.0 | 8640 | 75 | {'4': 112, '6': 100, '8': 4} |
| aircraft_assembly | sensalloc_error_budget_mean5 | 6,875 | 3,323 | 6,529 | 0.0281 | 0.0927 | 30.16 | 0.0000 | 0.931 | 0.983 | True | 0.00955 | 0.0470 | 3.7222222222222223 | 6432 | 81 | {'2': 62, '4': 122, '6': 32} |
| aircraft_assembly | sensalloc_uniform_mean6 | 10,745 | 6,263 | 10,413 | 0.0269 | 0.1125 | 24.66 | 0.0000 | 0.800 | 0.950 | True | 0.01204 | 0.0597 | 6.0 | 10368 | 29 | {'6': 216} |
| aircraft_assembly | sensalloc_feature_mean6 | 10,814 | 6,354 | 10,481 | 0.0253 | 0.0874 | 25.14 | 0.0000 | 0.897 | 0.975 | True | 0.01218 | 0.0555 | 6.0 | 10368 | 97 | {'2': 69, '4': 39, '6': 11, '8': 17, '10': 80} |
| aircraft_assembly | sensalloc_sensitivity_mean6 | 10,792 | 6,315 | 10,460 | 0.0247 | 0.0874 | 25.46 | 0.0000 | 0.897 | 0.975 | True | 0.01195 | 0.0559 | 6.0 | 10368 | 76 | {'4': 58, '6': 100, '8': 58} |
| aircraft_assembly | sensalloc_error_budget_mean6 | 10,054 | 5,815 | 9,709 | 0.0245 | 0.0959 | 25.92 | 0.0000 | 0.800 | 0.950 | True | 0.01156 | 0.0522 | 5.564814814814815 | 9616 | 77 | {'4': 79, '6': 105, '8': 32} |
| aircraft_assembly | sensalloc_uniform_mean7 | 12,473 | 9,924 | 12,141 | 0.0249 | 0.0741 | 25.11 | 0.0000 | 0.897 | 0.975 | True | 0.01337 | 0.0609 | 7.0 | 12096 | 29 | {'7': 216} |
| aircraft_assembly | sensalloc_feature_mean7 | 12,541 | 7,768 | 12,208 | 0.0253 | 0.0874 | 25.14 | 0.0000 | 0.897 | 0.975 | True | 0.01372 | 0.0602 | 7.0 | 12096 | 96 | {'2': 21, '4': 57, '6': 29, '8': 11, '10': 98} |
| aircraft_assembly | sensalloc_sensitivity_mean7 | 12,524 | 7,781 | 12,191 | 0.0247 | 0.0874 | 25.44 | 0.0000 | 0.897 | 0.975 | True | 0.01403 | 0.0602 | 7.0 | 12096 | 79 | {'6': 116, '8': 92, '10': 8} |
| aircraft_assembly | sensalloc_error_budget_mean7 | 10,054 | 5,815 | 9,709 | 0.0245 | 0.0959 | 25.92 | 0.0000 | 0.800 | 0.950 | True | 0.01141 | 0.0525 | 5.564814814814815 | 9616 | 77 | {'4': 79, '6': 105, '8': 32} |
| repeated_architecture | sensalloc_uniform_mean4 | 7,292 | 1,935 | 6,957 | 0.0095 | 0.0397 | 11.76 | 0.0000 | 0.875 | 0.939 | True | 0.00907 | 0.0500 | 4.0 | 6912 | 29 | {'4': 216} |
| repeated_architecture | sensalloc_feature_mean4 | 7,354 | 2,250 | 7,019 | 0.0095 | 0.0271 | 12.61 | 0.0000 | 0.721 | 0.863 | False | 0.00896 | 0.0501 | 4.0 | 6912 | 91 | {'2': 60, '4': 97, '6': 58, '8': 1} |
| repeated_architecture | sensalloc_sensitivity_mean4 | 7,292 | 1,935 | 6,957 | 0.0095 | 0.0397 | 11.76 | 0.0000 | 0.875 | 0.939 | True | 0.00929 | 0.0505 | 4.0 | 6912 | 29 | {'4': 216} |
| repeated_architecture | sensalloc_error_budget_mean4 | 7,292 | 1,935 | 6,957 | 0.0095 | 0.0397 | 11.76 | 0.0000 | 0.875 | 0.939 | True | 0.00926 | 0.0506 | 4.0 | 6912 | 29 | {'4': 216} |
| repeated_architecture | sensalloc_uniform_mean5 | 9,020 | 2,742 | 8,685 | 0.0092 | 0.0330 | 11.88 | 0.0000 | 0.688 | 0.846 | True | 0.01055 | 0.0552 | 5.0 | 8640 | 29 | {'5': 216} |
| repeated_architecture | sensalloc_feature_mean5 | 9,076 | 2,627 | 8,741 | 0.0092 | 0.0271 | 12.80 | 0.0000 | 0.679 | 0.842 | True | 0.01078 | 0.0561 | 5.0 | 8640 | 85 | {'2': 42, '4': 42, '6': 114, '8': 18} |
| repeated_architecture | sensalloc_sensitivity_mean5 | 9,057 | 2,538 | 8,722 | 0.0097 | 0.0397 | 12.84 | 0.0000 | 0.783 | 0.894 | False | 0.01082 | 0.0566 | 5.0 | 8640 | 66 | {'4': 108, '6': 108} |
| repeated_architecture | sensalloc_error_budget_mean5 | 7,292 | 1,935 | 6,957 | 0.0095 | 0.0397 | 11.76 | 0.0000 | 0.875 | 0.939 | True | 0.00939 | 0.0527 | 4.0 | 6912 | 29 | {'4': 216} |
| repeated_architecture | sensalloc_uniform_mean6 | 10,749 | 2,790 | 10,413 | 0.0091 | 0.0271 | 12.48 | 0.0000 | 0.679 | 0.842 | True | 0.01343 | 0.0701 | 6.0 | 10368 | 29 | {'6': 216} |
| repeated_architecture | sensalloc_feature_mean6 | 10,804 | 2,936 | 10,467 | 0.0086 | 0.0257 | 12.13 | 0.0000 | 0.679 | 0.842 | True | 0.01386 | 0.0651 | 6.0 | 10368 | 83 | {'2': 16, '4': 60, '6': 54, '8': 80, '10': 6} |
| repeated_architecture | sensalloc_sensitivity_mean6 | 10,749 | 2,790 | 10,413 | 0.0091 | 0.0271 | 12.48 | 0.0000 | 0.679 | 0.842 | True | 0.01380 | 0.0658 | 6.0 | 10368 | 29 | {'6': 216} |
| repeated_architecture | sensalloc_error_budget_mean6 | 10,749 | 2,790 | 10,413 | 0.0091 | 0.0271 | 12.48 | 0.0000 | 0.679 | 0.842 | True | 0.01186 | 0.0646 | 6.0 | 10368 | 29 | {'6': 216} |
| repeated_architecture | sensalloc_uniform_mean7 | 12,477 | 3,597 | 12,141 | 0.0084 | 0.0264 | 11.87 | 0.0000 | 0.679 | 0.842 | True | 0.01333 | 0.0679 | 7.0 | 12096 | 29 | {'7': 216} |
| repeated_architecture | sensalloc_feature_mean7 | 12,551 | 3,581 | 12,214 | 0.0086 | 0.0259 | 12.12 | 0.0000 | 0.679 | 0.842 | True | 0.01356 | 0.0655 | 7.0 | 12096 | 102 | {'2': 12, '4': 48, '6': 16, '8': 100, '10': 40} |
| repeated_architecture | sensalloc_sensitivity_mean7 | 12,514 | 3,280 | 12,178 | 0.0087 | 0.0259 | 12.59 | 0.0000 | 0.679 | 0.842 | True | 0.01355 | 0.0649 | 7.0 | 12096 | 66 | {'6': 108, '8': 108} |
| repeated_architecture | sensalloc_error_budget_mean7 | 10,749 | 2,790 | 10,413 | 0.0091 | 0.0271 | 12.48 | 0.0000 | 0.679 | 0.842 | True | 0.03894 | 0.1693 | 6.0 | 10368 | 29 | {'6': 216} |
| terrain | sensalloc_uniform_mean4 | 7,278 | 1,729 | 6,957 | 0.0757 | 0.1104 | 20.18 | 0.0403 | 0.712 | 0.823 | True | 0.01061 | 0.0776 | 4.0 | 6912 | 29 | {'4': 216} |
| terrain | sensalloc_feature_mean4 | 7,332 | 2,441 | 7,010 | 0.0090 | 0.0420 | 8.50 | 0.0000 | 0.940 | 0.964 | False | 0.00904 | 0.0743 | 4.0 | 6912 | 82 | {'2': 139, '4': 4, '6': 17, '8': 46, '10': 10} |
| terrain | sensalloc_sensitivity_mean4 | 7,323 | 2,138 | 7,002 | 0.0105 | 0.0354 | 11.44 | 0.0081 | 0.820 | 0.881 | False | 0.00934 | 0.0775 | 4.0 | 6912 | 74 | {'2': 70, '4': 76, '6': 70} |
| terrain | sensalloc_error_budget_mean4 | 6,273 | 1,811 | 5,937 | 0.0504 | 0.1106 | 16.83 | 0.0161 | 0.765 | 0.847 | False | 0.00821 | 0.0706 | 3.3796296296296298 | 5840 | 81 | {'2': 94, '4': 95, '6': 27} |
| terrain | sensalloc_uniform_mean5 | 9,006 | 2,939 | 8,685 | 0.0140 | 0.0710 | 13.49 | 0.0000 | 0.886 | 0.932 | False | 0.01195 | 0.0818 | 5.0 | 8640 | 29 | {'5': 216} |
| terrain | sensalloc_feature_mean5 | 9,038 | 3,128 | 8,716 | 0.0121 | 0.0748 | 7.84 | 0.0000 | 0.953 | 0.972 | False | 0.01087 | 0.0822 | 5.0 | 8640 | 60 | {'2': 117, '4': 22, '6': 2, '8': 2, '10': 73} |
| terrain | sensalloc_sensitivity_mean5 | 9,027 | 2,810 | 8,706 | 0.0084 | 0.0276 | 9.47 | 0.0000 | 0.915 | 0.948 | False | 0.01276 | 0.0828 | 5.0 | 8640 | 50 | {'4': 111, '6': 102, '8': 3} |
| terrain | sensalloc_error_budget_mean5 | 6,273 | 1,811 | 5,937 | 0.0504 | 0.1106 | 16.83 | 0.0161 | 0.765 | 0.847 | False | 0.00830 | 0.0725 | 3.3796296296296298 | 5840 | 81 | {'2': 94, '4': 95, '6': 27} |
| terrain | sensalloc_uniform_mean6 | 10,735 | 4,064 | 10,413 | 0.0087 | 0.0354 | 9.52 | 0.0000 | 0.903 | 0.940 | False | 0.01298 | 0.0869 | 6.0 | 10368 | 29 | {'6': 216} |
| terrain | sensalloc_feature_mean6 | 10,776 | 4,287 | 10,453 | 0.0121 | 0.0748 | 7.84 | 0.0000 | 0.953 | 0.972 | False | 0.01299 | 0.0846 | 6.0 | 10368 | 69 | {'2': 96, '4': 12, '6': 2, '8': 8, '10': 98} |
| terrain | sensalloc_sensitivity_mean6 | 10,768 | 3,975 | 10,446 | 0.0094 | 0.0459 | 8.11 | 0.0000 | 0.946 | 0.968 | False | 0.01227 | 0.0860 | 6.0 | 10368 | 62 | {'4': 76, '6': 64, '8': 76} |
| terrain | sensalloc_error_budget_mean6 | 9,528 | 3,399 | 9,193 | 0.0083 | 0.0276 | 9.76 | 0.0000 | 0.966 | 0.980 | False | 0.01124 | 0.0810 | 5.268518518518518 | 9104 | 73 | {'4': 104, '6': 87, '8': 25} |
| terrain | sensalloc_uniform_mean7 | 12,463 | 6,097 | 12,141 | 0.0092 | 0.0441 | 8.54 | 0.0000 | 0.986 | 0.992 | True | 0.02636 | 0.1179 | 7.0 | 12096 | 29 | {'7': 216} |
| terrain | sensalloc_feature_mean7 | 12,506 | 5,489 | 12,183 | 0.0121 | 0.0748 | 7.84 | 0.0000 | 0.953 | 0.972 | False | 0.02107 | 0.1377 | 7.0 | 12096 | 71 | {'2': 47, '4': 26, '6': 25, '8': 8, '10': 110} |
| terrain | sensalloc_sensitivity_mean7 | 12,501 | 5,373 | 12,178 | 0.0092 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.01886 | 0.1100 | 7.0 | 12096 | 66 | {'4': 3, '6': 109, '8': 97, '10': 7} |
| terrain | sensalloc_error_budget_mean7 | 9,528 | 3,399 | 9,193 | 0.0083 | 0.0276 | 9.76 | 0.0000 | 0.966 | 0.980 | False | 0.01544 | 0.0954 | 5.268518518518518 | 9104 | 73 | {'4': 104, '6': 87, '8': 25} |
| sharp_box | sensalloc_uniform_mean4 | 7,280 | 1,501 | 6,957 | 0.0188 | 0.1035 | 12.71 | 0.0000 | 1.000 | 1.000 | True | 0.01300 | 0.0495 | 4.0 | 6912 | 29 | {'4': 216} |
| sharp_box | sensalloc_feature_mean4 | 7,301 | 1,547 | 6,977 | 0.0090 | 0.0289 | 11.31 | 0.0000 | 0.952 | 0.967 | True | 0.01300 | 0.0495 | 4.0 | 6912 | 49 | {'2': 152, '6': 8, '8': 24, '10': 32} |
| sharp_box | sensalloc_sensitivity_mean4 | 7,307 | 1,683 | 6,984 | 0.0182 | 0.1035 | 13.55 | 0.0000 | 1.000 | 1.000 | True | 0.01296 | 0.0495 | 4.0 | 6912 | 56 | {'2': 8, '4': 200, '6': 8} |
| sharp_box | sensalloc_error_budget_mean4 | 7,303 | 1,687 | 6,966 | 0.0182 | 0.1035 | 13.55 | 0.0000 | 1.000 | 1.000 | True | 0.01294 | 0.0492 | 3.990740740740741 | 6896 | 54 | {'2': 9, '4': 199, '6': 8} |
| sharp_box | sensalloc_uniform_mean5 | 9,008 | 2,301 | 8,685 | 0.0129 | 0.0340 | 10.28 | 0.0000 | 0.905 | 0.933 | True | 0.01082 | 0.0429 | 5.0 | 8640 | 29 | {'5': 216} |
| sharp_box | sensalloc_feature_mean5 | 9,035 | 1,973 | 8,711 | 0.0090 | 0.0288 | 11.19 | 0.0000 | 0.952 | 0.967 | True | 0.01169 | 0.0448 | 5.0 | 8640 | 55 | {'2': 116, '4': 4, '6': 32, '10': 64} |
| sharp_box | sensalloc_sensitivity_mean5 | 9,027 | 2,081 | 8,704 | 0.0100 | 0.0307 | 11.18 | 0.0000 | 1.000 | 1.000 | True | 0.02089 | 0.0780 | 5.0 | 8640 | 48 | {'4': 108, '6': 108} |
| sharp_box | sensalloc_error_budget_mean5 | 7,303 | 1,687 | 6,966 | 0.0182 | 0.1035 | 13.55 | 0.0000 | 1.000 | 1.000 | True | 0.01801 | 0.0697 | 3.990740740740741 | 6896 | 54 | {'2': 9, '4': 199, '6': 8} |
| sharp_box | sensalloc_uniform_mean6 | 10,737 | 2,404 | 10,413 | 0.0100 | 0.0307 | 11.18 | 0.0000 | 1.000 | 1.000 | True | 0.01648 | 0.0641 | 6.0 | 10368 | 29 | {'6': 216} |
| sharp_box | sensalloc_feature_mean6 | 10,782 | 2,323 | 10,457 | 0.0090 | 0.0288 | 11.19 | 0.0000 | 0.952 | 0.967 | True | 0.01280 | 0.0483 | 6.0 | 10368 | 73 | {'2': 49, '4': 71, '8': 23, '10': 73} |
| sharp_box | sensalloc_sensitivity_mean6 | 10,783 | 2,666 | 10,459 | 0.0098 | 0.0300 | 11.77 | 0.0000 | 0.988 | 0.992 | True | 0.01377 | 0.0497 | 6.0 | 10368 | 75 | {'4': 24, '6': 168, '8': 24} |
| sharp_box | sensalloc_error_budget_mean6 | 10,701 | 2,704 | 10,363 | 0.0098 | 0.0300 | 11.81 | 0.0000 | 0.988 | 0.992 | True | 0.01353 | 0.0497 | 5.944444444444445 | 10272 | 75 | {'4': 28, '6': 166, '8': 22} |
| sharp_box | sensalloc_uniform_mean7 | 12,465 | 3,229 | 12,141 | 0.0095 | 0.0301 | 11.42 | 0.0000 | 0.952 | 0.967 | True | 0.01525 | 0.0561 | 7.0 | 12096 | 29 | {'7': 216} |
| sharp_box | sensalloc_feature_mean7 | 12,493 | 2,724 | 12,168 | 0.0090 | 0.0288 | 11.19 | 0.0000 | 0.952 | 0.967 | True | 0.01498 | 0.0556 | 7.0 | 12096 | 56 | {'2': 8, '4': 68, '6': 44, '10': 96} |
| sharp_box | sensalloc_sensitivity_mean7 | 12,484 | 2,724 | 12,160 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.01525 | 0.0543 | 7.0 | 12096 | 48 | {'6': 108, '8': 108} |
| sharp_box | sensalloc_error_budget_mean7 | 10,701 | 2,704 | 10,363 | 0.0098 | 0.0300 | 11.81 | 0.0000 | 0.988 | 0.992 | True | 0.01310 | 0.0493 | 5.944444444444445 | 10272 | 75 | {'4': 28, '6': 166, '8': 22} |
| repeated_structures | sensalloc_uniform_mean4 | 7,291 | 3,018 | 6,958 | 0.0110 | 0.0203 | 22.23 | 0.0000 | 0.733 | 0.872 | False | 0.01507 | 0.0635 | 4.0 | 6912 | 30 | {'4': 216} |
| repeated_structures | sensalloc_feature_mean4 | 7,343 | 5,037 | 7,009 | 0.0055 | 0.0091 | 10.42 | 0.0000 | 0.939 | 0.979 | True | 0.01469 | 0.0598 | 4.0 | 6912 | 81 | {'2': 135, '4': 28, '6': 11, '8': 2, '10': 40} |
| repeated_structures | sensalloc_sensitivity_mean4 | 7,316 | 3,568 | 6,983 | 0.0059 | 0.0105 | 11.46 | 0.0000 | 0.939 | 0.979 | True | 0.01326 | 0.0524 | 4.0 | 6912 | 55 | {'2': 24, '4': 168, '6': 24} |
| repeated_structures | sensalloc_error_budget_mean4 | 6,840 | 3,383 | 6,492 | 0.0059 | 0.0105 | 11.46 | 0.0000 | 0.939 | 0.979 | True | 0.01243 | 0.0475 | 3.7037037037037037 | 6400 | 76 | {'2': 56, '4': 136, '6': 24} |
| repeated_structures | sensalloc_uniform_mean5 | 9,019 | 5,453 | 8,686 | 0.0066 | 0.0147 | 15.89 | 0.0000 | 0.909 | 0.968 | True | 0.01518 | 0.0570 | 5.0 | 8640 | 30 | {'5': 216} |
| repeated_structures | sensalloc_feature_mean5 | 9,081 | 6,667 | 8,747 | 0.0055 | 0.0091 | 10.42 | 0.0000 | 0.939 | 0.979 | True | 0.01522 | 0.0569 | 5.0 | 8640 | 91 | {'2': 100, '4': 28, '6': 23, '8': 10, '10': 55} |
| repeated_structures | sensalloc_sensitivity_mean5 | 9,048 | 5,185 | 8,715 | 0.0054 | 0.0092 | 10.73 | 0.0000 | 0.970 | 0.989 | True | 0.01504 | 0.0565 | 5.0 | 8640 | 59 | {'4': 122, '6': 80, '8': 14} |
| repeated_structures | sensalloc_error_budget_mean5 | 6,840 | 3,383 | 6,492 | 0.0059 | 0.0105 | 11.46 | 0.0000 | 0.939 | 0.979 | True | 0.01246 | 0.0475 | 3.7037037037037037 | 6400 | 76 | {'2': 56, '4': 136, '6': 24} |
| repeated_structures | sensalloc_uniform_mean6 | 10,748 | 6,483 | 10,414 | 0.0059 | 0.0105 | 11.46 | 0.0000 | 0.939 | 0.979 | True | 0.01322 | 0.0508 | 6.0 | 10368 | 30 | {'6': 216} |
| repeated_structures | sensalloc_feature_mean6 | 10,814 | 8,309 | 10,479 | 0.0055 | 0.0091 | 10.42 | 0.0000 | 0.939 | 0.979 | True | 0.01222 | 0.0512 | 6.0 | 10368 | 95 | {'2': 38, '4': 84, '6': 6, '8': 16, '10': 72} |
| repeated_structures | sensalloc_sensitivity_mean6 | 10,790 | 7,032 | 10,456 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.01996 | 0.0556 | 6.0 | 10368 | 72 | {'4': 33, '6': 150, '8': 33} |
| repeated_structures | sensalloc_error_budget_mean6 | 10,006 | 6,311 | 9,659 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.02420 | 0.0884 | 5.537037037037037 | 9568 | 75 | {'4': 74, '6': 118, '8': 24} |
| repeated_structures | sensalloc_uniform_mean7 | 12,476 | 9,814 | 12,142 | 0.0058 | 0.0108 | 10.98 | 0.0000 | 0.939 | 0.979 | True | 0.01794 | 0.0581 | 7.0 | 12096 | 30 | {'7': 216} |
| repeated_structures | sensalloc_feature_mean7 | 12,543 | 10,194 | 12,208 | 0.0055 | 0.0091 | 10.42 | 0.0000 | 0.939 | 0.979 | True | 0.01700 | 0.0590 | 7.0 | 12096 | 96 | {'2': 6, '4': 73, '6': 36, '8': 9, '10': 92} |
| repeated_structures | sensalloc_sensitivity_mean7 | 12,506 | 9,060 | 12,171 | 0.0055 | 0.0091 | 10.34 | 0.0000 | 0.939 | 0.979 | True | 0.01619 | 0.0608 | 7.0 | 12096 | 59 | {'6': 122, '8': 80, '10': 14} |
| repeated_structures | sensalloc_error_budget_mean7 | 10,006 | 6,311 | 9,659 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.01198 | 0.0490 | 5.537037037037037 | 9568 | 75 | {'4': 74, '6': 118, '8': 24} |
| thin_concavity | sensalloc_uniform_mean4 | 7,285 | 1,031 | 6,957 | 0.0125 | 0.0277 | 17.92 | 0.0000 | 0.973 | 0.985 | True | 0.00974 | 0.0432 | 4.0 | 6912 | 29 | {'4': 216} |
| thin_concavity | sensalloc_feature_mean4 | 7,338 | 1,433 | 7,009 | 0.0081 | 0.0216 | 13.16 | 0.0000 | 0.946 | 0.971 | True | 0.00947 | 0.0415 | 4.0 | 6912 | 81 | {'2': 144, '4': 10, '6': 14, '8': 14, '10': 34} |
| thin_concavity | sensalloc_sensitivity_mean4 | 7,290 | 1,127 | 6,962 | 0.0086 | 0.0241 | 13.02 | 0.0000 | 0.946 | 0.971 | True | 0.00974 | 0.0473 | 4.0 | 6912 | 34 | {'2': 72, '4': 72, '6': 72} |
| thin_concavity | sensalloc_error_budget_mean4 | 6,724 | 1,101 | 6,381 | 0.0089 | 0.0174 | 16.38 | 0.0000 | 0.946 | 0.971 | True | 0.00951 | 0.0387 | 3.6481481481481484 | 6304 | 61 | {'2': 72, '4': 110, '6': 34} |
| thin_concavity | sensalloc_uniform_mean5 | 9,013 | 1,342 | 8,685 | 0.0095 | 0.0298 | 13.39 | 0.0000 | 0.946 | 0.971 | True | 0.01143 | 0.0468 | 5.0 | 8640 | 29 | {'5': 216} |
| thin_concavity | sensalloc_feature_mean5 | 9,042 | 1,359 | 8,713 | 0.0081 | 0.0210 | 13.08 | 0.0000 | 0.946 | 0.971 | True | 0.02270 | 0.0674 | 5.0 | 8640 | 57 | {'2': 108, '4': 36, '10': 72} |
| thin_concavity | sensalloc_sensitivity_mean5 | 9,038 | 1,390 | 8,710 | 0.0086 | 0.0241 | 13.18 | 0.0000 | 0.946 | 0.971 | True | 0.01824 | 0.0841 | 5.0 | 8640 | 54 | {'4': 110, '6': 104, '8': 2} |
| thin_concavity | sensalloc_error_budget_mean5 | 6,724 | 1,101 | 6,381 | 0.0089 | 0.0174 | 16.38 | 0.0000 | 0.946 | 0.971 | True | 0.01500 | 0.0618 | 3.6481481481481484 | 6304 | 61 | {'2': 72, '4': 110, '6': 34} |
| thin_concavity | sensalloc_uniform_mean6 | 10,742 | 1,452 | 10,413 | 0.0086 | 0.0241 | 13.02 | 0.0000 | 0.946 | 0.971 | True | 0.01712 | 0.0658 | 6.0 | 10368 | 29 | {'6': 216} |
| thin_concavity | sensalloc_feature_mean6 | 10,748 | 1,478 | 10,418 | 0.0081 | 0.0210 | 13.08 | 0.0000 | 0.946 | 0.971 | True | 0.01740 | 0.0664 | 6.0 | 10368 | 34 | {'2': 72, '6': 72, '10': 72} |
| thin_concavity | sensalloc_sensitivity_mean6 | 10,747 | 1,468 | 10,418 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.01741 | 0.0673 | 6.0 | 10368 | 34 | {'4': 72, '6': 72, '8': 72} |
| thin_concavity | sensalloc_error_budget_mean6 | 9,990 | 1,568 | 9,648 | 0.0087 | 0.0241 | 13.52 | 0.0000 | 0.946 | 0.971 | True | 0.01623 | 0.0628 | 5.537037037037037 | 9568 | 64 | {'4': 72, '6': 122, '8': 22} |
| thin_concavity | sensalloc_uniform_mean7 | 12,470 | 1,936 | 12,141 | 0.0074 | 0.0199 | 13.36 | 0.0000 | 0.946 | 0.971 | True | 0.01393 | 0.0570 | 7.0 | 12096 | 29 | {'7': 216} |
| thin_concavity | sensalloc_feature_mean7 | 12,503 | 1,896 | 12,173 | 0.0081 | 0.0210 | 13.08 | 0.0000 | 0.946 | 0.971 | True | 0.01392 | 0.0552 | 7.0 | 12096 | 61 | {'2': 56, '4': 16, '8': 52, '10': 92} |
| thin_concavity | sensalloc_sensitivity_mean7 | 12,500 | 1,847 | 12,170 | 0.0084 | 0.0216 | 12.95 | 0.0000 | 0.946 | 0.971 | True | 0.02877 | 0.1028 | 7.0 | 12096 | 58 | {'6': 112, '8': 100, '10': 4} |
| thin_concavity | sensalloc_error_budget_mean7 | 9,990 | 1,568 | 9,648 | 0.0087 | 0.0241 | 13.52 | 0.0000 | 0.946 | 0.971 | True | 0.02452 | 0.0985 | 5.537037037037037 | 9568 | 64 | {'4': 72, '6': 122, '8': 22} |
| hollow_shell | sensalloc_uniform_mean4 | 7,283 | 2,951 | 6,957 | 0.0086 | 0.0211 | 19.73 | 0.0000 | 0.860 | 0.906 | True | 0.01286 | 0.0474 | 4.0 | 6912 | 29 | {'4': 216} |
| hollow_shell | sensalloc_feature_mean4 | 7,340 | 3,560 | 7,014 | 0.0018 | 0.0050 | 4.42 | 0.0000 | 1.000 | 1.000 | True | 0.01287 | 0.0475 | 4.0 | 6912 | 86 | {'2': 80, '4': 60, '6': 72, '8': 4} |
| hollow_shell | sensalloc_sensitivity_mean4 | 7,305 | 3,125 | 6,979 | 0.0086 | 0.0211 | 19.26 | 0.0000 | 0.860 | 0.906 | True | 0.01292 | 0.0478 | 4.0 | 6912 | 51 | {'2': 8, '4': 200, '6': 8} |
| hollow_shell | sensalloc_error_budget_mean4 | 7,301 | 3,139 | 6,961 | 0.0086 | 0.0211 | 19.26 | 0.0000 | 0.860 | 0.906 | True | 0.01295 | 0.0477 | 3.990740740740741 | 6896 | 49 | {'2': 8, '4': 201, '6': 7} |
| hollow_shell | sensalloc_uniform_mean5 | 9,011 | 4,986 | 8,685 | 0.0028 | 0.0060 | 7.04 | 0.0000 | 1.000 | 1.000 | True | 0.01487 | 0.0544 | 5.0 | 8640 | 29 | {'5': 216} |
| hollow_shell | sensalloc_feature_mean5 | 9,078 | 4,068 | 8,751 | 0.0013 | 0.0022 | 2.15 | 0.0000 | 1.000 | 1.000 | True | 0.01486 | 0.0545 | 5.0 | 8640 | 95 | {'2': 80, '4': 48, '6': 1, '8': 74, '10': 13} |
| hollow_shell | sensalloc_sensitivity_mean5 | 9,046 | 4,287 | 8,720 | 0.0018 | 0.0050 | 4.34 | 0.0000 | 1.000 | 1.000 | True | 0.01182 | 0.0418 | 5.0 | 8640 | 64 | {'4': 108, '6': 108} |
| hollow_shell | sensalloc_error_budget_mean5 | 7,301 | 3,139 | 6,961 | 0.0086 | 0.0211 | 19.26 | 0.0000 | 0.860 | 0.906 | True | 0.01097 | 0.0376 | 3.990740740740741 | 6896 | 49 | {'2': 8, '4': 201, '6': 7} |
| hollow_shell | sensalloc_uniform_mean6 | 10,740 | 4,609 | 10,413 | 0.0018 | 0.0050 | 4.34 | 0.0000 | 1.000 | 1.000 | True | 0.04392 | 0.1416 | 6.0 | 10368 | 29 | {'6': 216} |
| hollow_shell | sensalloc_feature_mean6 | 10,804 | 4,746 | 10,476 | 0.0014 | 0.0022 | 2.21 | 0.0000 | 1.000 | 1.000 | True | 0.01718 | 0.0656 | 6.0 | 10368 | 92 | {'2': 80, '6': 48, '8': 16, '10': 72} |
| hollow_shell | sensalloc_sensitivity_mean6 | 10,762 | 4,774 | 10,435 | 0.0018 | 0.0050 | 4.35 | 0.0000 | 1.000 | 1.000 | True | 0.01701 | 0.0615 | 6.0 | 10368 | 51 | {'4': 8, '6': 200, '8': 8} |
| hollow_shell | sensalloc_error_budget_mean6 | 10,726 | 4,775 | 10,385 | 0.0018 | 0.0050 | 4.34 | 0.0000 | 1.000 | 1.000 | True | 0.01699 | 0.0614 | 5.972222222222222 | 10320 | 49 | {'4': 8, '6': 203, '8': 5} |
| hollow_shell | sensalloc_uniform_mean7 | 12,468 | 6,373 | 12,141 | 0.0015 | 0.0027 | 2.88 | 0.0000 | 1.000 | 1.000 | True | 0.01917 | 0.0689 | 7.0 | 12096 | 29 | {'7': 216} |
| hollow_shell | sensalloc_feature_mean7 | 12,530 | 5,257 | 12,202 | 0.0014 | 0.0022 | 2.20 | 0.0000 | 1.000 | 1.000 | True | 0.01908 | 0.0692 | 7.0 | 12096 | 90 | {'2': 56, '4': 24, '8': 28, '10': 108} |
| hollow_shell | sensalloc_sensitivity_mean7 | 12,503 | 5,605 | 12,176 | 0.0013 | 0.0021 | 2.15 | 0.0000 | 1.000 | 1.000 | True | 0.01755 | 0.0678 | 7.0 | 12096 | 64 | {'6': 108, '8': 108} |
| hollow_shell | sensalloc_error_budget_mean7 | 10,726 | 4,775 | 10,385 | 0.0018 | 0.0050 | 4.34 | 0.0000 | 1.000 | 1.000 | True | 0.01229 | 0.0448 | 5.972222222222222 | 10320 | 49 | {'4': 8, '6': 203, '8': 5} |
| curved_ripple | sensalloc_uniform_mean4 | 7,284 | 2,946 | 6,957 | 0.0677 | 0.4977 | 30.33 | 0.0073 | 0.893 | 0.845 | True | 0.01775 | 0.0581 | 4.0 | 6912 | 29 | {'4': 216} |
| curved_ripple | sensalloc_feature_mean4 | 7,348 | 3,682 | 7,021 | 0.0084 | 0.0343 | 12.98 | 0.0000 | 0.973 | 0.965 | True | 0.01902 | 0.0712 | 4.0 | 6912 | 93 | {'2': 121, '4': 24, '6': 21, '8': 50} |
| curved_ripple | sensalloc_sensitivity_mean4 | 7,325 | 3,429 | 6,998 | 0.0674 | 0.4977 | 26.19 | 0.0073 | 0.910 | 0.873 | True | 0.01855 | 0.0683 | 4.0 | 6912 | 70 | {'2': 26, '4': 164, '6': 26} |
| curved_ripple | sensalloc_error_budget_mean4 | 7,195 | 3,352 | 6,853 | 0.0676 | 0.4977 | 26.73 | 0.0073 | 0.913 | 0.877 | True | 0.01365 | 0.0466 | 3.9166666666666665 | 6768 | 69 | {'2': 30, '4': 165, '6': 21} |
| curved_ripple | sensalloc_uniform_mean5 | 9,012 | 4,621 | 8,685 | 0.0092 | 0.0269 | 20.05 | 0.0000 | 0.943 | 0.923 | True | 0.01514 | 0.0557 | 5.0 | 8640 | 29 | {'5': 216} |
| curved_ripple | sensalloc_feature_mean5 | 9,076 | 4,811 | 8,748 | 0.0086 | 0.0361 | 12.99 | 0.0000 | 0.979 | 0.972 | True | 0.01509 | 0.0555 | 5.0 | 8640 | 92 | {'2': 104, '4': 30, '6': 11, '8': 12, '10': 59} |
| curved_ripple | sensalloc_sensitivity_mean5 | 9,043 | 4,529 | 8,716 | 0.0096 | 0.0386 | 14.42 | 0.0000 | 0.968 | 0.958 | True | 0.01514 | 0.0556 | 5.0 | 8640 | 60 | {'4': 108, '6': 108} |
| curved_ripple | sensalloc_error_budget_mean5 | 7,195 | 3,352 | 6,853 | 0.0676 | 0.4977 | 26.73 | 0.0073 | 0.913 | 0.877 | True | 0.01291 | 0.0478 | 3.9166666666666665 | 6768 | 69 | {'2': 30, '4': 165, '6': 21} |
| curved_ripple | sensalloc_uniform_mean6 | 10,741 | 5,512 | 10,413 | 0.0096 | 0.0386 | 14.42 | 0.0000 | 0.968 | 0.958 | True | 0.01262 | 0.0464 | 6.0 | 10368 | 29 | {'6': 216} |
| curved_ripple | sensalloc_feature_mean6 | 10,800 | 5,836 | 10,471 | 0.0086 | 0.0361 | 12.98 | 0.0000 | 0.979 | 0.972 | True | 0.01256 | 0.0470 | 6.0 | 10368 | 87 | {'2': 70, '4': 34, '6': 20, '8': 10, '10': 82} |
| curved_ripple | sensalloc_sensitivity_mean6 | 10,797 | 5,926 | 10,469 | 0.0089 | 0.0343 | 13.54 | 0.0000 | 0.971 | 0.961 | True | 0.01256 | 0.0454 | 6.0 | 10368 | 85 | {'4': 44, '6': 128, '8': 44} |
| curved_ripple | sensalloc_error_budget_mean6 | 10,500 | 5,756 | 10,158 | 0.0091 | 0.0343 | 14.19 | 0.0000 | 0.960 | 0.947 | True | 0.01231 | 0.0445 | 5.824074074074074 | 10064 | 78 | {'4': 45, '6': 145, '8': 26} |
| curved_ripple | sensalloc_uniform_mean7 | 12,469 | 7,230 | 12,141 | 0.0085 | 0.0339 | 13.47 | 0.0000 | 0.973 | 0.965 | True | 0.01679 | 0.0560 | 7.0 | 12096 | 29 | {'7': 216} |
| curved_ripple | sensalloc_feature_mean7 | 12,531 | 7,047 | 12,202 | 0.0086 | 0.0361 | 12.98 | 0.0000 | 0.979 | 0.972 | True | 0.01551 | 0.0608 | 7.0 | 12096 | 90 | {'2': 48, '4': 26, '6': 20, '8': 14, '10': 108} |
| curved_ripple | sensalloc_sensitivity_mean7 | 12,500 | 6,781 | 12,172 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.01512 | 0.0548 | 7.0 | 12096 | 60 | {'6': 108, '8': 108} |
| curved_ripple | sensalloc_error_budget_mean7 | 10,500 | 5,756 | 10,158 | 0.0091 | 0.0343 | 14.19 | 0.0000 | 0.960 | 0.947 | True | 0.01274 | 0.0641 | 5.824074074074074 | 10064 | 78 | {'4': 45, '6': 145, '8': 26} |
| rabbit | sensalloc_uniform_mean4 | 7,277 | 3,183 | 6,957 | 0.0742 | 0.5448 | 25.29 | 0.0000 | 0.884 | 0.906 | True | 0.01152 | 0.0410 | 4.0 | 6912 | 29 | {'4': 216} |
| rabbit | sensalloc_feature_mean4 | 7,356 | 5,076 | 7,035 | 0.0064 | 0.0251 | 12.62 | 0.0000 | 0.927 | 0.941 | True | 0.01338 | 0.0422 | 4.0 | 6912 | 107 | {'2': 116, '4': 31, '6': 24, '8': 43, '10': 2} |
| rabbit | sensalloc_sensitivity_mean4 | 7,328 | 3,801 | 7,008 | 0.0741 | 0.5448 | 22.80 | 0.0000 | 0.891 | 0.912 | True | 0.01140 | 0.0428 | 4.0 | 6912 | 80 | {'2': 25, '4': 166, '6': 25} |
| rabbit | sensalloc_error_budget_mean4 | 7,158 | 3,537 | 6,823 | 0.0742 | 0.5448 | 22.67 | 0.0000 | 0.884 | 0.906 | True | 0.01174 | 0.0405 | 3.8981481481481484 | 6736 | 71 | {'2': 27, '4': 173, '6': 16} |
| rabbit | sensalloc_uniform_mean5 | 9,005 | 5,985 | 8,685 | 0.0106 | 0.0269 | 17.37 | 0.0000 | 0.919 | 0.935 | False | 0.01179 | 0.0614 | 5.0 | 8640 | 29 | {'5': 216} |
| rabbit | sensalloc_feature_mean5 | 9,084 | 7,371 | 8,763 | 0.0066 | 0.0251 | 11.89 | 0.0000 | 0.938 | 0.950 | True | 0.02533 | 0.0866 | 5.0 | 8640 | 107 | {'2': 106, '4': 28, '6': 13, '8': 6, '10': 63} |
| rabbit | sensalloc_sensitivity_mean5 | 9,049 | 5,804 | 8,729 | 0.0060 | 0.0195 | 15.06 | 0.0000 | 0.925 | 0.938 | False | 0.01746 | 0.0665 | 5.0 | 8640 | 73 | {'4': 108, '6': 108} |
| rabbit | sensalloc_error_budget_mean5 | 7,158 | 3,537 | 6,823 | 0.0742 | 0.5448 | 22.67 | 0.0000 | 0.884 | 0.906 | True | 0.01288 | 0.0496 | 3.8981481481481484 | 6736 | 71 | {'2': 27, '4': 173, '6': 16} |
| rabbit | sensalloc_uniform_mean6 | 10,734 | 7,635 | 10,413 | 0.0060 | 0.0195 | 15.06 | 0.0000 | 0.925 | 0.938 | False | 0.01717 | 0.0632 | 6.0 | 10368 | 29 | {'6': 216} |
| rabbit | sensalloc_feature_mean6 | 10,816 | 9,245 | 10,494 | 0.0066 | 0.0251 | 11.88 | 0.0000 | 0.938 | 0.950 | True | 0.01723 | 0.0636 | 6.0 | 10368 | 110 | {'2': 74, '4': 32, '6': 12, '8': 16, '10': 82} |
| rabbit | sensalloc_sensitivity_mean6 | 10,800 | 8,095 | 10,479 | 0.0060 | 0.0192 | 13.77 | 0.0000 | 0.939 | 0.950 | False | 0.01724 | 0.0636 | 6.0 | 10368 | 95 | {'4': 36, '6': 144, '8': 36} |
| rabbit | sensalloc_error_budget_mean6 | 10,504 | 7,654 | 10,169 | 0.0061 | 0.0192 | 14.35 | 0.0000 | 0.928 | 0.941 | False | 0.01678 | 0.0618 | 5.824074074074074 | 10064 | 89 | {'4': 42, '6': 151, '8': 23} |
| rabbit | sensalloc_uniform_mean7 | 12,462 | 11,351 | 12,141 | 0.0068 | 0.0249 | 12.62 | 0.0000 | 0.938 | 0.950 | True | 0.01382 | 0.0518 | 7.0 | 12096 | 29 | {'7': 216} |
| rabbit | sensalloc_feature_mean7 | 12,544 | 11,205 | 12,222 | 0.0066 | 0.0251 | 11.88 | 0.0000 | 0.938 | 0.950 | True | 0.02946 | 0.0791 | 7.0 | 12096 | 110 | {'2': 49, '4': 26, '6': 17, '8': 16, '10': 108} |
| rabbit | sensalloc_sensitivity_mean7 | 12,506 | 10,053 | 12,185 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.02738 | 0.1051 | 7.0 | 12096 | 73 | {'6': 108, '8': 108} |
| rabbit | sensalloc_error_budget_mean7 | 10,504 | 7,654 | 10,169 | 0.0061 | 0.0192 | 14.35 | 0.0000 | 0.928 | 0.941 | False | 0.01526 | 0.0613 | 5.824074074074074 | 10064 | 89 | {'4': 42, '6': 151, '8': 23} |
| parametric_wave | sensalloc_uniform_mean4 | 7,286 | 3,465 | 6,957 | 0.0092 | 0.0387 | 23.81 | 0.0000 | 0.919 | 0.904 | True | 0.00997 | 0.0378 | 4.0 | 6912 | 29 | {'4': 216} |
| parametric_wave | sensalloc_feature_mean4 | 7,349 | 4,034 | 7,019 | 0.0036 | 0.0119 | 5.77 | 0.0000 | 0.988 | 0.986 | True | 0.01044 | 0.0387 | 4.0 | 6912 | 91 | {'2': 141, '4': 19, '8': 27, '10': 29} |
| parametric_wave | sensalloc_sensitivity_mean4 | 7,339 | 4,115 | 7,010 | 0.0059 | 0.0208 | 11.39 | 0.0074 | 0.958 | 0.952 | True | 0.01026 | 0.0397 | 4.0 | 6912 | 82 | {'2': 46, '4': 124, '6': 46} |
| parametric_wave | sensalloc_error_budget_mean4 | 7,065 | 3,836 | 6,721 | 0.0074 | 0.0208 | 15.55 | 0.0074 | 0.954 | 0.947 | True | 0.00963 | 0.0374 | 3.8333333333333335 | 6624 | 81 | {'2': 54, '4': 126, '6': 36} |
| parametric_wave | sensalloc_uniform_mean5 | 9,014 | 6,303 | 8,685 | 0.0069 | 0.0170 | 11.63 | 0.0000 | 1.000 | 1.000 | True | 0.01236 | 0.0453 | 5.0 | 8640 | 29 | {'5': 216} |
| parametric_wave | sensalloc_feature_mean5 | 9,082 | 4,813 | 8,752 | 0.0036 | 0.0119 | 5.65 | 0.0000 | 0.983 | 0.981 | True | 0.01268 | 0.0458 | 5.0 | 8640 | 96 | {'2': 104, '4': 28, '6': 12, '8': 16, '10': 56} |
| parametric_wave | sensalloc_sensitivity_mean5 | 9,059 | 5,464 | 8,730 | 0.0043 | 0.0147 | 7.94 | 0.0000 | 0.983 | 0.981 | True | 0.01187 | 0.0435 | 5.0 | 8640 | 74 | {'4': 108, '6': 108} |
| parametric_wave | sensalloc_error_budget_mean5 | 7,065 | 3,836 | 6,721 | 0.0074 | 0.0208 | 15.55 | 0.0074 | 0.954 | 0.947 | True | 0.00906 | 0.0360 | 3.8333333333333335 | 6624 | 81 | {'2': 54, '4': 126, '6': 36} |
| parametric_wave | sensalloc_uniform_mean6 | 10,743 | 7,150 | 10,413 | 0.0043 | 0.0147 | 7.94 | 0.0000 | 0.983 | 0.981 | True | 0.02548 | 0.1022 | 6.0 | 10368 | 29 | {'6': 216} |
| parametric_wave | sensalloc_feature_mean6 | 10,807 | 6,136 | 10,476 | 0.0036 | 0.0119 | 5.65 | 0.0000 | 0.983 | 0.981 | True | 0.01316 | 0.0559 | 6.0 | 10368 | 92 | {'2': 60, '4': 52, '6': 12, '8': 12, '10': 80} |
| parametric_wave | sensalloc_sensitivity_mean6 | 10,774 | 6,847 | 10,444 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.01325 | 0.0484 | 6.0 | 10368 | 60 | {'4': 56, '6': 104, '8': 56} |
| parametric_wave | sensalloc_error_budget_mean6 | 10,298 | 6,681 | 9,955 | 0.0037 | 0.0111 | 6.84 | 0.0000 | 0.983 | 0.981 | True | 0.01333 | 0.0485 | 5.703703703703703 | 9856 | 83 | {'4': 68, '6': 112, '8': 36} |
| parametric_wave | sensalloc_uniform_mean7 | 12,471 | 10,617 | 12,141 | 0.0038 | 0.0128 | 6.26 | 0.0000 | 0.983 | 0.981 | True | 0.01466 | 0.0565 | 7.0 | 12096 | 29 | {'7': 216} |
| parametric_wave | sensalloc_feature_mean7 | 12,541 | 7,398 | 12,210 | 0.0036 | 0.0119 | 5.65 | 0.0000 | 0.983 | 0.981 | True | 0.01484 | 0.0547 | 7.0 | 12096 | 98 | {'2': 32, '4': 44, '6': 28, '8': 8, '10': 104} |
| parametric_wave | sensalloc_sensitivity_mean7 | 12,516 | 8,237 | 12,186 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.01770 | 0.0560 | 7.0 | 12096 | 74 | {'6': 108, '8': 108} |
| parametric_wave | sensalloc_error_budget_mean7 | 10,298 | 6,681 | 9,955 | 0.0037 | 0.0111 | 6.84 | 0.0000 | 0.983 | 0.981 | True | 0.01645 | 0.0561 | 5.703703703703703 | 9856 | 83 | {'4': 68, '6': 112, '8': 36} |
| mixed_smooth_sharp | sensalloc_uniform_mean4 | 7,289 | 2,742 | 6,957 | 0.1224 | 0.3251 | 23.22 | 0.0000 | 0.500 | 0.610 | True | 0.00966 | 0.0381 | 4.0 | 6912 | 29 | {'4': 216} |
| mixed_smooth_sharp | sensalloc_feature_mean4 | 7,342 | 3,318 | 7,009 | 0.0209 | 0.0729 | 15.14 | 0.0000 | 1.000 | 1.000 | True | 0.00933 | 0.0371 | 4.0 | 6912 | 81 | {'2': 124, '4': 48, '6': 4, '10': 40} |
| mixed_smooth_sharp | sensalloc_sensitivity_mean4 | 7,325 | 3,221 | 6,993 | 0.0178 | 0.0603 | 15.73 | 0.0000 | 0.968 | 0.974 | True | 0.01103 | 0.0546 | 4.0 | 6912 | 65 | {'2': 36, '4': 144, '6': 36} |
| mixed_smooth_sharp | sensalloc_error_budget_mean4 | 6,940 | 3,038 | 6,594 | 0.0197 | 0.0721 | 15.70 | 0.0000 | 0.968 | 0.974 | True | 0.01063 | 0.0409 | 3.759259259259259 | 6496 | 82 | {'2': 54, '4': 134, '6': 28} |
| mixed_smooth_sharp | sensalloc_uniform_mean5 | 9,017 | 5,042 | 8,685 | 0.0562 | 0.2047 | 21.18 | 0.0000 | 0.867 | 0.896 | True | 0.01162 | 0.0444 | 5.0 | 8640 | 29 | {'5': 216} |
| mixed_smooth_sharp | sensalloc_feature_mean5 | 9,068 | 4,396 | 8,735 | 0.0209 | 0.0729 | 15.14 | 0.0000 | 1.000 | 1.000 | True | 0.01176 | 0.0437 | 5.0 | 8640 | 79 | {'2': 110, '4': 10, '6': 30, '8': 10, '10': 56} |
| mixed_smooth_sharp | sensalloc_sensitivity_mean5 | 9,040 | 4,367 | 8,708 | 0.0177 | 0.0603 | 15.51 | 0.0000 | 1.000 | 1.000 | True | 0.01207 | 0.0448 | 5.0 | 8640 | 52 | {'4': 112, '6': 100, '8': 4} |
| mixed_smooth_sharp | sensalloc_error_budget_mean5 | 6,940 | 3,038 | 6,594 | 0.0197 | 0.0721 | 15.70 | 0.0000 | 0.968 | 0.974 | True | 0.01165 | 0.0447 | 3.759259259259259 | 6496 | 82 | {'2': 54, '4': 134, '6': 28} |
| mixed_smooth_sharp | sensalloc_uniform_mean6 | 10,746 | 5,465 | 10,413 | 0.0178 | 0.0603 | 15.73 | 0.0000 | 0.968 | 0.974 | True | 0.01302 | 0.0486 | 6.0 | 10368 | 29 | {'6': 216} |
| mixed_smooth_sharp | sensalloc_feature_mean6 | 10,814 | 5,561 | 10,480 | 0.0209 | 0.0729 | 15.14 | 0.0000 | 1.000 | 1.000 | True | 0.01326 | 0.0586 | 6.0 | 10368 | 96 | {'2': 66, '4': 50, '6': 4, '8': 10, '10': 86} |
| mixed_smooth_sharp | sensalloc_sensitivity_mean6 | 10,795 | 5,693 | 10,462 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.01258 | 0.0495 | 6.0 | 10368 | 78 | {'4': 40, '6': 136, '8': 40} |
| mixed_smooth_sharp | sensalloc_error_budget_mean6 | 10,154 | 5,285 | 9,809 | 0.0193 | 0.0664 | 15.23 | 0.0000 | 1.000 | 1.000 | True | 0.01210 | 0.0447 | 5.62037037037037 | 9712 | 81 | {'4': 76, '6': 105, '8': 35} |
| mixed_smooth_sharp | sensalloc_uniform_mean7 | 12,474 | 8,840 | 12,141 | 0.0163 | 0.0554 | 15.30 | 0.0000 | 1.000 | 1.000 | True | 0.01359 | 0.0506 | 7.0 | 12096 | 29 | {'7': 216} |
| mixed_smooth_sharp | sensalloc_feature_mean7 | 12,545 | 6,830 | 12,211 | 0.0209 | 0.0729 | 15.14 | 0.0000 | 1.000 | 1.000 | True | 0.01688 | 0.0580 | 7.0 | 12096 | 99 | {'2': 16, '4': 68, '6': 24, '8': 8, '10': 100} |
| mixed_smooth_sharp | sensalloc_sensitivity_mean7 | 12,498 | 6,661 | 12,164 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.01607 | 0.0582 | 7.0 | 12096 | 52 | {'6': 112, '8': 100, '10': 4} |
| mixed_smooth_sharp | sensalloc_error_budget_mean7 | 10,154 | 5,285 | 9,809 | 0.0193 | 0.0664 | 15.23 | 0.0000 | 1.000 | 1.000 | True | 0.01155 | 0.0431 | 5.62037037037037 | 9712 | 81 | {'4': 76, '6': 105, '8': 35} |

| shape | Pearson proxy vs perturbation | Spearman | mean actual delta RMS |
| --- | --- | --- | --- |
| sphere | 0.598 | 0.474 | 1.815e-04 |
| torus | 0.721 | 0.283 | 1.478e-04 |
| mechanical_assembly | 0.756 | 0.223 | 1.262e-04 |
| aircraft_assembly | 0.745 | 0.390 | 1.298e-04 |
| repeated_architecture | 0.320 | 0.143 | 1.369e-04 |
| terrain | 0.669 | 0.260 | 8.529e-05 |
| sharp_box | 0.732 | 0.470 | 1.032e-04 |
| repeated_structures | 0.918 | 0.065 | 1.371e-04 |
| thin_concavity | 0.702 | 0.148 | 9.404e-05 |
| hollow_shell | 0.328 | 0.267 | 9.511e-05 |
| curved_ripple | 0.694 | 0.516 | 2.494e-04 |
| rabbit | 0.491 | 0.097 | 1.790e-04 |
| parametric_wave | 0.702 | 0.342 | 2.090e-04 |
| mixed_smooth_sharp | 0.747 | 0.233 | 1.365e-04 |

| shape | base RMS | q_offset_0.5lsb | q_offset_1.0lsb | scale_bits_16 | scale_bits_12 | scale_bits_8 |
| --- | --- | --- | --- | --- | --- | --- |
| sphere | 0.0030 | 0.006374 | 0.014296 | -2.464e-05 | -2.464e-05 | 0.003449 |
| torus | 0.0031 | 0.005792 | 0.012111 | -1.959e-05 | -1.959e-05 | -8.738e-04 |
| mechanical_assembly | 0.0118 | 0.005027 | 0.011021 | -1.083e-05 | -1.083e-05 | -6.648e-04 |
| aircraft_assembly | 0.0269 | 0.009368 | 0.019906 | -1.813e-05 | -1.813e-05 | -0.001151 |
| repeated_architecture | 0.0091 | 0.001886 | 0.004417 | -4.878e-06 | -4.878e-06 | -2.889e-04 |
| terrain | 0.0087 | 0.008990 | 0.022432 | -2.971e-06 | -2.971e-06 | -1.405e-05 |
| sharp_box | 0.0100 | 0.004075 | 0.009203 | -1.334e-05 | -1.334e-05 | -7.539e-04 |
| repeated_structures | 0.0059 | 0.007459 | 0.015119 | -2.064e-05 | -2.064e-05 | -0.001305 |
| thin_concavity | 0.0086 | 0.005515 | 0.011547 | -6.524e-06 | -6.524e-06 | -4.167e-04 |
| hollow_shell | 0.0018 | 0.003896 | 0.009163 | 1.062e-07 | 1.062e-07 | 2.369e-04 |
| curved_ripple | 0.0096 | 0.003491 | 0.009870 | -8.091e-06 | -8.091e-06 | 0.001084 |
| rabbit | 0.0060 | 0.006929 | 0.015430 | -3.093e-05 | -3.093e-05 | -5.031e-04 |
| parametric_wave | 0.0043 | 0.005933 | 0.013310 | -2.698e-05 | -2.698e-05 | 4.413e-04 |
| mixed_smooth_sharp | 0.0178 | 0.008946 | 0.019294 | -4.213e-05 | -4.213e-05 | -0.002416 |

| target bits | uniform B | uniform RMS | feature B | feature RMS | sensitivity B | sensitivity RMS | error-budget B | error-budget RMS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean4 | 2,484 | 0.0334 | 3,185 | 0.0088 | 2,854 | 0.0202 | 2,715 | 0.0233 |
| mean5 | 4,185 | 0.0130 | 4,028 | 0.0089 | 3,841 | 0.0090 | 2,715 | 0.0233 |
| mean6 | 4,688 | 0.0090 | 4,884 | 0.0088 | 4,856 | 0.0087 | 4,628 | 0.0088 |
| mean7 | 6,809 | 0.0083 | 5,847 | 0.0088 | 5,825 | 0.0085 | 4,628 | 0.0088 |

## 9. E7 — Predictive residual coding

8-bit global quantized grids coded with none/delta_x/delta_y/delta_z/delta_linear predictors and zlib/Huffman/arithmetic/context-Huffman entropy coders, plus sparse residual thresholds on the best spatial predictor. Residual zero fraction, lag-1 autocorrelation, residual entropy, actual serialized container bytes and full geometry metrics are measured on every shape.

| shape | method | raw B | zlib B | payload B | RMS | max | normal° | sign err | IoU | thin recall | topo exact | decode s | encode s | zero frac | symbols |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | res_none_zlib | 3,014 | 2,796 | 2,692 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 5.852e-04 | 0.0020 | 0.0005787037037037202 | 13824 |
| sphere | res_none_huffman | 12,820 | 5,177 | 12,491 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.02022 | 0.0190 | 0.0005787037037037202 | 13824 |
| sphere | res_none_arithmetic | 12,819 | 12,682 | 12,484 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.05742 | 0.0479 | 0.0005787037037037202 | 13824 |
| sphere | res_none_context_huffman | 12,875 | 6,156 | 12,530 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.02465 | 0.0239 | 0.0005787037037037202 | 13824 |
| sphere | res_delta_x_zlib | 3,534 | 3,412 | 3,206 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 5.675e-04 | 0.0022 | 0.04166666666666663 | 13824 |
| sphere | res_delta_x_huffman | 9,347 | 5,426 | 9,013 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.01385 | 0.0153 | 0.04166666666666663 | 13824 |
| sphere | res_delta_x_arithmetic | 9,326 | 8,887 | 8,986 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.04486 | 0.0370 | 0.04166666666666663 | 13824 |
| sphere | res_delta_x_context_huffman | 7,589 | 4,974 | 7,239 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.01587 | 0.0167 | 0.04166666666666663 | 13824 |
| sphere | res_delta_linear_zlib | 2,180 | 2,029 | 1,842 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 5.490e-04 | 0.0021 | 0.0434751157407407 | 13824 |
| sphere | res_delta_linear_huffman | 8,743 | 4,093 | 8,399 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.01370 | 0.0137 | 0.0434751157407407 | 13824 |
| sphere | res_delta_linear_arithmetic | 8,709 | 8,615 | 8,359 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.04358 | 0.0352 | 0.0434751157407407 | 13824 |
| sphere | res_delta_linear_context_huffman | 7,782 | 5,238 | 7,422 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.01621 | 0.0174 | 0.0434751157407407 | 13824 |
| sphere | res_delta_y_zlib | 3,335 | 3,252 | 3,007 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 6.354e-04 | 0.0024 | 0.04166666666666663 | 13824 |
| sphere | res_delta_z_zlib | 1,988 | 1,819 | 1,660 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 5.822e-04 | 0.0020 | 0.04166666666666663 | 13824 |
| sphere | res_delta_linear_zlib_sparse1 | 3,829 | 2,208 | 3,491 | 0.0037 | 0.0110 | 3.22 | 0.0000 | 1.000 | 1.000 | True | 5.126e-04 | 0.0019 | 0.0434751157407407 | 12597 |
| sphere | res_delta_linear_zlib_sparse2 | 3,698 | 2,098 | 3,360 | 0.0142 | 0.0358 | 5.22 | 0.0000 | 0.986 | 0.972 | True | 5.423e-04 | 0.0019 | 0.0434751157407407 | 11589 |
| sphere | res_delta_linear_zlib_sparse3 | 3,653 | 2,052 | 3,315 | 0.0270 | 0.0607 | 8.40 | 0.0149 | 0.913 | 0.833 | True | 4.815e-04 | 0.0019 | 0.0434751157407407 | 10775 |
| sphere | res_delta_linear_huffman_sparse1 | 9,487 | 4,292 | 9,143 | 0.0037 | 0.0110 | 3.22 | 0.0000 | 1.000 | 1.000 | True | 0.01247 | 0.0128 | 0.0434751157407407 | 12597 |
| torus | res_none_zlib | 2,898 | 2,765 | 2,577 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 6.856e-04 | 0.0023 | 0.0011574074074074403 | 13824 |
| torus | res_none_huffman | 13,903 | 5,538 | 13,575 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.02309 | 0.0220 | 0.0011574074074074403 | 13824 |
| torus | res_none_arithmetic | 13,880 | 13,681 | 13,546 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.06310 | 0.0523 | 0.0011574074074074403 | 13824 |
| torus | res_none_context_huffman | 13,874 | 6,524 | 13,530 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.02749 | 0.0255 | 0.0011574074074074403 | 13824 |
| torus | res_delta_x_zlib | 4,261 | 4,123 | 3,934 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 6.911e-04 | 0.0028 | 0.09606481481481477 | 13824 |
| torus | res_delta_x_huffman | 9,713 | 6,480 | 9,380 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.01558 | 0.0166 | 0.09606481481481477 | 13824 |
| torus | res_delta_x_arithmetic | 9,697 | 9,272 | 9,358 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.04978 | 0.0458 | 0.09606481481481477 | 13824 |
| torus | res_delta_x_context_huffman | 7,665 | 6,247 | 7,316 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.01839 | 0.0179 | 0.09606481481481477 | 13824 |
| torus | res_delta_linear_zlib | 2,286 | 2,183 | 1,949 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 5.638e-04 | 0.0020 | 0.0473813657407407 | 13824 |
| torus | res_delta_linear_huffman | 8,808 | 5,326 | 8,465 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.01451 | 0.0149 | 0.0473813657407407 | 13824 |
| torus | res_delta_linear_arithmetic | 8,792 | 8,683 | 8,443 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.04338 | 0.0352 | 0.0473813657407407 | 13824 |
| torus | res_delta_linear_context_huffman | 7,746 | 5,423 | 7,387 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.01585 | 0.0164 | 0.0473813657407407 | 13824 |
| torus | res_delta_y_zlib | 3,878 | 3,817 | 3,551 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 5.973e-04 | 0.0023 | 0.09606481481481477 | 13824 |
| torus | res_delta_z_zlib | 2,111 | 2,004 | 1,784 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 6.143e-04 | 0.0020 | 0.04166666666666663 | 13824 |
| torus | res_delta_linear_zlib_sparse1 | 3,934 | 2,274 | 3,597 | 0.0043 | 0.0109 | 5.34 | 0.0000 | 0.826 | 0.875 | True | 5.373e-04 | 0.0020 | 0.0473813657407407 | 13069 |
| torus | res_delta_linear_zlib_sparse2 | 3,923 | 2,281 | 3,586 | 0.0166 | 0.0339 | 7.45 | 0.0073 | 0.696 | 0.781 | True | 5.885e-04 | 0.0021 | 0.0473813657407407 | 12795 |
| torus | res_delta_linear_zlib_sparse3 | 3,864 | 2,223 | 3,527 | 0.0211 | 0.0361 | 9.84 | 0.0146 | 0.696 | 0.781 | True | 5.502e-04 | 0.0019 | 0.0473813657407407 | 12539 |
| torus | res_delta_linear_huffman_sparse1 | 9,943 | 4,578 | 9,600 | 0.0043 | 0.0109 | 5.34 | 0.0000 | 0.826 | 0.875 | True | 0.01218 | 0.0129 | 0.0473813657407407 | 13069 |
| mechanical_assembly | res_none_zlib | 3,344 | 3,156 | 3,009 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 6.666e-04 | 0.0023 | 0.0002893518518518601 | 13824 |
| mechanical_assembly | res_none_huffman | 13,801 | 7,612 | 13,459 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.02105 | 0.0210 | 0.0002893518518518601 | 13824 |
| mechanical_assembly | res_none_arithmetic | 13,775 | 13,606 | 13,427 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.06081 | 0.0495 | 0.0002893518518518601 | 13824 |
| mechanical_assembly | res_none_context_huffman | 13,709 | 7,965 | 13,351 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.02530 | 0.0253 | 0.0002893518518518601 | 13824 |
| mechanical_assembly | res_delta_x_zlib | 3,897 | 3,728 | 3,556 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 5.838e-04 | 0.0021 | 0.4134837962962963 | 13824 |
| mechanical_assembly | res_delta_x_huffman | 8,069 | 6,066 | 7,722 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.01181 | 0.0130 | 0.4134837962962963 | 13824 |
| mechanical_assembly | res_delta_x_arithmetic | 8,022 | 7,736 | 7,669 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.03915 | 0.0300 | 0.4134837962962963 | 13824 |
| mechanical_assembly | res_delta_x_context_huffman | 6,677 | 5,634 | 6,314 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.01331 | 0.0154 | 0.4134837962962963 | 13824 |
| mechanical_assembly | res_delta_linear_zlib | 2,798 | 2,699 | 2,447 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 5.082e-04 | 0.0018 | 0.04947916666666663 | 13824 |
| mechanical_assembly | res_delta_linear_huffman | 9,163 | 5,792 | 8,806 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.01342 | 0.0138 | 0.04947916666666663 | 13824 |
| mechanical_assembly | res_delta_linear_arithmetic | 9,133 | 9,065 | 8,770 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.04412 | 0.0349 | 0.04947916666666663 | 13824 |
| mechanical_assembly | res_delta_linear_context_huffman | 8,179 | 6,204 | 7,806 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.01593 | 0.0162 | 0.04947916666666663 | 13824 |
| mechanical_assembly | res_delta_y_zlib | 3,573 | 3,483 | 3,232 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 5.383e-04 | 0.0018 | 0.29166666666666663 | 13824 |
| mechanical_assembly | res_delta_z_zlib | 2,571 | 2,415 | 2,230 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 5.017e-04 | 0.0018 | 0.04918981481481477 | 13824 |
| mechanical_assembly | res_delta_linear_zlib_sparse1 | 4,400 | 2,802 | 4,049 | 0.0346 | 0.1133 | 18.28 | 0.1029 | 0.331 | 0.587 | False | 4.640e-04 | 0.0018 | 0.04947916666666663 | 12810 |
| mechanical_assembly | res_delta_linear_zlib_sparse2 | 4,369 | 2,802 | 4,018 | 11.8245 | 13.4940 | 82.01 | 0.1912 | 0.000 | 0.511 | False | 4.557e-04 | 0.0017 | 0.04947916666666663 | 12648 |
| mechanical_assembly | res_delta_linear_zlib_sparse3 | 4,334 | 2,783 | 3,983 | 12.2300 | 13.4940 | 109.32 | 0.1691 | 0.010 | 0.482 | False | 4.629e-04 | 0.0017 | 0.04947916666666663 | 12386 |
| mechanical_assembly | res_delta_linear_huffman_sparse1 | 10,076 | 6,137 | 9,719 | 0.0346 | 0.1133 | 18.28 | 0.1029 | 0.331 | 0.587 | False | 0.03976 | 0.0408 | 0.04947916666666663 | 12810 |
| aircraft_assembly | res_none_zlib | 8,404 | 8,228 | 8,071 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.00188 | 0.0073 | 0.00376157407407407 | 13824 |
| aircraft_assembly | res_none_huffman | 14,199 | 12,325 | 13,859 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.02193 | 0.0207 | 0.00376157407407407 | 13824 |
| aircraft_assembly | res_none_arithmetic | 14,153 | 14,011 | 13,807 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.06017 | 0.0505 | 0.00376157407407407 | 13824 |
| aircraft_assembly | res_none_context_huffman | 14,185 | 12,372 | 13,829 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.02633 | 0.0252 | 0.00376157407407407 | 13824 |
| aircraft_assembly | res_delta_x_zlib | 5,488 | 5,420 | 5,149 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 5.997e-04 | 0.0026 | 0.18880208333333337 | 13824 |
| aircraft_assembly | res_delta_x_huffman | 9,306 | 7,664 | 8,961 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.01419 | 0.0142 | 0.18880208333333337 | 13824 |
| aircraft_assembly | res_delta_x_arithmetic | 9,278 | 9,065 | 8,927 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.04502 | 0.0349 | 0.18880208333333337 | 13824 |
| aircraft_assembly | res_delta_x_context_huffman | 7,515 | 6,811 | 7,154 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.01526 | 0.0162 | 0.18880208333333337 | 13824 |
| aircraft_assembly | res_delta_linear_zlib | 5,993 | 5,911 | 5,644 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 5.547e-04 | 0.0025 | 0.02727141203703709 | 13824 |
| aircraft_assembly | res_delta_linear_huffman | 9,027 | 7,945 | 8,672 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.01378 | 0.0141 | 0.02727141203703709 | 13824 |
| aircraft_assembly | res_delta_linear_arithmetic | 9,011 | 8,919 | 8,650 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.04514 | 0.0348 | 0.02727141203703709 | 13824 |
| aircraft_assembly | res_delta_linear_context_huffman | 8,632 | 7,813 | 8,261 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.01719 | 0.0176 | 0.02727141203703709 | 13824 |
| aircraft_assembly | res_delta_y_zlib | 8,361 | 8,295 | 8,022 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 6.168e-04 | 0.0027 | 0.0873842592592593 | 13824 |
| aircraft_assembly | res_delta_z_zlib | 5,768 | 5,581 | 5,429 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 5.880e-04 | 0.0025 | 0.02654803240740744 | 13824 |
| aircraft_assembly | res_delta_linear_zlib_sparse1 | 7,509 | 6,044 | 7,160 | 13.1510 | 15.0076 | 109.22 | 0.1328 | 0.000 | 0.735 | False | 5.624e-04 | 0.0025 | 0.02727141203703709 | 13228 |
| aircraft_assembly | res_delta_linear_zlib_sparse2 | 7,387 | 5,971 | 7,038 | 12.9971 | 15.0076 | 92.76 | 0.1328 | 0.031 | 0.790 | False | 5.554e-04 | 0.0025 | 0.02727141203703709 | 13035 |
| aircraft_assembly | res_delta_linear_zlib_sparse3 | 7,247 | 5,890 | 6,898 | 14.3249 | 15.0076 | 137.45 | 0.1562 | 0.000 | 0.769 | False | 5.335e-04 | 0.0025 | 0.02727141203703709 | 12784 |
| aircraft_assembly | res_delta_linear_huffman_sparse1 | 10,212 | 7,809 | 9,857 | 13.1510 | 15.0076 | 109.22 | 0.1328 | 0.000 | 0.735 | False | 0.01266 | 0.0129 | 0.02727141203703709 | 13228 |
| repeated_architecture | res_none_zlib | 2,079 | 1,970 | 1,742 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 5.345e-04 | 0.0020 | 0.00318287037037035 | 13824 |
| repeated_architecture | res_none_huffman | 12,434 | 5,407 | 12,090 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.01949 | 0.0191 | 0.00318287037037035 | 13824 |
| repeated_architecture | res_none_arithmetic | 12,416 | 12,293 | 12,066 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.05607 | 0.0447 | 0.00318287037037035 | 13824 |
| repeated_architecture | res_none_context_huffman | 11,904 | 5,268 | 11,544 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.07319 | 0.0573 | 0.00318287037037035 | 13824 |
| repeated_architecture | res_delta_x_zlib | 3,179 | 3,002 | 2,836 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.00178 | 0.0063 | 0.40162037037037035 | 13824 |
| repeated_architecture | res_delta_x_huffman | 9,014 | 5,324 | 8,665 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.04372 | 0.0449 | 0.40162037037037035 | 13824 |
| repeated_architecture | res_delta_x_arithmetic | 8,964 | 8,720 | 8,609 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.04454 | 0.0342 | 0.40162037037037035 | 13824 |
| repeated_architecture | res_delta_x_context_huffman | 8,134 | 5,896 | 7,769 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.01620 | 0.0172 | 0.40162037037037035 | 13824 |
| repeated_architecture | res_delta_linear_zlib | 2,265 | 2,154 | 1,912 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.00108 | 0.0032 | 0.3003472222222222 | 13824 |
| repeated_architecture | res_delta_linear_huffman | 8,792 | 4,595 | 8,433 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.01323 | 0.0137 | 0.3003472222222222 | 13824 |
| repeated_architecture | res_delta_linear_arithmetic | 8,767 | 8,648 | 8,402 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.04160 | 0.0328 | 0.3003472222222222 | 13824 |
| repeated_architecture | res_delta_linear_context_huffman | 7,926 | 4,856 | 7,551 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.01602 | 0.0157 | 0.3003472222222222 | 13824 |
| repeated_architecture | res_delta_y_zlib | 2,740 | 2,677 | 2,397 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 5.025e-04 | 0.0018 | 0.5078125 | 13824 |
| repeated_architecture | res_delta_z_zlib | 2,107 | 1,989 | 1,764 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 5.206e-04 | 0.0022 | 0.3003472222222222 | 13824 |
| repeated_architecture | res_delta_linear_zlib_sparse1 | 3,748 | 2,178 | 3,395 | 4.9648 | 6.2799 | 160.75 | 0.3051 | 0.000 | 0.461 | False | 4.264e-04 | 0.0017 | 0.3003472222222222 | 9540 |
| repeated_architecture | res_delta_linear_zlib_sparse2 | 3,735 | 2,227 | 3,382 | 6.2799 | 6.2799 | — | 0.1780 | 0.000 | 0.509 | False | 4.857e-04 | 0.0020 | 0.3003472222222222 | 9348 |
| repeated_architecture | res_delta_linear_zlib_sparse3 | 3,715 | 2,214 | 3,362 | 6.1095 | 6.2799 | 122.06 | 0.1864 | 0.000 | 0.496 | False | 4.050e-04 | 0.0016 | 0.3003472222222222 | 9252 |
| repeated_architecture | res_delta_linear_huffman_sparse1 | 8,869 | 4,615 | 8,510 | 4.9648 | 6.2799 | 160.75 | 0.3051 | 0.000 | 0.461 | False | 0.01003 | 0.0105 | 0.3003472222222222 | 9540 |
| terrain | res_none_zlib | 7,047 | 6,949 | 6,724 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 5.897e-04 | 0.0021 | 0.0028935185185184897 | 13824 |
| terrain | res_none_huffman | 14,373 | 9,934 | 14,043 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.02740 | 0.0225 | 0.0028935185185184897 | 13824 |
| terrain | res_none_arithmetic | 14,342 | 14,188 | 14,006 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.06421 | 0.0938 | 0.0028935185185184897 | 13824 |
| terrain | res_none_context_huffman | 13,735 | 9,895 | 13,389 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.02693 | 0.0252 | 0.0028935185185184897 | 13824 |
| terrain | res_delta_x_zlib | 4,542 | 4,491 | 4,213 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 6.018e-04 | 0.0022 | 0.5380497685185186 | 13824 |
| terrain | res_delta_x_huffman | 6,303 | 4,827 | 5,968 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.00950 | 0.0114 | 0.5380497685185186 | 13824 |
| terrain | res_delta_x_arithmetic | 6,290 | 5,939 | 5,949 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.03326 | 0.0243 | 0.5380497685185186 | 13824 |
| terrain | res_delta_x_context_huffman | 5,304 | 4,342 | 4,953 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.01107 | 0.0134 | 0.5380497685185186 | 13824 |
| terrain | res_delta_linear_zlib | 4,975 | 4,877 | 4,636 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 6.182e-04 | 0.0027 | 0.5219907407407407 | 13824 |
| terrain | res_delta_linear_huffman | 5,746 | 5,100 | 5,401 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.00821 | 0.0100 | 0.5219907407407407 | 13824 |
| terrain | res_delta_linear_arithmetic | 5,729 | 5,645 | 5,378 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.04988 | 0.0283 | 0.5219907407407407 | 13824 |
| terrain | res_delta_linear_context_huffman | 5,705 | 5,194 | 5,344 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.01368 | 0.0193 | 0.5219907407407407 | 13824 |
| terrain | res_delta_y_zlib | 3,773 | 3,718 | 3,444 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 5.774e-04 | 0.0024 | 0.00687210648148151 | 13824 |
| terrain | res_delta_z_zlib | 5,101 | 5,004 | 4,772 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 9.707e-04 | 0.0030 | 0.5193865740740741 | 13824 |
| terrain | res_delta_linear_zlib_sparse1 | 4,987 | 4,248 | 4,648 | 19.8413 | 19.8413 | — | 0.2016 | 0.000 | 0.533 | False | 3.222e-04 | 0.0018 | 0.5219907407407407 | 4870 |
| terrain | res_delta_linear_zlib_sparse2 | 4,258 | 3,505 | 3,919 | 19.8413 | 19.8413 | — | 0.2016 | 0.000 | 0.533 | False | 2.706e-04 | 0.0015 | 0.5219907407407407 | 3493 |
| terrain | res_delta_linear_zlib_sparse3 | 3,626 | 2,686 | 3,287 | 19.8413 | 19.8413 | — | 0.2016 | 0.000 | 0.533 | False | 2.204e-04 | 0.0014 | 0.5219907407407407 | 2313 |
| terrain | res_delta_linear_huffman_sparse1 | 4,852 | 3,997 | 4,507 | 19.8413 | 19.8413 | — | 0.2016 | 0.000 | 0.533 | False | 0.00413 | 0.0053 | 0.5219907407407407 | 4870 |
| sharp_box | res_none_zlib | 2,111 | 1,993 | 1,786 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 6.091e-04 | 0.0020 | 0.0005787037037037202 | 13824 |
| sharp_box | res_none_huffman | 12,780 | 3,710 | 12,448 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.02111 | 0.0199 | 0.0005787037037037202 | 13824 |
| sharp_box | res_none_arithmetic | 12,761 | 12,616 | 12,423 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.06049 | 0.0490 | 0.0005787037037037202 | 13824 |
| sharp_box | res_none_context_huffman | 12,676 | 4,298 | 12,328 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.02447 | 0.0244 | 0.0005787037037037202 | 13824 |
| sharp_box | res_delta_x_zlib | 2,098 | 2,029 | 1,767 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 7.615e-04 | 0.0026 | 0.502025462962963 | 13824 |
| sharp_box | res_delta_x_huffman | 7,201 | 3,221 | 6,864 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.02252 | 0.0195 | 0.502025462962963 | 13824 |
| sharp_box | res_delta_x_arithmetic | 7,208 | 6,512 | 6,865 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.05061 | 0.0879 | 0.502025462962963 | 13824 |
| sharp_box | res_delta_x_context_huffman | 5,644 | 3,575 | 5,291 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.01280 | 0.0143 | 0.502025462962963 | 13824 |
| sharp_box | res_delta_linear_zlib | 1,711 | 1,591 | 1,370 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 5.373e-04 | 0.0019 | 0.28884548611111116 | 13824 |
| sharp_box | res_delta_linear_huffman | 8,051 | 3,550 | 7,704 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.01287 | 0.0133 | 0.28884548611111116 | 13824 |
| sharp_box | res_delta_linear_arithmetic | 8,027 | 7,918 | 7,674 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.04009 | 0.0319 | 0.28884548611111116 | 13824 |
| sharp_box | res_delta_linear_context_huffman | 6,519 | 3,735 | 6,156 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.01464 | 0.0153 | 0.28884548611111116 | 13824 |
| sharp_box | res_delta_y_zlib | 2,147 | 2,071 | 1,816 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 5.285e-04 | 0.0018 | 0.34490740740740744 | 13824 |
| sharp_box | res_delta_z_zlib | 1,723 | 1,632 | 1,392 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 4.790e-04 | 0.0017 | 0.27228009259259256 | 13824 |
| sharp_box | res_delta_linear_zlib_sparse1 | 3,229 | 1,547 | 2,888 | 0.0116 | 0.0338 | 11.11 | 0.0000 | 0.952 | 0.967 | True | 3.944e-04 | 0.0015 | 0.28884548611111116 | 9323 |
| sharp_box | res_delta_linear_zlib_sparse2 | 3,172 | 1,489 | 2,831 | 0.0188 | 0.0427 | 11.18 | 0.0000 | 0.905 | 0.933 | True | 3.586e-04 | 0.0015 | 0.28884548611111116 | 8941 |
| sharp_box | res_delta_linear_zlib_sparse3 | 3,129 | 1,437 | 2,788 | 0.0387 | 0.0722 | 11.17 | 0.0625 | 0.762 | 0.833 | True | 3.723e-04 | 0.0015 | 0.28884548611111116 | 8779 |
| sharp_box | res_delta_linear_huffman_sparse1 | 7,834 | 3,244 | 7,487 | 0.0116 | 0.0338 | 11.11 | 0.0000 | 0.952 | 0.967 | True | 0.00888 | 0.0093 | 0.28884548611111116 | 9323 |
| repeated_structures | res_none_zlib | 11,642 | 11,535 | 11,306 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 6.477e-04 | 0.0025 | 7.233796296290951e-05 | 13824 |
| repeated_structures | res_none_huffman | 14,076 | 13,113 | 13,734 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.02166 | 0.0199 | 7.233796296290951e-05 | 13824 |
| repeated_structures | res_none_arithmetic | 14,047 | 13,903 | 13,699 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.05954 | 0.0486 | 7.233796296290951e-05 | 13824 |
| repeated_structures | res_none_context_huffman | 14,169 | 13,133 | 13,811 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.04751 | 0.0335 | 7.233796296290951e-05 | 13824 |
| repeated_structures | res_delta_x_zlib | 6,313 | 6,263 | 5,972 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.00169 | 0.0075 | 0.08232060185185186 | 13824 |
| repeated_structures | res_delta_x_huffman | 8,994 | 6,995 | 8,647 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.01363 | 0.0177 | 0.08232060185185186 | 13824 |
| repeated_structures | res_delta_x_arithmetic | 8,955 | 8,781 | 8,602 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.04261 | 0.0333 | 0.08232060185185186 | 13824 |
| repeated_structures | res_delta_x_context_huffman | 7,131 | 6,267 | 6,768 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.01400 | 0.0152 | 0.08232060185185186 | 13824 |
| repeated_structures | res_delta_linear_zlib | 6,248 | 6,152 | 5,897 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 5.030e-04 | 0.0023 | 0.02119502314814814 | 13824 |
| repeated_structures | res_delta_linear_huffman | 9,006 | 7,410 | 8,649 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.01283 | 0.0130 | 0.02119502314814814 | 13824 |
| repeated_structures | res_delta_linear_arithmetic | 8,969 | 8,909 | 8,606 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.04696 | 0.0330 | 0.02119502314814814 | 13824 |
| repeated_structures | res_delta_linear_context_huffman | 8,461 | 7,199 | 8,088 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.01633 | 0.0164 | 0.02119502314814814 | 13824 |
| repeated_structures | res_delta_y_zlib | 6,493 | 6,412 | 6,152 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 5.894e-04 | 0.0026 | 0.02068865740740744 | 13824 |
| repeated_structures | res_delta_z_zlib | 6,468 | 6,384 | 6,127 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 5.337e-04 | 0.0024 | 0.01953125 | 13824 |
| repeated_structures | res_delta_linear_zlib_sparse1 | 7,658 | 6,182 | 7,307 | 0.0240 | 0.0588 | 16.23 | 0.0435 | 0.500 | 0.766 | False | 5.407e-04 | 0.0024 | 0.02119502314814814 | 13055 |
| repeated_structures | res_delta_linear_zlib_sparse2 | 7,397 | 5,985 | 7,046 | 0.0773 | 0.1929 | 20.28 | 0.0942 | 0.297 | 0.745 | False | 5.193e-04 | 0.0025 | 0.02119502314814814 | 12529 |
| repeated_structures | res_delta_linear_zlib_sparse3 | 7,047 | 5,685 | 6,696 | 11.3124 | 16.9306 | 114.68 | 0.1884 | 0.007 | 0.596 | False | 4.973e-04 | 0.0024 | 0.02119502314814814 | 11940 |
| repeated_structures | res_delta_linear_huffman_sparse1 | 10,045 | 7,139 | 9,688 | 0.0240 | 0.0588 | 16.23 | 0.0435 | 0.500 | 0.766 | False | 0.01220 | 0.0124 | 0.02119502314814814 | 13055 |
| thin_concavity | res_none_zlib | 1,500 | 1,418 | 1,170 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 5.805e-04 | 0.0020 | 0.0014467592592593004 | 13824 |
| thin_concavity | res_none_huffman | 11,639 | 2,795 | 11,302 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.01719 | 0.0173 | 0.0014467592592593004 | 13824 |
| thin_concavity | res_none_arithmetic | 11,609 | 11,503 | 11,266 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.08891 | 0.0449 | 0.0014467592592593004 | 13824 |
| thin_concavity | res_none_context_huffman | 11,422 | 3,073 | 11,069 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.02146 | 0.0424 | 0.0014467592592593004 | 13824 |
| thin_concavity | res_delta_x_zlib | 1,490 | 1,421 | 1,154 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 8.021e-04 | 0.0020 | 0.8009259259259259 | 13824 |
| thin_concavity | res_delta_x_huffman | 4,191 | 1,782 | 3,849 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.00566 | 0.0081 | 0.8009259259259259 | 13824 |
| thin_concavity | res_delta_x_arithmetic | 3,707 | 3,316 | 3,359 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.02294 | 0.0164 | 0.8009259259259259 | 13824 |
| thin_concavity | res_delta_x_context_huffman | 3,687 | 1,806 | 3,329 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.00884 | 0.0114 | 0.8009259259259259 | 13824 |
| thin_concavity | res_delta_linear_zlib | 1,308 | 1,206 | 963 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 5.107e-04 | 0.0019 | 0.068359375 | 13824 |
| thin_concavity | res_delta_linear_huffman | 6,923 | 2,495 | 6,571 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.01006 | 0.0113 | 0.068359375 | 13824 |
| thin_concavity | res_delta_linear_arithmetic | 6,921 | 6,831 | 6,563 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.03725 | 0.0278 | 0.068359375 | 13824 |
| thin_concavity | res_delta_linear_context_huffman | 6,423 | 2,601 | 6,055 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.02122 | 0.0312 | 0.068359375 | 13824 |
| thin_concavity | res_delta_y_zlib | 1,599 | 1,514 | 1,263 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 6.134e-04 | 0.0020 | 0.49045138888888884 | 13824 |
| thin_concavity | res_delta_z_zlib | 1,283 | 1,184 | 948 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 5.659e-04 | 0.0019 | 0.04456018518518523 | 13824 |
| thin_concavity | res_delta_linear_zlib_sparse1 | 3,028 | 1,284 | 2,682 | 0.0113 | 0.0251 | 13.33 | 0.0079 | 0.757 | 0.868 | True | 5.212e-04 | 0.0019 | 0.068359375 | 12865 |
| thin_concavity | res_delta_linear_zlib_sparse2 | 3,014 | 1,280 | 2,668 | 0.1261 | 0.2683 | 19.45 | 0.1032 | 0.000 | 0.456 | False | 5.187e-04 | 0.0019 | 0.068359375 | 12649 |
| thin_concavity | res_delta_linear_zlib_sparse3 | 2,993 | 1,244 | 2,647 | 0.0436 | 0.0888 | 14.77 | 0.0952 | 0.000 | 0.456 | False | 4.900e-04 | 0.0018 | 0.068359375 | 12521 |
| thin_concavity | res_delta_linear_huffman_sparse1 | 8,036 | 2,177 | 7,684 | 0.0113 | 0.0251 | 13.33 | 0.0079 | 0.757 | 0.868 | True | 0.01017 | 0.0115 | 0.068359375 | 12865 |
| hollow_shell | res_none_zlib | 3,027 | 2,826 | 2,699 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 5.928e-04 | 0.0020 | 0.00694444444444442 | 13824 |
| hollow_shell | res_none_huffman | 12,732 | 5,835 | 12,397 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.02152 | 0.0200 | 0.00694444444444442 | 13824 |
| hollow_shell | res_none_arithmetic | 12,736 | 12,598 | 12,395 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.06046 | 0.0496 | 0.00694444444444442 | 13824 |
| hollow_shell | res_none_context_huffman | 12,457 | 6,206 | 12,106 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.02268 | 0.0225 | 0.00694444444444442 | 13824 |
| hollow_shell | res_delta_x_zlib | 4,313 | 4,216 | 3,979 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 5.395e-04 | 0.0021 | 0.04166666666666663 | 13824 |
| hollow_shell | res_delta_x_huffman | 10,337 | 6,963 | 9,997 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.01533 | 0.0153 | 0.04166666666666663 | 13824 |
| hollow_shell | res_delta_x_arithmetic | 10,336 | 9,874 | 9,990 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.04907 | 0.0370 | 0.04166666666666663 | 13824 |
| hollow_shell | res_delta_x_context_huffman | 8,648 | 6,728 | 8,292 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.01676 | 0.0174 | 0.04166666666666663 | 13824 |
| hollow_shell | res_delta_linear_zlib | 2,363 | 2,233 | 2,019 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 5.177e-04 | 0.0017 | 0.0434751157407407 | 13824 |
| hollow_shell | res_delta_linear_huffman | 9,757 | 5,486 | 9,407 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.01497 | 0.0150 | 0.0434751157407407 | 13824 |
| hollow_shell | res_delta_linear_arithmetic | 9,746 | 9,625 | 9,390 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.04882 | 0.0367 | 0.0434751157407407 | 13824 |
| hollow_shell | res_delta_linear_context_huffman | 8,845 | 6,292 | 8,479 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.01781 | 0.0184 | 0.0434751157407407 | 13824 |
| hollow_shell | res_delta_y_zlib | 4,013 | 3,955 | 3,679 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 6.560e-04 | 0.0024 | 0.04166666666666663 | 13824 |
| hollow_shell | res_delta_z_zlib | 2,212 | 2,013 | 1,878 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 6.035e-04 | 0.0021 | 0.04166666666666663 | 13824 |
| hollow_shell | res_delta_linear_zlib_sparse1 | 4,034 | 2,426 | 3,690 | 0.0015 | 0.0029 | 2.23 | 0.0000 | 1.000 | 1.000 | True | 5.358e-04 | 0.0019 | 0.0434751157407407 | 12947 |
| hollow_shell | res_delta_linear_zlib_sparse2 | 3,968 | 2,373 | 3,624 | 0.0041 | 0.0141 | 3.20 | 0.0000 | 0.953 | 0.969 | True | 4.987e-04 | 0.0018 | 0.0434751157407407 | 12339 |
| hollow_shell | res_delta_linear_zlib_sparse3 | 3,908 | 2,328 | 3,564 | 0.0061 | 0.0141 | 4.88 | 0.0000 | 0.930 | 0.953 | True | 5.133e-04 | 0.0019 | 0.0434751157407407 | 11851 |
| hollow_shell | res_delta_linear_huffman_sparse1 | 10,761 | 4,917 | 10,410 | 0.0015 | 0.0029 | 2.23 | 0.0000 | 1.000 | 1.000 | True | 0.01464 | 0.0147 | 0.0434751157407407 | 12947 |
| curved_ripple | res_none_zlib | 7,584 | 7,530 | 7,255 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 6.517e-04 | 0.0023 | 0.00014467592592593004 | 13824 |
| curved_ripple | res_none_huffman | 13,738 | 13,156 | 13,402 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.02156 | 0.0205 | 0.00014467592592593004 | 13824 |
| curved_ripple | res_none_arithmetic | 13,722 | 13,561 | 13,380 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.05891 | 0.0499 | 0.00014467592592593004 | 13824 |
| curved_ripple | res_none_context_huffman | 13,807 | 13,210 | 13,455 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.03121 | 0.0296 | 0.00014467592592593004 | 13824 |
| curved_ripple | res_delta_x_zlib | 7,990 | 7,946 | 7,655 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 6.678e-04 | 0.0029 | 0.05946180555555558 | 13824 |
| curved_ripple | res_delta_x_huffman | 9,794 | 8,535 | 9,453 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.01618 | 0.0154 | 0.05946180555555558 | 13824 |
| curved_ripple | res_delta_x_arithmetic | 9,775 | 9,316 | 9,428 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.04706 | 0.0360 | 0.05946180555555558 | 13824 |
| curved_ripple | res_delta_x_context_huffman | 8,716 | 7,854 | 8,359 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.01770 | 0.0178 | 0.05946180555555558 | 13824 |
| curved_ripple | res_delta_linear_zlib | 4,800 | 4,740 | 4,455 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 5.026e-04 | 0.0021 | 0.02965856481481477 | 13824 |
| curved_ripple | res_delta_linear_huffman | 8,895 | 7,684 | 8,544 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.01277 | 0.0135 | 0.02965856481481477 | 13824 |
| curved_ripple | res_delta_linear_arithmetic | 8,890 | 8,819 | 8,533 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.04735 | 0.0341 | 0.02965856481481477 | 13824 |
| curved_ripple | res_delta_linear_context_huffman | 8,477 | 7,764 | 8,110 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.01767 | 0.0189 | 0.02965856481481477 | 13824 |
| curved_ripple | res_delta_y_zlib | 4,948 | 4,892 | 4,613 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 6.266e-04 | 0.0024 | 0.03081597222222221 | 13824 |
| curved_ripple | res_delta_z_zlib | 5,017 | 4,949 | 4,682 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 6.042e-04 | 0.0024 | 0.02821180555555558 | 13824 |
| curved_ripple | res_delta_linear_zlib_sparse1 | 6,101 | 4,725 | 5,756 | 0.1699 | 0.3184 | 20.13 | 0.1825 | 0.203 | 0.570 | True | 6.220e-04 | 0.0024 | 0.02965856481481477 | 12561 |
| curved_ripple | res_delta_linear_zlib_sparse2 | 5,778 | 4,463 | 5,433 | 14.3157 | 14.3157 | — | 0.2263 | 0.000 | 0.570 | False | 5.585e-04 | 0.0023 | 0.02965856481481477 | 11712 |
| curved_ripple | res_delta_linear_zlib_sparse3 | 5,457 | 4,178 | 5,112 | 14.3157 | 14.3157 | — | 0.2263 | 0.000 | 0.570 | False | 5.394e-04 | 0.0022 | 0.02965856481481477 | 10714 |
| curved_ripple | res_delta_linear_huffman_sparse1 | 9,627 | 7,264 | 9,276 | 0.1699 | 0.3184 | 20.13 | 0.1825 | 0.203 | 0.570 | True | 0.01323 | 0.0138 | 0.02965856481481477 | 12561 |
| rabbit | res_none_zlib | 13,380 | 13,322 | 13,057 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 7.342e-04 | 0.0029 | 0.00014467592592593004 | 13824 |
| rabbit | res_none_huffman | 13,856 | 13,200 | 13,527 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.02491 | 0.0218 | 0.00014467592592593004 | 13824 |
| rabbit | res_none_arithmetic | 13,838 | 13,686 | 13,503 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.06781 | 0.0590 | 0.00014467592592593004 | 13824 |
| rabbit | res_none_context_huffman | 13,939 | 13,219 | 13,594 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.03121 | 0.0280 | 0.00014467592592593004 | 13824 |
| rabbit | res_delta_x_zlib | 7,820 | 7,778 | 7,492 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 6.769e-04 | 0.0032 | 0.04803240740740744 | 13824 |
| rabbit | res_delta_x_huffman | 9,481 | 8,365 | 9,147 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.01593 | 0.0167 | 0.04803240740740744 | 13824 |
| rabbit | res_delta_x_arithmetic | 9,469 | 9,323 | 9,129 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.04954 | 0.0396 | 0.04803240740740744 | 13824 |
| rabbit | res_delta_x_context_huffman | 8,209 | 7,565 | 7,859 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.01796 | 0.0186 | 0.04803240740740744 | 13824 |
| rabbit | res_delta_linear_zlib | 8,510 | 8,455 | 8,172 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 6.396e-04 | 0.0032 | 0.02944155092592593 | 13824 |
| rabbit | res_delta_linear_huffman | 9,251 | 8,590 | 8,907 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.01521 | 0.0160 | 0.02944155092592593 | 13824 |
| rabbit | res_delta_linear_arithmetic | 9,232 | 9,131 | 8,882 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.04723 | 0.0370 | 0.02944155092592593 | 13824 |
| rabbit | res_delta_linear_context_huffman | 8,669 | 8,213 | 8,309 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.01754 | 0.0181 | 0.02944155092592593 | 13824 |
| rabbit | res_delta_y_zlib | 8,206 | 8,159 | 7,878 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 6.049e-04 | 0.0028 | 0.052734375 | 13824 |
| rabbit | res_delta_z_zlib | 8,717 | 8,662 | 8,389 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 6.024e-04 | 0.0030 | 0.02922453703703709 | 13824 |
| rabbit | res_delta_linear_zlib_sparse1 | 9,501 | 8,353 | 9,163 | 0.0229 | 0.0574 | 18.81 | 0.0315 | 0.781 | 0.815 | False | 6.692e-04 | 0.0032 | 0.02944155092592593 | 12648 |
| rabbit | res_delta_linear_zlib_sparse2 | 9,079 | 8,011 | 8,741 | 13.5176 | 15.6088 | 143.38 | 0.6535 | 6.793e-04 | 0.584 | False | 6.324e-04 | 0.0032 | 0.02944155092592593 | 12057 |
| rabbit | res_delta_linear_zlib_sparse3 | 8,614 | 7,664 | 8,276 | 15.6088 | 15.6088 | — | 0.3071 | 0.000 | 0.669 | False | 5.948e-04 | 0.0031 | 0.02944155092592593 | 11445 |
| rabbit | res_delta_linear_huffman_sparse1 | 10,018 | 8,368 | 9,674 | 0.0229 | 0.0574 | 18.81 | 0.0315 | 0.781 | 0.815 | False | 0.01369 | 0.0137 | 0.02944155092592593 | 12648 |
| parametric_wave | res_none_zlib | 5,448 | 5,383 | 5,117 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 7.090e-04 | 0.0024 | 0.0008680555555555802 | 13824 |
| parametric_wave | res_none_huffman | 13,878 | 11,305 | 13,540 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.02632 | 0.0244 | 0.0008680555555555802 | 13824 |
| parametric_wave | res_none_arithmetic | 13,866 | 13,651 | 13,522 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.06706 | 0.0591 | 0.0008680555555555802 | 13824 |
| parametric_wave | res_none_context_huffman | 13,913 | 11,458 | 13,559 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.02906 | 0.0283 | 0.0008680555555555802 | 13824 |
| parametric_wave | res_delta_x_zlib | 6,824 | 6,768 | 6,487 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 6.513e-04 | 0.0028 | 0.02300347222222221 | 13824 |
| parametric_wave | res_delta_x_huffman | 9,751 | 7,819 | 9,408 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.01690 | 0.0169 | 0.02300347222222221 | 13824 |
| parametric_wave | res_delta_x_arithmetic | 9,726 | 9,515 | 9,377 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.04963 | 0.0437 | 0.02300347222222221 | 13824 |
| parametric_wave | res_delta_x_context_huffman | 8,558 | 7,147 | 8,199 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.01765 | 0.0173 | 0.02300347222222221 | 13824 |
| parametric_wave | res_delta_linear_zlib | 4,195 | 4,118 | 3,848 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 5.531e-04 | 0.0022 | 0.02654803240740744 | 13824 |
| parametric_wave | res_delta_linear_huffman | 8,849 | 6,782 | 8,496 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.01434 | 0.0143 | 0.02654803240740744 | 13824 |
| parametric_wave | res_delta_linear_arithmetic | 8,812 | 8,747 | 8,453 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.04699 | 0.0360 | 0.02654803240740744 | 13824 |
| parametric_wave | res_delta_linear_context_huffman | 7,969 | 6,753 | 7,600 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.01739 | 0.0179 | 0.02654803240740744 | 13824 |
| parametric_wave | res_delta_y_zlib | 7,055 | 7,007 | 6,718 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 6.265e-04 | 0.0028 | 0.02300347222222221 | 13824 |
| parametric_wave | res_delta_z_zlib | 3,580 | 3,496 | 3,243 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 5.747e-04 | 0.0021 | 0.0248842592592593 | 13824 |
| parametric_wave | res_delta_linear_zlib_sparse1 | 5,672 | 4,431 | 5,325 | 0.3317 | 0.5744 | 19.54 | 0.1704 | 0.000 | 0.558 | False | 5.336e-04 | 0.0022 | 0.02654803240740744 | 12625 |
| parametric_wave | res_delta_linear_zlib_sparse2 | 5,400 | 4,256 | 5,053 | 14.6954 | 14.6954 | — | 0.1704 | 0.000 | 0.558 | False | 4.999e-04 | 0.0026 | 0.02654803240740744 | 11445 |
| parametric_wave | res_delta_linear_zlib_sparse3 | 5,184 | 4,086 | 4,837 | 14.6954 | 14.6954 | — | 0.1704 | 0.000 | 0.558 | False | 4.592e-04 | 0.0020 | 0.02654803240740744 | 10400 |
| parametric_wave | res_delta_linear_huffman_sparse1 | 9,600 | 6,610 | 9,247 | 0.3317 | 0.5744 | 19.54 | 0.1704 | 0.000 | 0.558 | False | 0.01196 | 0.0123 | 0.02654803240740744 | 12625 |
| mixed_smooth_sharp | res_none_zlib | 6,776 | 6,420 | 6,442 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 6.316e-04 | 0.0023 | 0.0002893518518518601 | 13824 |
| mixed_smooth_sharp | res_none_huffman | 13,730 | 11,188 | 13,389 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.02186 | 0.0209 | 0.0002893518518518601 | 13824 |
| mixed_smooth_sharp | res_none_arithmetic | 13,715 | 13,560 | 13,368 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.06069 | 0.0509 | 0.0002893518518518601 | 13824 |
| mixed_smooth_sharp | res_none_context_huffman | 13,795 | 11,159 | 13,438 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.02865 | 0.0262 | 0.0002893518518518601 | 13824 |
| mixed_smooth_sharp | res_delta_x_zlib | 3,848 | 3,768 | 3,508 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 5.864e-04 | 0.0023 | 0.2549189814814815 | 13824 |
| mixed_smooth_sharp | res_delta_x_huffman | 8,514 | 6,004 | 8,168 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.01298 | 0.0134 | 0.2549189814814815 | 13824 |
| mixed_smooth_sharp | res_delta_x_arithmetic | 8,508 | 8,264 | 8,156 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.04123 | 0.0341 | 0.2549189814814815 | 13824 |
| mixed_smooth_sharp | res_delta_x_context_huffman | 6,692 | 5,441 | 6,330 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.01544 | 0.0168 | 0.2549189814814815 | 13824 |
| mixed_smooth_sharp | res_delta_linear_zlib | 4,330 | 4,221 | 3,980 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 5.639e-04 | 0.0023 | 0.11451099537037035 | 13824 |
| mixed_smooth_sharp | res_delta_linear_huffman | 9,170 | 7,027 | 8,814 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.01524 | 0.0155 | 0.11451099537037035 | 13824 |
| mixed_smooth_sharp | res_delta_linear_arithmetic | 9,153 | 9,070 | 8,791 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.04935 | 0.0375 | 0.11451099537037035 | 13824 |
| mixed_smooth_sharp | res_delta_linear_context_huffman | 8,213 | 6,802 | 7,841 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.01797 | 0.0184 | 0.11451099537037035 | 13824 |
| mixed_smooth_sharp | res_delta_y_zlib | 5,810 | 5,725 | 5,470 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 6.228e-04 | 0.0026 | 0.09157986111111116 | 13824 |
| mixed_smooth_sharp | res_delta_z_zlib | 4,107 | 3,756 | 3,767 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 5.669e-04 | 0.0023 | 0.11400462962962965 | 13824 |
| mixed_smooth_sharp | res_delta_linear_zlib_sparse1 | 5,801 | 4,286 | 5,451 | 0.1113 | 0.3182 | 37.84 | 0.2313 | 0.369 | 0.727 | False | 5.231e-04 | 0.0022 | 0.11451099537037035 | 11790 |
| mixed_smooth_sharp | res_delta_linear_zlib_sparse2 | 5,639 | 4,161 | 5,289 | 8.8798 | 15.2443 | 57.39 | 0.2090 | 0.172 | 0.623 | False | 4.906e-04 | 0.0021 | 0.11451099537037035 | 11157 |
| mixed_smooth_sharp | res_delta_linear_zlib_sparse3 | 5,485 | 4,026 | 5,135 | 11.5239 | 15.2443 | 54.09 | 0.2090 | 0.142 | 0.506 | False | 4.774e-04 | 0.0021 | 0.11451099537037035 | 10626 |
| mixed_smooth_sharp | res_delta_linear_huffman_sparse1 | 9,605 | 6,612 | 9,249 | 0.1113 | 0.3182 | 37.84 | 0.2313 | 0.369 | 0.727 | False | 0.01354 | 0.0143 | 0.11451099537037035 | 11790 |

| shape | predictor | zero frac | mean |res| | lag1 autocorr | residual entropy bits/sym |
| --- | --- | --- | --- | --- | --- |
| sphere | none | 5.787e-04 | 142.523 | 0.986 | 6.949 |
| sphere | delta_x | 0.042 | 14.303 | 0.998 | 4.993 |
| sphere | delta_y | 0.042 | 14.303 | 0.942 | 4.993 |
| sphere | delta_z | 0.042 | 14.303 | -0.008 | 4.993 |
| sphere | delta_linear | 0.043 | 6.665 | 0.847 | 4.696 |
| torus | none | 0.001 | 123.514 | 0.970 | 7.486 |
| torus | delta_x | 0.096 | 12.168 | 0.995 | 5.150 |
| torus | delta_y | 0.096 | 12.168 | 0.922 | 5.150 |
| torus | delta_z | 0.042 | 20.518 | 0.047 | 4.899 |
| torus | delta_linear | 0.047 | 12.185 | 0.902 | 4.732 |
| mechanical_assembly | none | 2.894e-04 | 120.249 | 0.966 | 7.402 |
| mechanical_assembly | delta_x | 0.413 | 9.647 | 0.992 | 4.149 |
| mechanical_assembly | delta_y | 0.292 | 13.319 | 0.925 | 4.825 |
| mechanical_assembly | delta_z | 0.049 | 20.723 | 0.051 | 5.003 |
| mechanical_assembly | delta_linear | 0.049 | 13.059 | 0.833 | 4.902 |
| aircraft_assembly | none | 0.004 | 114.538 | 0.967 | 7.620 |
| aircraft_assembly | delta_x | 0.189 | 9.998 | 0.992 | 4.829 |
| aircraft_assembly | delta_y | 0.087 | 11.664 | 0.911 | 5.222 |
| aircraft_assembly | delta_z | 0.027 | 19.899 | 0.052 | 4.943 |
| aircraft_assembly | delta_linear | 0.027 | 12.602 | 0.819 | 4.806 |
| repeated_architecture | none | 0.003 | 96.094 | 0.850 | 6.666 |
| repeated_architecture | delta_x | 0.402 | 16.493 | 0.959 | 4.722 |
| repeated_architecture | delta_y | 0.508 | 15.986 | 0.920 | 4.096 |
| repeated_architecture | delta_z | 0.300 | 24.440 | 0.265 | 4.510 |
| repeated_architecture | delta_linear | 0.300 | 22.433 | 0.455 | 4.624 |
| terrain | none | 0.003 | 104.721 | 0.993 | 7.715 |
| terrain | delta_x | 0.538 | 5.681 | 0.995 | 3.103 |
| terrain | delta_y | 0.007 | 13.248 | 0.957 | 2.857 |
| terrain | delta_z | 0.519 | 5.620 | -0.015 | 3.081 |
| terrain | delta_linear | 0.522 | 2.183 | 0.042 | 2.935 |
| sharp_box | none | 5.787e-04 | 128.279 | 0.974 | 6.868 |
| sharp_box | delta_x | 0.502 | 11.974 | 0.996 | 3.756 |
| sharp_box | delta_y | 0.345 | 15.209 | 0.937 | 4.383 |
| sharp_box | delta_z | 0.272 | 17.474 | 0.032 | 4.526 |
| sharp_box | delta_linear | 0.289 | 9.283 | 0.860 | 4.286 |
| repeated_structures | none | 7.234e-05 | 129.671 | 0.978 | 7.556 |
| repeated_structures | delta_x | 0.082 | 9.916 | 0.996 | 4.670 |
| repeated_structures | delta_y | 0.021 | 15.221 | 0.938 | 5.201 |
| repeated_structures | delta_z | 0.020 | 16.813 | 0.017 | 5.103 |
| repeated_structures | delta_linear | 0.021 | 9.157 | 0.871 | 4.830 |
| thin_concavity | none | 0.001 | 127.406 | 0.963 | 6.244 |
| thin_concavity | delta_x | 0.801 | 6.242 | 0.989 | 1.736 |
| thin_concavity | delta_y | 0.490 | 10.503 | 0.903 | 3.722 |
| thin_concavity | delta_z | 0.045 | 27.289 | 0.084 | 3.770 |
| thin_concavity | delta_linear | 0.068 | 17.471 | 0.909 | 3.649 |
| hollow_shell | none | 0.007 | 92.755 | 0.978 | 6.898 |
| hollow_shell | delta_x | 0.042 | 16.080 | 0.993 | 5.546 |
| hollow_shell | delta_y | 0.042 | 16.080 | 0.930 | 5.546 |
| hollow_shell | delta_z | 0.042 | 16.080 | 0.057 | 5.546 |
| hollow_shell | delta_linear | 0.043 | 10.003 | 0.812 | 5.268 |
| curved_ripple | none | 1.447e-04 | 141.437 | 0.983 | 7.372 |
| curved_ripple | delta_x | 0.059 | 14.315 | 0.996 | 5.172 |
| curved_ripple | delta_y | 0.031 | 14.497 | 0.943 | 5.212 |
| curved_ripple | delta_z | 0.028 | 14.110 | -0.011 | 5.069 |
| curved_ripple | delta_linear | 0.030 | 6.693 | 0.780 | 4.777 |
| rabbit | none | 1.447e-04 | 117.651 | 0.969 | 7.441 |
| rabbit | delta_x | 0.048 | 11.420 | 0.994 | 5.006 |
| rabbit | delta_y | 0.053 | 10.660 | 0.927 | 4.970 |
| rabbit | delta_z | 0.029 | 14.866 | 0.015 | 5.009 |
| rabbit | delta_linear | 0.029 | 8.773 | 0.563 | 4.927 |
| parametric_wave | none | 8.681e-04 | 142.552 | 0.985 | 7.455 |
| parametric_wave | delta_x | 0.023 | 14.834 | 0.997 | 5.141 |
| parametric_wave | delta_y | 0.023 | 14.834 | 0.942 | 5.141 |
| parametric_wave | delta_z | 0.025 | 14.358 | -0.004 | 5.019 |
| parametric_wave | delta_linear | 0.027 | 6.884 | 0.821 | 4.740 |
| mixed_smooth_sharp | none | 2.894e-04 | 137.285 | 0.979 | 7.370 |
| mixed_smooth_sharp | delta_x | 0.255 | 10.954 | 0.996 | 4.508 |
| mixed_smooth_sharp | delta_y | 0.092 | 16.515 | 0.942 | 5.074 |
| mixed_smooth_sharp | delta_z | 0.114 | 15.351 | -0.006 | 5.058 |
| mixed_smooth_sharp | delta_linear | 0.115 | 7.896 | 0.671 | 4.898 |

| method | mean zlib B | mean RMS | decode s | topo exact frac |
| --- | --- | --- | --- | --- |
| res_delta_linear_arithmetic | 8,473 | 0.0086 | 0.04512 | 0.93 |
| res_delta_linear_context_huffman | 6,006 | 0.0086 | 0.01682 | 0.93 |
| res_delta_linear_huffman | 5,848 | 0.0086 | 0.01322 | 0.93 |
| res_delta_linear_huffman_sparse1 | 5,554 | 2.7631 | 0.01354 | 0.43 |
| res_delta_linear_zlib | 3,755 | 0.0086 | 5.855e-04 | 0.93 |
| res_delta_linear_zlib_sparse1 | 3,785 | 2.7631 | 5.118e-04 | 0.43 |
| res_delta_linear_zlib_sparse2 | 3,636 | 7.3292 | 4.982e-04 | 0.29 |
| res_delta_linear_zlib_sparse3 | 3,464 | 8.5784 | 4.712e-04 | 0.29 |
| res_delta_x_arithmetic | 8,180 | 0.0086 | 0.04352 | 0.93 |
| res_delta_x_context_huffman | 5,735 | 0.0086 | 0.01509 | 0.93 |
| res_delta_x_huffman | 6,105 | 0.0086 | 0.01627 | 0.93 |
| res_delta_x_zlib | 4,598 | 0.0086 | 8.003e-04 | 0.93 |
| res_delta_y_zlib | 4,641 | 0.0086 | 5.954e-04 | 0.93 |
| res_delta_z_zlib | 3,635 | 0.0086 | 5.934e-04 | 0.93 |
| res_none_arithmetic | 13,253 | 0.0086 | 0.06326 | 0.93 |
| res_none_context_huffman | 8,853 | 0.0086 | 0.03144 | 0.93 |
| res_none_huffman | 8,592 | 0.0086 | 0.02209 | 0.93 |
| res_none_zlib | 5,449 | 0.0086 | 7.213e-04 | 0.93 |

## 10. E8 — Hierarchical multiresolution entropy coding

Independent 24^3 8-bit grids versus 2-level (12->24) and 3-level (6->12->24) hierarchical residual grids with trilinear coarse prediction, zlib/Huffman entropy coding and optional block-local delta_x predictor; actual bytes include all per-level streams, metadata and tables; conditional entropy of fine residuals given coarse context estimated separately.

| shape | method | raw B | zlib B | payload B | RMS | max | normal° | sign err | IoU | thin recall | topo exact | decode s | encode s | level info |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | independent_q8_zlib | 3,014 | 2,796 | 2,692 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 6.489e-04 | 0.0022 | None |
| sphere | independent_q8_huffman | 12,820 | 5,177 | 12,491 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.02205 | 0.0211 | None |
| sphere | independent_q8_arithmetic | 12,819 | 12,682 | 12,484 | 0.0012 | 0.0027 | 2.24 | 0.0000 | 1.000 | 1.000 | True | 0.06186 | 0.0512 | None |
| sphere | hier_12-24_none_zlib | 3,771 | 3,246 | 3,469 | 0.0011 | 0.0016 | 2.00 | 0.0000 | 1.000 | 1.000 | True | 0.00177 | 0.0043 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 540, 'codes': {'symbol_stream_bytes': 407, 'bitstream_bytes': 407, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 143.73611111111111}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 2478, 'codes': {'symbol_stream_bytes': 2345, 'bitstream_bytes': 2345, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 231.58449074074073}] |
| sphere | hier_12-24_delta_x_zlib | 6,321 | 5,667 | 6,013 | 0.0011 | 0.0016 | 2.00 | 0.0000 | 1.000 | 1.000 | True | 0.00152 | 0.0043 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 916, 'codes': {'symbol_stream_bytes': 780, 'bitstream_bytes': 780, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 15.74537037037037}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 4644, 'codes': {'symbol_stream_bytes': 4508, 'bitstream_bytes': 4508, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 10.088541666666666}] |
| sphere | hier_12-24_none_huffman | 11,660 | 5,856 | 11,351 | 0.0011 | 0.0016 | 2.00 | 0.0000 | 1.000 | 1.000 | True | 0.01770 | 0.0202 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1294, 'codes': {'symbol_stream_bytes': 1158, 'bitstream_bytes': 1077, 'table_bytes': 73, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 143.73611111111111}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 9598, 'codes': {'symbol_stream_bytes': 9462, 'bitstream_bytes': 9326, 'table_bytes': 128, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 231.58449074074073}] |
| sphere | hier_12-24_delta_x_huffman | 10,621 | 8,252 | 10,306 | 0.0011 | 0.0016 | 2.00 | 0.0000 | 1.000 | 1.000 | True | 0.01574 | 0.0172 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1553, 'codes': {'symbol_stream_bytes': 1414, 'bitstream_bytes': 1260, 'table_bytes': 146, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 15.74537037037037}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 8291, 'codes': {'symbol_stream_bytes': 8152, 'bitstream_bytes': 7997, 'table_bytes': 147, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 10.088541666666666}] |
| sphere | hier_6-12-24_none_zlib | 3,987 | 3,254 | 3,681 | 0.0011 | 0.0016 | 2.01 | 0.0000 | 1.000 | 1.000 | True | 0.00188 | 0.0049 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 227, 'codes': {'symbol_stream_bytes': 94, 'bitstream_bytes': 94, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 145.92592592592592}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 559, 'codes': {'symbol_stream_bytes': 427, 'bitstream_bytes': 427, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 215.86574074074073}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 2255, 'codes': {'symbol_stream_bytes': 2122, 'bitstream_bytes': 2122, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 234.97511574074073}] |
| sphere | hier_6-12-24_delta_x_zlib | 5,753 | 5,031 | 5,441 | 0.0011 | 0.0016 | 2.01 | 0.0000 | 1.000 | 1.000 | True | 0.00198 | 0.0050 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 282, 'codes': {'symbol_stream_bytes': 146, 'bitstream_bytes': 146, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 31.555555555555557}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 950, 'codes': {'symbol_stream_bytes': 815, 'bitstream_bytes': 815, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 19.444444444444443}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 3564, 'codes': {'symbol_stream_bytes': 3428, 'bitstream_bytes': 3428, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 10.172743055555555}] |
| sphere | hier_6-12-24_none_huffman | 11,611 | 6,298 | 11,298 | 0.0011 | 0.0016 | 2.01 | 0.0000 | 1.000 | 1.000 | True | 0.01736 | 0.0203 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 245, 'codes': {'symbol_stream_bytes': 109, 'bitstream_bytes': 82, 'table_bytes': 19, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 145.92592592592592}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1283, 'codes': {'symbol_stream_bytes': 1148, 'bitstream_bytes': 1062, 'table_bytes': 78, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 215.86574074074073}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 9119, 'codes': {'symbol_stream_bytes': 8983, 'bitstream_bytes': 8853, 'table_bytes': 122, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 234.97511574074073}] |
| sphere | hier_6-12-24_delta_x_huffman | 10,664 | 7,346 | 10,345 | 0.0011 | 0.0016 | 2.01 | 0.0000 | 1.000 | 1.000 | True | 0.01573 | 0.0176 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 338, 'codes': {'symbol_stream_bytes': 199, 'bitstream_bytes': 128, 'table_bytes': 63, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 31.555555555555557}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1474, 'codes': {'symbol_stream_bytes': 1336, 'bitstream_bytes': 1182, 'table_bytes': 146, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 19.444444444444443}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 7877, 'codes': {'symbol_stream_bytes': 7738, 'bitstream_bytes': 7597, 'table_bytes': 133, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 10.172743055555555}] |
| torus | independent_q8_zlib | 2,898 | 2,765 | 2,577 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 5.754e-04 | 0.0020 | None |
| torus | independent_q8_huffman | 13,903 | 5,538 | 13,575 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.02068 | 0.0201 | None |
| torus | independent_q8_arithmetic | 13,880 | 13,681 | 13,546 | 0.0020 | 0.0039 | 4.32 | 0.0000 | 1.000 | 1.000 | True | 0.05956 | 0.0485 | None |
| torus | hier_12-24_none_zlib | 3,783 | 3,320 | 3,482 | 0.0020 | 0.0034 | 4.09 | 0.0000 | 1.000 | 1.000 | True | 0.00163 | 0.0044 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 588, 'codes': {'symbol_stream_bytes': 455, 'bitstream_bytes': 455, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 126.3425925925926}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 2445, 'codes': {'symbol_stream_bytes': 2312, 'bitstream_bytes': 2312, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 131.9976851851852}] |
| torus | hier_12-24_delta_x_zlib | 6,550 | 5,929 | 6,243 | 0.0020 | 0.0034 | 4.09 | 0.0000 | 1.000 | 1.000 | True | 0.00154 | 0.0044 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1039, 'codes': {'symbol_stream_bytes': 903, 'bitstream_bytes': 903, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 13.49074074074074}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 4751, 'codes': {'symbol_stream_bytes': 4615, 'bitstream_bytes': 4615, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 5.664930555555555}] |
| torus | hier_12-24_none_huffman | 11,634 | 5,573 | 11,326 | 0.0020 | 0.0034 | 4.09 | 0.0000 | 1.000 | 1.000 | True | 0.01752 | 0.0200 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1704, 'codes': {'symbol_stream_bytes': 1568, 'bitstream_bytes': 1377, 'table_bytes': 183, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 126.3425925925926}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 9164, 'codes': {'symbol_stream_bytes': 9028, 'bitstream_bytes': 8837, 'table_bytes': 183, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 131.9976851851852}] |
| torus | hier_12-24_delta_x_huffman | 11,249 | 8,831 | 10,935 | 0.0020 | 0.0034 | 4.09 | 0.0000 | 1.000 | 1.000 | True | 0.01672 | 0.0186 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1666, 'codes': {'symbol_stream_bytes': 1527, 'bitstream_bytes': 1316, 'table_bytes': 203, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 13.49074074074074}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 8808, 'codes': {'symbol_stream_bytes': 8669, 'bitstream_bytes': 8399, 'table_bytes': 262, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 5.664930555555555}] |
| torus | hier_6-12-24_none_zlib | 4,088 | 3,381 | 3,783 | 0.0021 | 0.0035 | 4.10 | 0.0000 | 1.000 | 1.000 | True | 0.00192 | 0.0048 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 235, 'codes': {'symbol_stream_bytes': 102, 'bitstream_bytes': 102, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 130.25925925925927}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 588, 'codes': {'symbol_stream_bytes': 455, 'bitstream_bytes': 455, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 134.83796296296296}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 2318, 'codes': {'symbol_stream_bytes': 2185, 'bitstream_bytes': 2185, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 132.25810185185185}] |
| torus | hier_6-12-24_delta_x_zlib | 6,603 | 5,823 | 6,292 | 0.0021 | 0.0035 | 4.10 | 0.0000 | 1.000 | 1.000 | True | 0.00182 | 0.0050 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 294, 'codes': {'symbol_stream_bytes': 158, 'bitstream_bytes': 158, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 27.333333333333332}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1061, 'codes': {'symbol_stream_bytes': 925, 'bitstream_bytes': 925, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 11.953703703703704}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 4292, 'codes': {'symbol_stream_bytes': 4156, 'bitstream_bytes': 4156, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 5.680555555555555}] |
| torus | hier_6-12-24_none_huffman | 11,844 | 6,066 | 11,532 | 0.0021 | 0.0035 | 4.10 | 0.0000 | 1.000 | 1.000 | True | 0.01937 | 0.0208 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 293, 'codes': {'symbol_stream_bytes': 157, 'bitstream_bytes': 112, 'table_bytes': 37, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 130.25925925925927}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1441, 'codes': {'symbol_stream_bytes': 1305, 'bitstream_bytes': 1186, 'table_bytes': 111, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 134.83796296296296}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 9145, 'codes': {'symbol_stream_bytes': 9009, 'bitstream_bytes': 8812, 'table_bytes': 189, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 132.25810185185185}] |
| torus | hier_6-12-24_delta_x_huffman | 11,733 | 8,186 | 11,415 | 0.0021 | 0.0035 | 4.10 | 0.0000 | 1.000 | 1.000 | True | 0.01648 | 0.0188 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 362, 'codes': {'symbol_stream_bytes': 223, 'bitstream_bytes': 136, 'table_bytes': 79, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 27.333333333333332}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1653, 'codes': {'symbol_stream_bytes': 1514, 'bitstream_bytes': 1293, 'table_bytes': 213, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 11.953703703703704}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 8745, 'codes': {'symbol_stream_bytes': 8606, 'bitstream_bytes': 8343, 'table_bytes': 255, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 5.680555555555555}] |
| mechanical_assembly | independent_q8_zlib | 3,344 | 3,156 | 3,009 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 5.508e-04 | 0.0020 | None |
| mechanical_assembly | independent_q8_huffman | 13,801 | 7,612 | 13,459 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.02138 | 0.0196 | None |
| mechanical_assembly | independent_q8_arithmetic | 13,775 | 13,606 | 13,427 | 0.0107 | 0.0344 | 9.44 | 0.0000 | 0.970 | 0.986 | True | 0.06686 | 0.0531 | None |
| mechanical_assembly | hier_12-24_none_zlib | 5,027 | 4,498 | 4,712 | 0.0106 | 0.0365 | 9.41 | 0.0000 | 0.970 | 0.986 | True | 0.00156 | 0.0070 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 724, 'codes': {'symbol_stream_bytes': 591, 'bitstream_bytes': 591, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 125.04861111111111}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 3537, 'codes': {'symbol_stream_bytes': 3404, 'bitstream_bytes': 3404, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 120.14265046296296}] |
| mechanical_assembly | hier_12-24_delta_x_zlib | 7,106 | 6,527 | 6,785 | 0.0106 | 0.0365 | 9.41 | 0.0000 | 0.970 | 0.986 | True | 0.00163 | 0.0071 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 911, 'codes': {'symbol_stream_bytes': 775, 'bitstream_bytes': 775, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 12.372685185185185}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 5422, 'codes': {'symbol_stream_bytes': 5286, 'bitstream_bytes': 5286, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 5.15162037037037}] |
| mechanical_assembly | hier_12-24_none_huffman | 13,557 | 9,773 | 13,235 | 0.0106 | 0.0365 | 9.41 | 0.0000 | 0.970 | 0.986 | True | 0.02104 | 0.0255 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1946, 'codes': {'symbol_stream_bytes': 1810, 'bitstream_bytes': 1482, 'table_bytes': 320, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 125.04861111111111}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 10826, 'codes': {'symbol_stream_bytes': 10690, 'bitstream_bytes': 10354, 'table_bytes': 328, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 120.14265046296296}] |
| mechanical_assembly | hier_12-24_delta_x_huffman | 11,868 | 9,427 | 11,540 | 0.0106 | 0.0365 | 9.41 | 0.0000 | 0.970 | 0.986 | True | 0.01992 | 0.0222 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1483, 'codes': {'symbol_stream_bytes': 1344, 'bitstream_bytes': 1089, 'table_bytes': 247, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 12.372685185185185}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 9596, 'codes': {'symbol_stream_bytes': 9457, 'bitstream_bytes': 9015, 'table_bytes': 434, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 5.15162037037037}] |
| mechanical_assembly | hier_6-12-24_none_zlib | 5,656 | 4,918 | 5,337 | 0.0106 | 0.0363 | 9.41 | 0.0000 | 0.970 | 0.986 | True | 0.00216 | 0.0093 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 258, 'codes': {'symbol_stream_bytes': 125, 'bitstream_bytes': 125, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 137.5}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 817, 'codes': {'symbol_stream_bytes': 684, 'bitstream_bytes': 684, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 140.78240740740742}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 3633, 'codes': {'symbol_stream_bytes': 3500, 'bitstream_bytes': 3500, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 117.30005787037037}] |
| mechanical_assembly | hier_6-12-24_delta_x_zlib | 8,021 | 7,302 | 7,696 | 0.0106 | 0.0363 | 9.41 | 0.0000 | 0.970 | 0.986 | True | 0.00198 | 0.0084 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 305, 'codes': {'symbol_stream_bytes': 169, 'bitstream_bytes': 169, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 26.12962962962963}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1213, 'codes': {'symbol_stream_bytes': 1077, 'bitstream_bytes': 1077, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 12.556712962962964}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 5532, 'codes': {'symbol_stream_bytes': 5396, 'bitstream_bytes': 5396, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 5.033564814814815}] |
| mechanical_assembly | hier_6-12-24_none_huffman | 13,760 | 9,563 | 13,434 | 0.0106 | 0.0363 | 9.41 | 0.0000 | 0.970 | 0.986 | True | 0.02217 | 0.0270 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 371, 'codes': {'symbol_stream_bytes': 235, 'bitstream_bytes': 144, 'table_bytes': 83, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 137.5}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1852, 'codes': {'symbol_stream_bytes': 1716, 'bitstream_bytes': 1434, 'table_bytes': 274, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 140.78240740740742}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 10568, 'codes': {'symbol_stream_bytes': 10432, 'bitstream_bytes': 10108, 'table_bytes': 316, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 117.30005787037037}] |
| mechanical_assembly | hier_6-12-24_delta_x_huffman | 12,912 | 10,313 | 12,580 | 0.0106 | 0.0363 | 9.41 | 0.0000 | 0.970 | 0.986 | True | 0.02009 | 0.0247 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 412, 'codes': {'symbol_stream_bytes': 273, 'bitstream_bytes': 134, 'table_bytes': 131, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 26.12962962962963}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1907, 'codes': {'symbol_stream_bytes': 1768, 'bitstream_bytes': 1358, 'table_bytes': 402, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 12.556712962962964}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 9606, 'codes': {'symbol_stream_bytes': 9467, 'bitstream_bytes': 9053, 'table_bytes': 406, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 5.033564814814815}] |
| aircraft_assembly | independent_q8_zlib | 8,404 | 8,228 | 8,071 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 9.201e-04 | 0.0029 | None |
| aircraft_assembly | independent_q8_huffman | 14,199 | 12,325 | 13,859 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.03783 | 0.0285 | None |
| aircraft_assembly | independent_q8_arithmetic | 14,153 | 14,011 | 13,807 | 0.0247 | 0.0874 | 25.41 | 0.0000 | 0.897 | 0.975 | True | 0.05948 | 0.0698 | None |
| aircraft_assembly | hier_12-24_none_zlib | 12,016 | 11,521 | 11,702 | 0.0253 | 0.0884 | 25.14 | 0.0000 | 0.862 | 0.966 | True | 0.00174 | 0.0179 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1573, 'codes': {'symbol_stream_bytes': 1440, 'bitstream_bytes': 1440, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 113.76215277777777}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 9675, 'codes': {'symbol_stream_bytes': 9542, 'bitstream_bytes': 9542, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 166.87543402777777}] |
| aircraft_assembly | hier_12-24_delta_x_zlib | 10,768 | 10,336 | 10,448 | 0.0253 | 0.0884 | 25.14 | 0.0000 | 0.862 | 0.966 | True | 0.00154 | 0.0189 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1314, 'codes': {'symbol_stream_bytes': 1178, 'bitstream_bytes': 1178, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 12.349537037037036}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 8678, 'codes': {'symbol_stream_bytes': 8542, 'bitstream_bytes': 8542, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 7.038917824074074}] |
| aircraft_assembly | hier_12-24_none_huffman | 14,618 | 13,133 | 14,298 | 0.0253 | 0.0884 | 25.14 | 0.0000 | 0.862 | 0.966 | True | 0.02181 | 0.0367 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 2212, 'codes': {'symbol_stream_bytes': 2076, 'bitstream_bytes': 1622, 'table_bytes': 446, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 113.76215277777777}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 11623, 'codes': {'symbol_stream_bytes': 11487, 'bitstream_bytes': 11041, 'table_bytes': 438, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 166.87543402777777}] |
| aircraft_assembly | hier_12-24_delta_x_huffman | 13,548 | 12,219 | 13,222 | 0.0253 | 0.0884 | 25.14 | 0.0000 | 0.862 | 0.966 | True | 0.02042 | 0.0348 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1707, 'codes': {'symbol_stream_bytes': 1568, 'bitstream_bytes': 1294, 'table_bytes': 266, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 12.349537037037036}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 11050, 'codes': {'symbol_stream_bytes': 10911, 'bitstream_bytes': 10415, 'table_bytes': 488, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 7.038917824074074}] |
| aircraft_assembly | hier_6-12-24_none_zlib | 12,980 | 12,296 | 12,662 | 0.0253 | 0.0890 | 25.14 | 0.0000 | 0.897 | 0.975 | True | 0.00206 | 0.0214 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 392, 'codes': {'symbol_stream_bytes': 259, 'bitstream_bytes': 259, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 115.4074074074074}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1724, 'codes': {'symbol_stream_bytes': 1591, 'bitstream_bytes': 1591, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 159.53993055555554}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 9902, 'codes': {'symbol_stream_bytes': 9769, 'bitstream_bytes': 9769, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 169.64641203703704}] |
| aircraft_assembly | hier_6-12-24_delta_x_zlib | 11,963 | 11,301 | 11,639 | 0.0253 | 0.0890 | 25.14 | 0.0000 | 0.897 | 0.975 | True | 0.00181 | 0.0192 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 391, 'codes': {'symbol_stream_bytes': 255, 'bitstream_bytes': 255, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 24.814814814814813}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1720, 'codes': {'symbol_stream_bytes': 1584, 'bitstream_bytes': 1584, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 14.43287037037037}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 8882, 'codes': {'symbol_stream_bytes': 8746, 'bitstream_bytes': 8746, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 7.180266203703703}] |
| aircraft_assembly | hier_6-12-24_none_huffman | 15,212 | 13,505 | 14,888 | 0.0253 | 0.0890 | 25.14 | 0.0000 | 0.897 | 0.975 | True | 0.02306 | 0.0393 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 509, 'codes': {'symbol_stream_bytes': 373, 'bitstream_bytes': 174, 'table_bytes': 191, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 115.4074074074074}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2091, 'codes': {'symbol_stream_bytes': 1955, 'bitstream_bytes': 1529, 'table_bytes': 418, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 159.53993055555554}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 11632, 'codes': {'symbol_stream_bytes': 11496, 'bitstream_bytes': 11044, 'table_bytes': 444, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 169.64641203703704}] |
| aircraft_assembly | hier_6-12-24_delta_x_huffman | 14,572 | 12,856 | 14,242 | 0.0253 | 0.0890 | 25.14 | 0.0000 | 0.897 | 0.975 | True | 0.02496 | 0.0390 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 494, 'codes': {'symbol_stream_bytes': 355, 'bitstream_bytes': 170, 'table_bytes': 177, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 24.814814814814813}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2064, 'codes': {'symbol_stream_bytes': 1925, 'bitstream_bytes': 1493, 'table_bytes': 424, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 14.43287037037037}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 11026, 'codes': {'symbol_stream_bytes': 10887, 'bitstream_bytes': 10401, 'table_bytes': 478, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 7.180266203703703}] |
| repeated_architecture | independent_q8_zlib | 2,079 | 1,970 | 1,742 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 5.565e-04 | 0.0021 | None |
| repeated_architecture | independent_q8_huffman | 12,434 | 5,407 | 12,090 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.01969 | 0.0200 | None |
| repeated_architecture | independent_q8_arithmetic | 12,416 | 12,293 | 12,066 | 0.0086 | 0.0257 | 12.10 | 0.0000 | 0.679 | 0.842 | True | 0.05695 | 0.0495 | None |
| repeated_architecture | hier_12-24_none_zlib | 4,560 | 4,060 | 4,243 | 0.0086 | 0.0259 | 12.09 | 0.0000 | 0.679 | 0.842 | True | 0.00161 | 0.0242 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 511, 'codes': {'symbol_stream_bytes': 378, 'bitstream_bytes': 378, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 98.72222222222223}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 3283, 'codes': {'symbol_stream_bytes': 3150, 'bitstream_bytes': 3150, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 144.3616898148148}] |
| repeated_architecture | hier_12-24_delta_x_zlib | 7,140 | 6,486 | 6,817 | 0.0086 | 0.0259 | 12.09 | 0.0000 | 0.679 | 0.842 | True | 0.00154 | 0.0239 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 756, 'codes': {'symbol_stream_bytes': 620, 'bitstream_bytes': 620, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 12.001157407407407}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 5608, 'codes': {'symbol_stream_bytes': 5472, 'bitstream_bytes': 5472, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 6.269097222222222}] |
| repeated_architecture | hier_12-24_none_huffman | 14,468 | 9,183 | 14,144 | 0.0086 | 0.0259 | 12.09 | 0.0000 | 0.679 | 0.842 | True | 0.02384 | 0.0438 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1520, 'codes': {'symbol_stream_bytes': 1384, 'bitstream_bytes': 1221, 'table_bytes': 155, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 98.72222222222223}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 12163, 'codes': {'symbol_stream_bytes': 12027, 'bitstream_bytes': 11651, 'table_bytes': 368, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 144.3616898148148}] |
| repeated_architecture | hier_12-24_delta_x_huffman | 13,775 | 10,180 | 13,445 | 0.0086 | 0.0259 | 12.09 | 0.0000 | 0.679 | 0.842 | True | 0.02147 | 0.0422 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1508, 'codes': {'symbol_stream_bytes': 1369, 'bitstream_bytes': 1103, 'table_bytes': 258, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 12.001157407407407}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 11472, 'codes': {'symbol_stream_bytes': 11333, 'bitstream_bytes': 10801, 'table_bytes': 524, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 6.269097222222222}] |
| repeated_architecture | hier_6-12-24_none_zlib | 5,692 | 4,931 | 5,371 | 0.0087 | 0.0262 | 12.12 | 0.0000 | 0.679 | 0.842 | True | 0.00205 | 0.0256 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 231, 'codes': {'symbol_stream_bytes': 98, 'bitstream_bytes': 98, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 122.57407407407408}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 805, 'codes': {'symbol_stream_bytes': 672, 'bitstream_bytes': 672, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 127.14814814814815}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 3695, 'codes': {'symbol_stream_bytes': 3562, 'bitstream_bytes': 3562, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 143.94675925925927}] |
| repeated_architecture | hier_6-12-24_delta_x_zlib | 8,895 | 8,166 | 8,568 | 0.0087 | 0.0262 | 12.12 | 0.0000 | 0.679 | 0.842 | True | 0.00217 | 0.0266 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 291, 'codes': {'symbol_stream_bytes': 155, 'bitstream_bytes': 155, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 25.90740740740741}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1219, 'codes': {'symbol_stream_bytes': 1083, 'bitstream_bytes': 1083, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 11.493055555555555}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 6412, 'codes': {'symbol_stream_bytes': 6276, 'bitstream_bytes': 6276, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 6.230758101851852}] |
| repeated_architecture | hier_6-12-24_none_huffman | 15,425 | 11,265 | 15,097 | 0.0087 | 0.0262 | 12.12 | 0.0000 | 0.679 | 0.842 | True | 0.02670 | 0.0478 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 324, 'codes': {'symbol_stream_bytes': 188, 'bitstream_bytes': 125, 'table_bytes': 55, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 122.57407407407408}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1918, 'codes': {'symbol_stream_bytes': 1782, 'bitstream_bytes': 1476, 'table_bytes': 298, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 127.14814814814815}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 12199, 'codes': {'symbol_stream_bytes': 12063, 'bitstream_bytes': 11677, 'table_bytes': 378, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 143.94675925925927}] |
| repeated_architecture | hier_6-12-24_delta_x_huffman | 15,033 | 11,850 | 14,699 | 0.0087 | 0.0262 | 12.12 | 0.0000 | 0.679 | 0.842 | True | 0.02424 | 0.0451 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 369, 'codes': {'symbol_stream_bytes': 230, 'bitstream_bytes': 125, 'table_bytes': 97, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 25.90740740740741}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2006, 'codes': {'symbol_stream_bytes': 1867, 'bitstream_bytes': 1437, 'table_bytes': 422, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 11.493055555555555}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 11667, 'codes': {'symbol_stream_bytes': 11528, 'bitstream_bytes': 10998, 'table_bytes': 522, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 6.230758101851852}] |
| terrain | independent_q8_zlib | 7,047 | 6,949 | 6,724 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 6.875e-04 | 0.0028 | None |
| terrain | independent_q8_huffman | 14,373 | 9,934 | 14,043 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.02883 | 0.0215 | None |
| terrain | independent_q8_arithmetic | 14,342 | 14,188 | 14,006 | 0.0094 | 0.0459 | 8.05 | 0.0000 | 0.946 | 0.968 | False | 0.11011 | 0.0828 | None |
| terrain | hier_12-24_none_zlib | 12,631 | 12,207 | 12,327 | 0.0114 | 0.0687 | 7.94 | 0.0000 | 0.959 | 0.976 | False | 0.00182 | 0.0523 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1479, 'codes': {'symbol_stream_bytes': 1346, 'bitstream_bytes': 1346, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 106.07407407407408}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 10391, 'codes': {'symbol_stream_bytes': 10258, 'bitstream_bytes': 10258, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 146.39908854166666}] |
| terrain | hier_12-24_delta_x_zlib | 11,797 | 11,397 | 11,487 | 0.0114 | 0.0687 | 7.94 | 0.0000 | 0.959 | 0.976 | False | 0.00198 | 0.0543 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1203, 'codes': {'symbol_stream_bytes': 1067, 'bitstream_bytes': 1067, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 8.724537037037036}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 9829, 'codes': {'symbol_stream_bytes': 9693, 'bitstream_bytes': 9693, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 6.043836805555555}] |
| terrain | hier_12-24_none_huffman | 13,799 | 12,280 | 13,489 | 0.0114 | 0.0687 | 7.94 | 0.0000 | 0.959 | 0.976 | False | 0.02389 | 0.0723 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 2252, 'codes': {'symbol_stream_bytes': 2116, 'bitstream_bytes': 1622, 'table_bytes': 486, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 106.07407407407408}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 10774, 'codes': {'symbol_stream_bytes': 10638, 'bitstream_bytes': 10238, 'table_bytes': 392, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 146.39908854166666}] |
| terrain | hier_12-24_delta_x_huffman | 11,926 | 10,351 | 11,610 | 0.0114 | 0.0687 | 7.94 | 0.0000 | 0.959 | 0.976 | False | 0.01982 | 0.0697 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1295, 'codes': {'symbol_stream_bytes': 1156, 'bitstream_bytes': 907, 'table_bytes': 241, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 8.724537037037036}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 9855, 'codes': {'symbol_stream_bytes': 9716, 'bitstream_bytes': 9186, 'table_bytes': 522, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 6.043836805555555}] |
| terrain | hier_6-12-24_none_zlib | 14,541 | 13,898 | 14,233 | 0.0115 | 0.0690 | 7.93 | 0.0000 | 0.972 | 0.984 | False | 0.00213 | 0.0563 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 443, 'codes': {'symbol_stream_bytes': 310, 'bitstream_bytes': 310, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 109.76851851851852}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2108, 'codes': {'symbol_stream_bytes': 1975, 'bitstream_bytes': 1975, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 164.22511574074073}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 11034, 'codes': {'symbol_stream_bytes': 10901, 'bitstream_bytes': 10901, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 146.14243344907408}] |
| terrain | hier_6-12-24_delta_x_zlib | 13,735 | 13,106 | 13,421 | 0.0115 | 0.0690 | 7.93 | 0.0000 | 0.972 | 0.984 | False | 0.00221 | 0.0547 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 404, 'codes': {'symbol_stream_bytes': 268, 'bitstream_bytes': 268, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 18.162037037037038}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2011, 'codes': {'symbol_stream_bytes': 1875, 'bitstream_bytes': 1875, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 13.664930555555555}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 10356, 'codes': {'symbol_stream_bytes': 10220, 'bitstream_bytes': 10220, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 6.009693287037037}] |
| terrain | hier_6-12-24_none_huffman | 13,896 | 12,463 | 13,582 | 0.0115 | 0.0690 | 7.93 | 0.0000 | 0.972 | 0.984 | False | 0.02392 | 0.0793 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 538, 'codes': {'symbol_stream_bytes': 402, 'bitstream_bytes': 177, 'table_bytes': 217, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 109.76851851851852}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1895, 'codes': {'symbol_stream_bytes': 1759, 'bitstream_bytes': 1401, 'table_bytes': 350, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 164.22511574074073}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 10493, 'codes': {'symbol_stream_bytes': 10357, 'bitstream_bytes': 9953, 'table_bytes': 396, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 146.14243344907408}] |
| terrain | hier_6-12-24_delta_x_huffman | 13,329 | 11,682 | 13,009 | 0.0115 | 0.0690 | 7.93 | 0.0000 | 0.972 | 0.984 | False | 0.02060 | 0.0694 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 423, 'codes': {'symbol_stream_bytes': 284, 'bitstream_bytes': 139, 'table_bytes': 137, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 18.162037037037038}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1935, 'codes': {'symbol_stream_bytes': 1796, 'bitstream_bytes': 1376, 'table_bytes': 412, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 13.664930555555555}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 9995, 'codes': {'symbol_stream_bytes': 9856, 'bitstream_bytes': 9340, 'table_bytes': 508, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 6.009693287037037}] |
| sharp_box | independent_q8_zlib | 2,111 | 1,993 | 1,786 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 6.142e-04 | 0.0023 | None |
| sharp_box | independent_q8_huffman | 12,780 | 3,710 | 12,448 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.02704 | 0.0207 | None |
| sharp_box | independent_q8_arithmetic | 12,761 | 12,616 | 12,423 | 0.0095 | 0.0300 | 11.08 | 0.0000 | 0.952 | 0.967 | True | 0.11113 | 0.0971 | None |
| sharp_box | hier_12-24_none_zlib | 4,096 | 3,602 | 3,791 | 0.0088 | 0.0284 | 11.28 | 0.0000 | 0.952 | 0.967 | True | 0.00329 | 0.0117 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 546, 'codes': {'symbol_stream_bytes': 413, 'bitstream_bytes': 413, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 135.0648148148148}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 2795, 'codes': {'symbol_stream_bytes': 2662, 'bitstream_bytes': 2662, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 129.87297453703704}] |
| sharp_box | hier_12-24_delta_x_zlib | 4,723 | 4,207 | 4,412 | 0.0088 | 0.0284 | 11.28 | 0.0000 | 0.952 | 0.967 | True | 0.00181 | 0.0070 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 639, 'codes': {'symbol_stream_bytes': 503, 'bitstream_bytes': 503, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 14.550925925925926}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 3319, 'codes': {'symbol_stream_bytes': 3183, 'bitstream_bytes': 3183, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 5.5923032407407405}] |
| sharp_box | hier_12-24_none_huffman | 12,064 | 5,937 | 11,752 | 0.0088 | 0.0284 | 11.28 | 0.0000 | 0.952 | 0.967 | True | 0.02666 | 0.0290 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1638, 'codes': {'symbol_stream_bytes': 1502, 'bitstream_bytes': 1319, 'table_bytes': 175, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 135.0648148148148}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 9655, 'codes': {'symbol_stream_bytes': 9519, 'bitstream_bytes': 9251, 'table_bytes': 260, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 129.87297453703704}] |
| sharp_box | hier_12-24_delta_x_huffman | 10,669 | 6,404 | 10,351 | 0.0088 | 0.0284 | 11.28 | 0.0000 | 0.952 | 0.967 | True | 0.01687 | 0.0211 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1345, 'codes': {'symbol_stream_bytes': 1206, 'bitstream_bytes': 1018, 'table_bytes': 180, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 14.550925925925926}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 8543, 'codes': {'symbol_stream_bytes': 8404, 'bitstream_bytes': 8096, 'table_bytes': 300, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 5.5923032407407405}] |
| sharp_box | hier_6-12-24_none_zlib | 5,620 | 4,893 | 5,311 | 0.0088 | 0.0282 | 11.30 | 0.0000 | 0.952 | 0.967 | True | 0.00220 | 0.0089 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 260, 'codes': {'symbol_stream_bytes': 127, 'bitstream_bytes': 127, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 149.2962962962963}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 873, 'codes': {'symbol_stream_bytes': 740, 'bitstream_bytes': 740, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 97.52546296296296}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 3538, 'codes': {'symbol_stream_bytes': 3405, 'bitstream_bytes': 3405, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 128.41811342592592}] |
| sharp_box | hier_6-12-24_delta_x_zlib | 6,422 | 5,667 | 6,107 | 0.0088 | 0.0282 | 11.30 | 0.0000 | 0.952 | 0.967 | True | 0.00209 | 0.0083 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 286, 'codes': {'symbol_stream_bytes': 150, 'bitstream_bytes': 150, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 30.40740740740741}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1055, 'codes': {'symbol_stream_bytes': 919, 'bitstream_bytes': 919, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 8.997685185185185}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 4124, 'codes': {'symbol_stream_bytes': 3988, 'bitstream_bytes': 3988, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 5.54224537037037}] |
| sharp_box | hier_6-12-24_none_huffman | 12,212 | 7,888 | 11,896 | 0.0088 | 0.0282 | 11.30 | 0.0000 | 0.952 | 0.967 | True | 0.02958 | 0.0304 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 320, 'codes': {'symbol_stream_bytes': 184, 'bitstream_bytes': 125, 'table_bytes': 51, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 149.2962962962963}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1636, 'codes': {'symbol_stream_bytes': 1500, 'bitstream_bytes': 1313, 'table_bytes': 179, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 97.52546296296296}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 9289, 'codes': {'symbol_stream_bytes': 9153, 'bitstream_bytes': 8883, 'table_bytes': 262, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 128.41811342592592}] |
| sharp_box | hier_6-12-24_delta_x_huffman | 11,574 | 8,220 | 11,252 | 0.0088 | 0.0282 | 11.30 | 0.0000 | 0.952 | 0.967 | True | 0.02761 | 0.0348 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 334, 'codes': {'symbol_stream_bytes': 195, 'bitstream_bytes': 120, 'table_bytes': 67, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 30.40740740740741}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1628, 'codes': {'symbol_stream_bytes': 1489, 'bitstream_bytes': 1262, 'table_bytes': 219, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 8.997685185185185}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 8638, 'codes': {'symbol_stream_bytes': 8499, 'bitstream_bytes': 8201, 'table_bytes': 290, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 5.54224537037037}] |
| repeated_structures | independent_q8_zlib | 11,642 | 11,535 | 11,306 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.00111 | 0.0046 | None |
| repeated_structures | independent_q8_huffman | 14,076 | 13,113 | 13,734 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.02355 | 0.0212 | None |
| repeated_structures | independent_q8_arithmetic | 14,047 | 13,903 | 13,699 | 0.0056 | 0.0092 | 10.26 | 0.0000 | 0.970 | 0.989 | True | 0.06468 | 0.0562 | None |
| repeated_structures | hier_12-24_none_zlib | 14,375 | 13,976 | 14,059 | 0.0055 | 0.0089 | 10.43 | 0.0000 | 0.939 | 0.979 | True | 0.00188 | 0.0086 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 2241, 'codes': {'symbol_stream_bytes': 2108, 'bitstream_bytes': 2108, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 133.19907407407408}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 11362, 'codes': {'symbol_stream_bytes': 11229, 'bitstream_bytes': 11229, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 183.2466724537037}] |
| repeated_structures | hier_12-24_delta_x_zlib | 12,268 | 11,880 | 11,946 | 0.0055 | 0.0089 | 10.43 | 0.0000 | 0.939 | 0.979 | True | 0.00195 | 0.0075 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1510, 'codes': {'symbol_stream_bytes': 1374, 'bitstream_bytes': 1374, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 13.052083333333334}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 9980, 'codes': {'symbol_stream_bytes': 9844, 'bitstream_bytes': 9844, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 7.785011574074074}] |
| repeated_structures | hier_12-24_none_huffman | 13,173 | 12,261 | 12,851 | 0.0055 | 0.0089 | 10.43 | 0.0000 | 0.939 | 0.979 | True | 0.02471 | 0.0251 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 2243, 'codes': {'symbol_stream_bytes': 2107, 'bitstream_bytes': 1633, 'table_bytes': 466, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 133.19907407407408}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 10147, 'codes': {'symbol_stream_bytes': 10011, 'bitstream_bytes': 9665, 'table_bytes': 338, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 183.2466724537037}] |
| repeated_structures | hier_12-24_delta_x_huffman | 12,842 | 11,660 | 12,514 | 0.0055 | 0.0089 | 10.43 | 0.0000 | 0.939 | 0.979 | True | 0.03646 | 0.0230 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1674, 'codes': {'symbol_stream_bytes': 1535, 'bitstream_bytes': 1249, 'table_bytes': 278, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 13.052083333333334}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 10376, 'codes': {'symbol_stream_bytes': 10237, 'bitstream_bytes': 9777, 'table_bytes': 452, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 7.785011574074074}] |
| repeated_structures | hier_6-12-24_none_zlib | 13,892 | 13,258 | 13,572 | 0.0055 | 0.0090 | 10.40 | 0.0000 | 0.939 | 0.979 | True | 0.00436 | 0.0162 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 476, 'codes': {'symbol_stream_bytes': 343, 'bitstream_bytes': 343, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 136.73611111111111}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2148, 'codes': {'symbol_stream_bytes': 2015, 'bitstream_bytes': 2015, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 191.47280092592592}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 10301, 'codes': {'symbol_stream_bytes': 10168, 'bitstream_bytes': 10168, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 185.3837528935185}] |
| repeated_structures | hier_6-12-24_delta_x_zlib | 12,422 | 11,798 | 12,096 | 0.0055 | 0.0090 | 10.40 | 0.0000 | 0.939 | 0.979 | True | 0.00376 | 0.0137 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 430, 'codes': {'symbol_stream_bytes': 294, 'bitstream_bytes': 294, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 26.40277777777778}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2091, 'codes': {'symbol_stream_bytes': 1955, 'bitstream_bytes': 1955, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 16.74074074074074}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 8936, 'codes': {'symbol_stream_bytes': 8800, 'bitstream_bytes': 8800, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 7.865234375}] |
| repeated_structures | hier_6-12-24_none_huffman | 13,586 | 12,297 | 13,260 | 0.0055 | 0.0090 | 10.40 | 0.0000 | 0.939 | 0.979 | True | 0.03033 | 0.0415 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 587, 'codes': {'symbol_stream_bytes': 451, 'bitstream_bytes': 185, 'table_bytes': 258, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 136.73611111111111}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1895, 'codes': {'symbol_stream_bytes': 1759, 'bitstream_bytes': 1421, 'table_bytes': 330, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 191.47280092592592}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 10124, 'codes': {'symbol_stream_bytes': 9988, 'bitstream_bytes': 9638, 'table_bytes': 342, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 185.3837528935185}] |
| repeated_structures | hier_6-12-24_delta_x_huffman | 13,864 | 11,801 | 13,532 | 0.0055 | 0.0090 | 10.40 | 0.0000 | 0.939 | 0.979 | True | 0.03423 | 0.0336 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 499, 'codes': {'symbol_stream_bytes': 360, 'bitstream_bytes': 169, 'table_bytes': 183, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 26.40277777777778}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2073, 'codes': {'symbol_stream_bytes': 1934, 'bitstream_bytes': 1498, 'table_bytes': 428, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 16.74074074074074}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 10310, 'codes': {'symbol_stream_bytes': 10171, 'bitstream_bytes': 9701, 'table_bytes': 462, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 7.865234375}] |
| thin_concavity | independent_q8_zlib | 1,500 | 1,418 | 1,170 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 7.379e-04 | 0.0034 | None |
| thin_concavity | independent_q8_huffman | 11,639 | 2,795 | 11,302 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.02115 | 0.0222 | None |
| thin_concavity | independent_q8_arithmetic | 11,609 | 11,503 | 11,266 | 0.0084 | 0.0216 | 12.92 | 0.0000 | 0.946 | 0.971 | True | 0.05822 | 0.0539 | None |
| thin_concavity | hier_12-24_none_zlib | 3,010 | 2,553 | 2,700 | 0.0081 | 0.0211 | 13.10 | 0.0000 | 0.946 | 0.971 | True | 0.00207 | 0.0099 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 402, 'codes': {'symbol_stream_bytes': 269, 'bitstream_bytes': 269, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 130.19907407407408}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 1847, 'codes': {'symbol_stream_bytes': 1714, 'bitstream_bytes': 1714, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 107.26851851851852}] |
| thin_concavity | hier_12-24_delta_x_zlib | 3,609 | 3,164 | 3,293 | 0.0081 | 0.0211 | 13.10 | 0.0000 | 0.946 | 0.971 | True | 0.00198 | 0.0102 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 407, 'codes': {'symbol_stream_bytes': 271, 'bitstream_bytes': 271, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 11.277777777777779}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 2433, 'codes': {'symbol_stream_bytes': 2297, 'bitstream_bytes': 2297, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 4.599247685185185}] |
| thin_concavity | hier_12-24_none_huffman | 10,856 | 3,582 | 10,539 | 0.0081 | 0.0211 | 13.10 | 0.0000 | 0.946 | 0.971 | True | 0.01936 | 0.0254 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1355, 'codes': {'symbol_stream_bytes': 1219, 'bitstream_bytes': 1104, 'table_bytes': 107, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 130.19907407407408}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 8724, 'codes': {'symbol_stream_bytes': 8588, 'bitstream_bytes': 8401, 'table_bytes': 179, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 107.26851851851852}] |
| thin_concavity | hier_12-24_delta_x_huffman | 7,590 | 4,183 | 7,268 | 0.0081 | 0.0211 | 13.10 | 0.0000 | 0.946 | 0.971 | True | 0.01451 | 0.0206 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 760, 'codes': {'symbol_stream_bytes': 621, 'bitstream_bytes': 530, 'table_bytes': 83, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 11.277777777777779}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 6050, 'codes': {'symbol_stream_bytes': 5911, 'bitstream_bytes': 5633, 'table_bytes': 270, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 4.599247685185185}] |
| thin_concavity | hier_6-12-24_none_zlib | 4,472 | 3,806 | 4,158 | 0.0081 | 0.0210 | 13.09 | 0.0000 | 0.946 | 0.971 | True | 0.00202 | 0.0110 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 228, 'codes': {'symbol_stream_bytes': 95, 'bitstream_bytes': 95, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 132.35185185185185}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 745, 'codes': {'symbol_stream_bytes': 612, 'bitstream_bytes': 612, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 194.94675925925927}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 2545, 'codes': {'symbol_stream_bytes': 2412, 'bitstream_bytes': 2412, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 109.02184606481481}] |
| thin_concavity | hier_6-12-24_delta_x_zlib | 5,447 | 4,789 | 5,127 | 0.0081 | 0.0210 | 13.09 | 0.0000 | 0.946 | 0.971 | True | 0.00282 | 0.0111 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 236, 'codes': {'symbol_stream_bytes': 100, 'bitstream_bytes': 100, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 22.703703703703702}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 876, 'codes': {'symbol_stream_bytes': 740, 'bitstream_bytes': 740, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 16.84259259259259}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 3372, 'codes': {'symbol_stream_bytes': 3236, 'bitstream_bytes': 3236, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 4.644675925925926}] |
| thin_concavity | hier_6-12-24_none_huffman | 11,386 | 6,330 | 11,065 | 0.0081 | 0.0210 | 13.09 | 0.0000 | 0.946 | 0.971 | True | 0.01804 | 0.0251 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 288, 'codes': {'symbol_stream_bytes': 152, 'bitstream_bytes': 106, 'table_bytes': 38, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 132.35185185185185}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1559, 'codes': {'symbol_stream_bytes': 1423, 'bitstream_bytes': 1242, 'table_bytes': 173, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 194.94675925925927}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 8565, 'codes': {'symbol_stream_bytes': 8429, 'bitstream_bytes': 8222, 'table_bytes': 199, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 109.02184606481481}] |
| thin_concavity | hier_6-12-24_delta_x_huffman | 8,902 | 5,758 | 8,576 | 0.0081 | 0.0210 | 13.09 | 0.0000 | 0.946 | 0.971 | True | 0.01335 | 0.0211 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 285, 'codes': {'symbol_stream_bytes': 146, 'bitstream_bytes': 93, 'table_bytes': 45, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 22.703703703703702}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1332, 'codes': {'symbol_stream_bytes': 1193, 'bitstream_bytes': 1029, 'table_bytes': 156, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 16.84259259259259}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 6306, 'codes': {'symbol_stream_bytes': 6167, 'bitstream_bytes': 5889, 'table_bytes': 270, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 4.644675925925926}] |
| hollow_shell | independent_q8_zlib | 3,027 | 2,826 | 2,699 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 5.817e-04 | 0.0022 | None |
| hollow_shell | independent_q8_huffman | 12,732 | 5,835 | 12,397 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.02151 | 0.0197 | None |
| hollow_shell | independent_q8_arithmetic | 12,736 | 12,598 | 12,395 | 0.0013 | 0.0021 | 2.14 | 0.0000 | 1.000 | 1.000 | True | 0.09296 | 0.0975 | None |
| hollow_shell | hier_12-24_none_zlib | 3,555 | 3,080 | 3,247 | 0.0013 | 0.0021 | 2.17 | 0.0000 | 1.000 | 1.000 | True | 0.00232 | 0.0067 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 542, 'codes': {'symbol_stream_bytes': 409, 'bitstream_bytes': 409, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 101.44907407407408}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 2254, 'codes': {'symbol_stream_bytes': 2121, 'bitstream_bytes': 2121, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 112.25636574074075}] |
| hollow_shell | hier_12-24_delta_x_zlib | 6,178 | 5,637 | 5,864 | 0.0013 | 0.0021 | 2.17 | 0.0000 | 1.000 | 1.000 | True | 0.00215 | 0.0064 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1024, 'codes': {'symbol_stream_bytes': 888, 'bitstream_bytes': 888, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 13.25462962962963}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 4388, 'codes': {'symbol_stream_bytes': 4252, 'bitstream_bytes': 4252, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 4.85619212962963}] |
| hollow_shell | hier_12-24_none_huffman | 10,345 | 5,070 | 10,030 | 0.0013 | 0.0021 | 2.17 | 0.0000 | 1.000 | 1.000 | True | 0.01970 | 0.0259 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1288, 'codes': {'symbol_stream_bytes': 1152, 'bitstream_bytes': 1073, 'table_bytes': 71, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 101.44907407407408}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 8283, 'codes': {'symbol_stream_bytes': 8147, 'bitstream_bytes': 8008, 'table_bytes': 131, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 112.25636574074075}] |
| hollow_shell | hier_12-24_delta_x_huffman | 10,669 | 8,150 | 10,348 | 0.0013 | 0.0021 | 2.17 | 0.0000 | 1.000 | 1.000 | True | 0.01781 | 0.0246 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1705, 'codes': {'symbol_stream_bytes': 1566, 'bitstream_bytes': 1357, 'table_bytes': 201, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 13.25462962962963}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 8183, 'codes': {'symbol_stream_bytes': 8044, 'bitstream_bytes': 7752, 'table_bytes': 284, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 4.85619212962963}] |
| hollow_shell | hier_6-12-24_none_zlib | 3,827 | 3,130 | 3,515 | 0.0013 | 0.0021 | 2.20 | 0.0000 | 1.000 | 1.000 | True | 0.00203 | 0.0053 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 227, 'codes': {'symbol_stream_bytes': 94, 'bitstream_bytes': 94, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 119.03703703703704}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 532, 'codes': {'symbol_stream_bytes': 399, 'bitstream_bytes': 399, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 88.14351851851852}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 2117, 'codes': {'symbol_stream_bytes': 1984, 'bitstream_bytes': 1984, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 111.86747685185185}] |
| hollow_shell | hier_6-12-24_delta_x_zlib | 5,938 | 5,234 | 5,620 | 0.0013 | 0.0021 | 2.20 | 0.0000 | 1.000 | 1.000 | True | 0.00187 | 0.0056 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 287, 'codes': {'symbol_stream_bytes': 151, 'bitstream_bytes': 151, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 28.333333333333332}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 882, 'codes': {'symbol_stream_bytes': 746, 'bitstream_bytes': 746, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 7.8125}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 3818, 'codes': {'symbol_stream_bytes': 3682, 'bitstream_bytes': 3682, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 4.8295717592592595}] |
| hollow_shell | hier_6-12-24_none_huffman | 10,468 | 5,155 | 10,149 | 0.0013 | 0.0021 | 2.20 | 0.0000 | 1.000 | 1.000 | True | 0.01701 | 0.0206 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 245, 'codes': {'symbol_stream_bytes': 109, 'bitstream_bytes': 82, 'table_bytes': 19, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 119.03703703703704}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1188, 'codes': {'symbol_stream_bytes': 1052, 'bitstream_bytes': 980, 'table_bytes': 64, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 88.14351851851852}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 8067, 'codes': {'symbol_stream_bytes': 7931, 'bitstream_bytes': 7798, 'table_bytes': 125, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 111.86747685185185}] |
| hollow_shell | hier_6-12-24_delta_x_huffman | 10,486 | 7,180 | 10,161 | 0.0013 | 0.0021 | 2.20 | 0.0000 | 1.000 | 1.000 | True | 0.01700 | 0.0200 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 335, 'codes': {'symbol_stream_bytes': 196, 'bitstream_bytes': 127, 'table_bytes': 61, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 28.333333333333332}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1418, 'codes': {'symbol_stream_bytes': 1279, 'bitstream_bytes': 1126, 'table_bytes': 145, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 7.8125}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 7764, 'codes': {'symbol_stream_bytes': 7625, 'bitstream_bytes': 7362, 'table_bytes': 255, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 4.8295717592592595}] |
| curved_ripple | independent_q8_zlib | 7,584 | 7,530 | 7,255 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 7.703e-04 | 0.0034 | None |
| curved_ripple | independent_q8_huffman | 13,738 | 13,156 | 13,402 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.02347 | 0.0236 | None |
| curved_ripple | independent_q8_arithmetic | 13,722 | 13,561 | 13,380 | 0.0085 | 0.0343 | 12.97 | 0.0000 | 0.973 | 0.965 | True | 0.06725 | 0.0568 | None |
| curved_ripple | hier_12-24_none_zlib | 9,450 | 9,047 | 9,141 | 0.0086 | 0.0357 | 12.92 | 0.0000 | 0.973 | 0.965 | True | 0.00220 | 0.0072 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1272, 'codes': {'symbol_stream_bytes': 1139, 'bitstream_bytes': 1139, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 142.44675925925927}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 7416, 'codes': {'symbol_stream_bytes': 7283, 'bitstream_bytes': 7283, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 142.0708912037037}] |
| curved_ripple | hier_12-24_delta_x_zlib | 14,449 | 14,055 | 14,133 | 0.0086 | 0.0357 | 12.92 | 0.0000 | 0.973 | 0.965 | True | 0.00211 | 0.0064 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1754, 'codes': {'symbol_stream_bytes': 1618, 'bitstream_bytes': 1618, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 15.344328703703704}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 11920, 'codes': {'symbol_stream_bytes': 11784, 'bitstream_bytes': 11784, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 6.076967592592593}] |
| curved_ripple | hier_12-24_none_huffman | 14,439 | 12,115 | 14,123 | 0.0086 | 0.0357 | 12.92 | 0.0000 | 0.973 | 0.965 | True | 0.02388 | 0.0266 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 2123, 'codes': {'symbol_stream_bytes': 1987, 'bitstream_bytes': 1581, 'table_bytes': 398, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 142.44675925925927}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 11538, 'codes': {'symbol_stream_bytes': 11402, 'bitstream_bytes': 10964, 'table_bytes': 430, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 142.0708912037037}] |
| curved_ripple | hier_12-24_delta_x_huffman | 13,815 | 12,451 | 13,493 | 0.0086 | 0.0357 | 12.92 | 0.0000 | 0.973 | 0.965 | True | 0.02444 | 0.0232 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1789, 'codes': {'symbol_stream_bytes': 1650, 'bitstream_bytes': 1341, 'table_bytes': 301, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 15.344328703703704}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 11239, 'codes': {'symbol_stream_bytes': 11100, 'bitstream_bytes': 10454, 'table_bytes': 638, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 6.076967592592593}] |
| curved_ripple | hier_6-12-24_none_zlib | 9,925 | 9,285 | 9,612 | 0.0086 | 0.0358 | 12.90 | 0.0000 | 0.979 | 0.972 | True | 0.00208 | 0.0064 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 346, 'codes': {'symbol_stream_bytes': 213, 'bitstream_bytes': 213, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 144.30555555555554}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1296, 'codes': {'symbol_stream_bytes': 1163, 'bitstream_bytes': 1163, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 172.20717592592592}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 7326, 'codes': {'symbol_stream_bytes': 7193, 'bitstream_bytes': 7193, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 142.8353587962963}] |
| curved_ripple | hier_6-12-24_delta_x_zlib | 15,277 | 14,651 | 14,957 | 0.0086 | 0.0358 | 12.90 | 0.0000 | 0.979 | 0.972 | True | 0.00198 | 0.0064 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 413, 'codes': {'symbol_stream_bytes': 277, 'bitstream_bytes': 277, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 30.63888888888889}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2136, 'codes': {'symbol_stream_bytes': 2000, 'bitstream_bytes': 2000, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 15.306712962962964}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 11759, 'codes': {'symbol_stream_bytes': 11623, 'bitstream_bytes': 11623, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 6.110894097222222}] |
| curved_ripple | hier_6-12-24_none_huffman | 14,949 | 13,762 | 14,629 | 0.0086 | 0.0358 | 12.90 | 0.0000 | 0.979 | 0.972 | True | 0.03602 | 0.0592 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 479, 'codes': {'symbol_stream_bytes': 343, 'bitstream_bytes': 170, 'table_bytes': 165, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 144.30555555555554}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1955, 'codes': {'symbol_stream_bytes': 1819, 'bitstream_bytes': 1487, 'table_bytes': 324, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 172.20717592592592}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 11539, 'codes': {'symbol_stream_bytes': 11403, 'bitstream_bytes': 10955, 'table_bytes': 440, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 142.8353587962963}] |
| curved_ripple | hier_6-12-24_delta_x_huffman | 14,974 | 13,006 | 14,648 | 0.0086 | 0.0358 | 12.90 | 0.0000 | 0.979 | 0.972 | True | 0.03969 | 0.0827 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 543, 'codes': {'symbol_stream_bytes': 404, 'bitstream_bytes': 167, 'table_bytes': 229, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 30.63888888888889}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2211, 'codes': {'symbol_stream_bytes': 2072, 'bitstream_bytes': 1540, 'table_bytes': 524, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 15.306712962962964}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 11236, 'codes': {'symbol_stream_bytes': 11097, 'bitstream_bytes': 10445, 'table_bytes': 644, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 6.110894097222222}] |
| rabbit | independent_q8_zlib | 13,380 | 13,322 | 13,057 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 9.357e-04 | 0.0036 | None |
| rabbit | independent_q8_huffman | 13,856 | 13,200 | 13,527 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.03515 | 0.0258 | None |
| rabbit | independent_q8_arithmetic | 13,838 | 13,686 | 13,503 | 0.0070 | 0.0285 | 11.86 | 0.0000 | 0.941 | 0.953 | True | 0.06454 | 0.0582 | None |
| rabbit | hier_12-24_none_zlib | 17,206 | 16,797 | 16,903 | 0.0066 | 0.0257 | 11.83 | 0.0000 | 0.938 | 0.950 | True | 0.00197 | 0.0095 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 2314, 'codes': {'symbol_stream_bytes': 2181, 'bitstream_bytes': 2181, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 120.38888888888889}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 14132, 'codes': {'symbol_stream_bytes': 13999, 'bitstream_bytes': 13999, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 151.32342303240742}] |
| rabbit | hier_12-24_delta_x_zlib | 15,772 | 15,366 | 15,463 | 0.0066 | 0.0257 | 11.83 | 0.0000 | 0.938 | 0.950 | True | 0.00216 | 0.0086 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1775, 'codes': {'symbol_stream_bytes': 1639, 'bitstream_bytes': 1639, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 13.96701388888889}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 13230, 'codes': {'symbol_stream_bytes': 13094, 'bitstream_bytes': 13094, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 6.469835069444445}] |
| rabbit | hier_12-24_none_huffman | 14,295 | 13,324 | 13,986 | 0.0066 | 0.0257 | 11.83 | 0.0000 | 0.938 | 0.950 | True | 0.02415 | 0.0299 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 2208, 'codes': {'symbol_stream_bytes': 2072, 'bitstream_bytes': 1614, 'table_bytes': 450, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 120.38888888888889}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 11315, 'codes': {'symbol_stream_bytes': 11179, 'bitstream_bytes': 10729, 'table_bytes': 442, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 151.32342303240742}] |
| rabbit | hier_12-24_delta_x_huffman | 13,740 | 12,814 | 13,425 | 0.0066 | 0.0257 | 11.83 | 0.0000 | 0.938 | 0.950 | True | 0.02347 | 0.0248 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1776, 'codes': {'symbol_stream_bytes': 1637, 'bitstream_bytes': 1337, 'table_bytes': 292, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 13.96701388888889}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 11185, 'codes': {'symbol_stream_bytes': 11046, 'bitstream_bytes': 10546, 'table_bytes': 492, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 6.469835069444445}] |
| rabbit | hier_6-12-24_none_zlib | 17,723 | 17,103 | 17,416 | 0.0066 | 0.0253 | 11.85 | 0.0000 | 0.938 | 0.950 | True | 0.00237 | 0.0091 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 479, 'codes': {'symbol_stream_bytes': 346, 'bitstream_bytes': 346, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 127.35185185185185}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2294, 'codes': {'symbol_stream_bytes': 2161, 'bitstream_bytes': 2161, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 149.0775462962963}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 13996, 'codes': {'symbol_stream_bytes': 13863, 'bitstream_bytes': 13863, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 149.00708912037038}] |
| rabbit | hier_6-12-24_delta_x_zlib | 16,749 | 16,120 | 16,436 | 0.0066 | 0.0253 | 11.85 | 0.0000 | 0.938 | 0.950 | True | 0.00203 | 0.0083 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 452, 'codes': {'symbol_stream_bytes': 316, 'bitstream_bytes': 316, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 28.64814814814815}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2243, 'codes': {'symbol_stream_bytes': 2107, 'bitstream_bytes': 2107, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 13.309606481481481}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 13092, 'codes': {'symbol_stream_bytes': 12956, 'bitstream_bytes': 12956, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 6.393735532407407}] |
| rabbit | hier_6-12-24_none_huffman | 14,896 | 13,625 | 14,583 | 0.0066 | 0.0253 | 11.85 | 0.0000 | 0.938 | 0.950 | True | 0.02282 | 0.0290 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 598, 'codes': {'symbol_stream_bytes': 462, 'bitstream_bytes': 186, 'table_bytes': 268, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 127.35185185185185}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2049, 'codes': {'symbol_stream_bytes': 1913, 'bitstream_bytes': 1501, 'table_bytes': 404, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 149.0775462962963}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 11280, 'codes': {'symbol_stream_bytes': 11144, 'bitstream_bytes': 10686, 'table_bytes': 450, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 149.00708912037038}] |
| rabbit | hier_6-12-24_delta_x_huffman | 14,860 | 13,516 | 14,541 | 0.0066 | 0.0253 | 11.85 | 0.0000 | 0.938 | 0.950 | True | 0.02404 | 0.0255 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 578, 'codes': {'symbol_stream_bytes': 439, 'bitstream_bytes': 184, 'table_bytes': 247, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 28.64814814814815}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2149, 'codes': {'symbol_stream_bytes': 2010, 'bitstream_bytes': 1532, 'table_bytes': 470, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 13.309606481481481}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 11156, 'codes': {'symbol_stream_bytes': 11017, 'bitstream_bytes': 10513, 'table_bytes': 496, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 6.393735532407407}] |
| parametric_wave | independent_q8_zlib | 5,448 | 5,383 | 5,117 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 6.927e-04 | 0.0025 | None |
| parametric_wave | independent_q8_huffman | 13,878 | 11,305 | 13,540 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.02218 | 0.0218 | None |
| parametric_wave | independent_q8_arithmetic | 13,866 | 13,651 | 13,522 | 0.0035 | 0.0111 | 6.02 | 0.0000 | 1.000 | 1.000 | True | 0.09952 | 0.0529 | None |
| parametric_wave | hier_12-24_none_zlib | 6,132 | 5,711 | 5,821 | 0.0036 | 0.0118 | 5.69 | 0.0000 | 0.983 | 0.981 | True | 0.00334 | 0.0106 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 996, 'codes': {'symbol_stream_bytes': 863, 'bitstream_bytes': 863, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 143.6689814814815}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 4375, 'codes': {'symbol_stream_bytes': 4242, 'bitstream_bytes': 4242, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 154.21122685185185}] |
| parametric_wave | hier_12-24_delta_x_zlib | 11,636 | 11,240 | 11,318 | 0.0036 | 0.0118 | 5.69 | 0.0000 | 0.983 | 0.981 | True | 0.00300 | 0.0098 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1708, 'codes': {'symbol_stream_bytes': 1572, 'bitstream_bytes': 1572, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 15.74074074074074}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 9155, 'codes': {'symbol_stream_bytes': 9019, 'bitstream_bytes': 9019, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 6.598234953703703}] |
| parametric_wave | hier_12-24_none_huffman | 12,696 | 10,535 | 12,378 | 0.0036 | 0.0118 | 5.69 | 0.0000 | 0.983 | 0.981 | True | 0.03708 | 0.0432 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 2050, 'codes': {'symbol_stream_bytes': 1914, 'bitstream_bytes': 1558, 'table_bytes': 348, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 143.6689814814815}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 9869, 'codes': {'symbol_stream_bytes': 9733, 'bitstream_bytes': 9447, 'table_bytes': 278, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 154.21122685185185}] |
| parametric_wave | hier_12-24_delta_x_huffman | 12,116 | 10,942 | 11,792 | 0.0036 | 0.0118 | 5.69 | 0.0000 | 0.983 | 0.981 | True | 0.02440 | 0.0297 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1806, 'codes': {'symbol_stream_bytes': 1667, 'bitstream_bytes': 1364, 'table_bytes': 295, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 15.74074074074074}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 9525, 'codes': {'symbol_stream_bytes': 9386, 'bitstream_bytes': 8880, 'table_bytes': 498, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 6.598234953703703}] |
| parametric_wave | hier_6-12-24_none_zlib | 6,421 | 5,758 | 6,106 | 0.0036 | 0.0118 | 5.67 | 0.0000 | 1.000 | 1.000 | True | 0.00241 | 0.0076 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 295, 'codes': {'symbol_stream_bytes': 162, 'bitstream_bytes': 162, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 145.92592592592592}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 965, 'codes': {'symbol_stream_bytes': 832, 'bitstream_bytes': 832, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 184.89814814814815}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 4204, 'codes': {'symbol_stream_bytes': 4071, 'bitstream_bytes': 4071, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 154.29484953703704}] |
| parametric_wave | hier_6-12-24_delta_x_zlib | 11,740 | 11,114 | 11,418 | 0.0036 | 0.0118 | 5.67 | 0.0000 | 1.000 | 1.000 | True | 0.00234 | 0.0076 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 433, 'codes': {'symbol_stream_bytes': 297, 'bitstream_bytes': 297, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 31.541666666666668}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2102, 'codes': {'symbol_stream_bytes': 1966, 'bitstream_bytes': 1966, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 16.63946759259259}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 8237, 'codes': {'symbol_stream_bytes': 8101, 'bitstream_bytes': 8101, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 6.611617476851852}] |
| parametric_wave | hier_6-12-24_none_huffman | 12,860 | 10,265 | 12,538 | 0.0036 | 0.0118 | 5.67 | 0.0000 | 1.000 | 1.000 | True | 0.02572 | 0.0326 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 395, 'codes': {'symbol_stream_bytes': 259, 'bitstream_bytes': 152, 'table_bytes': 99, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 145.92592592592592}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1774, 'codes': {'symbol_stream_bytes': 1638, 'bitstream_bytes': 1391, 'table_bytes': 239, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 184.89814814814815}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 9716, 'codes': {'symbol_stream_bytes': 9580, 'bitstream_bytes': 9296, 'table_bytes': 276, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 154.29484953703704}] |
| parametric_wave | hier_6-12-24_delta_x_huffman | 13,028 | 10,910 | 12,700 | 0.0036 | 0.0118 | 5.67 | 0.0000 | 1.000 | 1.000 | True | 0.02501 | 0.0306 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 553, 'codes': {'symbol_stream_bytes': 414, 'bitstream_bytes': 177, 'table_bytes': 229, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 31.541666666666668}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 2102, 'codes': {'symbol_stream_bytes': 1963, 'bitstream_bytes': 1475, 'table_bytes': 480, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 16.63946759259259}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 9390, 'codes': {'symbol_stream_bytes': 9251, 'bitstream_bytes': 8743, 'table_bytes': 500, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 6.611617476851852}] |
| mixed_smooth_sharp | independent_q8_zlib | 6,776 | 6,420 | 6,442 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 9.607e-04 | 0.0038 | None |
| mixed_smooth_sharp | independent_q8_huffman | 13,730 | 11,188 | 13,389 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.02871 | 0.0296 | None |
| mixed_smooth_sharp | independent_q8_arithmetic | 13,715 | 13,560 | 13,368 | 0.0193 | 0.0664 | 15.21 | 0.0000 | 1.000 | 1.000 | True | 0.08058 | 0.0700 | None |
| mixed_smooth_sharp | hier_12-24_none_zlib | 8,865 | 8,160 | 8,551 | 0.0201 | 0.0704 | 15.11 | 0.0000 | 1.000 | 1.000 | True | 0.00190 | 0.0086 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1229, 'codes': {'symbol_stream_bytes': 1096, 'bitstream_bytes': 1096, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 138.34953703703704}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 6868, 'codes': {'symbol_stream_bytes': 6735, 'bitstream_bytes': 6735, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 163.98553240740742}] |
| mixed_smooth_sharp | hier_12-24_delta_x_zlib | 7,430 | 6,919 | 7,110 | 0.0201 | 0.0704 | 15.11 | 0.0000 | 1.000 | 1.000 | True | 0.00196 | 0.0074 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 966, 'codes': {'symbol_stream_bytes': 830, 'bitstream_bytes': 830, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 13.724537037037036}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 5691, 'codes': {'symbol_stream_bytes': 5555, 'bitstream_bytes': 5555, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 6.993778935185185}] |
| mixed_smooth_sharp | hier_12-24_none_huffman | 12,942 | 11,362 | 12,621 | 0.0201 | 0.0704 | 15.11 | 0.0000 | 1.000 | 1.000 | True | 0.02128 | 0.0276 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1956, 'codes': {'symbol_stream_bytes': 1820, 'bitstream_bytes': 1498, 'table_bytes': 314, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 138.34953703703704}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 10203, 'codes': {'symbol_stream_bytes': 10067, 'bitstream_bytes': 9743, 'table_bytes': 316, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 163.98553240740742}] |
| mixed_smooth_sharp | hier_12-24_delta_x_huffman | 11,825 | 9,951 | 11,498 | 0.0201 | 0.0704 | 15.11 | 0.0000 | 1.000 | 1.000 | True | 0.01844 | 0.0248 | [{'level': 0, 'N': 12, 'block': 4, 'payload_bytes': 1498, 'codes': {'symbol_stream_bytes': 1359, 'bitstream_bytes': 1187, 'table_bytes': 164, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 13.724537037037036}, {'level': 1, 'N': 24, 'block': 4, 'payload_bytes': 9538, 'codes': {'symbol_stream_bytes': 9399, 'bitstream_bytes': 9097, 'table_bytes': 294, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 6.993778935185185}] |
| mixed_smooth_sharp | hier_6-12-24_none_zlib | 9,391 | 8,479 | 9,073 | 0.0200 | 0.0699 | 15.14 | 0.0000 | 1.000 | 1.000 | True | 0.00278 | 0.0108 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 318, 'codes': {'symbol_stream_bytes': 185, 'bitstream_bytes': 185, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 140.1851851851852}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1302, 'codes': {'symbol_stream_bytes': 1169, 'bitstream_bytes': 1169, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 162.38425925925927}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 6809, 'codes': {'symbol_stream_bytes': 6676, 'bitstream_bytes': 6676, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 163.60069444444446}] |
| mixed_smooth_sharp | hier_6-12-24_delta_x_zlib | 7,701 | 6,955 | 7,377 | 0.0200 | 0.0699 | 15.14 | 0.0000 | 1.000 | 1.000 | True | 0.00319 | 0.0130 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 309, 'codes': {'symbol_stream_bytes': 173, 'bitstream_bytes': 173, 'table_bytes': 0, 'symbol_stream_raw_bytes': 432}, 'mean_abs_residual': 27.425925925925927}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1160, 'codes': {'symbol_stream_bytes': 1024, 'bitstream_bytes': 1024, 'table_bytes': 0, 'symbol_stream_raw_bytes': 3456}, 'mean_abs_residual': 14.101851851851851}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 5261, 'codes': {'symbol_stream_bytes': 5125, 'bitstream_bytes': 5125, 'table_bytes': 0, 'symbol_stream_raw_bytes': 27648}, 'mean_abs_residual': 6.998408564814815}] |
| mixed_smooth_sharp | hier_6-12-24_none_huffman | 13,230 | 11,680 | 12,905 | 0.0200 | 0.0699 | 15.14 | 0.0000 | 1.000 | 1.000 | True | 0.03245 | 0.0431 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 368, 'codes': {'symbol_stream_bytes': 232, 'bitstream_bytes': 141, 'table_bytes': 83, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 140.1851851851852}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1704, 'codes': {'symbol_stream_bytes': 1568, 'bitstream_bytes': 1335, 'table_bytes': 225, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 162.38425925925927}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 10179, 'codes': {'symbol_stream_bytes': 10043, 'bitstream_bytes': 9717, 'table_bytes': 318, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 163.60069444444446}] |
| mixed_smooth_sharp | hier_6-12-24_delta_x_huffman | 12,523 | 10,401 | 12,192 | 0.0200 | 0.0699 | 15.14 | 0.0000 | 1.000 | 1.000 | True | 0.02903 | 0.0630 | [{'level': 0, 'N': 6, 'block': 2, 'payload_bytes': 367, 'codes': {'symbol_stream_bytes': 228, 'bitstream_bytes': 137, 'table_bytes': 83, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 27.425925925925927}, {'level': 1, 'N': 12, 'block': 4, 'payload_bytes': 1699, 'codes': {'symbol_stream_bytes': 1560, 'bitstream_bytes': 1329, 'table_bytes': 223, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 14.101851851851851}, {'level': 2, 'N': 24, 'block': 4, 'payload_bytes': 9471, 'codes': {'symbol_stream_bytes': 9332, 'bitstream_bytes': 9026, 'table_bytes': 298, 'symbol_stream_raw_bytes': None}, 'mean_abs_residual': 6.998408564814815}] |

| shape | H fine bits/sym | H residual bits/sym | H residual|coarse bits/sym | coarse predictability | MI bits |
| --- | --- | --- | --- | --- | --- |
| sphere | 6.949 | 5.075 | 3.756 | 0.260 | 18241.7 |
| torus | 7.486 | 5.060 | 4.120 | 0.186 | 12999.3 |
| mechanical_assembly | 7.402 | 5.795 | 5.195 | 0.103 | 8282.0 |
| aircraft_assembly | 7.620 | 6.353 | 5.876 | 0.075 | 6587.2 |
| repeated_architecture | 6.666 | 6.575 | 5.779 | 0.121 | 11005.6 |
| terrain | 7.715 | 5.672 | 5.264 | 0.072 | 5644.2 |
| sharp_box | 6.868 | 4.947 | 4.437 | 0.103 | 7055.9 |
| repeated_structures | 7.556 | 5.534 | 4.841 | 0.125 | 9576.1 |
| thin_concavity | 6.244 | 4.613 | 3.866 | 0.162 | 10334.4 |
| hollow_shell | 6.898 | 4.492 | 3.432 | 0.236 | 14658.4 |
| curved_ripple | 7.372 | 6.318 | 5.912 | 0.064 | 5622.9 |
| rabbit | 7.441 | 6.155 | 5.773 | 0.062 | 5284.8 |
| parametric_wave | 7.455 | 5.359 | 4.829 | 0.099 | 7327.8 |
| mixed_smooth_sharp | 7.370 | 5.569 | 4.972 | 0.107 | 8252.9 |

## 11. E9 — Joint rate-distortion optimization

Joint sweep over grid resolution, quantization bit depth, spatial predictor, entropy coder and Lagrangian per-block allocation on all 14 shapes; complete serialized bytes vs surface/balanced distortion Pareto fronts and lambda selections computed; baseline best target-feasible container bytes compared on the same shapes.

- **sphere** (27 points): frontier RMS 5, balanced 6; target-constrained min `rdgrid_N12_b4_delta_linear_zlib` `608` B RMS `0.0080`; baseline best target `structural_program_p2` `287` B; lambda selections `{'lambda_5e+03': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+04': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_1e+05': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_5e+05': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+06': 'rdgrid_N16_b6_delta_linear_zlib'}`.
- **torus** (27 points): frontier RMS 7, balanced 7; target-constrained min `rdgrid_N12_b4_delta_linear_zlib` `601` B RMS `0.0127`; baseline best target `structural_program_p2` `320` B; lambda selections `{'lambda_5e+03': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+04': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_1e+05': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_5e+05': 'rdgrid_N16_b6_delta_linear_zlib', 'lambda_2e+06': 'rdgrid_N16_b6_delta_linear_zlib'}`.
- **mechanical_assembly** (27 points): frontier RMS 8, balanced 8; target-constrained min `rdgrid_N16_b6_delta_linear_zlib` `1101` B RMS `0.0237`; baseline best target `usir_grid_d18` `4665` B; lambda selections `{'lambda_5e+03': 'rdgrid_N12_b4_none_zlib', 'lambda_2e+04': 'rdgrid_N12_b4_none_zlib', 'lambda_1e+05': 'rdgrid_N16_b6_delta_linear_zlib', 'lambda_5e+05': 'rdgrid_N24_b4_none_zlib', 'lambda_2e+06': 'rdgrid_N24_b6_delta_linear_zlib'}`.
- **aircraft_assembly** (27 points): frontier RMS 5, balanced 4; target-constrained min `rdgrid_N24_b4_none_zlib` `2632` B RMS `0.0249`; baseline best target `None` `None` B; lambda selections `{'lambda_5e+03': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+04': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_1e+05': 'rdgrid_N24_b4_none_zlib', 'lambda_5e+05': 'rdgrid_N24_b4_none_zlib', 'lambda_2e+06': 'rdgrid_N24_b4_none_zlib'}`.
- **repeated_architecture** (27 points): frontier RMS 5, balanced 6; target-constrained min `rdgrid_N16_b4_none_zlib` `727` B RMS `0.0208`; baseline best target `usir_grid_d18` `2819` B; lambda selections `{'lambda_5e+03': 'rdgrid_N12_b4_none_zlib', 'lambda_2e+04': 'rdgrid_N12_b4_none_zlib', 'lambda_1e+05': 'rdgrid_N16_b4_none_zlib', 'lambda_5e+05': 'rdgrid_N24_b4_none_zlib', 'lambda_2e+06': 'rdgrid_N24_b4_none_zlib'}`.
- **terrain** (27 points): frontier RMS 6, balanced 6; target-constrained min `rdgrid_N16_b4_delta_linear_zlib` `962` B RMS `0.0188`; baseline best target `usir_grid_d12` `3192` B; lambda selections `{'lambda_5e+03': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+04': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_1e+05': 'rdgrid_N16_b4_delta_linear_zlib', 'lambda_5e+05': 'rdgrid_N12_b6_delta_linear_zlib', 'lambda_2e+06': 'rdgrid_N16_b6_delta_linear_zlib'}`.
- **sharp_box** (27 points): frontier RMS 4, balanced 4; target-constrained min `rdgrid_N12_b4_delta_linear_zlib` `563` B RMS `0.0212`; baseline best target `usir_grid_d18` `2662` B; lambda selections `{'lambda_5e+03': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+04': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_1e+05': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_5e+05': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+06': 'rdgrid_N24_b6_delta_linear_zlib'}`.
- **repeated_structures** (27 points): frontier RMS 6, balanced 5; target-constrained min `rdgrid_N16_b4_delta_linear_zlib` `1261` B RMS `0.0192`; baseline best target `structural_program_p2` `422` B; lambda selections `{'lambda_5e+03': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+04': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_1e+05': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_5e+05': 'rdgrid_N16_b4_delta_linear_zlib', 'lambda_2e+06': 'rdgrid_N24_b4_none_zlib'}`.
- **thin_concavity** (27 points): frontier RMS 5, balanced 6; target-constrained min `rdgrid_N16_b4_delta_linear_zlib` `547` B RMS `0.0122`; baseline best target `structural_program_p2` `336` B; lambda selections `{'lambda_5e+03': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+04': 'rdgrid_N16_b4_delta_linear_zlib', 'lambda_1e+05': 'rdgrid_N16_b4_delta_linear_zlib', 'lambda_5e+05': 'rdgrid_N16_b4_delta_linear_zlib', 'lambda_2e+06': 'rdgrid_N24_b6_delta_linear_zlib'}`.
- **hollow_shell** (27 points): frontier RMS 8, balanced 8; target-constrained min `rdgrid_N12_b4_delta_linear_zlib` `642` B RMS `0.0157`; baseline best target `compact_rbf_32` `1167` B; lambda selections `{'lambda_5e+03': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+04': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_1e+05': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_5e+05': 'rdgrid_N16_b6_delta_linear_zlib', 'lambda_2e+06': 'rdgrid_N16_b8_delta_linear_zlib'}`.
- **curved_ripple** (27 points): frontier RMS 7, balanced 6; target-constrained min `rdgrid_N12_b4_delta_linear_zlib` `749` B RMS `0.0241`; baseline best target `usir_grid_d12` `4262` B; lambda selections `{'lambda_5e+03': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+04': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_1e+05': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_5e+05': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+06': 'rdgrid_N16_b6_delta_linear_zlib'}`.
- **rabbit** (27 points): frontier RMS 4, balanced 5; target-constrained min `rdgrid_N16_b6_delta_linear_zlib` `2348` B RMS `0.0099`; baseline best target `usir_grid_d18` `14847` B; lambda selections `{'lambda_5e+03': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+04': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_1e+05': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_5e+05': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+06': 'rdgrid_N16_b6_delta_linear_zlib'}`.
- **parametric_wave** (27 points): frontier RMS 7, balanced 7; target-constrained min `rdgrid_N12_b4_delta_linear_zlib` `840` B RMS `0.0142`; baseline best target `local_taylor_3x3x3_d3` `1889` B; lambda selections `{'lambda_5e+03': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+04': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_1e+05': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_5e+05': 'rdgrid_N12_b6_delta_linear_zlib', 'lambda_2e+06': 'rdgrid_N16_b6_delta_linear_zlib'}`.
- **mixed_smooth_sharp** (27 points): frontier RMS 5, balanced 5; target-constrained min `rdgrid_N24_b6_delta_linear_zlib` `3168` B RMS `0.0178`; baseline best target `usir_grid_d18` `3904` B; lambda selections `{'lambda_5e+03': 'rdgrid_N12_b4_delta_linear_zlib', 'lambda_2e+04': 'rdgrid_N12_b6_delta_linear_zlib', 'lambda_1e+05': 'rdgrid_N12_b6_delta_linear_zlib', 'lambda_5e+05': 'rdgrid_N24_b6_delta_linear_zlib', 'lambda_2e+06': 'rdgrid_N24_b6_delta_linear_zlib'}`.

| lambda rule | mean zlib B | mean RMS | mean max | target pass /14 | selected methods |
| --- | --- | --- | --- | --- | --- |
| lambda_5e+03 | 717 | 0.0681 | 0.2504 | 6 | {'rdgrid_N12_b4_delta_linear_zlib': 12, 'rdgrid_N12_b4_none_zlib': 2} |
| lambda_2e+04 | 741 | 0.0485 | 0.1883 | 7 | {'rdgrid_N12_b4_delta_linear_zlib': 10, 'rdgrid_N12_b4_none_zlib': 2, 'rdgrid_N12_b6_delta_linear_zlib': 1, 'rdgrid_N16_b4_delta_linear_zlib': 1} |
| lambda_1e+05 | 920 | 0.0246 | 0.0703 | 11 | {'rdgrid_N12_b4_delta_linear_zlib': 8, 'rdgrid_N12_b6_delta_linear_zlib': 1, 'rdgrid_N16_b4_delta_linear_zlib': 2, 'rdgrid_N16_b4_none_zlib': 1, 'rdgrid_N16_b6_delta_linear_zlib': 1, 'rdgrid_N24_b4_none_zlib': 1} |
| lambda_5e+05 | 1,239 | 0.0156 | 0.0444 | 13 | {'rdgrid_N12_b4_delta_linear_zlib': 4, 'rdgrid_N12_b6_delta_linear_zlib': 2, 'rdgrid_N16_b4_delta_linear_zlib': 2, 'rdgrid_N16_b6_delta_linear_zlib': 2, 'rdgrid_N24_b4_none_zlib': 3, 'rdgrid_N24_b6_delta_linear_zlib': 1} |
| lambda_2e+06 | 1,731 | 0.0108 | 0.0314 | 14 | {'rdgrid_N16_b6_delta_linear_zlib': 6, 'rdgrid_N16_b8_delta_linear_zlib': 1, 'rdgrid_N24_b4_none_zlib': 3, 'rdgrid_N24_b6_delta_linear_zlib': 4} |

## 12. E10 — Joint storage and GPU execution optimization

Four fixed-width GPU-ready grid formats (fp32, packed fp16, block-scaled int8, block-scaled int4) executed as actual Vulkan/SPIR-V compute shaders for field eval and fixed-camera ray marching on four representative shapes; serialized ITG1 bytes, GPU buffer bytes, decode time, GPU time, SPIR-V instruction counts, RADV resources, CPU/GPU agreement and fp32-reference hit-mask/depth agreement measured. Pareto front and weighted storage+GPU selections computed.

| shape | mode | ser raw B | ser zlib B | GPU data B | GPU frac fp32 | quant err max | eval ms | march ms | hit frac | SPIR-V instr | mem ops | branch ops | VGPR | SGPR | spills | CPU/GPU eval diff | hit IoU vs fp32 | depth diff vs fp32 | CPU decode s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | fp32 | 55,542 | 4,233 | 55,296 | 1.000 | 0.00000 | 0.00612 | 0.06168 | 0.03993055555555555 | 255 | 28 | 17 | 24 | 128 | 0 | 9.566e-08 | 1.0000 | 0.000000 | 6.301e-05 |
| sphere | fp16 | 27,894 | 3,227 | 27,648 | 0.500 | 2.222e-04 | 0.00560 | 0.07156 | 0.03993055555555555 | 375 | 28 | 41 | 32 | 128 | 0 | 7.786e-05 | 1.0000 | 8.583e-06 | 5.133e-05 |
| sphere | int8 | 3,554 | 3,362 | 15,552 | 0.281 | 5.392e-04 | 0.00864 | 0.06960 | 0.03993055555555555 | 511 | 60 | 17 | 32 | 128 | 0 | 3.923e-04 | 1.0000 | 0.002256 | 0.00143 |
| sphere | int4 | 2,334 | 2,199 | 8,640 | 0.156 | 0.00919 | 0.00940 | 0.22098 | 0.041087962962962965 | 511 | 60 | 17 | 32 | 128 | 0 | 0.00609696 | 0.9718 | 0.033712 | 0.00134 |
| rabbit | fp32 | 55,542 | 50,100 | 55,296 | 1.000 | 0.00000 | 0.01140 | 0.01800 | 0.038483796296296294 | 255 | 28 | 17 |  |  |  | 9.988e-08 | 1.0000 | 0.000000 | 6.303e-05 |
| rabbit | fp16 | 27,894 | 24,182 | 27,648 | 0.500 | 2.439e-04 | 0.00524 | 0.07472 | 0.038483796296296294 | 375 | 28 | 41 |  |  |  | 1.392e-04 | 1.0000 | 1.550e-05 | 7.092e-05 |
| rabbit | int8 | 19,512 | 19,475 | 15,552 | 0.281 | 5.387e-04 | 0.00680 | 0.13556 | 0.038483796296296294 | 511 | 60 | 17 |  |  |  | 3.276e-04 | 1.0000 | 0.002421 | 0.00155 |
| rabbit | int4 | 8,738 | 8,625 | 8,640 | 0.156 | 0.00927 | 0.01805 | 0.96325 | 0.03819444444444445 | 511 | 60 | 17 |  |  |  | 0.00718739 | 0.9776 | 0.029410 | 0.00147 |
| aircraft_assembly | fp32 | 55,553 | 26,154 | 55,296 | 1.000 | 0.00000 | 0.00608 | 0.02156 | 0.02546296296296296 | 255 | 28 | 17 |  |  |  | 1.132e-07 | 1.0000 | 0.000000 | 6.481e-05 |
| aircraft_assembly | fp16 | 27,905 | 13,052 | 27,648 | 0.500 | 2.441e-04 | 0.00444 | 0.01172 | 0.02546296296296296 | 375 | 28 | 41 |  |  |  | 1.374e-04 | 1.0000 | 7.153e-06 | 4.227e-05 |
| aircraft_assembly | int8 | 12,087 | 11,940 | 15,552 | 0.281 | 5.399e-04 | 0.02410 | 0.33256 | 0.025752314814814815 | 511 | 60 | 17 |  |  |  | 3.380e-04 | 0.9888 | 0.002124 | 0.00163 |
| aircraft_assembly | int4 | 5,792 | 5,639 | 8,640 | 0.156 | 0.00922 | 0.00944 | 0.07652 | 0.02488425925925926 | 511 | 60 | 17 |  |  |  | 0.00647616 | 0.9773 | 0.135343 | 0.00199 |
| sharp_box | fp32 | 55,545 | 5,259 | 55,296 | 1.000 | 0.00000 | 0.00628 | 0.23980 | 0.02199074074074074 | 255 | 28 | 17 |  |  |  | 1.134e-07 | 1.0000 | 0.000000 | 6.275e-05 |
| sharp_box | fp16 | 27,897 | 2,390 | 27,648 | 0.500 | 2.430e-04 | 0.00588 | 0.12968 | 0.02199074074074074 | 375 | 28 | 41 |  |  |  | 8.900e-05 | 1.0000 | 1.669e-05 | 4.540e-05 |
| sharp_box | int8 | 3,113 | 2,959 | 15,552 | 0.281 | 5.106e-04 | 0.01028 | 0.12020 | 0.02199074074074074 | 511 | 60 | 17 |  |  |  | 3.080e-04 | 1.0000 | 0.007369 | 0.00206 |
| sharp_box | int4 | 2,051 | 1,920 | 8,640 | 0.156 | 0.00884 | 0.01840 | 0.52992 | 0.02199074074074074 | 511 | 60 | 17 |  |  |  | 0.00525281 | 0.9487 | 0.119252 | 0.00157 |

| format | mean ser zlib B | mean GPU data B | mean eval ms | mean march ms | mean instructions | mean quant err | min hit IoU | mean CPU decode s | GPU ok/4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp32 | 21,436 | 55,296 | 0.00747 | 0.08526 | 255.0 | 0.00000 | 1.0000 | 6.340e-05 | 4 |
| fp16 | 10,713 | 27,648 | 0.00529 | 0.07192 | 375.0 | 2.383e-04 | 1.0000 | 5.248e-05 | 4 |
| int8 | 9,434 | 15,552 | 0.01245 | 0.16448 | 511.0 | 5.321e-04 | 0.9888 | 0.00167 | 4 |
| int4 | 4,596 | 8,640 | 0.01382 | 0.44767 | 511.0 | 0.00913 | 0.9487 | 0.00159 | 4 |

- **sphere**: Pareto storage/GPU points `[{'mode': 'int4', 'serialized_zlib_bytes': 2199, 'gpu_data_bytes': 8640, 'gpu_march_ms': 0.22098}, {'mode': 'fp16', 'serialized_zlib_bytes': 3227, 'gpu_data_bytes': 27648, 'gpu_march_ms': 0.07156}, {'mode': 'int8', 'serialized_zlib_bytes': 3362, 'gpu_data_bytes': 15552, 'gpu_march_ms': 0.0696}, {'mode': 'fp32', 'serialized_zlib_bytes': 4233, 'gpu_data_bytes': 55296, 'gpu_march_ms': 0.06168}]`; weighted selections `{'lambda_1e+04': {'mode': 'fp16', 'serialized_zlib_bytes': 3227, 'gpu_data_bytes': 27648, 'gpu_march_ms': 0.07156, 'gpu_eval_ms': 0.0056, 'quant_error_max': 0.0002222290096378643}, 'lambda_1e+05': {'mode': 'int8', 'serialized_zlib_bytes': 3362, 'gpu_data_bytes': 15552, 'gpu_march_ms': 0.0696, 'gpu_eval_ms': 0.00864, 'quant_error_max': 0.0005392264503581573}, 'lambda_1e+06': {'mode': 'fp32', 'serialized_zlib_bytes': 4233, 'gpu_data_bytes': 55296, 'gpu_march_ms': 0.06168, 'gpu_eval_ms': 0.00612, 'quant_error_max': 0.0}}`.
- **rabbit**: Pareto storage/GPU points `[{'mode': 'int4', 'serialized_zlib_bytes': 8625, 'gpu_data_bytes': 8640, 'gpu_march_ms': 0.96325}, {'mode': 'int8', 'serialized_zlib_bytes': 19475, 'gpu_data_bytes': 15552, 'gpu_march_ms': 0.13556}, {'mode': 'fp16', 'serialized_zlib_bytes': 24182, 'gpu_data_bytes': 27648, 'gpu_march_ms': 0.07472}, {'mode': 'fp32', 'serialized_zlib_bytes': 50100, 'gpu_data_bytes': 55296, 'gpu_march_ms': 0.018}]`; weighted selections `{'lambda_1e+04': {'mode': 'int4', 'serialized_zlib_bytes': 8625, 'gpu_data_bytes': 8640, 'gpu_march_ms': 0.96325, 'gpu_eval_ms': 0.01805, 'quant_error_max': 0.009270442189074357}, 'lambda_1e+05': {'mode': 'fp16', 'serialized_zlib_bytes': 24182, 'gpu_data_bytes': 27648, 'gpu_march_ms': 0.07472, 'gpu_eval_ms': 0.00524, 'quant_error_max': 0.00024388039626921376}, 'lambda_1e+06': {'mode': 'fp32', 'serialized_zlib_bytes': 50100, 'gpu_data_bytes': 55296, 'gpu_march_ms': 0.018, 'gpu_eval_ms': 0.0114, 'quant_error_max': 0.0}}`.
- **aircraft_assembly**: Pareto storage/GPU points `[{'mode': 'int4', 'serialized_zlib_bytes': 5639, 'gpu_data_bytes': 8640, 'gpu_march_ms': 0.07652}, {'mode': 'fp16', 'serialized_zlib_bytes': 13052, 'gpu_data_bytes': 27648, 'gpu_march_ms': 0.01172}]`; weighted selections `{'lambda_1e+04': {'mode': 'int4', 'serialized_zlib_bytes': 5639, 'gpu_data_bytes': 8640, 'gpu_march_ms': 0.07652, 'gpu_eval_ms': 0.00944, 'quant_error_max': 0.009224115485481577}, 'lambda_1e+05': {'mode': 'int4', 'serialized_zlib_bytes': 5639, 'gpu_data_bytes': 8640, 'gpu_march_ms': 0.07652, 'gpu_eval_ms': 0.00944, 'quant_error_max': 0.009224115485481577}, 'lambda_1e+06': {'mode': 'fp16', 'serialized_zlib_bytes': 13052, 'gpu_data_bytes': 27648, 'gpu_march_ms': 0.01172, 'gpu_eval_ms': 0.00444, 'quant_error_max': 0.0002441218899533748}}`.
- **sharp_box**: Pareto storage/GPU points `[{'mode': 'int4', 'serialized_zlib_bytes': 1920, 'gpu_data_bytes': 8640, 'gpu_march_ms': 0.52992}, {'mode': 'fp16', 'serialized_zlib_bytes': 2390, 'gpu_data_bytes': 27648, 'gpu_march_ms': 0.12968}, {'mode': 'int8', 'serialized_zlib_bytes': 2959, 'gpu_data_bytes': 15552, 'gpu_march_ms': 0.1202}]`; weighted selections `{'lambda_1e+04': {'mode': 'fp16', 'serialized_zlib_bytes': 2390, 'gpu_data_bytes': 27648, 'gpu_march_ms': 0.12968, 'gpu_eval_ms': 0.00588, 'quant_error_max': 0.0002430387917324861}, 'lambda_1e+05': {'mode': 'int8', 'serialized_zlib_bytes': 2959, 'gpu_data_bytes': 15552, 'gpu_march_ms': 0.1202, 'gpu_eval_ms': 0.01028, 'quant_error_max': 0.00051064449764332}, 'lambda_1e+06': {'mode': 'int8', 'serialized_zlib_bytes': 2959, 'gpu_data_bytes': 15552, 'gpu_march_ms': 0.1202, 'gpu_eval_ms': 0.01028, 'quant_error_max': 0.00051064449764332}}`.

## 13. Ablations

### 13.1 Cross-experiment composition
| component | experiment | mean zlib B | mean RMS | mean max | decode s | ratio vs fp32 grid | target pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| existing_float32_grid | existing_baselines | 17,653 | 0.0087 | 0.0306 | 7.716e-05 | 1.000 |  |
| uniform_q8_zlib | conditional_spatial_coding | 5,449 | 0.0086 | 0.0288 | 6.280e-04 | 0.309 |  |
| uniform_q8_huffman | conditional_spatial_coding | 8,592 | 0.0086 | 0.0288 | 0.02244 | 0.487 |  |
| uniform_q8_arithmetic | conditional_spatial_coding | 13,253 | 0.0086 | 0.0288 | 0.05981 | 0.751 |  |
| spatial_delta_linear_q8_zlib | conditional_spatial_coding | 3,755 | 0.0086 | 0.0288 | 5.630e-04 | 0.213 |  |
| spatial_delta_linear_q8_huffman | conditional_spatial_coding | 5,848 | 0.0086 | 0.0288 | 0.01311 | 0.331 |  |
| spatial_delta_linear_q8_arithmetic | conditional_spatial_coding | 8,473 | 0.0086 | 0.0288 | 0.04342 | 0.480 |  |
| spatial_delta_linear_q8_context_huffman | conditional_spatial_coding | 6,006 | 0.0086 | 0.0288 | 0.01664 | 0.340 |  |
| sparse_residual_delta_linear_zlib_sparse1 | predictive_residual_coding | 3,785 | 2.7631 | 3.0466 | 5.118e-04 | 0.214 |  |
| sparse_residual_delta_linear_huffman_sparse1 | predictive_residual_coding | 5,554 | 2.7631 | 3.0466 | 0.01354 | 0.315 |  |
| hierarchical_6_12_24_none_zlib | hierarchical_entropy_coding | 7,742 | 0.0087 | 0.0306 | 0.00232 | 0.439 |  |
| hierarchical_6_12_24_delta_x_huffman | hierarchical_entropy_coding | 10,012 | 0.0087 | 0.0306 | 0.02461 | 0.567 |  |
| adaptive_uniform_bitpack_b6 | adaptive_quantization | 4,688 | 0.0090 | 0.0306 | 0.01552 | 0.266 |  |
| adaptive_feature_bitpack_mean6 | adaptive_quantization | 4,884 | 0.0088 | 0.0312 | 0.01525 | 0.277 |  |
| adaptive_sensitivity_bitpack_mean6 | adaptive_quantization | 4,856 | 0.0087 | 0.0288 | 0.01492 | 0.275 |  |
| adaptive_sensitivity_alloc_mean6 | sensitivity_bit_allocation | 4,856 | 0.0087 | 0.0288 | 0.01432 | 0.275 |  |
| adaptive_sensitivity_alloc_mean5 | sensitivity_bit_allocation | 3,841 | 0.0090 | 0.0309 | 0.01392 | 0.218 |  |
| dictionary_huffman_q8 | entropy_structural_compression | 6,943 | 0.0086 | 0.0288 | 9.681e-04 | 0.393 |  |
| structural_payload_zlib | entropy_structural_compression | 345 | 0.0452 | 0.1075 | 1.254e-05 | 0.020 |  |
| mdl_error_only | mdl_representation_selection | 5,097 | 0.0076 | 0.0299 | 0.00129 | 0.289 | 13 |
| mdl_parameter_count | mdl_representation_selection | 340 | 0.0452 | 0.1075 | 2.126e-04 | 0.019 | 4 |
| mdl_mdl_model_only_ablation | mdl_representation_selection | 2,141 | 0.0135 | 0.0437 | 3.407e-04 | 0.121 | 12 |
| mdl_mdl_bytes_target | mdl_representation_selection | 1,577 | 0.0171 | 0.0612 | 8.141e-04 | 0.089 | 9 |
| mdl_mdl_decoder_aware | mdl_representation_selection | 1,635 | 0.0167 | 0.0566 | 7.208e-04 | 0.093 | 10 |
| mdl_mdl_rate_distortion_constrained_beta1e4 | mdl_representation_selection | 1,583 | 0.0161 | 0.0597 | 9.151e-04 | 0.090 | 9 |

### 13.2 Technique isolations
| isolation | mean byte/RMS delta |
| --- | --- |
| prediction_savings_delta_linear_vs_none_zlib_bytes | 1694.43 |
| entropy_coder_huffman_vs_zlib_q8 | -3143.14 |
| context_conditioning_delta_linear_huffman_bytes | -158.00 |
| adaptive_sensitivity_vs_uniform_b6_bytes | -168.29 |
| adaptive_sensitivity_vs_uniform_b6_rms | -3.150e-04 |
| dictionary_vs_independent_q8_huffman_bytes | 1649.50 |

### 13.3 Parameter precision sensitivity
| perturbation | mean RMS delta vs 6-bit baseline |
| --- | --- |
| q_offset_0.5lsb | 0.005977 |
| q_offset_1.0lsb | 0.013366 |
| scale_bits_16 | -1.640e-05 |
| scale_bits_12 | -1.640e-05 |
| scale_bits_8 | -2.268e-04 |

## 14. Practical information-limit estimator

Categories are explicit: **conditional lower bounds** are construction-based conditional on stated shape classes and constants; **statistical estimates** depend on finite-sample grid models; **practical** bytes are measured serialized codecs. They are never interchangeable.

| shape | area | K p95/2 | C0 bound bits | C2 bound bits | analytic bits | strongest LB B | entropy est B | USIR d18 B | best practical B | best RMS | USIR/LB | USIR/best | predictability | structural reuse | best entropy predictor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | 2.644 | 2.17 | 84.0 | 1.0 | 5.75 | 10.62 | 6735 | 2,941 | 269 | 8.345e-09 | 276.8 | 10.93 | 0.219 | 0.000 | delta_x |
| torus | 1.804 | 4.63 | 57.0 | 1.0 | 5.75 | 7.25 | 6674 | 4,499 | 305 | 0.0012 | 620.6 | 14.75 | 0.250 | 0.000 | delta_x |
| mechanical_assembly | 1.667 | 848.34 | 53.0 | 53.0 | — | 6.75 | 5253 | 4,665 | 1,101 | 0.0237 | 691.1 | 4.24 | 0.267 | 0.241 | delta_x |
| aircraft_assembly | 0.779 | 153.60 | 24.0 | 23.0 | — | 3.25 | 6314 | 8,330 | 2,632 | 0.0249 | 2563.1 | 3.16 | 0.243 | 0.000 | delta_x |
| repeated_architecture | 6.575 | 201.67 | 209.0 | 209.0 | — | 26.25 | 6631 | 2,819 | 727 | 0.0208 | 107.4 | 3.88 | 0.187 | 0.236 | delta_x |
| terrain | 3.695 | 59.02 | 117.0 | 43.0 | — | 14.82 | 3807 | 7,119 | 962 | 0.0188 | 480.3 | 7.40 | 0.290 | 0.000 | delta_x |
| sharp_box | 1.868 | 707.10 | 59.0 | 59.0 | — | 7.50 | 3972 | 2,662 | 563 | 0.0212 | 354.9 | 4.73 | 0.388 | 0.315 | delta_x |
| repeated_structures | 0.635 | 11.24 | 20.0 | 1.0 | — | 2.79 | 6038 | 12,841 | 395 | 0.0225 | 4602.1 | 32.51 | 0.252 | 0.000 | delta_x |
| thin_concavity | 1.824 | 42.70 | 58.0 | 15.0 | — | 7.38 | 1693 | 2,440 | 322 | 0.0124 | 330.8 | 7.58 | 0.436 | 0.370 | delta_x |
| hollow_shell | 4.140 | 2.94 | 131.0 | 2.0 | — | 16.62 | 7650 | 2,954 | 642 | 0.0157 | 177.7 | 4.60 | 0.202 | 0.000 | delta_x |
| curved_ripple | 2.323 | 34.14 | 73.0 | 15.0 | — | 9.25 | 7581 | 12,045 | 749 | 0.0241 | 1302.2 | 16.08 | 0.082 | 0.000 | delta_linear |
| rabbit | 2.154 | 47.16 | 68.0 | 20.0 | — | 8.75 | 7163 | 14,847 | 1,919 | 0.0222 | 1696.8 | 7.74 | 0.172 | 0.000 | delta_x |
| parametric_wave | 1.608 | 13.90 | 51.0 | 4.0 | — | 6.50 | 7162 | 11,509 | 840 | 0.0142 | 1770.6 | 13.70 | 0.126 | 0.000 | delta_linear |
| mixed_smooth_sharp | 0.961 | 707.03 | 30.0 | 30.0 | — | 3.88 | 5634 | 3,904 | 3,038 | 0.0197 | 1007.5 | 1.29 | 0.277 | 0.000 | delta_x |

| estimator summary | value |
| --- | --- |
| target_epsilon | 0.025 |
| mean_conditional_total_bytes | 9.400954380317932 |
| mean_statistical_entropy_bytes_no_metadata | 5879.041864886848 |
| mean_spectral_estimate_bytes | 4.044642756243284 |
| mean_baseline_bytes | 6683.928571428572 |
| mean_best_practical_target_bytes | 1033.142857142857 |
| mean_predictability_fraction_context | 0.24220240662861175 |
| mean_structural_reuse_fraction | 0.0830026455026455 |
| mean_usir_baseline_over_conditional_bound | 1141.5593799278392 |
| mean_best_practical_over_conditional_bound | 188.95462978229253 |
| mean_usir_baseline_over_best_practical | 9.470297260427978 |
| note | Ratios compare measured serialized bytes against conditional or statistical estimates; they are not proofs of optimality or distance to a universal Shannon limit. |

Per-shape epsilon sweep and detailed bound assumptions are in `practical_estimator.rows[].conditional_lower_bounds.epsilon_sweep`.

## 15. Evidence-based recommendations

1. Treat conditional packing bounds as sanity checks/diagnostic scales, not as achievable targets: actual complete serialized bytes are dominated by metadata, sampling/interpolation error and decoder-ready structures, especially for small objects.
2. Use MDL/two-part description selection with actual complete container bytes and validation constraints rather than parameter count or error-only selection; on this benchmark it sharply reduces bytes relative to error-only choice at a documented accuracy trade-off.
3. Exploit spatial prediction and LZ/entropy coding together: delta predictors reduce residual entropy substantially, while zlib's long-range matching often beats order-0 Huffman/arithmetic on smooth quantized grids; context-conditioned models must include table/stream overhead and may not pay off at this scale.
4. Allocate precision by geometric sensitivity under low bit budgets (4-5 bits/block), where uniform quantization degrades surface/thin features sharply; at higher budgets interpolation error dominates and adaptive gains shrink.
5. Choose hierarchical multiresolution coding only when coarse prediction residual entropy plus per-level metadata beats independent coding; measure actual complete bytes including all level headers and tables.
6. Jointly optimize rate and GPU execution with fixed-width packed formats: smaller packed data can increase shader decode instructions/register pressure and does not automatically reduce ray-march time; select formats per object/GPU cost trade-off.
7. Preserve production .sdfc compatibility and keep information-theoretic analysis as an isolated measurement/advisor layer; promotion into production codecs requires a validated format/decoder design and human review.

## 16. Limitations and negative results

- The benchmark uses a deterministic 14-shape analytic/sampled dataset with shared splits. Results characterize this protocol, not arbitrary production assets or all geometry classes.
- Conditional lower bounds are construction-based for specified classes (parameter packing, C^0/C^2 bump perturbations) with explicit constants/assumptions; they are conservative, not tight and not universal lower bounds. No provable optimality or distance to Shannon/Kolmogorov limits is claimed.
- Entropy estimates from finite samples (plug-in, Miller-Madow, Chao-Shen, conditional entropies, spectral effective dimension) are statistical estimates and may under- or over-estimate true information; model/table/header overhead is counted only in actual serialized bytes, not in raw entropy estimates.
- Kolmogorov complexity is uncomputable; zlib/grammar sizes are empirical upper bounds on description length, not lower bounds.
- Quantized grid coding with trilinear reconstruction is only one family; continuous analytic/parametric primitives can be orders of magnitude smaller for exact shape classes (e.g., analytic sphere/torus parameter bounds and structural programs), and those structures are accounted for separately rather than assuming grid coding represents all geometry.
- Zlib/LZ77 exploits long-range repetition strongly on smooth quantized grids; order-0 Huffman/arithmetic and simple context models can be larger at the same nominal bit depth. Context table/stream overhead is included and sometimes exceeds conditional entropy gains.
- Adaptive sensitivity allocation uses an encoder-side geometric importance proxy; gains depend on bit budget and shape and are modest at high bit rates where trilinear interpolation error dominates. Metadata precision (float32 scales/minima) is included.
- Vulkan timings are single-machine observations on an AMD RADV Rembrandt device subject to shared-machine load; fixed-width GPU formats are actual packed shaders, while entropy-coded file decoding occurs on the CPU into GPU buffers and is measured separately.
- The MDL selection experiment uses a finite candidate pool and a small residual grid; it improves the error/rate trade-off under the tested pool but is not a globally optimal MDL encoder.
- No production codec, shader, runtime, .sdfc/FLDD asset, or prior prompt artifact is modified; this is an isolated research prototype.

## 17. Reproducibility and files

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tools/report_prototypes/information_theory/run_information_theory.py
```

Wall time `120.1 s`; production baseline hash `b9a7c03822460a015ef46c029a0b038c04fe8b4073187aa8b12979138c03c9c5` over `162` files; figures under `docs/report/figures/prototypes/information_theory_*.png`; code under `tools/report_prototypes/information_theory/`; tests `tests/test_information_theory.py`.
