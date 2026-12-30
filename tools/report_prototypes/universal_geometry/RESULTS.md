# Prompt 12 — Universal Geometric Representation Discovery

Generated: `2026-12-30T16:15:14.567066+00:00` · schema `ugr12-universal-geometric-representation-results-v1` · wall time `105.8 s` · dataset hash `8c3ce747e064dc32c27d843ea31be3d0227095aad0bea0d11ac924e9cf5b1e20`.

All numbers in this document are generated from `assets/prototypes/universal_geometry_results.json` (raw measured output of this run). Every family is fitted and evaluated on the same deterministic 14-shape dataset with the same validation/test splits, target thresholds, storage accounting (complete serialized container + zlib-6), and hardware. Unsupported metrics are explicitly `N/A`.

## Executive summary

- **Existing SDF baseline vs alternatives:** the USIR SDF baseline is the only family with `14/14` validation and `14/14` test target passes; mean test surface RMS `0.0106`, mean complete zlib size `2,313 B`.
- **Answer to "does SDF remain optimal?"** SDF remains the lowest validation-feasible byte representative on `3/14` shapes and remains on the test error–size Pareto front on `7/14` shapes. Non-SDF families beat its validation-feasible byte count on `11/14` shapes (mostly analytically decomposable or smooth/periodic shapes) and beat its test RMS on `7/14` shapes. The answer is representation-dependent, not a universal replacement.
- **Winners by validation-target + minimum bytes:** `{'structural_program': 5, 'sdf_baseline': 3, 'adaptive_region_selection': 2, 'polynomial_implicit': 1, 'rational_implicit': 2, 'local_hermite': 1}`.
- **Best non-SDF byte family:** `structural_program`; **best non-SDF mean test-RMS family:** `fourier_spectral`.
- **Joint optimization:** validation-selected joint family/precision/dictionary search selected `{'structural_program': 5, 'sdf_baseline': 3, 'adaptive_region_selection': 1, 'polynomial_implicit': 1, 'rational_implicit': 3, 'fourier_spectral': 1}` across shapes; total zlib bytes saved versus best FP32 base model `2,019 B`.
- **Actual GPU execution:** 33 representative rows measured through Vulkan/SPIR-V on `AMD Radeon Graphics (RADV REMBRANDT)`; CPU↔GPU evaluation matches to the reported max absolute differences (see GPU table). Sparse volumetric and parametric patch evaluation are much more expensive than compact field/primitive kernels on this hardware.
- **Honest negative results:** sparse occupancy is large and slow at these budgets; patch representations have large seam/normal errors and are surface-only; structural programs fail on organic/repeated complex detail; several rational/compact-RBF variants exhibit validation→test generalization gaps. Details in every experiment and in the limitations section.

## 1. Shared benchmark protocol

- **Dataset:** `ugr-benchmark-dataset-v1`, `14` shapes, deterministic hash `8c3ce747e064dc32c27d843ea31be3d0227095aad0bea0d11ac924e9cf5b1e20`, topology grid `14^3`, identical splits for every algorithm.
- **Targets:** surface RMS ≤ `0.025`, surface max ≤ `0.09`.
- **Surface deviation:** field-capable implicit models: |f(P)| / max(||grad f(P)||, 0.05) at reference surface points; surface-only patch/adaptive models: closest-point projection/chart distance to fitted surface at reference surface points
- **Field error:** V_model(P)-V_ref(P) on the shared test field split (approximate field fit; only SDF baseline is a distance-field model)
- **Topology:** sign occupancy on a 14^3 reference grid over the fitted domain; connected components/cavities via existing universal_metrics helpers; IoU and thin-feature recall recorded; only field-query models have topology (surface-only families report null/N/A)
- **Selection rule:** validation target (surface RMS <= 0.025 and max <= 0.09), then minimum complete serialized zlib bytes; if none feasible, minimum validation RMS — configuration selection uses validation metrics only; reported test error/topology/continuity never used for fitting or selection.
- **CPU timing:** median per-point evaluation timing on validation surface/field queries on host CPU; operation/cost estimates documented separately
- **GPU protocol:** width=96; height=72; iterations=3; warmup=1; eval_points=208; eval_mode=actual GLSL compute shader evaluation via Vulkan compute runner; march_mode=fixed-camera field ray march inside fitted domain box with empirical Lipschitz step factor; hit masks used for silhouette IoU; patch_mode=custom Bezier evaluation kernel plus runtime-tessellated ray-triangle intersection kernel (not SDF ray marching); adaptive_mode=actual per-region Vulkan kernels weighted by held-out query assignment share (composite, not a single fused mixed-representation dispatch); radv_shaderstats=RADV_DEBUG=shaderstats probe records VGPR/SGPR/spills when available
- **USIR profile note:** None
- **Hardware:** `{'vulkan_device': 'AMD Radeon Graphics (RADV REMBRANDT)', 'driver': 'Mesa 25.2.8-0ubuntu0.24.04.5 (LLVM 20.1.2)', 'backend': 'existing tools/report_prototypes/compiler/universal_gpu_runner.cpp + glslangValidator/SPIR-V compute', 'cpu_count': 16, 'numpy': '2.5.3', 'python': '3.12.4'}`
- **Production isolation:** all Prompt 12 code lives under tools/report_prototypes/universal_geometry; production codecs, shaders, .sdfc assets and runtime are untouched. Production baseline hash: `b9a7c03822460a015ef46c029a0b038c04fe8b4073187aa8b12979138c03c9c5` (162 files).

## 2. Dataset coverage

| shape | category | tags | feat comp | feat cav | high-freq frac | ref test comp | ref test cav |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | analytical_smooth | smooth, analytical, primitive, convex | 1 | 0 | 0.001 | 1 | 0 |
| torus | analytical_curved | smooth, analytical, curved, genus1 | 1 | 0 | 6.537e-04 | 1 | 0 |
| mechanical_assembly | mechanical_csg | mechanical, sharp, repeated, cavity, csg | 1 | 0 | 0.002 | 1 | 0 |
| aircraft_assembly | aircraft_csg | aircraft, multiscale, thin, structural, csg | 3 | 0 | 0.002 | 3 | 0 |
| vehicle | vehicle_csg | vehicle, smooth, detail, repeated, csg | 1 | 0 | 0.002 | 1 | 0 |
| repeated_architecture | architecture_csg | architecture, repeated, structural, thin, csg | 1 | 0 | 0.034 | 1 | 0 |
| terrain | terrain | terrain, multiscale, rough, large_distant | 2 | 0 | 0.032 | 2 | 0 |
| sharp_box | sharp_mechanical | sharp, mechanical, bore, csg | 1 | 0 | 0.002 | 1 | 0 |
| repeated_structures | repetition | repeated, symmetry, smooth, structural | 4 | 0 | 9.374e-04 | 4 | 0 |
| thin_concavity | thin_deep_concavity | thin, deep_concavity, high_curvature, csg | 1 | 0 | 6.371e-04 | 1 | 0 |
| hollow_shell | complex_topology | topology, cavity, complex_topology | 1 | 1 | 0.003 | 1 | 1 |
| disconnected_parts | complex_topology | topology, disconnected, complex_topology | 2 | 0 | 0.002 | 2 | 0 |
| curved_ripple | high_curvature_frequency | high_curvature, high_frequency, curved, adversarial | 1 | 0 | 0.005 | 1 | 0 |
| rabbit | organic_scanned | organic, scanned, irregular, high_detail | 3 | 0 | 0.016 | 3 | 0 |

Category counts: `{'aircraft_csg': 1, 'analytical_curved': 1, 'analytical_smooth': 1, 'architecture_csg': 1, 'complex_topology': 2, 'high_curvature_frequency': 1, 'mechanical_csg': 1, 'organic_scanned': 1, 'repetition': 1, 'sharp_mechanical': 1, 'terrain': 1, 'thin_deep_concavity': 1, 'vehicle_csg': 1}`. Coverage includes organic (`rabbit`), mechanical (`mechanical_assembly`, `sharp_box`), aircraft (`aircraft_assembly`), vehicle (`vehicle`), architecture (`repeated_architecture`), terrain (`terrain`), smooth analytic (`sphere`, `torus`), thin/high-curvature (`thin_concavity`, `curved_ripple`), repeated structures (`repeated_structures`), complex topology/cavities (`hollow_shell`, `disconnected_parts`) and mixed smooth/detailed shapes.

## 3. Representation families and capabilities

| family | label | field query | surface query | gradient | topology | exact SDF | semantics/capability note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sdf_baseline | Existing SDF baseline (USIR) | True | False | True | True | True | existing repository USIR SDF representation (analytic/CSG, grid, wavelet or adaptive region) |
| polynomial_implicit | Polynomial implicit | True | False | True | True | False | approximate scalar implicit function fitted to field values; zero set is approximate and not a distance field |
| rational_implicit | Rational implicit | True | False | True | True | False | approximate rational field P(x)/Q(x); not a distance field and may contain poles outside fitted region |
| fourier_spectral | Fourier spectral implicit | True | False | True | True | False | truncated global Fourier series approximating the scalar field; zero set is approximate |
| compact_rbf | Compact Wendland RBF | True | False | True | True | False | compact-support Wendland RBF with affine term fitted to field values; approximate implicit field |
| local_hermite | Local Hermite/Taylor cells | True | False | True | True | False | piecewise local Taylor/Hermite polynomial fitted to values and gradients; C0/C1 not guaranteed across cell faces |
| sparse_volumetric | Sparse volumetric octree | True | False | True | True | False | sparse adaptive octree occupancy/trilinear zero-set field; far/inside leaves store sign constants, not true distance |
| parametric_patches | Parametric Bezier patches | False | True | False | False | False | piecewise bicubic Bezier surface patches fitted from automatic surface decomposition; no global field/SDF query; seams n |
| structural_program | Structural CSG programs | True | False | True | True | False | automatically discovered segmented primitive CSG program evaluated as union/subtract/intersect primitive fields; approxi |
| hybrid | Hybrid base + local residual | True | False | True | True | False | global smooth implicit base field + piecewise local Taylor/Hermite residual; approximate combined field, not a certified |
| adaptive_region_selection | Adaptive region selection | False | True | False | False | False | region-decomposed adaptive selection of analytic primitive, Bezier patch, local polynomial and local compact RBF models; |

Field families are zero-set/signed-field approximations and are **not** assumed to be distance fields (only the SDF baseline carries distance-field semantics). Surface-only families (`parametric_patches`, adaptive mixed regions) expose no global field/topology query and report field/topology as `N/A`.

### Overall family summary (selected validation representative per shape, full test evaluation)

| family | shapes | mean test RMS | mean test max | mean normal° | mean zlib B | mean raw B | mean CPU µs/pt | val pass | test pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sdf_baseline | 14 | 0.0106 | 0.0283 | 8.90 | 2,313 | 15,205 | 1.29 | 14/14 | 14/14 |
| polynomial_implicit | 14 | 0.0304 | 0.1128 | 24.08 | 876 | 1,758 | 1.08 | 7/14 | 7/14 |
| rational_implicit | 14 | 0.0381 | 0.1170 | 41.91 | 889 | 1,880 | 1.14 | 8/14 | 6/14 |
| fourier_spectral | 14 | 0.0164 | 0.0741 | 24.45 | 1,638 | 4,308 | 4.93 | 10/14 | 10/14 |
| compact_rbf | 14 | 0.0291 | 0.1043 | 25.16 | 1,412 | 1,757 | 2.67 | 5/14 | 8/14 |
| local_hermite | 14 | 0.0181 | 0.0503 | 18.21 | 6,737 | 13,359 | 0.48 | 13/14 | 11/14 |
| sparse_volumetric | 14 | 0.0302 | 0.0999 | 64.17 | 25,614 | 179,797 | 169.04 | 3/14 | 1/14 |
| parametric_patches | 14 | 0.0325 | 0.0912 | 48.19 | 2,802 | 3,526 | 208.61 | 5/14 | 5/14 |
| structural_program | 14 | 0.0378 | 0.0946 | 29.10 | 87 | 90 | 0.35 | 5/14 | 4/14 |
| hybrid | 14 | 0.0254 | 0.0824 | 23.58 | 3,808 | 6,102 | 1.07 | 8/14 | 5/14 |
| adaptive_region_selection | 14 | 0.0251 | 0.0842 | 28.83 | 1,770 | 4,893 | 221.68 | 11/14 | 7/14 |

## 4. Experiment E1 — Existing SDF baseline

The repository's existing USIR SDF representations are fitted/compiled on each shape's training split and evaluated with identical test splits/metrics; family representative chosen by validation target then minimum complete serialized zlib bytes.

| shape | family | config | test RMS | test max | normal mean° | curvature err | zlib B | raw B | CPU µs/pt | fit s | field RMSE | topo IoU | target | flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | sdf_baseline | analytic_csg | 2.225e-17 | 5.551e-17 | 1.220e-07 | 0.000 | 487 | 1,129 | 0.08 | 4.636e-04 | 0.0000 | 1.000 | yes | — |
| torus | sdf_baseline | analytic_csg | 1.337e-17 | 5.551e-17 | 2.856e-06 | 0.000 | 499 | 1,146 | 0.07 | 1.129e-04 | 0.0000 | 1.000 | yes | — |
| mechanical_assembly | sdf_baseline | analytic_csg | 1.318e-15 | 9.735e-15 | 0.02 | 0.000 | 944 | 9,411 | 1.06 | 4.136e-04 | 0.0000 | 1.000 | yes | — |
| aircraft_assembly | sdf_baseline | analytic_csg | 2.044e-14 | 7.106e-14 | 4.945e-04 | 3.528e-10 | 1,848 | 30,826 | 4.01 | 0.00 | 1.695e-14 | 1.000 | yes | — |
| vehicle | sdf_baseline | grid14_fp16 | 0.0229 | 0.0504 | 18.15 | 299.176 | 3,741 | 23,412 | 1.04 | 0.00 | 0.0142 | 0.906 | yes | — |
| repeated_architecture | sdf_baseline | analytic_csg | 4.776e-16 | 3.160e-15 | 0.00 | 0.000 | 1,258 | 26,792 | 3.57 | 0.00 | 0.0000 | 1.000 | yes | — |
| terrain | sdf_baseline | grid14_fp16 | 0.0170 | 0.0573 | 13.16 | 72.369 | 4,125 | 23,404 | 1.02 | 0.01 | 0.0093 | 0.928 | yes | component_count_mismatch |
| sharp_box | sdf_baseline | grid14_fp16 | 0.0179 | 0.0573 | 12.58 | 291.536 | 1,506 | 23,412 | 1.15 | 0.00 | 0.0115 | 1.000 | yes | — |
| repeated_structures | sdf_baseline | wavelet16_fp16 | 0.0147 | 0.0248 | 16.81 | 26.853 | 5,052 | 18,076 | 1.05 | 0.00 | 0.0114 | 0.912 | yes | component_count_mismatch |
| thin_concavity | sdf_baseline | analytic_csg | 5.809e-14 | 4.347e-13 | 8.148e-05 | 0.000 | 945 | 8,820 | 0.97 | 3.990e-04 | 0.0000 | 1.000 | yes | — |
| hollow_shell | sdf_baseline | grid10_fp16 | 0.0200 | 0.0613 | 11.37 | 16.013 | 1,038 | 9,460 | 0.99 | 7.134e-04 | 0.0141 | 0.512 | yes | cavity_count_mismatch, component_count_mismatch, low_occupancy_iou |
| disconnected_parts | sdf_baseline | grid10_fp16 | 0.0185 | 0.0333 | 13.59 | 17.039 | 2,241 | 9,452 | 1.02 | 6.914e-04 | 0.0139 | 0.767 | yes | low_occupancy_iou |
| curved_ripple | sdf_baseline | grid10_fp16 | 0.0228 | 0.0631 | 19.93 | 37.129 | 2,675 | 9,452 | 0.94 | 7.734e-04 | 0.0205 | 0.915 | yes | — |
| rabbit | sdf_baseline | wavelet16_fp16 | 0.0141 | 0.0491 | 19.03 | 29.181 | 6,022 | 18,076 | 1.07 | 0.00 | 0.0088 | 0.892 | yes | component_count_mismatch |

Summary: `{'mean_test_rms': 0.010567684594850716, 'test_pass_count': 14, 'mean_zlib_bytes': 2312.9285714285716, 'mean_cpu_us': 1.2881425133885356, 'gpu_eval_ns_mean_representative': 22.37179466666667}`

GPU representative rows for the baseline:

| shape | family | tag | eval ok | eval ns/pt | eval ms | CPU/GPU max diff | march/render ok | march ms | hit frac | VGPR | SGPR | spill | SPIR-V instr | composite ns/pt | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | sdf_baseline | analytic_csg | yes | 15.2 | 0.0032 | 7.204e-08 | yes | 0.0197 | 0.0399 | 8 | 128 | 0 | 84 | — |  |
| aircraft_assembly | sdf_baseline | analytic_csg | yes | 28.5 | 0.0059 | 1.464e-07 | yes | 0.0632 | 0.0312 | 32 | 128 | 0 | 685 | — |  |
| rabbit | sdf_baseline | wavelet16_fp16 | yes | 23.5 | 0.0049 | 1.054e-07 | yes | 0.0712 | 0.0357 | 24 | 128 | 0 | 162 | — |  |

## 5. Experiment E2 — General implicit functions

Global coefficient fitting to signed reference field values on train+fit points; zero-set deviation estimated by |f|/max(|grad f|, 0.05); field-value error reported only as approximate field fit. None of these families is a true distance field; topology/sign are measured on an independent 14^3 grid and test split.

Only the existing SDF baseline is a distance-field representation; polynomial/rational/RBF/spectral functions are general implicit fields whose value scale is fitted but not guaranteed to be metric distance.

| shape | family | config | test RMS | test max | normal mean° | curvature err | zlib B | raw B | CPU µs/pt | fit s | field RMSE | topo IoU | target | flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | polynomial_implicit | poly3 | 0.0048 | 0.0118 | 1.11 | 2.136 | 556 | 983 | 0.39 | 8.181e-04 | 0.0216 | 0.911 | yes | — |
| sphere | rational_implicit | rat41 | 0.0022 | 0.0059 | 0.80 | 0.359 | 729 | 1,472 | 0.78 | 0.01 | 0.0119 | 0.955 | yes | — |
| sphere | fourier_spectral | spectral1 | 0.0075 | 0.0179 | 3.80 | 2.428 | 601 | 1,158 | 0.49 | 0.00 | 0.0176 | 0.977 | yes | — |
| sphere | compact_rbf | rbf32_10 | 0.0035 | 0.0095 | 2.18 | 0.821 | 1,036 | 1,348 | 1.32 | 0.01 | 0.0121 | 0.957 | yes | — |
| torus | polynomial_implicit | poly6 | 0.0052 | 0.0148 | 3.72 | 5.654 | 981 | 2,010 | 1.29 | 6.476e-04 | 0.0599 | 0.626 | yes | component_count_mismatch, low_occupancy_iou |
| torus | rational_implicit | rat62 | 0.0071 | 0.0151 | 4.65 | 6.756 | 1,077 | 2,358 | 1.53 | 0.01 | 148.4057 | 0.542 | yes | component_count_mismatch, low_occupancy_iou, rational_denominator_instability |
| torus | fourier_spectral | spectral2 | 0.0031 | 0.0095 | 2.59 | 3.390 | 1,168 | 2,831 | 2.27 | 0.00 | 0.0314 | 0.995 | yes | — |
| torus | compact_rbf | rbf32_10 | 0.0155 | 0.0459 | 10.12 | 5.887 | 1,034 | 1,347 | 1.37 | 0.00 | 0.0194 | 0.758 | yes | low_occupancy_iou |
| mechanical_assembly | polynomial_implicit | poly6 | 0.0598 | 0.2366 | 40.60 | 278.396 | 985 | 2,024 | 1.26 | 6.187e-04 | 0.0683 | 0.553 | no | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| mechanical_assembly | rational_implicit | rat62 | 0.0932 | 0.3242 | 53.11 | 279.310 | 1,087 | 2,372 | 1.56 | 0.01 | 0.2603 | 0.458 | no | component_count_mismatch, field_discontinuity_sampled, low_occupancy_iou, rational_denominator_instability, sign_mismatch |
| mechanical_assembly | fourier_spectral | spectral3 | 0.0174 | 0.0729 | 35.64 | 278.488 | 2,355 | 6,553 | 6.40 | 0.01 | 1.7769 | 0.096 | yes | cavity_count_mismatch, component_count_mismatch, low_occupancy_iou, sign_mismatch |
| mechanical_assembly | compact_rbf | rbf64_11 | 0.0627 | 0.3215 | 43.48 | 276.753 | 1,520 | 1,874 | 3.65 | 0.00 | 0.0261 | 0.618 | no | low_occupancy_iou, sign_mismatch |
| aircraft_assembly | polynomial_implicit | poly6 | 0.0454 | 0.1632 | 44.29 | 85.035 | 987 | 2,022 | 1.28 | 6.344e-04 | 0.0568 | 0.233 | no | component_count_mismatch, low_occupancy_iou |
| aircraft_assembly | rational_implicit | rat62 | 0.0549 | 0.2231 | 55.54 | 88.345 | 1,092 | 2,370 | 1.50 | 0.01 | 0.0938 | 0.202 | no | component_count_mismatch, low_occupancy_iou, rational_denominator_instability, sign_mismatch |
| aircraft_assembly | fourier_spectral | spectral3 | 0.0273 | 0.1253 | 62.84 | 104.520 | 2,338 | 6,551 | 9.26 | 0.01 | 2.7049 | 0.040 | no | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| aircraft_assembly | compact_rbf | rbf64_11 | 0.0384 | 0.1245 | 41.92 | 86.042 | 1,523 | 1,872 | 3.56 | 0.00 | 0.0349 | 0.402 | no | component_count_mismatch, low_occupancy_iou |
| vehicle | polynomial_implicit | poly6 | 0.0206 | 0.0577 | 24.30 | 288.464 | 979 | 2,012 | 1.29 | 6.701e-04 | 0.0935 | 0.475 | yes | component_count_mismatch, low_occupancy_iou |
| vehicle | rational_implicit | rat62 | 0.0311 | 0.1237 | 56.21 | 511.649 | 1,076 | 2,360 | 1.54 | 0.01 | 0.1097 | 0.642 | no | component_count_mismatch, low_occupancy_iou, rational_denominator_instability |
| vehicle | fourier_spectral | spectral2 | 0.0155 | 0.0374 | 22.02 | 287.201 | 1,176 | 2,833 | 2.23 | 0.04 | 0.1185 | 0.694 | yes | component_count_mismatch, low_occupancy_iou |
| vehicle | compact_rbf | rbf64_11 | 0.0189 | 0.0476 | 24.19 | 289.026 | 1,516 | 1,862 | 2.48 | 0.00 | 0.0210 | 0.805 | yes | low_occupancy_iou |
| repeated_architecture | polynomial_implicit | poly6 | 0.1023 | 0.4363 | 46.33 | 98.402 | 991 | 2,026 | 1.46 | 6.537e-04 | 0.0397 | 0.314 | no | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| repeated_architecture | rational_implicit | rat42 | 0.1194 | 0.2368 | 85.68 | 108.683 | 764 | 1,587 | 0.86 | 0.00 | 0.1353 | 0.064 | no | component_count_mismatch, low_occupancy_iou, rational_denominator_instability, sign_mismatch |
| repeated_architecture | fourier_spectral | spectral3 | 0.0240 | 0.1049 | 41.03 | 98.457 | 2,349 | 6,555 | 9.52 | 0.01 | 0.0898 | 0.323 | no | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| repeated_architecture | compact_rbf | rbf64_11 | 0.0782 | 0.3040 | 55.53 | 90.215 | 1,492 | 1,876 | 3.58 | 0.00 | 0.0449 | 0.257 | no | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| terrain | polynomial_implicit | poly6 | 0.0364 | 0.1327 | 32.24 | 79.311 | 970 | 2,012 | 1.26 | 6.544e-04 | 0.0318 | 0.663 | no | component_count_mismatch, low_occupancy_iou |
| terrain | rational_implicit | rat42 | 0.0204 | 0.0596 | 75.98 | 108.059 | 762 | 1,573 | 0.86 | 0.00 | 0.7395 | 0.354 | yes | field_discontinuity_sampled, low_occupancy_iou, rational_denominator_instability, sign_mismatch |
| terrain | fourier_spectral | spectral3 | 0.0135 | 0.0476 | 39.59 | 88.227 | 2,346 | 6,541 | 9.57 | 0.02 | 1.8332 | 0.196 | yes | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| terrain | compact_rbf | rbf64_11 | 0.0471 | 0.1853 | 33.91 | 77.947 | 1,519 | 1,862 | 2.95 | 0.00 | 0.0301 | 0.554 | no | component_count_mismatch, low_occupancy_iou |
| sharp_box | polynomial_implicit | poly6 | 0.0177 | 0.0572 | 22.62 | 295.127 | 973 | 2,014 | 1.25 | 6.450e-04 | 0.1364 | 0.418 | yes | component_count_mismatch, low_occupancy_iou |
| sharp_box | rational_implicit | rat41 | 0.0488 | 0.1375 | 35.28 | 292.461 | 725 | 1,475 | 0.79 | 0.00 | 0.0689 | 0.699 | no | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| sharp_box | fourier_spectral | spectral3 | 0.0136 | 0.0563 | 30.65 | 298.191 | 2,335 | 6,543 | 9.06 | 0.01 | 1.3474 | 0.134 | yes | cavity_count_mismatch, component_count_mismatch, low_occupancy_iou, sign_mismatch |
| sharp_box | compact_rbf | rbf64_11 | 0.0219 | 0.0588 | 24.06 | 294.120 | 1,485 | 1,864 | 3.38 | 0.00 | 0.0227 | 0.812 | yes | low_occupancy_iou |
| repeated_structures | polynomial_implicit | poly4 | 0.0275 | 0.1070 | 28.20 | 4.874 | 668 | 1,238 | 0.71 | 3.192e-04 | 0.0280 | 0.527 | no | component_count_mismatch, low_occupancy_iou |
| repeated_structures | rational_implicit | rat41 | 0.0267 | 0.0982 | 28.31 | 4.936 | 731 | 1,485 | 0.82 | 0.00 | 0.0276 | 0.537 | no | component_count_mismatch, low_occupancy_iou |
| repeated_structures | fourier_spectral | spectral2 | 0.0363 | 0.2520 | 24.33 | 7.274 | 1,185 | 2,845 | 2.19 | 0.00 | 0.1057 | 0.320 | no | component_count_mismatch, low_occupancy_iou |
| repeated_structures | compact_rbf | rbf64_11 | 0.0222 | 0.0779 | 23.77 | 4.104 | 1,529 | 1,874 | 2.64 | 0.00 | 0.0227 | 0.508 | yes | component_count_mismatch, low_occupancy_iou |
| thin_concavity | polynomial_implicit | poly6 | 0.0162 | 0.0890 | 21.14 | 76.878 | 980 | 2,019 | 1.33 | 6.307e-04 | 0.0235 | 0.613 | yes | low_occupancy_iou |
| thin_concavity | rational_implicit | rat62 | 0.0195 | 0.0763 | 32.98 | 258.377 | 1,086 | 2,367 | 1.64 | 0.01 | 0.1987 | 0.377 | yes | component_count_mismatch, low_occupancy_iou, rational_denominator_instability |
| thin_concavity | fourier_spectral | spectral2 | 0.0153 | 0.0713 | 19.35 | 75.691 | 1,182 | 2,840 | 2.19 | 0.03 | 0.0756 | 0.540 | yes | component_count_mismatch, low_occupancy_iou |
| thin_concavity | compact_rbf | rbf64_11 | 0.0195 | 0.0568 | 24.70 | 75.714 | 1,503 | 1,869 | 2.54 | 0.00 | 0.0248 | 0.693 | yes | low_occupancy_iou |
| hollow_shell | polynomial_implicit | poly6 | 0.0105 | 0.0290 | 3.87 | 13.113 | 990 | 2,017 | 1.25 | 6.925e-04 | 0.0530 | 0.512 | yes | component_count_mismatch, low_occupancy_iou |
| hollow_shell | rational_implicit | rat42 | 0.0120 | 0.0290 | 59.30 | 18.635 | 762 | 1,578 | 0.88 | 0.00 | 0.1486 | 0.451 | yes | cavity_count_mismatch, low_occupancy_iou, rational_denominator_instability, sign_mismatch |
| hollow_shell | fourier_spectral | spectral2 | 0.0089 | 0.0214 | 6.65 | 10.492 | 1,183 | 2,838 | 2.25 | 0.00 | 0.0169 | 0.869 | yes | — |
| hollow_shell | compact_rbf | rbf64_11 | 0.0097 | 0.0231 | 5.77 | 11.717 | 1,529 | 1,867 | 2.49 | 0.00 | 0.0174 | 0.870 | yes | — |
| disconnected_parts | polynomial_implicit | poly4 | 0.0169 | 0.0720 | 11.58 | 5.549 | 669 | 1,237 | 0.63 | 3.468e-04 | 0.0257 | 0.750 | yes | component_count_mismatch, low_occupancy_iou |
| disconnected_parts | rational_implicit | rat41 | 0.0175 | 0.0800 | 11.23 | 5.620 | 738 | 1,484 | 0.80 | 0.00 | 0.0296 | 0.762 | yes | low_occupancy_iou |
| disconnected_parts | fourier_spectral | spectral2 | 0.0031 | 0.0088 | 2.98 | 2.096 | 1,183 | 2,844 | 2.22 | 0.06 | 0.0406 | 0.977 | yes | — |
| disconnected_parts | compact_rbf | rbf32_10 | 0.0111 | 0.0350 | 8.83 | 4.396 | 1,039 | 1,360 | 1.38 | 0.00 | 0.0193 | 0.901 | yes | — |
| curved_ripple | polynomial_implicit | poly3 | 0.0304 | 0.0788 | 27.40 | 30.732 | 559 | 990 | 0.38 | 2.531e-04 | 0.0350 | 0.845 | no | low_occupancy_iou |
| curved_ripple | rational_implicit | rat41 | 0.0289 | 0.0815 | 30.31 | 34.585 | 736 | 1,479 | 0.90 | 0.00 | 0.0488 | 0.807 | no | component_count_mismatch, low_occupancy_iou, rational_denominator_instability, sign_mismatch |
| curved_ripple | fourier_spectral | spectral2 | 0.0327 | 0.1709 | 30.41 | 30.363 | 1,181 | 2,839 | 2.22 | 0.00 | 0.1391 | 0.558 | no | component_count_mismatch, low_occupancy_iou |
| curved_ripple | compact_rbf | rbf64_11 | 0.0295 | 0.0650 | 28.18 | 31.338 | 1,527 | 1,868 | 2.57 | 0.00 | 0.0345 | 0.859 | no | — |
| rabbit | polynomial_implicit | poly6 | 0.0317 | 0.0936 | 29.69 | 21.222 | 975 | 2,011 | 1.28 | 6.259e-04 | 0.0692 | 0.647 | no | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| rabbit | rational_implicit | rat62 | 0.0510 | 0.1474 | 57.41 | 70.460 | 1,075 | 2,359 | 1.52 | 0.01 | 0.0533 | 0.607 | no | component_count_mismatch, low_occupancy_iou, rational_denominator_instability, sign_mismatch |
| rabbit | fourier_spectral | spectral3 | 0.0114 | 0.0416 | 20.46 | 25.642 | 2,345 | 6,540 | 9.10 | 0.01 | 0.6130 | 0.224 | yes | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| rabbit | compact_rbf | rbf64_11 | 0.0290 | 0.1059 | 25.58 | 20.517 | 1,511 | 1,861 | 3.46 | 0.00 | 0.0275 | 0.775 | no | low_occupancy_iou |

Per-family summary:

| family | shapes | val pass | test pass | mean test RMS | mean zlib B | mean CPU µs/pt | topology exact | semantics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| polynomial_implicit | 14 | 7 | 7 | 0.0304 | 876 | 1.08 | 3 | approximate scalar implicit function fitted to field values; zero set is approximate and not a distance field |
| rational_implicit | 14 | 8 | 6 | 0.0381 | 889 | 1.14 | 3 | approximate rational field P(x)/Q(x); not a distance field and may contain poles outside fitted region |
| fourier_spectral | 14 | 10 | 10 | 0.0164 | 1,638 | 4.93 | 4 | truncated global Fourier series approximating the scalar field; zero set is approximate |
| compact_rbf | 14 | 5 | 8 | 0.0291 | 1,412 | 2.67 | 10 | compact-support Wendland RBF with affine term fitted to field values; approximate implicit field |

### GPU execution (E2 families)

| shape | family | tag | eval ok | eval ns/pt | eval ms | CPU/GPU max diff | march/render ok | march ms | hit frac | VGPR | SGPR | spill | SPIR-V instr | composite ns/pt | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | polynomial_implicit | poly3 | yes | 74.2 | 0.0154 | 7.272e-08 | yes | 0.3474 | 0.0405 | 24 | 128 | 0 | 470 | — |  |
| aircraft_assembly | polynomial_implicit | poly6 | yes | 226.5 | 0.0471 | 2.518e-07 | yes | 0.5736 | 0.0606 | 24 | 128 | 0 | 546 | — |  |
| rabbit | polynomial_implicit | poly6 | yes | 228.1 | 0.0474 | 3.153e-07 | yes | 0.7630 | 0.0462 | 24 | 128 | 0 | 544 | — |  |
| sphere | rational_implicit | rat41 | yes | 96.9 | 0.0202 | 1.796e-07 | yes | 0.1753 | 0.0412 | 32 | 128 | 0 | 603 | — |  |
| aircraft_assembly | rational_implicit | rat62 | yes | 309.8 | 0.0644 | 2.930e-06 | yes | 1.2316 | 0.0489 | 32 | 128 | 0 | 654 | — |  |
| rabbit | rational_implicit | rat62 | yes | 309.8 | 0.0644 | 1.429e-06 | yes | 1.2361 | 0.0518 | 32 | 128 | 0 | 654 | — |  |
| sphere | fourier_spectral | spectral1 | yes | 49.6 | 0.0103 | 8.438e-08 | yes | 0.4018 | 0.0408 | 16 | 128 | 0 | 389 | — |  |
| aircraft_assembly | fourier_spectral | spectral3 | yes | 308.6 | 0.0642 | 9.936e-06 | yes | 1.4446 | 0.1416 | 16 | 128 | 0 | 391 | — |  |
| rabbit | fourier_spectral | spectral3 | yes | 468.8 | 0.0975 | 2.940e-06 | yes | 1.4673 | 0.1351 | 16 | 128 | 0 | 391 | — |  |
| sphere | compact_rbf | rbf32_10 | yes | 73.1 | 0.0152 | 1.188e-07 | yes | 0.1675 | 0.0401 | 16 | 128 | 0 | 430 | — |  |
| aircraft_assembly | compact_rbf | rbf64_11 | yes | 131.0 | 0.0272 | 3.816e-07 | yes | 0.2220 | 0.0382 | 16 | 128 | 0 | 432 | — |  |
| rabbit | compact_rbf | rbf64_11 | yes | 131.0 | 0.0272 | 3.010e-07 | yes | 0.4381 | 0.0418 | 16 | 128 | 0 | 430 | — |  |

## 6. Experiment E3 — Parametric patch representations

Automatic spatial octree decomposition of surface-fit samples, local PCA chart parameterization, least-squares Bezier control-point fit; surface queries use nearest patch coarse grid + Gauss-Newton refinement; GPU path uses patch evaluation kernel and a separate tessellated ray-triangle intersection kernel (no SDF ray marching).

**Critical note:** Patches are surface-only and not watertight or G1-continuous; large normal/seam errors on sharp/irregular shapes are real negative results.

| shape | config | patches | deg | test RMS | test max | normal° | coverage | seam gap RMS | seam gap max | seam normal mean° | seam normal max° | zlib B | raw B | CPU µs/pt | target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | patch8_c3 | 8 | 3 | 0.0125 | 0.0580 | 5.2 | 0.929 | 0.0760 | 0.2025 | 26.4 | 160.3 | 2,151 | 2,607 | 108.3 | yes |
| torus | patch24_q2 | 24 | 2 | 0.0147 | 0.0591 | 13.4 | 0.875 | 0.0519 | 0.1894 | 45.0 | 173.8 | 3,129 | 3,776 | 224.2 | yes |
| mechanical_assembly | patch24_q2 | 24 | 2 | 0.0369 | 0.1009 | 61.1 | 0.500 | 0.0635 | 0.2154 | 91.4 | 175.7 | 2,898 | 3,790 | 237.1 | no |
| aircraft_assembly | patch24_q2 | 24 | 2 | 0.0259 | 0.1030 | 77.5 | 0.750 | 0.0702 | 0.1969 | 91.6 | 178.6 | 3,028 | 3,789 | 231.6 | no |
| vehicle | patch24_q2 | 24 | 2 | 0.0170 | 0.0346 | 34.5 | 0.786 | 0.0522 | 0.2348 | 65.9 | 175.9 | 3,121 | 3,779 | 229.2 | yes |
| repeated_architecture | patch24_q2 | 20 | 2 | 0.0739 | 0.2324 | 77.6 | 0.214 | 0.1329 | 0.3576 | 92.1 | 173.6 | 2,542 | 3,331 | 213.4 | no |
| terrain | patch24_q2 | 24 | 2 | 0.0581 | 0.1237 | 84.0 | 0.357 | 0.0923 | 0.2580 | 89.0 | 177.8 | 2,832 | 3,778 | 221.5 | no |
| sharp_box | patch24_q2 | 24 | 2 | 0.0331 | 0.0900 | 50.1 | 0.571 | 0.0636 | 0.1698 | 72.9 | 175.0 | 2,986 | 3,780 | 242.8 | no |
| repeated_structures | patch24_q2 | 24 | 2 | 0.0100 | 0.0462 | 32.0 | 0.982 | 0.0374 | 0.1533 | 66.0 | 172.5 | 3,091 | 3,792 | 225.8 | yes |
| thin_concavity | patch24_q2 | 24 | 2 | 0.0326 | 0.0747 | 66.1 | 0.536 | 0.0643 | 0.1512 | 89.3 | 174.6 | 2,995 | 3,785 | 225.7 | no |
| hollow_shell | patch24_q2 | 24 | 2 | 0.0521 | 0.1201 | 81.0 | 0.286 | 0.1018 | 0.4331 | 92.7 | 179.3 | 2,871 | 3,782 | 236.5 | no |
| disconnected_parts | patch4_c3 | 4 | 3 | 0.0246 | 0.0614 | 18.4 | 0.679 | 0.0863 | 0.1891 | 80.9 | 169.9 | 1,377 | 1,818 | 64.7 | yes |
| curved_ripple | patch24_q2 | 24 | 2 | 0.0345 | 0.0933 | 34.0 | 0.571 | 0.0860 | 0.3869 | 66.8 | 170.0 | 3,086 | 3,785 | 227.4 | no |
| rabbit | patch24_q2 | 24 | 2 | 0.0293 | 0.0793 | 39.7 | 0.661 | 0.0675 | 0.2692 | 62.0 | 173.1 | 3,124 | 3,777 | 232.4 | no |

Summary: `{'mean_test_rms': 0.03251203693102255, 'test_pass_count': 5, 'mean_zlib_bytes': 2802.214285714286, 'mean_patch_count': 21.142857142857142, 'mean_seam_gap_rms': 0.07470085968785246, 'mean_seam_normal_deg': 73.72347602456378, 'critical_note': 'Patches are surface-only and not watertight or G1-continuous; large normal/seam errors on sharp/irregular shapes are real negative results.'}`

Patch GPU path: custom Bezier evaluation kernel and tessellated ray–triangle intersection (not SDF ray marching):

| shape | family | tag | eval ok | eval ns/pt | eval ms | CPU/GPU max diff | march/render ok | march ms | hit frac | VGPR | SGPR | spill | SPIR-V instr | composite ns/pt | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | parametric_patches | patch8_c3 | yes | 30.7 | 0.0157 | 7.017e-07 | yes | 0.1241 | 0.0375 | 24 | 128 | 0 | 215 | — | direct ray-triangle intersection over a runtime-tessellated patch prox |
| aircraft_assembly | parametric_patches | patch24_q2 | yes | 6.6 | 0.0102 | 4.447e-07 | yes | 0.3614 | 0.0276 | 24 | 128 | 0 | 215 | — | direct ray-triangle intersection over a runtime-tessellated patch prox |
| rabbit | parametric_patches | patch24_q2 | yes | 1.9 | 0.0029 | 4.682e-07 | yes | 0.0832 | 0.0385 | 24 | 128 | 0 | 215 | — | direct ray-triangle intersection over a runtime-tessellated patch prox |

## 7. Experiment E4 — Polynomial and local differential representations

Global polynomial/rational fits to field values; local Hermite model fits degree-2/3 Taylor polynomials per fixed octree cell using weighted value+gradient least squares; gradients/normals and curvature proxies are evaluated independently on test surface samples.

| shape | family | config | test RMS | test max | normal mean° | curvature err | zlib B | raw B | CPU µs/pt | fit s | field RMSE | topo IoU | target | flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | polynomial_implicit | poly3 | 0.0048 | 0.0118 | 1.11 | 2.136 | 556 | 983 | 0.39 | 8.181e-04 | 0.0216 | 0.911 | yes | — |
| sphere | rational_implicit | rat41 | 0.0022 | 0.0059 | 0.80 | 0.359 | 729 | 1,472 | 0.78 | 0.01 | 0.0119 | 0.955 | yes | — |
| sphere | local_hermite | hermite_d1_c3 | 0.0192 | 0.0362 | 10.90 | 4.619 | 744 | 1,960 | 0.61 | 0.00 | 0.0196 | 0.793 | yes | low_occupancy_iou |
| torus | polynomial_implicit | poly6 | 0.0052 | 0.0148 | 3.72 | 5.654 | 981 | 2,010 | 1.29 | 6.476e-04 | 0.0599 | 0.626 | yes | component_count_mismatch, low_occupancy_iou |
| torus | rational_implicit | rat62 | 0.0071 | 0.0151 | 4.65 | 6.756 | 1,077 | 2,358 | 1.53 | 0.01 | 148.4057 | 0.542 | yes | component_count_mismatch, low_occupancy_iou, rational_denominator_instability |
| torus | local_hermite | hermite_d2_q2 | 0.0080 | 0.0230 | 8.87 | 2.004 | 1,389 | 4,440 | 0.44 | 9.327e-04 | 0.0068 | 0.917 | yes | — |
| mechanical_assembly | polynomial_implicit | poly6 | 0.0598 | 0.2366 | 40.60 | 278.396 | 985 | 2,024 | 1.26 | 6.187e-04 | 0.0683 | 0.553 | no | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| mechanical_assembly | rational_implicit | rat62 | 0.0932 | 0.3242 | 53.11 | 279.310 | 1,087 | 2,372 | 1.56 | 0.01 | 0.2603 | 0.458 | no | component_count_mismatch, field_discontinuity_sampled, low_occupancy_iou, rational_denominator_instability, sign_mismatch |
| mechanical_assembly | local_hermite | hermite_d3_q2 | 0.0107 | 0.0279 | 15.62 | 361.245 | 10,978 | 27,760 | 0.40 | 0.02 | 0.0092 | 0.703 | yes | low_occupancy_iou |
| aircraft_assembly | polynomial_implicit | poly6 | 0.0454 | 0.1632 | 44.29 | 85.035 | 987 | 2,022 | 1.28 | 6.344e-04 | 0.0568 | 0.233 | no | component_count_mismatch, low_occupancy_iou |
| aircraft_assembly | rational_implicit | rat62 | 0.0549 | 0.2231 | 55.54 | 88.345 | 1,092 | 2,370 | 1.50 | 0.01 | 0.0938 | 0.202 | no | component_count_mismatch, low_occupancy_iou, rational_denominator_instability, sign_mismatch |
| aircraft_assembly | local_hermite | hermite_d3_q2 | 0.0163 | 0.0470 | 22.81 | 91.041 | 15,951 | 27,758 | 0.40 | 0.08 | 0.0075 | 0.844 | yes | low_occupancy_iou |
| vehicle | polynomial_implicit | poly6 | 0.0206 | 0.0577 | 24.30 | 288.464 | 979 | 2,012 | 1.29 | 6.701e-04 | 0.0935 | 0.475 | yes | component_count_mismatch, low_occupancy_iou |
| vehicle | rational_implicit | rat62 | 0.0311 | 0.1237 | 56.21 | 511.649 | 1,076 | 2,360 | 1.54 | 0.01 | 0.1097 | 0.642 | no | component_count_mismatch, low_occupancy_iou, rational_denominator_instability |
| vehicle | local_hermite | hermite_d3_q2 | 0.0147 | 0.0428 | 16.19 | 294.152 | 13,808 | 27,748 | 0.49 | 0.04 | 0.0075 | 0.923 | yes | — |
| repeated_architecture | polynomial_implicit | poly6 | 0.1023 | 0.4363 | 46.33 | 98.402 | 991 | 2,026 | 1.46 | 6.537e-04 | 0.0397 | 0.314 | no | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| repeated_architecture | rational_implicit | rat42 | 0.1194 | 0.2368 | 85.68 | 108.683 | 764 | 1,587 | 0.86 | 0.00 | 0.1353 | 0.064 | no | component_count_mismatch, low_occupancy_iou, rational_denominator_instability, sign_mismatch |
| repeated_architecture | local_hermite | hermite_d3_q2 | 0.0164 | 0.0450 | 26.25 | 223.715 | 8,435 | 27,762 | 0.45 | 0.12 | 0.0107 | 0.804 | yes | component_count_mismatch, low_occupancy_iou |
| terrain | polynomial_implicit | poly6 | 0.0364 | 0.1327 | 32.24 | 79.311 | 970 | 2,012 | 1.26 | 6.544e-04 | 0.0318 | 0.663 | no | component_count_mismatch, low_occupancy_iou |
| terrain | rational_implicit | rat42 | 0.0204 | 0.0596 | 75.98 | 108.059 | 762 | 1,573 | 0.86 | 0.00 | 0.7395 | 0.354 | yes | field_discontinuity_sampled, low_occupancy_iou, rational_denominator_instability, sign_mismatch |
| terrain | local_hermite | hermite_d3_q2 | 0.0182 | 0.0938 | 18.32 | 99.865 | 21,308 | 27,748 | 0.40 | 0.25 | 0.0087 | 0.904 | no | — |
| sharp_box | polynomial_implicit | poly6 | 0.0177 | 0.0572 | 22.62 | 295.127 | 973 | 2,014 | 1.25 | 6.450e-04 | 0.1364 | 0.418 | yes | component_count_mismatch, low_occupancy_iou |
| sharp_box | rational_implicit | rat41 | 0.0488 | 0.1375 | 35.28 | 292.461 | 725 | 1,475 | 0.79 | 0.00 | 0.0689 | 0.699 | no | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| sharp_box | local_hermite | hermite_d2_c3 | 0.0235 | 0.0722 | 24.09 | 330.144 | 2,567 | 7,124 | 0.57 | 0.00 | 0.0168 | 0.755 | yes | cavity_count_mismatch, low_occupancy_iou |
| repeated_structures | polynomial_implicit | poly4 | 0.0275 | 0.1070 | 28.20 | 4.874 | 668 | 1,238 | 0.71 | 3.192e-04 | 0.0280 | 0.527 | no | component_count_mismatch, low_occupancy_iou |
| repeated_structures | rational_implicit | rat41 | 0.0267 | 0.0982 | 28.31 | 4.936 | 731 | 1,485 | 0.82 | 0.00 | 0.0276 | 0.537 | no | component_count_mismatch, low_occupancy_iou |
| repeated_structures | local_hermite | hermite_d2_c3 | 0.0161 | 0.0375 | 19.66 | 17.383 | 5,567 | 7,134 | 0.58 | 0.00 | 0.0157 | 0.529 | yes | component_count_mismatch, low_occupancy_iou |
| thin_concavity | polynomial_implicit | poly6 | 0.0162 | 0.0890 | 21.14 | 76.878 | 980 | 2,019 | 1.33 | 6.307e-04 | 0.0235 | 0.613 | yes | low_occupancy_iou |
| thin_concavity | rational_implicit | rat62 | 0.0195 | 0.0763 | 32.98 | 258.377 | 1,086 | 2,367 | 1.64 | 0.01 | 0.1987 | 0.377 | yes | component_count_mismatch, low_occupancy_iou, rational_denominator_instability |
| thin_concavity | local_hermite | hermite_d2_c3 | 0.0222 | 0.0564 | 26.96 | 71.404 | 3,516 | 7,129 | 0.57 | 0.01 | 0.0127 | 0.514 | yes | component_count_mismatch, low_occupancy_iou |
| hollow_shell | polynomial_implicit | poly6 | 0.0105 | 0.0290 | 3.87 | 13.113 | 990 | 2,017 | 1.25 | 6.925e-04 | 0.0530 | 0.512 | yes | component_count_mismatch, low_occupancy_iou |
| hollow_shell | rational_implicit | rat42 | 0.0120 | 0.0290 | 59.30 | 18.635 | 762 | 1,578 | 0.88 | 0.00 | 0.1486 | 0.451 | yes | cavity_count_mismatch, low_occupancy_iou, rational_denominator_instability, sign_mismatch |
| hollow_shell | local_hermite | hermite_d2_c3 | 0.0176 | 0.0308 | 11.36 | 17.978 | 1,946 | 7,127 | 0.59 | 0.00 | 0.0134 | 0.878 | yes | — |
| disconnected_parts | polynomial_implicit | poly4 | 0.0169 | 0.0720 | 11.58 | 5.549 | 669 | 1,237 | 0.63 | 3.468e-04 | 0.0257 | 0.750 | yes | component_count_mismatch, low_occupancy_iou |
| disconnected_parts | rational_implicit | rat41 | 0.0175 | 0.0800 | 11.23 | 5.620 | 738 | 1,484 | 0.80 | 0.00 | 0.0296 | 0.762 | yes | low_occupancy_iou |
| disconnected_parts | local_hermite | hermite_d2_q2 | 0.0134 | 0.0380 | 4.57 | 9.124 | 2,553 | 4,453 | 0.44 | 0.00 | 0.0092 | 0.837 | yes | low_occupancy_iou |
| curved_ripple | polynomial_implicit | poly3 | 0.0304 | 0.0788 | 27.40 | 30.732 | 559 | 990 | 0.38 | 2.531e-04 | 0.0350 | 0.845 | no | low_occupancy_iou |
| curved_ripple | rational_implicit | rat41 | 0.0289 | 0.0815 | 30.31 | 34.585 | 736 | 1,479 | 0.90 | 0.00 | 0.0488 | 0.807 | no | component_count_mismatch, low_occupancy_iou, rational_denominator_instability, sign_mismatch |
| curved_ripple | local_hermite | hermite_d2_q2 | 0.0288 | 0.0607 | 25.92 | 50.624 | 2,323 | 4,448 | 0.41 | 0.00 | 0.0251 | 0.876 | no | — |
| rabbit | polynomial_implicit | poly6 | 0.0317 | 0.0936 | 29.69 | 21.222 | 975 | 2,011 | 1.28 | 6.259e-04 | 0.0692 | 0.647 | no | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| rabbit | rational_implicit | rat62 | 0.0510 | 0.1474 | 57.41 | 70.460 | 1,075 | 2,359 | 1.52 | 0.01 | 0.0533 | 0.607 | no | component_count_mismatch, low_occupancy_iou, rational_denominator_instability, sign_mismatch |
| rabbit | local_hermite | hermite_d2_q2 | 0.0285 | 0.0930 | 23.48 | 48.295 | 3,237 | 4,441 | 0.40 | 0.00 | 0.0176 | 0.831 | no | low_occupancy_iou |

| family | shapes | val pass | test pass | mean test RMS | mean normal° | mean curvature err | mean zlib B | mean CPU µs/pt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| polynomial_implicit | 14 | 7 | 7 | 0.0304 | 24.08 | 91.7781 | 876 | 1.08 |
| rational_implicit | 14 | 8 | 6 | 0.0381 | 41.91 | 127.7311 | 889 | 1.14 |
| local_hermite | 14 | 13 | 11 | 0.0181 | 18.21 | 115.8281 | 6,737 | 0.48 |

### GPU execution (E4 families)

| shape | family | tag | eval ok | eval ns/pt | eval ms | CPU/GPU max diff | march/render ok | march ms | hit frac | VGPR | SGPR | spill | SPIR-V instr | composite ns/pt | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | polynomial_implicit | poly3 | yes | 74.2 | 0.0154 | 7.272e-08 | yes | 0.3474 | 0.0405 | 24 | 128 | 0 | 470 | — |  |
| aircraft_assembly | polynomial_implicit | poly6 | yes | 226.5 | 0.0471 | 2.518e-07 | yes | 0.5736 | 0.0606 | 24 | 128 | 0 | 546 | — |  |
| rabbit | polynomial_implicit | poly6 | yes | 228.1 | 0.0474 | 3.153e-07 | yes | 0.7630 | 0.0462 | 24 | 128 | 0 | 544 | — |  |
| sphere | rational_implicit | rat41 | yes | 96.9 | 0.0202 | 1.796e-07 | yes | 0.1753 | 0.0412 | 32 | 128 | 0 | 603 | — |  |
| aircraft_assembly | rational_implicit | rat62 | yes | 309.8 | 0.0644 | 2.930e-06 | yes | 1.2316 | 0.0489 | 32 | 128 | 0 | 654 | — |  |
| rabbit | rational_implicit | rat62 | yes | 309.8 | 0.0644 | 1.429e-06 | yes | 1.2361 | 0.0518 | 32 | 128 | 0 | 654 | — |  |
| sphere | local_hermite | hermite_d1_c3 | yes | 24.6 | 0.0051 | 1.027e-07 | yes | 0.0268 | 0.0422 | 32 | 128 | 0 | 501 | — |  |
| aircraft_assembly | local_hermite | hermite_d3_q2 | yes | 19.4 | 0.0040 | 7.048e-08 | yes | 0.0221 | 0.0297 | 32 | 128 | 0 | 496 | — |  |
| rabbit | local_hermite | hermite_d2_q2 | yes | 18.5 | 0.0038 | 7.173e-08 | yes | 0.0299 | 0.0385 | 32 | 128 | 0 | 494 | — |  |

## 8. Experiment E5 — Sparse volumetric representations

Adaptive octree subdivides cells whose corners/center are not conservatively classified by the cell half-diagonal; surface leaves store trilinear corner values, far/inside leaves store sign constants; LD is zero-set/occupancy approximation, not a true distance field.

| shape | config | max depth | leaves | surface leaves | inside | outside | test RMS | test max | normal° | zlib B | raw B | CPU µs/pt | target | flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | sparse_d4 | 4 | 3872 | 2112 | 208 | 1552 | 0.0310 | 0.0847 | 74.7 | 34,598 | 233,404 | 219.7 | no |  |
| torus | sparse_d4 | 4 | 3032 | 1376 | 0 | 1656 | 0.0255 | 0.0840 | 74.4 | 25,239 | 182,999 | 171.4 | no | low_occupancy_iou |
| mechanical_assembly | sparse_d4 | 4 | 2920 | 1212 | 0 | 1708 | 0.0386 | 0.1581 | 76.1 | 21,583 | 176,293 | 165.5 | no | low_occupancy_iou |
| aircraft_assembly | sparse_d4 | 4 | 2612 | 1072 | 0 | 1540 | 0.0424 | 0.1343 | 73.3 | 23,176 | 157,811 | 147.4 | no | low_occupancy_iou |
| vehicle | sparse_d4 | 4 | 2766 | 968 | 0 | 1798 | 0.0390 | 0.0978 | 57.7 | 21,370 | 167,040 | 156.5 | no | low_occupancy_iou |
| repeated_architecture | sparse_d4 | 4 | 4096 | 3524 | 0 | 572 | 0.0269 | 0.0645 | 64.8 | 33,037 | 246,856 | 231.1 | no | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| terrain | sparse_d4 | 4 | 2192 | 1457 | 0 | 735 | 0.0265 | 0.1261 | 21.0 | 18,250 | 132,598 | 128.0 | no | component_count_mismatch |
| sharp_box | sparse_d4 | 4 | 2864 | 1120 | 0 | 1744 | 0.0285 | 0.0730 | 59.6 | 18,028 | 172,923 | 162.1 | no | low_occupancy_iou |
| repeated_structures | sparse_d4 | 4 | 2073 | 604 | 0 | 1469 | 0.0323 | 0.1049 | 65.7 | 17,989 | 125,470 | 118.9 | no | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| thin_concavity | sparse_d4 | 4 | 2304 | 1280 | 0 | 1024 | 0.0272 | 0.0635 | 80.2 | 15,114 | 139,327 | 131.9 | no | component_count_mismatch, low_occupancy_iou |
| hollow_shell | sparse_d4 | 4 | 3872 | 2288 | 0 | 1584 | 0.0260 | 0.1268 | 58.3 | 35,312 | 233,408 | 216.0 | no | low_occupancy_iou, sign_mismatch |
| disconnected_parts | sparse_d4 | 4 | 2290 | 873 | 0 | 1417 | 0.0275 | 0.1052 | 66.4 | 20,471 | 138,490 | 131.4 | no | low_occupancy_iou |
| curved_ripple | sparse_d4 | 4 | 3466 | 1668 | 92 | 1706 | 0.0308 | 0.1118 | 70.8 | 37,299 | 209,050 | 197.8 | no | low_occupancy_iou |
| rabbit | sparse_d4 | 4 | 3340 | 1768 | 24 | 1548 | 0.0202 | 0.0632 | 55.4 | 37,133 | 201,483 | 188.8 | yes | low_occupancy_iou |

Summary & negative-result note: `{'mean_test_rms': 0.030165896756626676, 'test_pass_count': 1, 'val_pass_count': 3, 'mean_zlib_bytes': 25614.214285714286, 'mean_cpu_us': 169.0374807707145, 'mean_surface_leaves': 1523.0, 'note': 'Sparse occupancy with trilinear surface leaves is much larger and slower than adaptive Hermite/patch alternatives at the same error on several shapes; reported honestly as a negative result for this representation variant.'}`

### GPU execution (E5)

| shape | family | tag | eval ok | eval ns/pt | eval ms | CPU/GPU max diff | march/render ok | march ms | hit frac | VGPR | SGPR | spill | SPIR-V instr | composite ns/pt | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | sparse_volumetric | sparse_d4 | yes | 3056.7 | 0.6358 | 2.445e-08 | yes | 16.1142 | 0.0440 | 24 | 128 | 0 | 584 | — |  |
| aircraft_assembly | sparse_volumetric | sparse_d4 | yes | 2094.8 | 0.4357 | 3.459e-08 | yes | 9.6741 | 0.0207 | 24 | 128 | 0 | 584 | — |  |
| rabbit | sparse_volumetric | sparse_d4 | yes | 2662.3 | 0.5538 | 2.341e-08 | yes | 11.3695 | 0.0412 | 24 | 128 | 0 | 584 | — |  |

## 9. Experiment E6 — Structural geometric programs

Reuses the repository's existing typed SDF grammar/primitive discovery (k-means surface segmentation + PCA primitives + greedy boolean assembly) on each shape; serialized opcode program bytes measured; failed fits/fallbacks preserved; GPU path compiles program primitives/combine AST to GLSL/SPIR-V.

| shape | config | prims | program nodes | combine ops | field symmetry axes | test RMS | test max | normal° | field RMSE | topo IoU | zlib B | raw B | CPU µs/pt | target | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | struct4_k4 | 1 | 1 | union | x,y,z | 8.345e-09 | 8.345e-09 | 6.098e-08 | 8.345e-09 | 1.000 | 46 | 51 | 0.09 | yes |  |
| torus | struct2_k2 | 1 | 1 | union | x,y,z | 0.0012 | 0.0022 | 0.3 | 0.0012 | 1.000 | 75 | 76 | 0.32 | yes |  |
| mechanical_assembly | struct1_k1 | 1 | 1 | union | x,y | 0.0447 | 0.1028 | 37.8 | 0.0433 | 0.607 | 89 | 86 | 0.47 | no |  |
| aircraft_assembly | struct2_k2 | 1 | 1 | union | y | 0.0450 | 0.1418 | 44.2 | 0.0504 | 0.209 | 84 | 81 | 0.42 | no |  |
| vehicle | struct4_k4 | 4 | 7 | union,intersect,union,intersect | x,y | 0.0343 | 0.0760 | 25.3 | 0.0340 | 0.799 | 163 | 178 | 0.62 | no |  |
| repeated_architecture | struct2_k2 | 2 | 3 | union,subtract | x,y | 0.1164 | 0.2570 | 75.6 | 0.1233 | 0.050 | 79 | 85 | 0.19 | no |  |
| terrain | struct4_k4 | 3 | 5 | union,intersect,union | x | 0.0473 | 0.1416 | 23.3 | 0.0421 | 0.639 | 143 | 149 | 0.67 | no |  |
| sharp_box | struct1_k1 | 1 | 1 | union | x,y,z | 0.0254 | 0.0685 | 23.7 | 0.0285 | 0.828 | 89 | 86 | 0.44 | no |  |
| repeated_structures | struct1_k1 | 1 | 1 | union | y,z | 0.0229 | 0.0518 | 24.7 | 0.0234 | 0.455 | 89 | 86 | 0.36 | yes |  |
| thin_concavity | struct1_k1 | 1 | 1 | union | x,y,z | 0.0292 | 0.1535 | 23.4 | 0.0251 | 0.108 | 82 | 81 | 0.39 | no |  |
| hollow_shell | struct4_k4 | 1 | 1 | union | x,y,z | 0.0680 | 0.1246 | 58.0 | 0.1046 | 0.597 | 47 | 51 | 0.10 | no |  |
| disconnected_parts | struct4_k4 | 2 | 3 | union,union | z | 3.655e-09 | 7.978e-09 | 1.964e-06 | 3.284e-09 | 1.000 | 73 | 85 | 0.18 | yes |  |
| curved_ripple | struct2_k2 | 2 | 3 | union,union | x,z | 0.0298 | 0.0664 | 27.7 | 0.0273 | 0.855 | 78 | 85 | 0.19 | no |  |
| rabbit | struct1_k1 | 1 | 1 | union |  | 0.0652 | 0.1384 | 43.4 | 0.0717 | 0.592 | 82 | 81 | 0.41 | no |  |

Summary: `{'mean_test_rms': 0.03781208712514226, 'test_pass_count': 4, 'val_pass_count': 5, 'mean_zlib_bytes': 87.07142857142857, 'mean_cpu_us': 0.3474515811571369, 'mean_primitives': 1.5714285714285714, 'shapes_with_detected_symmetry': ['sphere', 'torus', 'mechanical_assembly', 'aircraft_assembly', 'vehicle', 'repeated_architecture', 'terrain', 'sharp_box', 'repeated_structures', 'thin_concavity', 'hollow_shell', 'disconnected_parts', 'curved_ripple'], 'note': 'Programs are extremely compact and exact on simple primitives (sphere/torus), but fail target on repeated architecture, vehicle detail and organic bunny; opcode serialization does not by itself imply geometric accuracy.'}`

### GPU execution (E6)

| shape | family | tag | eval ok | eval ns/pt | eval ms | CPU/GPU max diff | march/render ok | march ms | hit frac | VGPR | SGPR | spill | SPIR-V instr | composite ns/pt | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | structural_program | struct4_k4 | yes | 14.6 | 0.0030 | 6.369e-08 | yes | 0.0145 | 0.0399 | 16 | 128 | 0 | 286 | — |  |
| aircraft_assembly | structural_program | struct2_k2 | yes | 15.4 | 0.0032 | 5.864e-08 | yes | 0.0126 | 0.0472 | 16 | 128 | 0 | 331 | — |  |
| rabbit | structural_program | struct1_k1 | yes | 15.4 | 0.0032 | 1.461e-07 | yes | 0.0166 | 0.0421 | 16 | 128 | 0 | 329 | — |  |

## 10. Experiment E7 — Hybrid representations

Global compact RBF, polynomial or spectral base fitted first; local octree Taylor residual fitted to the base residual values+gradients; field is base+residual, complete container bytes include both components and UGR header; compared against base-only family representatives.

| shape | config | base family | base RMS | hybrid RMS | RMS improvement | base zlib B | hybrid zlib B | byte increase | normal° | CPU µs/pt | target | flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | hybrid_spec1_h2q | fourier_spectral | 0.0075 | 0.0090 | -0.0015 | 601 | 3,691 | 3,090 | 8.7 | 0.93 | yes |  |
| torus | hybrid_spec1_h2q | fourier_spectral | 0.0031 | 0.0104 | -0.0072 | 1,168 | 3,732 | 2,564 | 11.9 | 0.97 | yes |  |
| mechanical_assembly | hybrid_spec1_h2q | fourier_spectral | 0.0174 | 0.0326 | -0.0151 | 2,355 | 3,767 | 1,412 | 28.1 | 0.95 | no | low_occupancy_iou |
| aircraft_assembly | hybrid_rbf24_h2q | compact_rbf | 0.0384 | 0.0336 | 0.0048 | 1,523 | 4,050 | 2,527 | 41.6 | 1.46 | no | component_count_mismatch, low_occupancy_iou, sign_mismatch |
| vehicle | hybrid_spec1_h2q | fourier_spectral | 0.0155 | 0.0414 | -0.0259 | 1,176 | 3,769 | 2,593 | 23.9 | 0.90 | no | low_occupancy_iou |
| repeated_architecture | hybrid_poly4_h2q | polynomial_implicit | 0.1023 | 0.0266 | 0.0757 | 991 | 3,813 | 2,822 | 39.5 | 1.09 | no | component_count_mismatch, low_occupancy_iou |
| terrain | hybrid_poly4_h2q | polynomial_implicit | 0.0364 | 0.0321 | 0.0043 | 970 | 3,785 | 2,815 | 25.8 | 1.15 | no | component_count_mismatch, low_occupancy_iou |
| sharp_box | hybrid_poly4_h2q | polynomial_implicit | 0.0177 | 0.0153 | 0.0023 | 973 | 3,793 | 2,820 | 22.8 | 1.00 | yes | low_occupancy_iou |
| repeated_structures | hybrid_spec1_h2q | fourier_spectral | 0.0363 | 0.0276 | 0.0086 | 1,185 | 3,784 | 2,599 | 23.6 | 1.01 | no | component_count_mismatch, low_occupancy_iou |
| thin_concavity | hybrid_spec1_h2q | fourier_spectral | 0.0153 | 0.0162 | -8.584e-04 | 1,182 | 3,760 | 2,578 | 24.3 | 0.96 | yes | component_count_mismatch, low_occupancy_iou |
| hollow_shell | hybrid_rbf24_h2q | compact_rbf | 0.0097 | 0.0449 | -0.0351 | 1,529 | 4,049 | 2,520 | 25.0 | 1.54 | no | cavity_count_mismatch, low_occupancy_iou |
| disconnected_parts | hybrid_spec1_h2q | fourier_spectral | 0.0031 | 0.0084 | -0.0053 | 1,183 | 3,760 | 2,577 | 7.6 | 0.93 | yes | low_occupancy_iou |
| curved_ripple | hybrid_poly4_h2q | polynomial_implicit | 0.0304 | 0.0285 | 0.0018 | 559 | 3,777 | 3,218 | 25.3 | 1.02 | no |  |
| rabbit | hybrid_poly4_h2q | polynomial_implicit | 0.0317 | 0.0296 | 0.0021 | 975 | 3,777 | 2,802 | 22.0 | 1.06 | no | component_count_mismatch, low_occupancy_iou |

Summary: `{'mean_test_rms': 0.025437301309242728, 'test_pass_count': 5, 'val_pass_count': 8, 'mean_zlib_bytes': 3807.6428571428573, 'mean_rms_improvement_vs_base': 0.0006150718001764382, 'note': 'Hybridization reduces error vs its base on several shapes but costs 3-4 KB container overhead; it does not beat the best adaptive primitive/local selection on simple shapes.'}`

### GPU execution (E7)

| shape | family | tag | eval ok | eval ns/pt | eval ms | CPU/GPU max diff | march/render ok | march ms | hit frac | VGPR | SGPR | spill | SPIR-V instr | composite ns/pt | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | hybrid | hybrid_spec1_h2q | yes | 54.0 | 0.0112 | 8.673e-08 | yes | 0.4383 | 0.0412 | 32 | 128 | 0 | 601 | — |  |
| aircraft_assembly | hybrid | hybrid_rbf24_h2q | yes | 62.7 | 0.0130 | 8.572e-08 | yes | 0.0431 | 0.0315 | 32 | 128 | 0 | 642 | — |  |
| rabbit | hybrid | hybrid_poly4_h2q | yes | 109.0 | 0.0227 | 1.073e-07 | yes | 0.2095 | 0.0370 | 32 | 128 | 0 | 706 | — |  |

## 11. Experiment E8 — Automatic region decomposition

Deterministic k-means segmentation over surface position+normal features for k=4/6/10/14; per-region count balance, normal coherence and curvature proxy statistics recorded; adaptive region planner fitted at each k with per-region primitive/patch/local-poly/local-RBF candidate fits; GPU execution measured by composing actual per-region Vulkan kernels (no single mixed-representation fused dispatch).

| shape | mean curv proxy | normal spread k4° | k6° | k10° | adapt k4 test RMS | k4 zlib B | k6 RMS | k6 B | k10 RMS | k10 B | k6 selections |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | 3.07 | 37.5 | 30.6 | 23.4 | 8.345e-09 | 668 | 8.345e-09 | 806 | 8.345e-09 | 1,067 | {'primitive': 6} |
| torus | 7.46 | 36.9 | 33.2 | 29.5 | 0.0334 | 1,503 | 0.0230 | 1,640 | 0.0195 | 2,345 | {'local_implicit': 2, 'local_rbf': 1, 'primitive': 3} |
| mechanical_assembly | 24.93 | 36.6 | 22.3 | 15.8 | 0.0471 | 1,478 | 0.0365 | 1,833 | 0.0243 | 2,769 | {'local_implicit': 2, 'local_rbf': 2, 'primitive': 2} |
| aircraft_assembly | 25.61 | 39.2 | 34.1 | 28.7 | 0.0465 | 1,470 | 0.0374 | 1,582 | 0.0345 | 2,747 | {'local_rbf': 3, 'primitive': 3} |
| vehicle | 35.41 | 33.7 | 29.7 | 24.2 | 0.0319 | 1,245 | 0.0200 | 1,818 | 0.0159 | 2,341 | {'local_implicit': 2, 'local_rbf': 2, 'primitive': 2} |
| repeated_architecture | 11.34 | 22.4 | 11.4 | 3.9 | 0.1011 | 1,486 | 0.1085 | 1,657 | 0.0670 | 2,935 | {'local_implicit': 1, 'local_rbf': 2, 'primitive': 3} |
| terrain | 33.93 | 22.6 | 18.8 | 15.4 | 0.0910 | 1,455 | 0.0357 | 1,561 | 0.0430 | 2,777 | {'local_implicit': 1, 'local_rbf': 2, 'primitive': 3} |
| sharp_box | 21.26 | 29.0 | 14.1 | 17.6 | 0.0296 | 1,418 | 0.0253 | 1,924 | 0.0267 | 2,253 | {'local_implicit': 2, 'local_rbf': 3, 'primitive': 1} |
| repeated_structures | 17.11 | 45.0 | 37.4 | 28.9 | 0.0284 | 1,224 | 0.0177 | 1,698 | 0.0180 | 2,348 | {'local_rbf': 4, 'primitive': 2} |
| thin_concavity | 25.01 | 26.1 | 23.8 | 15.6 | 0.0177 | 1,459 | 0.0251 | 1,488 | 0.0157 | 1,887 | {'local_rbf': 3, 'primitive': 3} |
| hollow_shell | 3.07 | 38.8 | 36.7 | 31.2 | 0.0138 | 714 | 0.0205 | 1,162 | 0.0157 | 1,916 | {'bezier_patch': 1, 'primitive': 5} |
| disconnected_parts | 6.43 | 54.3 | 44.8 | 33.3 | 3.655e-09 | 689 | 3.655e-09 | 830 | 3.655e-09 | 1,075 | {'primitive': 6} |
| curved_ripple | 15.46 | 38.3 | 31.2 | 24.1 | 0.0302 | 1,212 | 0.0277 | 1,410 | 0.0251 | 2,533 | {'local_implicit': 2, 'primitive': 4} |
| rabbit | 19.78 | 36.7 | 29.9 | 27.2 | 0.0574 | 1,380 | 0.0458 | 2,151 | 0.0330 | 2,937 | {'bezier_patch': 1, 'local_implicit': 3, 'local_rbf': 2} |

Summary: `{'shapes': 14, 'mean_curvature_proxy': 17.8472193846251, 'adaptive_mean_val_rms_by_tag': {'adaptive_k4': 0.029606584621231908, 'adaptive_k6': 0.024363420462935822, 'adaptive_k10': 0.01888677343179837}, 'adaptive_mean_test_rms_by_tag': {'adaptive_k4': 0.03772391861530795, 'adaptive_k6': 0.030218557359843523, 'adaptive_k10': 0.02417061999809908}, 'adaptive_mean_bytes_by_tag': {'adaptive_k4': 1242.9285714285713, 'adaptive_k6': 1540.0, 'adaptive_k10': 2280.714285714286}, 'note': 'Region boundaries are not constrained during independent candidate fitting; seam/boundary metrics are reported in E9 and are not assumed watertight.'}`

Composite GPU timings (actual per-region Vulkan kernels weighted by held-out query share):

| shape | family | tag | eval ok | eval ns/pt | eval ms | CPU/GPU max diff | march/render ok | march ms | hit frac | VGPR | SGPR | spill | SPIR-V instr | composite ns/pt | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | adaptive_region_selection | adaptive_k4 | yes | 242.1 | — | — | no | — | — | — | — | — | — | 242.1 |  |
| rabbit | adaptive_region_selection | adaptive_k10 | yes | 493.9 | — | — | no | — | — | — | — | — | — | 493.9 |  |
| aircraft_assembly | adaptive_region_selection | adaptive_k4 | yes | 260.0 | — | — | no | — | — | — | — | — | — | 260.0 |  |
| aircraft_assembly | adaptive_region_selection | adaptive_k6 | yes | 427.9 | — | — | no | — | — | — | — | — | — | 427.9 |  |
| aircraft_assembly | adaptive_region_selection | adaptive_k10 | yes | 483.4 | — | — | no | — | — | — | — | — | — | 483.4 |  |

## 12. Experiment E9 — Adaptive representation selection

Each region has four independently fitted candidates (analytic primitive, Bezier patch, local polynomial implicit, local compact RBF); planner chooses the minimum-complete-byte candidate meeting validation surface target, otherwise minimum validation RMS; boundary surface residual measured on test points whose nearest two region-training points differ. Mixed adaptive kernels measured per region and weighted by query share.

| shape | regions | selected candidates | test RMS | test max | normal° | zlib B | best uniform test RMS | best uniform family | best uniform B | bytes saved vs uniform | boundary RMS | boundary pts | boundary normal° | composite GPU ns/pt | target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | 4 | {'primitive': 4} | 8.345e-09 | 8.345e-09 | 1.067e-07 | 668 | 8.345e-09 | structural_program | 46 | -622 | 8.345e-09 | 7 | 4.164e-07 | 242.1 | yes |
| torus | 6 | {'local_implicit': 2, 'local_rbf': 1, 'primitive': 3} | 0.0230 | 0.0722 | 27.1 | 1,640 | 0.0012 | structural_program | 75 | -1,565 | 0.0272 | 6 | 26.0 | — | yes |
| mechanical_assembly | 10 | {'local_implicit': 6, 'local_rbf': 2, 'primitive': 2} | 0.0243 | 0.0895 | 28.8 | 2,769 | 1.318e-15 | sdf_baseline | 944 | -1,825 | 0.0334 | 19 | 32.7 | — | yes |
| aircraft_assembly | 6 | {'local_rbf': 3, 'primitive': 3} | 0.0374 | 0.1175 | 44.3 | 1,582 | 2.044e-14 | sdf_baseline | 1,848 | 266 | 0.0376 | 16 | 47.4 | 427.9 | no |
| vehicle | 6 | {'local_implicit': 2, 'local_rbf': 2, 'primitive': 2} | 0.0200 | 0.0472 | 22.6 | 1,818 | 0.0206 | polynomial_implicit | 979 | -839 | 0.0221 | 11 | 27.1 | — | yes |
| repeated_architecture | 10 | {'local_implicit': 6, 'local_rbf': 3, 'primitive': 1} | 0.0670 | 0.2194 | 44.6 | 2,935 | 4.776e-16 | sdf_baseline | 1,258 | -1,677 | 0.0773 | 32 | 59.4 | — | no |
| terrain | 6 | {'local_implicit': 1, 'local_rbf': 2, 'primitive': 3} | 0.0357 | 0.1154 | 23.0 | 1,561 | 0.0204 | rational_implicit | 762 | -799 | 0.0448 | 15 | 37.3 | — | no |
| sharp_box | 10 | {'local_implicit': 2, 'local_rbf': 3, 'primitive': 5} | 0.0267 | 0.0614 | 33.0 | 2,253 | 0.0179 | sdf_baseline | 1,506 | -747 | 0.0292 | 20 | 53.1 | — | no |
| repeated_structures | 4 | {'bezier_patch': 2, 'primitive': 2} | 0.0284 | 0.1597 | 33.6 | 1,224 | 0.0229 | structural_program | 89 | -1,135 | 0.0675 | 6 | 56.2 | — | no |
| thin_concavity | 4 | {'local_implicit': 2, 'local_rbf': 1, 'primitive': 1} | 0.0177 | 0.0442 | 24.8 | 1,459 | 0.0292 | structural_program | 82 | -1,377 | 0.0116 | 10 | 52.3 | — | yes |
| hollow_shell | 4 | {'primitive': 4} | 0.0138 | 0.0363 | 60.3 | 714 | 0.0120 | rational_implicit | 762 | 48 | 0.0188 | 5 | 41.4 | — | yes |
| disconnected_parts | 4 | {'primitive': 4} | 3.655e-09 | 7.978e-09 | 1.981e-06 | 689 | 3.655e-09 | structural_program | 73 | -616 | 3.409e-09 | 4 | 2.187e-06 | — | yes |
| curved_ripple | 10 | {'local_implicit': 1, 'local_rbf': 6, 'primitive': 3} | 0.0251 | 0.0749 | 30.8 | 2,533 | 0.0289 | rational_implicit | 736 | -1,797 | 0.0249 | 21 | 36.5 | — | no |
| rabbit | 10 | {'local_implicit': 7, 'local_rbf': 2, 'primitive': 1} | 0.0330 | 0.1411 | 30.7 | 2,937 | 0.0285 | local_hermite | 3,237 | 300 | 0.0546 | 13 | 45.2 | 493.9 | no |

Summary: `{'shapes': 14, 'mean_test_rms': 0.02513869119354964, 'test_pass_count': 7, 'val_pass_count': 11, 'mean_zlib_bytes': 1770.142857142857, 'mean_bytes_saved_vs_best_uniform': -884.6428571428571, 'selection_counts_total': {'primitive': 38, 'local_implicit': 29, 'local_rbf': 25, 'bezier_patch': 2}, 'mean_boundary_surface_rms': 0.03206872065409412, 'mean_boundary_points': 13.214285714285714}`

### GPU execution (E9 adaptive planners, composite = sum of actual per-region kernels weighted by query share)

| shape | family | tag | eval ok | eval ns/pt | eval ms | CPU/GPU max diff | march/render ok | march ms | hit frac | VGPR | SGPR | spill | SPIR-V instr | composite ns/pt | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | adaptive_region_selection | adaptive_k4 | yes | 242.1 | — | — | no | — | — | — | — | — | — | 242.1 |  |
| aircraft_assembly | adaptive_region_selection | adaptive_k6 | yes | 427.9 | — | — | no | — | — | — | — | — | — | 427.9 |  |
| rabbit | adaptive_region_selection | adaptive_k10 | yes | 493.9 | — | — | no | — | — | — | — | — | — | 493.9 |  |
| aircraft_assembly | adaptive_region_selection | adaptive_k4 | yes | 260.0 | — | — | no | — | — | — | — | — | — | 260.0 |  |
| aircraft_assembly | adaptive_region_selection | adaptive_k6 | yes | 427.9 | — | — | no | — | — | — | — | — | — | 427.9 |  |
| aircraft_assembly | adaptive_region_selection | adaptive_k10 | yes | 483.4 | — | — | no | — | — | — | — | — | — | 483.4 |  |

## 13. Experiment E10 — Representation-specific LOD

```json
{
  "shapes": 14,
  "families": [
    "sdf_baseline",
    "polynomial_implicit",
    "rational_implicit",
    "fourier_spectral",
    "compact_rbf",
    "local_hermite",
    "sparse_volumetric",
    "parametric_patches",
    "structural_program",
    "hybrid",
    "adaptive_region_selection"
  ],
  "topology_shapes": [
    "aircraft_assembly",
    "rabbit"
  ],
  "gpu_shapes": [
    "aircraft_assembly",
    "rabbit"
  ],
  "gpu_families": [
    "sdf_baseline",
    "compact_rbf",
    "local_hermite",
    "parametric_patches"
  ]
}
```

**Note:** Families use genuinely different LOD mechanisms (grid resolution, frequency cutoff, RBF centers, Hermite cell depth/degree, octree depth, patch count, primitive count). Transitions are measured, not assumed monotone or crack-free.

| family | levels | RMS improves rate | storage increases rate | topology changes | mean silhouette IoU | GPU levels | GPU eval ns/pt | GPU march/ray ms | level summary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sdf_baseline | 3 | 0.89 | 1.00 | 1/4 | 0.675 | 6 | 33.1 | 0.0534 | L0: rms 0.0606, 1,817B, pass 5/14, topo 0/2, seam —, sil — ; L1: rms 0.0238, 3,543B, pass 11/14, topo 1/2, seam —, sil 0.491 ; L2: rms 0.0135, 6,508B, pass 11/14, topo 1/2, seam —, sil 0.860 |
| polynomial_implicit | 3 | 0.89 | 1.00 | 0/4 | — | 0 | — | — | L0: rms 0.0664, 560B, pass 1/14, topo 0/2, seam —, sil — ; L1: rms 0.0476, 665B, pass 3/14, topo 0/2, seam —, sil — ; L2: rms 0.0287, 981B, pass 8/14, topo 0/2, seam —, sil — |
| rational_implicit | 3 | 0.61 | 1.00 | 1/4 | — | 0 | — | — | L0: rms 0.0483, 733B, pass 4/14, topo 1/2, seam —, sil — ; L1: rms 0.0507, 764B, pass 3/14, topo 0/2, seam —, sil — ; L2: rms 0.0366, 1,084B, pass 7/14, topo 0/2, seam —, sil — |
| fourier_spectral | 3 | 0.93 | 1.00 | 0/4 | — | 0 | — | — | L0: rms 0.0815, 604B, pass 1/14, topo 0/2, seam —, sil — ; L1: rms 0.0237, 1,178B, pass 7/14, topo 0/2, seam —, sil — ; L2: rms 0.0121, 2,344B, pass 11/14, topo 0/2, seam —, sil — |
| compact_rbf | 3 | 0.96 | 1.00 | 2/4 | 0.717 | 6 | 87.4 | 0.2812 | L0: rms 0.0655, 909B, pass 0/14, topo 1/2, seam —, sil — ; L1: rms 0.0457, 1,036B, pass 4/14, topo 0/2, seam —, sil 0.670 ; L2: rms 0.0277, 1,517B, pass 8/14, topo 1/2, seam —, sil 0.765 |
| local_hermite | 3 | 1.00 | 1.00 | 2/4 | 0.785 | 6 | 19.2 | 0.0545 | L0: rms 0.0660, 1,021B, pass 1/14, topo 0/2, seam —, sil — ; L1: rms 0.0303, 2,206B, pass 5/14, topo 1/2, seam —, sil 0.714 ; L2: rms 0.0101, 12,848B, pass 13/14, topo 2/2, seam —, sil 0.855 |
| sparse_volumetric | 3 | 1.00 | 1.00 | 2/4 | — | 0 | — | — | L0: rms 0.2224, 1,360B, pass 0/14, topo 0/2, seam —, sil — ; L1: rms 0.0777, 5,328B, pass 0/14, topo 1/2, seam —, sil — ; L2: rms 0.0302, 25,614B, pass 1/14, topo 2/2, seam —, sil — |
| parametric_patches | 3 | 0.64 | 1.00 | 0/0 | 0.460 | 6 | 33.1 | 0.1437 | L0: rms 0.0729, 1,320B, pass 1/14, topo 0/0, seam 0.1754, sil — ; L1: rms 0.0647, 1,869B, pass 2/14, topo 0/0, seam 0.1312, sil 0.394 ; L2: rms 0.0562, 2,780B, pass 3/14, topo 0/0, seam 0.1049, sil 0.525 |
| structural_program | 3 | 0.61 | 0.75 | 0/4 | — | 0 | — | — | L0: rms 0.0428, 75B, pass 3/14, topo 0/2, seam —, sil — ; L1: rms 0.0456, 85B, pass 4/14, topo 0/2, seam —, sil — ; L2: rms 0.0387, 117B, pass 5/14, topo 0/2, seam —, sil — |
| hybrid | 2 | 0.57 | 0.00 | 1/2 | — | 0 | — | — | L0: rms 0.0264, 4,042B, pass 5/14, topo 1/2, seam —, sil — ; L1: rms 0.0259, 3,795B, pass 4/14, topo 0/2, seam —, sil — |
| adaptive_region_selection | 3 | 0.79 | 1.00 | 0/0 | — | 0 | — | — | L0: rms 0.0377, 1,243B, pass 4/14, topo 0/0, seam —, sil — ; L1: rms 0.0302, 1,540B, pass 5/14, topo 0/0, seam —, sil — ; L2: rms 0.0242, 2,281B, pass 8/14, topo 0/0, seam —, sil — |

LOD transition-by-transition rows (valid/test deltas, topology changes, seam delta, silhouette IoU):

| shape | family | transition | test RMS delta | bytes delta | RMS improves | storage increases | topology changed | seam gap delta | silhouette IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | sdf_baseline | L0→L1 | -0.0042 | 604 | True | True |  | — | — |
| sphere | sdf_baseline | L1→L2 | -0.0014 | 1,119 | True | True |  | — | — |
| sphere | polynomial_implicit | L0→L1 | -0.0025 | 105 | True | True |  | — | — |
| sphere | polynomial_implicit | L1→L2 | -0.0017 | 318 | True | True |  | — | — |
| sphere | rational_implicit | L0→L1 | -0.0020 | 32 | True | True |  | — | — |
| sphere | rational_implicit | L1→L2 | -2.061e-04 | 321 | True | True |  | — | — |
| sphere | fourier_spectral | L0→L1 | -0.0049 | 569 | True | True |  | — | — |
| sphere | fourier_spectral | L1→L2 | -0.0022 | 1,180 | True | True |  | — | — |
| sphere | compact_rbf | L0→L1 | -0.0232 | 128 | True | True |  | — | — |
| sphere | compact_rbf | L1→L2 | -0.0022 | 494 | True | True |  | — | — |
| sphere | local_hermite | L0→L1 | -0.0144 | 530 | True | True |  | — | — |
| sphere | local_hermite | L1→L2 | -0.0031 | 5,192 | True | True |  | — | — |
| sphere | sparse_volumetric | L0→L1 | -0.0904 | 4,281 | True | True |  | — | — |
| sphere | sparse_volumetric | L1→L2 | -0.0301 | 29,137 | True | True |  | — | — |
| sphere | parametric_patches | L0→L1 | -0.0321 | 751 | True | True |  | -0.0229 | — |
| sphere | parametric_patches | L1→L2 | 0.0055 | 1,450 | False | True |  | -0.0139 | — |
| sphere | structural_program | L0→L1 | -1.487e-17 | -2 | True | False |  | — | — |
| sphere | structural_program | L1→L2 | -1.983e-18 | -1 | True | False |  | — | — |
| sphere | hybrid | L0→L1 | 0.0103 | -237 | False | False |  | — | — |
| sphere | adaptive_region_selection | L0→L1 | -6.741e-17 | 138 | True | True |  | — | — |
| sphere | adaptive_region_selection | L1→L2 | 1.001e-16 | 261 | True | True |  | — | — |
| torus | sdf_baseline | L0→L1 | -0.0090 | 968 | True | True |  | — | — |
| torus | sdf_baseline | L1→L2 | -0.0035 | 2,111 | True | True |  | — | — |
| torus | polynomial_implicit | L0→L1 | -0.0389 | 109 | True | True |  | — | — |
| torus | polynomial_implicit | L1→L2 | -0.0208 | 315 | True | True |  | — | — |
| torus | rational_implicit | L0→L1 | 0.0015 | 33 | False | True |  | — | — |
| torus | rational_implicit | L1→L2 | -0.0184 | 316 | True | True |  | — | — |
| torus | fourier_spectral | L0→L1 | -0.1426 | 568 | True | True |  | — | — |
| torus | fourier_spectral | L1→L2 | -0.0022 | 1,169 | True | True |  | — | — |
| torus | compact_rbf | L0→L1 | -0.0277 | 133 | True | True |  | — | — |
| torus | compact_rbf | L1→L2 | -0.0104 | 496 | True | True |  | — | — |
| torus | local_hermite | L0→L1 | -0.0211 | 611 | True | True |  | — | — |
| torus | local_hermite | L1→L2 | -0.0041 | 5,928 | True | True |  | — | — |
| torus | sparse_volumetric | L0→L1 | -0.1382 | 3,830 | True | True |  | — | — |
| torus | sparse_volumetric | L1→L2 | -0.0156 | 20,204 | True | True |  | — | — |
| torus | parametric_patches | L0→L1 | -0.0020 | 442 | True | True |  | 0.0104 | — |
| torus | parametric_patches | L1→L2 | -0.0321 | 1,247 | True | True |  | -0.0540 | — |
| torus | structural_program | L0→L1 | 9.283e-04 | -1 | False | False |  | — | — |
| torus | structural_program | L1→L2 | 0.0093 | 1 | False | True |  | — | — |
| torus | hybrid | L0→L1 | -1.782e-04 | -260 | True | False |  | — | — |
| torus | adaptive_region_selection | L0→L1 | -0.0105 | 137 | True | True |  | — | — |
| torus | adaptive_region_selection | L1→L2 | -0.0035 | 705 | True | True |  | — | — |
| mechanical_assembly | sdf_baseline | L0→L1 | 0.0042 | 1,121 | False | True |  | — | — |
| mechanical_assembly | sdf_baseline | L1→L2 | -0.0339 | 1,804 | True | True |  | — | — |
| mechanical_assembly | polynomial_implicit | L0→L1 | -0.0661 | 103 | True | True |  | — | — |
| mechanical_assembly | polynomial_implicit | L1→L2 | -0.0329 | 319 | True | True |  | — | — |
| mechanical_assembly | rational_implicit | L0→L1 | 0.0631 | 42 | False | True |  | — | — |
| mechanical_assembly | rational_implicit | L1→L2 | -0.0600 | 312 | True | True |  | — | — |
| mechanical_assembly | fourier_spectral | L0→L1 | -0.1770 | 575 | True | True |  | — | — |
| mechanical_assembly | fourier_spectral | L1→L2 | -0.0115 | 1,177 | True | True |  | — | — |
| mechanical_assembly | compact_rbf | L0→L1 | -0.0216 | 124 | True | True |  | — | — |
| mechanical_assembly | compact_rbf | L1→L2 | -0.0211 | 480 | True | True |  | — | — |
| mechanical_assembly | local_hermite | L0→L1 | -0.0112 | 1,021 | True | True |  | — | — |
| mechanical_assembly | local_hermite | L1→L2 | -0.0293 | 9,039 | True | True |  | — | — |
| mechanical_assembly | sparse_volumetric | L0→L1 | -0.1511 | 3,690 | True | True |  | — | — |
| mechanical_assembly | sparse_volumetric | L1→L2 | -0.1092 | 16,621 | True | True |  | — | — |
| mechanical_assembly | parametric_patches | L0→L1 | -0.0176 | 266 | True | True |  | -0.0605 | — |
| mechanical_assembly | parametric_patches | L1→L2 | -0.0252 | 924 | True | True |  | -0.0475 | — |
| mechanical_assembly | structural_program | L0→L1 | 0.0090 | 28 | False | True |  | — | — |
| mechanical_assembly | structural_program | L1→L2 | -9.818e-04 | 86 | True | True |  | — | — |
| mechanical_assembly | hybrid | L0→L1 | 0.0031 | -242 | False | False |  | — | — |
| mechanical_assembly | adaptive_region_selection | L0→L1 | -0.0106 | 355 | True | True |  | — | — |
| mechanical_assembly | adaptive_region_selection | L1→L2 | -0.0122 | 936 | True | True |  | — | — |
| aircraft_assembly | sdf_baseline | L0→L1 | -0.0879 | 2,217 | True | True | False | — | 0.043 |
| aircraft_assembly | sdf_baseline | L1→L2 | -0.0438 | 3,707 | True | True | False | — | 0.796 |
| aircraft_assembly | polynomial_implicit | L0→L1 | -0.0378 | 103 | True | True | False | — | — |
| aircraft_assembly | polynomial_implicit | L1→L2 | -0.0095 | 319 | True | True | False | — | — |
| aircraft_assembly | rational_implicit | L0→L1 | 0.0095 | 26 | False | True | True | — | — |
| aircraft_assembly | rational_implicit | L1→L2 | -0.0075 | 324 | True | True | False | — | — |
| aircraft_assembly | fourier_spectral | L0→L1 | -0.0411 | 577 | True | True | False | — | — |
| aircraft_assembly | fourier_spectral | L1→L2 | -0.0119 | 1,154 | True | True | False | — | — |
| aircraft_assembly | compact_rbf | L0→L1 | 0.0332 | 127 | False | True | True | — | 0.462 |
| aircraft_assembly | compact_rbf | L1→L2 | -0.0739 | 483 | True | True | False | — | 0.717 |
| aircraft_assembly | local_hermite | L0→L1 | -0.1080 | 1,466 | True | True | False | — | 0.602 |
| aircraft_assembly | local_hermite | L1→L2 | -0.0304 | 13,299 | True | True | True | — | 0.797 |
| aircraft_assembly | sparse_volumetric | L0→L1 | -0.1022 | 4,303 | True | True | False | — | — |
| aircraft_assembly | sparse_volumetric | L1→L2 | -0.0617 | 17,354 | True | True | True | — | — |
| aircraft_assembly | parametric_patches | L0→L1 | -0.0219 | 535 | True | True |  | -0.0503 | 0.477 |
| aircraft_assembly | parametric_patches | L1→L2 | -0.0225 | 1,035 | True | True |  | -0.0382 | 0.405 |
| aircraft_assembly | structural_program | L0→L1 | -0.0215 | 1 | True | True | False | — | — |
| aircraft_assembly | structural_program | L1→L2 | 2.730e-04 | 4 | False | True | False | — | — |
| aircraft_assembly | hybrid | L0→L1 | 0.0030 | -256 | False | False | False | — | — |
| aircraft_assembly | adaptive_region_selection | L0→L1 | -0.0092 | 112 | True | True |  | — | — |
| aircraft_assembly | adaptive_region_selection | L1→L2 | -0.0029 | 1,165 | True | True |  | — | — |
| vehicle | sdf_baseline | L0→L1 | -0.0139 | 1,852 | True | True |  | — | — |
| vehicle | sdf_baseline | L1→L2 | 0.0058 | 2,828 | False | True |  | — | — |
| vehicle | polynomial_implicit | L0→L1 | -0.0120 | 104 | True | True |  | — | — |
| vehicle | polynomial_implicit | L1→L2 | -0.0076 | 316 | True | True |  | — | — |
| vehicle | rational_implicit | L0→L1 | 0.0071 | 29 | False | True |  | — | — |
| vehicle | rational_implicit | L1→L2 | -0.0065 | 317 | True | True |  | — | — |
| vehicle | fourier_spectral | L0→L1 | -0.0236 | 572 | True | True |  | — | — |
| vehicle | fourier_spectral | L1→L2 | -0.0017 | 1,161 | True | True |  | — | — |
| vehicle | compact_rbf | L0→L1 | -0.0197 | 126 | True | True |  | — | — |
| vehicle | compact_rbf | L1→L2 | -0.0061 | 486 | True | True |  | — | — |
| vehicle | local_hermite | L0→L1 | -0.0208 | 1,227 | True | True |  | — | — |
| vehicle | local_hermite | L1→L2 | -0.0102 | 11,523 | True | True |  | — | — |
| vehicle | sparse_volumetric | L0→L1 | -0.0875 | 4,286 | True | True |  | — | — |
| vehicle | sparse_volumetric | L1→L2 | -0.0380 | 15,651 | True | True |  | — | — |
| vehicle | parametric_patches | L0→L1 | 0.0111 | 594 | False | True |  | -0.0269 | — |
| vehicle | parametric_patches | L1→L2 | -0.0320 | 898 | True | True |  | -0.0121 | — |
| vehicle | structural_program | L0→L1 | -0.0023 | 0 | True | True |  | — | — |
| vehicle | structural_program | L1→L2 | -0.0017 | 84 | True | True |  | — | — |
| vehicle | hybrid | L0→L1 | 0.0013 | -233 | False | False |  | — | — |
| vehicle | adaptive_region_selection | L0→L1 | -0.0118 | 573 | True | True |  | — | — |
| vehicle | adaptive_region_selection | L1→L2 | -0.0041 | 523 | True | True |  | — | — |
| repeated_architecture | sdf_baseline | L0→L1 | -0.0327 | 568 | True | True |  | — | — |
| repeated_architecture | sdf_baseline | L1→L2 | -0.0081 | 907 | True | True |  | — | — |
| repeated_architecture | polynomial_implicit | L0→L1 | 0.0357 | 104 | False | True |  | — | — |
| repeated_architecture | polynomial_implicit | L1→L2 | -0.0336 | 318 | True | True |  | — | — |
| repeated_architecture | rational_implicit | L0→L1 | -0.0154 | 26 | True | True |  | — | — |
| repeated_architecture | rational_implicit | L1→L2 | 0.0233 | 321 | False | True |  | — | — |
| repeated_architecture | fourier_spectral | L0→L1 | -0.1067 | 573 | True | True |  | — | — |
| repeated_architecture | fourier_spectral | L1→L2 | -0.0373 | 1,168 | True | True |  | — | — |
| repeated_architecture | compact_rbf | L0→L1 | -0.0146 | 126 | True | True |  | — | — |
| repeated_architecture | compact_rbf | L1→L2 | -0.0402 | 453 | True | True |  | — | — |
| repeated_architecture | local_hermite | L0→L1 | -0.1196 | 900 | True | True |  | — | — |
| repeated_architecture | local_hermite | L1→L2 | -0.0144 | 6,620 | True | True |  | — | — |
| repeated_architecture | sparse_volumetric | L0→L1 | -0.1693 | 3,296 | True | True |  | — | — |
| repeated_architecture | sparse_volumetric | L1→L2 | -0.0456 | 28,562 | True | True |  | — | — |
| repeated_architecture | parametric_patches | L0→L1 | 0.0450 | 200 | False | True |  | -0.1288 | — |
| repeated_architecture | parametric_patches | L1→L2 | 0.0000 | 2 | True | True |  | 0.0000 | — |
| repeated_architecture | structural_program | L0→L1 | 0.0012 | 27 | False | True |  | — | — |
| repeated_architecture | structural_program | L1→L2 | -0.0136 | 57 | True | True |  | — | — |
| repeated_architecture | hybrid | L0→L1 | -0.0018 | -224 | True | False |  | — | — |
| repeated_architecture | adaptive_region_selection | L0→L1 | 0.0073 | 171 | False | True |  | — | — |
| repeated_architecture | adaptive_region_selection | L1→L2 | -0.0414 | 1,278 | True | True |  | — | — |
| terrain | sdf_baseline | L0→L1 | -0.0183 | 1,810 | True | True |  | — | — |
| terrain | sdf_baseline | L1→L2 | 0.0050 | 2,773 | False | True |  | — | — |
| terrain | polynomial_implicit | L0→L1 | -0.0130 | 106 | True | True |  | — | — |
| terrain | polynomial_implicit | L1→L2 | -0.0514 | 310 | True | True |  | — | — |
| terrain | rational_implicit | L0→L1 | -0.0264 | 35 | True | True |  | — | — |
| terrain | rational_implicit | L1→L2 | -0.0017 | 319 | True | True |  | — | — |
| terrain | fourier_spectral | L0→L1 | -0.0793 | 568 | True | True |  | — | — |
| terrain | fourier_spectral | L1→L2 | -0.0244 | 1,178 | True | True |  | — | — |
| terrain | compact_rbf | L0→L1 | -0.0085 | 124 | True | True |  | — | — |
| terrain | compact_rbf | L1→L2 | -0.0194 | 485 | True | True |  | — | — |
| terrain | local_hermite | L0→L1 | -0.0045 | 1,963 | True | True |  | — | — |
| terrain | local_hermite | L1→L2 | -0.0493 | 18,038 | True | True |  | — | — |
| terrain | sparse_volumetric | L0→L1 | -0.3607 | 2,938 | True | True |  | — | — |
| terrain | sparse_volumetric | L1→L2 | -0.0544 | 13,804 | True | True |  | — | — |
| terrain | parametric_patches | L0→L1 | 0.0048 | 614 | False | True |  | -0.0959 | — |
| terrain | parametric_patches | L1→L2 | 0.0045 | 503 | False | True |  | -0.0217 | — |
| terrain | structural_program | L0→L1 | -8.045e-04 | -9 | True | False |  | — | — |
| terrain | structural_program | L1→L2 | 6.091e-04 | 63 | False | True |  | — | — |
| terrain | hybrid | L0→L1 | -0.0044 | -257 | True | False |  | — | — |
| terrain | adaptive_region_selection | L0→L1 | -0.0552 | 106 | True | True |  | — | — |
| terrain | adaptive_region_selection | L1→L2 | 0.0073 | 1,216 | False | True |  | — | — |
| sharp_box | sdf_baseline | L0→L1 | -0.0301 | 441 | True | True |  | — | — |
| sharp_box | sdf_baseline | L1→L2 | -0.0113 | 972 | True | True |  | — | — |
| sharp_box | polynomial_implicit | L0→L1 | -0.0137 | 103 | True | True |  | — | — |
| sharp_box | polynomial_implicit | L1→L2 | -0.0277 | 311 | True | True |  | — | — |
| sharp_box | rational_implicit | L0→L1 | 0.0092 | 39 | False | True |  | — | — |
| sharp_box | rational_implicit | L1→L2 | -0.0255 | 320 | True | True |  | — | — |
| sharp_box | fourier_spectral | L0→L1 | -0.0637 | 579 | True | True |  | — | — |
| sharp_box | fourier_spectral | L1→L2 | -0.0119 | 1,157 | True | True |  | — | — |
| sharp_box | compact_rbf | L0→L1 | -0.0195 | 122 | True | True |  | — | — |
| sharp_box | compact_rbf | L1→L2 | -0.0194 | 460 | True | True |  | — | — |
| sharp_box | local_hermite | L0→L1 | -0.0132 | 700 | True | True |  | — | — |
| sharp_box | local_hermite | L1→L2 | -0.0083 | 5,521 | True | True |  | — | — |
| sharp_box | sparse_volumetric | L0→L1 | -0.1989 | 3,182 | True | True |  | — | — |
| sharp_box | sparse_volumetric | L1→L2 | -0.0621 | 13,671 | True | True |  | — | — |
| sharp_box | parametric_patches | L0→L1 | 0.0044 | 473 | False | True |  | -0.0129 | — |
| sharp_box | parametric_patches | L1→L2 | -0.0128 | 839 | True | True |  | -0.0313 | — |
| sharp_box | structural_program | L0→L1 | 0.0578 | -9 | False | False |  | — | — |
| sharp_box | structural_program | L1→L2 | -0.0369 | 9 | True | True |  | — | — |
| sharp_box | hybrid | L0→L1 | -0.0066 | -254 | True | False |  | — | — |
| sharp_box | adaptive_region_selection | L0→L1 | -0.0043 | 506 | True | True |  | — | — |
| sharp_box | adaptive_region_selection | L1→L2 | 0.0013 | 329 | False | True |  | — | — |
| repeated_structures | sdf_baseline | L0→L1 | -0.0205 | 3,551 | True | True |  | — | — |
| repeated_structures | sdf_baseline | L1→L2 | -0.0098 | 6,172 | True | True |  | — | — |
| repeated_structures | polynomial_implicit | L0→L1 | -0.0086 | 102 | True | True |  | — | — |
| repeated_structures | polynomial_implicit | L1→L2 | -0.0069 | 315 | True | True |  | — | — |
| repeated_structures | rational_implicit | L0→L1 | 0.0073 | 35 | False | True |  | — | — |
| repeated_structures | rational_implicit | L1→L2 | -0.0136 | 322 | True | True |  | — | — |
| repeated_structures | fourier_spectral | L0→L1 | -0.0063 | 576 | True | True |  | — | — |
| repeated_structures | fourier_spectral | L1→L2 | -0.0278 | 1,157 | True | True |  | — | — |
| repeated_structures | compact_rbf | L0→L1 | -0.0259 | 133 | True | True |  | — | — |
| repeated_structures | compact_rbf | L1→L2 | -0.0094 | 486 | True | True |  | — | — |
| repeated_structures | local_hermite | L0→L1 | -0.0785 | 1,867 | True | True |  | — | — |
| repeated_structures | local_hermite | L1→L2 | -0.0249 | 17,536 | True | True |  | — | — |
| repeated_structures | sparse_volumetric | L0→L1 | -0.1645 | 4,039 | True | True |  | — | — |
| repeated_structures | sparse_volumetric | L1→L2 | -0.0691 | 12,313 | True | True |  | — | — |
| repeated_structures | parametric_patches | L0→L1 | -0.0158 | 712 | True | True |  | -0.0476 | — |
| repeated_structures | parametric_patches | L1→L2 | -0.0144 | 1,239 | True | True |  | -0.0282 | — |
| repeated_structures | structural_program | L0→L1 | -4.001e-04 | 63 | True | True |  | — | — |
| repeated_structures | structural_program | L1→L2 | -0.0010 | 61 | True | True |  | — | — |
| repeated_structures | hybrid | L0→L1 | 3.260e-04 | -247 | False | False |  | — | — |
| repeated_structures | adaptive_region_selection | L0→L1 | -0.0107 | 474 | True | True |  | — | — |
| repeated_structures | adaptive_region_selection | L1→L2 | 3.262e-04 | 650 | False | True |  | — | — |
| thin_concavity | sdf_baseline | L0→L1 | -0.2646 | 460 | True | True |  | — | — |
| thin_concavity | sdf_baseline | L1→L2 | -0.0207 | 830 | True | True |  | — | — |
| thin_concavity | polynomial_implicit | L0→L1 | -0.0325 | 108 | True | True |  | — | — |
| thin_concavity | polynomial_implicit | L1→L2 | 9.613e-04 | 312 | False | True |  | — | — |
| thin_concavity | rational_implicit | L0→L1 | 0.0050 | 25 | False | True |  | — | — |
| thin_concavity | rational_implicit | L1→L2 | -3.529e-04 | 322 | True | True |  | — | — |
| thin_concavity | fourier_spectral | L0→L1 | -0.0071 | 575 | True | True |  | — | — |
| thin_concavity | fourier_spectral | L1→L2 | 0.0041 | 1,157 | False | True |  | — | — |
| thin_concavity | compact_rbf | L0→L1 | -0.0130 | 127 | True | True |  | — | — |
| thin_concavity | compact_rbf | L1→L2 | -0.0193 | 474 | True | True |  | — | — |
| thin_concavity | local_hermite | L0→L1 | -0.0020 | 1,198 | True | True |  | — | — |
| thin_concavity | local_hermite | L1→L2 | -0.0239 | 7,285 | True | True |  | — | — |
| thin_concavity | sparse_volumetric | L0→L1 | -0.1377 | 2,531 | True | True |  | — | — |
| thin_concavity | sparse_volumetric | L1→L2 | -0.0606 | 11,440 | True | True |  | — | — |
| thin_concavity | parametric_patches | L0→L1 | -0.0037 | 655 | True | True |  | -0.0899 | — |
| thin_concavity | parametric_patches | L1→L2 | 0.0093 | 597 | False | True |  | -0.0161 | — |
| thin_concavity | structural_program | L0→L1 | -0.0167 | 2 | True | True |  | — | — |
| thin_concavity | structural_program | L1→L2 | -5.736e-04 | 0 | True | True |  | — | — |
| thin_concavity | hybrid | L0→L1 | -0.0053 | -219 | True | False |  | — | — |
| thin_concavity | adaptive_region_selection | L0→L1 | 0.0074 | 29 | False | True |  | — | — |
| thin_concavity | adaptive_region_selection | L1→L2 | -0.0093 | 399 | True | True |  | — | — |
| hollow_shell | sdf_baseline | L0→L1 | -0.0138 | 594 | True | True |  | — | — |
| hollow_shell | sdf_baseline | L1→L2 | -0.0036 | 1,140 | True | True |  | — | — |
| hollow_shell | polynomial_implicit | L0→L1 | -0.0193 | 107 | True | True |  | — | — |
| hollow_shell | polynomial_implicit | L1→L2 | -0.0286 | 322 | True | True |  | — | — |
| hollow_shell | rational_implicit | L0→L1 | -0.0794 | 28 | True | True |  | — | — |
| hollow_shell | rational_implicit | L1→L2 | -0.0014 | 324 | True | True |  | — | — |
| hollow_shell | fourier_spectral | L0→L1 | -0.0600 | 576 | True | True |  | — | — |
| hollow_shell | fourier_spectral | L1→L2 | -0.0043 | 1,156 | True | True |  | — | — |
| hollow_shell | compact_rbf | L0→L1 | -0.0595 | 127 | True | True |  | — | — |
| hollow_shell | compact_rbf | L1→L2 | -0.0127 | 489 | True | True |  | — | — |
| hollow_shell | local_hermite | L0→L1 | -0.0593 | 526 | True | True |  | — | — |
| hollow_shell | local_hermite | L1→L2 | -0.0369 | 5,221 | True | True |  | — | — |
| hollow_shell | sparse_volumetric | L0→L1 | -0.0999 | 4,274 | True | True |  | — | — |
| hollow_shell | sparse_volumetric | L1→L2 | -0.0279 | 29,854 | True | True |  | — | — |
| hollow_shell | parametric_patches | L0→L1 | 0.0110 | 245 | False | True |  | 0.0922 | — |
| hollow_shell | parametric_patches | L1→L2 | 0.0163 | 638 | False | True |  | -0.0346 | — |
| hollow_shell | structural_program | L0→L1 | 2.592e-06 | 2 | False | True |  | — | — |
| hollow_shell | structural_program | L1→L2 | 2.875e-05 | -4 | False | False |  | — | — |
| hollow_shell | hybrid | L0→L1 | -0.0099 | -250 | True | False |  | — | — |
| hollow_shell | adaptive_region_selection | L0→L1 | 0.0066 | 448 | False | True |  | — | — |
| hollow_shell | adaptive_region_selection | L1→L2 | -0.0047 | 754 | True | True |  | — | — |
| disconnected_parts | sdf_baseline | L0→L1 | -0.0098 | 2,451 | True | True |  | — | — |
| disconnected_parts | sdf_baseline | L1→L2 | -0.0040 | 4,162 | True | True |  | — | — |
| disconnected_parts | polynomial_implicit | L0→L1 | -0.0462 | 108 | True | True |  | — | — |
| disconnected_parts | polynomial_implicit | L1→L2 | -0.0113 | 316 | True | True |  | — | — |
| disconnected_parts | rational_implicit | L0→L1 | 0.0098 | 28 | False | True |  | — | — |
| disconnected_parts | rational_implicit | L1→L2 | -0.0218 | 320 | True | True |  | — | — |
| disconnected_parts | fourier_spectral | L0→L1 | -0.0621 | 571 | True | True |  | — | — |
| disconnected_parts | fourier_spectral | L1→L2 | -0.0023 | 1,169 | True | True |  | — | — |
| disconnected_parts | compact_rbf | L0→L1 | -0.0319 | 129 | True | True |  | — | — |
| disconnected_parts | compact_rbf | L1→L2 | -0.0068 | 490 | True | True |  | — | — |
| disconnected_parts | local_hermite | L0→L1 | -0.0157 | 1,387 | True | True |  | — | — |
| disconnected_parts | local_hermite | L1→L2 | -0.0101 | 13,409 | True | True |  | — | — |
| disconnected_parts | sparse_volumetric | L0→L1 | -0.1430 | 4,058 | True | True |  | — | — |
| disconnected_parts | sparse_volumetric | L1→L2 | -0.0303 | 14,911 | True | True |  | — | — |
| disconnected_parts | parametric_patches | L0→L1 | -0.0129 | 797 | True | True |  | -0.0433 | — |
| disconnected_parts | parametric_patches | L1→L2 | -0.0029 | 1,458 | True | True |  | -0.0033 | — |
| disconnected_parts | structural_program | L0→L1 | -8.350e-04 | 1 | True | True |  | — | — |
| disconnected_parts | structural_program | L1→L2 | -0.0453 | -11 | True | False |  | — | — |
| disconnected_parts | hybrid | L0→L1 | 0.0041 | -259 | False | False |  | — | — |
| disconnected_parts | adaptive_region_selection | L0→L1 | 1.060e-17 | 141 | True | True |  | — | — |
| disconnected_parts | adaptive_region_selection | L1→L2 | -1.072e-17 | 245 | True | True |  | — | — |
| curved_ripple | sdf_baseline | L0→L1 | -0.0046 | 3,323 | True | True |  | — | — |
| curved_ripple | sdf_baseline | L1→L2 | -0.0057 | 5,810 | True | True |  | — | — |
| curved_ripple | polynomial_implicit | L0→L1 | 1.533e-04 | 106 | False | True |  | — | — |
| curved_ripple | polynomial_implicit | L1→L2 | -8.894e-04 | 314 | True | True |  | — | — |
| curved_ripple | rational_implicit | L0→L1 | 0.0157 | 29 | False | True |  | — | — |
| curved_ripple | rational_implicit | L1→L2 | -0.0195 | 323 | True | True |  | — | — |
| curved_ripple | fourier_spectral | L0→L1 | 0.0023 | 580 | False | True |  | — | — |
| curved_ripple | fourier_spectral | L1→L2 | -0.0191 | 1,168 | True | True |  | — | — |
| curved_ripple | compact_rbf | L0→L1 | -0.0115 | 132 | True | True |  | — | — |
| curved_ripple | compact_rbf | L1→L2 | -0.0029 | 483 | True | True |  | — | — |
| curved_ripple | local_hermite | L0→L1 | -0.0118 | 1,268 | True | True |  | — | — |
| curved_ripple | local_hermite | L1→L2 | -0.0166 | 12,155 | True | True |  | — | — |
| curved_ripple | sparse_volumetric | L0→L1 | -0.0790 | 5,028 | True | True |  | — | — |
| curved_ripple | sparse_volumetric | L1→L2 | -0.0325 | 30,822 | True | True |  | — | — |
| curved_ripple | parametric_patches | L0→L1 | -0.0066 | 595 | True | True |  | -0.0351 | — |
| curved_ripple | parametric_patches | L1→L2 | -0.0144 | 996 | True | True |  | -0.0418 | — |
| curved_ripple | structural_program | L0→L1 | 2.259e-04 | 25 | False | True |  | — | — |
| curved_ripple | structural_program | L1→L2 | -9.728e-05 | 53 | True | True |  | — | — |
| curved_ripple | hybrid | L0→L1 | -9.640e-04 | -265 | True | False |  | — | — |
| curved_ripple | adaptive_region_selection | L0→L1 | -0.0026 | 198 | True | True |  | — | — |
| curved_ripple | adaptive_region_selection | L1→L2 | -0.0026 | 1,123 | True | True |  | — | — |
| rabbit | sdf_baseline | L0→L1 | -0.0101 | 4,200 | True | True | True | — | 0.939 |
| rabbit | sdf_baseline | L1→L2 | -0.0087 | 7,180 | True | True | False | — | 0.923 |
| rabbit | polynomial_implicit | L0→L1 | -0.0083 | 103 | True | True | False | — | — |
| rabbit | polynomial_implicit | L1→L2 | -0.0325 | 318 | True | True | False | — | — |
| rabbit | rational_implicit | L0→L1 | 0.0289 | 30 | False | True | False | — | — |
| rabbit | rational_implicit | L1→L2 | -0.0449 | 317 | True | True | False | — | — |
| rabbit | fourier_spectral | L0→L1 | -0.0377 | 571 | True | True | False | — | — |
| rabbit | fourier_spectral | L1→L2 | -0.0102 | 1,172 | True | True | False | — | — |
| rabbit | compact_rbf | L0→L1 | -0.0331 | 128 | True | True | False | — | 0.878 |
| rabbit | compact_rbf | L1→L2 | -0.0085 | 476 | True | True | True | — | 0.812 |
| rabbit | local_hermite | L0→L1 | -0.0206 | 1,931 | True | True | True | — | 0.826 |
| rabbit | local_hermite | L1→L2 | -0.0207 | 18,219 | True | True | False | — | 0.914 |
| rabbit | sparse_volumetric | L0→L1 | -0.1036 | 5,819 | True | True | True | — | — |
| rabbit | sparse_volumetric | L1→L2 | -0.0288 | 29,659 | True | True | False | — | — |
| rabbit | parametric_patches | L0→L1 | -0.0791 | 808 | True | True |  | -0.1069 | 0.311 |
| rabbit | parametric_patches | L1→L2 | 0.0020 | 924 | False | True |  | -0.0252 | 0.646 |
| rabbit | structural_program | L0→L1 | 0.0125 | 23 | False | True | False | — | — |
| rabbit | structural_program | L1→L2 | -0.0057 | 37 | True | True | False | — | — |
| rabbit | hybrid | L0→L1 | -3.023e-05 | -255 | True | False | True | — | — |
| rabbit | adaptive_region_selection | L0→L1 | -0.0116 | 771 | True | True |  | — | — |
| rabbit | adaptive_region_selection | L1→L2 | -0.0129 | 786 | True | True |  | — | — |

GPU LOD measurements (actual Vulkan kernels; patch uses ray–triangle intersection):

| shape | family | tag | eval ok | eval ns/pt | eval ms | CPU/GPU max diff | march/render ok | march ms | hit frac | VGPR | SGPR | spill | SPIR-V instr | composite ns/pt | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aircraft_assembly | sdf_baseline | grid10_fp16 | yes | 19.8 | — | — | yes | — | — | — | — | — | — | — |  |
| aircraft_assembly | sdf_baseline | grid14_fp16 | yes | 20.2 | — | — | yes | — | — | — | — | — | — | — |  |
| aircraft_assembly | sdf_baseline | grid18_fp16 | yes | 81.3 | — | — | yes | — | — | — | — | — | — | — |  |
| rabbit | sdf_baseline | grid10_fp16 | yes | 25.4 | — | — | yes | — | — | — | — | — | — | — |  |
| rabbit | sdf_baseline | grid14_fp16 | yes | 26.3 | — | — | yes | — | — | — | — | — | — | — |  |
| rabbit | sdf_baseline | grid18_fp16 | yes | 25.4 | — | — | yes | — | — | — | — | — | — | — |  |
| aircraft_assembly | compact_rbf | rbf24_08 | yes | 58.3 | — | — | yes | — | — | — | — | — | — | — |  |
| aircraft_assembly | compact_rbf | rbf32_10 | yes | 71.9 | — | — | yes | — | — | — | — | — | — | — |  |
| aircraft_assembly | compact_rbf | rbf64_11 | yes | 131.7 | — | — | yes | — | — | — | — | — | — | — |  |
| rabbit | compact_rbf | rbf24_08 | yes | 58.5 | — | — | yes | — | — | — | — | — | — | — |  |
| rabbit | compact_rbf | rbf32_10 | yes | 73.1 | — | — | yes | — | — | — | — | — | — | — |  |
| rabbit | compact_rbf | rbf64_11 | yes | 131.2 | — | — | yes | — | — | — | — | — | — | — |  |
| aircraft_assembly | local_hermite | hermite_d1_c3 | yes | 19.4 | — | — | yes | — | — | — | — | — | — | — |  |
| aircraft_assembly | local_hermite | hermite_d2_q2 | yes | 18.7 | — | — | yes | — | — | — | — | — | — | — |  |
| aircraft_assembly | local_hermite | hermite_d3_q2 | yes | 20.0 | — | — | yes | — | — | — | — | — | — | — |  |
| rabbit | local_hermite | hermite_d1_c3 | yes | 19.0 | — | — | yes | — | — | — | — | — | — | — |  |
| rabbit | local_hermite | hermite_d2_q2 | yes | 18.5 | — | — | yes | — | — | — | — | — | — | — |  |
| rabbit | local_hermite | hermite_d3_q2 | yes | 19.4 | — | — | yes | — | — | — | — | — | — | — |  |
| aircraft_assembly | parametric_patches | patch4_c3 | yes | 61.6 | — | — | yes | — | — | — | — | — | — | — |  |
| aircraft_assembly | parametric_patches | patch8_c3 | yes | 30.8 | — | — | yes | — | — | — | — | — | — | — |  |
| aircraft_assembly | parametric_patches | patch16_c3 | yes | 15.8 | — | — | yes | — | — | — | — | — | — | — |  |
| rabbit | parametric_patches | patch4_c3 | yes | 61.4 | — | — | yes | — | — | — | — | — | — | — |  |
| rabbit | parametric_patches | patch8_c3 | yes | 7.8 | — | — | yes | — | — | — | — | — | — | — |  |
| rabbit | parametric_patches | patch16_c3 | yes | 21.2 | — | — | yes | — | — | — | — | — | — | — |  |

## 14. Experiment E11 — Joint representation + compression optimization

```json
{
  "selection": "validation target (surface RMS <= 0.025 and max <= 0.09), minimum complete serialized zlib bytes; fallback minimum validation RMS",
  "quantization": "fp32, fp16, int16",
  "shared_dictionary": "K=4 centered degree-3 patch templates + fp32 center/scale + int8 residual; dictionary bytes included in standalone size and amortized over dataset for shared mode",
  "pareto_objectives": [
    "zlib_bytes",
    "test_surface_rms"
  ]
}
```

| shape | selected key | family | precision | test RMS | test max | zlib B | raw B | test target | best FP32 base key | base family | base test RMS | base zlib B | bytes saved vs base | candidates | test Pareto front keys |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | struct4_k4 | structural_program | fp32 | 8.345e-09 | 8.345e-09 | 46 | 51 | yes | struct4_k4 | structural_program | 8.345e-09 | 46 | 0 | 61 | struct4_k4, analytic_csg |
| torus | struct2_k2 | structural_program | fp32 | 0.0012 | 0.0022 | 75 | 76 | yes | struct2_k2 | structural_program | 0.0012 | 75 | 0 | 61 | struct2_k2, struct1_k1, analytic_csg |
| mechanical_assembly | analytic_csg | sdf_baseline | fp32 | 1.318e-15 | 9.735e-15 | 944 | 9,411 | yes | analytic_csg | sdf_baseline | 1.318e-15 | 944 | 0 | 61 | struct1_k1, analytic_csg |
| aircraft_assembly | adaptive_k6 | adaptive_region_selection | fp32 | 0.0374 | 0.1175 | 1,582 | 3,697 | no | adaptive_k6 | adaptive_region_selection | 0.0374 | 1,582 | 0 | 61 | struct1_k1, struct2_k2, rbf64_11@fp16, rbf64_11@int16, adaptive_k6, spectral3@fp16, spectral3@int16, analytic_csg |
| vehicle | poly6@fp16 | polynomial_implicit | fp16 | 0.0205 | 0.0576 | 782 | 1,844 | yes | poly6 | polynomial_implicit | 0.0206 | 979 | 197 | 60 | struct2_k2, struct4_k4, poly4, poly6@fp16, spectral2@fp16, spectral2@int16, spectral3, grid24_fp16, wavelet32_fp16, grid32_fp16 |
| repeated_architecture | analytic_csg | sdf_baseline | fp32 | 4.776e-16 | 3.160e-15 | 1,258 | 26,792 | yes | analytic_csg | sdf_baseline | 4.776e-16 | 1,258 | 0 | 61 | struct1_k1, struct4_k4, poly3, rbf64_11@fp16, rbf64_11@int16, grid10_fp16, analytic_csg |
| terrain | rat42@fp16 | rational_implicit | fp16 | 0.0188 | 0.0498 | 654 | 1,480 | yes | rat42 | rational_implicit | 0.0204 | 762 | 108 | 60 | struct2_k2, rat42@fp16, rat62, spectral3@fp16, spectral3@int16, spectral3, grid24_fp16, wavelet32_fp16, grid32_fp16 |
| sharp_box | grid14_fp16 | sdf_baseline | fp32 | 0.0179 | 0.0573 | 1,506 | 23,412 | yes | grid14_fp16 | sdf_baseline | 0.0179 | 1,506 | 0 | 60 | struct2_k2, struct1_k1, poly6@fp16, poly6@int16, spectral3@fp16, grid18_fp16, grid32_fp16, wavelet32_fp16 |
| repeated_structures | struct1_k1 | structural_program | fp32 | 0.0229 | 0.0518 | 89 | 86 | yes | struct1_k1 | structural_program | 0.0229 | 89 | 0 | 60 | struct1_k1, struct2_k2, struct4_k4, poly6, rat62, adaptive_k6, patch24_q2@fp16, patch24_q2@int16, spectral3, wavelet32_fp16 |
| thin_concavity | struct1_k1 | structural_program | fp32 | 0.0292 | 0.1535 | 82 | 81 | no | struct1_k1 | structural_program | 0.0292 | 82 | 0 | 61 | struct1_k1, struct4_k4, analytic_csg |
| hollow_shell | rat42@fp16 | rational_implicit | fp16 | 0.0120 | 0.0289 | 664 | 1,485 | yes | adaptive_k4 | adaptive_region_selection | 0.0138 | 714 | 50 | 60 | struct4_k4, struct1_k1, poly3, rat42@fp16, rat42@int16, rat42, poly6@fp16, poly6@int16, spectral2@int16, spectral2@fp16, grid14_fp16, grid16_fp16, grid18_fp16, grid24_fp16, grid32_fp16 |
| disconnected_parts | struct4_k4 | structural_program | fp32 | 3.655e-09 | 7.978e-09 | 73 | 85 | yes | struct4_k4 | structural_program | 3.655e-09 | 73 | 0 | 60 | struct4_k4 |
| curved_ripple | rat41@fp16 | rational_implicit | fp16 | 0.0289 | 0.0815 | 643 | 1,397 | no | rat41 | rational_implicit | 0.0289 | 736 | 93 | 60 | struct1_k1, rat41@fp16, rat62, spectral3, grid18_fp16, hermite_d3_q2, grid24_fp16, wavelet32_fp16 |
| rabbit | spectral3@fp16 | fourier_spectral | fp16 | 0.0114 | 0.0429 | 1,666 | 5,852 | yes | hermite_d2_q2 | local_hermite | 0.0285 | 3,237 | 1,571 | 60 | struct1_k1, spectral1, poly6@fp16, poly6@int16, rbf64_11@fp16, rbf64_11@int16, spectral2, spectral3@fp16, spectral3@int16, spectral3, grid16_fp16, grid18_fp16, wavelet32_fp16, grid32_fp16 |

Summary: `{'shapes': 14, 'selected_families': {'structural_program': 5, 'sdf_baseline': 3, 'adaptive_region_selection': 1, 'polynomial_implicit': 1, 'rational_implicit': 3, 'fourier_spectral': 1}, 'quantization_ablation': {'rows': 224, 'ok': 224, 'mean_bytes_reduction_fraction': 0.2374154605020126, 'mean_val_rms_increase': -7.641267607237627e-06, 'pass_retention_count': 118, 'base_pass_count': 118}, 'shared_dictionary': {'available': True, 'error': None, 'K': 4, 'degree': 3, 'dictionary_raw_bytes': 967, 'dictionary_zlib_bytes': 951, 'shapes_encoded': 14, 'variants': [{'shape': 'sphere', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 3601, 'fp32_rms': 0.018027168426600466, 'dict_standalone_zlib_bytes': 2320, 'dict_shared_zlib_bytes': 1580, 'dict_amortized_dataset_bytes': 1647.9285714285713, 'dict_rms': 0.01803191525010288, 'control_max_abs_error': 0.0017453816508389286}, {'shape': 'torus', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 3058, 'fp32_rms': 0.043187509190553516, 'dict_standalone_zlib_bytes': 2324, 'dict_shared_zlib_bytes': 1584, 'dict_amortized_dataset_bytes': 1651.9285714285713, 'dict_rms': 0.04335783518269926, 'control_max_abs_error': 0.001617783400304107}, {'shape': 'mechanical_assembly', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2509, 'fp32_rms': 0.04848628051661688, 'dict_standalone_zlib_bytes': 2344, 'dict_shared_zlib_bytes': 1610, 'dict_amortized_dataset_bytes': 1677.9285714285713, 'dict_rms': 0.047793430372421446, 'control_max_abs_error': 0.0015472435279383911}, {'shape': 'aircraft_assembly', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2842, 'fp32_rms': 0.038599585089903916, 'dict_standalone_zlib_bytes': 2347, 'dict_shared_zlib_bytes': 1603, 'dict_amortized_dataset_bytes': 1670.9285714285713, 'dict_rms': 0.03865295681995741, 'control_max_abs_error': 0.0015892441388070666}, {'shape': 'vehicle', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2721, 'fp32_rms': 0.04602082011949198, 'dict_standalone_zlib_bytes': 2331, 'dict_shared_zlib_bytes': 1594, 'dict_amortized_dataset_bytes': 1661.9285714285713, 'dict_rms': 0.045163726048217896, 'control_max_abs_error': 0.0012781977565835406}, {'shape': 'repeated_architecture', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 1563, 'fp32_rms': 0.15207546113764758, 'dict_standalone_zlib_bytes': 1818, 'dict_shared_zlib_bytes': 1065, 'dict_amortized_dataset_bytes': 1132.9285714285713, 'dict_rms': 0.1520607579200304, 'control_max_abs_error': 0.0020136479298183407}, {'shape': 'terrain', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2441, 'fp32_rms': 0.08587647161224816, 'dict_standalone_zlib_bytes': 2331, 'dict_shared_zlib_bytes': 1596, 'dict_amortized_dataset_bytes': 1663.9285714285713, 'dict_rms': 0.09471272969568081, 'control_max_abs_error': 0.001633306429687953}, {'shape': 'sharp_box', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2610, 'fp32_rms': 0.06797864182520764, 'dict_standalone_zlib_bytes': 2334, 'dict_shared_zlib_bytes': 1592, 'dict_amortized_dataset_bytes': 1659.9285714285713, 'dict_rms': 0.06916181167419354, 'control_max_abs_error': 0.0017092772446166693}, {'shape': 'repeated_structures', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 3285, 'fp32_rms': 0.019356396288398026, 'dict_standalone_zlib_bytes': 2337, 'dict_shared_zlib_bytes': 1591, 'dict_amortized_dataset_bytes': 1658.9285714285713, 'dict_rms': 0.019416746086093648, 'control_max_abs_error': 0.001182990334008427}, {'shape': 'thin_concavity', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2609, 'fp32_rms': 0.055689142458968686, 'dict_standalone_zlib_bytes': 2340, 'dict_shared_zlib_bytes': 1601, 'dict_amortized_dataset_bytes': 1668.9285714285713, 'dict_rms': 0.05517603219762373, 'control_max_abs_error': 0.0013141768585998581}, {'shape': 'hollow_shell', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2302, 'fp32_rms': 0.09382103741229132, 'dict_standalone_zlib_bytes': 2343, 'dict_shared_zlib_bytes': 1601, 'dict_amortized_dataset_bytes': 1668.9285714285713, 'dict_rms': 0.0957718418725733, 'control_max_abs_error': 0.002014679117776752}, {'shape': 'disconnected_parts', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 3632, 'fp32_rms': 0.008794613320185635, 'dict_standalone_zlib_bytes': 2328, 'dict_shared_zlib_bytes': 1579, 'dict_amortized_dataset_bytes': 1646.9285714285713, 'dict_rms': 0.008779327889146617, 'control_max_abs_error': 0.0010825326388410744}, {'shape': 'curved_ripple', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2857, 'fp32_rms': 0.060604533692042, 'dict_standalone_zlib_bytes': 2333, 'dict_shared_zlib_bytes': 1592, 'dict_amortized_dataset_bytes': 1659.9285714285713, 'dict_rms': 0.06052211246482851, 'control_max_abs_error': 0.0017829190095198233}, {'shape': 'rabbit', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2889, 'fp32_rms': 0.048570227882277585, 'dict_standalone_zlib_bytes': 2332, 'dict_shared_zlib_bytes': 1589, 'dict_amortized_dataset_bytes': 1656.9285714285713, 'dict_rms': 0.04862295611842295, 'control_max_abs_error': 0.0017350493990682114}, {'shape': 'sphere', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 2151, 'fp32_rms': 0.012489554692501107, 'dict_standalone_zlib_bytes': 1807, 'dict_shared_zlib_bytes': 1051, 'dict_amortized_dataset_bytes': 1118.9285714285713, 'dict_rms': 0.01244800258943944, 'control_max_abs_error': 0.0015253712306222966}, {'shape': 'torus', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1811, 'fp32_rms': 0.07527554987039187, 'dict_standalone_zlib_bytes': 1805, 'dict_shared_zlib_bytes': 1050, 'dict_amortized_dataset_bytes': 1117.9285714285713, 'dict_rms': 0.07468644192478935, 'control_max_abs_error': 0.0016106195356918596}, {'shape': 'mechanical_assembly', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1585, 'fp32_rms': 0.07367249854361588, 'dict_standalone_zlib_bytes': 1815, 'dict_shared_zlib_bytes': 1059, 'dict_amortized_dataset_bytes': 1126.9285714285713, 'dict_rms': 0.07432001592489026, 'control_max_abs_error': 0.0015541617533986196}, {'shape': 'aircraft_assembly', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1807, 'fp32_rms': 0.06110225409477574, 'dict_standalone_zlib_bytes': 1820, 'dict_shared_zlib_bytes': 1067, 'dict_amortized_dataset_bytes': 1134.9285714285713, 'dict_rms': 0.061119885977601734, 'control_max_abs_error': 0.002003203971231493}, {'shape': 'vehicle', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1823, 'fp32_rms': 0.07802363784094105, 'dict_standalone_zlib_bytes': 1809, 'dict_shared_zlib_bytes': 1057, 'dict_amortized_dataset_bytes': 1124.9285714285713, 'dict_rms': 0.07825840956613278, 'control_max_abs_error': 0.001754890415605087}, {'shape': 'repeated_architecture', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1561, 'fp32_rms': 0.15207546113764758, 'dict_standalone_zlib_bytes': 1818, 'dict_shared_zlib_bytes': 1065, 'dict_amortized_dataset_bytes': 1132.9285714285713, 'dict_rms': 0.1520607579200304, 'control_max_abs_error': 0.0020136479298183407}, {'shape': 'terrain', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1938, 'fp32_rms': 0.0813683408106627, 'dict_standalone_zlib_bytes': 1807, 'dict_shared_zlib_bytes': 1056, 'dict_amortized_dataset_bytes': 1123.9285714285713, 'dict_rms': 0.081381554698662, 'control_max_abs_error': 0.0016040925868048284}, {'shape': 'sharp_box', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1771, 'fp32_rms': 0.08078897354497436, 'dict_standalone_zlib_bytes': 1805, 'dict_shared_zlib_bytes': 1054, 'dict_amortized_dataset_bytes': 1121.9285714285713, 'dict_rms': 0.08167158127139275, 'control_max_abs_error': 0.0014594758855104306}, {'shape': 'repeated_structures', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 2046, 'fp32_rms': 0.033740620934520044, 'dict_standalone_zlib_bytes': 1812, 'dict_shared_zlib_bytes': 1059, 'dict_amortized_dataset_bytes': 1126.9285714285713, 'dict_rms': 0.03386581317103002, 'control_max_abs_error': 0.0012521560102998902}, {'shape': 'thin_concavity', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 2012, 'fp32_rms': 0.04636502937607103, 'dict_standalone_zlib_bytes': 1812, 'dict_shared_zlib_bytes': 1058, 'dict_amortized_dataset_bytes': 1125.9285714285713, 'dict_rms': 0.04656409176329705, 'control_max_abs_error': 0.0015009027760375937}, {'shape': 'hollow_shell', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1664, 'fp32_rms': 0.0774959516866253, 'dict_standalone_zlib_bytes': 1817, 'dict_shared_zlib_bytes': 1065, 'dict_amortized_dataset_bytes': 1132.9285714285713, 'dict_rms': 0.0770072641820847, 'control_max_abs_error': 0.0017344608337595546}, {'shape': 'disconnected_parts', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 2174, 'fp32_rms': 0.011735692699058501, 'dict_standalone_zlib_bytes': 1814, 'dict_shared_zlib_bytes': 1056, 'dict_amortized_dataset_bytes': 1123.9285714285713, 'dict_rms': 0.01181797203411407, 'control_max_abs_error': 0.00112497342697504}, {'shape': 'curved_ripple', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1861, 'fp32_rms': 0.0750535017328014, 'dict_standalone_zlib_bytes': 1814, 'dict_shared_zlib_bytes': 1062, 'dict_amortized_dataset_bytes': 1129.9285714285713, 'dict_rms': 0.07981986161763398, 'control_max_abs_error': 0.0017829827125788317}, {'shape': 'rabbit', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1965, 'fp32_rms': 0.04653821395121192, 'dict_standalone_zlib_bytes': 1797, 'dict_shared_zlib_bytes': 1047, 'dict_amortized_dataset_bytes': 1114.9285714285713, 'dict_rms': 0.046561411748637094, 'control_max_abs_error': 0.0015972947887355204}], 'dataset_patch16_fp32_total_bytes': 38919, 'dataset_patch16_shared_dictionary_total_bytes': 22728, 'dataset_total_bytes_saved': 16191, 'dataset_total_saving_fraction': 0.4160178832960765}, 'mean_selected_zlib_bytes': 718.8571428571429, 'mean_selected_test_rms': 0.014300220015144029, 'total_bytes_saved_vs_fp32_best_base': 2019.0, 'pareto_front_total_size': 100}`

### Weighted/family precision quantization ablation

Summary: rows `224`, ok `224`, mean byte reduction fraction `0.237`, mean validation RMS increase `-7.641e-06`, validation-pass retention `118/118`.

| shape | family | base config | precision | base test RMS | quant test RMS | base zlib B | quant zlib B | byte reduction | base val RMS | quant val RMS | base val pass | quant val pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | polynomial_implicit | poly3 | fp16 | 0.0048 | 0.0047 | 556 | 499 | 0.103 | 0.0047 | 0.0046 | True | True |
| sphere | polynomial_implicit | poly3 | int16 | 0.0048 | 0.0048 | 556 | 519 | 0.067 | 0.0047 | 0.0047 | True | True |
| sphere | rational_implicit | rat41 | fp16 | 0.0022 | 0.0022 | 729 | 633 | 0.132 | 0.0022 | 0.0022 | True | True |
| sphere | rational_implicit | rat41 | int16 | 0.0022 | 0.0022 | 729 | 680 | 0.067 | 0.0022 | 0.0022 | True | True |
| sphere | fourier_spectral | spectral1 | fp16 | 0.0075 | 0.0075 | 601 | 532 | 0.115 | 0.0082 | 0.0083 | True | True |
| sphere | fourier_spectral | spectral1 | int16 | 0.0075 | 0.0075 | 601 | 547 | 0.090 | 0.0082 | 0.0082 | True | True |
| sphere | compact_rbf | rbf32_10 | fp16 | 0.0035 | 0.0035 | 1,036 | 745 | 0.281 | 0.0048 | 0.0048 | True | True |
| sphere | compact_rbf | rbf32_10 | int16 | 0.0035 | 0.0035 | 1,036 | 856 | 0.174 | 0.0048 | 0.0048 | True | True |
| sphere | local_hermite | hermite_d1_c3 | fp16 | 0.0192 | 0.0192 | 744 | 719 | 0.034 | 0.0183 | 0.0184 | True | True |
| sphere | local_hermite | hermite_d1_c3 | int16 | 0.0192 | 0.0192 | 744 | 765 | -0.028 | 0.0183 | 0.0183 | True | True |
| sphere | sparse_volumetric | sparse_d4 | fp16 | 0.0310 | 0.0310 | 34,598 | 29,938 | 0.135 | 0.0244 | 0.0244 | True | True |
| sphere | sparse_volumetric | sparse_d4 | int16 | 0.0310 | 0.0310 | 34,598 | 28,836 | 0.167 | 0.0244 | 0.0244 | True | True |
| sphere | parametric_patches | patch8_c3 | fp16 | 0.0125 | 0.0125 | 2,151 | 1,422 | 0.339 | 0.0166 | 0.0166 | True | True |
| sphere | parametric_patches | patch8_c3 | int16 | 0.0125 | 0.0125 | 2,151 | 1,512 | 0.297 | 0.0166 | 0.0166 | True | True |
| sphere | hybrid | hybrid_spec1_h2q | fp16 | 0.0090 | 0.0090 | 3,691 | 2,480 | 0.328 | 0.0112 | 0.0112 | True | True |
| sphere | hybrid | hybrid_spec1_h2q | int16 | 0.0090 | 0.0090 | 3,691 | 2,647 | 0.283 | 0.0112 | 0.0112 | True | True |
| torus | polynomial_implicit | poly6 | fp16 | 0.0052 | 0.0052 | 981 | 784 | 0.201 | 0.0045 | 0.0046 | True | True |
| torus | polynomial_implicit | poly6 | int16 | 0.0052 | 0.0052 | 981 | 802 | 0.182 | 0.0045 | 0.0045 | True | True |
| torus | rational_implicit | rat62 | fp16 | 0.0071 | 0.0070 | 1,077 | 865 | 0.197 | 0.0059 | 0.0058 | True | True |
| torus | rational_implicit | rat62 | int16 | 0.0071 | 0.0071 | 1,077 | 915 | 0.150 | 0.0059 | 0.0059 | True | True |
| torus | fourier_spectral | spectral2 | fp16 | 0.0031 | 0.0032 | 1,168 | 920 | 0.212 | 0.0027 | 0.0027 | True | True |
| torus | fourier_spectral | spectral2 | int16 | 0.0031 | 0.0031 | 1,168 | 916 | 0.216 | 0.0027 | 0.0027 | True | True |
| torus | compact_rbf | rbf32_10 | fp16 | 0.0155 | 0.0155 | 1,034 | 744 | 0.280 | 0.0175 | 0.0176 | True | True |
| torus | compact_rbf | rbf32_10 | int16 | 0.0155 | 0.0155 | 1,034 | 851 | 0.177 | 0.0175 | 0.0175 | True | True |
| torus | local_hermite | hermite_d2_q2 | fp16 | 0.0080 | 0.0080 | 1,389 | 1,245 | 0.104 | 0.0075 | 0.0075 | True | True |
| torus | local_hermite | hermite_d2_q2 | int16 | 0.0080 | 0.0080 | 1,389 | 1,413 | -0.017 | 0.0075 | 0.0075 | True | True |
| torus | sparse_volumetric | sparse_d4 | fp16 | 0.0255 | 0.0255 | 25,239 | 21,471 | 0.149 | 0.0278 | 0.0278 | False | False |
| torus | sparse_volumetric | sparse_d4 | int16 | 0.0255 | 0.0255 | 25,239 | 21,057 | 0.166 | 0.0278 | 0.0278 | False | False |
| torus | parametric_patches | patch24_q2 | fp16 | 0.0147 | 0.0147 | 3,129 | 1,945 | 0.378 | 0.0145 | 0.0145 | True | True |
| torus | parametric_patches | patch24_q2 | int16 | 0.0147 | 0.0147 | 3,129 | 2,067 | 0.339 | 0.0145 | 0.0145 | True | True |
| torus | hybrid | hybrid_spec1_h2q | fp16 | 0.0104 | 0.0104 | 3,732 | 2,481 | 0.335 | 0.0107 | 0.0107 | True | True |
| torus | hybrid | hybrid_spec1_h2q | int16 | 0.0104 | 0.0104 | 3,732 | 2,648 | 0.290 | 0.0107 | 0.0107 | True | True |
| mechanical_assembly | polynomial_implicit | poly6 | fp16 | 0.0598 | 0.0598 | 985 | 785 | 0.203 | 0.0470 | 0.0470 | False | False |
| mechanical_assembly | polynomial_implicit | poly6 | int16 | 0.0598 | 0.0597 | 985 | 826 | 0.161 | 0.0470 | 0.0470 | False | False |
| mechanical_assembly | rational_implicit | rat62 | fp16 | 0.0932 | 0.0927 | 1,087 | 877 | 0.193 | 0.0651 | 0.0654 | False | False |
| mechanical_assembly | rational_implicit | rat62 | int16 | 0.0932 | 0.0930 | 1,087 | 927 | 0.147 | 0.0651 | 0.0654 | False | False |
| mechanical_assembly | fourier_spectral | spectral3 | fp16 | 0.0174 | 0.0173 | 2,355 | 1,668 | 0.292 | 0.0142 | 0.0136 | True | True |
| mechanical_assembly | fourier_spectral | spectral3 | int16 | 0.0174 | 0.0175 | 2,355 | 1,734 | 0.264 | 0.0142 | 0.0142 | True | True |
| mechanical_assembly | compact_rbf | rbf64_11 | fp16 | 0.0627 | 0.0603 | 1,520 | 1,018 | 0.330 | 0.0453 | 0.0438 | False | False |
| mechanical_assembly | compact_rbf | rbf64_11 | int16 | 0.0627 | 0.0626 | 1,520 | 1,145 | 0.247 | 0.0453 | 0.0453 | False | False |
| mechanical_assembly | local_hermite | hermite_d3_q2 | fp16 | 0.0107 | 0.0107 | 10,978 | 6,835 | 0.377 | 0.0095 | 0.0095 | True | True |
| mechanical_assembly | local_hermite | hermite_d3_q2 | int16 | 0.0107 | 0.0107 | 10,978 | 6,879 | 0.373 | 0.0095 | 0.0095 | True | True |
| mechanical_assembly | sparse_volumetric | sparse_d4 | fp16 | 0.0386 | 0.0390 | 21,583 | 18,114 | 0.161 | 0.0298 | 0.0305 | False | False |
| mechanical_assembly | sparse_volumetric | sparse_d4 | int16 | 0.0386 | 0.0386 | 21,583 | 17,662 | 0.182 | 0.0298 | 0.0299 | False | False |
| mechanical_assembly | parametric_patches | patch24_q2 | fp16 | 0.0369 | 0.0369 | 2,898 | 1,869 | 0.355 | 0.0437 | 0.0437 | False | False |
| mechanical_assembly | parametric_patches | patch24_q2 | int16 | 0.0369 | 0.0369 | 2,898 | 1,994 | 0.312 | 0.0437 | 0.0437 | False | False |
| mechanical_assembly | hybrid | hybrid_spec1_h2q | fp16 | 0.0326 | 0.0326 | 3,767 | 2,501 | 0.336 | 0.0270 | 0.0270 | False | False |
| mechanical_assembly | hybrid | hybrid_spec1_h2q | int16 | 0.0326 | 0.0326 | 3,767 | 2,656 | 0.295 | 0.0270 | 0.0270 | False | False |
| aircraft_assembly | polynomial_implicit | poly6 | fp16 | 0.0454 | 0.0455 | 987 | 793 | 0.197 | 0.0392 | 0.0391 | False | False |
| aircraft_assembly | polynomial_implicit | poly6 | int16 | 0.0454 | 0.0454 | 987 | 820 | 0.169 | 0.0392 | 0.0392 | False | False |
| aircraft_assembly | rational_implicit | rat62 | fp16 | 0.0549 | 0.0549 | 1,092 | 872 | 0.201 | 0.0464 | 0.0466 | False | False |
| aircraft_assembly | rational_implicit | rat62 | int16 | 0.0549 | 0.0554 | 1,092 | 917 | 0.160 | 0.0464 | 0.0473 | False | False |
| aircraft_assembly | fourier_spectral | spectral3 | fp16 | 0.0273 | 0.0291 | 2,338 | 1,666 | 0.287 | 0.0284 | 0.0319 | False | False |
| aircraft_assembly | fourier_spectral | spectral3 | int16 | 0.0273 | 0.0271 | 2,338 | 1,731 | 0.260 | 0.0284 | 0.0286 | False | False |
| aircraft_assembly | compact_rbf | rbf64_11 | fp16 | 0.0384 | 0.0395 | 1,523 | 1,009 | 0.337 | 0.0380 | 0.0392 | False | False |
| aircraft_assembly | compact_rbf | rbf64_11 | int16 | 0.0384 | 0.0383 | 1,523 | 1,140 | 0.251 | 0.0380 | 0.0380 | False | False |
| aircraft_assembly | local_hermite | hermite_d3_q2 | fp16 | 0.0163 | 0.0163 | 15,951 | 9,716 | 0.391 | 0.0129 | 0.0129 | True | True |
| aircraft_assembly | local_hermite | hermite_d3_q2 | int16 | 0.0163 | 0.0163 | 15,951 | 9,752 | 0.389 | 0.0129 | 0.0129 | True | True |
| aircraft_assembly | sparse_volumetric | sparse_d4 | fp16 | 0.0424 | 0.0424 | 23,176 | 19,593 | 0.155 | 0.0364 | 0.0364 | False | False |
| aircraft_assembly | sparse_volumetric | sparse_d4 | int16 | 0.0424 | 0.0424 | 23,176 | 19,437 | 0.161 | 0.0364 | 0.0364 | False | False |
| aircraft_assembly | parametric_patches | patch24_q2 | fp16 | 0.0259 | 0.0263 | 3,028 | 1,939 | 0.360 | 0.0270 | 0.0270 | False | False |
| aircraft_assembly | parametric_patches | patch24_q2 | int16 | 0.0259 | 0.0259 | 3,028 | 2,054 | 0.322 | 0.0270 | 0.0270 | False | False |
| aircraft_assembly | hybrid | hybrid_rbf24_h2q | fp16 | 0.0336 | 0.0336 | 4,050 | 2,615 | 0.354 | 0.0350 | 0.0350 | False | False |
| aircraft_assembly | hybrid | hybrid_rbf24_h2q | int16 | 0.0336 | 0.0336 | 4,050 | 2,816 | 0.305 | 0.0350 | 0.0350 | False | False |
| vehicle | polynomial_implicit | poly6 | fp16 | 0.0206 | 0.0205 | 979 | 782 | 0.201 | 0.0243 | 0.0242 | True | True |
| vehicle | polynomial_implicit | poly6 | int16 | 0.0206 | 0.0206 | 979 | 823 | 0.159 | 0.0243 | 0.0243 | True | True |
| vehicle | rational_implicit | rat62 | fp16 | 0.0311 | 0.0310 | 1,076 | 867 | 0.194 | 0.0337 | 0.0326 | False | False |
| vehicle | rational_implicit | rat62 | int16 | 0.0311 | 0.0311 | 1,076 | 915 | 0.150 | 0.0337 | 0.0303 | False | False |
| vehicle | fourier_spectral | spectral2 | fp16 | 0.0155 | 0.0155 | 1,176 | 931 | 0.208 | 0.0208 | 0.0208 | True | True |
| vehicle | fourier_spectral | spectral2 | int16 | 0.0155 | 0.0155 | 1,176 | 945 | 0.196 | 0.0208 | 0.0208 | True | True |
| vehicle | compact_rbf | rbf64_11 | fp16 | 0.0189 | 0.0191 | 1,516 | 1,008 | 0.335 | 0.0268 | 0.0267 | False | False |
| vehicle | compact_rbf | rbf64_11 | int16 | 0.0189 | 0.0189 | 1,516 | 1,132 | 0.253 | 0.0268 | 0.0268 | False | False |
| vehicle | local_hermite | hermite_d3_q2 | fp16 | 0.0147 | 0.0147 | 13,808 | 8,637 | 0.374 | 0.0134 | 0.0134 | True | True |
| vehicle | local_hermite | hermite_d3_q2 | int16 | 0.0147 | 0.0147 | 13,808 | 8,841 | 0.360 | 0.0134 | 0.0134 | True | True |
| vehicle | sparse_volumetric | sparse_d4 | fp16 | 0.0390 | 0.0390 | 21,370 | 18,078 | 0.154 | 0.0270 | 0.0269 | False | False |
| vehicle | sparse_volumetric | sparse_d4 | int16 | 0.0390 | 0.0390 | 21,370 | 17,797 | 0.167 | 0.0270 | 0.0269 | False | False |
| vehicle | parametric_patches | patch24_q2 | fp16 | 0.0170 | 0.0170 | 3,121 | 1,942 | 0.378 | 0.0204 | 0.0204 | True | True |
| vehicle | parametric_patches | patch24_q2 | int16 | 0.0170 | 0.0170 | 3,121 | 2,067 | 0.338 | 0.0204 | 0.0204 | True | True |
| vehicle | hybrid | hybrid_spec1_h2q | fp16 | 0.0414 | 0.0413 | 3,769 | 2,488 | 0.340 | 0.0326 | 0.0326 | False | False |
| vehicle | hybrid | hybrid_spec1_h2q | int16 | 0.0414 | 0.0415 | 3,769 | 2,656 | 0.295 | 0.0326 | 0.0326 | False | False |

(144 additional rows are in the raw JSON.)

### Shared patch template dictionary

Available `True`, K `4`, degree `3`, dictionary zlib bytes `951`, encoded shapes `14`, dataset patch16 FP32 total `38,919 B` vs shared dictionary total `22,728 B`, saved `16,191 B` (41.6%).

| shape | base patch | FP32 zlib B | FP32 RMS | dict standalone B | dict shared B | dict amortized B | dict RMS | max control error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | patch16_c3 | 3,601 | 0.0180 | 2,320 | 1,580 | 1647.9 | 0.0180 | 0.00175 |
| torus | patch16_c3 | 3,058 | 0.0432 | 2,324 | 1,584 | 1651.9 | 0.0434 | 0.00162 |
| mechanical_assembly | patch16_c3 | 2,509 | 0.0485 | 2,344 | 1,610 | 1677.9 | 0.0478 | 0.00155 |
| aircraft_assembly | patch16_c3 | 2,842 | 0.0386 | 2,347 | 1,603 | 1670.9 | 0.0387 | 0.00159 |
| vehicle | patch16_c3 | 2,721 | 0.0460 | 2,331 | 1,594 | 1661.9 | 0.0452 | 0.00128 |
| repeated_architecture | patch16_c3 | 1,563 | 0.1521 | 1,818 | 1,065 | 1132.9 | 0.1521 | 0.00201 |
| terrain | patch16_c3 | 2,441 | 0.0859 | 2,331 | 1,596 | 1663.9 | 0.0947 | 0.00163 |
| sharp_box | patch16_c3 | 2,610 | 0.0680 | 2,334 | 1,592 | 1659.9 | 0.0692 | 0.00171 |
| repeated_structures | patch16_c3 | 3,285 | 0.0194 | 2,337 | 1,591 | 1658.9 | 0.0194 | 0.00118 |
| thin_concavity | patch16_c3 | 2,609 | 0.0557 | 2,340 | 1,601 | 1668.9 | 0.0552 | 0.00131 |
| hollow_shell | patch16_c3 | 2,302 | 0.0938 | 2,343 | 1,601 | 1668.9 | 0.0958 | 0.00201 |
| disconnected_parts | patch16_c3 | 3,632 | 0.0088 | 2,328 | 1,579 | 1646.9 | 0.0088 | 0.00108 |
| curved_ripple | patch16_c3 | 2,857 | 0.0606 | 2,333 | 1,592 | 1659.9 | 0.0605 | 0.00178 |
| rabbit | patch16_c3 | 2,889 | 0.0486 | 2,332 | 1,589 | 1656.9 | 0.0486 | 0.00174 |
| sphere | patch8_c3 | 2,151 | 0.0125 | 1,807 | 1,051 | 1118.9 | 0.0124 | 0.00153 |
| torus | patch8_c3 | 1,811 | 0.0753 | 1,805 | 1,050 | 1117.9 | 0.0747 | 0.00161 |
| mechanical_assembly | patch8_c3 | 1,585 | 0.0737 | 1,815 | 1,059 | 1126.9 | 0.0743 | 0.00155 |
| aircraft_assembly | patch8_c3 | 1,807 | 0.0611 | 1,820 | 1,067 | 1134.9 | 0.0611 | 0.00200 |
| vehicle | patch8_c3 | 1,823 | 0.0780 | 1,809 | 1,057 | 1124.9 | 0.0783 | 0.00175 |
| repeated_architecture | patch8_c3 | 1,561 | 0.1521 | 1,818 | 1,065 | 1132.9 | 0.1521 | 0.00201 |
| terrain | patch8_c3 | 1,938 | 0.0814 | 1,807 | 1,056 | 1123.9 | 0.0814 | 0.00160 |
| sharp_box | patch8_c3 | 1,771 | 0.0808 | 1,805 | 1,054 | 1121.9 | 0.0817 | 0.00146 |
| repeated_structures | patch8_c3 | 2,046 | 0.0337 | 1,812 | 1,059 | 1126.9 | 0.0339 | 0.00125 |
| thin_concavity | patch8_c3 | 2,012 | 0.0464 | 1,812 | 1,058 | 1125.9 | 0.0466 | 0.00150 |
| hollow_shell | patch8_c3 | 1,664 | 0.0775 | 1,817 | 1,065 | 1132.9 | 0.0770 | 0.00173 |
| disconnected_parts | patch8_c3 | 2,174 | 0.0117 | 1,814 | 1,056 | 1123.9 | 0.0118 | 0.00112 |
| curved_ripple | patch8_c3 | 1,861 | 0.0751 | 1,814 | 1,062 | 1129.9 | 0.0798 | 0.00178 |
| rabbit | patch8_c3 | 1,965 | 0.0465 | 1,797 | 1,047 | 1114.9 | 0.0466 | 0.00160 |

GPU measurements for selected joint finalists:

| shape | family | tag | eval ok | eval ns/pt | eval ms | CPU/GPU max diff | march/render ok | march ms | hit frac | VGPR | SGPR | spill | SPIR-V instr | composite ns/pt | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | structural_program | struct4_k4 | yes | 14.6 | 0.0030 | 6.369e-08 | yes | 0.0145 | 0.0399 | 16 | 128 | 0 | 286 | — |  |
| aircraft_assembly | adaptive_region_selection | adaptive_k6 | yes | 427.9 | — | — | no | — | — | — | — | — | — | 427.9 |  |
| rabbit | fourier_spectral | spectral3@fp16 | yes | 473.7 | 0.0985 | 2.563e-06 | yes | 1.4511 | 0.1351 | 16 | 128 | 0 | 391 | — |  |

## 15. Conversion methods and limitations

### Conversion taxonomy

| source | target | class | exact | notes |
| --- | --- | --- | --- | --- |
| analytic CSG / reference field | triangle mesh (marching tetrahedra) | approximate sampled zero-set | no | Vertex positions lie on linear grid-edge zero crossings; watertightness depends on consistent tetrahedral diagonals and sampled topology; curved/thin features and topology can be lost at coarse grids. |
| triangle mesh | SDF / implicit field (grid or fitted) | approximate, lossy, resolution dependent | no | Requires sampling/projection and reconstruction; signed distance is not exact for non-watertight meshes and fine details vanish at coarse grid resolution; computed closest-triangle distance is not a certified SDF. |
| reference SDF field | polynomial / rational / RBF / spectral implicit | approximate; zero set and field both change | no | Zero-set preservation must be validated independently from field value error; polynomial/rational/RBF/spectral zeros can add spurious components or lose topology; none is an exact distance field. |
| reference field / mesh surface | Bezier patch surface | approximate surface-only; not a global field | no | Requires automatic chart decomposition and parameterization; seams are not watertight or C1 unless explicitly constrained; no global signed-distance query is exposed. |
| reference field | local Hermite/Taylor or sparse octree field | approximate piecewise implicit/volume | no | Cell/trilinear interpolation is local; cell-face continuity and occupancy classification are empirical; sparse outside leaves store sign constants rather than distances. |
| reference field | structural CSG primitive program | approximate primitive synthesis | no | Fitted primitives preserve exact semantics of the fitted CSG program, not of the source geometry; boolean assembly may create creases/overlaps or miss thin parts. |
| hybrid representation | executable GPU kernel / USIR | executable research kernel; not exact .sdfc lowering | no | Hybrid and alternative-family prototypes are executable as research Vulkan compute kernels; conversion to the production .sdfc/FLDD format would require a new codec/format contract and is intentionally not performed here. |
| existing production SDF (.sdfc) | alternative representation | not implemented in production; isolated prototype only | no | Production .sdfc/FLDD assets and runtime are untouched; production integration would require validated adapter/format work and explicit review. |

### Implicit field ↔ triangle mesh round-trip audit

deterministic marching tetrahedra on a 20^3 grid over [-0.66,0.66]^3; field magnitude and closest-triangle distance evaluated on 100 held-out uniform points; no production conversion

| shape | grid n | verts | tris | watertight | boundary edges | nonmanifold edges | Euler χ | volume | vertex |ref field| RMS | vertex |ref field| max | mesh-dist vs |field| mean | mesh-dist vs |field| max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | 20 | 2486 | 4968 | True | 0 | 0 | 2 | 0.4030 | 0.00108 | 0.0039 | 0.00167 | 0.0037 |
| torus | 20 | 1712 | 3424 | True | 0 | 0 | 0 | 0.1224 | 0.00242 | 0.0110 | 0.00229 | 0.0081 |
| vehicle | 20 | 896 | 1788 | True | 0 | 0 | 2 | 0.0783 | 0.00448 | 0.0343 | 0.01141 | 0.0823 |
| aircraft_assembly | 20 | 636 | 1252 | True | 0 | 0 | 10 | 0.0282 | 0.00413 | 0.0276 | 0.03829 | 0.2119 |
| repeated_architecture | 20 | 5998 | 12024 | True | 0 | 0 | -14 | 0.2094 | 0.00649 | 0.0317 | 0.00797 | 0.0394 |
| thin_concavity | 20 | 1808 | 3620 | True | 0 | 0 | -2 | 0.0655 | 0.00659 | 0.0384 | 0.00369 | 0.0383 |
| hollow_shell | 20 | 3796 | 7584 | True | 0 | 0 | 4 | 0.2401 | 0.00401 | 0.0498 | 0.00208 | 0.0151 |
| rabbit | 20 | 2082 | 4152 | True | 0 | 0 | 6 | 0.1899 | 0.00498 | 0.0376 | 0.00699 | 0.0273 |

### Fitted-model zero-set mesh export

zero-set marching tetrahedra on a 16^3 grid for selected fitted models on sphere/vehicle/aircraft_assembly/rabbit; vertex deviation measured against the reference field; not intended as a certified surface reconstruction

| shape | family | config | triangles | watertight | nonfinite grid nodes | vertex |ref field| RMS | vertex |ref field| max | bbox min x |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | sdf_baseline | analytic_csg | 3120 | True | 0 | 0.00177 | 0.0056 | -0.4557 |
| sphere | polynomial_implicit | poly3 | 3120 | True | 0 | 0.00378 | 0.0105 | -0.4613 |
| sphere | compact_rbf | rbf32_10 | 3120 | True | 0 | 0.00396 | 0.0135 | -0.4618 |
| sphere | local_hermite | hermite_d1_c3 | 3312 | True | 0 | 0.01970 | 0.0350 | -0.4411 |
| sphere | sparse_volumetric | sparse_d4 | 3200 | True | 0 | 0.02517 | 0.0907 | -0.4296 |
| sphere | structural_program | struct4_k4 | 3120 | True | 0 | 0.00177 | 0.0056 | -0.4557 |
| sphere | hybrid | hybrid_spec1_h2q | 3120 | True | 0 | 0.00758 | 0.0261 | -0.4641 |
| vehicle | sdf_baseline | grid14_fp16 | 1100 | True | 0 | 0.01285 | 0.0416 | -0.3771 |
| vehicle | polynomial_implicit | poly6 | 5094 | False | 0 | 0.42996 | 0.7829 | -0.6600 |
| vehicle | compact_rbf | rbf64_11 | 1360 | True | 0 | 0.02062 | 0.0697 | -0.3899 |
| vehicle | local_hermite | hermite_d3_q2 | 1248 | True | 0 | 0.00893 | 0.0333 | -0.3958 |
| vehicle | sparse_volumetric | sparse_d4 | 1360 | True | 0 | 0.02918 | 0.1034 | -0.3686 |
| vehicle | structural_program | struct4_k4 | 1288 | True | 0 | 0.03222 | 0.0958 | -0.3822 |
| vehicle | hybrid | hybrid_spec1_h2q | 1224 | True | 0 | 0.01884 | 0.0510 | -0.3907 |
| aircraft_assembly | sdf_baseline | analytic_csg | 848 | True | 0 | 0.00886 | 0.0413 | -0.5092 |
| aircraft_assembly | polynomial_implicit | poly6 | 2994 | False | 0 | 0.32526 | 0.7338 | -0.6600 |
| aircraft_assembly | compact_rbf | rbf64_11 | 1930 | False | 0 | 0.15901 | 0.7506 | -0.6600 |
| aircraft_assembly | local_hermite | hermite_d3_q2 | 960 | True | 0 | 0.01128 | 0.0425 | -0.4981 |
| aircraft_assembly | sparse_volumetric | sparse_d4 | 828 | True | 0 | 0.02114 | 0.1302 | -0.4827 |
| aircraft_assembly | structural_program | struct2_k2 | 2068 | True | 0 | 0.04731 | 0.1587 | -0.5953 |
| aircraft_assembly | hybrid | hybrid_rbf24_h2q | 1112 | False | 0 | 0.02047 | 0.0572 | -0.5335 |
| rabbit | sdf_baseline | wavelet16_fp16 | 2132 | True | 0 | 0.01016 | 0.0389 | -0.4981 |
| rabbit | polynomial_implicit | poly6 | 3590 | False | 0 | 0.23267 | 0.7109 | -0.6600 |
| rabbit | compact_rbf | rbf64_11 | 2612 | False | 0 | 0.09161 | 0.6475 | -0.4993 |
| rabbit | local_hermite | hermite_d2_q2 | 2408 | True | 0 | 0.01764 | 0.0616 | -0.5313 |
| rabbit | sparse_volumetric | sparse_d4 | 2336 | True | 0 | 0.02580 | 0.0847 | -0.4831 |
| rabbit | structural_program | struct1_k1 | 2332 | True | 0 | 0.05516 | 0.1672 | -0.5005 |
| rabbit | hybrid | hybrid_poly4_h2q | 2328 | True | 0 | 0.01664 | 0.0565 | -0.5195 |

## 16. Ablations and configuration sweeps

### All configuration-sweep rows (mean over fitted shapes)

| family | tag | shapes | mean val RMS | mean test RMS | mean test max | mean normal° | mean zlib B | mean CPU µs/pt | mean fit s | val pass | test pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adaptive_region_selection | adaptive_k10 | 14 | 0.0189 | 0.0242 | 0.0830 | 24.7 | 2,281 | 358.93 | 0.14 | 10/14 | 8/14 |
| adaptive_region_selection | adaptive_k4 | 14 | 0.0296 | 0.0377 | 0.1298 | 33.9 | 1,243 | 180.51 | 0.06 | 5/14 | 4/14 |
| adaptive_region_selection | adaptive_k6 | 14 | 0.0244 | 0.0302 | 0.0931 | 29.7 | 1,540 | 203.81 | 0.09 | 9/14 | 5/14 |
| sdf_baseline | analytic_csg | 6 | 3.645e-13 | 1.339e-14 | 8.646e-14 | 0.0 | 997 | 6.19 | 6.582e-04 | 6/6 | 6/6 |
| sdf_baseline | grid10_fp16 | 14 | 0.0667 | 0.0606 | 0.1321 | 26.2 | 1,817 | 5.21 | 0.00 | 5/14 | 5/14 |
| sdf_baseline | grid14_fp16 | 14 | 0.0240 | 0.0238 | 0.0828 | 16.3 | 3,543 | 5.55 | 0.00 | 10/14 | 11/14 |
| sdf_baseline | grid16_fp16 | 14 | 0.0182 | 0.0184 | 0.0614 | 14.0 | 4,858 | 5.65 | 0.00 | 11/14 | 12/14 |
| sdf_baseline | grid18_fp16 | 14 | 0.0129 | 0.0135 | 0.0429 | 12.2 | 6,508 | 5.91 | 0.00 | 12/14 | 11/14 |
| sdf_baseline | grid24_fp16 | 14 | 0.0078 | 0.0080 | 0.0274 | 10.2 | 13,988 | 7.35 | 0.01 | 14/14 | 13/14 |
| sdf_baseline | grid32_fp16 | 14 | 0.0045 | 0.0049 | 0.0140 | 7.2 | 29,955 | 10.18 | 0.02 | 14/14 | 14/14 |
| local_hermite | hermite_d1_c3 | 14 | 0.0590 | 0.0660 | 0.2172 | 34.5 | 1,021 | 3.66 | 0.00 | 1/14 | 1/14 |
| local_hermite | hermite_d2_c3 | 14 | 0.0212 | 0.0238 | 0.0707 | 21.7 | 3,733 | 3.48 | 0.01 | 9/14 | 9/14 |
| local_hermite | hermite_d2_q2 | 14 | 0.0274 | 0.0303 | 0.0886 | 22.3 | 2,206 | 2.53 | 0.01 | 5/14 | 5/14 |
| local_hermite | hermite_d3_q2 | 14 | 0.0096 | 0.0101 | 0.0321 | 14.7 | 12,848 | 2.42 | 0.04 | 13/14 | 13/14 |
| hybrid | hybrid_poly4_h2q | 14 | 0.0241 | 0.0259 | 0.0694 | 25.6 | 3,795 | 4.10 | 0.01 | 8/14 | 4/14 |
| hybrid | hybrid_rbf24_h2q | 14 | 0.0249 | 0.0264 | 0.0772 | 24.6 | 4,042 | 3.40 | 0.02 | 6/14 | 5/14 |
| hybrid | hybrid_spec1_h2q | 14 | 0.0278 | 0.0290 | 0.0985 | 23.4 | 3,752 | 2.61 | 0.01 | 4/14 | 5/14 |
| parametric_patches | patch16_c3 | 14 | 0.0565 | 0.0562 | 0.1624 | 58.5 | 2,780 | 224.91 | 0.04 | 3/14 | 3/14 |
| parametric_patches | patch24_q2 | 14 | 0.0305 | 0.0311 | 0.0879 | 47.0 | 3,005 | 270.75 | 0.07 | 5/14 | 5/14 |
| parametric_patches | patch4_c3 | 14 | 0.0776 | 0.0729 | 0.1863 | 62.2 | 1,320 | 85.80 | 0.01 | 1/14 | 1/14 |
| parametric_patches | patch8_c3 | 14 | 0.0691 | 0.0647 | 0.1672 | 61.7 | 1,869 | 143.40 | 0.02 | 2/14 | 2/14 |
| polynomial_implicit | poly3 | 14 | 0.0706 | 0.0664 | 0.2064 | 37.5 | 560 | 1.93 | 3.029e-04 | 1/14 | 1/14 |
| polynomial_implicit | poly4 | 14 | 0.0433 | 0.0476 | 0.1653 | 27.1 | 665 | 2.67 | 3.803e-04 | 3/14 | 3/14 |
| polynomial_implicit | poly6 | 14 | 0.0277 | 0.0287 | 0.1044 | 23.3 | 981 | 5.38 | 7.794e-04 | 7/14 | 8/14 |
| rational_implicit | rat41 | 14 | 0.0495 | 0.0483 | 0.1490 | 32.6 | 733 | 3.76 | 0.00 | 4/14 | 4/14 |
| rational_implicit | rat42 | 14 | 0.0523 | 0.0507 | 0.1552 | 50.8 | 764 | 4.14 | 0.00 | 4/14 | 3/14 |
| rational_implicit | rat62 | 14 | 0.0337 | 0.0366 | 0.1386 | 36.5 | 1,084 | 6.82 | 0.01 | 7/14 | 7/14 |
| compact_rbf | rbf24_08 | 14 | 0.0664 | 0.0655 | 0.2083 | 40.6 | 909 | 2.38 | 0.00 | 0/14 | 0/14 |
| compact_rbf | rbf32_10 | 14 | 0.0432 | 0.0457 | 0.1807 | 29.2 | 1,036 | 2.83 | 0.00 | 3/14 | 4/14 |
| compact_rbf | rbf64_11 | 14 | 0.0258 | 0.0277 | 0.1001 | 24.3 | 1,517 | 4.49 | 0.00 | 5/14 | 8/14 |
| sdf_baseline | region_d2_b04 | 14 | 0.0273 | 0.0291 | 0.0831 | 22.3 | 12,864 | 27.43 | 0.03 | 5/14 | 4/14 |
| sdf_baseline | region_d3_b04 | 14 | 0.0143 | 0.0154 | 0.0508 | 15.0 | 33,075 | 42.39 | 0.08 | 13/14 | 10/14 |
| sparse_volumetric | sparse_d2 | 14 | 0.2049 | 0.2224 | 0.5280 | 76.1 | 1,360 | 30.75 | 0.00 | 0/14 | 0/14 |
| sparse_volumetric | sparse_d3 | 14 | 0.0822 | 0.0777 | 0.2066 | 69.7 | 5,328 | 118.49 | 0.01 | 0/14 | 0/14 |
| sparse_volumetric | sparse_d4 | 14 | 0.0291 | 0.0302 | 0.0999 | 64.2 | 25,614 | 585.89 | 0.03 | 3/14 | 1/14 |
| fourier_spectral | spectral1 | 14 | 0.0780 | 0.0815 | 0.3089 | 41.9 | 604 | 0.89 | 4.993e-04 | 1/14 | 1/14 |
| fourier_spectral | spectral2 | 14 | 0.0232 | 0.0237 | 0.0985 | 24.8 | 1,178 | 4.14 | 0.02 | 8/14 | 7/14 |
| fourier_spectral | spectral3 | 14 | 0.0128 | 0.0121 | 0.0526 | 26.3 | 2,344 | 10.65 | 0.02 | 9/14 | 11/14 |
| structural_program | struct1_k1 | 14 | 0.0447 | 0.0428 | 0.1156 | 31.7 | 75 | 1.22 | 0.15 | 4/14 | 3/14 |
| structural_program | struct2_k2 | 14 | 0.0468 | 0.0456 | 0.1104 | 33.6 | 85 | 1.36 | 0.27 | 4/14 | 4/14 |
| structural_program | struct4_k4 | 14 | 0.0435 | 0.0387 | 0.1022 | 32.3 | 117 | 2.04 | 0.49 | 5/14 | 5/14 |
| sdf_baseline | wavelet16_fp16 | 14 | 0.0189 | 0.0183 | 0.0576 | 14.6 | 4,994 | 5.76 | 0.00 | 11/14 | 12/14 |
| sdf_baseline | wavelet32_fp16 | 14 | 0.0047 | 0.0052 | 0.0161 | 7.6 | 25,254 | 8.30 | 0.02 | 14/14 | 14/14 |

### Hybrid vs base ablation

| hybrid | base config | base mean test RMS | hybrid mean test RMS | base mean B | hybrid mean B | base test pass | hybrid test pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid_rbf24_h2q | rbf24_08 | 0.0655 | 0.0264 | 909 | 4,042 | 0 | 5 |
| hybrid_poly4_h2q | poly4 | 0.0476 | 0.0259 | 665 | 3,795 | 3 | 4 |
| hybrid_spec1_h2q | spectral1 | 0.0815 | 0.0290 | 604 | 3,752 | 1 | 5 |

### Adaptive planner k ablation

| tag | k | mean val RMS | mean test RMS | mean zlib B | val pass | test pass | mean CPU µs/pt | selection counts | regions meeting target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adaptive_k4 | 4 | 0.0296 | 0.0377 | 1,243 | 5 | 4 | 180.51 | {'primitive': 26, 'bezier_patch': 4, 'local_implicit': 18, 'local_rbf': 8} | 29/56 |
| adaptive_k6 | 6 | 0.0244 | 0.0302 | 1,540 | 9 | 5 | 203.81 | {'primitive': 43, 'local_implicit': 15, 'local_rbf': 24, 'bezier_patch': 2} | 61/84 |
| adaptive_k10 | 10 | 0.0189 | 0.0242 | 2,281 | 10 | 8 | 358.93 | {'primitive': 65, 'bezier_patch': 4, 'local_implicit': 35, 'local_rbf': 36} | 111/140 |

### Patch, structural, sparse and local-Hermite configuration ablations

**Patch:**

| tag | mean val RMS | mean test RMS | mean test max | mean zlib B | mean CPU µs/pt | val pass | test pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| patch16_c3 | 0.0565 | 0.0562 | 0.1624 | 2,780 | 224.91 | 3/14 | 3/14 |
| patch24_q2 | 0.0305 | 0.0311 | 0.0879 | 3,005 | 270.75 | 5/14 | 5/14 |
| patch4_c3 | 0.0776 | 0.0729 | 0.1863 | 1,320 | 85.80 | 1/14 | 1/14 |
| patch8_c3 | 0.0691 | 0.0647 | 0.1672 | 1,869 | 143.40 | 2/14 | 2/14 |

**Structural:**

| tag | mean val RMS | mean test RMS | mean test max | mean zlib B | mean CPU µs/pt | val pass | test pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| struct1_k1 | 0.0447 | 0.0428 | 0.1156 | 75 | 1.22 | 4/14 | 3/14 |
| struct2_k2 | 0.0468 | 0.0456 | 0.1104 | 85 | 1.36 | 4/14 | 4/14 |
| struct4_k4 | 0.0435 | 0.0387 | 0.1022 | 117 | 2.04 | 5/14 | 5/14 |

**Sparse octree:**

| tag | mean val RMS | mean test RMS | mean test max | mean zlib B | mean CPU µs/pt | val pass | test pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sparse_d2 | 0.2049 | 0.2224 | 0.5280 | 1,360 | 30.75 | 0/14 | 0/14 |
| sparse_d3 | 0.0822 | 0.0777 | 0.2066 | 5,328 | 118.49 | 0/14 | 0/14 |
| sparse_d4 | 0.0291 | 0.0302 | 0.0999 | 25,614 | 585.89 | 3/14 | 1/14 |

**Local Hermite:**

| tag | mean val RMS | mean test RMS | mean test max | mean zlib B | mean CPU µs/pt | val pass | test pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hermite_d1_c3 | 0.0590 | 0.0660 | 0.2172 | 1,021 | 3.66 | 1/14 | 1/14 |
| hermite_d2_c3 | 0.0212 | 0.0238 | 0.0707 | 3,733 | 3.48 | 9/14 | 9/14 |
| hermite_d2_q2 | 0.0274 | 0.0303 | 0.0886 | 2,206 | 2.53 | 5/14 | 5/14 |
| hermite_d3_q2 | 0.0096 | 0.0101 | 0.0321 | 12,848 | 2.42 | 13/14 | 13/14 |

## 17. Research-intelligence integration (Prompt 11 framework)

- **Prompt 11 artifact read:** `{'artifact': 'assets/prototypes/autonomous_research_results.json', 'schema': 'asri-autonomous-research-results-v1', 'prompt': None, 'catalogue_summary': {'total_entries': 46, 'production_codecs': 25, 'research_prototypes': 21, 'production_source': 'assets/algorithms/comparison.json', 'production_registry_entries': 25, 'hardware_measured': 'AMD Radeon Graphics (RADV REMBRANDT)', 'production_measurement_protocol': 'same-experiment rabbit.obj 25-codec benchmark', 'shared_components': 19}, 'production_unchanged': True}`
- **Isolation:** all new representations are research prototypes under tools/report_prototypes/universal_geometry; Prompt 11 code/results/tests/web counts are not modified by this artifact except intentional addition of a new prototype section
- **Registry handoff:** each UGR family exposes family, capabilities (field_query/surface_query/gradient/bounds/topology/semantics), fit(split), evaluate, serialize() with complete raw/zlib bytes + sha256, and actual GPU kernel emitter; these are the fields needed by the Prompt 11 research-intelligence catalogue/ranking machinery
- **Ranking constraints:** optimize on validation split only; target-aware feasibility first (surface RMS <= 0.025 and max <= 0.09) then bytes; never compare zero-set surface deviation from surface-only models with field values or SDF distances; record unsupported metrics as null/N/A rather than fabricating; do not promote to production codecs without explicit validation/review
- **Candidate-discovery extension:** the 11 Prompt 12 families provide representation-class candidates for Prompt 11 report/ranking stages; Prompt 11 catalogue and frozen result JSON were left untouched so its 85 tests and published counts remain valid

| family | role | capabilities | caveat |
| --- | --- | --- | --- |
| sdf_baseline | distance-field production baseline | field, gradient, topology, exact analytic when available | existing production baseline; general distance-field semantics not guaranteed by the alternatives |
| polynomial_implicit | tiny zero-set global alternative |  | not a distance field; extrapolation unstable; high-degree error |
| rational_implicit | compact smooth global implicit |  | denominator poles/instability must be checked |
| fourier_spectral | compact smooth periodic basis |  | global basis struggles on sharp/high-frequency shapes |
| compact_rbf | compact-support smooth implicit with locality |  | linear solve/conditioning and support tuning |
| local_hermite | strong local differential LOD/adaptive representation |  | cell boundaries/continuity, storage proportional to cells |
| sparse_volumetric | occupancy/adaptive volume |  | trilinear zero set coarse, slow GPU traversal, large storage |
| parametric_patches | surface-only direct raster/ray-triangle path |  | no global field/topology, seams/watertightness and normals must be controlled |
| structural_program | extremely compact exact primitives/repetition |  | only for decomposable primitive-like shapes; fails organic detail |
| hybrid | composable base+local residual |  | container overhead; complexity |
| adaptive_region_selection | per-region mixed representation planner |  | seams between regions; composite GPU execution; hard validation target may not be met everywhere |

## 18. Evidence-based production recommendations

1. **Keep the existing USIR SDF baseline as the production default for general-purpose distance-field queries and distance-dependent effects.**
   - evidence: `{'sdf_validation_wins': 3, 'shapes': 14, 'sdf_mean_test_rms': 0.010567684594850716, 'sdf_mean_zlib_bytes': 2312.9285714285716, 'sdf_pareto_test_shapes': 7}`
2. **Adopt representation selection as a validation-gated portfolio rather than a single universal replacement; simple analytic/decomposable shapes gain bytes from structural programs/polynomials/adaptive primitives, while complex shapes remain best served by grids/adaptive fields.**
   - evidence: `{'non_sdf_validation_bytes_better': ['sphere', 'torus', 'aircraft_assembly', 'vehicle', 'terrain', 'repeated_structures', 'thin_concavity', 'hollow_shell', 'disconnected_parts', 'curved_ripple', 'rabbit'], 'non_sdf_better_test_rms': ['vehicle', 'terrain', 'sharp_box', 'repeated_structures', 'hollow_shell', 'disconnected_parts', 'rabbit'], 'best_non_sdf_mean_bytes_family': 'structural_program', 'best_non_sdf_mean_test_rms_family': 'fourier_spectral'}`
3. **Use local Hermite/Taylor cells and hybrid base+local residuals where explicit local LOD, gradients and compact field evaluation matter; account for cell-boundary continuity and storage growth with depth.**
   - evidence: `{'local_hermite_mean_rms': 0.018112941126446673, 'local_hermite_mean_bytes': 6737.285714285715, 'hybrid_mean_rms': 0.025437301309242728, 'hybrid_mean_bytes': 3807.6428571428573}`
4. **Treat parametric patches as a surface-only raster/ray-tracing representation, not as a field replacement; require seam/watertightness constraints before any production use.**
   - evidence: `{'mean_test_rms': 0.03251203693102255, 'test_pass_count': 5, 'mean_zlib_bytes': 2802.214285714286, 'mean_patch_count': 21.142857142857142, 'mean_seam_gap_rms': 0.07470085968785246, 'mean_seam_normal_deg': 73.72347602456378, 'critical_note': 'Patches are surface-only and not watertight or G1-continuous; large normal/seam errors on sharp/irregular shapes are real negative results.'}`
5. **Use structural geometric programs only when primitive decomposition is validated (exact on spheres/tori-like assemblies, weak on organic/repeated complex detail); never infer accuracy from tiny bytecode size.**
   - evidence: `{'mean_test_rms': 0.03781208712514226, 'test_pass_count': 4, 'mean_zlib_bytes': 87.07142857142857, 'mean_primitives': 1.5714285714285714}`
6. **Apply validation-constrained joint optimization (quantization + family choice + shared dictionaries) before committing a representation; fp16/int16 reduce bytes with measured error trade-offs, and shared patch dictionaries help patch-heavy corpora.**
   - evidence: `{'quantization': {'rows': 224, 'ok': 224, 'mean_bytes_reduction_fraction': 0.2374154605020126, 'mean_val_rms_increase': -7.641267607237627e-06, 'pass_retention_count': 118, 'base_pass_count': 118}, 'shared_dictionary': {'available': True, 'error': None, 'K': 4, 'degree': 3, 'dictionary_raw_bytes': 967, 'dictionary_zlib_bytes': 951, 'shapes_encoded': 14, 'variants': [{'shape': 'sphere', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 3601, 'fp32_rms': 0.018027168426600466, 'dict_standalone_zlib_bytes': 2320, 'dict_shared_zlib_bytes': 1580, 'dict_amortized_dataset_bytes': 1647.9285714285713, 'dict_rms': 0.01803191525010288, 'control_max_abs_error': 0.0017453816508389286}, {'shape': 'torus', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 3058, 'fp32_rms': 0.043187509190553516, 'dict_standalone_zlib_bytes': 2324, 'dict_shared_zlib_bytes': 1584, 'dict_amortized_dataset_bytes': 1651.9285714285713, 'dict_rms': 0.04335783518269926, 'control_max_abs_error': 0.001617783400304107}, {'shape': 'mechanical_assembly', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2509, 'fp32_rms': 0.04848628051661688, 'dict_standalone_zlib_bytes': 2344, 'dict_shared_zlib_bytes': 1610, 'dict_amortized_dataset_bytes': 1677.9285714285713, 'dict_rms': 0.047793430372421446, 'control_max_abs_error': 0.0015472435279383911}, {'shape': 'aircraft_assembly', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2842, 'fp32_rms': 0.038599585089903916, 'dict_standalone_zlib_bytes': 2347, 'dict_shared_zlib_bytes': 1603, 'dict_amortized_dataset_bytes': 1670.9285714285713, 'dict_rms': 0.03865295681995741, 'control_max_abs_error': 0.0015892441388070666}, {'shape': 'vehicle', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2721, 'fp32_rms': 0.04602082011949198, 'dict_standalone_zlib_bytes': 2331, 'dict_shared_zlib_bytes': 1594, 'dict_amortized_dataset_bytes': 1661.9285714285713, 'dict_rms': 0.045163726048217896, 'control_max_abs_error': 0.0012781977565835406}, {'shape': 'repeated_architecture', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 1563, 'fp32_rms': 0.15207546113764758, 'dict_standalone_zlib_bytes': 1818, 'dict_shared_zlib_bytes': 1065, 'dict_amortized_dataset_bytes': 1132.9285714285713, 'dict_rms': 0.1520607579200304, 'control_max_abs_error': 0.0020136479298183407}, {'shape': 'terrain', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2441, 'fp32_rms': 0.08587647161224816, 'dict_standalone_zlib_bytes': 2331, 'dict_shared_zlib_bytes': 1596, 'dict_amortized_dataset_bytes': 1663.9285714285713, 'dict_rms': 0.09471272969568081, 'control_max_abs_error': 0.001633306429687953}, {'shape': 'sharp_box', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2610, 'fp32_rms': 0.06797864182520764, 'dict_standalone_zlib_bytes': 2334, 'dict_shared_zlib_bytes': 1592, 'dict_amortized_dataset_bytes': 1659.9285714285713, 'dict_rms': 0.06916181167419354, 'control_max_abs_error': 0.0017092772446166693}, {'shape': 'repeated_structures', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 3285, 'fp32_rms': 0.019356396288398026, 'dict_standalone_zlib_bytes': 2337, 'dict_shared_zlib_bytes': 1591, 'dict_amortized_dataset_bytes': 1658.9285714285713, 'dict_rms': 0.019416746086093648, 'control_max_abs_error': 0.001182990334008427}, {'shape': 'thin_concavity', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2609, 'fp32_rms': 0.055689142458968686, 'dict_standalone_zlib_bytes': 2340, 'dict_shared_zlib_bytes': 1601, 'dict_amortized_dataset_bytes': 1668.9285714285713, 'dict_rms': 0.05517603219762373, 'control_max_abs_error': 0.0013141768585998581}, {'shape': 'hollow_shell', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2302, 'fp32_rms': 0.09382103741229132, 'dict_standalone_zlib_bytes': 2343, 'dict_shared_zlib_bytes': 1601, 'dict_amortized_dataset_bytes': 1668.9285714285713, 'dict_rms': 0.0957718418725733, 'control_max_abs_error': 0.002014679117776752}, {'shape': 'disconnected_parts', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 3632, 'fp32_rms': 0.008794613320185635, 'dict_standalone_zlib_bytes': 2328, 'dict_shared_zlib_bytes': 1579, 'dict_amortized_dataset_bytes': 1646.9285714285713, 'dict_rms': 0.008779327889146617, 'control_max_abs_error': 0.0010825326388410744}, {'shape': 'curved_ripple', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2857, 'fp32_rms': 0.060604533692042, 'dict_standalone_zlib_bytes': 2333, 'dict_shared_zlib_bytes': 1592, 'dict_amortized_dataset_bytes': 1659.9285714285713, 'dict_rms': 0.06052211246482851, 'control_max_abs_error': 0.0017829190095198233}, {'shape': 'rabbit', 'base_tag': 'patch16_c3', 'fp32_zlib_bytes': 2889, 'fp32_rms': 0.048570227882277585, 'dict_standalone_zlib_bytes': 2332, 'dict_shared_zlib_bytes': 1589, 'dict_amortized_dataset_bytes': 1656.9285714285713, 'dict_rms': 0.04862295611842295, 'control_max_abs_error': 0.0017350493990682114}, {'shape': 'sphere', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 2151, 'fp32_rms': 0.012489554692501107, 'dict_standalone_zlib_bytes': 1807, 'dict_shared_zlib_bytes': 1051, 'dict_amortized_dataset_bytes': 1118.9285714285713, 'dict_rms': 0.01244800258943944, 'control_max_abs_error': 0.0015253712306222966}, {'shape': 'torus', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1811, 'fp32_rms': 0.07527554987039187, 'dict_standalone_zlib_bytes': 1805, 'dict_shared_zlib_bytes': 1050, 'dict_amortized_dataset_bytes': 1117.9285714285713, 'dict_rms': 0.07468644192478935, 'control_max_abs_error': 0.0016106195356918596}, {'shape': 'mechanical_assembly', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1585, 'fp32_rms': 0.07367249854361588, 'dict_standalone_zlib_bytes': 1815, 'dict_shared_zlib_bytes': 1059, 'dict_amortized_dataset_bytes': 1126.9285714285713, 'dict_rms': 0.07432001592489026, 'control_max_abs_error': 0.0015541617533986196}, {'shape': 'aircraft_assembly', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1807, 'fp32_rms': 0.06110225409477574, 'dict_standalone_zlib_bytes': 1820, 'dict_shared_zlib_bytes': 1067, 'dict_amortized_dataset_bytes': 1134.9285714285713, 'dict_rms': 0.061119885977601734, 'control_max_abs_error': 0.002003203971231493}, {'shape': 'vehicle', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1823, 'fp32_rms': 0.07802363784094105, 'dict_standalone_zlib_bytes': 1809, 'dict_shared_zlib_bytes': 1057, 'dict_amortized_dataset_bytes': 1124.9285714285713, 'dict_rms': 0.07825840956613278, 'control_max_abs_error': 0.001754890415605087}, {'shape': 'repeated_architecture', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1561, 'fp32_rms': 0.15207546113764758, 'dict_standalone_zlib_bytes': 1818, 'dict_shared_zlib_bytes': 1065, 'dict_amortized_dataset_bytes': 1132.9285714285713, 'dict_rms': 0.1520607579200304, 'control_max_abs_error': 0.0020136479298183407}, {'shape': 'terrain', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1938, 'fp32_rms': 0.0813683408106627, 'dict_standalone_zlib_bytes': 1807, 'dict_shared_zlib_bytes': 1056, 'dict_amortized_dataset_bytes': 1123.9285714285713, 'dict_rms': 0.081381554698662, 'control_max_abs_error': 0.0016040925868048284}, {'shape': 'sharp_box', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1771, 'fp32_rms': 0.08078897354497436, 'dict_standalone_zlib_bytes': 1805, 'dict_shared_zlib_bytes': 1054, 'dict_amortized_dataset_bytes': 1121.9285714285713, 'dict_rms': 0.08167158127139275, 'control_max_abs_error': 0.0014594758855104306}, {'shape': 'repeated_structures', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 2046, 'fp32_rms': 0.033740620934520044, 'dict_standalone_zlib_bytes': 1812, 'dict_shared_zlib_bytes': 1059, 'dict_amortized_dataset_bytes': 1126.9285714285713, 'dict_rms': 0.03386581317103002, 'control_max_abs_error': 0.0012521560102998902}, {'shape': 'thin_concavity', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 2012, 'fp32_rms': 0.04636502937607103, 'dict_standalone_zlib_bytes': 1812, 'dict_shared_zlib_bytes': 1058, 'dict_amortized_dataset_bytes': 1125.9285714285713, 'dict_rms': 0.04656409176329705, 'control_max_abs_error': 0.0015009027760375937}, {'shape': 'hollow_shell', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1664, 'fp32_rms': 0.0774959516866253, 'dict_standalone_zlib_bytes': 1817, 'dict_shared_zlib_bytes': 1065, 'dict_amortized_dataset_bytes': 1132.9285714285713, 'dict_rms': 0.0770072641820847, 'control_max_abs_error': 0.0017344608337595546}, {'shape': 'disconnected_parts', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 2174, 'fp32_rms': 0.011735692699058501, 'dict_standalone_zlib_bytes': 1814, 'dict_shared_zlib_bytes': 1056, 'dict_amortized_dataset_bytes': 1123.9285714285713, 'dict_rms': 0.01181797203411407, 'control_max_abs_error': 0.00112497342697504}, {'shape': 'curved_ripple', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1861, 'fp32_rms': 0.0750535017328014, 'dict_standalone_zlib_bytes': 1814, 'dict_shared_zlib_bytes': 1062, 'dict_amortized_dataset_bytes': 1129.9285714285713, 'dict_rms': 0.07981986161763398, 'control_max_abs_error': 0.0017829827125788317}, {'shape': 'rabbit', 'base_tag': 'patch8_c3', 'fp32_zlib_bytes': 1965, 'fp32_rms': 0.04653821395121192, 'dict_standalone_zlib_bytes': 1797, 'dict_shared_zlib_bytes': 1047, 'dict_amortized_dataset_bytes': 1114.9285714285713, 'dict_rms': 0.046561411748637094, 'control_max_abs_error': 0.0015972947887355204}], 'dataset_patch16_fp32_total_bytes': 38919, 'dataset_patch16_shared_dictionary_total_bytes': 22728, 'dataset_total_bytes_saved': 16191, 'dataset_total_saving_fraction': 0.4160178832960765}, 'joint_total_bytes_saved_vs_fp32_best_base': 2019.0}`
7. **Do not force every family through SDF ray marching; expose capability flags (field/surface/gradient/topology) and separate direct surface shaders (patches) and composite region timing honestly.**
   - evidence: `{'mean_test_rms': 0.03251203693102255, 'test_pass_count': 5, 'mean_zlib_bytes': 2802.214285714286, 'mean_patch_count': 21.142857142857142, 'mean_seam_gap_rms': 0.07470085968785246, 'mean_seam_normal_deg': 73.72347602456378, 'critical_note': 'Patches are surface-only and not watertight or G1-continuous; large normal/seam errors on sharp/irregular shapes are real negative results.'}`
8. **Integrate the families into Prompt 11 research-intelligence ranking as capability-tagged candidates with validation-only selection, while keeping Prompt 11 frozen artifacts and production codecs untouched until explicit review.**
   - evidence: `{'adaptive_selection_mean_bytes_saved_vs_best_uniform': -884.6428571428571, 'adaptive_selection_mean_boundary_rms': 0.03206872065409412}`

## 19. Limitations and negative results

- The shared 14-shape dataset is synthetic/analytic plus a sampled organic bunny surface; results characterize this benchmark, not arbitrary Production assets.
- Field-capable alternatives represent arbitrary implicit zero sets; only the existing USIR/SDF baseline is a (approximate or analytic) signed distance field. Raw field RMSE and zero-set deviation measure different quantities and are never merged.
- Parametric patches and adaptive region models are surface-only: they expose no global field or topology query, and unsupported metrics are null/N/A rather than inferred.
- Patch decomposition fits local charts independently; seams are not enforced watertight or G1, and measured seam gaps/normal jumps are reported as real limitations.
- Adaptive region boundaries are not constrained during independent per-region fitting; boundary residual and seam behavior are measured separately from global surface RMS.
- Tileable/sparse occupancy uses conservative coarse classification and trilinear surface leaves; its zero set is only approximate and costs more storage/time than expected on several shapes.
- Structural primitive discovery is restricted to a primitive CSG grammar; organic/high-detail shapes are expected negative results and can fall back or miss targets.
- GPU measurements are actual Vulkan/SPIR-V kernel executions on AMD RADV REMBRANDT via the existing research runner; composite adaptive timings weight actual per-region kernels by held-out query share and are not a single mixed-representation dispatch.
- Field ray marching is restricted to the fitted domain box and uses empirical Lipschitz step factors, so silhouettes/hit fractions depend on the march protocol; tessellated patch rendering uses ray-triangle intersection and is not SDF ray marching.
- Serialization byte counts are complete research container sizes (UGR/UGRH headers + arrays compressed with zlib level 6); they are not integrated into the production .sdfc/FLDD codec.
- No production codecs, shaders, .sdfc assets or runtime were modified; production adoption requires format/API contracts and explicit review.
- All measurements are from one deterministic dataset/protocol/hardware run; timings are single-machine observations and selection uses validation metrics only.

## 20. Reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tools/report_prototypes/universal_geometry/run_universal_geometry.py \
  --out assets/prototypes/universal_geometry_results.json \
  --results-md tools/report_prototypes/universal_geometry/RESULTS.md \
  --figures-dir docs/report/figures/prototypes
```

- Run wall time: `105.8 s`; fit wall `38.1 s`; GPU suite `15.6 s`; LOD `9.5 s`; joint `13.5 s`.
- Failed fits recorded: `0`.
- Raw JSON: `assets/prototypes/universal_geometry_results.json`
- Figures: `docs/report/figures/prototypes/universal_geometry_*.png`
- Standalone report: `docs/report/universal_geometric_representation_discovery.tex` (PDF built by `scripts/build_individual_reports.sh`)

