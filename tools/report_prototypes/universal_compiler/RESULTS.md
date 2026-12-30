# Prompt 13 — Universal Geometry Compiler & Representation Interoperability

Generated: `2026-12-30T17:35:52.442535+00:00` · schema `ugc13-universal-geometry-compiler-results-v1` · wall time `75.0 s` · dataset hash `ea132138d3ad20e20fd5cba35f4308c49ec18d666d125d65d7d2a1d7ff0df6af`.

All numbers are generated from `assets/prototypes/universal_geometry_compiler_results.json` (measured output of this run). The deterministic 14-shape dataset, identical splits/targets, complete UGC1 serialization and actual Vulkan/SPIR-V execution are shared across experiments. Unsupported quantities are reported as `N/A` and never silently equated with SDF distances. The deliverable path `assets/prototypes/universal_compiler_results.json` already contains the preserved Prompt 09 USIR compiler artifact; Prompt 13 therefore writes `assets/prototypes/universal_geometry_compiler_results.json` (slug `universal_geometry_compiler`).

## Executive summary

- **Typed interoperability layer:** 14 representation families with explicit capability contracts, quantity/semantics/guarantee result types and failure on unsupported capabilities. A 14-node / 142-edge conversion graph supplies edge metadata, capability-gap planning and measured converters; direct capability matches return zero-step plans.
- **Unified graph vs isolated specialized families:** E1 SDF-only baseline compiles 14/14 shapes and passes the test target on 13/14 (mean test RMS `0.0062`, mean container `7,247 B`). E2 single-family specialized baselines without interoperability pass the test target on 7/14 selected winners. E3 unified mixed graph passes 5/14 with mean RMS `0.0294` and mean container `7,984 B`; E10 combined system matches E3 on automatic objects and adds precision-LOD selection on implicit families.
- **Hybrid objects and boundaries:** the canonical 4-family partition sphere and analytic-volume + Bezier-surface overlay both pass their boundary contracts (4/4 and 1/1), with test RMS `0.0028` and `2.225e-17`. Across the 14 automatic decompositions, 1.79/4 boundary links pass; 2/14 shapes pass all boundaries. Failures are reported, not hidden.
- **Automatic region selection:** validation-only fitting over 4 candidate families x 4 regions yields 16 candidates/shape and Pareto archive accounting; empirical candidate errors on this budget remain higher than the existing grid SDF baseline on most complex shapes. The universal prototype's value is interoperability/contracts/mixed representations, not dominating a uniform SDF grid on accuracy/storage.
- **Execution planner:** calibrated with actual Vulkan single-kernel timings (`analytic_ray` 1.00x, `field_march` 55.6x relative to analytic). E6 compares automatic vs fixed field-march on 5 objects; strategy assignments differ on 3 and auto is faster on some but not all (mean speedup `0.736`), honestly quantifying the cost-model limitations.
- **GPU unified vs specialized:** across four mixed objects, E7 unified dispatch averages `0.7725 ms` and is faster on 0/4; E8 grouped specialized kernels average `0.3243 ms` with `2.0` dispatches. Hit masks agree exactly (IoU 1.0) and sampled CPU rays agree with the GPU (hit mask IoU 1.0, max depth difference at most `0`).
- **Serialization:** deterministic UGC1 raw/zlib bytes `25,341/7,162 B` on the hybrid partition sphere; repeated serialization is byte-identical; metadata-only parse loads 68.0% of raw bytes for lazy loading; unknown optional region is skipped with a warning, unknown mandatory region/feature is rejected, corrupted CRC and unsupported major version are rejected, and newer minor version is forward-compatible with warnings.
- **Precision LOD:** 16 FP16 precision-LOD cases on polynomial/rational/spectral/RBF families changed storage in 16 cases, passed validation target in 5 cases, and saved `173.1 B` on average. Automatic region selection selected FP16 for 0/14 auto objects because their chosen analytic/local-Taylor representations do not support FP16 lowering.
- **LOD:** E9 measures 7 family ladders on 4 shapes; error improves on 62.5–100% of transitions depending on family, storage increases on 75–100%, topology changes are explicitly measured where field-capable, and GPU silhouette IoU is reported per adjacent pair. LOD is not assumed nested or topology-preserving.
- **Production isolation:** no production codec, shader, runtime, `.sdfc` asset or prior Prompt 09/11/12 artifact was modified. Production baseline hash `b9a7c03822460a015ef46c029a0b038c04fe8b4073187aa8b12979138c03c9c5` (162 files).

## 1. Protocol, dataset and artifact naming

- **Dataset:** `ugc-interoperability-dataset-v1`, `14` shapes, hash `ea132138d3ad20e20fd5cba35f4308c49ec18d666d125d65d7d2a1d7ff0df6af`, topology grid `14^3`, identical deterministic train/val/test/surface_fit splits. Splits: identical deterministic train/val/test/surface_fit splits; region selection and precision selection use validation only.
- **Targets:** surface RMS ≤ `0.025`, surface max ≤ `0.09`.
- **Surface error:** field-capable representations: |f(P)|/max(||grad f(P)||,0.05) at reference surface points; surface-only patches/meshes: projection/triangle residual
- **GPU:** existing universal_gpu_runner Vulkan/SPIR-V compute runner; unified mixed shader vs grouped specialized shaders; RADV_DEBUG=shaderstats with disk cache disabled; fixed 96x72 camera, 3 iterations (+1 warmup); device `AMD Radeon Graphics (RADV REMBRANDT)`, driver `Mesa 25.2.8-0ubuntu0.24.04.5 (LLVM 20.1.2)`.
- **Production isolation:** new code lives under tools/report_prototypes/universal_compiler/; no production codec, shader, runtime, .sdfc asset, Prompt 09 USIR compiler artifact, Prompt 11/12 prototype artifact or existing comparison protocol modified.
- **Artifact naming collision:** Deliverable path assets/prototypes/universal_compiler_results.json is already occupied by the preserved Prompt 09 USIR compiler artifact; Prompt 13 writes assets/prototypes/universal_geometry_compiler_results.json so previous results/tests remain intact.

### 1.1 Dataset coverage

| shape | category | tags | description | source |
| --- | --- | --- | --- | --- |
| sphere | analytical_smooth | smooth, analytical, primitive, convex | Analytic, sphere, radius, 0.46 | universal_frontends.REFERENCE_DEFS |
| torus | analytical_curved | smooth, analytical, curved, genus1 | Analytic, torus, major, 0.33, minor, 0.14 | universal_frontends.REFERENCE_DEFS |
| mechanical_assembly | mechanical_csg | mechanical, sharp, repeated, cavity, csg | Rounded, bracket, plate,, bosses,, hub, and, through-bore | universal_frontends.REFERENCE_DEFS |
| aircraft_assembly | aircraft_csg | aircraft, multiscale, thin, structural, csg | Swept-wing, twin-engine, aircraft, CSG, assembly | universal_frontends.REFERENCE_DEFS |
| repeated_architecture | architecture_csg | architecture, repeated, structural, thin, csg | Repeated, pavilion, slabs,, pillars,, rafters, and, openings | universal_frontends.REFERENCE_DEFS |
| terrain | terrain | terrain, multiscale, rough, large_distant | Procedural, tiled, terrain, heightfield, slabs, and, rocks | runtime_scheduler.scene_library, terrain,  |
| sharp_box | sharp_mechanical | sharp, mechanical, bore, csg | Sharp-edged, box, with, cylindrical, bore, and, rectangular, slot | universal_geometry, sharp-box, CSG |
| repeated_structures | repetition | repeated, symmetry, smooth, structural | Six, repeated, smoothed, spheres, along, a, line | universal_geometry, repeated, smooth, sphe |
| thin_concavity | thin_deep_concavity | thin, deep_concavity, high_curvature, csg | Thin, rounded, plate, with, bores,, slots, and, small, details | universal_frontends.REFERENCE_DEFS |
| hollow_shell | complex_topology | topology, cavity, complex_topology | Hollow, spherical, shell, with, inner, cavity | multiresolution.geometry_analysis.build_da |
| curved_ripple | high_curvature_frequency | high_curvature, high_frequency, curved, adversarial | Radially, rippled, high-frequency, sphere, field | universal_frontends.REFERENCE_DEFS, curved |
| rabbit | organic_scanned | organic, scanned, irregular, high_detail | Committed, Stanford, bunny, 128^3, trilinear, reference, field | multiresolution.geometry_analysis, rabbit, |
| parametric_wave | smooth_parametric_surface | smooth, parametric, curved, high_frequency_mild, surface | Smooth, radial, rippled, parametric, surface, field, (natural, Bezier/ | universal_compiler, custom, interoperable, |
| mixed_smooth_sharp | mixed_smooth_sharp | mixed, smooth, sharp, thin, repeated, csg, interoperability | Smooth-union, sphere/box, body, plus, thin, sharp, fin, (deliberate, b | universal_compiler, custom, interoperable, |

Category counts: `{'aircraft_csg': 1, 'analytical_curved': 1, 'analytical_smooth': 1, 'architecture_csg': 1, 'complex_topology': 1, 'high_curvature_frequency': 1, 'mechanical_csg': 1, 'mixed_smooth_sharp': 1, 'organic_scanned': 1, 'repetition': 1, 'sharp_mechanical': 1, 'smooth_parametric_surface': 1, 'terrain': 1, 'thin_deep_concavity': 1}`. All tags: `adversarial, aircraft, analytical, architecture, bore, cavity, complex_topology, convex, csg, curved, deep_concavity, genus1, high_curvature, high_detail, high_frequency, high_frequency_mild, interoperability, irregular, large_distant, mechanical, mixed, multiscale, organic, parametric, primitive, repeated, rough, scanned, sharp, smooth, structural, surface, symmetry, terrain, thin, topology`.

## 2. Typed capability contracts and representation families

| family | domain | distance semantics | supported capabilities | assumptions |
| --- | --- | --- | --- | --- |
| analytic_primitive | volume | exact_signed_distance | bounding_volume, curvature_eval, error_estimate, field_eval, gradient_eval, implicit_function_eval, inside_outside, lod_generation, normal_eval, ray_intersection, ray_interval, serialization, signed_distance_eval, surface_intersection | closed analytic sphere in normalized coordinates |
| local_taylor_field | volume | implicit_zero_set | bounding_volume, curvature_eval, error_estimate, field_eval, gradient_eval, implicit_function_eval, inside_outside, normal_eval, ray_intersection, ray_interval, serialization | bounded domain / normalized domain coordinates |
| polynomial_implicit | volume | implicit_zero_set | curvature_eval, error_estimate, field_eval, gradient_eval, implicit_function_eval, inside_outside, normal_eval, ray_intersection, ray_interval, serialization | bounded domain / normalized domain coordinates |
| rational_implicit | volume | implicit_zero_set | curvature_eval, error_estimate, field_eval, gradient_eval, implicit_function_eval, inside_outside, normal_eval, ray_intersection, ray_interval, serialization | bounded domain / normalized domain coordinates |
| fourier_spectral | volume | implicit_zero_set | curvature_eval, error_estimate, field_eval, gradient_eval, implicit_function_eval, inside_outside, normal_eval, ray_intersection, ray_interval, serialization | bounded domain / normalized domain coordinates |
| compact_rbf | volume | implicit_zero_set | curvature_eval, error_estimate, field_eval, gradient_eval, implicit_function_eval, inside_outside, normal_eval, ray_intersection, ray_interval, serialization | bounded domain / normalized domain coordinates |
| local_hermite | volume | implicit_zero_set | bounding_volume, curvature_eval, error_estimate, field_eval, gradient_eval, implicit_function_eval, inside_outside, lod_generation, normal_eval, ray_intersection, ray_interval, serialization | bounded domain / normalized domain coordinates |
| sparse_volumetric | volume | sparse_occupancy_field | bounding_volume, curvature_eval, error_estimate, field_eval, gradient_eval, implicit_function_eval, inside_outside, lod_generation, normal_eval, ray_intersection, ray_interval, serialization | bounded domain / normalized domain coordinates |
| usir_sdf | volume | approximate_signed_distance | bounding_volume, curvature_eval, error_estimate, field_eval, gradient_eval, implicit_function_eval, inside_outside, lod_generation, normal_eval, ray_intersection, ray_interval, serialization, signed_distance_eval | bounded domain / normalized domain coordinates |
| structural_program | volume | structural_csg_field | bounding_volume, curvature_eval, error_estimate, field_eval, gradient_eval, implicit_function_eval, inside_outside, lod_generation, normal_eval, ray_intersection, ray_interval, serialization, signed_distance_eval | bounded domain / normalized domain coordinates |
| hybrid_residual | volume | hybrid_residual_field | bounding_volume, curvature_eval, error_estimate, field_eval, gradient_eval, implicit_function_eval, inside_outside, normal_eval, ray_intersection, ray_interval, serialization | bounded domain / normalized domain coordinates |
| bezier_patch | surface | parametric_surface_only | bounding_volume, curvature_eval, error_estimate, local_refinement, lod_generation, normal_eval, ray_intersection, ray_interval, serialization, surface_intersection, surface_query | surface-only; no global field or inside/outside query; seams not guaranteed watertight or  |
| nurbs_patch | surface | parametric_surface_only | bounding_volume, curvature_eval, error_estimate, local_refinement, lod_generation, normal_eval, ray_intersection, ray_interval, serialization, surface_intersection, surface_query | single clamped knot span per patch (rational Bezier special case of NURBS); surface-only;  |
| triangle_mesh | surface | triangle_surface_only | bounding_volume, error_estimate, local_refinement, lod_generation, normal_eval, ray_intersection, ray_interval, serialization, surface_intersection, surface_query | surface-only triangle mesh; no signed field or guaranteed watertightness |

Capabilities include explicit quantity/guarantee/notes. Surface-only patches/meshes reject `field_eval`, `signed_distance_eval` and topology queries with `CapabilityError`; occupancy/grid SDF fields are not declared exact signed distances unless the representation says so.

## 3. E1 — Existing SDF-only baseline

Existing USIR SDF representation fitted per shape; compiled through the Prompt 13 compiler container/serialization path with semantic validation only; test metrics on identical splits; actual USIR GPU eval/march measured on representative shapes.

| shape | family | variant | exact SDF | test RMS | test max | normal° | field RMSE | sign mismatch | topo IoU | topo exact | raw B | zlib B | CPU µs/pt | compile s | strategy | flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | usir_sdf | usir_analytic_csg | True | 2.225e-17 | 5.551e-17 | 3.822e-07 | 0.0000 | 0.0000 | 1.000 | yes | 7,594 | 2,338 | 1.44 | 0.031 | field_march | — |
| torus | usir_sdf | usir_analytic_csg | True | 1.337e-17 | 5.551e-17 | 2.941e-06 | 0.0000 | 0.0000 | 1.000 | yes | 7,609 | 2,360 | 1.18 | 0.029 | field_march | — |
| mechanical_assembly | usir_sdf | usir_analytic_csg | True | 1.318e-15 | 9.735e-15 | 0.02 | 0.0000 | 0.0000 | 1.000 | yes | 15,897 | 2,805 | 8.98 | 0.028 | field_march | — |
| aircraft_assembly | usir_sdf | usir_analytic_csg | True | 2.044e-14 | 7.106e-14 | 4.945e-04 | 1.695e-14 | 0.0529 | 1.000 | yes | 37,388 | 3,813 | 25.38 | 0.047 | field_march | — |
| repeated_architecture | usir_sdf | usir_analytic_csg | True | 4.776e-16 | 3.160e-15 | 0.00 | 0.0000 | 0.0000 | 1.000 | yes | 33,290 | 3,148 | 15.60 | 0.054 | field_march | — |
| terrain | usir_sdf | usir_grid | False | 0.0221 | 0.1540 | 12.49 | 0.0072 | 0.1538 | 0.969 | yes | 54,775 | 9,200 | 6.39 | 0.037 | field_march | — |
| sharp_box | usir_sdf | usir_grid | False | 0.0066 | 0.0193 | 5.39 | 0.0066 | 0.1250 | 1.000 | yes | 54,723 | 4,552 | 6.57 | 0.037 | field_march | — |
| repeated_structures | usir_sdf | usir_grid | False | 0.0103 | 0.0171 | 15.82 | 0.0095 | 0.0577 | 0.939 | yes | 54,813 | 14,954 | 6.51 | 0.038 | field_march | — |
| thin_concavity | usir_sdf | usir_analytic_csg | True | 5.809e-14 | 4.347e-13 | 8.149e-05 | 0.0000 | 0.0000 | 1.000 | yes | 15,301 | 2,813 | 5.31 | 0.038 | field_march | — |
| hollow_shell | usir_sdf | usir_grid | False | 0.0027 | 0.0044 | 3.97 | 0.0053 | 0.1058 | 1.000 | yes | 54,742 | 4,835 | 5.25 | 0.030 | field_march | — |
| curved_ripple | usir_sdf | usir_grid | False | 0.0126 | 0.0464 | 16.13 | 0.0104 | 0.1154 | 0.984 | yes | 54,809 | 14,222 | 5.74 | 0.028 | field_march | — |
| rabbit | usir_sdf | usir_grid | False | 0.0078 | 0.0245 | 13.36 | 0.0059 | 0.0817 | 0.920 | yes | 54,783 | 16,969 | 5.21 | 0.029 | field_march | — |
| parametric_wave | usir_sdf | usir_grid | False | 0.0067 | 0.0179 | 7.70 | 0.0058 | 0.1154 | 0.983 | yes | 54,800 | 13,611 | 6.40 | 0.038 | field_march | — |
| mixed_smooth_sharp | usir_sdf | usir_grid | False | 0.0177 | 0.0562 | 19.60 | 0.0093 | 0.1635 | 0.867 | yes | 54,813 | 5,832 | 6.57 | 0.037 | field_march | — |

Summary: compiled `14/14`, test target pass `13/14`, mean test RMS `0.0062`, mean max `0.0243`, mean normal `6.75°`, mean container raw/zlib `39,667/7,247 B`, total zlib `101,452 B`, mean compile `0.036 s`, mean CPU `7.61 µs/pt`, mean topology exact fraction `1.0000`.

### 3.1 Actual USIR GPU baseline rows
| shape | ok | eval GPU ms | CPU/GPU max diff | march GPU ms | hit frac | VGPR | SGPR | SPIR-V bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | yes | 9.600e-04 | 7.204e-08 | 0.0038 | 0.0399 | 8 | 128 | 3,900 |
| aircraft_assembly | yes | 0.0060 | 1.464e-07 | 0.0144 | 0.0312 | 32 | 128 | 28,848 |
| rabbit | yes | 0.0018 | 1.234e-07 | 0.0173 | 0.0373 | 24 | 128 | 7,028 |
| mixed_smooth_sharp | yes | 0.0018 | 1.172e-07 | 0.0125 | 0.0145 | 24 | 128 | 7,028 |

## 4. E2 — Multiple specialized representations without interoperability

Eleven single-family representations fitted per shape; each compiled as an isolated one-region object (no mixed representation graph or cross-family interoperability); best single family selected by validation target then complete container zlib bytes; test metrics on identical splits.

| family | semantics | shapes | val feasible | test pass | mean test RMS | mean test max | mean normal° | mean container zlib B | mean payload zlib B | mean compile s | mean CPU µs/pt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| polynomial_implicit | global_multivariate_monomial | 14 | 2 | 2 | 0.0490 | 0.1696 | 27.97 | 2,220 | 665 | 0.0044 | 3.64 |
| rational_implicit | sanathanan_koerner_rational | 14 | 3 | 3 | 0.0499 | 0.1515 | 34.37 | 2,285 | 733 | 0.0045 | 4.66 |
| fourier_spectral | real_fourier_series | 14 | 8 | 6 | 0.0256 | 0.1071 | 25.70 | 2,786 | 1,178 | 0.0068 | 5.41 |
| compact_rbf | wendland_c2_affine | 14 | 3 | 3 | 0.0472 | 0.1808 | 30.57 | 2,636 | 1,034 | 0.0051 | 4.20 |
| local_hermite | uniform_octree_local_taylor | 14 | 5 | 4 | 0.0310 | 0.0894 | 23.29 | 3,803 | 2,151 | 0.0057 | 3.73 |
| sparse_volumetric | adaptive_octree_trilinear_surface_leaves | 14 | 0 | 0 | 0.2203 | 0.5243 | 75.79 | 2,919 | 1,343 | 0.0163 | 26.33 |
| local_taylor_field | local_taylor_cells | 14 | 1 | 1 | 0.0602 | 0.1558 | 28.56 | 2,430 | 807 | 0.0038 | 3.73 |
| structural_program | structural_csg_program | 14 | 4 | 4 | 0.0452 | 0.1075 | 33.26 | 1,824 | 88 | 0.0029 | 2.20 |
| hybrid_residual | base_plus_local_residual | 14 | 6 | 4 | 0.0315 | 0.1035 | 25.20 | 5,727 | 4,042 | 0.0050 | 4.31 |
| bezier_patch | auto_octree_bicubic_bezier | 14 | 4 | 3 | 0.0395 | 0.1023 | 52.63 | 3,643 | 1,923 | 0.0115 | 159.84 |
| nurbs_patch | multi_patch_rational_clamped_nurbs | 14 | 3 | 3 | 0.0422 | 0.1047 | 58.99 | 3,108 | 1,256 | 0.0334 | 576.29 |

Winners by validation-only rule: `{'compact_rbf': 1, 'fourier_spectral': 3, 'hybrid_residual': 4, 'local_hermite': 1, 'rational_implicit': 1, 'structural_program': 4}`; validation feasible `9/14`, test pass `7/14`.

| shape | selected family | rule | val feasible | val RMS | test RMS | test max | zlib B | compile s | CPU µs/pt | families fitted | feasible families |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | structural_program | validation_feasible_min_container_zlib_bytes | True | 8.345e-09 | 8.345e-09 | 8.345e-09 | 1,760 | 0.003 | 1.48 | 11 | polynomial_implicit, rational_implicit, fourier_spectral, compact_rbf, local_hermite, local_taylor_field, structural_program, hybrid_residual, bezier_patch, nurbs_patch |
| torus | structural_program | validation_feasible_min_container_zlib_bytes | True | 0.0012 | 0.0012 | 0.0022 | 1,802 | 0.004 | 1.99 | 11 | fourier_spectral, compact_rbf, local_hermite, structural_program, hybrid_residual |
| mechanical_assembly | hybrid_residual | no_validation_feasible_min_validation_rms | False | 0.0272 | 0.0306 | 0.0625 | 5,730 | 0.005 | 4.78 | 11 | — |
| aircraft_assembly | fourier_spectral | no_validation_feasible_min_validation_rms | False | 0.0287 | 0.0392 | 0.1584 | 2,795 | 0.008 | 4.38 | 11 | — |
| repeated_architecture | hybrid_residual | no_validation_feasible_min_validation_rms | False | 0.0295 | 0.0283 | 0.0771 | 5,722 | 0.006 | 5.09 | 11 | — |
| terrain | hybrid_residual | no_validation_feasible_min_validation_rms | False | 0.0301 | 0.0365 | 0.1142 | 5,730 | 0.005 | 4.14 | 11 | — |
| sharp_box | hybrid_residual | no_validation_feasible_min_validation_rms | False | 0.0270 | 0.0219 | 0.0573 | 5,729 | 0.005 | 5.18 | 11 | — |
| repeated_structures | structural_program | validation_feasible_min_container_zlib_bytes | True | 0.0218 | 0.0225 | 0.0722 | 1,916 | 0.003 | 3.66 | 11 | polynomial_implicit, rational_implicit, fourier_spectral, structural_program, bezier_patch, nurbs_patch |
| thin_concavity | structural_program | validation_feasible_min_container_zlib_bytes | True | 0.0142 | 0.0124 | 0.0287 | 1,823 | 0.003 | 2.55 | 11 | fourier_spectral, structural_program, hybrid_residual |
| hollow_shell | fourier_spectral | validation_feasible_min_container_zlib_bytes | True | 0.0184 | 0.0089 | 0.0214 | 2,792 | 0.005 | 5.00 | 11 | fourier_spectral |
| curved_ripple | rational_implicit | validation_feasible_min_container_zlib_bytes | True | 0.0248 | 0.0289 | 0.0815 | 2,284 | 0.004 | 3.65 | 11 | rational_implicit, fourier_spectral, local_hermite, hybrid_residual |
| rabbit | local_hermite | validation_feasible_min_container_zlib_bytes | True | 0.0247 | 0.0285 | 0.0930 | 4,975 | 0.007 | 5.61 | 11 | local_hermite, hybrid_residual |
| parametric_wave | fourier_spectral | validation_feasible_min_container_zlib_bytes | True | 0.0205 | 0.0183 | 0.0560 | 2,783 | 0.011 | 4.66 | 11 | fourier_spectral, local_hermite, hybrid_residual, bezier_patch |
| mixed_smooth_sharp | compact_rbf | validation_feasible_min_container_zlib_bytes | True | 0.0248 | 0.0329 | 0.1321 | 2,641 | 0.008 | 6.62 | 11 | fourier_spectral, compact_rbf, bezier_patch, nurbs_patch |

No single specialized family is combined with another here: there is no interoperability, boundary contract, mixed object or cross-family compiler; this is the multi-specialized non-interoperable baseline.

### 4.1 E2 best single-family actual GPU renders
| shape | family | ok | GPU ms | SPIR-V bytes | SPIR-V instructions |
| --- | --- | --- | --- | --- | --- |
| sphere | structural_program | yes | 0.0042 | 4,712 | 286.0000 |
| aircraft_assembly | fourier_spectral | yes | 0.7269 | 5,700 | 345.0000 |
| rabbit | local_hermite | yes | 0.0730 | 6,996 | 411.0000 |
| mixed_smooth_sharp | compact_rbf | yes | 0.2064 | 6,156 | 367.0000 |

Per-family rows (154 measured rows) are in the raw JSON under `experiments.specialized_without_interoperability.rows`.

## 5. E3 — Unified representation graph, multi-level IR and compiler

Same 14 validation-selected region decompositions compiled as explicit mixed-representation graphs through the five-layer IR, passes, execution planner, validation and deterministic UGC1 serialization; plus two canonical hybrid sphere objects (analytic+structural+local Taylor+hybrid residual partition, and analytic volume+Bezier patch surface overlay).

Compiler pipeline stages: `parse_and_validate`, `analyze_semantics`, `identify_geometric_structure`, `representation_dependencies`, `optimize_spatial_decomposition_passes`, `select_execution_algorithms`, `specialize_target_gpu`, `generate_executable_data_shaders`, `validate_numerical_geometric_behavior`, `serialize_final_asset`.

| shape | regions | candidates | pareto | selected families | test RMS | test max | normal° | boundaries | pos gap | normal jump° | raw B | zlib B | compile s | flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | 4 | 16 | 9 | analytic_primitive:4 | 1.057e-16 | 2.776e-16 | 3.670e-07 | 4/4 | 8.769e-04 | 0.7 | 26,265 | 3,591 | 0.089 | — |
| torus | 4 | 16 | 14 | local_taylor_field:4 | 0.0129 | 0.0320 | 10.44 | 0/4 | 0.0075 | 25.1 | 33,062 | 4,959 | 0.152 | boundary_validation_warning |
| mechanical_assembly | 4 | 16 | 14 | local_taylor_field:4 | 0.0340 | 0.1717 | 21.11 | 1/4 | 0.0090 | 37.8 | 41,091 | 9,834 | 0.157 | boundary_validation_warning |
| aircraft_assembly | 4 | 16 | 16 | compact_rbf:1, local_taylor_field:3 | 0.0515 | 0.2738 | 33.52 | 1/4 | 0.0057 | 117.8 | 38,391 | 10,812 | 0.122 | boundary_validation_warning |
| repeated_architecture | 4 | 16 | 12 | local_taylor_field:4 | 0.0519 | 0.2606 | 40.73 | 1/4 | 0.0481 | 83.4 | 35,040 | 6,924 | 0.103 | boundary_validation_warning |
| terrain | 4 | 16 | 12 | local_taylor_field:4 | 0.0451 | 0.2038 | 17.02 | 0/4 | 0.0285 | 63.0 | 41,034 | 13,178 | 0.099 | boundary_validation_warning |
| sharp_box | 4 | 16 | 11 | local_taylor_field:4 | 0.0413 | 0.1286 | 20.07 | 3/4 | 0.0081 | 26.9 | 35,024 | 7,067 | 0.094 | boundary_validation_warning |
| repeated_structures | 4 | 16 | 10 | analytic_primitive:3, local_taylor_field:1 | 0.0267 | 0.0591 | 44.18 | 2/4 | 0.0084 | 54.0 | 30,153 | 6,789 | 0.075 | boundary_validation_warning |
| thin_concavity | 4 | 16 | 15 | local_taylor_field:4 | 0.0205 | 0.0543 | 25.63 | 2/4 | 0.0100 | 66.6 | 33,086 | 5,634 | 0.081 | boundary_validation_warning |
| hollow_shell | 4 | 16 | 13 | local_taylor_field:4 | 0.0111 | 0.0246 | 7.21 | 4/4 | 0.0156 | 9.5 | 41,003 | 8,098 | 0.093 | — |
| curved_ripple | 4 | 16 | 11 | local_taylor_field:3, analytic_primitive:1 | 0.0267 | 0.0626 | 24.08 | 1/4 | 0.0073 | 35.8 | 35,502 | 9,772 | 0.077 | boundary_validation_warning |
| rabbit | 4 | 16 | 14 | local_taylor_field:4 | 0.0321 | 0.1361 | 19.42 | 3/4 | 0.0072 | 27.8 | 37,104 | 10,220 | 0.087 | boundary_validation_warning |
| parametric_wave | 4 | 16 | 11 | local_taylor_field:3, analytic_primitive:1 | 0.0190 | 0.0559 | 15.05 | 3/4 | 0.0029 | 21.0 | 35,505 | 8,609 | 0.051 | boundary_validation_warning |
| mixed_smooth_sharp | 4 | 16 | 7 | analytic_primitive:3, local_taylor_field:1 | 0.0393 | 0.1495 | 34.96 | 0/4 | 0.0087 | 123.7 | 30,087 | 6,286 | 0.038 | boundary_validation_warning |

Summary: compiled `14/14`, test target pass `5/14`, mean test RMS `0.0294`, mean max `0.1152`, mean normal `22.39°`, mean container raw/zlib `35,168/7,984 B`, total zlib `111,773 B`, mean compile `0.094 s`, boundary links `25/56`, hybrid objects with all boundaries passed `2/2`. Boundary-warning shapes: `torus, mechanical_assembly, aircraft_assembly, repeated_architecture, terrain, sharp_box, repeated_structures, thin_concavity, curved_ripple, rabbit, parametric_wave, mixed_smooth_sharp`.

### 5.1 Canonical hybrid objects
| object | reference | families | build s | test RMS | test max | normal° | boundaries | pos gap | normal jump° | raw B | zlib B | compile s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| partition | sphere | analytic_primitive, structural_program, local_taylor_field, hybrid_residual | 0.016 | 0.0028 | 0.0136 | 2.53 | 4/4 | 0.0036 | 11.4 | 29,913 | 8,235 | 0.049 |
| surface | sphere | analytic_primitive, bezier_patch | 0.047 | 2.225e-17 | 5.551e-17 | 3.822e-07 | 1/1 | 0.0396 | 15.5 | 16,914 | 6,693 | 0.033 |

**hybrid_partition_sphere**: capabilities `complete`, `partial_volume_only`, `True`, `False`. Boundary validation: {"all_links_passed": true, "coverage": {"coverage_complete": true, "gap_volume_fraction": 0.0, "grid_n": 15, "overlap_fraction": 0.0, "overlap_volume_fraction": 0.0, "partition_disjoint": true, "sample_count": 3375, "unassigned_fraction": 0.
**hybrid_surface_sphere**: capabilities `partial_volume_only`, `partial_volume_only`, `True`, `True`. Boundary validation: {"all_links_passed": true, "coverage": {"coverage_complete": true, "gap_volume_fraction": 0.0, "grid_n": 15, "overlap_fraction": 0.0, "overlap_volume_fraction": 0.0, "partition_disjoint": true, "sample_count": 3375, "unassigned_fraction": 0.

## 6. E4 — Hybrid spatial decomposition, Pareto archive, boundaries and reconciliation

Auto spatial decomposition on all 14 shapes with validation-only candidate fitting/selection (analytic sphere fit, local Taylor cells, local compact RBF) and measured boundary continuity; grid granularity 1x1x1/2x1x2/2x2x2 tested on four representative shapes; hard vs overlapping ownership vs smoothstep transition blending compared on the hybrid partition sphere with measured seam, coverage, intersection consistency and reference deviation.

| shape | selected families | candidates | pareto | fit s | candidate fit s | boundary s | test RMS | test max | normal° | boundaries | pos gap | normal jump° | field jump | raw B | zlib B | metadata overhead B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | analytic_primitive:4 | 16 | 9 | 0.032 | 0.025 | 0.0079 | 1.057e-16 | 2.776e-16 | 3.670e-07 | 4/4 | 8.769e-04 | 0.7 | 2.517e-16 | 22,287 | 2,688 | 21,198 |
| torus | local_taylor_field:4 | 16 | 14 | 0.036 | 0.028 | 0.0137 | 0.0129 | 0.0320 | 10.44 | 0/4 | 0.0075 | 25.1 | 1.087e-15 | 28,623 | 3,977 | 21,923 |
| mechanical_assembly | local_taylor_field:4 | 16 | 14 | 0.212 | 0.185 | 0.0160 | 0.0340 | 0.1717 | 21.11 | 1/4 | 0.0090 | 37.8 | 0.0103 | 36,641 | 8,777 | 22,003 |
| aircraft_assembly | compact_rbf:1, local_taylor_field:3 | 16 | 16 | 0.694 | 0.623 | 0.0183 | 0.0515 | 0.2738 | 33.52 | 1/4 | 0.0057 | 117.8 | 0.0540 | 33,957 | 9,723 | 21,759 |
| repeated_architecture | local_taylor_field:4 | 16 | 12 | 0.652 | 0.586 | 0.0144 | 0.0519 | 0.2606 | 40.73 | 1/4 | 0.0481 | 83.4 | 0.0271 | 30,584 | 5,932 | 21,905 |
| terrain | local_taylor_field:4 | 16 | 12 | 1.233 | 1.112 | 0.0144 | 0.0451 | 0.2038 | 17.02 | 0/4 | 0.0285 | 63.0 | 0.0068 | 36,600 | 12,104 | 21,964 |
| sharp_box | local_taylor_field:4 | 16 | 11 | 0.106 | 0.090 | 0.0120 | 0.0413 | 0.1286 | 20.07 | 3/4 | 0.0081 | 26.9 | 0.0114 | 30,574 | 6,067 | 21,892 |
| repeated_structures | analytic_primitive:3, local_taylor_field:1 | 16 | 10 | 0.193 | 0.158 | 0.0072 | 0.0267 | 0.0591 | 44.18 | 2/4 | 0.0084 | 54.0 | 0.0464 | 25,975 | 5,728 | 21,512 |
| thin_concavity | local_taylor_field:4 | 16 | 15 | 0.351 | 0.308 | 0.0119 | 0.0205 | 0.0543 | 25.63 | 2/4 | 0.0100 | 66.6 | 0.0014 | 28,654 | 4,666 | 21,959 |
| hollow_shell | local_taylor_field:4 | 16 | 13 | 0.047 | 0.037 | 0.0176 | 0.0111 | 0.0246 | 7.21 | 4/4 | 0.0156 | 9.5 | 4.323e-16 | 36,622 | 7,130 | 21,984 |
| curved_ripple | local_taylor_field:3, analytic_primitive:1 | 16 | 11 | 0.050 | 0.040 | 0.0150 | 0.0267 | 0.0626 | 24.08 | 1/4 | 0.0073 | 35.8 | 0.0379 | 31,138 | 8,675 | 21,871 |
| rabbit | local_taylor_field:4 | 16 | 14 | 0.169 | 0.142 | 0.0161 | 0.0321 | 0.1361 | 19.42 | 3/4 | 0.0072 | 27.8 | 0.0224 | 32,638 | 9,168 | 21,970 |
| parametric_wave | local_taylor_field:3, analytic_primitive:1 | 16 | 11 | 0.077 | 0.059 | 0.0138 | 0.0190 | 0.0559 | 15.05 | 3/4 | 0.0029 | 21.0 | 0.0316 | 31,134 | 7,569 | 21,871 |
| mixed_smooth_sharp | analytic_primitive:3, local_taylor_field:1 | 16 | 7 | 0.127 | 0.107 | 0.0074 | 0.0393 | 0.1495 | 34.96 | 0/4 | 0.0087 | 123.7 | 0.0337 | 25,912 | 5,244 | 21,447 |

Summary: mean boundary links `1.79/4`, 2/14 shapes with all boundaries passing, mean boundary validation `0.0133 s`, mean fit wall `0.284 s`, mean test RMS `0.0294`, mean zlib `6,961 B`.

### 6.1 Grid granularity ablation
| shape | grid | regions | selected | candidates | pareto | test RMS | test max | boundaries | pos gap | build s | zlib B | flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | 1x1x1 | 1 | analytic_primitive:1 | 4 | 1 | 1.364e-16 | 2.776e-16 | 0/0 | — | 0.009 | 2,013 | — |
| sphere | 2x1x2 | 4 | analytic_primitive:4 | 16 | 9 | 1.057e-16 | 2.776e-16 | 4/4 | 8.769e-04 | 0.032 | 2,811 | — |
| sphere | 2x2x2 | 8 | analytic_primitive:8 | 32 | 12 | 9.205e-17 | 2.776e-16 | 12/12 | 2.735e-04 | 0.065 | 3,575 | — |
| aircraft_assembly | 1x1x1 | 1 | local_taylor_field:1 | 4 | 2 | 0.0738 | 0.1620 | 0/0 | — | 0.171 | 2,906 | — |
| aircraft_assembly | 2x1x2 | 4 | compact_rbf:1, local_taylor_field:3 | 16 | 16 | 0.0515 | 0.2738 | 1/4 | 0.0057 | 0.689 | 9,878 | boundary_contract_violation |
| aircraft_assembly | 2x2x2 | 8 | local_taylor_field:7, analytic_primitive:1 | 32 | 29 | 0.0200 | 0.0498 | 1/12 | 0.0056 | 1.385 | 15,645 | boundary_contract_violation |
| rabbit | 1x1x1 | 1 | local_taylor_field:1 | 4 | 3 | 0.0394 | 0.1380 | 0/0 | — | 0.032 | 4,589 | — |
| rabbit | 2x1x2 | 4 | local_taylor_field:4 | 16 | 14 | 0.0321 | 0.1361 | 3/4 | 0.0072 | 0.110 | 9,273 | boundary_contract_violation |
| rabbit | 2x2x2 | 8 | local_taylor_field:5, compact_rbf:1, analytic_primitive:2 | 32 | 22 | 0.0293 | 0.1355 | 4/12 | 0.0091 | 0.303 | 10,214 | boundary_contract_violation |
| mixed_smooth_sharp | 1x1x1 | 1 | local_taylor_field:1 | 4 | 3 | 0.0416 | 0.1381 | 0/0 | — | 0.028 | 3,976 | — |
| mixed_smooth_sharp | 2x1x2 | 4 | analytic_primitive:3, local_taylor_field:1 | 16 | 7 | 0.0393 | 0.1495 | 0/4 | 0.0087 | 0.114 | 5,410 | boundary_contract_violation |
| mixed_smooth_sharp | 2x2x2 | 8 | analytic_primitive:5, local_taylor_field:3 | 32 | 18 | 0.0213 | 0.0745 | 2/12 | 0.0091 | 0.350 | 8,722 | boundary_contract_violation |

### 6.2 Reconciliation strategies on hybrid partition sphere
| strategy | raw seam RMS | effective seam RMS | gap frac | overlap frac | multi hits | sequential multi | near-duplicate hits | depth conflict frac | boundary pass | boundary total | ref field RMS | ref field max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hard | 0.0078 | 0.0078 | 0.0000 | 0.0000 | 8 | 8 | 0 | 0.0000 | 4 | 4 | 0.0043 | 0.0239 |
| overlap | 0.0092 | 0.0092 | 0.0000 | 0.0963 | 8 | 8 | 0 | 0.0000 | 2 | 4 | 0.0043 | 0.0239 |
| blend | 0.0078 | 0.0018 | 0.0000 | 0.0000 | 8 | 8 | 0 | 0.0000 | 4 | 4 | 0.0043 | 0.0239 |

Hard ownership preserves disjoint coverage but leaves the raw field jump. Overlapping ownership fills gaps but produces 9.6% overlap volume and loses boundary-contract compatibility. Smoothstep blending lowers the effective seam jump from 0.00775 to 0.00180 while changing the field relative to the reference; it is an explicit geometry-changing option, not a universal fix.

## 7. E5 — Conversion graph, capability planning and cross-representation optimization

Directed conversion graph with declared assumptions/exactness/error/complexity/memory/topology-risk/validation; real conversions executed on analytic sphere -> 11 target families plus surface-patch -> implicit and capability planning; compiler cross-representation pass tested against unified graph baseline on the same 14 decomposed shapes.

Graph: `14` nodes, `142` directed edges (`3` declared exact). Node families: `analytic_primitive, bezier_patch, compact_rbf, fourier_spectral, hybrid_residual, local_hermite, local_taylor_field, nurbs_patch, polynomial_implicit, rational_implicit, sparse_volumetric, structural_program, triangle_mesh, usir_sdf`.

### 7.1 Analytic sphere conversion case studies
| source | target | ok | steps | conversions | plan err | field RMS | surface RMS | surface max | sign mism. | target zlib B | wall s | exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| analytic_primitive | structural_program | yes | analytic_primitive -> structural_program | 1 | 0.0000 | 8.345e-09 | 0.00372 | 0.00634 | 0.0000 | 38 | 0.010 | yes |
| analytic_primitive | local_taylor_field | yes | analytic_primitive -> local_taylor_field | 1 | 0.0200 | 0.003698 | 0.00664 | 0.01340 | 0.0000 | 542 | 0.022 | no |
| analytic_primitive | polynomial_implicit | yes | analytic_primitive -> polynomial_implicit | 1 | 0.0400 | 0.021554 | 0.00805 | 0.01457 | 0.0000 | 664 | 0.021 | no |
| analytic_primitive | compact_rbf | yes | analytic_primitive -> compact_rbf | 1 | 0.0300 | 0.021196 | 0.00766 | 0.01943 | 0.0000 | 1,035 | 0.022 | no |
| analytic_primitive | local_hermite | yes | analytic_primitive -> local_hermite | 1 | 0.0200 | 0.018951 | 0.02370 | 0.04109 | 0.0125 | 744 | 0.020 | no |
| analytic_primitive | sparse_volumetric | yes | analytic_primitive -> sparse_volumetric | 1 | 0.0500 | 0.114651 | 0.11036 | 0.29812 | 0.0750 | 1,180 | 0.034 | no |
| analytic_primitive | bezier_patch | yes | analytic_primitive -> bezier_patch | 1 | 0.0500 | — | 0.00916 | 0.03374 | — | 1,538 | 0.047 | no |
| analytic_primitive | nurbs_patch | yes | analytic_primitive -> bezier_patch -> nurbs_patch | 2 | 0.0500 | — | 0.03151 | 0.10014 | — | 961 | 0.064 | yes |
| analytic_primitive | triangle_mesh | yes | analytic_primitive -> triangle_mesh | 1 | 0.0250 | — | 0.00416 | 0.01002 | — | 7,762 | 0.043 | no |
| analytic_primitive | hybrid_residual | yes | analytic_primitive -> hybrid_residual | 1 | 0.0250 | 0.008023 | 0.02096 | 0.14190 | 0.0000 | 4,042 | 0.030 | no |
| analytic_primitive | usir_sdf | yes | analytic_primitive -> usir_sdf | 1 | 0.0000 | 0.000000 | 0.00372 | 0.00634 | 0.0000 | 487 | 0.006 | yes |

Mean conversion wall `0.0291 s`; 11/11 cases completed. 2 capability queries matched directly with zero steps and 2 required conversion paths.

### 7.2 Capability-gap planning
| source | required capability | max error | feasible | mode | steps | conversions | estimated error | validation required |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| analytic_primitive | signed_distance_eval | 0.050 | True | direct_capability_match | analytic_primitive | 0 | 0.0000 | — |
| bezier_patch | field_eval | 0.100 | True | conversion_required | bezier_patch -> compact_rbf | 1 | 0.0600 | sign_topology_audit, surface_projection_residual |
| bezier_patch | ray_intersection | 0.050 | True | direct_capability_match | bezier_patch | 0 | 0.0000 | — |
| analytic_primitive | surface_query | 0.150 | True | conversion_required | analytic_primitive -> triangle_mesh | 1 | 0.0250 | mesh_topology, sampled_zero_set, watertightness |

Surface Bezier patch -> implicit compact RBF conversion: ok=True, steps `['bezier_patch', 'compact_rbf']`, surface error `{"field_error_max": null, "field_error_rms": null, "sign_mismatch_fraction": null, "surface_error_max": 0.05283633199278007, "surface_error_rms": 0.026145066022496485}`, target zlib `1,021 B`.

### 7.3 Compiler cross-representation optimization vs unified graph baseline
| shape | baseline ok | cross ok | baseline zlib B | cross zlib B | saved B | baseline RMS | cross RMS | baseline families | cross families | baseline compile s | cross compile s | diagnostics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | True | True | 3,312 | 3,312 | 0 | 1.057e-16 | 1.057e-16 | analytic_primitive, analytic_primitive, analytic_primitive, analytic_primitive | analytic_primitive, analytic_primitive, analytic_primitive, analytic_primitive | 0.014 | 0.015 | cross_representation_converted_regions=0 |
| torus | True | True | 4,646 | 4,646 | 0 | 0.0129 | 0.0129 | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | 0.026 | 0.124 | cross_representation_converted_regions=0 |
| mechanical_assembly | True | True | 9,475 | 7,148 | 2,327 | 0.0340 | 0.0715 | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | polynomial_implicit, local_taylor_field, polynomial_implicit, local_taylor_field | 0.027 | 0.129 | cross_representation_converted_regions=2 |
| aircraft_assembly | True | True | 10,462 | 10,053 | 409 | 0.0515 | 0.0587 | compact_rbf, local_taylor_field, local_taylor_field, local_taylor_field | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | 0.029 | 0.141 | cross_representation_converted_regions=1 |
| repeated_architecture | True | True | 6,590 | 5,246 | 1,344 | 0.0519 | 0.1201 | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | local_taylor_field, local_taylor_field, polynomial_implicit, local_taylor_field | 0.025 | 0.148 | cross_representation_converted_regions=1 |
| terrain | True | True | 12,826 | 11,059 | 1,767 | 0.0451 | 0.0497 | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | polynomial_implicit, local_taylor_field, local_taylor_field, local_taylor_field | 0.054 | 0.161 | cross_representation_converted_regions=1 |
| sharp_box | True | True | 6,738 | 4,810 | 1,928 | 0.0413 | 0.1060 | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | polynomial_implicit, polynomial_implicit, local_taylor_field, polynomial_implicit | 0.028 | 0.132 | cross_representation_converted_regions=3 |
| repeated_structures | True | True | 6,460 | 6,460 | 0 | 0.0267 | 0.0267 | analytic_primitive, analytic_primitive, analytic_primitive, local_taylor_field | analytic_primitive, analytic_primitive, analytic_primitive, local_taylor_field | 0.018 | 0.040 | cross_representation_converted_regions=0 |
| thin_concavity | True | True | 5,325 | 5,325 | 0 | 0.0205 | 0.0205 | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | 0.029 | 0.103 | cross_representation_converted_regions=0 |
| hollow_shell | True | True | 7,786 | 7,786 | 0 | 0.0111 | 0.0111 | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | 0.037 | 0.176 | cross_representation_converted_regions=0 |
| curved_ripple | True | True | 9,423 | 9,423 | 0 | 0.0267 | 0.0267 | local_taylor_field, analytic_primitive, local_taylor_field, local_taylor_field | local_taylor_field, analytic_primitive, local_taylor_field, local_taylor_field | 0.032 | 0.125 | cross_representation_converted_regions=0 |
| rabbit | True | True | 9,851 | 8,960 | 891 | 0.0321 | 0.0478 | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | local_taylor_field, polynomial_implicit, local_taylor_field, polynomial_implicit | 0.031 | 0.183 | cross_representation_converted_regions=2 |
| parametric_wave | True | True | 8,283 | 8,283 | 0 | 0.0190 | 0.0190 | local_taylor_field, local_taylor_field, local_taylor_field, analytic_primitive | local_taylor_field, local_taylor_field, local_taylor_field, analytic_primitive | 0.038 | 0.144 | cross_representation_converted_regions=0 |
| mixed_smooth_sharp | True | True | 5,967 | 5,967 | 0 | 0.0393 | 0.0393 | analytic_primitive, analytic_primitive, local_taylor_field, analytic_primitive | analytic_primitive, analytic_primitive, local_taylor_field, analytic_primitive | 0.020 | 0.051 | cross_representation_converted_regions=0 |

Cross-representation pass saved `8,666 B` total on `6/14` shapes; mean compile wall `0.120 s`.

Conversion graph never forces unnecessary conversions: direct capability matches return a zero-step plan; approximate conversions are measured and stamped with topology/validation requirements.

## 8. E6 — Automatic execution strategy selection

Execution planner chooses per-region strategy from capability-valid candidates using geometry/bounds/complexity/cost model calibrated by actual Vulkan single-kernel timings; compared with fixed all-field-march strategy on the same objects under identical 96x72 rendering protocol.

| calibration kernel | strategy | ok | GPU ms | SPIR-V bytes | instructions | VGPR | SGPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| analytic_ray | analytic_ray | yes | 0.0044 | 4,160 | 250.0000 | 16 | 128 |
| field_march | field_march_conservative | yes | 0.3028 | 7,988 | 465.0000 | 32 | 128 |
| structural_field_march | structural_field_march | yes | 0.0184 | 4,656 | 283.0000 | 16 | 128 |
| patch_ray_triangle | patch_ray_triangle | yes | 0.0108 | 5,988 | 355.0000 | 24 | 128 |
| field_implicit_poly | field_march_conservative | yes | 0.4156 | 6,628 | 398.0000 | 24 | 128 |

Normalization base (`analytic_ray`) = `0.0044 ms`. Calibrated relative cost table: `{'analytic_ray': 1.0, 'patch_ray_triangle': 2.486, 'mesh_ray_triangle': 2.0, 'field_march': 55.567, 'structural_field_march': 4.22, 'field_march_conservative': 69.459}`.

| object | regions | auto strategies | auto est cost | auto GPU ms | fixed strategies | fixed est cost | fixed GPU ms | same assignment | auto speedup | GPU ms saved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid_partition_sphere | 4 | analytic_sw:analytic_ray, structural_se:structural_field_march, local_taylor_nw:field_march_conservative, hybrid_residual_ne:field_march_conservative | 55.58 | 0.5093 | analytic_sw:field_march, structural_se:field_march, local_taylor_nw:field_march_conservative, hybrid_residual_ne:field_march_conservative | 198.54 | 0.5745 | False | 1.128 | 0.0652 |
| hybrid_surface_sphere | 2 | sphere_volume:analytic_ray, sphere_patch_overlay:patch_ray_triangle | 2.79 | 0.2263 | sphere_volume:field_march, sphere_patch_overlay:patch_ray_triangle | 94.40 | 0.0207 | False | 0.092 | -0.2056 |
| auto_mixed_smooth_sharp | 4 | r_0_0_0:analytic_ray, r_0_0_1:analytic_ray, r_1_0_0:field_march_conservative, r_1_0_1:analytic_ray | 18.63 | 0.1412 | r_0_0_0:field_march, r_0_0_1:field_march, r_1_0_0:field_march_conservative, r_1_0_1:field_march | 293.46 | 0.1394 | False | 0.988 | -0.0017 |
| auto_rabbit | 4 | r_0_0_0:field_march_conservative, r_0_0_1:field_march_conservative, r_1_0_0:field_march_conservative, r_1_0_1:field_march_conservative | 62.51 | 7.6361 | r_0_0_0:field_march_conservative, r_0_0_1:field_march_conservative, r_1_0_0:field_march_conservative, r_1_0_1:field_march_conservative | 62.51 | 7.6361 | True | — | — |
| auto_aircraft | 4 | r_0_0_0:field_march_conservative, r_0_0_1:field_march_conservative, r_1_0_0:field_march_conservative, r_1_0_1:field_march_conservative | 201.08 | 0.6633 | r_0_0_0:field_march_conservative, r_0_0_1:field_march_conservative, r_1_0_0:field_march_conservative, r_1_0_1:field_march_conservative | 201.08 | 0.6633 | True | — | — |

Objects with changed assignment `3/5`; mean auto ms `0.2923`, mean fixed ms `0.2449`, mean speedup `0.736`.

Planner uses measured calibrated relative GPU costs plus mathematical capability/guarantee filtering; fixed field_march is infeasible for surface-only patches (kept on ray-triangle) and falls back to best capability-valid candidate when a forced strategy is unsupported.

## 9. E7/E8 — Unified GPU dispatch vs specialized GPU pipelines

Actual Vulkan/SPIR-V unified shader containing all region strategy branches/field/triangle kernels compiled and timed at 96x72 with 3 iterations; RADV shader stats, code size, hit/depth agreement vs specialized and CPU sampled rays and divergence proxy recorded.

### 9.1 E7 unified dispatch
| object | strategies | GPU ms | GLSL B | SPIR-V B | instr | branches | loops | VGPR | SGPR | spills | GPU data B | dispatches | IoU vs spec | CPU hit IoU | CPU max depth diff | shader compile ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid_partition_sphere | analytic_sw:analytic_ray, structural_se:structural_field_march, local_taylor_nw:field_march_conservative, hybrid_residual_ne:field_march_conservative | 0.5759 | 7,611 | 18,488 | 1,088 | 144 | 14 | 32 | 128 | 0 | 4,084 | 1 | 1.000 | 1.000 | 0.00301952 | 160.8 |
| hybrid_surface_sphere | sphere_volume:analytic_ray, sphere_patch_overlay:patch_ray_triangle | 0.2254 | 3,596 | 7,948 | 476 | 60 | 3 | 24 | 128 | 0 | 4,612 | 1 | 1.000 | 1.000 | 7.556e-07 | 165.0 |
| auto_mixed_smooth_sharp | r_0_0_0:analytic_ray, r_0_0_1:analytic_ray, r_1_0_0:field_march_conservative, r_1_0_1:analytic_ray | 1.6530 | 5,803 | 14,228 | 846 | 114 | 9 | 32 | 128 | 0 | 3,092 | 1 | 1.000 | 1.000 | 9.780e-06 | 156.3 |
| auto_aircraft | r_0_0_0:field_march_conservative, r_0_0_1:field_march_conservative, r_1_0_0:field_march_conservative, r_1_0_1:field_march_conservative | 0.6358 | 8,546 | 22,772 | 1,328 | 173 | 21 | 32 | 128 | 0 | 9,684 | 1 | 1.000 | 1.000 | 0.00234877 | 193.5 |

Summary: mean unified GPU ms `0.7725`, mean SPIR-V `15,859 B`, mean instructions `934.5`, unified faster on `0/4`.

### 9.2 E8 specialized kernels
| object | dispatches | strategies | total GPU ms | total compile ms | total SPIR-V B | total GLSL B | est dispatch overhead ms | probe unified wall ms | probe spec wall ms | IoU vs unified | max depth diff | groups |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid_partition_sphere | 3 | analytic_ray, field_march_conservative, structural_field_march | 0.5109 | 585.0 | 22,860 | 12,154 | 60.3942 | 70.0 | 190.8 | 1.000 | 0.00000000 | analytic_ray(analytic_sw): 0.0012 ms, 4,160 B; field_march_conservative(local_taylor_nw,hybrid_residual_ne): 0.5076 ms, 14,044 B; structural_field_march(structural_se): 0.0022 ms, 4,656 B |
| hybrid_surface_sphere | 2 | analytic_ray, patch_ray_triangle | 0.0213 | 279.1 | 10,148 | 5,868 | 32.0026 | 68.6 | 100.6 | 1.000 | 0.00000000 | analytic_ray(sphere_volume): 0.0010 ms, 4,160 B; patch_ray_triangle(sphere_patch_overlay): 0.0203 ms, 5,988 B |
| auto_mixed_smooth_sharp | 2 | analytic_ray, field_march_conservative | 0.1434 | 280.1 | 16,380 | 8,075 | 42.0384 | 71.9 | 114.0 | 1.000 | 0.00000000 | analytic_ray(r_0_0_0,r_0_0_1,r_1_0_1): 0.0072 ms, 8,392 B; field_march_conservative(r_1_0_0): 0.1361 ms, 7,988 B |
| auto_aircraft | 1 | field_march_conservative | 0.6218 | 177.1 | 22,772 | 8,546 | — | 60.2 | 65.3 | 1.000 | 0.00000000 | field_march_conservative(r_0_0_0,r_0_0_1,r_1_0_0,r_1_0_1): 0.6218 ms, 22,772 B |

Summary: mean specialized total GPU ms `0.3243`, mean dispatches `2.00`, mean total SPIR-V `18,040 B`; specialized faster on `4/4`.

Same regions compiled as separate specialized shaders grouped by execution strategy, executed as separate Vulkan dispatches and combined by nearest depth; actual GPU kernel time summed and dispatch overhead estimated from measured multi-invocation wall times; compared with unified dispatch and CPU sampled rays.

## 10. E9 — Representation-specific LOD

Family-specific complexity ladders (grid resolution, Hermite depth, local Taylor cell count, Bezier/NURBS patch count, structural primitive budget, sparse depth) fitted and compiled on four representative shapes; storage, error, compile, CPU and actual GPU timing measured; topology checked where field-capable; transitions are measured not assumed monotone.

### 10.1 Family-level LOD summary
| family | levels | rows | RMS improves rate | storage increases rate | topology changes | GPU levels | mean GPU ms | mean silhouette IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| usir_sdf | 3 | 12 | 0.875 | 1.000 | 0/4 | 12 | 0.0340 | 0.809 |
| local_hermite | 3 | 12 | 1.000 | 1.000 | 1/4 | 6 | 0.0585 | 0.920 |
| local_taylor_field | 3 | 12 | 0.875 | 1.000 | 0/4 | 6 | 0.1751 | 0.733 |
| bezier_patch | 3 | 12 | 1.000 | 1.000 | 0/0 | 6 | 0.0289 | 0.737 |
| nurbs_patch | 3 | 12 | 0.625 | 1.000 | 0/0 | 0 | — | — |
| structural_program | 3 | 12 | 0.625 | 0.750 | 0/4 | 3 | 0.0158 | 1.000 |
| sparse_volumetric | 2 | 8 | 1.000 | 1.000 | 0/0 | 0 | — | — |

### 10.2 LOD transition rows
| family | shape | transition | RMS delta | zlib B delta | RMS improves | storage grows | topo prev | topo new | topo changed | GPU prev ms | GPU ms | silhouette IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| usir_sdf | sphere | 0→1 | -0.00813 | 496 | True | True | True | True | False | 0.0108 | 0.0132 | 1.000 |
| usir_sdf | sphere | 1→2 | -0.00221 | 871 | True | True | True | True | False | 0.0132 | 0.0140 | 1.000 |
| usir_sdf | aircraft_assembly | 0→1 | -0.17519 | 1,738 | True | True |  |  |  | 0.0080 | 0.1648 | 0.050 |
| usir_sdf | aircraft_assembly | 1→2 | -0.03402 | 3,021 | True | True |  |  |  | 0.1648 | 0.0127 | 0.818 |
| usir_sdf | rabbit | 0→1 | -0.02414 | 3,099 | True | True | False | False | False | 0.0114 | 0.0695 | 0.910 |
| usir_sdf | rabbit | 1→2 | -0.02238 | 5,683 | True | True | False | False | False | 0.0695 | 0.0653 | 0.875 |
| usir_sdf | mixed_smooth_sharp | 0→1 | -0.00694 | 742 | True | True |  |  |  | 0.0140 | 0.0125 | 0.857 |
| usir_sdf | mixed_smooth_sharp | 1→2 | 0.00121 | 1,169 | False | True |  |  |  | 0.0125 | 0.0120 | 0.961 |
| local_hermite | sphere | 0→1 | -0.01291 | 647 | True | True | True | True | False | 0.0727 | 0.0560 | 0.945 |
| local_hermite | sphere | 1→2 | -0.00314 | 5,367 | True | True | True | True | False | 0.0560 | 0.0596 | 1.000 |
| local_hermite | aircraft_assembly | 0→1 | -0.03117 | 1,958 | True | True |  |  |  | — | — | — |
| local_hermite | aircraft_assembly | 1→2 | -0.03038 | 13,498 | True | True |  |  |  | — | — | — |
| local_hermite | rabbit | 0→1 | -0.02432 | 2,448 | True | True | False | True | True | 0.0697 | 0.0163 | 0.833 |
| local_hermite | rabbit | 1→2 | -0.02066 | 18,402 | True | True | True | True | False | 0.0163 | 0.0770 | 0.900 |
| local_hermite | mixed_smooth_sharp | 0→1 | -0.05191 | 1,269 | True | True |  |  |  | — | — | — |
| local_hermite | mixed_smooth_sharp | 1→2 | -0.01558 | 9,280 | True | True |  |  |  | — | — | — |
| local_taylor_field | sphere | 0→1 | -0.00402 | 139 | True | True | True | True | False | 0.1526 | 0.1833 | 0.865 |
| local_taylor_field | sphere | 1→2 | -0.01319 | 330 | True | True | True | True | False | 0.1833 | 0.1837 | 0.908 |
| local_taylor_field | aircraft_assembly | 0→1 | -0.38515 | 192 | True | True |  |  |  | — | — | — |
| local_taylor_field | aircraft_assembly | 1→2 | 0.00884 | 572 | False | True |  |  |  | — | — | — |
| local_taylor_field | rabbit | 0→1 | -0.04557 | 193 | True | True | False | False | False | 0.1820 | 0.1822 | 0.411 |
| local_taylor_field | rabbit | 1→2 | -5.314e-04 | 695 | True | True | False | False | False | 0.1822 | 0.1670 | 0.747 |
| local_taylor_field | mixed_smooth_sharp | 0→1 | -0.04672 | 189 | True | True |  |  |  | — | — | — |
| local_taylor_field | mixed_smooth_sharp | 1→2 | -0.18700 | 400 | True | True |  |  |  | — | — | — |
| bezier_patch | sphere | 0→1 | -0.02550 | 504 | True | True |  |  |  | 0.0244 | 0.0424 | 0.845 |
| bezier_patch | sphere | 1→2 | -0.00338 | 885 | True | True |  |  |  | 0.0424 | 0.0206 | 0.898 |
| bezier_patch | aircraft_assembly | 0→1 | -0.01078 | 481 | True | True |  |  |  | — | — | — |
| bezier_patch | aircraft_assembly | 1→2 | -0.00792 | 826 | True | True |  |  |  | — | — | — |
| bezier_patch | rabbit | 0→1 | -0.04098 | 466 | True | True |  |  |  | 0.0231 | 0.0425 | 0.519 |
| bezier_patch | rabbit | 1→2 | -0.00528 | 885 | True | True |  |  |  | 0.0425 | 0.0205 | 0.685 |
| bezier_patch | mixed_smooth_sharp | 0→1 | -0.01020 | 488 | True | True |  |  |  | — | — | — |
| bezier_patch | mixed_smooth_sharp | 1→2 | -7.674e-04 | 805 | True | True |  |  |  | — | — | — |
| nurbs_patch | sphere | 0→1 | -0.01584 | 502 | True | True |  |  |  | — | — | — |
| nurbs_patch | sphere | 1→2 | 1.586e-04 | 435 | False | True |  |  |  | — | — | — |
| nurbs_patch | aircraft_assembly | 0→1 | -0.01032 | 478 | True | True |  |  |  | — | — | — |
| nurbs_patch | aircraft_assembly | 1→2 | -0.00727 | 467 | True | True |  |  |  | — | — | — |
| nurbs_patch | rabbit | 0→1 | -0.02545 | 472 | True | True |  |  |  | — | — | — |
| nurbs_patch | rabbit | 1→2 | 0.00308 | 455 | False | True |  |  |  | — | — | — |
| nurbs_patch | mixed_smooth_sharp | 0→1 | -0.02022 | 475 | True | True |  |  |  | — | — | — |
| nurbs_patch | mixed_smooth_sharp | 1→2 | 0.00105 | 448 | False | True |  |  |  | — | — | — |
| structural_program | sphere | 0→1 | -1.487e-17 | 6 | True | True | True | True | False | 0.0042 | 0.0182 | 1.000 |
| structural_program | sphere | 1→2 | -1.983e-18 | -15 | True | False | True | True | False | 0.0182 | 0.0250 | 1.000 |
| structural_program | aircraft_assembly | 0→1 | -0.02149 | -9 | True | False |  |  |  | — | — | — |
| structural_program | aircraft_assembly | 1→2 | 2.730e-04 | 19 | False | True |  |  |  | — | — | — |
| structural_program | rabbit | 0→1 | 0.01253 | 45 | False | True | False | False | False | — | — | — |
| structural_program | rabbit | 1→2 | -0.00565 | 34 | True | True | False | False | False | — | — | — |
| structural_program | mixed_smooth_sharp | 0→1 | 0.00519 | 89 | False | True |  |  |  | — | — | — |
| structural_program | mixed_smooth_sharp | 1→2 | -0.01420 | 72 | True | True |  |  |  | — | — | — |
| sparse_volumetric | sphere | 0→1 | -0.09039 | 4,380 | True | True |  |  |  | — | — | — |
| sparse_volumetric | aircraft_assembly | 0→1 | -0.10224 | 4,392 | True | True |  |  |  | — | — | — |
| sparse_volumetric | rabbit | 0→1 | -0.10357 | 5,926 | True | True |  |  |  | — | — | — |
| sparse_volumetric | mixed_smooth_sharp | 0→1 | -0.14046 | 3,850 | True | True |  |  |  | — | — | — |

All per-level rows are in the raw JSON under `experiments.representation_specific_lod.rows`; the measured trajectories are non-monotone in several families and are reported without smoothing.

## 11. E10 — Combined universal geometric system

Full pipeline on all 14 shapes: automatic region decomposition + candidate Pareto archive, five-layer IR and compiler passes, calibrated execution planner, representation-specific fp32/fp16 precision selection under validation constraints, actual validation and boundary contracts, deterministic UGC1 serialization and actual GPU execution; hybrid objects from E3 also compiled with this pipeline. A separate precision-LOD study lowers polynomial/rational/spectral/RBF implicit models to fp16 on four representative shapes.

| shape | precision | FP16 changed regions | FP16 feasible | selected families | regions | test RMS | test max | normal° | boundaries | raw B | zlib B | compile s | strategies | CPU µs/pt | flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | fp32 | 0 | True | analytic_primitive, analytic_primitive, analytic_primitive, analytic_primitive | 4 | 1.057e-16 | 2.776e-16 | 3.670e-07 | 4/4 | 26,265 | 3,591 | 0.035 | analytic_ray, analytic_ray, analytic_ray, analytic_ray | 2.61 | — |
| torus | fp32 | 0 | True | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | 4 | 0.0129 | 0.0320 | 10.44 | 0/4 | 33,062 | 4,959 | 0.068 | field_march_conservative, field_march_conservative, field_march_conservative, field_march_conservative | 13.45 | boundary_validation_warning |
| mechanical_assembly | fp32 | 0 | True | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | 4 | 0.0340 | 0.1717 | 21.11 | 1/4 | 41,091 | 9,834 | 0.073 | field_march_conservative, field_march_conservative, field_march_conservative, field_march_conservative | 13.12 | boundary_validation_warning |
| aircraft_assembly | fp32 | 1 | False | compact_rbf, local_taylor_field, local_taylor_field, local_taylor_field | 4 | 0.0515 | 0.2738 | 33.52 | 1/4 | 38,391 | 10,812 | 0.072 | field_march_conservative, field_march_conservative, field_march_conservative, field_march_conservative | 12.17 | boundary_validation_warning |
| repeated_architecture | fp32 | 0 | False | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | 4 | 0.0519 | 0.2606 | 40.73 | 1/4 | 35,040 | 6,924 | 0.049 | field_march_conservative, field_march_conservative, field_march_conservative, field_march_conservative | 15.75 | boundary_validation_warning |
| terrain | fp32 | 0 | False | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | 4 | 0.0451 | 0.2038 | 17.02 | 0/4 | 41,034 | 13,178 | 0.080 | field_march_conservative, field_march_conservative, field_march_conservative, field_march_conservative | 13.92 | boundary_validation_warning |
| sharp_box | fp32 | 0 | False | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | 4 | 0.0413 | 0.1286 | 20.07 | 3/4 | 35,024 | 7,067 | 0.066 | field_march_conservative, field_march_conservative, field_march_conservative, field_march_conservative | 11.28 | boundary_validation_warning |
| repeated_structures | fp32 | 0 | True | analytic_primitive, analytic_primitive, analytic_primitive, local_taylor_field | 4 | 0.0267 | 0.0591 | 44.18 | 2/4 | 30,153 | 6,789 | 0.039 | analytic_ray, analytic_ray, analytic_ray, field_march_conservative | 4.88 | boundary_validation_warning |
| thin_concavity | fp32 | 0 | True | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | 4 | 0.0205 | 0.0543 | 25.63 | 2/4 | 33,086 | 5,634 | 0.051 | field_march_conservative, field_march_conservative, field_march_conservative, field_march_conservative | 11.15 | boundary_validation_warning |
| hollow_shell | fp32 | 0 | True | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | 4 | 0.0111 | 0.0246 | 7.21 | 4/4 | 41,003 | 8,098 | 0.057 | field_march_conservative, field_march_conservative, field_march_conservative, field_march_conservative | 10.28 | — |
| curved_ripple | fp32 | 0 | True | local_taylor_field, analytic_primitive, local_taylor_field, local_taylor_field | 4 | 0.0267 | 0.0626 | 24.08 | 1/4 | 35,502 | 9,772 | 0.053 | field_march_conservative, analytic_ray, field_march_conservative, field_march_conservative | 8.51 | boundary_validation_warning |
| rabbit | fp32 | 0 | True | local_taylor_field, local_taylor_field, local_taylor_field, local_taylor_field | 4 | 0.0321 | 0.1361 | 19.42 | 3/4 | 37,104 | 10,220 | 0.053 | field_march_conservative, field_march_conservative, field_march_conservative, field_march_conservative | 10.34 | boundary_validation_warning |
| parametric_wave | fp32 | 0 | True | local_taylor_field, local_taylor_field, local_taylor_field, analytic_primitive | 4 | 0.0190 | 0.0559 | 15.05 | 3/4 | 35,505 | 8,609 | 0.057 | field_march_conservative, field_march_conservative, field_march_conservative, analytic_ray | 17.80 | boundary_validation_warning |
| mixed_smooth_sharp | fp32 | 0 | False | analytic_primitive, analytic_primitive, local_taylor_field, analytic_primitive | 4 | 0.0393 | 0.1495 | 34.96 | 0/4 | 30,087 | 6,286 | 0.050 | analytic_ray, analytic_ray, field_march_conservative, analytic_ray | 4.87 | boundary_validation_warning |

Summary: compiled `14/14`, test target pass `5/14`, mean test RMS `0.0294`, mean max `0.1152`, mean normal `22.39°`, mean raw/zlib `35,168/7,984 B`, total zlib `111,773 B`, mean compile `0.057 s`, mean CPU `10.72 µs/pt`, boundaries `25/56` (2/14 shapes all pass), FP16 auto selections `0`, mean LOD-portfolio entries/region `4.00`.

### 11.1 Determinism and serialization checks
- **sphere**: deterministic repeat `True`, matches compiler bytes `True`, header `25,176` / total `26,265` B, roundtrip field max diff `0.00000000`.
- **rabbit**: deterministic repeat `True`, matches compiler bytes `True`, header `26,436` / total `37,104` B, roundtrip field max diff `3.011e-08`.
- **mixed_smooth_sharp**: deterministic repeat `True`, matches compiler bytes `True`, header `25,622` / total `30,087` B, roundtrip field max diff `1.567e-08`.

### 11.2 Representation-specific precision LOD
| shape | family | changed regions | FP32 zlib B | FP16 zlib B | saved B | FP32 test RMS | FP16 test RMS | RMS delta | FP32 compile s | FP16 compile s | FP16 validation feasible |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere | polynomial_implicit | 1 | 2,634 | 2,585 | 49 | 0.0023 | 0.0024 | 8.432e-05 | 0.0047 | 0.0048 | True |
| sphere | rational_implicit | 1 | 2,705 | 2,639 | 66 | 0.0022 | 0.0022 | -2.697e-05 | 0.0057 | 0.0058 | True |
| sphere | fourier_spectral | 1 | 3,216 | 2,971 | 245 | 0.0026 | 0.0026 | 6.129e-06 | 0.0118 | 0.0099 | True |
| sphere | compact_rbf | 1 | 3,070 | 2,767 | 303 | 0.0065 | 0.0064 | -9.905e-06 | 0.0104 | 0.0076 | True |
| aircraft_assembly | polynomial_implicit | 1 | 2,658 | 2,588 | 70 | 0.0549 | 0.0550 | 9.628e-06 | 0.0072 | 0.0106 | False |
| aircraft_assembly | rational_implicit | 1 | 2,727 | 2,652 | 75 | 0.0529 | 0.0529 | 1.033e-06 | 0.0050 | 0.0049 | False |
| aircraft_assembly | fourier_spectral | 1 | 3,241 | 2,987 | 254 | 0.0392 | 0.0392 | -4.318e-05 | 0.0055 | 0.0055 | False |
| aircraft_assembly | compact_rbf | 1 | 3,083 | 2,768 | 315 | 0.0884 | 0.0881 | -3.561e-04 | 0.0044 | 0.0045 | False |
| rabbit | polynomial_implicit | 1 | 2,643 | 2,566 | 77 | 0.0642 | 0.0642 | 2.599e-05 | 0.0044 | 0.0046 | False |
| rabbit | rational_implicit | 1 | 2,717 | 2,631 | 86 | 0.0671 | 0.0673 | 1.994e-04 | 0.0049 | 0.0054 | False |
| rabbit | fourier_spectral | 1 | 3,226 | 2,985 | 241 | 0.0215 | 0.0216 | 8.216e-06 | 0.0053 | 0.0057 | True |
| rabbit | compact_rbf | 1 | 3,066 | 2,772 | 294 | 0.0370 | 0.0369 | -1.078e-04 | 0.0044 | 0.0045 | False |
| mixed_smooth_sharp | polynomial_implicit | 1 | 2,649 | 2,579 | 70 | 0.0370 | 0.0370 | 6.744e-06 | 0.0078 | 0.0117 | False |
| mixed_smooth_sharp | rational_implicit | 1 | 2,717 | 2,637 | 80 | 0.0414 | 0.0414 | 3.252e-06 | 0.0122 | 0.0139 | False |
| mixed_smooth_sharp | fourier_spectral | 1 | 3,231 | 2,970 | 261 | 0.0271 | 0.0270 | -3.371e-05 | 0.0160 | 0.0165 | False |
| mixed_smooth_sharp | compact_rbf | 1 | 3,069 | 2,786 | 283 | 0.0329 | 0.0327 | -2.150e-04 | 0.0042 | 0.0045 | False |

## 12. Ablations

### 12.1 Compiler pass ablation
| sequence | passes | ok | raw B | zlib B | compile s | test RMS |
| --- | --- | --- | --- | --- | --- | --- |
| validate_only | validate_semantics | True | 27,971 | 7,720 | 0.0406 | 0.0028 |
| all_passes | validate_semantics, consolidate_shared_storage, fold_zero_residuals, fold_identity_conversions, eliminate_redundant_boundaries, propagate_error_bounds | True | 29,133 | 7,910 | 0.0372 | 0.0028 |
| shared_storage | validate_semantics, consolidate_shared_storage | True | 28,331 | 7,784 | 0.0364 | 0.0028 |
| boundary_elimination | validate_semantics, eliminate_redundant_boundaries | True | 28,190 | 7,762 | 0.0363 | 0.0028 |
| error_propagation | validate_semantics, propagate_error_bounds | True | 28,191 | 7,763 | 0.0364 | 0.0028 |

### 12.2 Synthetic cross-representation optimization
| variant | regions | raw B | zlib B |
| --- | --- | --- | --- |
| baseline | 3 | 13,758 | 2,029 |
| optimized | 2 | 10,806 | 2,155 |

Raw bytes saved `2,952`, zlib bytes saved `-126` (nested/shared metadata can reduce raw more than zlib; reported honestly).

- `validate_semantics`: before `3` regions / `594` B, after `3` regions / `594` B, {'semantics_valid': True, 'capabilities_checked': 0}.
- `consolidate_shared_storage`: before `3` regions / `594` B, after `3` regions / `198` B, {'shared_payloads': 2, 'bytes_saved_estimate': 396, 'unique_frames': 1}.
- `fold_zero_residuals`: before `3` regions / `198` B, after `2` regions / `198` B, {'removed_zero_residual_regions': 1}.
- `fold_identity_conversions`: before `2` regions / `198` B, after `2` regions / `198` B, {'folded_conversions': 0}.
- `eliminate_redundant_boundaries`: before `2` regions / `198` B, after `2` regions / `198` B, {'removed_duplicate_boundaries': 3, 'remaining_boundaries': 1}.
- `propagate_error_bounds`: before `2` regions / `198` B, after `2` regions / `198` B, {'bounds_propagated': 0, 'unknown_bounds': 2, 'global_upper_bound': None}.

### 12.3 Serialization, unknown features and corruption
| check | value |
| --- | --- |
| deterministic repeat equal | True |
| raw bytes | 25,341 |
| zlib bytes | 7,162 |
| header bytes | 17,234 |
| payload bytes | 8,107 |
| partial load fraction | 0.6801 |
| reloaded regions | 4 |
| unknown optional region skipped | True |
| unknown optional warnings | skipped unknown optional representation future_nurbs_v2 |
| unknown mandatory region rejected | True |
| unknown mandatory error | unsupported mandatory representation type future_nurbs_v2 |
| corrupted CRC rejected | True |
| newer minor forward-compatible | True |
| newer major rejected | True |

### 12.4 Boundary summary across auto-decomposed and hybrid objects
| shape | boundary links passed |
| --- | --- |
| sphere | 4/4 |
| torus | 0/4 |
| mechanical_assembly | 1/4 |
| aircraft_assembly | 1/4 |
| repeated_architecture | 1/4 |
| terrain | 0/4 |
| sharp_box | 3/4 |
| repeated_structures | 2/4 |
| thin_concavity | 2/4 |
| hollow_shell | 4/4 |
| curved_ripple | 1/4 |
| rabbit | 3/4 |
| parametric_wave | 3/4 |
| mixed_smooth_sharp | 0/4 |

## 13. Evidence-based recommendations

1. **Use the typed capability/contract layer as the mandatory front-end for every mixed-representation object; never expose a generic evaluate() that conflates SDF, implicit zero-set, surface-only and occupancy semantics.** Evidence: `{'restriction': 'E2 isolated single families compiled without mixed graph; E3/E10 reject unsupported capability assignments and keep surface-only patches partial-field', 'contract_families': 14}`.
2. **Adopt UGC1-style versioned containers (not .sdfc modifications) for heterogeneous compiled geometry, with deterministic serialization, metadata-only partial loading, unknown-optional tolerance and safe rejection of unsupported mandatory representation types.** Evidence: `{'serialization_checks': 'see ablations.serialization', 'format': 'UGC1 v1.0; existing .sdfc untouched'}`.
3. **Use the conversion graph planner for capability-gap resolution and avoid conversions when direct capability matching exists; require validation for every approximate path (seams, topology risk, field scale).** Evidence: `{'graph_edges': 142, 'conversion_cases_ok': 11, 'direct_matches': 2}`.
4. **Prefer per-region representation selection with validation-constrained Pareto archives over forcing one representation per object; report boundary continuity explicitly because seams/storage overhead are real costs.** Evidence: `{'E3_test_pass': 5, 'E10_test_pass': 5, 'E4_boundary_passes': 2, 'E3_boundary_warnings': ['torus', 'mechanical_assembly', 'aircraft_assembly', 'repeated_architecture', 'terrain', 'sharp_box', 'repeated_structures', 'thin_concavity', 'curved_ripple', 'rabbit', 'parametric_wave', 'mixed_smooth_sharp']}`.
5. **Use the execution planner with measured calibrated per-strategy costs; analytic ray intersection wins for exact primitives, surface patches should use ray-triangle, and field-bearing regions use capability-appropriate marching.** Evidence: `{'calibration': {'analytic_ray': 1.0, 'patch_ray_triangle': 2.4862385321100917, 'mesh_ray_triangle': 2.0, 'field_march': 55.566972477064226, 'structural_field_march': 4.220183486238532, 'field_march_conservative': 69.45871559633028}, 'E6': {'objects': 5, 'calibrated_cost_table': {'analytic_ray': 1.0, 'patch_ray_triangle': 2.4862385321100917, 'mesh_ray_triangle': 2.0, 'field_march': 55.566972477064226, 'structural_field_march': 4.220183486238532, 'field_march_conservative': 69.45871559633028}, 'objects_with_changed_assignment': 3, 'mean_auto_ms_changed': 0.2922633333333333, 'mean_fixed_ms_changed': 0.24488, 'mean_speedup_auto_vs_fixed': 0.7357929243135546, 'note': 'Planner uses measured calibrated relative GPU costs plus mathematical capability/guarantee filtering; fixed field_march is infeasible for surface-only patches (kept on ray-triangle) and falls back to best capability-valid candidate when a forced strategy is unsupported.'}}`.
6. **Choose unified vs specialized GPU execution per object/region based on measurement and dispatch count: unified reduces dispatch overhead and code count for small mixed objects, while specialized kernels can be faster or smaller depending on strategy grouping and shader complexity.** Evidence: `{'E7_unified_mean_ms': 0.7725224999999999, 'E8_specialized_mean_ms': 0.32433999999999996, 'E7_faster': 0, 'E8_faster': 4}`.
7. **Apply smoothstep blending only as an explicit, measured reconciliation option: it removes ownership discontinuity but changes geometry relative to the reference; prefer exact partition + validated boundary contracts or controlled overlap where appropriate.** Evidence: `{'hard': {'raw_seam_jump_rms': 0.007751718087632964, 'effective_seam_jump_rms': 0.007751718087632964, 'gap_volume_fraction': 0.0, 'overlap_volume_fraction': 0.0, 'rays_multi_region_hits': 8, 'rays_sequential_multi_region_hits': 8, 'rays_near_duplicate_surface_hits': 0, 'rays_depth_conflict_fraction': 0.0, 'object_field_error_vs_reference': {'field_rms': 0.0043241440791708585, 'field_max': 0.02387319846264141, 'sign_mismatch_fraction': 0.0}, 'boundary_links_passed': 4, 'boundary_links_total': 4}, 'overlap': {'raw_seam_jump_rms': 0.009167057162119498, 'effective_seam_jump_rms': 0.009167057162119498, 'gap_volume_fraction': 0.0, 'overlap_volume_fraction': 0.0962962962962963, 'rays_multi_region_hits': 8, 'rays_sequential_multi_region_hits': 8, 'rays_near_duplicate_surface_hits': 0, 'rays_depth_conflict_fraction': 0.0, 'object_field_error_vs_reference': {'field_rms': 0.004299508002048812, 'field_max': 0.02387319846264141, 'sign_mismatch_fraction': 0.0}, 'boundary_links_passed': 2, 'boundary_links_total': 4}, 'blend': {'raw_seam_jump_rms': 0.007751718087632964, 'effective_seam_jump_rms': 0.0018016312093348415, 'gap_volume_fraction': 0.0, 'overlap_volume_fraction': 0.0, 'rays_multi_region_hits': 8, 'rays_sequential_multi_region_hits': 8, 'rays_near_duplicate_surface_hits': 0, 'rays_depth_conflict_fraction': 0.0, 'object_field_error_vs_reference': {'field_rms': 0.004312071401980981, 'field_max': 0.02387319846264141, 'sign_mismatch_fraction': 0.0}, 'boundary_links_passed': 4, 'boundary_links_total': 4}}`.
8. **Do not claim production readiness: preserve .sdfc/FLDD and all production codecs; integrate only the capability contracts, UGC1 serialization and planner/validation ideas after explicit review and a production adapter.** Evidence: `{'production_changes': 0, 'scope': 'isolated research prototype; Prompt 12/11 artifacts preserved'}`.

## 14. Limitations and negative results

- The 14-shape dataset is deterministic analytical/sampled geometry with two custom interoperability challenges; results characterize this benchmark, not arbitrary production assets or all mathematical representation families.
- Explicit capability contracts prevent semantic confusion, but conversions between zero-set fields, meshes and parametric patches are approximate unless marked exact; topology/watertightness/error bounds require empirical validation and are not formal proofs.
- Some representation boundaries fail validation on challenging shapes (e.g., fixed 2x1x2 decompositions of sharp/organic shapes); these are reported as real limitations, not hidden by blending.
- The automatic region planner uses a modest candidate pool (analytic sphere fit, local Taylor cells, local compact RBF) and validation samples; larger candidate pools and learned/joint region optimization remain future work.
- Unified GPU dispatch compiles all region strategy code into one shader (code size/register pressure grows with object complexity); specialized pipelines use grouped per-strategy kernels and actual GPU kernel time sums plus process-level dispatch-overhead estimates that include research-runner launch overhead.
- GPU rendering uses a fixed research camera at 96x72 and fixed domain; hit fractions are modest and empty rays dominate; timings are single-machine observations on the AMD RADV device and vary with shared load.
- The compiler's cross-representation optimization pass is deliberately conservative (only converts when validation error is bounded and bytes strictly decrease); measured savings on the 14 auto-decomposed objects are modest and reported honestly.
- Serialization container header is metadata-rich and dominates bytes for tiny objects; UGC1 is a research format, not a production on-disk contract, and no .sdfc asset or runtime path was modified.
- LOD ladders are distinct configurations, not guaranteed nested hierarchies; topology/silhouette changes are measured rather than assumed, and sparse volumetric/NURBS GPU LOD execution is only partially sampled.

## 15. Reproducibility and files

Rebuild the full artifact (dataset, all ten experiments, ablations, RESULTS.md and 15 figures):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tools/report_prototypes/universal_compiler/run_universal_compiler.py
```

Wall time of the recorded run: `75.0 s`, peak process RSS `114,408 KiB`. Production baseline hash `b9a7c03822460a015ef46c029a0b038c04fe8b4073187aa8b12979138c03c9c5` over `162` production files. Figures are under `docs/report/figures/prototypes/universal_geometry_compiler_*.png`; code is under `tools/report_prototypes/universal_compiler/`; tests are in `tests/test_universal_geometry_compiler.py`.

