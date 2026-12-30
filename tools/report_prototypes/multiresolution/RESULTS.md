# Prompt 07 — Multi-Resolution SDF Intelligence

- Generated (UTC): 2026-12-30T08:07:58.027274+00:00
- Reproduce: `python3 tools/report_prototypes/multiresolution/run_multiresolution.py`
- Prototype wall time: **96.5 s** (Python/NumPy CPU prototype).
- Standalone research prototype; no production codec, shader, `.sdfc` format or 25-codec benchmark was changed.

## Dataset and procedural aircraft benchmark

- Common inputs: **14** (10 analytic/reference geometries, 3 procedural aircraft complexity levels, Stanford bunny).
- Aircraft `low`: 2066 vertices / 4128 triangles, parts=8, watertight=True, components=1, volume=0.0228.
- Aircraft `medium`: 4244 vertices / 8484 triangles, parts=13, watertight=True, components=1, volume=0.0283.
- Aircraft `high`: 7860 vertices / 15748 triangles, parts=34, watertight=True, components=2, volume=0.0279.

## Scale-space analysis

- Median high-frequency power fraction: **0.0016**; median detail surface band RMS: **0.1200**.
- Shapes whose smoothing changes connected components: **14 / 14** (reported as a separate property; smoothing is not treated as distance- or topology-preserving).

## High-frequency residual bases (median across 4 high-frequency shapes)

| representation | field RMSE | surface RMSE | normal deg | bytes |
|---|---:|---:|---:|---:|
| `poly_quadratic` | 0.0300 | 0.0242 | 38.0 | 256 |
| `sparse_poly_cubic` | 0.0405 | 0.0434 | 40.4 | 288 |
| `hermite_cubic` | 0.0250 | 0.0185 | 34.0 | 416 |
| `chebyshev_cubic` | 0.0264 | 0.0181 | 35.1 | 416 |
| `bernstein_deg2` | 0.0285 | 0.0179 | 36.0 | 528 |
| `wendland_27` | 0.0494 | 0.0207 | 38.2 | 528 |
| `sparse_haar_wavelet` | 0.0353 | 0.0412 | 36.2 | 576 |
| `local_tensor_tt` | 0.0381 | 0.0369 | 39.7 | 608 |
| `shared_patch_dictionary` | 0.1048 | 0.1193 | 61.2 | 488 |
| `adaptive_fine_cells` | 0.0249 | 0.0142 | 34.7 | 1376 |

## Methods A–M (median across all 14 inputs, test splits, 2048 B budget)

| method | field RMSE | surface RMSE | normal° | bytes | IoU | thin recall | build s | eval µs/pt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_single_analytical` | 0.0471 | 0.0560 | 35.9 | 74 | 0.433 | 0.695 | 0.00 | 0.2 |
| `B_single_quadratic` | 0.0571 | 0.0312 | 42.4 | 52 | 0.378 | 0.728 | 0.00 | 0.3 |
| `C_parent_predicted` | 0.0191 | 0.0180 | 23.3 | 1834 | 0.798 | 0.842 | 0.05 | 22.3 |
| `D_wavelet_hierarchy` | 0.0373 | 0.0323 | 28.7 | 2046 | 0.527 | 0.783 | 0.00 | 0.8 |
| `E_symbol_dictionary` | 0.0311 | 0.0369 | 28.6 | 1739 | 0.602 | 0.756 | 0.01 | 36.3 |
| `F_tensor_train` | 0.0373 | 0.0323 | 28.7 | 1314 | 0.527 | 0.783 | 0.00 | 2.3 |
| `G_xdf_multilevel` | 0.0140 | 0.0149 | 16.9 | 1982 | 0.856 | 0.891 | 0.16 | 31.7 |
| `H_structural_plus_residuals` | 0.0179 | 0.0194 | 24.1 | 1916 | 0.844 | 0.874 | 0.06 | 23.1 |
| `I_spatial_poly_hierarchy` | 0.0186 | 0.0174 | 20.2 | 1982 | 0.834 | 0.864 | 0.04 | 25.9 |
| `J_multires_hermite` | 0.0151 | 0.0163 | 18.6 | 1758 | 0.884 | 0.888 | 0.05 | 20.7 |
| `K_spectral_multires` | 0.0159 | 0.0180 | 19.5 | 1758 | 0.874 | 0.854 | 0.03 | 17.4 |
| `L_anisotropic_multires` | 0.0155 | 0.0149 | 18.3 | 2038 | 0.876 | 0.883 | 0.09 | 21.2 |
| `M_complete_adaptive` | 0.0092 | 0.0141 | 9.9 | 2012 | 0.929 | 0.953 | 1.86 | 20.5 |

## Controlled ablations (median across all inputs)

| ablation | field RMSE | surface RMSE | bytes | IoU |
|---|---:|---:|---:|---:|
| `1_global_base_only` | 0.0471 | 0.0560 | 74 | 0.433 |
| `2_base_plus_medium` | 0.0302 | 0.0334 | 114 | 0.735 |
| `3_base_plus_fine_residuals` | 0.0172 | 0.0166 | 1982 | 0.859 |
| `4_cross_scale_prediction` | 0.0149 | 0.0160 | 2016 | 0.894 |
| `5_adaptive_basis_off` | 0.0146 | 0.0144 | 2033 | 0.894 |
| `6_anisotropic_off` | 0.0130 | 0.0139 | 1910 | 0.892 |
| `7_dictionary_off` | 0.0092 | 0.0141 | 2027 | 0.929 |
| `8_progressive_scale_activation` | 0.0092 | 0.0141 | 2012 | 0.929 |
| `9_certification_aware_off` | 0.0079 | 0.0127 | 2024 | 0.937 |
| `10_complete_adaptive` | 0.0092 | 0.0141 | 2012 | 0.929 |

## Progressive LOD

- Shapes with all adjacent-state interpolations finite: **14 / 14**.
- Shapes with non-increasing error across depth states: **13 / 14**.
- Median max midpoint field RMSE: **0.0480**.

## Checks

- `aircraft_meshes_watertight_all_levels`: True
- `aircraft_high_intentional_disconnection_detected`: True
- `plus_1_low_components`: True
- `plus_1_medium_components`: True
- `m_complete_serialization_roundtrip`: {'payload_bytes': 2046, 'field_roundtrip_max_abs_diff': 2.310093016877346e-08, 'gradient_roundtrip_max_abs_diff': 9.653062877923446e-07, 'crc_rejects_corruption': True, 'rejects_truncated_payload': True}
- `analytic_gradient_vs_finite_difference`: {'max_abs_error': 6.080994188817357e-05, 'points': 32}
- `scale_boundary_continuity_probe`: {'applicable': True, 'samples': 144, 'eps': 0.0001, 'max_jump': 0.00032966838758857753, 'median_jump': 5.7845099588046955e-05, 'note': 'Smooth overlapping leaf-support partition of unity (blend_margin=0.22); finite-epsilon face probes.'}
- `lod_all_interpolations_finite`: True
- `lod_all_shapes_have_progressive_states`: True
- `certification_scope_note`: Stored-field quantization/sparsity bound only; reference-fit error remains empirical/unresolved.
- `reference_approximation_certified`: False
- `new_vulkan_kernel_added`: False
- `new_gpu_timings_measured`: False
- `existing_gpu_cpu_evaluator_check`: {'available': True, 'asset': 'assets/algorithms/none.sdfc', 'points': 3, 'max_abs_diff_gpu_vs_cpu_reference': 4.2226930842270693e-07, 'note': 'Existing production Vulkan dense evaluator vs committed CPU trilinear reference; no new Vulkan kernel was added for the multiresolution prototype.'}

## Limitations

- Standalone Python/NumPy CPU research prototype; no production C++/Vulkan codec integration, no new GPU shader, and no GPU timestamp timings for the new representation. GPU memory/access metrics are byte/access accounting on the compact representation, not measured kernel timings.
- Certification bounds cover stored-field quantization/sparse truncation relative to the fitted local polynomial only; they do not certify approximation error against the reference field, which remains empirical on held-out samples.
- The aircraft benchmark is an original deterministic CSG design extracted with standard Kuhn marching tetrahedra; it is not a proprietary aircraft and its analytic reference is a CSG SDF, not a certified engineering model.
- The simplified baseline reimplementations D (fixed-grid sparse Haar), E (patch symbol dictionary), F (global TT) and C/G approximate the corresponding production strategies for this common experiment and are not production codec benchmarks. Production benchmark values are reported separately and never merged.
- Gaussian scale-space smoothing changes distance and sign/topology properties; probe results are reported separately and smoothing is not used as a topology certificate.
- Quantization-aware allocation uses conservative coefficient-difference bounds for int8/int16/FP16 decoded coefficients; sparse term masks and polynomial conditioning are bounded conservatively in that limited sense.
- Greedy adaptive cell splitting and portfolio candidate selection are deterministic but bounded; test-field generalization can lag validation selection and deep progressive LOD error is not guaranteed monotone on every shape.
- The prototype did not clear the production-integration gate for replacing or extending XDF: production promotion would require the measured advantages, full GPU execution/validation, and same-experiment production benchmark runs.

