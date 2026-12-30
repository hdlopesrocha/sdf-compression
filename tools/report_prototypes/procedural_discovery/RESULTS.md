# Prompt 15 — Universal Procedural Geometry Discovery & Synthesis: Results

This directory contains the reproducible standalone Prompt 15 research prototype: a typed executable procedural geometry language, automatic rule/primitive, symbolic, recursive, symmetry/repetition and hybrid discovery, DAG/e-graph optimization, cross-object skeleton library, offline neural guidance, actual Vulkan/SPIR-V execution and automatic representation selection.

## Reproduce

```bash
cd /home/hdlrocha/sdf-compression
python3 tools/report_prototypes/procedural_discovery/run_procedural_discovery.py
python3 tools/report_prototypes/procedural_discovery/figures.py
python3 tools/report_prototypes/procedural_discovery/generate_report.py
python3 tests/test_procedural_discovery.py
```

Raw measurements: `assets/prototypes/procedural_discovery_results.json` (schema `pd-procedural-discovery-results-v1`, seed `20261230`, total runtime `196.1 s`).

## Headline measured results

| Metric | Value |
|---|---:|
| Benchmark shapes | 25 |
| Typed grammar operators | 53 |
| Primitive discovery test passes / mean test RMS | 16/25 / 0.0191 |
| Final procedural test passes / mean zlib B / mean test RMS | 16/25 / 520 B / 0.0191 |
| Symbolic test passes / mean test RMS | 9/25 / 0.0335 |
| Recursive decomposition test passes / mean test RMS | 10/25 / 0.0312 |
| Hybrid selected local residual test passes | 16/25 |
| Symmetry / repetition folding accepted byte savings | 86 / 462 raw B |
| E-graph redundant-suite raw bytes saved | 11282 B |
| Cross-object library zlib saved / reuse / verified | 6,302 B / 16.0\% / True |
| Offline neural model top-1 / top-3 (synthetic test) | 52.5\% / 89.4\% |
| Guided discovery mean test RMS | 0.0212 |
| Vulkan eval/march compiled / mean eval/ms / mean march/ms | 25/25 & 25/25 / 0.0043 / 0.0327 |
| GPU max CPU/GPU field diff / mean hit IoU | 0.00000044 / 1.0000 |
| Selection: procedural selected / mean zlib B / test passes | 19/25 / 1,227 B / 19/25 |
| Best existing codec mean zlib B / savings | 4,276 B / 3,049 B |
| Selection regret vs oracle | 0 B |
| Multi-seed shapes / runs / mean within-shape std | 10 / 30 / 0.0036 |
| Calibration Brier / ECE | 0.0811 / 0.0638 |
| Final procedural failure/mismatch cases | 10 |
| Organic / mechanical shapes | 5 / 8 |

## Experiments

### E1 — Grammar semantics, serialization and malformed inputs

- Registered operators: 53; kinds: {'combine': 12, 'const': 1, 'math': 14, 'primitive': 13, 'structural': 3, 'transform': 10}; semantic classes: {'generic_implicit': 17, 'approximate_sdf': 13, 'conservative_sdf': 11, 'exact_sdf': 11, 'residual': 1}.
- Executable semantic suite: 59 programs, coverage 53/53, all valid: True; malformed rejected: 9/9.

### E2 — Dataset and protocol

- Shapes: 25; hash `2ad05b339430b657c47a2fa52613c84c51a8d390a51f40be8aae7afe86df41e1`; categories: {'adversarial': 3, 'adversarial_irregular': 1, 'aircraft_csg': 1, 'analytical_curved': 1, 'analytical_smooth': 1, 'architecture_csg': 1, 'complex_topology': 1, 'composite': 2, 'mechanical_csg': 1, 'mixed_smooth_sharp': 1, 'organic_humanoid': 1, 'organic_procedural_tree': 1, 'organic_scanned': 1, 'repetition_symmetry': 5, 'simple': 3, 'terrain': 1}.
- Groups: organic=['adversarial_rock', 'humanoid_figure', 'procedural_tree', 'rabbit', 'terrain'], mechanical=['aircraft_assembly', 'capsule', 'composite_smooth_union', 'mechanical_assembly', 'mixed_smooth_sharp', 'nested_shell', 'repeated_architecture', 'rounded_box'].

### E3 — Primitive/rule discovery (per shape)

| Shape | Prims | Test RMS | Test max | Zlib B | Pass | Topology exact | Time s |
|---|---:|---:|---:|---:|:---:|:---:|---:|
| sphere | 1 | 0.0000 | 0.0000 | 253 | True | True | 0.03 |
| torus | 5 | 0.0086 | 0.0222 | 480 | True | True | 1.41 |
| aircraft_assembly | 11 | 0.0251 | 0.0655 | 774 | False | False | 2.49 |
| mechanical_assembly | 11 | 0.0277 | 0.0824 | 742 | False | True | 1.93 |
| repeated_architecture | 11 | 0.0741 | 0.4048 | 802 | False | False | 1.82 |
| terrain | 7 | 0.0524 | 0.3255 | 602 | False | False | 1.72 |
| rabbit | 7 | 0.0326 | 0.1395 | 550 | False | False | 1.74 |
| hollow_shell | 10 | 0.0356 | 0.0959 | 748 | False | False | 1.46 |
| mixed_smooth_sharp | 10 | 0.0194 | 0.0691 | 615 | True | True | 1.51 |
| rounded_box | 10 | 0.0241 | 0.0704 | 633 | True | True | 1.67 |
| capsule | 1 | 0.0021 | 0.0113 | 286 | True | True | 0.04 |
| cone | 5 | 0.0059 | 0.0211 | 453 | True | True | 1.19 |
| composite_smooth_union | 2 | 0.0171 | 0.0527 | 340 | True | True | 1.20 |
| nested_shell | 10 | 0.0301 | 0.1499 | 705 | False | False | 2.19 |
| linear_repeated_spheres | 5 | 0.0000 | 0.0000 | 343 | True | True | 1.22 |
| rotational_ring6 | 6 | 0.0000 | 0.0000 | 343 | True | True | 1.39 |
| radial_spokes6 | 6 | 0.0096 | 0.0370 | 549 | True | False | 1.76 |
| grid_2x3_spheres | 6 | 0.0000 | 0.0000 | 350 | True | True | 1.80 |
| bilateral_symmetric | 8 | 0.0156 | 0.0498 | 617 | True | True | 1.95 |
| near_symmetric_asymmetric | 5 | 0.0186 | 0.0478 | 466 | True | True | 1.75 |
| deformed_repeated | 6 | 0.0044 | 0.0212 | 440 | True | True | 1.44 |
| high_curvature_ripple | 1 | 0.0075 | 0.0255 | 268 | True | True | 1.36 |
| procedural_tree | 5 | 0.0219 | 0.1149 | 508 | False | False | 2.73 |
| humanoid_figure | 9 | 0.0177 | 0.0847 | 668 | True | True | 3.25 |
| adversarial_rock | 10 | 0.0275 | 0.0847 | 671 | False | False | 2.02 |

Aggregates: {'shape_count': 25, 'mean_primitives': 6.72, 'mean_asset_raw_bytes': 602.96, 'mean_asset_zlib_bytes': 528.24, 'mean_val_surface_rms': 0.01565157451064223, 'mean_test_surface_rms': 0.019100637592056, 'mean_test_surface_max': 0.07903081186563565, 'test_target_passed': 16, 'val_target_passed': 20, 'topology_exact_test': 16, 'mean_discovery_time_sec': 1.6433077872393187, 'total_discovery_time_sec': 41.08269468098297, 'primitives_histogram': {'1': 3, '5': 5, '11': 3, '7': 2, '10': 5, '2': 1, '6': 4, '8': 1, '9': 1}, 'pool_counts': {'all': 21, 'local': 4}}

### E4 — Symmetry/repetition discovery and folding

| Shape | Final variant | Sym fold | Rep fold | Rep detection | Sym saved B | Rep saved B | Test RMS |
|---|---|:---:|:---:|---|---:|---:|---:|
| sphere | base | False | False | - | 0 | 0 | 0.0000 |
| torus | base | False | False | - | 0 | 0 | 0.0086 |
| aircraft_assembly | base | False | False | - | 0 | 0 | 0.0251 |
| mechanical_assembly | base | False | False | - | 0 | 0 | 0.0277 |
| repeated_architecture | base | False | False | - | 0 | 0 | 0.0741 |
| terrain | base | False | False | - | 0 | 0 | 0.0524 |
| rabbit | base | False | False | - | 0 | 0 | 0.0326 |
| hollow_shell | base | False | False | - | 0 | 0 | 0.0356 |
| mixed_smooth_sharp | base | False | False | - | 0 | 0 | 0.0194 |
| rounded_box | base | False | False | - | 0 | 0 | 0.0241 |
| capsule | base | False | False | - | 0 | 0 | 0.0021 |
| cone | base | False | False | - | 0 | 0 | 0.0059 |
| composite_smooth_union | base | False | False | - | 0 | 0 | 0.0171 |
| nested_shell | base | False | False | - | 0 | 0 | 0.0301 |
| linear_repeated_spheres | repetition_folded | False | True | repeat_translate n=5 acc=True | 0 | 103 | 0.0000 |
| rotational_ring6 | repetition_folded | True | True | repeat_radial n=6 acc=True | 43 | 153 | 0.0000 |
| radial_spokes6 | base | False | False | - | 0 | 0 | 0.0096 |
| grid_2x3_spheres | repetition_folded | True | True | repeat_translate n=6 acc=True | 43 | 137 | 0.0000 |
| bilateral_symmetric | base | False | False | - | 0 | 0 | 0.0156 |
| near_symmetric_asymmetric | base | False | False | - | 0 | 0 | 0.0186 |
| deformed_repeated | repetition_folded | False | True | repeat_translate n=4 acc=True | 0 | 69 | 0.0044 |
| high_curvature_ripple | base | False | False | - | 0 | 0 | 0.0075 |
| procedural_tree | base | False | False | - | 0 | 0 | 0.0219 |
| humanoid_figure | base | False | False | - | 0 | 0 | 0.0177 |
| adversarial_rock | base | False | False | - | 0 | 0 | 0.0275 |

Aggregates: {'mean_symmetry_runtime_sec': 1.524678140039323, 'total_symmetry_runtime_sec': 38.11695350098307, 'shapes_with_detected_reflection': 21, 'shapes_with_detected_rotation': 13, 'symmetry_ground_truth_checked': 10, 'symmetry_ground_truth_matched': 10, 'symmetry_folding_attempted': 4, 'symmetry_folding_accepted': 2, 'symmetry_asset_bytes_saved_accepted': 86, 'repetition_detections': 4, 'repetition_detections_accepted': 4, 'repetition_folding_attempted': 25, 'repetition_folding_accepted': 4, 'repetition_asset_bytes_saved_accepted': 462, 'repetition_ground_truth_checked': 7, 'repetition_ground_truth_matched': 4, 'repetition_type_matched': 4, 'repetition_count_matched': 4, 'final_variant_counts': {'base': 21, 'repetition_folded': 4}, 'mean_final_asset_zlib_bytes': 519.64, 'mean_final_test_surface_rms': 0.019100638291038176, 'final_test_target_passed': 16}

### E5 — Symbolic regression

- Selected families: {'spline': 6, 'rbf': 14, 'poly': 5}; mean zlib B 725; mean val RMS 0.0285; mean test RMS 0.0335; test passes 9/25.

### E6 — Recursive decomposition

- Depth choices {'0': 7, '2': 10, '3': 8}; mean zlib B 422; mean test RMS 0.0312; test passes 10/25.

### E7 — Hybrid procedural + residual codes

- Selected patch counts {'0': 19, '1': 2, '2': 1, '4': 3}; base mean 538 B / RMS 0.0191; local selected 578 B / RMS 0.0179; grid residual 0 B / RMS 0.0000.

### E8 — Optimization / DAG sharing / e-graphs

- Redundant mean raw 1,053 B; linear 643 B; e-graph 602 B; saved raw 11282 B; all equivalent True; rewrites {'commutativity': 50, 'idempotence': 65, 'double_negate': 25, 'associativity': 7471}.

### E9 — Cross-object procedural library

- Full library: independent zlib 12,542 B -> 6,240 B; saved 6,302 B; reuse 16.0\%; verified True.
- Held-out split: reuse 0.0\%; independent zlib 3,468 B vs container 2,233 B; verified True.
- Primitive template quantization: [{'step': 0.0, 'unique_templates': 138, 'reused_template_groups_across_objects': 2, 'reused_primitives_across_objects': 12, 'reused_objects': 4, 'primitive_reuse_fraction': 0.07643312101910828, 'template_table_bytes_est': 16, 'mean_field_rms_delta': 2.5024985803671186e-11, 'max_field_rms_delta': 6.256246450917797e-10, 'mean_max_abs_delta': 9.408562595680791e-11, 'snap_error_count': 0, 'first_snap_error': None, 'snapped_primitives_total': 12}, {'step': 0.01, 'unique_templates': 119, 'reused_template_groups_across_objects': 13, 'reused_primitives_across_objects': 48, 'reused_objects': 18, 'primitive_reuse_fraction': 0.3057324840764331, 'template_table_bytes_est': 124, 'mean_field_rms_delta': 0.000609824536137286, 'max_field_rms_delta': 0.0021417105999396203, 'mean_max_abs_delta': 0.0015733202316026873, 'snap_error_count': 0, 'first_snap_error': None, 'snapped_primitives_total': 48}, {'step': 0.02, 'unique_templates': 117, 'reused_template_groups_across_objects': 8, 'reused_primitives_across_objects': 44, 'reused_objects': 17, 'primitive_reuse_fraction': 0.2802547770700637, 'template_table_bytes_est': 72, 'mean_field_rms_delta': 0.0010157859813926646, 'max_field_rms_delta': 0.0032813066184791445, 'mean_max_abs_delta': 0.0029184131625363662, 'snap_error_count': 0, 'first_snap_error': None, 'snapped_primitives_total': 44}, {'step': 0.05, 'unique_templates': 84, 'reused_template_groups_across_objects': 18, 'reused_primitives_across_objects': 86, 'reused_objects': 24, 'primitive_reuse_fraction': 0.5477707006369427, 'template_table_bytes_est': 204, 'mean_field_rms_delta': 0.006868689462808887, 'max_field_rms_delta': 0.01955464482307434, 'mean_max_abs_delta': 0.017152496920028466, 'snap_error_count': 0, 'first_snap_error': None, 'snapped_primitives_total': 86}].

### E10 — Offline neural guidance

- Synthetic model: train 480, test 160, top1 52.5\%, top3 89.4\%, params 936, runtime weights in program 0.
- Guided vs unguided: {'shape_count': 25, 'guided_mean_time_sec': 1.7068201515608235, 'unguided_mean_time_sec': 1.6433077872393187, 'guided_mean_test_rms': 0.02120167828741094, 'unguided_mean_test_rms': 0.019100637592056, 'guided_pass_test': 17, 'guided_mean_asset_zlib_bytes': 566.12, 'unguided_mean_asset_zlib_bytes': 528.24, 'guided_regressions_over_0.01_rms': 2, 'runtime_neural_parameters_in_program': 0}.

### E11 — Vulkan/SPIR-V execution

- Aggregates: {'shape_count': 25, 'eval_compiled_ok': 25, 'march_compiled_ok': 25, 'mean_eval_compile_ms': 111.61523635993944, 'mean_march_compile_ms': 111.95458588044858, 'mean_eval_spv_bytes': 4957.12, 'mean_march_spv_bytes': 6400.48, 'mean_eval_source_bytes': 3339.52, 'mean_eval_gpu_ms': 0.004312, 'mean_march_gpu_ms': 0.0327472, 'max_cpu_gpu_eval_abs_diff': 4.3980725461523207e-07, 'mean_hit_mask_iou': 1.0, 'min_hit_mask_iou': 1.0, 'mean_depth_mae': 1.649712506846632e-07, 'radv_probe_available': 25, 'mean_radv_vgprs': 27.84, 'max_radv_vgprs': 32, 'mean_radv_sgprs': 128.0, 'max_radv_spilled_vgprs': 0}.

### E12 — Automatic representation selection

- Rules: {'validation_feasible_min_bytes': {'count': 25, 'mean_bytes_zlib': 1226.56, 'procedural_selected': 19, 'test_passed': 19, 'mean_test_rms': 0.014222408023899423, 'methods': {'procedural_primitive_base': 10, 'procedural_recursive': 4, 'existing_quantized_grid_N24_b6_huffman': 3, 'procedural_symbolic': 2, 'existing_structural_program_p2': 3, 'procedural_final': 3}}, 'validation_mdl': {'count': 25, 'mean_bytes_zlib': 678.52, 'procedural_selected': 21, 'test_passed': 19, 'mean_test_rms': 0.012816861726157076, 'methods': {'procedural_primitive_base': 13, 'existing_structural_program_p2': 2, 'existing_quantized_grid_N24_b6_huffman': 1, 'procedural_symbolic': 1, 'procedural_hybrid_local': 3, 'existing_usir_grid_d12': 1, 'procedural_final': 4}}, 'oracle_test_min_bytes': {'count': 25, 'mean_bytes_zlib': 2289.68, 'procedural_selected': 17, 'test_passed': 25, 'mean_test_rms': 0.010974789961150741, 'methods': {'procedural_primitive_base': 7, 'procedural_recursive': 4, 'existing_quantized_grid_N24_b8_huffman': 1, 'existing_quantized_grid_N24_b6_huffman': 5, 'existing_usir_grid_d12': 1, 'procedural_symbolic': 2, 'existing_structural_program_p2': 1, 'procedural_final': 4}}, 'best_existing_mean_zlib_bytes': 4275.76, 'best_existing_test_passed': 25, 'best_existing_mean_test_rms': 0.011793696305146728, 'procedural_savings_vs_best_existing_mean_bytes': 3049.2000000000003, 'selection_signed_diff_vs_oracle_mean_bytes': -1063.12, 'selection_regret_when_selected_tests_pass_mean_bytes': 0.0, 'selection_val_feasible_test_failed_count': 6, 'selection_oracle_available_shapes': 25}.

| Shape | Selected method | zlib B | Test RMS | Pass | Best existing B | Oracle B |
|---|---|---:|---:|:---:|---:|---:|
| sphere | procedural_primitive_base | 253 | 0.0000 | True | 287 | 253 |
| torus | procedural_recursive | 278 | 0.0171 | True | 320 | 278 |
| aircraft_assembly | procedural_primitive_base | 774 | 0.0251 | False | 12,325 | 12,325 |
| mechanical_assembly | procedural_primitive_base | 742 | 0.0277 | False | 5,319 | 5,319 |
| repeated_architecture | existing_quantized_grid_N24_b6_huffman | 4,123 | 0.0091 | True | 4,123 | 4,123 |
| terrain | procedural_primitive_base | 602 | 0.0524 | False | 3,192 | 3,192 |
| rabbit | existing_quantized_grid_N24_b6_huffman | 8,555 | 0.0060 | True | 8,555 | 8,555 |
| hollow_shell | procedural_symbolic | 453 | 0.0038 | True | 1,167 | 453 |
| mixed_smooth_sharp | procedural_primitive_base | 615 | 0.0194 | True | 7,387 | 615 |
| rounded_box | existing_structural_program_p2 | 418 | 0.0038 | True | 418 | 418 |
| capsule | procedural_recursive | 285 | 0.0079 | True | 417 | 285 |
| cone | procedural_recursive | 285 | 0.0178 | True | 324 | 285 |
| composite_smooth_union | procedural_primitive_base | 340 | 0.0171 | True | 7,655 | 340 |
| nested_shell | procedural_symbolic | 455 | 0.0112 | True | 1,527 | 455 |
| linear_repeated_spheres | procedural_final | 291 | 0.0000 | True | 399 | 291 |
| rotational_ring6 | procedural_final | 273 | 0.0000 | True | 1,979 | 273 |
| radial_spokes6 | existing_structural_program_p2 | 328 | 0.0178 | False | 5,745 | 549 |
| grid_2x3_spheres | procedural_final | 296 | 0.0000 | True | 4,910 | 296 |
| bilateral_symmetric | procedural_recursive | 385 | 0.0197 | True | 402 | 385 |
| near_symmetric_asymmetric | procedural_primitive_base | 466 | 0.0186 | True | 4,331 | 466 |
| deformed_repeated | existing_structural_program_p2 | 393 | 0.0248 | False | 6,853 | 401 |
| high_curvature_ripple | procedural_primitive_base | 268 | 0.0075 | True | 301 | 268 |
| procedural_tree | procedural_primitive_base | 508 | 0.0219 | False | 8,139 | 8,139 |
| humanoid_figure | procedural_primitive_base | 668 | 0.0177 | True | 12,209 | 668 |
| adversarial_rock | existing_quantized_grid_N24_b6_huffman | 8,610 | 0.0094 | True | 8,610 | 8,610 |

### E13 — Ablations and multi-seed

- Multi-seed: {'rows': [{'seed': 0, 'shape': 'sphere', 'val_surface_rms': 8.344650404755308e-09, 'test_surface_rms': 8.344650422006656e-09, 'test_surface_max': 8.344650551677573e-09, 'test_passed': True, 'bytes_zlib': 253, 'discovery_time_sec': 0.030011025999556296}, {'seed': 0, 'shape': 'torus', 'val_surface_rms': 0.0068597144894020695, 'test_surface_rms': 0.008596701816432626, 'test_surface_max': 0.02217633245531797, 'test_passed': True, 'bytes_zlib': 480, 'discovery_time_sec': 1.4130359560003853}, {'seed': 0, 'shape': 'composite_smooth_union', 'val_surface_rms': 0.01573018015531994, 'test_surface_rms': 0.017112068641988592, 'test_surface_max': 0.052728228190013764, 'test_passed': True, 'bytes_zlib': 340, 'discovery_time_sec': 1.2003020810007001}, {'seed': 0, 'shape': 'mechanical_assembly', 'val_surface_rms': 0.018775671670661374, 'test_surface_rms': 0.02767343468441766, 'test_surface_max': 0.08238153735114394, 'test_passed': False, 'bytes_zlib': 742, 'discovery_time_sec': 1.9295849410045776}, {'seed': 0, 'shape': 'repeated_architecture', 'val_surface_rms': 0.06343997707670684, 'test_surface_rms': 0.07414209430212337, 'test_surface_max': 0.4047690154544863, 'test_passed': False, 'bytes_zlib': 802, 'discovery_time_sec': 1.8169475110044004}, {'seed': 0, 'shape': 'rotational_ring6', 'val_surface_rms': 7.708899786362295e-16, 'test_surface_rms': 7.165431406676273e-16, 'test_surface_max': 2.9559694660042336e-15, 'test_passed': True, 'bytes_zlib': 343, 'discovery_time_sec': 1.389896600994689}, {'seed': 0, 'shape': 'terrain', 'val_surface_rms': 0.023080304743924668, 'test_surface_rms': 0.05235652978743094, 'test_surface_max': 0.32554505066940687, 'test_passed': False, 'bytes_zlib': 602, 'discovery_time_sec': 1.7210009069967782}, {'seed': 0, 'shape': 'rabbit', 'val_surface_rms': 0.0309400091267259, 'test_surface_rms': 0.032658468543224003, 'test_surface_max': 0.1394841333010742, 'test_passed': False, 'bytes_zlib': 550, 'discovery_time_sec': 1.7435701100039296}, {'seed': 0, 'shape': 'procedural_tree', 'val_surface_rms': 0.018769887746553252, 'test_surface_rms': 0.021899972487049238, 'test_surface_max': 0.11494294552647957, 'test_passed': False, 'bytes_zlib': 508, 'discovery_time_sec': 2.728174270996533}, {'seed': 0, 'shape': 'humanoid_figure', 'val_surface_rms': 0.015083758508244208, 'test_surface_rms': 0.01766997667982882, 'test_surface_max': 0.08471220660705231, 'test_passed': True, 'bytes_zlib': 668, 'discovery_time_sec': 3.252720162003243}, {'seed': 1, 'shape': 'sphere', 'val_surface_rms': 8.344650402232103e-09, 'test_surface_rms': 8.344650436875562e-09, 'test_surface_max': 8.344650623443982e-09, 'test_passed': True, 'bytes_zlib': 257, 'discovery_time_sec': 0.033035278000170365}, {'seed': 1, 'shape': 'torus', 'val_surface_rms': 0.0060596921202413145, 'test_surface_rms': 0.0061861429414701245, 'test_surface_max': 0.012350570362325827, 'test_passed': True, 'bytes_zlib': 283, 'discovery_time_sec': 1.408982205997745}, {'seed': 1, 'shape': 'composite_smooth_union', 'val_surface_rms': 0.020038396942628687, 'test_surface_rms': 0.024260860492408044, 'test_surface_max': 0.10144692846511058, 'test_passed': False, 'bytes_zlib': 422, 'discovery_time_sec': 1.2413467840015073}, {'seed': 1, 'shape': 'mechanical_assembly', 'val_surface_rms': 0.02606458090138887, 'test_surface_rms': 0.02796103068537156, 'test_surface_max': 0.062030675364632595, 'test_passed': False, 'bytes_zlib': 687, 'discovery_time_sec': 1.8673638369946275}, {'seed': 1, 'shape': 'repeated_architecture', 'val_surface_rms': 0.04130086873987955, 'test_surface_rms': 0.05267641345625368, 'test_surface_max': 0.22698195398399232, 'test_passed': False, 'bytes_zlib': 671, 'discovery_time_sec': 1.607484418003878}, {'seed': 1, 'shape': 'rotational_ring6', 'val_surface_rms': 1.074016973198047e-16, 'test_surface_rms': 1.0902019410720686e-16, 'test_surface_max': 2.498001924760303e-16, 'test_passed': True, 'bytes_zlib': 341, 'discovery_time_sec': 1.6659257270002854}, {'seed': 1, 'shape': 'terrain', 'val_surface_rms': 0.026787517510223617, 'test_surface_rms': 0.03377463048777633, 'test_surface_max': 0.14534988120593315, 'test_passed': False, 'bytes_zlib': 497, 'discovery_time_sec': 2.2317019479960436}, {'seed': 1, 'shape': 'rabbit', 'val_surface_rms': 0.03018178349238495, 'test_surface_rms': 0.029372225797785662, 'test_surface_max': 0.07741417882080347, 'test_passed': False, 'bytes_zlib': 621, 'discovery_time_sec': 2.5099822789998143}, {'seed': 1, 'shape': 'procedural_tree', 'val_surface_rms': 0.012311256724598407, 'test_surface_rms': 0.012662060435631917, 'test_surface_max': 0.04714033083030672, 'test_passed': True, 'bytes_zlib': 627, 'discovery_time_sec': 1.9387133630007156}, {'seed': 1, 'shape': 'humanoid_figure', 'val_surface_rms': 0.017778244657805656, 'test_surface_rms': 0.018550433306890574, 'test_surface_max': 0.06929275922988606, 'test_passed': True, 'bytes_zlib': 519, 'discovery_time_sec': 2.0312446810057736}, {'seed': 2, 'shape': 'sphere', 'val_surface_rms': 8.344650413586728e-09, 'test_surface_rms': 8.344650416058941e-09, 'test_surface_max': 8.344650625117929e-09, 'test_passed': True, 'bytes_zlib': 255, 'discovery_time_sec': 0.03541186900110915}, {'seed': 2, 'shape': 'torus', 'val_surface_rms': 0.010375446705170004, 'test_surface_rms': 0.010705591211777703, 'test_surface_max': 0.023221526150722937, 'test_passed': True, 'bytes_zlib': 349, 'discovery_time_sec': 1.3309109859983437}, {'seed': 2, 'shape': 'composite_smooth_union', 'val_surface_rms': 0.015227134154427396, 'test_surface_rms': 0.018022944893211455, 'test_surface_max': 0.05613381769404868, 'test_passed': True, 'bytes_zlib': 343, 'discovery_time_sec': 1.0919494640038465}, {'seed': 2, 'shape': 'mechanical_assembly', 'val_surface_rms': 0.024522279777482284, 'test_surface_rms': 0.034049428891901205, 'test_surface_max': 0.10142731624133156, 'test_passed': False, 'bytes_zlib': 773, 'discovery_time_sec': 1.7271425049984828}, {'seed': 2, 'shape': 'repeated_architecture', 'val_surface_rms': 0.06456327656285123, 'test_surface_rms': 0.06477025408645323, 'test_surface_max': 0.2176580569602633, 'test_passed': False, 'bytes_zlib': 791, 'discovery_time_sec': 1.9198492870054906}, {'seed': 2, 'shape': 'rotational_ring6', 'val_surface_rms': 6.937161251107399e-17, 'test_surface_rms': 6.668203568044801e-17, 'test_surface_max': 1.6653352844275043e-16, 'test_passed': True, 'bytes_zlib': 347, 'discovery_time_sec': 1.7059636080011842}, {'seed': 2, 'shape': 'terrain', 'val_surface_rms': 0.021373944027731615, 'test_surface_rms': 0.02299404882074533, 'test_surface_max': 0.06481620991831909, 'test_passed': True, 'bytes_zlib': 524, 'discovery_time_sec': 2.585760923997441}, {'seed': 2, 'shape': 'rabbit', 'val_surface_rms': 0.028717010900178287, 'test_surface_rms': 0.03255157271483292, 'test_surface_max': 0.11484035143054283, 'test_passed': False, 'bytes_zlib': 669, 'discovery_time_sec': 2.6991776220020256}, {'seed': 2, 'shape': 'procedural_tree', 'val_surface_rms': 0.017796459420987155, 'test_surface_rms': 0.01751236927593165, 'test_surface_max': 0.08177610009237739, 'test_passed': True, 'bytes_zlib': 567, 'discovery_time_sec': 2.688344539994432}, {'seed': 2, 'shape': 'humanoid_figure', 'val_surface_rms': 0.013482363774253752, 'test_surface_rms': 0.013669339638354936, 'test_surface_max': 0.062445890470033405, 'test_passed': True, 'bytes_zlib': 620, 'discovery_time_sec': 3.045659365001484}], 'aggregates_by_shape': [{'shape': 'composite_smooth_union', 'seeds': [0, 1, 2], 'mean_test_rms': 0.019798624675869365, 'std_test_rms': 0.0031771145449984352, 'mean_bytes_zlib': 368.3333333333333, 'std_bytes_zlib': 37.96782263385083, 'pass_count': 2, 'n_seeds': 3, 'consistent_pass': False}, {'shape': 'humanoid_figure', 'seeds': [0, 1, 2], 'mean_test_rms': 0.016629916541691443, 'std_test_rms': 0.0021240782578899843, 'mean_bytes_zlib': 602.3333333333334, 'std_bytes_zlib': 62.098488083223266, 'pass_count': 3, 'n_seeds': 3, 'consistent_pass': True}, {'shape': 'mechanical_assembly', 'seeds': [0, 1, 2], 'mean_test_rms': 0.029894631420563478, 'std_test_rms': 0.002940230646941037, 'mean_bytes_zlib': 734.0, 'std_bytes_zlib': 35.56215216584433, 'pass_count': 0, 'n_seeds': 3, 'consistent_pass': True}, {'shape': 'procedural_tree', 'seeds': [0, 1, 2], 'mean_test_rms': 0.017358134066204265, 'std_test_rms': 0.0037729383900235356, 'mean_bytes_zlib': 567.3333333333334, 'std_bytes_zlib': 48.58211833815218, 'pass_count': 2, 'n_seeds': 3, 'consistent_pass': False}, {'shape': 'rabbit', 'seeds': [0, 1, 2], 'mean_test_rms': 0.031527422351947526, 'std_test_rms': 0.0015245788095591612, 'mean_bytes_zlib': 613.3333333333334, 'std_bytes_zlib': 48.883080463035014, 'pass_count': 0, 'n_seeds': 3, 'consistent_pass': True}, {'shape': 'repeated_architecture', 'seeds': [0, 1, 2], 'mean_test_rms': 0.06386292061494343, 'std_test_rms': 0.008786781893487352, 'mean_bytes_zlib': 754.6666666666666, 'std_bytes_zlib': 59.33146064460424, 'pass_count': 0, 'n_seeds': 3, 'consistent_pass': True}, {'shape': 'rotational_ring6', 'seeds': [0, 1, 2], 'mean_test_rms': 2.974151234850941e-16, 'std_test_rms': 2.9687185900683787e-16, 'mean_bytes_zlib': 343.6666666666667, 'std_bytes_zlib': 2.494438257849294, 'pass_count': 3, 'n_seeds': 3, 'consistent_pass': True}, {'shape': 'sphere', 'seeds': [0, 1, 2], 'mean_test_rms': 8.344650424980387e-09, 'std_test_rms': 8.754626440206084e-18, 'mean_bytes_zlib': 255.0, 'std_bytes_zlib': 1.632993161855452, 'pass_count': 3, 'n_seeds': 3, 'consistent_pass': True}, {'shape': 'terrain', 'seeds': [0, 1, 2], 'mean_test_rms': 0.03637506969865087, 'std_test_rms': 0.012127394202021417, 'mean_bytes_zlib': 541.0, 'std_bytes_zlib': 44.51965857910413, 'pass_count': 1, 'n_seeds': 3, 'consistent_pass': False}, {'shape': 'torus', 'seeds': [0, 1, 2], 'mean_test_rms': 0.008496145323226819, 'std_test_rms': 0.0018464266161500398, 'mean_bytes_zlib': 370.6666666666667, 'std_bytes_zlib': 81.87117251443813, 'pass_count': 3, 'n_seeds': 3, 'consistent_pass': True}], 'shape_count': 10, 'total_runs': 30, 'overall_mean_test_rms': 0.022394287303774792, 'overall_std_test_rms_within_shape': 0.003629954336107127, 'mean_std_bytes_within_shape': 42.294338484195684, 'consistent_pass_shapes': 7}.
- Ablations:

  - full_procedural_final: mean zlib 520 B, mean test RMS 0.0191, test passes 16/25.
  - primitive_only_no_folding: mean zlib 528 B, mean test RMS 0.0191, test passes 16/25.
  - no_symmetry_folding: mean zlib 520 B, mean test RMS 0.0191, test passes 16/25.
  - no_repetition_folding: mean zlib 528 B, mean test RMS 0.0191, test passes 16/25.
  - no_hybrid_local_residual: mean zlib 520 B, mean test RMS 0.0191, test passes 16/25.
  - with_hybrid_local_residual: mean zlib 578 B, mean test RMS 0.0179, test passes 16/25.
  - selection_procedural_only: mean zlib 436 B, mean test RMS 0.0205, test passes 18/25.
  - selection_existing_only: mean zlib 3,100 B, mean test RMS 0.0135, test passes 18/25.

### E14 — Confidence, calibration and failures

- Bootstrap mean CI width 0.0101; calibration 0.08109135606977273 / ECE 0.06382999504289455 on 300 candidates.
- Procedural failures/mismatches: ['aircraft_assembly', 'mechanical_assembly', 'repeated_architecture', 'terrain', 'rabbit', 'hollow_shell', 'nested_shell', 'radial_spokes6', 'procedural_tree', 'adversarial_rock'].
- Symmetry misses: [].
- Repetition misses: [{'shape': 'radial_spokes6', 'expected': {'type': 'radial', 'count': 6, 'axis': [0, 1, 0], 'radius': 0.33, 'varying_scale': False}, 'matched': False, 'detections': []}, {'shape': 'procedural_tree', 'expected': {'type': 'recursive', 'count': 40}, 'matched': False, 'detections': []}, {'shape': 'humanoid_figure', 'expected': {'type': 'semantic_bilateral', 'count': 3}, 'matched': False, 'detections': []}].
- Selection val/test gaps: [{'shape': 'aircraft_assembly', 'method': 'procedural_primitive_base', 'val_rms': 0.018472927549110195, 'test_rms': 0.02514346234546967, 'test_passed': False}, {'shape': 'mechanical_assembly', 'method': 'procedural_primitive_base', 'val_rms': 0.018775671670661374, 'test_rms': 0.027673433651066375, 'test_passed': False}, {'shape': 'terrain', 'method': 'procedural_primitive_base', 'val_rms': 0.023080304743924668, 'test_rms': 0.05235142921613361, 'test_passed': False}, {'shape': 'radial_spokes6', 'method': 'existing_structural_program_p2', 'val_rms': 0.015564418615988227, 'test_rms': 0.01776485150023774, 'test_passed': False}, {'shape': 'deformed_repeated', 'method': 'existing_structural_program_p2', 'val_rms': 0.020466735246501222, 'test_rms': 0.024836697133461556, 'test_passed': False}, {'shape': 'procedural_tree', 'method': 'procedural_primitive_base', 'val_rms': 0.018769887746553252, 'test_rms': 0.021899953348561475, 'test_passed': False}].

### E15 — Organic and mechanical groups

- **organic**: shapes=['adversarial_rock', 'humanoid_figure', 'procedural_tree', 'rabbit', 'terrain']
  - procedural_final: mean zlib 600 B, mean test RMS 0.0304, passes 1/5
  - procedural_primitive_base: mean zlib 600 B, mean test RMS 0.0304, passes 1/5
  - procedural_symbolic: mean zlib 711 B, mean test RMS 0.0452, passes 0/5
  - procedural_recursive: mean zlib 461 B, mean test RMS 0.0410, passes 0/5
  - procedural_hybrid_local: mean zlib 619 B, mean test RMS 0.0304, passes 1/5
  - selected_validation_feasible_min_bytes: mean zlib 3,789 B, mean test RMS 0.0215, passes 3/5
- **mechanical**: shapes=['aircraft_assembly', 'capsule', 'composite_smooth_union', 'mechanical_assembly', 'mixed_smooth_sharp', 'nested_shell', 'repeated_architecture', 'rounded_box']
  - procedural_final: mean zlib 612 B, mean test RMS 0.0275, passes 4/8
  - procedural_primitive_base: mean zlib 612 B, mean test RMS 0.0275, passes 4/8
  - procedural_symbolic: mean zlib 673 B, mean test RMS 0.0429, passes 3/8
  - procedural_recursive: mean zlib 399 B, mean test RMS 0.0417, passes 2/8
  - procedural_hybrid_local: mean zlib 716 B, mean test RMS 0.0248, passes 4/8
  - selected_validation_feasible_min_bytes: mean zlib 969 B, mean test RMS 0.0152, passes 6/8

## Figures

- [`docs/report/figures/prototypes/procedural_discovery_overview.png`](../../../docs/report/figures/prototypes/procedural_discovery_overview.png) — Method overview: complete zlib bytes, test surface RMS and test target feasibility on the shared 25-shape protocol.
- [`docs/report/figures/prototypes/procedural_discovery_dataset.png`](../../../docs/report/figures/prototypes/procedural_discovery_dataset.png) — Shared 25-shape benchmark dataset: category counts and train/validation/test surface split sizes.
- [`docs/report/figures/prototypes/procedural_discovery_primitive_discovery.png`](../../../docs/report/figures/prototypes/procedural_discovery_primitive_discovery.png) — Automatic primitive/rule discovery: per-shape test error against the target budget, program bytes and selected primitive counts.
- [`docs/report/figures/prototypes/procedural_discovery_symbolic_frontier.png`](../../../docs/report/figures/prototypes/procedural_discovery_symbolic_frontier.png) — Symbolic regression candidates: validation surface RMS versus asset bytes by family, and selected symbolic programs per shape.
- [`docs/report/figures/prototypes/procedural_discovery_symmetry_repetition.png`](../../../docs/report/figures/prototypes/procedural_discovery_symmetry_repetition.png) — Symmetry/repetition discovery: accepted folding byte savings and ground-truth detection/folding counts.
- [`docs/report/figures/prototypes/procedural_discovery_decomposition.png`](../../../docs/report/figures/prototypes/procedural_discovery_decomposition.png) — Recursive kd-tree decomposition: validation RMS versus geometric-grammar leaf count and per-shape test RMS.
- [`docs/report/figures/prototypes/procedural_discovery_hybrid_residual.png`](../../../docs/report/figures/prototypes/procedural_discovery_hybrid_residual.png) — Hybrid procedural+residual codes: local polynomial patch sweeps and local-versus-grid residual byte comparison.
- [`docs/report/figures/prototypes/procedural_discovery_optimization.png`](../../../docs/report/figures/prototypes/procedural_discovery_optimization.png) — DAG/e-graph optimization: redundant equivalent programs before/after linear and bounded e-graph optimization.
- [`docs/report/figures/prototypes/procedural_discovery_library.png`](../../../docs/report/figures/prototypes/procedural_discovery_library.png) — Cross-object procedural library: shared skeleton library savings, held-out transfer and primitive-template quantization trade-off.
- [`docs/report/figures/prototypes/procedural_discovery_neural_guidance.png`](../../../docs/report/figures/prototypes/procedural_discovery_neural_guidance.png) — Offline neural guidance: synthetic training curve and guided-versus-unguided discovery test RMS.
- [`docs/report/figures/prototypes/procedural_discovery_gpu_execution.png`](../../../docs/report/figures/prototypes/procedural_discovery_gpu_execution.png) — Vulkan/SPIR-V execution: compiled shader bytes, GPU timings and CPU/GPU ray-march hit-mask agreement.
- [`docs/report/figures/prototypes/procedural_discovery_selection_frontier.png`](../../../docs/report/figures/prototypes/procedural_discovery_selection_frontier.png) — Automatic representation selection: candidate byte/error scatter and selected-versus-best-existing codec bytes per shape.
- [`docs/report/figures/prototypes/procedural_discovery_ablations.png`](../../../docs/report/figures/prototypes/procedural_discovery_ablations.png) — Ablations and component contributions: mean bytes, test RMS and target passes.
- [`docs/report/figures/prototypes/procedural_discovery_confidence_failures.png`](../../../docs/report/figures/prototypes/procedural_discovery_confidence_failures.png) — Confidence calibration and bootstrap test surface-RMS uncertainty intervals.
- [`docs/report/figures/prototypes/procedural_discovery_organic_mechanical.png`](../../../docs/report/figures/prototypes/procedural_discovery_organic_mechanical.png) — Organic and mechanical group evaluation across procedural methods and automatic selection.

## Limitations and recommendations

- Controlled deterministic 25-shape benchmark; results characterize this protocol, not arbitrary scanned/industrial geometry.
- Primitive discovery uses heuristic segmentation, analytic fits and greedy search; it is not exhaustive program search and provides no optimality guarantee.
- Symbolic/recursive/hybrid strategies are bounded families (polynomial/Fourier/RBF/spline, kd-tree leaves, local quadratic patches), not universal function classes.
- Validation selects models; test is reported once. Held-out generalization failures occur on organic/high-curvature geometry and are reported individually.
- Neural guidance is a small offline NumPy MLP trained on synthetic analytic primitive clouds; it is not used at runtime and does not guarantee candidate optimality.
- Cross-object library savings are measured on serialized complete containers of the benchmark programs; savings are modest when parameter payloads dominate skeleton code.
- GPU timings are single-machine AMD RADV observations subject to shared-machine noise; CPU/GPU agreement is measured on fixed field-evaluation grids.
- Confidence calibration is a heuristic validation-margin logistic score, not a certified probabilistic guarantee; candidate rows are correlated by shape.
- No production codec, shader, runtime, .sdfc/FLDD asset or prior Prompt 06-14 artifact is modified.

### Recommendations

- Use procedural programs first for analytic/repeated/symmetric/mechanical objects where compact executable structure fits the validation target; keep validation-based automatic selection against existing codecs for organic and adversarial shapes.
- Combine rule discovery with explicit symmetry/repetition folding and DAG/e-graph cleanup; these structural rewrites reduce serialized bytes without changing geometry on verified shapes.
- Use local residual patches selectively: they help smooth/composite shapes but can overfit and increase validation error on irregular shapes; compare complete bytes and validation error before accepting.
- Use offline neural priors only to order/prune candidate fits and validate on held-out shapes; actual program serialization must remain purely geometric with zero neural weights.
- Compile discovered programs to GLSL/SPIR-V for actual GPU execution and check numerical agreement; keep an evaluated-CPU fallback for programs exceeding shader/bounds budgets.
- Report failures and multi-seed variance honestly; do not select procedural representation on shapes where validation feasibility or topology preservation fails.

## Production and prior-artifact integrity

- Production inventory SHA-256: `b9a7c03822460a015ef46c029a0b038c04fe8b4073187aa8b12979138c03c9c5` (162 files).
- No production codec, shader, runtime, `.sdfc`/FLDD asset or prior Prompt 06–14 artifact is modified.
- Dependencies: Python 3.12, NumPy, Matplotlib, existing `glslc`/`spirv-val`/Vulkan runner; no new third-party packages.

