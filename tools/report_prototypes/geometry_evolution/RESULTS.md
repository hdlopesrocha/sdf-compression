# Prompt 16 — Universal Geometry Evolution and Self-Improving Representations: Results

This directory contains the isolated Prompt 16 continuous-evolution research ecosystem: typed algorithm graphs and contracts, deterministic serialization, multiobjective/Pareto evolution, novelty/QD archives, mutation/crossover, geometry-conditioned evolution, knowledge transfer, automated hypothesis generation/testing, counterexample-guided refinement, mathematical composition, resource-aware orchestration, internal validation, actual Vulkan/SPIR-V finalist checks, a strict human-reviewed promotion gate and a reusable algorithm library.

## Reproduce

```bash
cd /home/hdlrocha/sdf-compression
PYTHONDONTWRITEBYTECODE=1 python3 tools/report_prototypes/geometry_evolution/run_geometry_evolution.py
python3 tools/report_prototypes/geometry_evolution/figures.py
python3 tools/report_prototypes/geometry_evolution/generate_report.py
python3 tests/test_geometry_evolution.py
```

Raw measurements: `assets/prototypes/geometry_evolution_results.json` (schema `ge-geometry-evolution-results-v1`, seed `20261230`, total runtime `242.0 s`). Reusable library: `tools/report_prototypes/geometry_evolution/algorithm_library.json` (11 algorithms, reload verified=True).

## Headline measured results

| Metric | Value |
|---|---:|
| Benchmark shapes (train / held-out) | 25 (12 / 13) |
| Typed registered operations | 19 |
| Existing codec baselines | 10 |
| Main candidates evaluated / generations | 96 / 8 |
| Main Pareto archive / feasible entries / QD bins | 48 / 64 / 33 |
| Main best validation bytes / RMS / max | 3,880.8 B / 0.0186 / 0.0519 |
| Math composition combinations / meaningful / dominates base | 11 / 3 / 2 |
| Hypotheses tested / supported / rejected / follow-up | 8 / 1 / 7 / 3 |
| CEGIS RMS reduction / feasible gain / better score than random | 0.0255 / 1 / True |
| Transfer domains / templates | 2 / 24 |
| Ablation variants | 10 |
| Offline neural pilot records / test corr / selection gain | 39 / 0.622 / 1.961 |
| Final evolved finalists benchmarked | 11 |
| Actual Vulkan finalist rows / surrogate-actual corr | 21 / 0.293 |
| Promotion gate statuses | blocked_automated_checks_failed, blocked_automated_checks_failed, pending_human_review |
| Algorithm library verified | 11 algorithms, True |
| Production inventory unchanged | True (b9a7c03822460a01…) |

## Experiments

### E1 — Repository audit, contracts, dataset and serialization

- Production inventory: `162` files, hash `b9a7c03822460a015ef46c029a0b038c04fe8b4073187aa8b12979138c03c9c5`; expected hash `b9a7c03822460a015ef46c029a0b038c04fe8b4073187aa8b12979138c03c9c5`; unchanged: True.

- Dataset: schema `ge-geometry-evolution-dataset-v1`, shape count 25, base hash `2ad05b339430b657c47a2fa52613c84c51a8d390a51f40be8aae7afe86df41e1`, split hash `9a41189e957cdc007e56582591031176781263cd7b39fa3449cfc1cdf6f6065d`, domain counts `{'primitives': 7, 'organic_scanned_vegetation': 3, 'mechanical_aircraft': 4, 'architecture_terrain': 2, 'repeated_symmetric': 5, 'adversarial_high_frequency': 4}`, train `12` / held-out `13`.

- Contract audit: ops 19 (source 7, transform 11, composition 1), all contract fields present: True; type/budget rejection tests: [{'case': 'quantize_params on grid rejected', 'rejected': True}, {'case': 'quantize_grid on param model rejected', 'rejected': True}, {'case': 'dictionary_codec after entropy output field rejected', 'rejected': True}, {'case': 'adaptive min_bits>max_bits rejected', 'rejected': True}, {'case': 'node budget >14 rejected', 'rejected': True}].

- Serialization checks: {'deterministic': True, 'malformed_rejected': True, 'raw_bytes': 1138, 'zlib_bytes': 1118, 'sha256': 'fef949f7d5f27d9a7cf6d2ddb2c7474ce6c2af29c9108b8389540b857dc44c26'}.

### E2 — GPU anchor calibration

- fp32: eval_ms=0.0022, march_ms=0.0160, data_bytes=55296.
- fp16: eval_ms=0.0023, march_ms=0.0167, data_bytes=27648.
- int8: eval_ms=0.0025, march_ms=0.0660, data_bytes=15552.
- int4: eval_ms=0.0026, march_ms=0.0596, data_bytes=8640.

### E3 — Existing codec baselines on 25 shapes

| Method | Mean B | Zlib B | RMS | Max | Pass/25 | Topo/25 | Decode ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| existing_float32_grid_N24 | 55,568.6 | 23,242.6 | 0.0072 | 0.0265 | 24 | 22 | 0.20 |
| existing_quantized_grid_N24_b6_huffman | 10,268.4 | 6,454.0 | 0.0076 | 0.0303 | 23 | 19 | 53.04 |
| existing_quantized_grid_N24_b8_huffman | 13,684.6 | 9,898.5 | 0.0071 | 0.0244 | 25 | 22 | 69.24 |
| existing_hierarchical_grid_12_24_b8 | 13,074.6 | 10,212.2 | 0.0072 | 0.0264 | 24 | 22 | 62.14 |
| existing_block_dictionary_N24_b8 | 9,789.8 | 8,253.8 | 0.0071 | 0.0244 | 25 | 22 | 3.54 |
| existing_usir_grid_d12 | 15,573.6 | 3,000.4 | 0.0528 | 0.1746 | 11 | 18 | 1.22 |
| existing_polynomial_implicit_d4 | 1,540.1 | 800.3 | 0.0543 | 0.2200 | 3 | 12 | 0.21 |
| existing_compact_rbf_32 | 1,663.1 | 1,167.8 | 0.0548 | 0.2484 | 5 | 13 | 0.22 |
| existing_local_taylor_3x3x3_d3 | 3,981.2 | 2,249.8 | 0.0517 | 0.1939 | 7 | 14 | 0.21 |
| existing_structural_program_p2 | 423.2 | 357.1 | 0.0388 | 0.1018 | 8 | 12 | 0.60 |

Runtime: 58.8 s; specs: ['existing_float32_grid_N24', 'existing_quantized_grid_N24_b6_huffman', 'existing_quantized_grid_N24_b8_huffman', 'existing_hierarchical_grid_12_24_b8', 'existing_block_dictionary_N24_b8', 'existing_usir_grid_d12', 'existing_polynomial_implicit_d4', 'existing_compact_rbf_32', 'existing_local_taylor_3x3x3_d3', 'existing_structural_program_p2'].

### E4 — Pilot and offline neural proposal guide

- Records: 39; dev shapes: ['sphere', 'rabbit', 'aircraft_assembly', 'repeated_architecture', 'rotational_ring6', 'high_curvature_ripple']; runtime: 18.6 s; neural guide: `{"corr_test": 0.6220579263997521, "corr_train": 0.9973040845510623, "model_class": "NumPy MLPRegressor offline structural-feature scorer", "ok": true, "params": 497, "selection_gain": 1.9614199261178145, "test_oracle_topk_mean": -1.0894806505797003, "test_pred_topk_mean": -1.0894806505797003, "test_random_mean": 1.13319957386258, "test_size": 10, "train_size": 29}`.

### E5 — Main general-purpose evolution

- Budget: `{'max_candidates': 110, 'max_generations': 8, 'max_wall_sec': 80, 'max_population': 16, 'max_shape_evals': 1320, 'used_candidates': 96, 'used_generations': 8, 'used_shape_evals': 576, 'elapsed_sec': 45.334497502000886, 'peak_rss_mb': 109.171875}`; Pareto archive: 48; feasible archive: 64; novelty archive: 64; QD bins: 33; transfer seeds used: 3.

- best_by_bytes: signature `f0b32553789aa97fa647`, ops `['source_grid', 'adaptive_quantize_grid']`, bytes 3,880.83 B, RMS 0.0186, max 0.0519, feasible True.
- best_by_error: signature `2bf03705cb32e704cd5c`, ops `['source_grid', 'gpu_pack', 'residual_grid', 'entropy_codec', 'hierarchical_detail']`, bytes 22,186.50 B, RMS 0.0054, max 0.0186, feasible True.
- best_by_score: signature `f0b32553789aa97fa647`, ops `['source_grid', 'adaptive_quantize_grid']`, bytes 3,880.83 B, RMS 0.0186, max 0.0519, feasible True.

Generation trace:

| Gen | Cand | Pop | Pareto | Novelty | QD | Best feas B | Best RMS | Best score |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12 | 16 | 17 | 28 | 20 | 6,029.5 | 0.0207 | -2.0261 |
| 2 | 24 | 16 | 28 | 40 | 23 | 3,880.8 | 0.0186 | -2.4388 |
| 3 | 36 | 16 | 39 | 52 | 27 | 3,880.8 | 0.0186 | -2.4388 |
| 4 | 48 | 16 | 37 | 64 | 30 | 3,880.8 | 0.0186 | -2.4388 |
| 5 | 60 | 16 | 40 | 64 | 31 | 3,880.8 | 0.0186 | -2.4388 |
| 6 | 72 | 16 | 45 | 64 | 32 | 3,880.8 | 0.0186 | -2.4388 |
| 7 | 84 | 16 | 48 | 64 | 33 | 3,880.8 | 0.0186 | -2.4388 |
| 8 | 96 | 16 | 48 | 64 | 33 | 3,880.8 | 0.0186 | -2.4388 |

### E6 — Mathematical composition

- Summary: {'combinations': 11, 'valid': 11, 'meaningful_advantages': 3, 'hybrid_dominates_base': 2, 'hybrid_dominates_all_components': 2, 'mean_bytes_delta': 5272.887272727273, 'mean_rms_delta': -0.013888037477416031}

| Composition | Base B | Hybrid B | Base RMS | Hybrid RMS | Meaningful | Dominates base | Dominates all |
|---|---:|---:|---:|---:|:---:|:---:|:---:|
| fourier_plus_local_poly | 883.1 | 836.5 | 0.1134 | 0.0385 | True | True | True |
| primitive_plus_sparse_residual | 326.6 | 3,419.6 | 0.0447 | 0.0255 | False | False | False |
| grid_hierarchical_detail | 7,910.2 | 10,489.8 | 0.0074 | 0.0059 | False | False | False |
| poly_plus_grid_residual | 538.6 | 2,573.7 | 0.0531 | 0.0353 | False | False | False |
| structural_plus_adaptive_grid | 375.9 | 9,935.5 | 0.0325 | 0.0421 | False | False | False |
| quantized_grid_plus_dictionary | 7,910.2 | 15,861.3 | 0.0074 | 0.0074 | False | False | False |
| poly_quant_plus_residual | 547.0 | 2,565.8 | 0.0572 | 0.0351 | False | False | False |
| double_residual_fourier | 3,044.1 | 2,885.0 | 0.0299 | 0.0155 | True | True | True |
| primitive_grid_gpu_fp16 | 326.6 | 21,965.6 | 0.0447 | 0.0519 | False | False | False |
| rbf_sparse_plus_hierarchical | 621.6 | 9,145.3 | 0.0824 | 0.0127 | True | False | False |
| blend_poly_fourier | 538.6 | 1,346.1 | 0.0531 | 0.1033 | False | False | False |

### E7 — Geometry-conditioned specialized evolution

| Domain | Train shapes | Held-out shapes | Winner B | Winner RMS | Winner ops | Held-out B | Held-out RMS | Held-out feasible |
|---|---|---|---:|---:|---|---:|---:|:---:|
| primitives | sphere, torus, composite_smooth_union | rounded_box, capsule, cone, nested_shell | 344.3 | 0.0147 | source_structural | 362.0 | 0.0351 | False |
| organic_scanned_vegetation | rabbit, procedural_tree | humanoid_figure | 8,951.5 | 0.0138 | source_grid, quantize_grid, quantize_grid | 8,956.0 | 0.0098 | True |
| mechanical_aircraft | aircraft_assembly, mechanical_assembly | mixed_smooth_sharp, hollow_shell | 4,367.5 | 0.0123 | source_grid, adaptive_quantize_grid, local_residual_poly | 4,364.5 | 0.0085 | True |
| repeated_symmetric | rotational_ring6, grid_2x3_spheres | linear_repeated_spheres, radial_spokes6, bilateral_symmetric | 3,989.0 | 0.0145 | source_grid, adaptive_quantize_grid | 3,991.7 | 0.0303 | False |
| adversarial_high_frequency | high_curvature_ripple, adversarial_rock | near_symmetric_asymmetric, deformed_repeated | 928.5 | 0.0220 | source_poly, local_residual_poly | 930.5 | 0.0271 | False |

### E8 — Automated hypothesis generation and testing

- Summary: {'total_proposed': 8, 'tested': 8, 'supported': 1, 'rejected': 7, 'follow_up': 3}; follow-up count: 3.

| ID | Tag | Priority | Status | Experiment | Criteria | Observed bytes frac / RMS delta |
|---|---|---:|---|---|---|---|
| GE-H04 | huffman_vs_zlib_small_models | 0.971 | rejected | GE-EXP-H01 | {'bytes_delta': 107.0, 'rms_delta': 0.0} | 0.224 / 0.0000 |
| GE-H03 | dictionary_coding_repeated_arch | 0.867 | rejected | GE-EXP-H02 | {'bytes_fraction': 2.9527291721076, 'rms_delta': 0.0} | 2.953 / 0.0000 |
| GE-H01 | hierarchical_detail_on_hard_domain | 0.860 | rejected | GE-EXP-H03 | {'rms_reduction_fraction': 0.4788722374757235, 'bytes_ratio': 2.2115002483854944, 'feasible_gain': 0} | 1.212 / -0.0095 |
| GE-H07 | adaptive_quantization_low_bits | 0.800 | rejected | GE-EXP-H04 | {'bytes_ratio': 1.065453651340054, 'rms_delta': 0.0006059855398599864, 'pareto_dominates': False} | 0.065 / 0.0006 |
| GE-H08 | hybrid_blend_composition | 0.750 | rejected | GE-EXP-H05 | {'bytes_ratio': 2.5069637883008355, 'rms_delta': 0.02167238341885342} | 1.507 / 0.0217 |
| GE-H02 | local_residual_poly_on_mechanical | 0.745 | supported | GE-EXP-H06 | {'rms_delta': -0.0886423594868249, 'normal_delta_deg': 6.616588975460903, 'topology_delta': 0.0, 'feasible_gain': 0} | -0.720 / -0.0886 |
| GE-H05 | gpu_layout_tradeoff | 0.667 | rejected | GE-EXP-H07 | {'bytes_ratio': 1.3145294680943675, 'gpu_surrogate_delta': -0.017875199999999994, 'rms_delta': -1.6344704556706113e-05} | 0.315 / -0.0000 |
| GE-H06 | procedural_sparse_residual_organic | 0.646 | rejected | GE-EXP-H08 | {'rms_delta': -0.009979001774055338, 'bytes_ratio': 10.799483648881239, 'feasible_gain': 0} | 9.799 / -0.0100 |

### E9 — Counterexample-guided refinement

- Shapes: ['rabbit', 'aircraft_assembly', 'high_curvature_ripple', 'repeated_architecture']; initial: `{'signature': 'df2e2e61e4db5efce1d0', 'bytes': 793.25, 'surface_rms': 0.04481897503608982, 'feasible': False, 'violation': 6.285312668676462, 'failure_modes': ['geometric_rms', 'geometric_max', 'sign_mismatch']}`; CEGIS final: signature `9e2b4c056ba868bcf4e1`, bytes 5,613.25, RMS 0.0193, feasible True, violation 0.0000; random final: signature `90beb36f7ba7980a614b`, bytes 13,342.25, RMS 0.0071, feasible True.
- Improvement: `{'rms_reduction': 0.02551226266546022, 'violation_reduction': 6.285312668676462, 'feasible_gain': 1, 'random_rms_reduction': 0.03773291868483159, 'cegis_better_than_random': True}`.

### E10 — Cross-domain knowledge transfer

- Source shapes: ['sphere', 'aircraft_assembly', 'repeated_architecture']; targets: ['organic_scanned_vegetation', 'repeated_symmetric']; templates: 24.

| Domain | No-transfer B / RMS / feasible | With-transfer B / RMS / feasible | Transfer seeds used |
|---|---|---|---:|
| organic_scanned_vegetation | 5,285.0 / 0.0176 / True | 11,694.5 / 0.0130 / True | 5 |
| repeated_symmetric | 761.0 / 0.0237 / True | 1,051.5 / 0.0152 / True | 5 |

### E11 — Controlled ablation studies

| Variant | Candidates | Wall s | Pareto | Novelty | QD | Common B | Common RMS | Feasible | Ops |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| full_all_mechanisms | 26 | 4.7 | 22 | 38 | 17 | 3,880.8 | 0.0186 | True | source_grid, adaptive_quantize_grid |
| no_novelty_search | 22 | 6.3 | 15 | 0 | 17 | 3,880.8 | 0.0186 | True | source_grid, adaptive_quantize_grid |
| no_knowledge_transfer | 23 | 1.6 | 21 | 38 | 24 | 5,145.2 | 0.0147 | True | source_primitive, residual_grid |
| no_mathematical_composition | 18 | 3.9 | 24 | 38 | 19 | 3,880.8 | 0.0186 | True | source_grid, adaptive_quantize_grid |
| no_counterexample_guidance | 24 | 2.4 | 20 | 38 | 18 | 3,880.8 | 0.0186 | True | source_grid, adaptive_quantize_grid |
| no_neural_proposals | 22 | 7.8 | 21 | 38 | 19 | 3,880.8 | 0.0186 | True | source_grid, adaptive_quantize_grid |
| single_object_fit | 38 | 0.4 | 18 | 38 | 29 | 366.8 | 0.0377 | False | source_structural |
| single_objective_bytes | 14 | 5.3 | 20 | 0 | 22 | 3,880.8 | 0.0186 | True | source_grid, adaptive_quantize_grid |
| adaptive_resource_budget | 46 | 4.7 | 19 | 30 | 21 | 3,880.8 | 0.0186 | True | source_grid, adaptive_quantize_grid |
| random_search | 33 | 2.8 | 15 | 0 | 33 | 2,862.5 | 0.0188 | True | source_grid, gpu_pack |

### E12 — Final 25-shape benchmark and actual Vulkan checks

| Algorithm | Kind | Signature | Ops | Bytes | Zlib B | RMS | Max | Sign | Pass/25 | Topo/25 | Decode ms | Memory B | Complexity |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| evolved_general_best_bytes | evolved | f0b32553789aa97fa647 | source_grid, adaptive_quantize_grid | 3,959.4 | 2,499.4 | 0.0226 | 0.5453 | 0.0111 | 20 | 18 | 0.70 | 49,152 | 1.70 |
| evolved_general_best_error | evolved_hybrid | 2bf03705cb32e704cd5c | source_grid, gpu_pack, residual_grid, entropy_codec, hierarchical_detail | 22,355.8 | 16,752.2 | 0.0060 | 0.1340 | 0.0000 | 22 | 20 | 30.10 | 241,920 | 7.58 |
| evolved_general_pareto_1 | evolved_hybrid | 266d1437d8cc15a03ff7 | source_rbf, hierarchical_detail, residual_sparse, entropy_codec | 4,936.8 | 4,947.8 | 0.0148 | 0.2578 | 0.0045 | 21 | 18 | 0.61 | 88,584 | 7.84 |
| evolved_general_pareto_2 | evolved_hybrid | 96b8e7c0697c59b2aaca | source_rbf, hierarchical_detail, residual_grid | 5,984.6 | 5,572.0 | 0.0196 | 0.3273 | 0.0068 | 19 | 17 | 0.83 | 61,960 | 7.89 |
| evolved_specialized_primitives | evolved | b843f381825d1b4c3b4d | source_structural | 375.9 | 324.4 | 0.0326 | 0.2461 | 0.0576 | 10 | 14 | 0.10 | 437 | 3.45 |
| evolved_specialized_organic_scanned_vegetation | evolved | 682f197f02738e0c4ec1 | source_grid, quantize_grid, quantize_grid | 8,955.6 | 3,766.1 | 0.0082 | 0.1248 | 0.0002 | 23 | 21 | 1.23 | 165,888 | 1.49 |
| evolved_specialized_mechanical_aircraft | evolved_hybrid | 2ce98d637e7a447d6f0a | source_grid, adaptive_quantize_grid, local_residual_poly | 4,336.4 | 2,746.5 | 0.0100 | 0.1572 | 0.0009 | 20 | 16 | 0.74 | 49,792 | 3.30 |
| evolved_specialized_adversarial_high_frequency | evolved_hybrid | 303470134ce052b978ea | source_poly, local_residual_poly | 924.3 | 603.4 | 0.0357 | 0.4139 | 0.0406 | 5 | 12 | 0.07 | 768 | 3.29 |
| evolved_hybrid_fourier_plus_local_poly | evolved_hybrid | abe174a6e2ecf50e9af5 | source_fourier, local_residual_poly, entropy_codec | 836.5 | 836.3 | 0.0454 | 0.6439 | 0.0654 | 4 | 2 | 0.11 | 840 | 3.96 |
| evolved_hybrid_double_residual_fourier | evolved_hybrid | 1837a961e71508739ac2 | source_fourier, residual_grid, local_residual_poly, entropy_codec | 2,885.0 | 2,896.0 | 0.0158 | 0.6382 | 0.0053 | 18 | 18 | 0.26 | 21,576 | 5.80 |
| evolved_hypothesis_local_residual_poly_on_mechanical | evolved_hybrid | 27429eee3ce2d9b410c2 | source_poly, local_residual_poly, entropy_codec | 717.2 | 710.4 | 0.0357 | 0.4139 | 0.0406 | 5 | 12 | 0.09 | 768 | 3.59 |
| existing_float32_grid_N24 | existing_codec_baseline | - | - | 55,568.6 | 23,242.6 | 0.0072 | 0.0886 | 0.0001 | 24 | 22 | 0.20 | 0 | 0.00 |
| existing_quantized_grid_N24_b6_huffman | existing_codec_baseline | - | - | 10,268.4 | 6,454.0 | 0.0076 | 0.1403 | 0.0005 | 23 | 19 | 53.04 | 0 | 0.00 |
| existing_quantized_grid_N24_b8_huffman | existing_codec_baseline | - | - | 13,684.6 | 9,898.5 | 0.0071 | 0.0874 | 0.0001 | 25 | 22 | 69.24 | 0 | 0.00 |
| existing_hierarchical_grid_12_24_b8 | existing_codec_baseline | - | - | 13,074.6 | 10,212.2 | 0.0072 | 0.0884 | 0.0001 | 24 | 22 | 62.14 | 0 | 0.00 |
| existing_block_dictionary_N24_b8 | existing_codec_baseline | - | - | 9,789.8 | 8,253.8 | 0.0071 | 0.0874 | 0.0001 | 25 | 22 | 3.54 | 0 | 0.00 |
| existing_usir_grid_d12 | existing_codec_baseline | - | - | 15,573.6 | 3,000.4 | 0.0528 | 0.6142 | 0.0254 | 11 | 18 | 1.22 | 0 | 0.00 |
| existing_polynomial_implicit_d4 | existing_codec_baseline | - | - | 1,540.1 | 800.3 | 0.0543 | 0.5718 | 0.0662 | 3 | 12 | 0.21 | 0 | 0.00 |
| existing_compact_rbf_32 | existing_codec_baseline | - | - | 1,663.1 | 1,167.8 | 0.0548 | 0.6619 | 0.0676 | 5 | 13 | 0.22 | 0 | 0.00 |
| existing_local_taylor_3x3x3_d3 | existing_codec_baseline | - | - | 3,981.2 | 2,249.8 | 0.0517 | 0.6277 | 0.0481 | 7 | 14 | 0.21 | 0 | 0.00 |
| existing_structural_program_p2 | existing_codec_baseline | - | - | 423.2 | 357.1 | 0.0388 | 0.2570 | 0.0732 | 8 | 12 | 0.60 | 0 | 0.00 |

Actual Vulkan GPU summary (48x36, 3 shapes per algorithm):

| Finalist | Shapes | Mean eval ms | Mean march ms | Max CPU/GPU diff | Min hit IoU |
|---|---:|---:|---:|---:|---:|
| evolved_general_best_bytes | 3 | 0.0089 | 0.0413 | 0.00000008 | 1.0000 |
| evolved_specialized_primitives | 3 | 0.0067 | 0.0158 | 0.00000007 | 1.0000 |
| evolved_general_pareto_1 | 3 | 0.0132 | 0.1308 | 0.00000012 | 1.0000 |
| evolved_specialized_organic_scanned_vegetation | 3 | 0.0085 | 0.0512 | 0.00000014 | 1.0000 |
| evolved_general_best_error | 3 | 0.0107 | 0.0788 | 0.00000013 | 1.0000 |
| evolved_specialized_mechanical_aircraft | 3 | 0.0085 | 0.0764 | 0.00000010 | 1.0000 |
| evolved_general_pareto_2 | 3 | 0.0098 | 0.1152 | 0.00000013 | 1.0000 |

### E13 — GPU surrogate calibration

- Surrogate/actual correlation: 0.2926 over 21 pairs; anchors: `{'fp32': {'eval_ok': True, 'march_ok': True, 'data_bytes': 55296, 'eval_ms': 0.00224, 'march_ms': 0.016}, 'fp16': {'eval_ok': True, 'march_ok': True, 'data_bytes': 27648, 'eval_ms': 0.00232, 'march_ms': 0.01668}, 'int8': {'eval_ok': True, 'march_ok': True, 'data_bytes': 15552, 'eval_ms': 0.00248, 'march_ms': 0.066}, 'int4': {'eval_ok': True, 'march_ok': True, 'data_bytes': 8640, 'eval_ms': 0.00256, 'march_ms': 0.05964}}`.

### E14 — Strict human-reviewed promotion gate

| Algorithm | Passed | Total | Status | Human approved | Production integration | Failed checks |
|---|---:|---:|---|---:|---:|---|
| evolved_general_best_bytes | 13 | 15 | blocked_automated_checks_failed | False | False | geometric_error_validation_val: 3 val shapes mean RMS 0.0237, max detail error 0.1326 (limits 0.025/0.09); topology_validation: val exact 1/3, test exact 4/4 (strict all-shape topology check) |
| evolved_general_best_error | 14 | 15 | blocked_automated_checks_failed | False | False | topology_validation: val exact 2/3, test exact 4/4 (strict all-shape topology check) |
| gate_reference_candidate_not_promoted | 15 | 15 | pending_human_review | False | False | none |

### E15 — Reusable algorithm library and knowledge archive

- Library: `{'path': '/home/hdlrocha/sdf-compression/tools/report_prototypes/geometry_evolution/algorithm_library.json', 'algorithm_count': 11, 'bytes': 15488}`; verification: `{'reloaded': 11, 'signatures_match': True}`; archive counts: `{'successful': 67, 'failed': 5, 'failure_conditions': 11}`; transfer templates: 24; production context: `{'separate_production_protocol': 'sdfc compare rabbit.obj (NOT merged into the 25-shape algorithmic evolution benchmark)', 'algorithm_count': 25, 'smallest_core_bytes_algorithm': 'analytical', 'smallest_core_bytes': 2546}`.

## Figures

- [`docs/report/figures/prototypes/geometry_evolution_overview.png`](../../../docs/report/figures/prototypes/geometry_evolution_overview.png) — Final benchmark: complete bytes versus test surface RMS and target/topology coverage for evolved finalists.
- [`docs/report/figures/prototypes/geometry_evolution_dataset.png`](../../../docs/report/figures/prototypes/geometry_evolution_dataset.png) — Deterministic 25-shape evolution dataset by geometry domain and train/held-out partition.
- [`docs/report/figures/prototypes/geometry_evolution_architecture.png`](../../../docs/report/figures/prototypes/geometry_evolution_architecture.png) — Typed operation vocabulary (19 contracts across source/transform/composition kinds) and evolved program DAG.
- [`docs/report/figures/prototypes/geometry_evolution_search_trace.png`](../../../docs/report/figures/prototypes/geometry_evolution_search_trace.png) — General evolution trace: evaluated candidates, Pareto/novelty/QD archives, best feasible bytes and score.
- [`docs/report/figures/prototypes/geometry_evolution_pareto.png`](../../../docs/report/figures/prototypes/geometry_evolution_pareto.png) — Main evolution Pareto and feasible archives with benchmarked finalists and the RMS target.
- [`docs/report/figures/prototypes/geometry_evolution_gpu_anchors.png`](../../../docs/report/figures/prototypes/geometry_evolution_gpu_anchors.png) — Actual Vulkan anchor calibration by grid format and GPU surrogate versus actual Vulkan evaluation time.
- [`docs/report/figures/prototypes/geometry_evolution_specialization.png`](../../../docs/report/figures/prototypes/geometry_evolution_specialization.png) — Geometry-conditioned winners: train-domain versus held-out domain RMS and storage.
- [`docs/report/figures/prototypes/geometry_evolution_composition.png`](../../../docs/report/figures/prototypes/geometry_evolution_composition.png) — Mathematical composition: hybrid byte/RMS interaction effects and component comparisons.
- [`docs/report/figures/prototypes/geometry_evolution_hypotheses.png`](../../../docs/report/figures/prototypes/geometry_evolution_hypotheses.png) — Generated hypotheses, priorities and verdicts with measured byte/RMS deltas.
- [`docs/report/figures/prototypes/geometry_evolution_cegis.png`](../../../docs/report/figures/prototypes/geometry_evolution_cegis.png) — Counterexample-guided refinement versus random mutation over refinement steps.
- [`docs/report/figures/prototypes/geometry_evolution_transfer.png`](../../../docs/report/figures/prototypes/geometry_evolution_transfer.png) — Cross-domain transfer experiment with and without transferred templates.
- [`docs/report/figures/prototypes/geometry_evolution_ablations.png`](../../../docs/report/figures/prototypes/geometry_evolution_ablations.png) — Controlled sparse-ablation variants: common-validation bytes/RMS and search/archive usage.
- [`docs/report/figures/prototypes/geometry_evolution_benchmark_domains.png`](../../../docs/report/figures/prototypes/geometry_evolution_benchmark_domains.png) — Evolved finalist test RMS by geometry domain and domain storage versus the best existing baseline.
- [`docs/report/figures/prototypes/geometry_evolution_knowledge_library.png`](../../../docs/report/figures/prototypes/geometry_evolution_knowledge_library.png) — Knowledge-archive counts, reusable algorithm library and operation reuse across benchmarked finalists.
- [`docs/report/figures/prototypes/geometry_evolution_promotion_gate.png`](../../../docs/report/figures/prototypes/geometry_evolution_promotion_gate.png) — Strict automated promotion-gate checks for gated candidates; passing still yields pending human review.

## Limitations and recommendations

- The benchmark is a deterministic 25-shape closed-form protocol; evolved algorithms are shape-agnostic pipelines fitted per shape on training samples, not production codecs or geometry-general theorems.
- Evolution search uses a constrained six-objective proxy with fast sampled validation metrics; full topology/normal/curvature/test metrics are measured for finalists in the benchmark, not for every evolved candidate.
- GPU search-time cost is a calibrated surrogate (actual Vulkan anchor measurements); actual Vulkan execution is measured for finalist subsets and promotion checks, not every search candidate.
- Type guarantees are structural contracts and empirical checks, not formal proofs of zero-set/distance/topology preservation for arbitrary inputs.
- Hypotheses are generated from limited benchmark/archive statistics and priority scores are heuristic expected-information-gain/cost estimates.
- Neural proposals are an offline NumPy MLP trained on finite pilot evaluations; no neural weights or inference exist in serialized algorithms or production runtime.
- Production promotion is deliberately blocked: all candidates require explicit human review; automated checks alone never promote or modify production codecs/.sdfc assets.
- Single-machine timings vary with load; multi-algorithm comparisons use identical test splits/metrics and complete serialized containers.

### Recommendations

- Use typed operation graphs with explicit semantics and feasibility constraints; treat hybrid composition and residual corrections as empirical candidates, not assumed improvements.
- Maintain Pareto, novelty and quality-diversity archives alongside scalar bests to preserve structurally different algorithms for later combination/transfer.
- Invest in counterexample diagnostics and targeted corrections: CEGIS improved failing candidates more consistently than random mutation on the tested failure cases.
- Keep GPU execution and storage in the multiobjective loop; surrogate ranking is useful but final comparisons and promotion gates must run actual Vulkan checks.
- Use cross-domain transfer selectively: transferred successful structures can seed promising search regions, but target-domain evaluation remains mandatory.
- Preserve a reusable validated algorithm library and strict human-approved promotion gate; never wire autonomous evolution into production compression or rendering.

## Production and prior-artifact integrity

- Production inventory SHA-256: `b9a7c03822460a015ef46c029a0b038c04fe8b4073187aa8b12979138c03c9c5` (162 files), unchanged before/after: True.
- No production codec, shader, runtime, `.sdfc` asset or prior Prompt 09–15 artifact is modified.
- Dependencies: Python 3.12, NumPy, Matplotlib, existing `glslc`/`spirv-val`/Vulkan runner; no new third-party packages.

