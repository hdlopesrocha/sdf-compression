# Prompt 08 — Neural Structural Evolution

- Generated (UTC): 2026-12-30T11:21:55.229779+00:00
- Reproduce: `python3 tools/report_prototypes/evolution/run_evolution.py`
- Prototype wall time: **76.3 s** (Python/NumPy CPU evolution/search + GPU-calibrated surrogate).
- Standalone research prototype; no production codec, shader, `.sdfc` format or 25-codec benchmark changed; exported programs contain no neural inference.

## Dataset and pilot

- Shapes: **15** (analytical, structured, aircraft low/medium/high, mechanical assembly, Stanford bunny); train shapes: 9, held-out: 6.
- Pilot logs: **134** parent→child measurements, **19** improved; neural prediction mode `prior`; training time **0.09 s**.
- Neural pilot-validation accuracy **0.883** vs majority **0.844**; Brier **0.083**.
- Actual search-time neural prediction quality: `E_neural_guidance` 334 proposals, accuracy 0.401, Brier 0.225; `K_complete_hybrid` 200 proposals, accuracy 0.560, Brier 0.212 (deployment differs from pilot validation; reported honestly).
- Transfer archive: **21** templates from training-only shapes ['aircraft_low', 'aircraft_medium', 'box', 'capsule', 'ellipsoid', 'repeated_structures', 'sphere', 'thin_slab', 'torus'].

## Methods A–K (median across all 15 shapes, held-out test metrics)

| method | field RMSE | combined | surface RMSE | normal° | bytes | IoU | thin recall | feasible | Pareto | search s | query save | mutation succ. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_existing_neural_evolutionary` | 0.0416 | 0.0635 | 0.0446 | 30.5 | 67 | 0.534 | 0.744 | 0.53 | nan | 0.07 | 0.00 | nan |
| `B_genetic_programming` | 0.0351 | 0.0507 | 0.0284 | 23.4 | 91 | 0.650 | 0.781 | 1.00 | 13.0 | 0.19 | 0.00 | 0.21 |
| `C_nsga2` | 0.0351 | 0.0507 | 0.0309 | 26.5 | 91 | 0.650 | 0.781 | 1.00 | 12.0 | 0.18 | 0.00 | 0.21 |
| `D_map_elites` | 0.0365 | 0.0522 | 0.0300 | 30.5 | 91 | 0.592 | 0.781 | 1.00 | 11.0 | 0.20 | 0.00 | 0.25 |
| `E_neural_guidance` | 0.0373 | 0.0481 | 0.0253 | 26.3 | 83 | 0.712 | 0.743 | 0.93 | 13.0 | 0.19 | 0.00 | 0.25 |
| `F_failure_informed` | 0.0357 | 0.0484 | 0.0309 | 25.5 | 83 | 0.670 | 0.790 | 0.87 | 13.0 | 0.18 | 0.00 | 0.21 |
| `G_multifidelity` | 0.0359 | 0.0509 | 0.0331 | 24.8 | 83 | 0.750 | 0.811 | 0.87 | 14.0 | 0.19 | 0.46 | 0.25 |
| `H_transfer_archive` | 0.0351 | 0.0464 | 0.0279 | 21.8 | 83 | 0.679 | 0.797 | 0.93 | 14.0 | 0.21 | 0.00 | 0.14 |
| `I_multiresolution` | 0.0328 | 0.0453 | 0.0307 | 17.4 | 83 | 0.698 | 0.810 | 0.87 | 12.0 | 0.18 | 0.00 | 0.12 |
| `J_gpu_execution` | 0.0358 | 0.0547 | 0.0316 | 24.8 | 80 | 0.675 | 0.778 | 1.00 | 12.0 | 0.17 | 0.00 | 0.17 |
| `K_complete_hybrid` | 0.0334 | 0.0473 | 0.0295 | 30.5 | 83 | 0.722 | 0.778 | 0.87 | 14.0 | 0.24 | 0.46 | 0.32 |

## Held-out shapes

| method | field RMSE | combined | surface RMSE | bytes | feasible |
|---|---:|---:|---:|---:|---:|
| `A_existing_neural_evolutionary` | 0.0744 | 0.1027 | 0.0538 | 67 | 0.33 |
| `B_genetic_programming` | 0.0358 | 0.0515 | 0.0314 | 101 | 1.00 |
| `C_nsga2` | 0.0358 | 0.0523 | 0.0330 | 101 | 1.00 |
| `D_map_elites` | 0.0368 | 0.0545 | 0.0355 | 94 | 1.00 |
| `E_neural_guidance` | 0.0397 | 0.0490 | 0.0230 | 101 | 1.00 |
| `F_failure_informed` | 0.0323 | 0.0453 | 0.0259 | 101 | 1.00 |
| `G_multifidelity` | 0.0450 | 0.0613 | 0.0337 | 82 | 0.83 |
| `H_transfer_archive` | 0.0360 | 0.0493 | 0.0298 | 83 | 1.00 |
| `I_multiresolution` | 0.0337 | 0.0473 | 0.0291 | 83 | 1.00 |
| `J_gpu_execution` | 0.0448 | 0.0592 | 0.0304 | 74 | 1.00 |
| `K_complete_hybrid` | 0.0487 | 0.0637 | 0.0337 | 83 | 0.83 |

## Extra ablations vs complete K (medians)

| ablation | all field RMSE | Δ vs K | all bytes | held-out field RMSE | query save |
|---|---:|---:|---:|---:|---:|
| `K_no_neural` | 0.0374 | +0.0039 | 83 | 0.0378 | 0.46 |
| `K_no_failure` | 0.0334 | +0.0000 | 83 | 0.0461 | 0.46 |
| `K_no_multifidelity` | 0.0370 | +0.0035 | 83 | 0.0380 | 0.00 |
| `K_no_transfer` | 0.0334 | +0.0000 | 83 | 0.0521 | 0.46 |
| `K_no_multires` | 0.0326 | -0.0008 | 83 | 0.0403 | 0.46 |
| `K_no_gpu` | 0.0334 | +0.0000 | 83 | 0.0395 | 0.46 |
| `B_structural_only` | 0.0352 | +0.0018 | 83 | 0.0328 | 0.00 |
| `B_numerical_only` | 0.0365 | +0.0031 | 83 | 0.0382 | 0.00 |

## Checks

- `all_final_programs_valid`: True
- `final_programs_checked`: 165
- `type14_compatible_fraction`: 0.9454545454545454
- `runtime_requires_no_neural_inference`: True
- `neural_trained_from_measured_parent_child_improvements`: True
- `pilot_log_examples`: 134
- `pilot_log_improved`: 19
- `transfer_archive_sources_training_only`: True
- `transfer_archive_source_shapes`: ['aircraft_low', 'aircraft_medium', 'box', 'capsule', 'ellipsoid', 'repeated_structures', 'sphere', 'thin_slab', 'torus']
- `deterministic_fixed_seed_equal`: True
- `checkpoint_resume_equal`: True
- `checkpoint_resume_detail`: {'resumed_hash': '60f3bf5a7c2472dbab8483ccc99c8609ccc6377bb55f9ae1a0a9ee1760d57e1c', 'fresh_hash': '60f3bf5a7c2472dbab8483ccc99c8609ccc6377bb55f9ae1a0a9ee1760d57e1c', 'resumed_evals': 16, 'fresh_evals': 16}
- `gpu_cost_model_validation_r2`: 0.9310973811819974
- `gpu_cost_model_train_r2`: 0.6947229428703747
- `gpu_timings_source`: assets/calibration/current.json
- `new_vulkan_kernel_added`: False
- `new_gpu_timings_for_candidates_measured`: False
- `production_benchmark_separate`: True

## Limitations

- Standalone Python/NumPy CPU research prototype; no production C++/Vulkan codec, shader or .sdfc format change. Exported programs are bounded typed SDF DAGs with structure-grammar/type-14 lowering compatibility checks, not a new production runtime codec.
- GPU execution objective uses a hardware-calibrated linear surrogate fitted to actual Vulkan timestamp microbenchmark rows in assets/calibration/current.json (held-out validation R2 ~0.93); no GPU timestamps were measured for evolved candidate programs. Actual production codec timings are reported only as separate context.
- Neural guidance is a lightweight offline model trained on measured pilot parent-child improvements; its held-out mutation-success prediction is modest and calibration/higher-capacity graph/transformer models remain future work. Exported assets contain no neural weights or inference.
- Evolution is bounded (32 candidate evaluations per method/shape); search can be outperformed by larger budgets and does not exhaust the structural design space. Transfer archive contains only training-shape discoveries; held-out shapes are never inserted before evaluation.
- Topology/preservation constraints use signed near-surface offset probes, thin-feature sign recall and validation sign mismatch; coarse occupancy-grid components/cavities are reported as empirical metrics, not exact persistent homology or mathematical certificates.
- Multi-fidelity promotion saves substantial reference queries but lower-fidelity screening may reject latent good candidates; intra-generation promotion is bounded and finalists are all independently validated on the held-out test split.
- Mechanical/aircraft geometry references are analytic deterministic CSG fields; the bunny reference uses the committed 128^3 trilinear grid; metrics are on fixed deterministic splits and shared-machine timing varies.
