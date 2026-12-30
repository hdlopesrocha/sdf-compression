# Autonomous SDF Research & Compression Intelligence — Results (Prompt 11)

Isolated research framework prototype. No production codec, shader, runtime or `.sdfc` asset was modified.

## Environment and protocol

- CPU: AMD Ryzen 9 6900HX with Radeon Graphics; GPU target: AMD Radeon Graphics (RADV REMBRANDT)
- Source commit: `17f6d0eb52277d73f6716c6f162b0a709b0a5061`
- Dataset: 12 shapes (8 development/train, 4 held-out), hash `b5d7b0ca8b63b5a5…`
- Shared search budget: 8 candidate evaluations per shape; dataset split points: train/val/test; held-out reservations respected.
- Total prototype runtime: 69.4 s

## Algorithm catalogue

- 46 entries: 25 production codecs + 21 research prototypes.
- Shared components inventoried: 19.
- Provenance classes: measured, theoretical, documented, unverified (see catalogue JSON).

## Required research experiments

| Experiment | Status | Search evals | Wall (s) | Mean test max error | Mean test bytes | Feasible frac | Topology exact |
|---|---|---:|---:|---:|---:|---:|---:|
| Manual algorithm selection | success | 8 | 0.19 | 0.01188 | 3008 | 0.75 | 0.75 |
| Automated parameter optimization | success | 64 | 6.78 | 0.03306 | 33145 | 0.25 | 0.75 |
| Evolutionary algorithm discovery | success | 64 | 3.76 | 0.02920 | 3732 | 0.62 | 0.62 |
| Grammar-based program synthesis | success | 64 | 6.99 | 0.01361 | 4821 | 0.75 | 0.88 |
| Neural-guided candidate generation | success | 64 | 4.51 | 0.02798 | 5278 | 0.50 | 0.75 |
| Hybrid algorithm composition | success | 62 | 0.62 | 0.00880 | 2086 | 0.88 | 0.88 |
| Failure-informed search | success | 64 | 7.48 | 0.02043 | 13141 | 0.75 | 0.88 |
| Cross-geometry transfer | success | 80 | 5.17 | 0.03811 | 6456 | 1.00 | n/a |
| Multi-objective Pareto search | success | 64 | 2.93 | 0.01863 | 2651 | 0.75 | 0.88 |
| Combined autonomous research pipeline | success | 64 | 3.45 | 0.00732 | 2479 | 0.88 | 0.88 |

## Hypotheses (measured status)

- **H1 symbol_dictionary_plus_quadratic_region_residual** — status `inconclusive`, feasible 2/8, improved vs manual on 0 shape(s).
- **H2 wavelet_plus_region_residual** — status `inconclusive`, feasible 3/8, improved vs manual on 1 shape(s).
- **H3 tensor_train_plus_region_residual** — status `inconclusive`, feasible 2/8, improved vs manual on 0 shape(s).
- **H4 grid_plus_symbol_residual** — status `supported_on_subset`, feasible 4/8, improved vs manual on 1 shape(s).
- **H5 rbf_plus_region_residual** — status `inconclusive`, feasible 1/8, improved vs manual on 0 shape(s).
- **H6 symbol_plus_grid_residual** — status `inconclusive`, feasible 1/8, improved vs manual on 0 shape(s).
- **H7 wavelet_plus_symbol_residual** — status `supported_on_subset`, feasible 6/8, improved vs manual on 1 shape(s).
- **H8 compiler_structural_factoring_for_analytic_csg** — status `inconclusive`, feasible 6/8, improved vs manual on 0 shape(s).

## Cross-geometry transfer

- Held-out mean test field max: transfer 0.038113045035022004, nearest-shape baseline 0.04055135540526044, manual 0.03896954153072406, portfolio oracle 0.027702190746385767, cold search 0.028535747887738827.
- Held-out mean zlib bytes: transfer 6456.5, nearest 11373.25, manual 8008.0, oracle 9590.75.
- Transfer feasibility 1.0; oracle gap 0.010410854288636237; LOO top-1 oracle matches 1/8.

## Actual Vulkan validation

- Validated finalists: 10/10; actual GPU eval mean 223.28846149999998 ns/pt; march 0.31832099999999997 ms (96x72); max CPU/GPU diff 1.1451780246307663e-07.

## Production promotion gate

- Statuses: {"combined_pipeline_finalist": "pending_review", "exact_analytic_control": "pending_review", "hybrid_hypothesis_H2": "pending_review", "negative_control_incompatible_candidate": "rejected"}; production inventory unchanged: True.
- Review required: True; no candidate was self-approved; no production file modified.

## Checkpoint / reproducibility / safety checks

- **catalogue_populated_from_actual_repo:** True
- **dataset_12_shapes_train8_heldout4:** True
- **dataset_deterministic_hash_matches_schema:** True
- **all_required_experiments_archived:** True
- **hybrid_compositions_tested:** True
- **failures_recorded_and_classified:** True
- **resource_limits_enforced_in_specs:** True
- **checkpoint_cancel_resume:** True
- **reproducibility_repeat_equal:** True
- **actual_gpu_validation_present:** True
- **gpu_cpu_consistency:** True
- **promotion_requires_review_and_production_unchanged:** True
- **promotion_negative_control_rejected:** True
- **archive_integrity:** True
- **production_inventory_unchanged:** True

## Figures

![Controlled 12-shape dataset: 14 geometric descriptors per shape, split/category distribution and validation point budget; held-out shapes are reserved for transfer/final verification.](../../../docs/report/figures/prototypes/autonomous_research_dataset.png)

*Controlled 12-shape dataset: 14 geometric descriptors per shape, split/category distribution and validation point budget; held-out shapes are reserved for transfer/final verification.*

![Knowledge catalogue: 46 actual entries (25 production codecs + 21 prior prototypes), provenance classes, shared components/overlap groups and unexplored composition space derived from the repository audit.](../../../docs/report/figures/prototypes/autonomous_research_catalogue.png)

*Knowledge catalogue: 46 actual entries (25 production codecs + 21 prior prototypes), provenance classes, shared components/overlap groups and unexplored composition space derived from the repository audit.*

![Same-experiment comparison of the nine required discovery strategies on eight development shapes: test error, serialized size, feasibility/topology satisfaction and CPU evaluation cost.](../../../docs/report/figures/prototypes/autonomous_research_strategy_comparison.png)

*Same-experiment comparison of the nine required discovery strategies on eight development shapes: test error, serialized size, feasibility/topology satisfaction and CPU evaluation cost.*

![Anytime validation trace, wall/logical compute and logical-vs-physical evaluation counts for each strategy under the matched search budget and shared evaluation cache.](../../../docs/report/figures/prototypes/autonomous_research_search_efficiency.png)

*Anytime validation trace, wall/logical compute and logical-vs-physical evaluation counts for each strategy under the matched search budget and shared evaluation cache.*

![Error-versus-bytes Pareto fronts from all unique measured candidates on four representative development shapes; green = feasible, red x = failed constraints, star = manual baseline.](../../../docs/report/figures/prototypes/autonomous_research_pareto.png)

*Error-versus-bytes Pareto fronts from all unique measured candidates on four representative development shapes; green = feasible, red x = failed constraints, star = manual baseline.*

![Measured failure-class map by shape and failure label frequency across all unique evaluated candidates; failure records drive failure-informed search and are archived.](../../../docs/report/figures/prototypes/autonomous_research_failure_map.png)

*Measured failure-class map by shape and failure label frequency across all unique evaluated candidates; failure records drive failure-informed search and are archived.*

![Falsifiable hypotheses generated from the catalogue/pilot and their measured status; bars show feasible shape count and values Pareto-improving over the manual baseline.](../../../docs/report/figures/prototypes/autonomous_research_hypotheses.png)

*Falsifiable hypotheses generated from the catalogue/pilot and their measured status; bars show feasible shape count and values Pareto-improving over the manual baseline.*

![Cross-geometry transfer on four reserved held-out shapes versus nearest-shape, manual, portfolio-oracle and cold-search comparators; held-out shapes never contributed to candidate search.](../../../docs/report/figures/prototypes/autonomous_research_transfer.png)

*Cross-geometry transfer on four reserved held-out shapes versus nearest-shape, manual, portfolio-oracle and cold-search comparators; held-out shapes never contributed to candidate search.*

![Actual Vulkan/SPIR-V execution of strategy finalists: measured GPU evaluation time (ns/point), ray-march frame time (ms at 96x72) and CPU/GPU field consistency (all below the 1e-3 threshold) on AMD Radeon RADV.](../../../docs/report/figures/prototypes/autonomous_research_gpu_validation.png)

*Actual Vulkan/SPIR-V execution of strategy finalists: measured GPU evaluation time (ns/point), ray-march frame time (ms at 96x72) and CPU/GPU field consistency (all below the 1e-3 threshold) on AMD Radeon RADV.*

![Reproducibility and checkpoint/resume: cancelled run checkpoint, resumed evaluation count, per-shape selected-candidate and metric equality against the uninterrupted and repeated runs.](../../../docs/report/figures/prototypes/autonomous_research_reproducibility.png)

*Reproducibility and checkpoint/resume: cancelled run checkpoint, resumed evaluation count, per-shape selected-candidate and metric equality against the uninterrupted and repeated runs.*

![Resource accounting per strategy: wall/CPU time and unique physical builds versus logical cache hits, demonstrating budget enforcement and shared-cache reuse.](../../../docs/report/figures/prototypes/autonomous_research_resource_budget.png)

*Resource accounting per strategy: wall/CPU time and unique physical builds versus logical cache hits, demonstrating budget enforcement and shared-cache reuse.*

![Promotion gate matrix for finalist, hypothesis and positive-control candidates: mathematical correctness, error bounds, serialization, CPU/GPU consistency, measured performance, memory safety, regression smoke test, compatibility/immutability and explicit human review; no candidate was self-approved.](../../../docs/report/figures/prototypes/autonomous_research_promotion_gate.png)

*Promotion gate matrix for finalist, hypothesis and positive-control candidates: mathematical correctness, error bounds, serialization, CPU/GPU consistency, measured performance, memory safety, regression smoke test, compatibility/immutability and explicit human review; no candidate was self-approved.*


## Notes

- All reported candidate quality/bytes/timing numbers are measured by executing actual encoders/evaluators and (for finalists) actual Vulkan compute kernels; no hand-entered measurements.
- The knowledge catalogue separates measured values, theoretical/documented semantics, and unverified transfer hypotheses; production rabbit metrics are never merged with autonomous candidate protocol numbers.
- Templates/hypotheses are unverified until measured; supported/rejected/inconclusive status is computed from actual per-shape comparisons.
- The composition engine requires semantic compatibility (analytic residual disabled, shapes/params valid, finite deterministic serialization); malformed/incompatible candidates are rejected and recorded.
- The frame-level production runtime and .sdfc/FLDD codecs are untouched; research candidates are USIR prototype modules, not production .sdfc assets.
- Failure classes drive corrective search and are archived with experiment IDs/config/seeds/dataset hashes/all raw objectives; previous archive records are never overwritten.
- Actual Vulkan measurements are CPU/SPIR-V compiled finalists run through the standalone Prompt 09 GPU runner; search-time GPU cost is a calibrated static surrogate and not presented as measured hardware time.
- The production promotion gate requires explicit human review and never self-approves; in this benchmark no human approval token was supplied, so candidates remain pending_review or rejected.
- Reproducibility and checkpoint/resume checks use deterministic candidate metrics/specs; wall-clock timings naturally vary across runs.

## Limitations

- The autonomous candidate space is a bounded declarative grammar over the existing USIR research encoders and pass pipeline, not an unbounded arbitrary-code synthesis system; this is intentional for safety and reproducibility.
- The benchmark dataset is 12 deterministic procedural/reference shapes in one normalized domain; terrain/rabbit/aircraft/mechanical are research fields, not all committed production .sdfc assets, and absolute numbers are not comparable to the production rabbit codec benchmark.
- Cross-geometry transfer uses 8 development shapes only; 4 held-out shapes are a small statistical sample, so transfer correlations/regret are indicative rather than definitive.
- CPU search-time timings are single-process Python/NumPy measurements and subject to host load; actual GPU validation is limited to finalists at the 208 available test evaluation points and 96x72 ray-march frames.
- Offline neural guidance uses a tiny NumPy MLP trained on pilot outcomes; no runtime neural inference is performed by candidates. Its benefit may be modest or negative on small/biased pilots and is reported honestly.
- The production promotion gate validates research USIR candidates only; passing it would still require implementing a reviewed production adapter and format-compatible integration before any deployment.
- Only one GPU (AMD Radeon RADV REMBRANDT), one CPU host and one software environment were measured; resource budgets limit search but do not guarantee globally optimal algorithms.
- Hypothesis support is subset/context-specific and measured on validation/test splits of the selected shapes; it is not a theorem or proof of general superiority.

Raw JSON: [`assets/prototypes/autonomous_research_results.json`](../../../assets/prototypes/autonomous_research_results.json) · Catalogue: [`assets/prototypes/autonomous_research_catalogue.json`](../../../assets/prototypes/autonomous_research_catalogue.json) · Archive: [`assets/prototypes/autonomous_research_archive.json`](../../../assets/prototypes/autonomous_research_archive.json) · Configs: [`assets/prototypes/autonomous_research_benchmark_configs.json`](../../../assets/prototypes/autonomous_research_benchmark_configs.json) · Report: [`docs/report/autonomous_sdf_research_compression_intelligence.tex`](../../../docs/report/autonomous_sdf_research_compression_intelligence.tex)
