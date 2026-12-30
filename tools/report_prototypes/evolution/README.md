# Prompt 08 — Neural Structural Evolution (standalone research prototype)

This directory implements the Prompt 08 research prototype for **evolutionary SDF program
synthesis, offline neural mutation guidance and self-improving structural compression**. It is a
pure Python/NumPy CPU research prototype. It does **not** modify any production C++/Vulkan codec,
shader, `.sdfc` format or the 25-codec production benchmark. All exported candidates are bounded,
compiled mathematical SDF DAGs; neural models exist only offline during search and are never
embedded in or inferred from exported assets.

## Reproduce

```bash
python3 tools/report_prototypes/evolution/run_evolution.py
python3 tests/test_evolution.py
```

The first command runs the complete deterministic experiment in about 76 seconds on the reference
machine and rewrites:

- `assets/prototypes/evolution_results.json` — complete raw measurements, per-shape/method
  records, per-run histories, operator statistics, failure counts, transfer diagnostics and checks.
- `assets/prototypes/evolution_archive.json` — persistent template archive built only from the
  nine training-split shapes.
- `assets/prototypes/evolution_neural_guidance.json` — offline neural/prior guidance weights and
  training metadata.
- `tools/report_prototypes/evolution/RESULTS.md` — concise measured-results summary.
- `docs/report/figures/prototypes/evolution_*.png` — nine report figures (architecture, geometry
  suite, population/operators, Pareto fronts, neural guidance, failure analysis, multi-fidelity
  and transfer, GPU-calibrated cost, search convergence).

## Problem class and protocol

- **15 shapes** in a common normalized domain `[-0.68, 0.68]^3`: sphere, ellipsoid, box, torus,
  capsule, thin slab, repeated structures, curved ripple, hollow shell, disconnected parts,
  procedural aircraft low/medium/high, an original deterministic CSG mechanical assembly with a
  through-bore and four bosses, and the committed Stanford bunny reference field.
- **Disjoint split:** 9 training shapes (`sphere, ellipsoid, box, torus, capsule, thin_slab,
  repeated_structures, aircraft_low, aircraft_medium`) and 6 held-out shapes (`hollow_shell,
  disconnected_parts, curved_ripple, aircraft_high, mechanical_assembly, rabbit`). Held-out shapes
  never populate the transfer archive before evaluation.
- **Identical data splits per shape:** 1,360 field-train / 580 field-validation / 480 field-test
  points and 320 / 160 / 192 surface-train / validation / test points. Evolution uses training
  data, finalist selection uses validation, and reported geometry metrics come from the
  independent held-out test split.
- **Common budget:** each of methods A–K receives 32 candidate evaluations, population 8 and up to
  5 generations. Extra controlled ablations use the same split, seed, metrics and budget.
- **Metrics:** field/surface RMSE and max error, combined error `field_rmse + 0.5 * surface_rmse`,
  normal angle, sign mismatch, occupancy IoU, component/cavity counts, thin-feature recall,
  serialized bytes, instruction/flat-node counts, Pareto front size, mutation success rate,
  multi-fidelity reference-query savings, runtime, and a Vulkan-calibrated GPU execution-surrogate
  estimate.

## Implementation map

| Module | Role |
|---|---|
| `evolution_dataset.py` | 15-shape dataset, deterministic mechanical assembly and common splits |
| `candidate.py` | Canonical typed AST, bounded validation, compiled `sdf_grammar.Program`, analytic gradients, deterministic CRC32 `EVO1` serialization, `ProgramModel` adapter |
| `genome.py` | AST traversal/replacement, primitive generation/fitting, local quadratic/Hermite residual fitting, error-region bounds |
| `structural_mutations.py` | 20 structural operators + 5 multi-resolution residual/LOD operators (primitives, booleans, transforms, symmetry/repetition, template extraction/duplication/merge, residual insert/remove/basis/hierarchy/LOD, simplification, residual subdivision/merge/promotion/scale transfer) |
| `numerical_mutations.py` | 9 numerical operators (translation, rotation, scale, primitive dimensions, smoothness, residual coefficients/support, quantization, local precision) |
| `crossover.py` | Safe canonical AST subtree/template/residual crossover with validity checks |
| `pareto_selection.py` | Dominance, NSGA-II non-dominated sort/crowding selection, deterministic MAP-Elites grid |
| `novelty_archive.py` | Persistent Pareto/novelty/template archive and pickle checkpoint helpers |
| `failure_analysis.py` | Failure classes, counterexample indices, adaptive failure policy and targeted operator lists |
| `multifidelity.py` | Staged promotion controller and reference-query savings accounting |
| `fitness.py` | Multi-fidelity evaluator, hard feasibility constraints, scalar objective, validation evaluator and topology probes |
| `evo_neural_guidance.py` | Offline NumPy MLP + empirical mutation-operation prior trained from measured pilot parent→child changes; picks best of MLP/prior/blend on held-out pilot validation |
| `transfer_learning.py` | Geometry descriptors, training-archive similarity retrieval, affine template remapping and residual refitting |
| `population.py` | Deterministic diverse initial population: primitive, codec/structural, MESP/GLDCL-style, template, residual, symmetry/repetition, neural, multi-resolution, hybrid and random sources; transfer seeds append without displacing base sources |
| `evolution_runner.py` | Seed-deterministic evolution loop with scalar/NSGA-II/MAP-Elites/hybrid selection, neural/failure-driven mutation choice, crossover, multi-fidelity promotion, archives, dedup and checkpoint/resume |
| `evolution_benchmark.py`, `run_evolution.py` | Complete experiment driver, figures, JSON and RESULTS.md generation |
| `structure_neural_reader.py` | Adapter reusing the existing Prompt 06 baseline A without module-name collisions |

## Methods A–K

- **A — existing neural-evolutionary baseline:** Prompt 06 structural evolution reusing the
  existing flat primitive/boolean/fold search and the separately trained structure neural proposal
  model under the same budget; production neural-evolutionary codec context is reported separately
  and never merged.
- **B — genetic programming:** modular structural/numerical mutations, safe AST crossover, scalar
  elitist selection, validation constraints.
- **C — NSGA-II:** multi-objective non-dominated sorting over bytes, field/surface/normal/sign/
  topology/Lipschitz/GPU-surrogate/instructions.
- **D — MAP-Elites:** quality-diversity archive on a `(bytes, field error, GPU cost)` grid.
- **E — neural guidance:** B plus offline neural/prior mutation choice trained from measured pilot
  parent→child improvements.
- **F — failure-informed:** B plus failure classification, counterexample error-region targeting
  and adaptive mutation-type policy.
- **G — multi-fidelity:** B plus F1 coarse screen → F2 → F3 promotion for promising candidates;
  finalists still undergo independent validation.
- **H — transfer archive:** B plus retrieval from the training-shape-only template archive,
  geometry-scaled remapping and residual refitting.
- **I — multi-resolution:** B plus multi-resolution seeded bases, multi-resolution residual
  operators and LOD-aware structures.
- **J — GPU execution-aware:** B plus hardware-calibrated Vulkan-derived surrogate cost in fitness
  and selection (no per-candidate GPU timing claim).
- **K — complete hybrid:** combines NSGA-II + MAP-Elites, neural guidance, failure targeting,
  multi-fidelity promotion, training-archive transfer, multi-resolution operators and the GPU
  execution-surrogate objective.

## Ablations

Controlled K-minus-one ablations (`K_no_neural`, `K_no_failure`, `K_no_multifidelity`,
`K_no_transfer`, `K_no_multires`, `K_no_gpu`) and structural-only / numerical-only B ablations are
run under the identical seed, budget and split. All results are reported honestly, including cases
where an ablation improves one metric or held-out subset.

## Headline measurements (reference run)

- All **165** method/shape finalists validate; **94.5%** compile to FLDD type-14-lowering-compatible
  subsets (the remainder require symmetry-fold lowering support); no exported program contains
  neural inference.
- Fixed-seed determinism and checkpoint/resume reproduce identical finalist hashes and evaluations.
- GPU cost surrogate is fitted to actual Vulkan timestamp rows in
  `assets/calibration/current.json`: held-out validation R² 0.931, train R² 0.695, MAE 0.074 ns/pt;
  no new Vulkan kernel or candidate GPU timings are claimed.
- Multi-fidelity search saves a median **46%** of reference queries (about 5,750 vs 11,008 per run).
- On all 15 shapes, complete K reaches median held-out field RMSE **0.0334**, surface **0.0295**,
  combined error **0.0473**, occupancy IoU **0.722**, feasibility **0.87**, mutation success
  **0.32**, Pareto archive front **14** and query savings **0.46**. Method I has the lowest
  all-shape median field/combined error (0.0328 / 0.0453); F has the best held-out median field
  error (0.0323) and H the best held-out combined error among single-layer methods. K is not
  uniformly best on held-out medians; the detailed positive/negative findings are reported in the
  standalone report and `RESULTS.md`.
- Neural guidance is mixed: the pilot-validation neural/prior model reaches 0.883 accuracy vs a
  0.844 majority baseline (Brier 0.083), but deployment-time prediction accuracy is 0.401 for E
  and 0.560 for K; E increases mutation success (0.25 vs 0.21 for B) and K increases it to 0.32,
  and K-without-neural has worse all-shape field/combined error, yet K-without-neural has better
  held-out field error. The report therefore treats neural guidance as a measured, useful but
  non-universal search heuristic, not a claim of learned compression superiority.
- Training-only archive transfer improves K-without-transfer on both all-shape and held-out
  combined error, and transfer diagnostics on held-out shapes are retained in the raw JSON.

## Explicit boundaries

- No production codec, shader, `.sdfc` format, runtime kernel or 25-codec benchmark change.
- The GPU objective is a hardware-calibrated linear surrogate, not a measurement of evolved
  candidate GPU execution.
- Topology/feasibility constraints use signed near-surface probes, thin-feature recall and
  occupancy-grid components/cavities (empirical, not persistent homology or formal certificate).
- The search budget is intentionally small (32 evaluations per method/shape); results are
  bounded-budget comparisons, not exhaustive program synthesis.
- Aircraft/mechanical references are deterministic analytic CSG fields; the bunny reference is the
  committed `128^3` trilinear grid.
