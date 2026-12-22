# Advanced Neural Evolution and Hybrid Optimization

This guide documents the training-time hybrid evolutionary system in
`tools/neural_sdf_trainer/`. The Vulkan/C++ runtime is unchanged: exported models remain
analytical FLDD type-14/NEVS artifacts evaluated without Python or neural inference.

## Design and benchmark reports

- Single unified scientific paper (all specialist designs/benchmarks integrated as internal sections,
  with complete all-algorithm and all-LOD gallery):
  [`docs/report/technical_report.pdf`](report/technical_report.pdf)
- Design/final engineering section (Section 5.6 of the unified paper):
  [`docs/report/technical_report.pdf`](report/technical_report.pdf) (integrated source:
  [`docs/report/unified/advanced_optimization.tex`](report/unified/advanced_optimization.tex); original
  standalone source retained at [`docs/neural_evolution_advanced_optimization.tex`](neural_evolution_advanced_optimization.tex))
- Comparative benchmark: [`docs/neural_evolution_advanced_benchmark.md`](neural_evolution_advanced_benchmark.md)
  and JSON: [`docs/neural_evolution_advanced_benchmark.json`](neural_evolution_advanced_benchmark.json)
- Original neural-evolutionary design section (Section 5.5 of the unified paper):
  [`docs/report/technical_report.pdf`](report/technical_report.pdf) (integrated source:
  [`docs/report/unified/neural_evolutionary_design.tex`](report/unified/neural_evolutionary_design.tex);
  original standalone source retained at [`docs/neural_evolutionary_sdf.tex`](neural_evolutionary_sdf.tex))

## Architecture

New components live under `tools/neural_sdf_trainer/advanced/` and are independently
configurable:

| Component | Module | Options |
|---|---|---|
| Structural evolution | `nsga3.py`, `moead.py`, `generation` in `evolution.py` | `--evolution nsga2\|nsga3\|moead` |
| Continuous parameters | `optimizers.py` (CMA-ES, DE/rand/1/bin, DE/best/1/bin, Adam, L-BFGS, hybrid CMA-ES+L-BFGS) | `--parameter-optimizer none\|cmaes\|differential-evolution\|adam\|lbfgs\|hybrid` |
| Adaptive mutation | `mutation.py` | `--mutation-policy fixed\|ucb1\|thompson\|contextual` |
| Quality-diversity / archives | `map_elites.py`, `novelty.py`, `islands.py`, `pareto.py` | `--diversity none\|novelty\|map-elites\|islands` |
| Neural architectures | `neural_architectures.py` | `--neural-architecture mlp\|siren\|hash-mlp\|ensemble` |
| Evaluation | `evaluation.py` (exact sizes, quantization-aware, multi-fidelity cache/promotion) | `--evaluation single\|multi-fidelity` |
| Active learning | `active_learning.py` | `--active-learning true\|false` |
| Geometry/topology/LOD  | `topology.py`, `lod.py`, `mesh.py` | `--topology-loss`, `--optimize-lods` |
| Simplification | `simplification.py` | `--simplify-candidates` |
| Checkpoints | `checkpoint.py` (versioned v2 with RNG, optimizer/bandit/archives/dataset state) | `--checkpoint`, `--resume`, `--allow-config-change` |
| Benchmarks | `benchmark.py`, `synthetic.py` | `benchmark-advanced` subcommand |

Defaults remain the NSGA-II/fixed-mutation/single-fidelity baseline. Experimental strategies
are opt-in through individual flags or presets:

```text
--preset baseline|accuracy|maximum_compression|balanced|maximum_quality_diversity|hybrid_advanced
```

## Corrected baseline fitness and evaluation

- Normal deviation is evaluated during evolutionary fitness (`compute_normal=True`).
- Candidate evaluation uses quantized parameter copies when `--quantization-aware true`
  (default) and measures exact compiled FLDD/NEVS sizes from `compile_fldd()`.
- Dataset generation uses genuine dihedral-angle curvature weights, bounded ray-BVH
  thickness estimates for thin structures, and balanced solid interior/exterior volume sampling
  (equal interior/exterior counts in the uniform volume stratum, sampler version 3).
- Dataset weights preserve an explicit solid-volume mass share (35% across interior/exterior
  volume strata) alongside surface, near-surface, curvature and thin-feature strata.
- Dataset cache metadata records mesh content SHA-256, normalization, sampler version/config
  and seeds; mismatches regenerate rather than silently reusing stale data.
- Final adaptive refinement runs on multiple distinct Pareto candidates
  (`--refine-pareto-candidates`), not exclusively the maximum-accuracy candidate.
- LOD and topology diagnostics participate in training when enabled; they remain empirical
  sampled diagnostics and are never labelled formal certifications.

## Solid-volume and surface co-fitting (gap fix)

The previous trainer/refiner was heavily surface-weighted: the neural architecture multiplied
already near-surface-heavy dataset weights by another near-surface Gaussian, and adaptive
refinement appended thousands of unweighted zero-level surface points fitted by ordinary least
squares.  A candidate could therefore match the visible shell while leaving holes inside or
negative/positive sign islands in the far field; the weighted ``sdf_rms`` objective barely saw
those solid-volume errors.  The current implementation fits solid and surface volumes explicitly:

- **Balanced dataset (`mesh.py`)**: the uniform volume stratum oversamples candidates until it can
  select equal interior and exterior counts deterministically, including interior/cavity points for
  thin or cavity-heavy shapes.  Strata weights assign 35% total mass to volume points and 65% to
  surface/near/curvature/thin points; ``solid_weight_fraction`` is recorded in the dataset.
- **Solid+surface neural loss (`neural.py` / `advanced/neural_architectures.py`)**: all architectures
  (MLP, SIREN, hash-MLP, ensemble) share a geometry loss with normalized balanced SDF regression,
  a separate near-surface surface loss, a sign-margin hinge on confident interior/exterior samples
  (inside must be negative, outside positive), normal alignment and an eikonal surrogate.  The
  dataset's balanced weights are preserved instead of re-emphasizing the zero set.
- **Signed-volume refinement (`evolution.py` / `ehsc.py`)**: local child fits use weighted quadratic
  corrections over balanced dataset samples, exact 27-point local probes (prefix 15/9 under tight
  probe budgets), and dense zero-level surface samples whose per-cell weight is capped relative
  to local solid/probe mass.  Sign-violating confident samples are upweighted in IRLS refits, a
  27-point homogeneous-sign guard rejects extrapolated phantom islands, and corrections that
  increase occupancy sign errors or regress weighted error fall back to inheritance.  Final
  refinement in the advanced driver is snapshot-gated and rolled back if the combined solid/surface
  accuracy score or sign mismatch worsens.
- **Evaluation and selection**: ``evaluate_metrics`` now reports ``volume_rms``, ``volume_max``,
  interior/exterior RMS, ``sign_mismatch_rate``, interior/exterior sign errors and
  ``volume_sign_accuracy`` on confident interior/exterior samples.  The fit objective and scalar
  fitness include volume and sign penalties; Pareto accuracy and custom-budget selection require
  solid sign/volume consistency, multi-fidelity promotion rejects surface-only candidates that
  corrupt occupancy, and summaries/benchmarks record the new metrics.
- **Versioning**: default ``dataset_sampling_version`` is now 3; existing output caches from older
  sampler versions are regenerated automatically.  The committed ``models/rabbit_evolved`` artifact
  remains loadable and unchanged; new runs use the solid+surface sampler and loss.

## Examples

```bash
# Reproducible advanced training (balanced preset)
PYTHONPATH=tools python3 -m neural_sdf_trainer train --input rabbit.obj \
  --output-dir runs/rabbit_balanced --preset balanced \
  --population 10 --generations 5 --seed 42 --samples 1400 --validation-samples 800 \
  --epochs 45 --max-depth 5 --max-nodes 3200 --max-lods 6 --probe-budget 42000

# Explicit ablation-style flags
PYTHONPATH=tools python3 -m neural_sdf_trainer train --input assets/symmetric_blob.obj \
  --output-dir runs/ablation --preset baseline \
  --evolution nsga3 --parameter-optimizer cmaes --mutation-policy ucb1 \
  --diversity map-elites --neural-architecture siren \
  --evaluation multi-fidelity --active-learning true --topology-loss true \
  --optimize-lods true --simplify-candidates true --checkpoint-interval 1

# Resume with complete RNG/optimizer/archive/bandit state (validates config/dataset identity)
PYTHONPATH=tools python3 -m neural_sdf_trainer resume --input rabbit.obj \
  --output-dir runs/rabbit_balanced --preset balanced --generations 8 \
  --resume runs/rabbit_balanced/checkpoint.pkl

# Comparative benchmark (medians and variability across seeds)
PYTHONPATH=tools python3 -m neural_sdf_trainer benchmark-advanced \
  --shapes torus --seeds 11,23 --verify-runtime \
  --output-dir runs/advanced_benchmark \
  --output-json docs/neural_evolution_advanced_benchmark.json \
  --output-md docs/neural_evolution_advanced_benchmark.md

# Existing C++ inspection / import remains unchanged
./build/sdfc inspect-neural --model runs/rabbit_balanced/model.nevs
./build/sdfc compress --input rabbit.obj --output rabbit_adv.sdfc \
  --algorithm neural_evolutionary --neural-model runs/rabbit_balanced/model.nevs
```

## Multi-generation learning and non-worsening improvement

A new generation now genuinely competes against the previous best instead of replacing it blindly:

- **Offspring are evaluated before survivor selection.** Previously children entered selection with
  zero objectives/metrics, so unevaluated newcomers dominated real parents and generation quality
  regressed. Offspring now use the same quantization-aware/multi-fidelity evaluation as parents
  before NSGA-II/NSGA-III/MOEAD/island survivor selection.
- **Champion elites are guaranteed to survive.** Each generation retains the best balanced
  (`weighted_fitness`), accuracy (`solid_accuracy_score`), fewest-primitive (`min key primitives ->
  instructions -> bytes -> accuracy`), lowest-error and smallest-serialized candidates. Therefore
  the best error, accuracy score, balanced fitness and minimum primitive/instruction/byte counts
  cannot worsen between generations even when a generation's new mutations fail.
- **Per-generation attempts target both fewer shapes and lower error.** Every generation includes
  an accuracy-directed challenger (parameter/operator/type/add mutations from the current accuracy
  champion) and a parsimony-directed challenger (simplification or primitive removal from the
  fewest-shape candidate), and semantics-preserving simplification is always attempted on valid
  offspring.
- **Mutation learning actually observes outcomes.** Bandit/provisional updates were previously
  recorded on already-consumed parents; rewards are now computed on the evaluated offspring after
  survivor selection, so UCB1/Thompson/contextual policies and mutation statistics learn which
  operators produce surviving improvements.
- **Monotonic history and reporting.** `history` records `best_sdf_rms`, `best_volume_rms`,
  `best_sign_mismatch_rate`, `best_accuracy_score`, `best_fitness`, balanced/minimum
  primitives/instructions/serialized bytes, and `improved_*_vs_prev` flags; the final selected
  generation is included. `generations_completed = len(history) - 1` equals the number of
  evolution steps (e.g. 6 default generations) and the default time limit is raised to 600 s so
  default runs are not truncated to a single generation.
- **Existing promising candidates are reused and re-evaluated only when the dataset changes**
  (active learning) or multi-fidelity stage < 3; unchanged evaluated survivors skip redundant
  evaluation while checkpoints preserve deterministic continuation.

## Checkpoints and reproducibility

## Checkpoints and reproducibility

Checkpoint v2 atomically stores generation, population, history, complete dataset/validation
sets, dataset identity (mesh hash), full Python/NumPy RNG state, neural architecture/Adam
state, CMA-ES/DE/L-BFGS/Adam states, historical Pareto archive, MAP-Elites cells, novelty
archive, island state, mutation bandit statistics, active-learning state, evaluation cache
metadata and configuration. Resuming rejects incompatible immutable configuration or mesh
changes unless `--allow-config-change` is explicitly supplied. Legacy v1 checkpoints remain
loadable but do not contain the new state. Deterministic continuation is tested by comparing
uninterrupted training with checkpoint/resume training of the same budget.

## Visualization dashboard

`PYTHONPATH=tools python3 -m neural_sdf_trainer visualize --model-dir <run-dir>` serves the
existing dashboard with added controls for preset, evolution, parameter optimizer, mutation
policy, diversity, neural architecture, evaluation, active learning, topology/LOD/simplify
toggles, plus panels for optimizer progress, mutation bandit statistics, archive coverage,
multi-fidelity statistics, geometry/topology diagnostics and per-LOD metrics.

## Known limitations

- Neural architectures, ensemble uncertainty, active learning and topology/LOD diagnostics
  are training-time only. The exported model remains pure analytical FLDD type 14.
- Topology metrics are voxelized empirical diagnostics; Lipschitz/gradient values are sampled
  empirical diagnostics unless explicitly labelled as separate conservative bounds.
- Python GPU cost is a structural active-path estimate; hardware GPU timings are measured only
  through the C++/Vulkan runtime.
- Benchmark runs with short budgets measure comparative trends, not universal superiority.
- Train/validation separation is preserved; active learning augments only the training dataset.
