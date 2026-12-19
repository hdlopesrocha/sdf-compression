# EHSC — Evolved Hierarchical SDF Compression

EHSC is an independent training strategy for the repository's analytical hierarchical SDF
representation. It reuses the existing `neural_evolutionary` runtime codec (FLDD evaluator
type 14) and the GPU evaluator/validation pipeline, while replacing the training search,
representation optimization, sampling, refinement, pruning and model-selection pipeline.

The runtime never performs neural inference. EHSC exports compact NEVS v1 / FLDD type-14
models containing analytical primitives, CSG/smooth operators, bounded composite dictionary
entries, compact local polynomial template references and spatial residual corrections.

## Quick start

```bash
# Train EHSC with the default six-profile Pareto export
PYTHONPATH=tools python3 -m neural_sdf_trainer train-ehsc \
    --input rabbit.obj --output-dir models/rabbit_ehsc \
    --profile balanced --population-per-strategy 1 --generations 5 --seed 42 \
    --samples 1400 --validation-samples 800 --epochs 45 --hidden 32 \
    --max-depth 6 --max-nodes 5200 --max-lods 6 --max-primitives 24 \
    --max-dictionary 64 --max-instructions 512 --error-target 0.003 \
    --probe-budget 160000 --near-probe-fraction 0.125 --time-limit 1800 \
    --snapshot-interval 32 --root-opt-iters 1500

# Equivalent C++ wrapper
./build/sdfc train-ehsc --input rabbit.obj --model models/rabbit_ehsc \
    --profile balanced --probe-budget 160000

# Inspect/import the exported model through the existing FLDD type-14 runtime
./build/sdfc inspect-neural --model models/rabbit_ehsc/model.nevs
./build/sdfc compress --input rabbit.obj --output rabbit_ehsc.sdfc \
    --algorithm neural_evolutionary --neural-model models/rabbit_ehsc/model.nevs
# `--algorithm ehsc` is accepted as a parsing alias for the same runtime codec.

# Select a different exported profile/model
./build/sdfc compress --input rabbit.obj --output rabbit_ehsc_high.sdfc \
    --algorithm ehsc --neural-model models/rabbit_ehsc/model.nevs \
    --neural-pareto high_compression

# Validate / query / render exactly like any other type-14 asset
./build/sdfc validate rabbit_ehsc.sdfc --mesh rabbit.obj
./build/sdfc render --asset rabbit_ehsc.sdfc --out rabbit_ehsc.png --debug 1
```

The Python commands `train-ehsc` and `ehsc` are aliases. Important EHSC options:

| Option | Meaning |
|---|---|
| `--profile` | selected export profile: `maximum_accuracy`, `high_accuracy`, `balanced`, `high_compression`, `extreme_compression`, `custom_budget` |
| `--strategies` | comma-separated cooperating strategies: `accuracy`, `primitive_reduction`, `structural`, `dictionary`, `octree_pruning`, `residual`, `quantization`, `symmetry`, `hybrid` |
| `--population-per-strategy` | candidate attempts maintained per strategy per generation |
| `--generations` | number of cooperative evolution generations |
| `--root-opt-iters` | deterministic stochastic coordinate-descent iterations for cluster-union root fitting (default 1200) |
| `--probe-budget` | total exact BVH probe budget for adaptive residual refinement |
| `--probes-per-child` | deterministic local probes per child, prefix of the 27-point center/corner/face/edge quadratic design (default 27) |
| `--near-probe-fraction` | fraction of the exact probe budget spent on distributed exact near-surface samples before adaptive splits (default 0.25) |
| `--snapshot-interval` | capture a progressive adaptive-tree checkpoint every N splits for profile selection (default 16, 0=off) |
| `--surface-fit-weight` | weight of free dense zero-level surface samples in residual fits (default 4.0) |
| `--root-selection-tolerance` | prefer the simplest root proposal within this relative root-error margin of the best proposal (default 0.20) |
| `--target` / `--error-target` | leaf residual error target |
| `--max-depth`, `--max-nodes`, `--max-lods`, `--max-primitives`, `--max-dictionary`, `--max-instructions` | structural budgets |
| `--quant-bits 16\|32` | runtime FLDD parameter pool precision |
| `--effective-quant-bits 0\|8` | optional 8-bit effective-significand quantization-aware mode |
| `--max-bytes` | hard core-byte budget for `custom_budget` |
| `--hard-surface-max`, `--hard-surface-rms`, `--hard-normal-deg`, `--hard-topology-proxy` | hard accuracy guards; violating candidates are never silently accepted |
| `--no-neural`, `--no-dictionary`, `--no-refinement`, `--no-pruning`, `--no-residual-templates`, `--no-composite-dictionary`, `--no-symmetry` | ablation toggles |

Training outputs under `--output-dir`:

- `model.nevs` / `model.json` — selected profile model (NEVS v1 + FLDD type 14);
- `pareto/<profile>.nevs` / `.json` — independently validated profile archive;
- `lods/lodN.nevs` / `.json` — standalone progressive LOD variants with per-LOD sizes/metrics;
- `training_summary.json` — exact byte accounting, dataset strategy counts, neural ablation,
  symmetry detection, dictionary/residual/quantization/refinement/pruning statistics, history,
  profile table and LOD table;
- `checkpoint.pkl` — populations, archive, neural state and summary;
- `ehsc_dataset.npz` / `validation.npz` — cached deterministic mixed training and independent
  validation datasets (can be reused on rerun with matching configuration).

The repository includes a measured rabbit EHSC artifact under `models/rabbit_ehsc/` containing
`model.nevs`/`model.json`, `training_summary.json`, all six `pareto/*.nevs` profiles, and the six
standalone `lods/*.nevs` progressive variants (the large checkpoint, JSON profile copies and cached
datasets are regenerated on training and are not committed).

## Algorithm overview

### 1. Multi-target training-time neural geometry scout

`ehsc.py` trains a 16-feature, two-hidden-layer tanh MLP with 29 outputs used only during
training: normalized SDF, surface normal (3), local curvature, complexity, symmetry probability,
repetition probability, expected approximation error, subdivision probability, primitive-family
probabilities (9), primitive center (3), orientation quaternion (4) and dimensions (3). Targets
are derived deterministically from the reference dataset, coarse primitive bank, symmetry detector
and coarse residual error map. Predictions seed primitive proposals, select primitive families
during mutations and bias adaptive subdivision priority. An ablation compares neural-seeded vs
random-seeded proposals on the same evaluator; no network is exported for runtime inference.

### 2. Adaptive mixed sampling

`generate_ehsc_dataset` samples nine deterministic categories: balanced solid interior/exterior
volume, surface, near-surface, high-curvature, thin-feature, sharp-edge, high-error feedback,
CSG/feature intersection and uncertain-topology samples. Importance weights preserve a 35%
solid-volume mass share alongside surface/near-surface strata. The independent validation dataset uses a distinct
seed and is never used for candidate fitting. A feedback round selects poorly approximated
training points from the current base model and queries exact BVH distances for them. During
adaptive octree refinement, dense free zero-level surface samples (with their combined weight
capped against dataset/probe mass) plus distributed exact near-surface probes (normal offsets on
both sides of the zero set, charged to the probe budget) are combined with a 27-point local
quadratic probe design allocated to high-error cells; sign-violating confident samples are
upweighted during fitting and corrections that worsen occupancy sign errors are inherited instead;
point ownership is updated incrementally so error-map priority scales with sample count rather than
leaves × samples. Progressive tree checkpoints captured during error-driven splitting expose a
feasible rate–distortion frontier for the six profiles in addition to explicit octree pruning.

### 3. Structural expression evolution

Expression trees contain the nine analytical primitives, CSG/smooth/add operators, dictionary
references and local polynomial residuals. EHSC canonicalizes expressions (commutative ordering,
associative hard-CSG flattening, duplicate elimination, smooth→hard simplification and quaternion
normalization), computes stable structural hashes and applies structural mutations:

- remove/replace a primitive or subtree;
- fit and merge multiple primitives into one (weighted primitive fit);
- simplify smooth/CSG operations and reorganize trees;
- change primitive family and refit;
- add/adjust primitives and fold symmetry/repetition;
- extract/reuse composite dictionary expressions;
- parameter polishing with weighted SDF coordinate hill climbing;
- initial root selection: among root proposals within 20\% of the best root accuracy score,
  choose the simplest expression (fewest instructions/primitives), yielding smoother residuals,
  safer LOD transitions and lower GPU traversal cost after refinement.

Nine cooperating strategy populations (accuracy, primitive reduction, structural compression,
dictionary, octree pruning, residual, quantization, symmetry/repetition and hybrid) maintain
elitism, deduplicate via structural hash/evaluation cache, migrate elite structures, increase
mutation scale on stalls and follow progressive complexity-budget schedules.

### 4. Composite dictionary learning

Dictionary entries have three backward-compatible kinds in FLDD type 14:

- kind `0`: legacy primitive template (one primitive instruction);
- kind `1`: EHSC composite expression (bounded postfix tree without nested dictionary references);
- kind `2`: EHSC residual polynomial template (one normalized polynomial instruction).

Composite extraction computes an exact local normalizing transform `(center c, uniform scale s)`
so template primitives use `center'=(center-c)/s`, `scale'=scale/s`, `bias'=bias/s` and smooth
radii `k'=k/s`. Occurrences with identical canonical normalized signatures are replaced by
transform references. Duplicate entries are merged with reference remapping; unused entries are
pruned. A dictionary candidate is accepted only when its actual compiled FLDD + octree core byte
count decreases and validation/training error guards are met. Dictionary cost includes header,
instructions, parameter pool, references, transforms and GPU indirection cost.

### 5. Hierarchical residual compression and rate–distortion pruning

Each non-root node stores a correction relative to the accumulated ancestor field. Children use
balanced solid-volume/dataset/probe/surface samples with quantization-aware weighted quadratic
fitting, capped dense surface weights, sign guards and IRLS maximum-error polish; negligible or non-improving corrections become inherit nodes (zero
instructions/parameters). Residual polynomial templates (opcode 10) cluster normalized
coefficients and reference a kind-2 dictionary entry with compact scale/bias. Profile candidates
combine progressive adaptive-tree checkpoints (every 16 splits by default) with rate–distortion
pruning that collapses the lowest geometric-benefit-per-byte split subtrees according to
configurable schedules; every candidate is independently validated on the held-out set.

### 6. Symmetry, repetition and quantization

Symmetry/repetition discovery scores mirror planes, rotations, radial orders and axial periods
with batched exact BVH surface signed-distance queries, and exposes results to symmetry/repetition
mutations and metadata. Quantization-aware optimization quantizes parameters before evaluation,
supports 16-bit and 32-bit pools plus optional 8-bit effective-significand rounding, and polishes
residual fits against the decoded values. Final metrics always describe the exported quantized
model.

### 7. Rate–distortion objective and profiles

All selection uses actual serialized core bytes:

```
B = 1024 + sum_nodes(52 + 6 * max_lods) + 4 * FLDD_words
J = λs B + λg Dg + λn Dn + λt Dt + λc Cgpu
```

where `Dg` combines weighted SDF RMS and surface maximum error, `Dn` is normal angle error, `Dt`
is a sign/thin-feature topology proxy (full GPU validation is authoritative) and `Cgpu` combines
active-path instructions, primitive evaluations, dictionary indirections, expression depth,
traversal depth and residual cost. The six profiles are `maximum_accuracy`, `high_accuracy`,
`balanced`, `high_compression`, `extreme_compression` and `custom_budget`. Hard geometry, normal,
topology and optional byte-budget constraints are enforced independently on the validation set; a
profile with no feasible candidate selects a geometry-feasible fallback and records the unmet
constraint explicitly (`feasible=false`, `reasons=[...]`, `fallback_used=true`).

### 8. Progressive LODs and runtime integration

The main model stores progressive depth-cutoff LODs. EHSC also exports standalone LOD variants
containing only nodes up to each cutoff, each with its own exact serialized bytes and independent
validation metrics. The C++ validator accepts composite (kind 1) and residual-template
(kind 2) entries plus opcode 10 in the stored FLDD payload. For GPU upload,
`packAlgWordsForAsset` deterministically lowers every opcode-10 reference into an equivalent
`OP_POLY` instruction with folded scale/bias coefficients and expands composite dictionary
references into the caller's transformed primitive/operator instructions, producing a runtime
word cache in which the bounded non-recursive FLDD type-14 shader executes only standard
opcodes. Stored FLDD bytes and format remain unchanged; legacy kind-0 primitive dictionaries and
all existing v1.1–v1.6 assets remain compatible. GPU lowering requires kind-1 composite
references to use zero fold flags and uniform positive scale; arbitrary finite rotation quaternions
are composed into template primitives during lowering. Folded or non-uniform-scale composite
references are rejected descriptively. Malformed dictionary kinds,
nested references, non-finite scale/bias, invalid indices and instruction-stack errors are rejected
descriptively.

## Validation and tests

- Trainer tests: `make test-trainer` runs the original 9 trainer tests plus 11 EHSC unit tests
  covering canonicalization/hashing, composite dictionary extraction/pruning/round-trip,
  structural mutations, residual templates, quantization, symmetry/repetition, neural scout and
  adaptive sampling, Pareto/profile hard constraints, pruning/LOD serialization, malformed
  payload rejection, tiny end-to-end training and edge-case geometries.
- C++ integration tests: `tests/run_tests.py` includes EHSC composite dictionary/opcode-10
  import, GPU-vs-Python numerical agreement and malformed dictionary rejection checks.

See `docs/evolved_hierarchical_sdf_compression.tex` (design report) and
`docs/ehsc_benchmark.tex` (measured benchmark report) for full derivations and measurements.
