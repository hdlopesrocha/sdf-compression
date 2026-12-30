# Prompt 06 — Hierarchical Shape Intelligence & Structural Compression

This directory contains the reproducible standalone Prompt 06 research prototype:
geometry feature extraction, arbitrary-orientation primitive discovery,
symmetry/repetition discovery, hierarchical segmentation, a typed structural
SDF grammar, bounded synthesis/evolution/neural-guided search, composite
dictionary learning, residual-guided primitive proposals, a local residual
hierarchy, structural LOD and ablations F–M.

## Reproduce

```bash
cd /home/hdlrocha/sdf-compression
python3 tools/report_prototypes/structure/run_structure.py
python3 tests/test_structure.py
```

Dependencies: Python 3.12, NumPy, Matplotlib, plus the built `build/sdfc`
CLI/Vulkan runtime for the existing-production-asset same-point rabbit queries.
The experiment takes about 71 s on this machine (CPU Python/NumPy; GPU query
subprocesses are reported separately).

Outputs:

- `assets/prototypes/structure_results.json` — raw measurements (26 analytic
  shapes + rabbit, symmetry/repetition/primitive/segmentation accuracy,
  neural training/benchmark, dictionary/quantization, residual-guided
  experiments, LOD/interpolation, ablations F–M, same-point production queries,
  external prototype context and checks)
- `docs/report/figures/prototypes/structure_*.png` — seven result figures
- `tools/report_prototypes/structure/RESULTS.md` — concise measured results

## Modules

- `geometry_features.py` — 26-shape analytic suite, rabbit reference loader,
  deterministic surface/field splits, PCA/normal/curvature features, connected
  components and occupancy metrics.
- `sdf_grammar.py` — typed primitives/CSG/transforms/definitions/calls/residuals,
  analytic value+gradient, hash-consing, canonicalization, bounded validation
  (cycles/depth/parameter/transform checks) and CRC-protected serialization.
- `primitive_discovery.py` — PCA-oriented initial fits, bounded pattern-search
  refinement, field-probe objective, scoring and greedy CSG selection.
- `symmetry_discovery.py` — arbitrary reflection plane and rotation axis
  discovery via covariance/directional candidates + trimmed Levenberg–Marquardt,
  continuous/discrete classification, approximate symmetry outlier/domain
  reporting and expected-symmetry evaluation.
- `repetition_discovery.py` — connected-component extraction, normalized shape
  signatures, similarity transforms and linear/circular/radial/grid/varying-scale
  pattern detection with approximate deformation handling.
- `structural_segmentation.py` — deterministic hierarchical feature-space
  segmentation with leaf primitive explanations.
- `dictionary_learning.py` — parameter-slotted composite template extraction,
  fixed/varying slot selection, call-instance replacement, duplicate merge,
  unused pruning, locality ordering, quantization and residual correction.
- `residual_analysis.py` — residual-guided missing-primitive proposal and a
  bounded octree quadratic residual hierarchy with C1 smoothstep partition
  weights, FP16-decoded storage accounting and residual-only vs structure+residual
  comparison.
- `program_synthesis.py` — symmetry-folded primitive programs and shared
  definition/call repetition programs with bounded per-instance placement
  refinement.
- `structural_evolution.py` — bounded deterministic genome mutations, hash-cached
  evaluation, Pareto archive and validation finalist selection, with optional
  neural family proposals.
- `neural_guidance.py` — offline NumPy MLP (21 geometric features, 9 primitive
  families + 2 auxiliary likelihoods), synthetic training, deterministic seed
  and benchmark evaluation; never used at ray-marching runtime.
- `sdf_program_compiler.py` — flattening, constant folding, identity/transform
  fusion, CSE, DCE, derivative-operation accounting, type-14 lowering
  compatibility flags and CRC-protected compiled binary serialization.
- `structural_optimizer.py` — structural/residual LOD construction, truncation,
  linear interpolation validation and per-region action policy summary.
- `run_structure.py` — reproducible experiment driver, metrics, production
  same-point Vulkan queries, figures, JSON and `RESULTS.md`.
- `tests/test_structure.py` — 34 checks covering the required grammar,
  discovery, synthesis, dictionary, compiler, gradient, residual, quantization,
  sign/topology, LOD, malformed-input and committed-result validations.

## Honest boundaries

- Offline Python/NumPy research prototype only; no production codec, shader,
  `.sdfc` format or 25-codec benchmark was modified. No GPU timing is claimed
  for the new programs; the compiler reports symbolic lowering estimates and
  type-14 compatibility flags.
- Symmetry, repetition and neural confidences are heuristic detections or
  learned probabilities, never geometric certificates; every proposal is
  validated on held-out splits.
- Existing production codecs are queried on the same rabbit held-out points
  and reported separately under their own protocol; MESP/GLDCL/other prototype
  records remain external context and are never merged into this experiment.
- The structural dictionary saves bytes on composite repeated templates;
  simple single-primitive repetitions are honestly rejected when independent
  storage is cheaper.
- Structural LOD interpolation is empirically validated (all finite) but can be
  non-monotone across deep structural/residual transitions.
