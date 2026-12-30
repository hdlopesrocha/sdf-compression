# Prompt 07 — Multi-Resolution SDF Intelligence

Standalone reproducible research prototype for cross-scale geometry
decomposition, global/medium/high-frequency representations, cross-scale
prediction, anisotropic spatial decomposition, adaptive representation
selection, progressive LOD, certification-aware quantization allocation and a
deterministic procedural aircraft benchmark.

## Reproduce

```bash
cd /home/hdlrocha/sdf-compression
python3 tools/report_prototypes/multiresolution/aircraft_generator.py   # optional: regenerate OBJ benchmarks
python3 tools/report_prototypes/multiresolution/run_multiresolution.py
python3 tests/test_multiresolution.py
make test            # full suite including test_multiresolution.py
```

Dependencies: Python 3.12, NumPy, Matplotlib, plus the built `build/sdfc`
Vulkan runtime only for the separate existing-production evaluator agreement
check. The main experiment takes about 97 s on the measurement machine (CPU
Python/NumPy research prototype).

Outputs:

- `assets/prototypes/multiresolution_results.json` — raw measurements for the
  common 14-shape dataset (10 analytic/reference geometries + 3 procedural
  aircraft levels + Stanford bunny), scale-space analysis, high-frequency
  basis benchmark, methods A–M, ablations 1–10, progressive LOD/interpolation,
  Pareto budget sweeps, certification coverage, production context and checks.
- `docs/report/figures/prototypes/multiresolution_*.png` — seven figures.
- `tools/report_prototypes/multiresolution/RESULTS.md` — concise generated
  results.
- `assets/aircraft/aircraft_{low,medium,high}.obj`, per-level JSON metadata
  and `aircraft_specs.json` — deterministic reference meshes and parameters.

## Modules

- `field_primitives.py` — vectorised analytic primitives/CSG helpers and
  normalised domain constants.
- `aircraft_generator.py` — original deterministic parametric aircraft design
  (low 8 parts / 4,128 tris, medium 13 parts / 8,484 tris, high 34 parts /
  15,748 tris including winglets, wingtip pods, inlets, exhausts, control
  slits, antennas, nose probe and an intentionally disconnected sensor pod)
  with watertight Kuhn 6-tetrahedron marching extraction and deterministic
  OBJ/metadata output.
- `geometry_analysis.py` — 14-shape dataset, reference sources and disjoint
  deterministic train/validation/test splits in `[-0.68,0.68]^3`.
- `scale_space.py` — separable Gaussian scale-space probes: band energy,
  gradient/curvature proxies, surface-band detail density, spectra and
  separately reported sign/component changes (smoothing is not assumed to
  preserve distance or topology).
- `multiscale_basis.py` — linear/quadratic/cubic/(value+gradient) Hermite/
  Chebyshev/Bernstein/compact Wendland bases with analytic gradients and
  FP16/int16/int8 quantization.
- `cross_scale_prediction.py` — exact polynomial transport of value, gradient
  and curvature between nested cells and probe-based transport across bases.
- `residual_decomposition.py` — high-frequency local residual benchmark across
  sparse polynomial, Hermite, Chebyshev, Bernstein, compact Wendland RBF,
  sparse Haar wavelet, local TT tensor, shared patch dictionary and adaptive
  fine cells.
- `anisotropic_cells.py` — isotropic octree and anisotropic kd-tree partitions,
  oriented PCA local bases, overlapping smooth partition-of-unity leaf blending
  (C1 activation weights), Morton-ordered page assignment, sparse/int8/int16/
  FP16 coefficient storage, structural primitive records and deterministic
  CRC-protected binary serialization/deserialization.
- `multiresolution_optimizer.py` — deterministic structural component discovery,
  greedy error-driven adaptive tree fitting, cross-scale parent prediction,
  certification-aware precision allocation, leaf residual dictionary, methods
  A–M, complete-M bounded portfolio selection and ablation configurations.
- `multiresolution_validation.py` — field/surface/normal/sign/IoU/component/
  cavity/thin-feature metrics, CPU timings, access/page statistics, progressive
  packed LOD states, adjacent-state interpolation validation, boundary
  continuity probes and serialization checks.
- `multiresolution_benchmark.py`, `run_multiresolution.py` — experiment driver,
  figures, JSON and Markdown generation.

## Honest boundaries

- Offline Python/NumPy CPU research prototype only. No production codec,
  shader, `.sdfc` format or 25-codec benchmark was modified; no new Vulkan
  kernel or new GPU timestamp timing is claimed. GPU memory/access columns are
  compact-representation byte/access accounting; the only GPU query is for the
  existing production `none.sdfc` evaluator agreement check.
- Certification bounds cover stored-field quantization/sparse truncation
  relative to the fitted local polynomial. Reference-fit error remains
  empirical/unresolved; regions are never reported as certified against the
  arbitrary mesh reference.
- D/E/F and C/G baseline implementations are simplified common-experiment
  prototype implementations of existing strategies, not the production
  codecs. Production benchmark numbers are reported separately and never
  merged into the prototype tables.
- Gaussian-smoothed SDF probes are not distance functions and can change sign
  and topology; separate metrics are reported.
- Greedy optimization/portfolio selection is bounded and deterministic; one
  shape has a slightly non-monotone deep LOD error, reported honestly.
- The prototype does not clear the production-integration gate for XDF; a
  documented recommendation is provided instead of an unvalidated production
  format change.
