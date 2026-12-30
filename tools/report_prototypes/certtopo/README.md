# Prompt 05 — Certified Geometry & Topology Preservation

This directory contains the reproducible Prompt 05 experiment for certification,
topology preservation, quantization safety, zero-set isotopy conditions, LOD
interpolation, GPU numerical validation and controlled ablations A–K.

## Reproduce

```bash
cd /home/hdlrocha/sdf-compression
make app shaders
python3 tools/report_prototypes/certtopo/run_certtopo.py
```

Outputs:

- `assets/prototypes/certtopo_results.json` — raw measurements (CPU Python/NumPy
  plus actual Vulkan `sdfc query` checks)
- `docs/report/figures/prototypes/certtopo_*.png` — six comparison figures
- `tools/report_prototypes/certtopo/RESULTS.md` — concise measured results

## Shared implementation

- Production C++ certification core: `src/compression/Certification.{hpp,cpp}`
  (outward-rounded intervals, Bernstein conversion/elevation, rigorous Taylor
  model arithmetic, covering radius, quantization-aware coefficients, statuses,
  profiles, 32-byte records, conservative sign/safe step, blending/LOD bounds,
  zero-set isotopy condition, FP32 numerical budget, selftest and asset audit).
- CLI:
  - `sdfc certification-selftest [--out file.json]`
  - `sdfc certification-audit <asset.sdfc> --out manifest.json [--profile P] [--target T]`
  - `sdfc compress ... --certification-profile fast_empirical|balanced_safe|strict_certified|topology_preserving|maximum_accuracy|custom_certification [--certification-target E] [--certification-max-unresolved F] [--certification-sidecar manifest.json]`
- Python reusable models: `tools/report_prototypes/certified/cert_models.py`,
  extending the existing CASL prototype and reused by this experiment.

## Notes and honest boundaries

- Geometry/topology numbers from voxel grids are empirical cubical-complex
  estimates at stated resolutions, never mathematical topology proofs.
- The zero-set isotopy condition is a sufficient mathematical condition under
  explicit C1/reference-gradient/reach/boundary hypotheses; arbitrary triangle
  meshes and non-smooth references remain conditional or unresolved.
- GPU tests compare compiled Vulkan shader output with CPU float64 trilinear
  evaluation and an explicit FP32 arithmetic budget; they do not formally prove
  GPU execution, FMA behavior or transcendental functions.
- Strict certification profiles reject unresolved regions rather than promoting
  empirical samples; unresolved fallbacks are reported and can make a build fail.
