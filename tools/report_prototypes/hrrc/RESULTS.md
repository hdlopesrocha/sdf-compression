# HRRC Prototype Results

Reproducible prototype for *Research and Design: Heterogeneous SDF Representation and Automatic Regional Optimization* (`docs/report/heterogeneous_sdf_representation.tex`). All numbers below are measured from the decoded rabbit reference asset.

## Method

- **Reference data**: `assets/algorithms/none.sdfc` (FP32 dense evaluator, 128^3 grid over `[-0.62, 0.62]^3`) and its 12,000 reference surface samples/normals (`RSFC`). `uniform16.sdfc` is decoded as a sanity check (FP16-vs-FP32 grid RMS `5.59576e-05`).
- **Octree**: full depth-4 octree (1 + 8 + 64 + 512 + 4096 = 4,681 regions; depth-4 cubic cells aligned with the grid bounds).
- **Feature graph** (per region, from 5^3 probes): near-surface fraction, min |SDF|/cell side, gradient mean/std, normal spread, normalized curvature mean and spread, linear-plane fit residual ratio (flatness), local 3D-FFT high-frequency energy ratio, and probe sign-change fraction.
- **Bounded portfolio**: HRRC classifies each region from features into `far_smooth`, `planar`, `edge_high_freq`, or `smooth_curved`, evaluates two feature-selected families plus the trilinear fallback (3 candidates/region), and retains a per-region Pareto frontier over value RMS, normal mean error, boundary RMS, serialized bytes and eval cost. Baseline evaluates all 6 families and chooses by value error only.
- **Candidates** (FP16-quantized coefficients): constant (1), linear (4), quadratic (10), 8-mode 3D cosine spectral (8), trilinear lattice corners (8), local analytic sphere primitive (4). Region record = 16 B descriptor + 2 B/coefficient; global header = 64 B.
- **Selection**: HRRC uses a Lagrangian octree DP over retained Pareto frontiers followed by a Pareto-constrained greedy budget fill; baseline uses greedy spatial octree splitting ordered by value-error reduction per added byte at the same byte budget.
- **Evaluation**: selected bytes are actually serialized and deserialized; field metrics use all 128^3 grid nodes, surface/normal metrics use all 12,000 reference surface samples, boundary metrics use 2x2 samples on every internal leaf face (seam mismatch).

## Command

```bash
python3 tools/report_prototypes/hrrc/hrrc_prototype.py
```

Total prototype runtime: **9.63 s** (decode 0.03s, reference 0.04s, node+feature build 0.51s, HRRC candidate eval 0.13s, baseline candidate eval 0.57s).

## Matched-budget results

| Budget B | Method | Serialized B | Regions | Field RMS | Surface RMS | Normal mean° | Boundary RMS | Selection s |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 16384 | HRRC | 16384 | 512 | 0.008416 | 0.006481 | 14.268 | 0.007928 | 0.193 |
| 16384 | Baseline | 16380 | 470 | 0.007137 | 0.005034 | 14.886 | 0.006967 | 0.567 |
| 32768 | HRRC | 32766 | 1058 | 0.006018 | 0.002918 | 11.862 | 0.005013 | 0.215 |
| 32768 | Baseline | 32756 | 939 | 0.005740 | 0.003184 | 12.189 | 0.005285 | 0.568 |
| 49152 | HRRC | 49152 | 1597 | 0.005183 | 0.002287 | 11.341 | 0.004057 | 0.234 |
| 49152 | Baseline | 49012 | 1401 | 0.005074 | 0.002409 | 11.387 | 0.004574 | 0.570 |
| 65536 | HRRC | 65536 | 2227 | 0.004204 | 0.002281 | 11.327 | 0.003416 | 0.258 |
| 65536 | Baseline | 65396 | 1863 | 0.004203 | 0.002277 | 11.320 | 0.003990 | 0.570 |
| 81920 | HRRC | 81920 | 2885 | 0.003729 | 0.002280 | 11.326 | 0.002937 | 0.284 |
| 81920 | Baseline | 81916 | 2325 | 0.003898 | 0.002277 | 11.320 | 0.003501 | 0.570 |
| 98304 | HRRC | 98304 | 3522 | 0.003516 | 0.002280 | 11.326 | 0.002612 | 0.326 |
| 98304 | Baseline | 98200 | 2780 | 0.003067 | 0.002277 | 11.320 | 0.002846 | 0.571 |

### Representative budget details

- **HRRC** at 65536 B: bytes=65536, regions=2227, models={'constant': 0, 'linear': 1144, 'quadratic': 874, 'spectral': 0, 'trilinear': 192, 'sphere': 17}, field_mae=0.002685, field_max=0.054144, surface_mae=0.001609, surface_max=0.012619, normal_rms=16.238°, normal_p95=30.778°, boundary_max=0.035679, boundary_normal_mismatch=12.48°, sign_mismatch=0.002146, candidate_evals=14043.
- **Baseline** at 65536 B: bytes=65396, regions=1863, models={'constant': 0, 'linear': 4, 'quadratic': 1673, 'spectral': 2, 'trilinear': 66, 'sphere': 118}, field_mae=0.001822, field_max=0.093954, surface_mae=0.001602, surface_max=0.012619, normal_rms=16.233°, normal_p95=30.800°, boundary_max=0.068549, boundary_normal_mismatch=8.80°, sign_mismatch=0.002137, candidate_evals=28086.

## Observed comparison

- Mean selection time: HRRC **0.252 s** vs baseline **0.569 s** (mean speedup **2.33×**, driven by 14,043 vs 28,086 candidate evaluations).
- HRRC has lower surface value RMS at budgets [32768, 49152]; lower mean normal error at budgets [16384, 32768, 49152]; lower seam value RMS at budgets [32768, 49152, 65536, 81920, 98304]; lower all-grid field RMS at budgets [81920].
- At the representative budget the HRRC partition has more finer regions and cheaper far-field linear models, while the all-family error-only baseline spends its bytes on quadratic models everywhere; HRRC boundary value RMS/max improves at the representative budget, but independent per-region selection increases cross-seam normal mismatch (no boundary coupling yet).

## Feature/portfolio summary

- HRRC candidate evaluations: **14043** (3 per region) vs baseline **28086** (all 6 per region).
- Mean retained Pareto frontier per region (HRRC): **2.91** of 3 evaluated candidates.
- Depth-4 region classes: `{'far_smooth': 3157, 'planar': 590, 'edge_high_freq': 183, 'smooth_curved': 166}`.
- Feature-conditioned portfolios (all depths): `{"('quadratic', 'spectral', 'trilinear')": 306, "('constant', 'linear', 'trilinear')": 3444, "('quadratic', 'trilinear', 'sphere')": 248, "('linear', 'quadratic', 'trilinear')": 683}`.

## Figures

- `docs/report/figures/prototypes/hrrc_error_map.png`
- `docs/report/figures/prototypes/hrrc_region_map.png`
- `docs/report/figures/prototypes/hrrc_pareto.png`
- `docs/report/figures/prototypes/hrrc_features.png`
- `docs/report/figures/prototypes/hrrc_model_mix.png`

## Limitations

- Python CPU prototype; evaluation cost is an abstract operation count, not a measured GPU latency.
- Candidate fitting uses uniform 5^3 probes per region, not near-surface weighting or multi-fidelity staged probes.
- Normal errors are measured against the 12,000 reference surface mesh normals; reference grid-gradient normal discretization floor is reported.
- Boundary error is measured on 2x2 samples per internal leaf face; it is an empirical seam mismatch, not a certified conservative bound.
- Sphere primitive is a local analytic sphere only; no CSG graph, shared dictionary, tensor-train, or parent residual family is implemented.
- Quantization is uniform FP16 per coefficient; no entropy coding, deduplication, or byte-level compression is applied.
- Budgets are limited to the achievable depth-4 octree byte range; max depth is fixed at 4 with 3,961 non-root regions.

JSON results: `assets/prototypes/hrrc_results.json`.
