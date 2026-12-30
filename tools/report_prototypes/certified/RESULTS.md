# CASL certificate prototype: reproducible results

Prototype for the Certificate-Aware SDF Layer (CASL) analysis in
`docs/report/certified_sdf_compression.tex`. All numbers below are measured by
running the code in this directory; none are hand-entered into the generator.
Only new files were added: `tools/report_prototypes/certified/`,
`assets/prototypes/certified_results.json`, and
`docs/report/figures/prototypes/certified_*.png`.

## Exact commands

```bash
cd /home/hdlrocha/sdf-compression
python3 tools/report_prototypes/certified/run_prototype.py
# optional component checks / asset audit printout:
python3 tools/report_prototypes/certified/casl_core.py
python3 tools/report_prototypes/certified/audit_sdfc.py
```

The main run took **5.27 s** total in this environment (synthetic cells 1.41 s,
rabbit cells 0.71 s, rest asset parsing/plotting; `runtime_seconds.total` in
the JSON). Environment recorded in the JSON: Linux 6.8 x86_64, 16 logical CPUs,
Python 3.12.4, NumPy 2.5.3, Matplotlib 3.11.2. Timings are single-process
Python/NumPy wall-clock timings, not C++/GPU timings.

## Implementation

Files:

- `casl_core.py`: outward-rounded `Interval` arithmetic (`math.nextafter`),
  analytic sphere/box/torus/plane SDFs with interval and vectorized evaluators,
  degree-2 local polynomial fitting/evaluation, 16-bit coefficient quantization
  matching `RecursiveBuilder`'s scheme, exact quadratic gradient bounds,
  degree-2 Bernstein conversion/degree elevation, interval and Bernstein
  poly-vs-trilinear bounds, dense sampled error, covering-radius helpers, and
  three packed CASL record layouts (16/24/48 bytes).
- `audit_sdfc.py`: decodes the dense rabbit reference grids from
  `assets/algorithms/none.sdfc` (FP32, 128^3) and
  `assets/algorithms/uniform16.sdfc` (FP16, 128^3), parses
  `recursive.sdfc` / `self_optimizing.sdfc` octree metadata and model
  descriptors, audits source constants, and builds the adversarial covering
  witness.
- `run_prototype.py`: runs all measurements, writes the JSON and the two PNG
  figures.

### Certified objects and methods

- **Local models**: least-squares degree-2 polynomials on the 5^3 builder
  lattice (same 10 monomials as recursive/self-optimizing quadratic models),
  quantized to 16-bit exactly in the builder's `step = max|c|/32767` style.
  Certificates bound the **stored quantized model** in exact real arithmetic.
  Quantization budget vs measured error is audited separately.
- **Interval bound**: residual `poly_interval - shape_interval` with outward
  rounding. Synthetic cells use uniform 4^3 subdivision. Rabbit cells use
  interval hull of the trilinear corner values on aligned grid subcells.
- **Bernstein bound**: degree-2 Bernstein coefficients of the polynomial minus
  (a) exact linear plane reference for synthetic planes, or (b) degree-2
  elevation of each trilinear grid subcell's degree-1 Bernstein corners for
  rabbit cells. The range bound is `max |Bernstein difference coefficient|`
  plus an explicit float64 forward-error pad.
- **Lipschitz covering bound**:
  `empirical_lattice_max + (L_ref + L_model) * r_cov + 1e-4`.
  `L_ref = 1` for exact synthetic SDFs, and `1.7320571099275879` for the rabbit
  grid (the builder's full-grid adjacent-difference formula, clamped >= 1).
  `L_model` is the exact maximum gradient norm of the quadratic over the cube
  (affine gradient attains its norm at a vertex). `L_ref` and `L_model` are
  rounded outward.
  - `r_cov` corrected: `sqrt(3) * H / (N-1)` = `0.4330127019 H` for N=5.
  - legacy: `kCoverRatio * H` from `RecursiveBuilder.cpp` /
    `SelfOptimizingBuilder.cpp` = `0.2165063509 H` (half the true radius).
- **Dense sampled error**: `17^3` points/cell for synthetic cells, `21^3`
  points/cell for rabbit cells. These are high-resolution empirical references,
  not exact global maxima; sound bounds are checked never to fall below them.

### Datasets

- **Synthetic**: 4 analytic 1-Lipschitz shapes (`sphere`, `box`, `torus`,
  `plane`), 4x4x4 = 64 cells per shape (256 cells), `H = 0.18`, world cells
  covering the normalized domain. Each cell has a fitted quadratic.
- **Rabbit**: 48 aligned blocks selected from the surface band of the decoded
  128^3 FP32 reference grid `none.sdfc` (`h = 0.00976378`, `gmin = -0.62`,
  `gmax = 0.62`): 24 blocks with `k_span = 2` (median node half `0.0097638`)
  and 24 blocks with `k_span = 4` (median node half `0.0195276`). These match
  the fine/median node scales of the committed recursive/self-optimizing rabbit
  assets (median node half `0.019375`).

## Measured results

Full raw metrics, per-method summaries, target sweeps and asset audits are in
`assets/prototypes/certified_results.json`.

### 1. Bound tightness (certified bound / dense sampled error)

All ratios are `bound / dense_actual_error`; a sound bound must be >= 1 for
every cell. `violations` counts cells where a bound was below the dense sample
maximum.

| Dataset | Method | Bound median | Ratio median | Ratio p90 | Ratio max | Violations | Gen median ms/cell | Full replay verify ms/cell |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Synthetic (256) | Interval, 4^3 subdiv | 0.177324 | 14.74 | 6.20e4 | 6.29e6 | 0/256 | 1.921 | 1.895 |
| Synthetic (256) | Lipschitz, corrected r | 0.176098 | 15.74 | 6.48e4 | 1.09e7 | 0/256 | 0.00198 | 0.000451 |
| Synthetic (256) | Lipschitz, legacy r/2 | 0.093693 | 8.37 | 3.24e4 | 5.46e6 | 0/256 | 0.000811 | 0.000290 |
| Synthetic plane (64) | Bernstein | 4.808e-6 | 1.000000015 | 1.000000032 | 1.000000092 | 0/64 | 1.451 | 1.389 |
| Rabbit (48) | Interval subcell | 0.016568 | 19.97 | 61.01 | 116.93 | 0/48 | 0.942 | 0.882 |
| Rabbit (48) | Bernstein | 9.248e-4 | 1.00000000004 | 1.079 | 1.394 | 0/48 | 4.655 | 4.564 |
| Rabbit (48) | Lipschitz, corrected r | 0.021133 | 21.61 | 55.89 | 122.02 | 0/48 | 0.00246 | 0.000391 |
| Rabbit (48) | Lipschitz, legacy r/2 | 0.011826 | 11.37 | 28.68 | 62.03 | 0/48 | 0.000631 | 0.000251 |

Notes:

- The large synthetic interval/Lipschitz p90 ratios are driven by plane cells
  where the fitted quadratic is nearly exact (dense error near machine
  precision) while conservative bounds remain ~1e-7-1e-1. Rabbit Bernstein is
  nearly exact on these quadratic/trilinear models (median ratio 1+3.6e-11,
  max 1.394).
- Rabbit by node scale: for `k_span=2` (`H` median 0.00976), median Bernstein
  bound 3.932e-4 (ratio 1.00000000005), corrected Lipschitz 0.01213, legacy
  0.006298. For `k_span=4` (`H` median 0.01953), median Bernstein bound
  1.918e-3 (ratio 1.00000000001), corrected Lipschitz 0.02576, legacy 0.01398.
- On these smooth quadratic fits the legacy half-radius bound did **not** fall
  below the dense-sampled error (0/256, 0/48). Its unsoundness is shown by the
  covering-radius witness and the committed-asset bound correction below: it is
  an invalid worst-case guarantee (it omits half the covering distance), not a
  guarantee that every smooth cell visibly violates it.

### 2. Quantization and verification audit

- Coefficient quantization budget (`0.501*step*10 + float32 pad`) dominates
  measured quantization error on all **304/304** cells. Budget median
  `2.567e-5` (max `1.329e-4`), measured error median `6.197e-6`
  (max `2.416e-5`); `max_ratio_budget_over_measured = 2314.6` (small measured
  denominators).
- Cheap verification (`unpack 24-byte indexed record` + `7^3` sample check):
  **304/304 passed**, median `0.168 ms/cell` (total 51.4 ms). This is a
  sanity/empirical check, not a proof; deterministic certifier replay is timed
  separately in the table above and every replay was consistent.
- Fit + 16-bit quantize: synthetic median `0.199 ms/cell` (total 53.5 ms);
  rabbit median `0.241 ms/cell` (total 11.6 ms).
- `uniform16` FP16 vs `none` FP32 rabbit grid: measured max vertex error
  `2.4414e-4` (mean `3.943e-5`), below the analytic half-ULP display bound
  `3.811e-4`; sampled trilinear error over 20,000 random points max
  `2.101e-4`, mean `1.981e-5`. Per-block vertex certification of uniform16 vs
  none dominates dense trilinear error on all 48 blocks (ratio min
  `1.000000000034`, max `1.0000000003` after outward padding).

### 3. Coverage / false-reject behavior

Threshold sweep semantics: `actual acceptable` means
`dense_actual_error <= tau`; `certified pass` means `bound <= tau`;
`coverage = P(bound <= tau | actual <= tau)`; `false reject` is
`actual <= tau < bound`; `false accept` is `bound <= tau < actual`.
Full 16-threshold sweep is in the JSON (`threshold_sweeps`).

Selected points (tau nearest `0.0030` and `0.02975`):

| Dataset / method | tau | actual pass rate | certified pass rate | coverage | false reject (of acceptable) | false accept fraction |
|---|---:|---:|---:|---:|---:|---:|
| Rabbit Bernstein | 0.003003 | 0.875 | 0.854 | 0.976 | 0.0238 | 0.0 |
| Rabbit Bernstein | 0.009452 | 1.000 | 1.000 | 1.000 | 0.0 | 0.0 |
| Rabbit Lipschitz corrected | 0.003003 | 0.875 | 0.000 | 0.0 | 1.0 | 0.0 |
| Rabbit Lipschitz corrected | 0.02975 | 1.000 | 0.958 | 0.958 | 0.0417 | 0.0 |
| Rabbit Lipschitz legacy | 0.009452 | 1.000 | 0.479 | 0.479 | 0.5208 | 0.0 |
| Rabbit interval subcell | 0.003003 | 0.875 | 0.000 | 0.0 | 1.0 | 0.0 |
| Synthetic plane Bernstein | 0.000954 | 1.000 | 1.000 | 1.000 | 0.0 | 0.0 |
| Synthetic all interval/lipschitz | 0.02975 | 0.688 | 0.000 | 0.0 | 1.0 | 0.0 |
| Synthetic all interval/lipschitz | 0.09363 | 1.000 | 0.000-0.031 | 0.0-0.031 | 0.969-1.0 | 0.0 |

- No sound method produced a false accept on the tested cells. The legacy
  bound also produced no false accept there because its bound was still above
  dense error on smooth fits; its false-accept window exists on the covering
  witness: for `e(x) = L dist(x, lattice)` with `H=L=1`, legacy bound `0.2166`
  is below actual `0.4330`, so any target in `(0.2166, 0.4330]` would falsely
  accept under legacy certification.
- Bernstein is the only tested method with high coverage at realistic targets
  (`tau ~ 0.003`); interval and Lipschitz covering reject almost all acceptable
  rabbit cells at `tau <= 0.0095`, illustrating the false-reject penalty of
  loose worst-case bounds.

### 4. Certificate bytes / overhead

Three packed, deterministic record layouts were actually packed and measured:

- `runtime`: 16 B (`status, method, sign_class, precision, eps, L, sign_margin`)
- `indexed`: 24 B (adds `node_id`, `eps_quant`, `eps_ref`)
- `full`: 48 B (adds 6-float self-contained domain box)

Per quadratic node (model bytes = recursive descriptor 32 B + packed 16-bit
quadratic coeffs 20 B = **52 B**):

| Record | Bytes | Overhead vs 52 B model | Overhead vs 60 B self-opt model |
|---|---:|---:|---:|
| runtime | 16 | 30.8% | 26.7% |
| indexed | 24 | 46.2% | 40.0% |
| full | 48 | 92.3% | 80.0% |

For the 304 tested cells: 15,808 model bytes vs 4,864 / 7,296 / 14,592
certificate bytes (30.8% / 46.2% / 92.3% if one certificate per cell).

Committed rabbit assets (one certificate per node, all nodes; certified-node
counts are almost identical because 29,160/29,161 and 29,680/29,681 nodes have
the certified-error flag):

| Asset | Asset bytes | FLDD bytes | Nodes | 16 B records | 24 B records | 48 B records | % asset (16/24/48) | % FLDD (16/24/48) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `recursive.sdfc` | 4,049,507 | 1,265,316 | 29,161 | 466,576 B | 699,864 B | 1,399,728 B | 11.52 / 17.28 / 34.57% | 36.87 / 55.31 / 110.62% |
| `self_optimizing.sdfc` | 4,559,400 | 1,732,220 | 29,681 | 474,896 B | 712,344 B | 1,424,688 B | 10.42 / 15.62 / 31.25% | 27.42 / 41.12 / 82.25% |

For `uniform16.sdfc` (4,582,447 B asset, 4,194,368 B dense field, 127^3 =
2,048,383 cells): one whole-grid 16/24/48 B certificate is 0.00038 / 0.00057 /
0.00114% of the field, while a naive per-cell certificate would be 32.8 / 49.2 /
98.3 MB = 781 / 1172 / 2344% of the field. Per-cell certificates are only
viable with regional sharing/selective retention.

### 5. Covering-radius audit (RecursiveBuilder / SelfOptimizingBuilder)

Source constant check (read-only):

- `RecursiveBuilder.cpp` line 21: `kLatticeN = 5`,
  `kCoverRatio = 0.8660254037844386/(N-1) = 0.2165063509`;
  using `rLat = kCoverRatio * half` gives `0.216506 H` vs true
  `sqrt(3)H/(N-1) = 0.433013 H` (`factor_true_over_used = 2.0`), and the
  covering formula use was found. **Invalid by a factor of two.**
- `SelfOptimizingBuilder.cpp` line 23: identical constant/formula,
  factor 2.0. **Invalid by a factor of two.**
- `SymbolBuilder.cpp` line 30: `kPatchN = 4`, `kCoverRatio = 0.5773502692`
  matches true `sqrt(3)/(4-1) = 0.5773502692`. **Correct.**

Analytic / empirical witness:

- 5^3 lattice spanning `[-H,H]^3` has spacing `H/2`, true covering radius
  `sqrt(3)H/4 = 0.4330127 H`; legacy uses `0.21650635 H`.
- Adversarial Lipschitz witness `e(x) = L * dist(x, lattice)` (H=L=1, zero at
  all 125 samples, Lip=L): dense 33^3 max error `0.4330127` matches true
  radius; legacy bound `0.216606` (with `+1e-4` floor) underbounds by
  `1.999x`; corrected bound `0.433113`.

Committed-asset bound correction (`L_ref = 1.732057` from the decoded rabbit
grid; stored descriptor bounds reconstructed with legacy formula to median
relative error `1.25e-4` / `1.30e-4`, explained by FP16-stored `totalLip`):

| Asset | Certified nodes | Stored certBound median (p90) | Corrected certBound median (p90) | Covering deficit median | Relative increase median / mean / p90 / max |
|---|---:|---:|---:|---:|---|
| `recursive.sdfc` | 29,160 | 0.030045 (0.054782) | 0.057352 (0.105344) | 0.027306 | 90.6% / 90.5% / 94.6% / 99.4% |
| `self_optimizing.sdfc` | 29,680 | 0.028587 (0.052991) | 0.055450 (0.101882) | 0.026863 | 93.9% / 93.5% / 97.5% / 99.4% |

Target-gate flips (count of stored `certBound <= tau` but corrected bound `> tau`):

| tau | Recursive stored -> corrected (flips) | Self-optimizing stored -> corrected (flips) |
|---:|---|---|
| 0.004 | 0 -> 0 (0) | 0 -> 0 (0) |
| 0.01 | 0 -> 0 (0) | 0 -> 0 (0) |
| 0.02 | 725 -> 0 (725) | 1,632 -> 0 (1,632) |
| 0.03 | 14,531 -> 73 (14,458) | 16,387 -> 91 (16,296) |
| 0.04 | 21,083 -> 1,420 (19,663) | 22,089 -> 2,212 (19,877) |
| 0.06 | 27,051 -> 15,891 (11,160) | 27,768 -> 17,225 (10,543) |
| 0.10 | 28,702 -> 25,540 (3,162) | 29,262 -> 26,469 (2,793) |

(At tau = 0.004 no node passes either bound because the committed assets'
minimum stored certBound is 0.01191 / 0.01213.)

## Figures

- `docs/report/figures/prototypes/certified_tightness.png`: median/p90 bound
  tightness ratios by method/dataset; certified-vs-dense-error log scatter;
  false-reject curves; generation and full-replay verification times.
- `docs/report/figures/prototypes/certified_covering_audit.png`: legacy vs
  true covering radius and adversarial witness; committed rabbit stored vs
  corrected bound medians/p90; relative bound increase; certificate bytes as
  percent of asset for per-node records.

## Limitations

- Dense sampled errors (`17^3` synthetic, `21^3` rabbit) are empirical
  high-resolution references, not exact global maxima; all sound bounds were
  checked not to fall below them (0 violations), but a bound's mathematical
  validity rests on interval/Bernstein/covering assumptions, not on sampling.
- Certificates bound the real-valued stored quantized model in CPU float64.
  GPU binary32/transcendental evaluation, shader rounding and reduced-precision
  paths are not certified here.
- Interval subdivision is deliberately simple/naive and loose; Taylor models,
  adaptive branch-and-bound, gradient/Hessian certificates, spectral/wavelet,
  symbol dictionary and type-14 instruction abstract interpretation were not
  implemented.
- Only quadratic polynomial models on a 5^3 lattice are fitted/certified.
  Parent/residual composition, LOD blending, transition proofs, sign/topology/
  normal guarantees, and adaptive/symbol assets are out of scope.
- Rabbit cells are a surface-band sample of aligned grid blocks (`k_span=2,4`),
  not a uniform volume sample. The committed recursive/self-optimizing audit
  reconstructs/repairs stored descriptor bounds from stored metadata and the
  covering formula; it does not re-evaluate the full compressed rabbit field.
- `L_ref` in the covering formula is the builder's global grid-difference
  bound; tighter local/trilinear derivative bounds could reduce the gap.
- Timings are single-process Python/NumPy wall-clock measurements on the JSON-
  reported CPU; they are not C++/GPU performance claims.

## Prompt 05 addendum (certified geometry & topology preservation)

The Prompt 05 audit corrected the production covering-radius constant in
`src/compression/RecursiveBuilder.cpp` and `SelfOptimizingBuilder.cpp`: both now
use the shared `certTrueCoveringRadius` / `sqrt(3)H/(N-1)` radius (the legacy
half-radius expression was removed). New quantization-aware formats, rigorous
Taylor models with sqrt composition, adaptive branch-and-bound, conservative sign
classification, zero-set isotopy conditions, LOD interpolation and GPU numerical
validation are implemented in `tools/report_prototypes/certified/cert_models.py`,
`src/compression/Certification.{hpp,cpp}` and the combined experiment
`tools/report_prototypes/certtopo/run_certtopo.py` (results:
`assets/prototypes/certtopo_results.json`, report:
`docs/report/certified_geometry_topology.tex`). The historical numbers in this
CASL RESULTS.md are from the pre-correction audit and are kept for provenance;
the new experiment measures the corrected implementation and still distinguishes
empirical checks from mathematical certificates.
