# Mathematical Basis Benchmark Laboratory — Implementation Plan

Status: implementation plan and protocol for Prompt 02 against repository HEAD `80c1143`
(after the Prompt 01 report). Research prototypes only; no production codec, Vulkan shader,
FLDD layout, `.sdfc` format or `assets/algorithms/comparison.json` change.

## 1. Repository audit and reusable infrastructure

Verified at HEAD `80c1143`:

- Production codecs remain unchanged: 24 codecs in `CodecRegistry`, `.sdfc` v1.6, evaluator
  types 0–14, `assets/algorithms/comparison.json` is the single 24-codec rabbit experiment.
- Existing prototype conventions live under `tools/report_prototypes/<slug>/` with a runner,
  `RESULTS.md`, optional unit tests, raw JSON in `assets/prototypes/<slug>_results.json`, and
  figures in `docs/report/figures/prototypes/`.
- `scripts/generate_prototype_report.py` reads `assets/prototypes/<slug>_results.json`,
  writes `docs/report/unified/prototype_results.tex`, `docs/PROTOTYPE_RESULTS.md` and the web
  index `assets/prototypes/index.json`. A new prototype requires registration in `ORDER`, `META`
  and `PROTOTYPE_INFO` (and curated metric extraction in `curate_metrics`).
- Reusable readers/evaluators inspected:
  - `tools/report_prototypes/mesp/sdfc_io.py`: CRC-validated `.sdfc` reader for dense FLDD
    grids, RSFC surface samples/normals, and trilinear grid sampling.
  - `tools/report_prototypes/hrrc/hrrc_prototype.py`: standalone rabbit dense-grid decode,
    trilinear sampling and reference surface reader.
  - `tools/report_prototypes/certified/casl_core.py`: lattice generation, monomial quadratic
    basis, quantization audit, Lipschitz/covering formulas and Bernstein-bound reference
    (reused conceptually; not duplicated as a new certificate prototype).
  - `tools/report_prototypes/xdf/xdf_prototype.py`: sparse parent-predictive octree and
    state-carrying traversal prototype (reused conceptually for residual hierarchy protocol).
  - `tools/report_prototypes/mesp/sdfc_io.py` exposes the Stanford rabbit reference grid and
    `assets/algorithms/none.sdfc` RSFC 12,000 surface samples. `rabbit.obj` is available for
    exact triangle-mesh distance validation subsets.
- Dependencies available in the environment: Python 3.12, NumPy 2.5.3, Matplotlib 3.11.2,
  Pillow 13.0.0. SciPy is not installed; all numerical linear algebra/SVD/BVH/triangulation is
  implemented with NumPy + standard library to keep the prototype reproducible.
- Existing reports/prototypes already cover certification (CASL), execution-aware hierarchy
  (XDF), regional selection (HRRC), paged runtime (CPSR), minimal programs (MESP) and traversal
  (SAIT). This laboratory does not repeat them; it benchmarks local mathematical bases under the
  same protocol and writes its own result file/report.

## 2. Prototype architecture

Directory: `tools/report_prototypes/basis/`

| File | Responsibility |
|---|---|
| `common.py` | Deterministic environment, SDFC decoder, synthetic/analytic shape reference fields, rectangle/octree partition builder, sample/validation generation, metrics (SDF/surface/normal/sign/IoU), binary serialization helpers, quantization modes, Lipschitz/covering bounds, mesh BVH exact-distance validator, operation counters, deterministic seeds. |
| `models.py` | Common local-model interface and implementations: constant/linear/quadratic baselines, Hermite shared-vertex and tricubic Hermite, Chebyshev/Legendre sparse total-degree models, Bernstein tensor model, Wendland compact RBF, local tensor-train model. Each supports fit, value, analytic gradient, coefficient export/import, op counts, derivative/range bounds, quantization error bounds and sparse masks. |
| `serialization.py` | Deterministic binary asset export/import for flat leaf-only and hierarchical residual assets, tree metadata, model payloads, shared Hermite vertex pools, quantization modes (`fp32`, `fp16`, `int16`, `int8`, `sparse_int16`, `sparse_int8`), actual byte measurement and round-trip verification. |
| `experiment.py` | Runs the identical multi-geometry experiment: partitions, local fits, flat and hierarchical assets, held-out metrics, quantization sensitivity, progressive activation, boundary continuity, exact-mesh validation subset for the rabbit, timing and operations. Writes figures and `assets/prototypes/basis_results.json`. |
| `run_basis.py` | Reproducible CLI entry point (`python3 tools/report_prototypes/basis/run_basis.py`), with optional `--quick` and explicit seed/geometry flags for development; full run is deterministic. |
| `test_basis.py` | Unit tests: analytic gradients vs numerical derivatives, evaluation, boundary/degenerate/singular input, quantization round-trips, serialization determinism, held-out evaluation, invalid patterns, sparse masks/dictionary behavior. |
| `RESULTS.md` | Methods, exact commands, environment/seed, measured findings, limitations. |

No existing production files are imported for mutation. Only reads of `assets/algorithms/none.sdfc`,
`rabbit.obj` and existing docs are performed; writes are limited to this prototype directory,
`assets/prototypes/basis_results.json`, `docs/report/figures/prototypes/basis_*.png`,
`docs/report/mathematical_basis_benchmark.tex`, its PDF, and the normal report/web/timeline
publishing outputs.

## 3. Deterministic identical experimental protocol

### 3.1 Geometries and reference definitions

All geometries share the normalized domain `[-0.62, 0.62]^3` (the rabbit grid domain):

1. **Stanford rabbit** (`rabbit.obj` / `assets/algorithms/none.sdfc`): field value = the
   128³ trilinear reference grid sampled exactly as production; surface samples/normals = the
   committed 12,000 RSFC mesh samples. Exact triangle-mesh closest-point distance is additionally
   evaluated for a deterministic held-out subset (512 volume + 512 surface samples) with a
   BVH triangle query; sign for the exact subset uses reference-grid parity (documented), so the
   report clearly separates trilinear-grid metrics from exact-mesh distance queries.
2. **Sphere** (radius 0.42, offset center).
3. **Box** (half extents 0.38, 0.27, 0.33).
4. **Torus** (major 0.34, minor 0.12).
5. **Capsule** (half-height 0.30, radius 0.17 along y).
6. **Thin slab** (box half extents 0.46, 0.045, 0.40).
7. **Disconnected geometry** (three disjoint spheres of radii 0.17/0.20/0.13 at separated centers).
8. **High-curvature geometry** (thin torus major 0.33, minor 0.055).

Synthetic references are exact analytical SDF functions with exact analytical gradients; the
rabbit reference is the committed trilinear grid with central derivative for vertex Hermite
data and RSFC normals for surface-normal metrics. Surface zero metrics use the mesh surface
samples (true SDF = 0 for analytic shapes; RSFC for rabbit).

### 3.2 Partition, training and held-out sets

- **Shared partition:** for every geometry, build one deterministic adaptive octree by
  error-driven subdivision using a model-independent trilinear interpolation error probe on
  `3^3` cell probes. Split the currently worst leaf until 127 leaves (or error below
  `0.0015`, or max depth 4), using a priority queue; keep all internal+leaf nodes. Every method
  and baseline uses exactly this tree and these leaves.
- **Common local training samples:** every leaf is fitted on the same `5^3` uniform local
  lattice `u ∈ {-1,-0.5,0,0.5,1}^3` (125 scalar reference samples per cell). Hierarchical
  children fit the residual `F - D_parent` on the same 125 local points. Hermite uses the
  corner subset and derives gradients from the same scalar samples via deterministic 5-point
  finite-difference weights on the `5^3` lattice (no external gradient leakage into fitting).
- **Independent validation/test sets:** deterministic seeded per geometry:
  - 2,000 uniform volume points in the domain; 2,000 near-surface points (`surface sample +
    normal * offset`, offset uniform `[-0.08,0.08]`, seeded), total 4,000 held-out points.
  - Surface samples: synthetic shapes have deterministic 1,200 area/parameter surface samples
    with exact analytic normals; rabbit uses the committed 12,000 RSFC surface samples/normals.
  - Occupancy IoU on a deterministic `24^3` grid of cell centers in the domain (same points
    for every method).
  - Rabbit exact-mesh subset: 512 deterministic held-out volume points and 512 surface samples
    queried against `rabbit.obj` with a BVH exact closest-triangle-distance query.
- **Seed:** base seed `20261230`; per-geometry offsets deterministic; all sampling/permutations
  use NumPy `default_rng` with recorded seeds.

### 3.3 Implemented representations

Baselines:
1. **Constant** (1 coefficient).
2. **Linear monomial** (4 coefficients).
3. **Quadratic monomial** (10 total-degree terms; reproduces production local quadratic).
4. **Parent-predicted quadratic residual** (hierarchical octree root/child additive residual
   with the same local quadratic basis and 5³ fit; evaluated as path sum, matching the
   production recursive residual definition as closely as the research framework allows).

Candidates:
1. **Hermite shared vertices** — 8 shared corner values + 3 corner gradients per vertex;
   full tensor-product tricubic Hermite basis with mixed/third derivatives derived from the
   corner gradients, shared vertex pool deduplicated within sibling/leaf context, cell→vertex
   indices; analytic gradient of the cubic patch. Also **Hermite tricubic 64** — local 64-term
   full tensor Hermite LS fit (no shared vertices) for the tricubic comparison.
2. **Chebyshev** — total-degree adaptive degree 1–4, stable three-term recurrence, sparse term
   masks, analytic derivative recurrence.
3. **Legendre** — same protocol with Legendre recurrence, analytic differentiated recurrence.
4. **Bernstein** — tensor-product adaptive degree 1–3, de Casteljau value evaluation,
   derivative control-net analytic gradient, convex-hull value bounds, difference-net
   derivative bounds, quantization-safe control-net error propagation, subdivision-compatible
   storage; sparse control-coefficient masks option.
5. **Compact Wendland RBF** — 9 fixed shared centres (8 inset corners + origin), compact
   `φ_{3,1}` support with adaptive support radius selected per cell from a fixed candidate set,
   optional linear polynomial reproduction, sparse local neighbourhood evaluation, analytic
   gradient formula, fixed shared template dictionary stored once.
6. **Local tensor-train (TT)** — 5³ local tensor TT-SVD with adaptive rank 1–3, quantized cores,
   factored separable multilinear evaluation at arbitrary local points (two active axis weights
   per query) and analytic gradient via differentiated interpolation weights; compared with
   dense local tensor and the field's low-rank behavior. HT/CP are not implemented to avoid
   adding theoretically unstable/untested variants; rationale is documented.

Model interface (all classes implement the same methods):
`fit(u_samples, values, options)` / `fit_from_field(...)`, `value(u)`, `gradient(u)` (local
coordinates; asset wrapper maps to world and scales by `1/h`), `coefficient_vector()` /
`from_coefficients(...)`, `parameter_count()`, `nonzero_count()`, `serialize_meta()` /
`deserialize_meta()`, `storage_quantize(mode)`, `quantization_error_bound(...)`,
`value_range_bound()`, `gradient_bound_local()`, `operation_counts(active_fraction=1.0)`,
`model_name`.

### 3.4 Quantization and storage modes

Every fitted asset is exported and imported through real deterministic binary blobs for:
`fp32`, `fp16`, `int16` (adaptive per-model scale), `int8` (adaptive per-model scale),
`sparse_int16` and `sparse_int8` (same adaptive fixed-point scale plus deterministic relative
magnitude mask: keep coefficients with `|c| >= 0.01 * max_abs`, bit-packed mask, omitted
coefficients decoded as zero). For Hermite shared-vertex pools the pool uses a per-pool adaptive
scale; RBF centre template is a shared dictionary stored once; TT cores use per-model scale with
explicit ranks; sparse mode applies the same rule to every scalar parameter vector. Actual
serialized bytes are measured from the produced binary blob, including magic/header, node/cell
metadata, model metadata, indices, masks, scales and coefficients. Import reconstructs an
asset and is validated against the fitted/quantized model on held-out points; deterministic
re-export is checked byte-identical.

### 3.5 Flat versus hierarchical residual experiment

For every geometry and representation:
- **Flat leaf-only:** each of the 127 leaves independently fits the absolute field on the same
  125 local samples. Evaluation maps a point to its leaf and evaluates that leaf model.
- **Hierarchical additive residual:** every node in the same tree fits a correction relative to
  its inherited parent field (`D_child = D_parent + R_child`); root fits absolute. Evaluation
  sums ancestor corrections along the root-to-leaf path. LOD depth cutoffs `d=0..maxDepth`
  provide multi-level reconstruction and progressive validation; we record every depth's
  coefficient count, serialized bytes, held-out error and surface error.
- Compare total coefficients, nonzero coefficients, serialized bytes and measured geometry
  at matched error; explicitly report whether hierarchical residual fitting reduces total
  coefficients (it may not because internal models add overhead; this is measured, not assumed).
- Progressive coefficient activation experiment: for Chebyshev, Bernstein and TT on the rabbit
  flat asset, sort coefficients/ranks by magnitude/energy and evaluate prefixes (25/50/75/100%)
  with mask; report error vs active fraction and active byte share.

### 3.6 Metrics and safety fields

Per representation, geometry, mode (and flat/hierarchical):
- Geometry: held-out SDF RMS/max; surface RMS/max; normal mean/max angular error; sign mismatch
  rate; occupancy IoU.
- Efficiency: coefficient count, nonzero count, actual serialized bytes, compression versus
  dense 128³ FP32 grid (8,388,608 B) and versus raw FP32 coefficients, fitting time, asset
  evaluation and analytic gradient CPU time (µs/query, repeated/median), theoretical value and
  gradient operation counts, coefficient loads, branching/divergence class.
- Safety: empirical local error bound (max over leaf-held-out/local samples), conservative
  approximation bound relative to reference (`e_fit + (L_ref + L_model) * r_cover` with
  corrected 5³ covering radius `r_cover = sqrt(3)/4 * h` in world units, under the explicitly
  stated Lipschitz assumption on the reference field and real-arithmetic evaluation), model
  range/derivative bounds from Bernstein/control-net or triangle/multilinear bounds,
  quantization coefficient sensitivity bound, measured quantization error after decode, sign
  preservation at held-out points, and adjacent-cell boundary value/gradient discontinuity
  metrics. Never label empirically sampled maxima as certified bounds; separate `empirical_*`
  and `conservative_*` fields.

### 3.7 Execution-oriented analysis

Each family reports estimated value/gradient arithmetic operations, coefficient loads, register
pressure class, branch/loop behavior, neighbourhood access pattern, SIMD/SIMT suitability,
fixed-size kernel feasibility, packed-page potential and analytic-gradient reuse potential.
All timings are CPU/Python wall-clock measurements and are explicitly not GPU timings.

## 4. Publication and validation plan

1. Run full deterministic benchmark and generate `assets/prototypes/basis_results.json`,
   `docs/report/figures/prototypes/basis_*.png`, `tools/report_prototypes/basis/RESULTS.md`.
2. Write standalone LaTeX report `docs/report/mathematical_basis_benchmark.tex` with methodology,
   mathematical definitions, measured tables, limitations, ranking and recommended next steps;
   compile PDF (author metadata `Henrique Lopes Rocha`, URL on next line, PDF author metadata).
3. Integrate into the unified paper via `scripts/generate_prototype_report.py` registration
   (ORDER/META/PROTOTYPE_INFO/curated metrics), update unified abstract/counts and web counts
   where appropriate, rebuild unified paper and all individual PDFs, update web/index and
   verify Vite build.
4. Unit tests under `tools/report_prototypes/basis/test_basis.py`; run and record.
5. Archive standalone + updated unified PDF in `~/timeline/reports`, add English and European
   Portuguese timeline entries (and French if maintained), update timeline README counts,
   rebuild timeline/RSS, verify feed/live PDFs, push both repos, verify live `gh-pages` sites.
6. Do not modify production benchmarks/codecs/shaders/serialization; keep this prototype as an
   independent problem-class section.

## 5. Risks and decision boundaries

- If CPU/Python timings or small 5³ fitting nodes bias rankings, report both theoretical
  operation counts and measured CPU times, and leave GPU implementation as a later decision.
- If no candidate beats the parent-predicted quadratic baseline on measured bytes/error/time,
  report that honestly and identify whether the limitation is representation accuracy,
  quantization, metadata overhead or evaluation cost.
- Exact mesh validation is a subset due to CPU cost; full rabbit comparison remains trilinear
  reference-grid based like the production benchmark, and this distinction is reported.
