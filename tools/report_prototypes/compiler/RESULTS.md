# SDF Compiler MVC Prototype — Results

**Status:** measured research prototype (Python/NumPy CPU). **Report:** `docs/report/sdf_compiler_architecture.tex` (MVC).

## Method

This directory contains a self-contained reproducible prototype of the report's minimum viable compiler path:

- `sdf_ir.py`: typed immutable SDF-IR DAG with primitives (sphere, ellipsoid, capsule, plane), inverse transforms (`translate`, `rotate_y`, `scale_point`, `fold_x`, `repeat`), hard/smooth CSG, scalar/vector arithmetic, local polynomial (`poly`), parent/child `residual`, and `gradient` derivative nodes; deterministic structural digests/hash-consing, per-node validity/derivative metadata and validation.
- `passes.py`: real passes — constant folding, algebraic simplification/identities, canonicalization (associative/commutative/idempotent flatten/sort/dedup, smooth-$k=0$ lowering, polynomial term fusion, angle normalization), CSE/hash-consing rebuild, DCE, and forward-mode derivative/gradient compilation (symbolic dual propagation over the DAG generating explicit vector/arithmetic IR).
- `model.py`: representative rabbit-like analytical/hybrid model (body/head ellipsoids, rotated body, eye sockets smoothed out of head, muzzle/tail spheres, mirrored ear/leg capsules via `fold_x`, cubic polynomial residual, redundant transforms/algebra, dead debug branch and gradient node). It is calibrated to the normalized bounds of `rabbit.obj` (not a mesh-fitted reconstruction).
- `lower.py`: lowers IR to a linear SSA instruction program with deterministic binary encoding and a vectorized NumPy executable evaluator; also matches the runtime's tetrahedral 4-tap finite-difference normal stencil (`e=0.03`) for comparison.
- `run_prototype.py`: builds baseline and optimized IR, runs passes, validates equivalence, derivative accuracy (central finite differences `h=1e-5`), timing, and writes JSON/figures/this file.

### Reproduce

```bash
cd /home/hdlrocha/sdf-compression
PYTHONDONTWRITEBYTECODE=1 python3 tools/report_prototypes/compiler/run_prototype.py
```

Runtime is a few seconds on CPU; outputs are `assets/prototypes/compiler_results.json`, `docs/report/figures/prototypes/compiler_*.png` and this `RESULTS.md`.

## Measured Results

### IR / instruction / bytes

| Metric | Baseline IR | Optimized IR | Change |
|---|---:|---:|---:|
| Field-reachable IR nodes | 42 | 27 | -35.7% |
| Field instructions (lowered SSA) | 42 | 27 | -35.7% |
| Field IR serialized bytes | 4601 | 3135 | -31.9% |
| Field program binary bytes | 1018 | 794 | -22.0% |
| Whole-module nodes (incl. dead/gradient) | 48 | 246 | derivative graph expanded explicitly |
| Whole-module IR bytes | 5264 | 24814 | includes compiled gradient DAG |

Derivative compilation replaced the single unresolved `gradient` node with an explicit analytic gradient program: **242 instructions**, **4295 bytes**, 242 IR nodes. A 4-tap finite-difference normal requires 4 field evaluations (`4 x 27 = 108 field instructions`, `3176` field-program bytes plus combination ops); the fused analytic gradient program is larger in instruction count but evaluates each primitive once and fuses value+gradient, measured latency is near parity/slightly slower (**0.99x** vs 4-tap FD) in this CPU NumPy prototype despite much lower derivative error.

### Pass pipeline (selected evidence)

| Pass | Nodes in | Nodes out | Key measured effect |
|---|---:|---:|---|
| constant_fold | 48 | 48 | folded_total=9 |
| algebraic_simplify | 48 | 44 | rewrites_total=4; rules=add_zero_right:1, mul_one_right:1, union_idempotent:2 |
| canonicalize | 44 | 45 | rewrites_total=3; rules=mul_assoc_flattened:0, poly_terms_combined:1, poly_zero_terms_dropped:1, smooth_k0_lowered:1 |
| constant_fold | 45 | 45 | folded_total=10 |
| algebraic_simplify | 45 | 45 | no change |
| canonicalize | 45 | 46 | rules=mul_assoc_flattened:0, union_assoc_flattened:0 |
| cse | 46 | 37 | merged_duplicate_nodes=9 |
| dce | 37 | 28 | dead_nodes_removed=9 |
| derivative_compile | 28 | 286 | gradient_nodes_replaced=1; generated_derivative_nodes=259 |
| constant_fold | 286 | 286 | folded_total=32 |
| algebraic_simplify | 286 | 298 | rewrites_total=56; rules=vadd_vec3_sparse:16, vscale_combine:6, vscale_const_vector:19, vscale_vec3:10, vsub_zero_right:5 |
| canonicalize | 298 | 298 | rewrites_total=2; rules=add_assoc_flattened:0, mul_assoc_flattened:2, union_assoc_flattened:0 |
| constant_fold | 298 | 297 | folded_total=34 |
| algebraic_simplify | 297 | 296 | rewrites_total=1; rules=vadd_zero_left:1 |
| canonicalize | 296 | 296 | rewrites_total=2; rules=add_assoc_flattened:0, mul_assoc_flattened:2, union_assoc_flattened:0 |
| cse | 296 | 296 | no change |
| dce | 296 | 246 | dead_nodes_removed=50 |

Total pass pipeline: **32.69 ms** over 18 passes (derivative compilation 2.92 ms).

### Field / surface equivalence (baseline vs optimized)

| Metric | Value |
|---|---:|
| Field samples | 100,000 random domain points (seed 20261227) |
| Field max abs difference | 4.441e-16 |
| Field RMS difference | 3.180e-17 |
| Field mean abs difference | 1.100e-17 |
| Non-finite evaluations | 0 |
| Ray-found surface points | 512 / 512 rays |
| Surface field diff max / RMS | 5.802e-17 / 1.420e-17 |
| Surface optimized residual max / RMS | 8.747e-17 / 3.061e-17 |
| Surface displacement estimate mean / RMS / max | 2.629e-17 / 3.231e-17 / 9.612e-17 |
| Normal angle baseline 4-tap vs optimized analytic mean / median / p95 / max | 6.136° / 3.609° / 18.832° / 60.305° |

### Derivative validation vs central finite differences (`h=1e-5`)

| Comparison | Mean ° | Median ° | p95 ° | Max ° | Gradient max abs comp err | Non-finite |
|---|---:|---:|---:|---:|---:|---:|
| Analytic vs central FD — random (2048) | 3.087e-07 | 0 | 1.207e-06 | 0.0001342 | 3.851e-06 | 0 |
| Analytic vs central FD — surface (512) | 2.747e-07 | 0 | 1.207e-06 | 4.518e-06 | 5.344e-08 | 0 |
| 4-tap (`e=0.03`) vs central FD — random | 3.779 | 2.061 | 13.2 | 48.47 | 7.470e-01 | 0 |
| 4-tap (`e=0.03`) vs central FD — surface | 6.136 | 3.609 | 18.83 | 60.3 | 5.527e-01 | 0 |

Derivative compilation is validated against high-accuracy central differences and is orders of magnitude closer to the reference than the fixed wide 4-tap stencil on this model.

### Evaluation time (CPU NumPy, 100,000 points, median of 7)

| Program | Median ms | µs / point | Speedup |
|---|---:|---:|---:|
| Baseline field | 55.646 | 0.556 | 1.00x |
| Optimized field | 48.819 | 0.488 | 1.14x |
| Optimized analytic gradient | 207.630 | 2.08 | 0.99x vs 4-tap |
| 4-tap finite-difference gradient | 205.816 | 2.06 | 1.00x baseline for gradient |

Environment: Python 3.12.4, NumPy 2.5.3, Matplotlib 3.11.2, CPU `AMD Ryzen 9 6900HX with Radeon Graphics`, Linux-6.8.0-155-generic-x86_64-with-glibc2.39. No GPU execution was performed.

## Figures

- `docs/report/figures/prototypes/compiler_pipeline_stats.png`
- `docs/report/figures/prototypes/compiler_equivalence_error.png`
- `docs/report/figures/prototypes/compiler_derivative_validation.png`
- `docs/report/figures/prototypes/compiler_timing.png`
- `docs/report/figures/prototypes/compiler_model_slice.png`

## Limitations / prototype scope

- Research prototype scope: Python/NumPy CPU implementation under tools/report_prototypes/compiler/; it does not modify or link the C++/Vulkan runtime and does not emit or read .sdfc v1.6 assets.
- The representative model is a rabbit-like analytical/hybrid expression graph calibrated to the normalized rabbit.obj bounding box, not a fitted reconstruction of the Stanford bunny mesh; therefore mesh-surface error is not claimed.
- Lowering targets a linear SSA register program with a NumPy vectorized interpreter, not FLDD type-14 bytecode or GLSL/SPIR-V; instruction/byte counts are prototype-specific and not directly comparable to GPU SASS/SPIR-V sizes.
- Passes are exact algebraic rewrites except for floating-point reordering in associative add/mul/union canonicalization (measured field max/RMS difference is reported), and derivative rules are subgradient/branch-selected at hard CSG/abs/min/max/fold seams rather than globally differentiable certificates.
- No e-graph equality saturation, representation selection/Pareto search, quantization, LOD hierarchy, content-addressed cache, or runtime shader JIT is implemented; the IR subset covers the prototype's analytical/hybrid nodes and derivative rules only.
- Timing is CPU NumPy interpreter time on one machine and includes Python/NumPy dispatch overhead; GPU occupancy/register pressure outcomes are not measured and must not be inferred.
- Derivative validation is empirical on sampled random and ray-found surface points against central finite differences (h=1e-5); it is not a formal proof, and hard CSG seams/medial axes have pointwise subgradient ambiguity.
- The 4-tap reference matches the shader's fixed tetrahedral e=0.03 stencil; its larger angular error reflects the wide stencil on small features and is expected to be geometry/scale-dependent.
