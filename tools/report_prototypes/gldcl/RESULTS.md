# GLDCL Prototype Results

Reproducible prototype for **Geometric Language Discovery and Compilation Layer (GLDCL)** described in `docs/report/geometric_language_discovery.tex`.

## Reproduce

```bash
python3 tools/report_prototypes/gldcl/run_prototype.py
```

Dependencies: NumPy 2.5.3, Matplotlib 3.11.2, Python 3.12.4. Deterministic seed `20261227`. Measured total runtime: **30.08 s** (discovery A 2.01 s).

## Method

1. **Typed operator IR**: a straight-line typed operator body over Point → SDF, with named parameter schema, bounds, canonical SHA-256 hash, serialized definition (header + schema + 16 B/IR op + checksum) and instance record (16 B call + 4 B/param).
2. **Discovery**: a bounded warp grammar (`affine`, `shear_bend`, `twist_deg1/2/3`, `twist_quintic`, `twist_deg3_taper`) composed with a rounded-box primitive is fitted with deterministic multi-start Levenberg–Marquardt on training field samples only; candidates are accepted on held-out validation RMSE and selected by complexity/MDL.
3. **Compilation & execution**: the selected body is compiled to serialized definition/instance bytes, round-trip decoded, executed through the compiled evaluator (FP64 + FP32 tested), and cross-checked against analytic gradients and finite differences.
4. **Validation**: held-out field/surface/normal/sign metrics, AD-vs-FD derivative error, derivative vs reference gradient, conservative Lipschitz bound from the warp Jacobian, and conservative stepping ray audit.
5. **Baseline**: fixed-vocabulary hard-CSG approximation as union of K rotated rounded-box slices clipped by translated slabs (or thin-box union variant), bytes from the repository record sizes (40 B primitive def, 76 B instance, 16 B instruction); oracle slice angles used.
6. **Reuse**: the same discovered definition/body hash is reused on a second twisted rounded-box shape with refitted instance parameters.
7. **Second operator (smooth union)**: on an analytic LSE smooth-union reference of two fixed spheres, candidates `hard_union`, repository `sminPoly` (fitted k) and `lse_smin` (fitted k) are compared on held-out error; the LSE operator is compiled to a versioned definition and reused on a second sphere pair with refitted k.

## Key Results

### Shape A: discovery

| candidate family | train RMSE | val RMSE | val max | ops | params | 1-asset bytes |
|---|---:|---:|---:|---:|---:|---:|
| `affine` | 1.448e-01 | 1.449e-01 | 4.428e-01 | 8 | 4 | 290 |
| `shear_bend` | 1.446e-01 | 1.449e-01 | 4.491e-01 | 11 | 5 | 354 |
| `twist_deg1` | 1.231e-02 | 1.162e-02 | 7.163e-02 | 13 | 5 | 370 |
| `twist_deg2` | 1.230e-02 | 1.164e-02 | 6.965e-02 | 14 | 6 | 434 |
| `twist_deg3` **(selected)** | 4.381e-16 | 4.252e-16 | 1.665e-15 | 15 | 7 | 498 |
| `twist_quintic` | 1.127e-16 | 1.123e-16 | 5.551e-16 | 17 | 8 | 562 |
| `twist_deg3_taper` | 9.440e-17 | 9.397e-17 | 6.661e-16 | 17 | 8 | 530 |

Parameter recovery (selected cubic twist):

| parameter | ground truth | recovered | abs error |
|---|---:|---:|---:|
| `ex` | 1 | 1 | 0.00e+00 |
| `ey` | 0.55 | 0.55 | 0.00e+00 |
| `ez` | 0.75 | 0.75 | 2.22e-16 |
| `rad` | 0.12 | 0.12 | 1.71e-15 |
| `c1` | 0.75 | 0.75 | 1.11e-16 |
| `c2` | 0 | -2.83377e-17 | 2.83e-17 |
| `c3` | 0.2 | 0.2 | 2.78e-16 |

### Shape A: held-out validation and compiled model

- Field RMSE/max: **9.006e-09 / 1.433e-08**; sign agreement **100.000%**, IoU **1.000000**.
- Surface projection RMS/max: **7.975e-09 / 1.424e-08**; normal mean/max: **0.0000° / 0.0000°**.
- Derivative: AD vs central-FD max abs **1.166e-07**, RMS **1.696e-09**; model vs reference gradient max abs **7.358e-07**, mean angle **7.378e-07°**.
- Conservative bound: empirical max ||grad|| **1.759**, derived conservative bound **4.221** (holds: True), safe step scale **1/4.22**; validity class **B**.
- Conservative stepping audit: 160 rays, 160 hits, **0 overshoot violations**, min reference field **1.539e-03**.
- Compiled bytes: definition **454 B** (21 IR ops), instance **44 B**, one asset **498 B**; FP32 vs FP64 max abs **2.672e-07**, instance round-trip max abs **0.000e+00**.
- Evaluation time (50k points, median): **0.180 µs/sample**.

### Shape A: fixed-vocabulary baseline comparison

| representation | bytes | field RMSE | surface proj RMS | normal mean° | sign IoU | eval µs/sample |
|---|---:|---:|---:|---:|---:|---:|
| affine control (1 prim) | 132 | 0.1464 | 0.1253 | 24.8 | 0.6657 | 0.170 |
| **discovered fused op** | **498** | **9.01e-09** | **7.98e-09** | **1.38e-06** | **1.0000** | **0.180** |
| fixed slices intersect K=4 | 928 | 0.1381 | 0.0287 | 19.8 | 0.9037 | 0.639 |
| fixed slices intersect K=8 | 1792 | 0.1418 | 0.0119 | 17.5 | 0.9459 | 1.347 |
| fixed slices intersect K=16 | 3520 | 0.1460 | 0.0056 | 18.5 | 0.9768 | 2.609 |
| fixed slices intersect K=32 | 6976 | 0.1484 | 0.0028 | 19.2 | 0.9922 | 4.832 |
| fixed slices intersect K=64 | 13888 | 0.1495 | 0.0014 | 18.7 | 0.9948 | 10.095 |

Key observations: the discovered operator reaches numerical-precision field/derivative recovery at 498 B and 0.18 µs/sample, while the strongest fixed-vocabulary slice baseline (K=16 intersect, 3520 B) has field RMSE 0.1460, surface RMS 0.0056, normal mean 18.5° and 2.61 µs/sample. The fixed slice union retains internal CSG seam field error and stair-step normals even as K grows; its zero set improves only at large byte/time cost.

### Shape B: reused operator definition

- Reused body/definition byte-identical: **True** (SHA-256 `e521cd262523122e…`).
- Held-out B: field RMSE **2.029e-08**, surface RMS **1.960e-08**, normal mean **0.0000°**, sign IoU **1.000000**, time **0.171 µs/sample**.
- Shared representation bytes for two assets: **542 B** (per-asset separate would be 996 B); fixed-vocab K=16 two assets: **7040 B** (savings **92.3%**). Baseline K=16 for shape B: field RMSE 0.1191, surface RMS 0.0035, time 2.74 µs/sample.

### Second operator: generalized smooth union (LSE vs fixed `sminPoly`)

| candidate | fitted k | train RMSE | val RMSE | val max |
|---|---:|---:|---:|---:|
| `hard_union` | 0.00000 | 4.483e-02 | 4.044e-02 | 1.504e-01 |
| `smin_poly` | 0.65192 | 7.564e-03 | 7.729e-03 | 1.338e-02 |
| `lse_smin` **(selected)** | 0.22000 | 3.237e-14 | 3.089e-14 | 6.672e-14 |

Pair A held-out (two-sphere LSE reference, `k_true=0.22`):

| model | bytes | field RMSE | surface RMS | normal mean° | sign IoU | eval µs/sample |
|---|---:|---:|---:|---:|---:|---:|
| hard union | - | 0.0435 | 0.0342 | 5.63 | 0.8693 | 0.123 |
| fixed `sminPoly` (k=0.6519) | 280 | 0.0078 | 0.0082 | 1.91 | 0.9622 | 0.185 |
| **discovered LSE** (k=0.2200) | **442** | **3.96e-10** | **4.56e-10** | **2.19e-07** | **1.0000** | **0.185** |

- LSE parameter recovery: double abs error **9.62e-14**; FP32 serialized k=0.220000; AD-vs-FD max **3.03e-09**; derivative vs reference max abs **2.41e-09**.
- 1-Lipschitz validity: empirical max ||grad|| **1.0000** (bound 1.0 holds: True), class **A**.
- Cost trade-off: discovered LSE adds **162 B** (+57.9%) for the new operator definition, while measured CPU NumPy eval time is comparable (0.185 -> 0.185 µs/sample; GPU scalar exp/log cost not isolated). The fixed `sminPoly` cannot represent the LSE blend (error ~0.0078).
- Pair B reuse (`k_true=0.32`): recovered k **0.320000**, definition byte-identical **True**, field RMSE **3.18e-09**, surface RMS **3.68e-09**, time **0.192 µs/sample**; shared two-asset bytes **726 B** vs fixed `sminPoly` **560 B** (definition reuse saves 158 B vs duplicating definitions).

## Figures

- `docs/report/figures/prototypes/gldcl_candidate_discovery.png`
- `docs/report/figures/prototypes/gldcl_field_comparison.png`
- `docs/report/figures/prototypes/gldcl_validation.png`
- `docs/report/figures/prototypes/gldcl_cost_comparison.png`
- `docs/report/figures/prototypes/gldcl_smooth_union.png`

## Limitations

- Two discovered operator families: bounded twist warp fused with rounded box, and LSE smooth union; one reuse shape per operator.
- No rabbit mesh reference field, GPU shader compilation, SPIR-V/pipeline timing or full type-14 asset serialization was run; bytes and timings are CPU prototype proxies.
- The reference shapes are generated by formulas inside the candidate grammars (exact recovery is possible); this tests discovery/validation/compilation mechanics rather than unconstrained symbolic-regression expressiveness on organic meshes.
- The conservative Lipschitz bound is derived for the bounded query box and sampled rays; finite validation cannot prove global topology safety or absence of all singularities.
- Fixed-vocabulary slice baselines use oracle slice rotations from the reference twist profile to be favorable; their field/CSG seam artifacts and stair-step normals are inherent to the hard-union baseline.
- Smooth-union operands are fixed to the reference sphere primitives to isolate blend-operator discovery; optimizing operands would absorb part of the poly-smin residual error.
- The LSE smooth-union operator increases single-asset bytes by 162 B (+57.9%) versus the existing polynomial smooth op; its measured CPU NumPy evaluation time is comparable (~0.18 us/sample), and periodic/GPU scalar exp/log cost was not isolated; its benefit is accuracy/validity, and storage overhead only amortizes if the definition is shared or replaces many repeated blends.
- Evaluation timing excludes discovery/compile time (which is reported separately) and uses a single CPU machine, so it is not a GPU runtime claim.
- No bend/local-displacement operator or evolutionary multi-asset vocabulary outer loop was implemented in this prototype.
