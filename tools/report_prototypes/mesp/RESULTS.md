# MESP Python Prototype Results

Standalone reproducible prototype for the design report `docs/report/evolutionary_minimal_sdf.tex` (Minimal Executable SDF Program, MESP). No existing C++ source, shader, report, web or committed asset was modified.

## Method

- **Representation** (`mesp_core.py`): typed scalar/vec3 hash-consed DAG over primitives (`sphere`, `ellipsoid`, `box`, `rounded_box`, `capsule`, `cylinder`, `torus`), CSG (`union`, `intersect`, `subtract`, smooth variants, `add`), bounded polynomial nodes (degree 0-4; root-level quadratic/quartic residual fitted by weighted least squares), coordinate transform nodes (translation, Euler rotation, anisotropic scale) and `scale_bias`. Validation enforces finite parameters, positive shape/scale bounds, type/arity correctness, topological acyclicity and hard budgets (128 nodes, depth 24, 1024 parameters, 256 instructions, 16 KiB serialized).
- **Evaluation**: vectorized NumPy scalar + analytic forward-mode gradient for every node; smooth CSG uses the exact derivative of the polynomial smooth-min/max.
- **Search** (`mesp_search.py`): deterministic bounded `(1+6)` parameter evolution strategy with structural mutations (add/remove/change primitive, CSG operator, coordinate-transform jitter, add/remove polynomial residual), optional subtree crossover, basis-fit quartic and random primitive seeds, weighted error + MDL byte/node penalty, 16-node candidate cap, elite polish on the full training split and finalist selection on an independent validation split. All seeds and subsampling indices are fixed.
- **Serialization** (`MESP1`): 20-byte header (`MESP`, version, node count, root, param count, CRC32) + 12-byte node records + float32 parameter pool; decoder validates magic/CRC/types/bounds and round-trips byte-identically.
- **Held-out metrics**: deterministic volume test points, independent true surface samples (Newton-projected analytic zero set for analytic target; committed `RSFC` mesh surface samples, 3000 held out, for rabbit), mixed uniform + near-surface held-out field points, normal angle against reference/target normals, sign/IoU, and batch value-evaluation timing.

## Commands

```bash
cd /home/hdlrocha/sdf-compression
python3 tools/report_prototypes/mesp/run_mesp.py
python3 -m unittest discover -s tools/report_prototypes/mesp -p 'test_*.py' -v
```

## Analytic composed target

Target: smooth union of two translated spheres (different centers/radii) plus a quadratic polynomial residual in normalized coordinates (coordinate-transform nodes are used for translations and polynomial normalization; rotation is available in the grammar and exercised by the rabbit/other target tests). The target program itself serializes to 288 B (9 nodes); Search: seed 20261227, population 12, 10 generations, 10587 objective evaluations, 36.21 s.

Baseline bytes are the compact raw polynomial coefficient representation (8 B header + 4 B/coeff); their equivalent MESP transform+poly serialization is recorded in `assets/prototypes/mesp_results.json`. The 3 nodes / 3 instructions shown for polynomial baselines are those of the equivalent MESP transform+poly wrapper.

| Model | Bytes | Nodes | Instructions | Held-out field RMS | Field max | Surface RMS | Surface max | Normal mean (deg) | IoU | Eval us/point |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MESP evolved | 316 | 6 | 6 | 0.011883 | 0.092676 | 0.011164 | 0.033754 | 9.108 | 0.93971 | 1.019 |
| Polynomial deg1 baseline | 24 | 3 | 3 | 0.217874 | 0.688410 | 0.060925 | 0.086730 | 87.153 | 0.00000 | 0.072 |
| Polynomial deg2 baseline | 48 | 3 | 3 | 0.051931 | 0.235845 | 0.018490 | 0.042676 | 13.318 | 0.84199 | 0.192 |
| Polynomial deg4 baseline | 148 | 3 | 3 | 0.029945 | 0.182891 | 0.018752 | 0.047544 | 10.286 | 0.90076 | 1.048 |

MESP best program ops: `{'add': 1, 'box': 1, 'point': 1, 'poly': 1, 'transform': 2}`; DAG nodes 6 (7 expanded tree nodes), parameters 56, serialized 316 B, compile/roundtrip validation `{'valid': True, 'roundtrip_bytes_identical': True, 'roundtrip_structural_hash_identical': True, 'roundtrip_max_value_diff': 4.8567658894604904e-08, 'bounds': {'max_nodes': 128, 'max_depth': 24, 'max_params': 1024, 'max_instructions': 256, 'max_serialized_bytes': 16384}}`.

## Rabbit reference data (`assets/algorithms/none.sdfc`)

Decoded the committed 128^3 dense FP32 rabbit SDF grid (`none.sdfc`, 8776749 B file, 8388672 B stored field) and its 12000 RSFC reference surface samples/normals; also decoded `uniform16.sdfc` (4582447 B file, 4194368 B field) for the prior-codec comparison. Field training used 4096 uniform volume + 4096 near-surface + 6000 surface samples; held-out field used 2048 uniform + 2048 near-surface points and held-out surface/normal metrics used 3000 disjoint RSFC samples. Search: seed 20261228, population 10, 8 generations, 5307 objective evaluations, 23.13 s. Polynomial baselines again report raw coefficient bytes and 3-node MESP-wrapper node/instruction counts.

| Model | Bytes | Nodes | Instructions | Held-out field RMS | Surface RMS | Surface max | Normal mean (deg) | Eval us/point |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MESP evolved (rabbit) | 316 | 6 | 6 | 0.039787 | 0.021159 | 0.086802 | 35.421 | 1.122 |
| Polynomial deg1 baseline | 24 | 3 | 3 | 0.160344 | 0.048669 | 0.113537 | 90.695 | 0.061 |
| Polynomial deg2 baseline | 48 | 3 | 3 | 0.059392 | 0.031271 | 0.140708 | 41.853 | 0.141 |
| Polynomial deg4 baseline | 148 | 3 | 3 | 0.043842 | 0.024475 | 0.095649 | 37.082 | 0.934 |
| Dense reference grid (`none.sdfc`, trilinear) | 8388672 | 2097152 samples | - | 0.000e+00 | 0.000304 | 0.004590 | 4.241 | 0.165 |

MESP best rabbit program ops: `{'add': 1, 'ellipsoid': 1, 'point': 1, 'poly': 1, 'transform': 2}`; nodes 6 (7 expanded), params 56, bytes 316, validation `{'valid': True, 'roundtrip_bytes_identical': True, 'roundtrip_structural_hash_identical': True, 'roundtrip_max_value_diff': 6.526169205045562e-08, 'bounds': {'max_nodes': 128, 'max_depth': 24, 'max_params': 1024, 'max_instructions': 256, 'max_serialized_bytes': 16384}}`.

Prior committed rabbit codecs (from `assets/algorithms/comparison.json`, independent C++/GPU validation). The committed `analytical` expression/octree codec is the closest prior fixed-tree baseline in this table (2546 B core, surface RMS 0.0287, normal 42.6 deg); the hierarchical/tree codecs need 0.48-1.27 MB core to reach ~0.001 surface RMS.

| Codec | Core bytes | File bytes | Surface RMS | SDF RMS | Normal mean (deg) | Threshold |
|---|---:|---:|---:|---:|---:|---|
| analytical | 2546 | 391188 | 0.0287045 | 0.0349964 | 42.6002 | False |
| neural_evolutionary | 482968 | 873523 | 0.0011208 | 0.0029377 | 9.4473 | True |
| block_transform | 517490 | 905576 | 0.0005262 | 0.0005009 | 6.0781 | True |
| tensor_train | 593584 | 981367 | 0.0004302 | 0.0012498 | 5.4449 | True |
| symbol | 666563 | 1056545 | 0.0015396 | 0.0012177 | 9.8679 | True |
| adaptive | 1268702 | 1659314 | 0.0011159 | 0.0010108 | 7.5642 | True |
| deflate16 | 3258850 | 3645955 | 0.0003003 | 5.58e-05 | 4.4717 | True |
| uniform16 | 4195392 | 4582447 | 0.0003003 | 5.58e-05 | 4.4717 | True |
| none | 8389696 | 8776749 | 0.0003003 | 0.0 | 4.4717 | True |

Figures: `docs/report/figures/prototypes/mesp_analytic_fit.png`, `docs/report/figures/prototypes/mesp_convergence.png`, `docs/report/figures/prototypes/mesp_rabbit_fit.png`, `docs/report/figures/prototypes/mesp_comparison.png`.

## Limitations

- Python/CPU NumPy prototype only; no GPU runtime, shader, type-14 lowering or C++ integration was implemented or benchmarked.
- Rabbit fit is a single global root program without spatial residual octree/hierarchy and without a discovered function library, Fourier/RBF atoms, or symmetry/instancing nodes; realistic rabbit geometry therefore remains much less accurate than multi-megabyte/multi-kilobyte hierarchy codecs despite tiny program bytes.
- Polynomial residual nodes are root-level and solved linearly; general nested/discovered atom libraries and neural-guided proposals are not implemented in this prototype.
- Evaluation timing is Python/NumPy batch timing on CPU, not GPU shader time; only relative order-of-magnitude comparison is meaningful.
- Normals are analytic forward-mode derivatives for MESP programs and finite differences for the trilinear grid baseline; reference rabbit normals come from committed RSFC samples.
- Search is deterministic and bounded (small populations/generations) to fit the runtime budget; reported held-out numbers may improve with larger search or residual hierarchies, which is future work.
- Best programs use non-unit anisotropic transform scales (e.g., rabbit scale components ~0.81-1.04), so they are conservative warped-field approximations, not exact 1-Lipschitz SDF programs; their analytic gradients were validated against finite differences but not certified as distance gradients.
- The compiled MESP1 payload is a prototype DAG byte stream (CRC32-validated, f32 parameter pool) and is not an implemented .sdfc format extension.

Raw measured numbers are in `assets/prototypes/mesp_results.json`.
