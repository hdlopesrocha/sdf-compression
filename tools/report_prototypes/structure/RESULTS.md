# Prompt 06 — Hierarchical Shape Intelligence & Structural Compression

- Generated (UTC): 2026-12-30T07:05:21.587198+00:00
- Reproduce: `python3 tools/report_prototypes/structure/run_structure.py`
- Prototype wall time: **71.3 s** (Python/NumPy CPU prototype + actual Vulkan `sdfc query` checks of existing assets).
- This is a standalone research prototype; no production codec, shader, `.sdfc` format, or 25-codec benchmark was changed.

## Dataset and discovery

- Analytic shapes: **26** in categories adversarial 6, composite 6, repetition_symmetry 7, simple 7; plus Stanford bunny (`committed 128^3 trilinear FP32 grid + RSFC 12,000 surface samples/normals`). Reference grid comparison cost = 8,388,608 B (128³ FP32).
- Primitive family detection (simple shapes): **7/7**.
- Symmetry detection (explicit expectations): **17/17**.
- Repetition/pattern detection (linear/circular/radial/grid/varying-scale/deformed): **6/6**.
- Neural offline guidance held-out primitive-family accuracy: **0.667**; benchmark simple-family accuracy **0.857**; symmetry/repetition probability accuracy **0.577** / **0.769** (heuristic, not certificates).

## Segmentation and residual-guided discovery

| shape | leaves | depth | leaf primitives | leaf surface RMSE | root single primitive RMSE |
|---|---:|---:|---|---:|---:|
| `multi_part_character` | 4 | 2 | {'cone': 4} | 0.0207 | 0.0311 |
| `regular_plus_irregular` | 3 | 2 | {'cone': 1, 'sphere': 2} | 0.0032 | 0.0052 |
| `bilateral_symmetric` | 3 | 2 | {'capsule': 1, 'cone': 1, 'ellipsoid': 1} | 0.0219 | 0.0369 |
| `near_symmetric_asymmetric` | 4 | 2 | {'box': 2, 'capsule': 1, 'rounded_box': 1} | 0.0207 | 0.0343 |
| `composite_smooth_union` | 3 | 2 | {'sphere': 3} | 0.0219 | 0.0468 |
| `bridge_union` | 3 | 2 | {'box': 1, 'sphere': 2} | 0.0088 | 0.0602 |
| `rabbit` | 4 | 2 | — | — | — |

### Residual-guided missing-primitive proposals

- `composite_smooth_union`: proposed `union cone`; test field RMSE 0.0356 → 0.0346, test surface RMSE 0.0391 → 0.0388, bytes 145 → 209.
- `bridge_union`: proposed `union sphere`; test field RMSE 0.0643 → 0.0588, test surface RMSE 0.0524 → 0.0484, bytes 150 → 184.
- `regular_plus_irregular`: proposed `union cone`; test field RMSE 0.0133 → 0.0154, test surface RMSE 0.0054 → 0.0050, bytes 81 → 145.
- `rabbit`: proposed `union capsule`; test field RMSE 0.0779 → 0.0732, test surface RMSE 0.0765 → 0.0730, bytes 81 → 140.

## Controlled composite dictionary benchmark

- Independent repeated-composite program: **429 B**; shared parameterized dictionary: **359 B** (70 B saved, 1 entries, 0 merged, 0 unused pruned, max value diff 1.11e-16).
- Dataset primitive programs dictionary extraction: 0 entries, 0 B saved (honest negative/zero where leaf params were cheaper independent).
- FP16-quantized instance field RMSE 1.858e-05, max 5.696e-05; plus local quadratic residual correction RMSE 1.369e-05 (94 B residual node).

## Ablations F–M (aggregate over 27 shapes; test splits)

| method | primitives | ops | definitions | instances | DAG nodes / depth | median field RMSE | median surface RMSE | median normal° | median total bytes | mean fields IoU | components exact |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `F_primitive_only` | 1.0 | 0.0 | 0.0 | 0.0 | 1 / 0.0 | 0.0262 | 0.0223 | 28.4 | 81 | 0.667 | 0.63 |
| `G_plus_symmetry` | 1.0 | 0.0 | 0.0 | 0.0 | 1 / 0.0 | 0.0262 | 0.0223 | 28.4 | 81 | 0.667 | 0.63 |
| `H_plus_repetition` | 2.0 | 1.0 | 0.0 | 0.0 | 3 / 1.0 | 0.0133 | 0.0066 | 6.8 | 86 | 0.892 | 0.81 |
| `I_composite_dictionary` | 2.0 | 1.0 | 0.0 | 0.0 | 3 / 1.0 | 0.0133 | 0.0066 | 6.8 | 86 | 0.892 | 0.81 |
| `J_evolutionary_search` | 1.0 | 0.0 | 0.0 | 0.0 | 1 / 0.0 | 0.0456 | 0.0374 | 31.2 | 81 | 0.534 | 0.52 |
| `K_neural_guided_search` | 1.0 | 0.0 | 0.0 | 0.0 | 1 / 0.0 | 0.0443 | 0.0397 | 30.3 | 81 | 0.545 | 0.56 |
| `L_structure_plus_residual` | 2.0 | 1.0 | 0.0 | 0.0 | 3 / 1.0 | 0.0131 | 0.0070 | 7.0 | 213 | 0.917 | 0.70 |
| `M_complete_structure_aware` | 1.0 | 0.0 | 0.0 | 0.0 | 2 / 1.0 | 0.0131 | 0.0070 | 7.0 | 218 | 0.917 | 0.70 |
| `residual_only_baseline` | 0.0 | 0.0 | 0.0 | 0.0 | 1 / 0.0 | 0.0309 | 0.0244 | 26.2 | 552 | 0.680 | 0.63 |

### Rabbit held-out results

| method | field RMSE | surface RMSE | normal° | total bytes | primitives / ops | definitions / instances | DAG nodes | CPU µs/pt |
|---|---:|---:|---:|---:|---|---|---|---:|
| `F_primitive_only` | 0.0779 | 0.0765 | 48.0 | 81 | 1 / 0 | 0 / 0 | 1 | 0.3 |
| `G_plus_symmetry` | 0.0779 | 0.0765 | 48.0 | 81 | 1 / 0 | 0 / 0 | 1 | 0.3 |
| `H_plus_repetition` | 0.0779 | 0.0765 | 48.0 | 81 | 1 / 0 | 0 / 0 | 1 | 0.3 |
| `I_composite_dictionary` | 0.0779 | 0.0765 | 48.0 | 81 | 1 / 0 | 0 / 0 | 1 | 0.3 |
| `J_evolutionary_search` | 0.0685 | 0.0797 | 41.1 | 81 | 1 / 0 | 0 / 0 | 1 | 0.3 |
| `K_neural_guided_search` | 0.0676 | 0.0792 | 41.1 | 81 | 1 / 0 | 0 / 0 | 1 | 0.3 |
| `L_structure_plus_residual` | 0.0355 | 0.0336 | 39.1 | 653 | 1 / 0 | 0 / 0 | 1 | 2.7 |
| `M_complete_structure_aware` | 0.0279 | 0.0316 | 33.2 | 653 | 1 / 0 | 0 / 0 | 1 | 2.7 |
| `residual_only_baseline` | 0.0285 | 0.0305 | 34.0 | 608 | 0 / 0 | 0 / 0 | 1 | 2.2 |

### Existing production assets on the same rabbit held-out points (GPU query)

- `analytical`: field RMSE 0.0356, surface RMSE 0.0292, normal mean 42.03°, protocol: same rabbit held-out points: 640 field + 1024 RSFC surface samples; finest LOD; production Vulkan query operation 5; normals by central differences of queried values at +/-0.01 (production gradient query is XDF-only).
- `symbol`: field RMSE 0.0013, surface RMSE 0.0015, normal mean 8.20°, protocol: same rabbit held-out points: 640 field + 1024 RSFC surface samples; finest LOD; production Vulkan query operation 5; normals by central differences of queried values at +/-0.01 (production gradient query is XDF-only).
- `neural_evolutionary`: field RMSE 0.0022, surface RMSE 0.0011, normal mean 7.87°, protocol: same rabbit held-out points: 640 field + 1024 RSFC surface samples; finest LOD; production Vulkan query operation 5; normals by central differences of queried values at +/-0.01 (production gradient query is XDF-only).

External MESP/GLDCL prototype records are stored separately in the JSON and report as external context and are not merged into this table.

## Search, LOD and topology checks

- LOD interpolation all finite: **True**; interpolation pairs validated for 5 representative shapes.

### LOD levels

- `multi_part_character`: L_structure_only 0.0333/81B; L_residual_depth0 0.0303/149B; max midpoint field RMSE 0.0310, interpolation finite=True.
- `regular_plus_irregular`: L_structure_only 0.0133/81B; L_residual_depth0 0.0131/149B; max midpoint field RMSE 0.0131, interpolation finite=True.
- `bilateral_symmetric`: L_structure_only 0.0528/81B; L_residual_depth0 0.0305/149B; L_residual_depth1 0.0275/373B; L_residual_depth2 0.0313/597B; max midpoint field RMSE 0.0377, interpolation finite=True.
- `near_symmetric_asymmetric`: L_structure_only 0.0449/81B; L_residual_depth0 0.0384/149B; max midpoint field RMSE 0.0398, interpolation finite=True.
- `rabbit`: L_structure_only 0.0779/81B; L_residual_depth0 0.0617/149B; L_residual_depth1 0.0369/373B; L_residual_depth2 0.0355/653B; max midpoint field RMSE 0.0659, interpolation finite=True.

### Region action policy (representative shapes)

- `multi_part_character`: {'local_quadratic_residual': 4} across 4 regions.
- `regular_plus_irregular`: {'local_quadratic_residual': 2, 'reuse_repeated_definition': 1} across 3 regions.
- `bilateral_symmetric`: {'local_quadratic_residual': 2, 'reuse_symmetry_or_inherit': 1} across 3 regions.

Figures:
- `docs/report/figures/prototypes/structure_discovery_overview.png`
- `docs/report/figures/prototypes/structure_method_pareto.png`
- `docs/report/figures/prototypes/structure_dictionary_residual.png`
- `docs/report/figures/prototypes/structure_search_neural.png`
- `docs/report/figures/prototypes/structure_ablation_summary.png`
- `docs/report/figures/prototypes/structure_lod.png`
- `docs/report/figures/prototypes/structure_slices.png`

## Limitations

- Python/NumPy offline prototype; no production C++/Vulkan evaluator integration, no GPU timings for the new structure programs, and no measured register/SPIR-V/occupancy pressure (only structural proxies).
- Primitive discovery uses PCA-oriented analytic fits and greedy selection; it can miss arbitrary warped/parametric primitives and composite structures with difficult segmentation; accuracy on irregular rabbit remains limited without residual hierarchies.
- Symmetry detection is a bounded sampling/local optimization method; approximate symmetries are accepted only with inlier/outlier reporting and residual correction; continuous symmetry axes/planes are represented by finite candidate planes.
- Repetition detection relies on connected solid components from a coarse 32^3 sign grid and normalized descriptors; touching/intersecting repeated structures or nested groups without separated components are not discovered.
- Controlled composite dictionary savings are measured on a synthetic repeated-composite program; simple single-primitive repetitions can be cheaper without template sharing, and the cost-aware selection keeps the cheaper representation.
- Residual hierarchy uses local quadratic polynomials on a bounded octree with C1 smoothstep partition weights; it is an approximate field correction, not an exact SDF or certified bound; quantization is FP16-style decoded evaluation without a formal GPU proof.
- Structural LOD levels are a bounded progression (structural prefix/structure-only plus residual depth truncation); interpolation validation is empirical on test samples, not a topology certificate.
- Neural guidance is trained on synthetic analytic shapes and predicts heuristic family/symmetry/repetition likelihoods; it is not used at runtime and does not guarantee improved search on arbitrary meshes.
- MESP/GLDCL/other prototype records are external context from different experiments and are not merged into a single numeric comparison; existing production codecs are reported separately under their own protocol note.
