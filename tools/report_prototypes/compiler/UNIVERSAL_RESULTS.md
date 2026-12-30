# Universal SDF Representation Compiler — Measured Prototype Results (Prompt 09)

Research prototype only. Production codecs, shaders, `.sdfc`/FLDD format and the preceding minimal SDF-IR prototype are unchanged.

## Environment and protocol

- CPU: AMD Ryzen 9 6900HX with Radeon Graphics
- GPU: AMD Radeon Graphics (RADV REMBRANDT) (radv, API 1.4.318, timestamp period 10 ns)
- Tools: `shaderc v2023.8 unknown hash, 2025-04-29`, `SPIRV-Tools v2025.1 unknown hash, 2026-05-13T06:03:38+00:00`, Python 3.12.4, NumPy 2.5.3
- GPU measurement protocol: 65536 sample points for eval and 160×120 fixed-camera ray march, warmup 20, 15 Vulkan timestamp iterations; ray validation 96×72.
- Dataset: 8 reference objects (`sphere, torus, mechanical_assembly, aircraft_assembly, repeated_architecture, thin_concavity, curved_ripple, rabbit`), 650 deterministic training points, disjoint validation/test splits (320+80 / 400+100 points).
- Total benchmark runtime: 110.8 s

## Curated measurements

- **Families audited / GPU-supported:** 14 / 14
- **Family audit max GPU–CPU diff:** 1.8061994411233684e-06
- **Pass ablation repeated nodes:** 87 -> 33 (84 -> 33 reachable)
- **Pass ablation USIR bytes:** 38915 -> 14883 B
- **Pass ablation GPU eval ns/pt:** 0.278 -> 0.265
- **Target modules / variants valid:** 6 / 3 (all SPIR-V valid=True)
- **Cost-model kernels / held-out:** 28 / 7
- **Cost-model held-out R² eval / march:** 0.795 / 0.954
- **Planner budget-feasible runs:** 10 / 12
- **Precision mean payload reduction (%):** 47.91608912834496
- **Selected test topology exact:** 7 / 8
- **Selected mean occupancy IoU / thin recall:** 0.982 / 0.982
- **Selected mean GPU ray hit IoU:** 0.9731712728194726
- **LOD trim / GPU LOD levels:** 12 / 8
- **Serialization/cache checks:** 14 / 14 passed
- **Cache first vs hit wall (ms):** 362.9 vs 0.72
- **End-to-end budget met:** 8 / 8
- **Selected median GPU eval / march:** 0.441 ns/pt / 0.0207 ms
- **Selected names:** sphere=exact, torus=exact, mechanical_assembly=exact, aircraft_assembly=exact, repeated_architecture=exact, thin_concavity=exact, curved_ripple=wavelet16, rabbit=grid12
- **Total prototype runtime (s):** 110.80047618400022

## Ten controlled experiments

### A1 — Representation-family contract audit
14 families: 14 valid USIR modules, 14 stable USIR1 roundtrips, 14 GPU/SPIR-V supported, max GPU–CPU diff 1.81e-06. Declared empirical bound held on audit points for 10/14 families (training-empirical bounds are not guarantees).

### A2 — Bounded pass ablation
On redundant `repeated_architecture`: nodes 87 → 33 (reachable 84 → 33), USIR1 bytes 38915 → 14883, max equivalence error 1.11e-16; actual GPU eval 0.278 → 0.265 ns/point, march 0.1489 → 0.0545 ms.

### A3 — Target-specific compilation
6 modules × 3 Vulkan profiles: all SPIR-V valid=True, max GPU–CPU diff 3.16e-07; gradient-node and constant-budget rejections explicit=True/True.

### A4 — GPU cost-model calibration
28 actual Vulkan kernels, 21 train / 7 held out. Held-out eval R²=0.795, MAPE=0.087; march R²=0.954, MAPE=0.326. Observed timings remain the comparison values; predictions are surrogate estimates only.

### A5 — Planner error-budget sweep
10/12 runs met the validation error budget; selected matched the measured-march oracle in 2 runs.

### A6 — Precision optimization
9 data representations at 0.01 quantization budget: mean logical payload reduction 47.9%, all modules valid=True. Generated prototype shaders keep a float32 SSBO (9/9 rows unchanged GPU data bytes); GPU timings are therefore not claimed to improve. Max test max-error increase +0.0019.

### A7 — Geometry, topology, normals and ray validation
Selected representations: test topology exact 7/8, mean occupancy IoU 0.982, mean thin recall 0.982, mean GPU ray hit IoU 0.973, empirical bounds satisfied on test 6/8.

### A8 — Progressive LOD and error-budget trimming
12 trim variants and 8 GPU LOD levels measured; all trim modules valid=True, LOD monotonicity={'curved_ripple': True, 'rabbit': True}.

### A9 — Serialization, cache and failure modes
14/14 checks passed. First compile wall 362.9 ms vs cache hit 0.72 ms (×501).

### A10 — End-to-end planner and existing paths
8/8 objects met budget; median selected GPU eval 0.441 ns/point and GPU march 0.0207 ms. Selected: `{'sphere': 'exact', 'torus': 'exact', 'mechanical_assembly': 'exact', 'aircraft_assembly': 'exact', 'repeated_architecture': 'exact', 'thin_concavity': 'exact', 'curved_ripple': 'wavelet16', 'rabbit': 'grid12'}`.

Existing execution-path CPU comparisons and separate production-protocol context are stored in the raw JSON (`existing_paths`, `production_context`, `preceding_compiler_context`).

## Figures

![Universal SDF representation compiler architecture, semantic contract classes and the ten controlled experiments.](../../../docs/report/figures/prototypes/universal_compiler_architecture.png)

*Universal SDF representation compiler architecture, semantic contract classes and the ten controlled experiments.*

![A2 pass ablation: nodes, serialized bytes, SPIR-V instructions and actual Vulkan timings.](../../../docs/report/figures/prototypes/universal_pass_ablation.png)

*A2 pass ablation: nodes, serialized bytes, SPIR-V instructions and actual Vulkan timings.*

![A3 target compilation: compile time, SPIR-V size, actual GPU eval time and CPU/GPU comparison.](../../../docs/report/figures/prototypes/universal_target_compilation.png)

*A3 target compilation: compile time, SPIR-V size, actual GPU eval time and CPU/GPU comparison.*

![A4 GPU cost model: measured vs predicted evaluation/march costs, held-out residuals and ridge coefficients.](../../../docs/report/figures/prototypes/universal_cost_model.png)

*A4 GPU cost model: measured vs predicted evaluation/march costs, held-out residuals and ridge coefficients.*

![A10 representation portfolio: asset bytes versus validation field error, measured GPU march size and planner selection.](../../../docs/report/figures/prototypes/universal_representation_pareto.png)

*A10 representation portfolio: asset bytes versus validation field error, measured GPU march size and planner selection.*

![A5 planner budget sweep: selected validation error and actual GPU march time versus error budget.](../../../docs/report/figures/prototypes/universal_budget_selection.png)

*A5 planner budget sweep: selected validation error and actual GPU march time versus error budget.*

![A6 precision optimization: logical payload reduction and held-out test error / declared bounds.](../../../docs/report/figures/prototypes/universal_precision.png)

*A6 precision optimization: logical payload reduction and held-out test error / declared bounds.*

![A7 geometry/topology/ray validation of selected representations on held-out test splits.](../../../docs/report/figures/prototypes/universal_geometry_topology.png)

*A7 geometry/topology/ray validation of selected representations on held-out test splits.*

![A7 GPU selected ray-march depth maps versus CPU reference for four representative objects.](../../../docs/report/figures/prototypes/universal_ray_validation.png)

*A7 GPU selected ray-march depth maps versus CPU reference for four representative objects.*

![A8 error-budget tree trimming and progressive LOD GPU costs; A9 cache hit timing and determinism checks.](../../../docs/report/figures/prototypes/universal_lod_cache.png)

*A8 error-budget tree trimming and progressive LOD GPU costs; A9 cache hit timing and determinism checks.*

## Notes

- Semantics are explicit and never silently merged: exact SDF, conservative SDF, zero-set-only implicit, approximate field and sampled field; each node/root also records distance/zero-set/sign class, error bound/class, Lipschitz bound/class, precision, LOD count, value bound, provenance and preservation flags.
- All GPU numbers come from actual Vulkan timestamp queries of generated SPIR-V kernels on the machine listed above; CPU numbers are separate NumPy/reference timings and never substituted for GPU claims.
- Approximate-family declared error bounds in this prototype are empirical training/valuation estimates, not global proofs; held-out test bound satisfaction and violations are reported explicitly.
- Precision optimization reduces logical payload bytes; generated prototype shaders currently always read float32 data from the SSBO, so GPU memory/time improvements from lower precision are not claimed.
- Existing production codecs, runtime, shaders and .sdfc/FLDD compatibility were not modified; production comparison data is context with a different protocol and is never merged into USIR experiment tables.
- The preceding minimal SDF-IR prototype and its compiler_results.json are preserved unchanged; the new prototype lives alongside it as universal_*.py.
- Intentional negative/mixed findings are retained: empirical bounds can under-bound on held-out points, GPU pass speedups vary with structural expansion/loops, planner selected candidates do not always match the measured-march oracle, and precision pass may leave GPU time statistically unchanged.

## Limitations

- The prototype is a Python/NumPy compiler and standalone Vulkan compute research runner; it is not integrated into the production C++20 runtime or .sdfc format.
- Approximate fit bounds are empirical on training/audit points; no global interval/Taylor/Bernstein proof is produced for arbitrary data families in this prompt.
- The GLSL backend supports forward evaluation and ray marching only; gradient nodes are rejected explicitly rather than compiled to shader code. Data-family GLSL generation expands reconstructed grids into float32 SSBO data and assumes cubic grids.
- Generated shaders use a fixed 160x120/96x72 fixed-camera ray-march validation and a 65,536-point eval batch; results do not model a full renderer, materials, multi-view perception or production upload costs.
- Cost-model held-out errors and planner feasibility depend on the finite 29-kernel calibration set and the eight-shape dataset; evaluation used held-out rows/points but is not a proof of generalisation to arbitrary SDFs.
- Precision pass does not yet pack half/int formats in shader ABI; actual GPU memory reduction would require additional backend work.
- Ray-march validation compares a fixed camera and conservative step factor derived from declared Lipschitz metadata; approximate Lipschitz bounds can make steps small and do not certify image-level visual equivalence.
- The e-graph pass uses a bounded deterministic rewrite subset (commutativity, identities, transforms) with explicit node/iteration budgets; it is not a full equality-saturation theorem prover.

Raw measurements: [`assets/prototypes/universal_compiler_results.json`](../../../assets/prototypes/universal_compiler_results.json) · Cost model: [`assets/prototypes/universal_compiler_cost_model.json`](../../../assets/prototypes/universal_compiler_cost_model.json) · Report: [`docs/report/universal_sdf_representation_compiler.tex`](../../../docs/report/universal_sdf_representation_compiler.tex)
