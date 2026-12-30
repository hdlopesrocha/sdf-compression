# Prompt 05 — Certified Geometry & Topology Preservation: measured results

- Report: `docs/report/certified_geometry_topology.tex`
- Generated (UTC): 2026-12-30T05:20:35.026571+00:00
- Reproduce: `python3 tools/report_prototypes/certtopo/run_certtopo.py`
- Prototype wall time: **77.42 s** (CPU Python/NumPy plus actual Vulkan `sdfc query` checks; no fabricated GPU timings).

All values below are written directly by the experiment. They are empirical measurements/prototype runs unless a certificate method is explicitly named; no empirical measurement is presented as a mathematical guarantee.

## 1. Local certification (same 256 synthetic + 48 rabbit cells)

| method | cells | certified pass @0.01 | false accepts | median tightness | median gen ms | nonfinite/unresolved | below dense count |
|---|---:|---:|---:|---:|---:|---:|---:|
| `interval_fixed_4` | 304 | 0.000 | 0 | 14.7 | 1.8 | 0 | 0 |
| `interval_adaptive_bnb` | 256 | 0.000 | 0 | 28.2 | 1.41 | 256 | 0 |
| `bernstein_vs_shape` | 256 | 0.000 | 0 | 25.7 | 0.92 | 0 | 0 |
| `taylor_model` | 192 | 0.333 | 0 | 1 | 0.458 | 88 | 0 |
| `lipschitz_corrected` | 304 | 0.000 | 0 | 15.7 | 0.00124 | 0 | 0 |
| `lipschitz_legacy` | 304 | 0.076 | 0 | 8.37 | 0.000611 | 0 | 0 |
| `bernstein_exact_plane` | 64 | 1.000 | 0 | 1 | 1.26 | 0 | 0 |
| `bernstein_vs_trilinear` | 48 | 1.000 | 0 | 1 | 4.19 | 0 | 0 |

Covering witness: true `r={sqrt(3)}H/(N-1)=0.433013` vs legacy `0.216506` on H=1,N=5; witness point distance `0.433013`. Legacy bound underbounds the witness by factor 2.0; corrected bound fixes it. Production source audit: `{"RecursiveBuilder.cpp": {"mentions_certTrueCoveringRadius": true, "legacy_expression_present": false, "true_sqrt3_over_n_minus_1": true, "snake_case_0_577_used": false}, "SelfOptimizingBuilder.cpp": {"mentions_certTrueCoveringRadius": true, "legacy_expression_present": false, "true_sqrt3_over_n_minus_1": true, "snake_case_0_577_used": false}, "SymbolBuilder.cpp": {"mentions_certTrueCoveringRadius": false, "legacy_expression_present": false, "true_sqrt3_over_n_minus_1": false, "snake_case_0_577_used": true}, "AdaptiveBuilder.cpp": {"mentions_certTrueCoveringRadius": false, "legacy_expression_present": false, "true_sqrt3_over_n_minus_1": true, "snake_case_0_577_used": true}, "XdfBuilder.cpp": {"mentions_certTrueCoveringRadius": false, "legacy_expression_present": false, "true_sqrt3_over_n_minus_1": false, "snake_case_0_577_used": false}}`.

## 2. Geometry and mesh topology audit

Analytic suite at R=48: **27/28** exact expected Betti tuples (simple 6/6, topological 9/9, adversarial 12/13). Resolution-sensitive cases: 1.

Robust OBJ audit of `rabbit.obj`:
`{"vertices": 35947, "vertices_used": 34834, "triangles": 69451, "valid_triangles": 69451, "degenerate_triangles": 0, "degenerate_examples": [], "edges": 104288, "boundary_edges": 223, "nonmanifold_edges": 0, "inconsistent_orientation_edges": 0, "duplicate_triangles": 0, "connected_components": 1, "component_sizes_top": [69451], "euler_characteristic": -3, "triangle_areas_min": 1.3338492980844065e-08, "closed_manifold_like": false, "self_intersection_pairs_checked": false, "self_intersection_pairs": null, "analysis_sec": 6.252809719997458, "source": "rabbit.obj", "self_intersection_note": "not exhaustively checked for 69k triangles in the Python prototype"}`

Invalid synthetic mesh cases are recorded separately from compression failures in the JSON (`metrics.mesh_audit.invalid_cases`).

## 3. Quantization-aware certification and topology changes

| format | model bytes | median quant bound | dominates measured | cert pass @0.01 |
|---|---:|---:|---:|---:|
| `fp32` | 40 | 9.82e-09 | 80/80 | 0.200 |
| `fp16` | 20 | 8.35e-05 | 80/80 | 0.200 |
| `int16` | 24 | 1.11e-05 | 80/80 | 0.200 |
| `int8` | 14 | 0.00308 | 80/80 | 0.200 |

Global field-quantization topology stress results and precision thresholds are in `assets/prototypes/certtopo_results.json` (`metrics.quantization.field_quantization_topology`, `precision_thresholds`).

## 4. Reach/isotopy and LOD transition findings

- `sphere`: reach=0.55, isotopy@E=0.005,G=0.05 -> topology_certified; E>reach -> rejected; missing reference proof -> conditional_topology_certified.
- `torus`: reach=0.15, isotopy@E=0.005,G=0.05 -> topology_certified; E>reach -> rejected; missing reference proof -> conditional_topology_certified.
- `narrow_bridge`: reach=0.06, isotopy@E=0.005,G=0.05 -> topology_certified; E>reach -> rejected; missing reference proof -> conditional_topology_certified.
- `closed_thin_shell`: reach=0.02, isotopy@E=0.005,G=0.05 -> topology_certified; E>reach -> rejected; missing reference proof -> conditional_topology_certified.
- `tiny_isolated_component`: reach=0.06, isotopy@E=0.005,G=0.05 -> topology_certified; E>reach -> rejected; missing reference proof -> conditional_topology_certified.
- `near_touching_components`: reach=0.02, isotopy@E=0.005,G=0.05 -> topology_certified; E>reach -> rejected; missing reference proof -> conditional_topology_certified.
- `narrow_gap`: reach=0.06, isotopy@E=0.005,G=0.05 -> topology_certified; E>reach -> rejected; missing reference proof -> conditional_topology_certified.
- `small_cavity`: reach=0.08, isotopy@E=0.005,G=0.05 -> topology_certified; E>reach -> rejected; missing reference proof -> conditional_topology_certified.
- `thin_tunnel`: reach=0.035, isotopy@E=0.005,G=0.05 -> topology_certified; E>reach -> rejected; missing reference proof -> conditional_topology_certified.

Topology-changing perturbations at constant error offset (RMS error equals offset):

- `near_touching_components` ([2, 0, 0]): E=0.000:[2, 0, 0], E=0.005:[1, 0, 0], E=0.010:[1, 0, 0], E=0.015:[1, 0, 0], E=0.020:[1, 0, 0], E=0.025:[1, 0, 0], E=0.030:[1, 0, 0], E=0.040:[1, 0, 0]
- `narrow_bridge` ([1, 0, 0]): E=0.000:[1, 0, 0], E=0.015:[1, 0, 0], E=0.030:[1, 0, 0], E=0.045:[2, 0, 0], E=0.060:[2, 0, 0], E=0.075:[2, 0, 0], E=0.090:[2, 0, 0], E=0.120:[2, 0, 0]
- `thin_tunnel` ([1, 1, 0]): E=0.000:[1, 1, 0], E=0.079:[1, 1, 0], E=0.158:[1, 1, 0], E=0.236:[1, 1, 0], E=0.315:[1, 0, 0], E=0.394:[1, 0, 0], E=0.473:[1, 0, 0], E=0.630:[1, 0, 0]
- `hollow_sphere` ([1, 0, 1]): E=0.000:[1, 0, 1], E=0.085:[1, 0, 1], E=0.170:[1, 0, 1], E=0.255:[1, 0, 1], E=0.340:[1, 0, 0], E=0.425:[1, 0, 0], E=0.510:[1, 0, 0], E=0.680:[1, 0, 0]
- `tiny_isolated_component` ([2, 0, 0]): E=0.000:[2, 0, 0], E=0.015:[2, 0, 0], E=0.030:[1, 0, 0], E=0.045:[1, 0, 0], E=0.060:[1, 0, 0], E=0.075:[1, 0, 0], E=0.090:[1, 0, 0], E=0.120:[1, 0, 0]
- `small_cavity` ([1, 0, 1]): E=0.000:[1, 0, 1], E=0.020:[1, 0, 1], E=0.040:[1, 0, 1], E=0.060:[1, 0, 0], E=0.080:[1, 0, 0], E=0.100:[1, 0, 0], E=0.120:[1, 0, 0], E=0.160:[1, 0, 0]

LOD interpolation counterexample: endpoints equal topology = True, intermediate topology differs = True; rows: `[{"t": 0.0, "betti_tuple": [1, 1, 0], "components_6_26": [1, 1], "cavities": 0, "euler_characteristic": 0}, {"t": 0.25, "betti_tuple": [1, 1, 0], "components_6_26": [1, 1], "cavities": 0, "euler_characteristic": 0}, {"t": 0.4, "betti_tuple": [1, 1, 0], "components_6_26": [1, 1], "cavities": 0, "euler_characteristic": 0}, {"t": 0.5, "betti_tuple": [2, 0, 0], "components_6_26": [2, 2], "cavities": 0, "euler_characteristic": 2}, {"t": 0.6, "betti_tuple": [1, 1, 0], "components_6_26": [1, 1], "cavities": 0, "euler_characteristic": 0}, {"t": 0.75, "betti_tuple": [1, 1, 0], "components_6_26": [1, 1], "cavities": 0, "euler_characteristic": 0}, {"t": 1.0, "betti_tuple": [1, 1, 0], "components_6_26": [1, 1], "cavities": 0, "euler_characteristic": 0}]`.
Endpoint convex scalar bounds do not certify topology along t; the isotopy/gradient/boundary condition must be checked for the shared reference.

## 5. GPU numerical validation (actual Vulkan query)

`{"none": {"available": true, "points": 72, "gpu_minus_cpu_rms": 2.9847362576794375e-07, "gpu_minus_cpu_max": 5.466597865488865e-07, "gpu_minus_cpu_mean": 2.5909014842986015e-07, "gpu_vals_min": -0.143878, "gpu_vals_max": 0.514508, "fp32_budget": {"operations": 28, "fp32_roundoff": 1.214697305909807e-05, "decode_error": 5e-324, "total": 1.2146973059098072e-05, "note": "binary32 straight-line arithmetic model; excludes FMA contraction, exact transcendental deviations and device-specific behavior"}, "budget_dominates_measured": true, "wall_sec": 0.14879945298889652, "query_command": "sdfc query <asset> --points ... --manual-lod 0 --shader-dir build/shaders"}, "uniform16": {"available": true, "points": 72, "gpu_minus_cpu_rms": 2.964176204664444e-07, "gpu_minus_cpu_max": 5.730913101853474e-07, "gpu_minus_cpu_mean": 2.439101296807593e-07, "gpu_vals_min": -0.143874, "gpu_vals_max": 0.51443, "fp32_budget": {"operations": 28, "fp32_roundoff": 1.2144463759551514e-05, "decode_error": 0.00024414000000000003, "total": 0.0002562844637595516, "note": "binary32 straight-line arithmetic model; excludes FMA contraction, exact transcendental deviations and device-specific behavior"}, "budget_dominates_measured": true, "wall_sec": 0.10080275003565475, "query_command": "sdfc query <asset> --points ... --manual-lod 0 --shader-dir build/shaders"}, "xdf_repeatability": {"available": true, "returncodes": [0, 0], "parsed_values": 8, "identical_values": true, "max_abs_difference": 0.0}, "device": "AMD Radeon Graphics (RADV REMBRANDT)", "note": "GPU query differences measure compiled Vulkan shader output against CPU float64 trilinear evaluation; the FP32 budget is an arithmetic model, not a formal GPU proof."}`

The FP32 arithmetic budget is a conservative straight-line binary32 model; agreement with compiled RADV shader output is measured, not formally proved (FMA/transcendental/device behavior remains outside the proof).

## 6. Ablation summary A-K

| ablation | key measured metrics |
|---|---|
| `A_legacy_casl` | {"cert_pass_rate": 0.0756578947368421, "false_accept_count": 0, "tightness_median": 8.37436052260837, "gen_ms_median": 0.0006110058166086674, "covers_actual_all": true, "covering_witness_valid": true} |
| `B_corrected_covering` | {"cert_pass_rate": 0.0, "false_accept_count": 0, "tightness_median": 15.739782956861701, "gen_ms_median": 0.001241976860910654, "covers_actual_all": true, "witness_fixed": true} |
| `C_adaptive_interval_subdivision` | {"cert_pass_rate": 0.0, "unresolved_cells": 256, "false_accept_count": 0, "tightness_median": 28.173087019067296, "gen_ms_median": 1.4095994702074677, "finite_cells": 256} |
| `D_bernstein_certificates` | {"cert_pass_rate": 0.0, "rabbit_cert_pass_rate": 1.0, "false_accept_count": 0, "tightness_median": 25.713537995998, "rabbit_tightness_median": 1.0000000000362352, "gen_ms_median": 0.9202484798152, "below_dense_count": 0} |
| `E_taylor_models` | {"cert_pass_rate": 0.3333333333333333, "finite_cells": 104, "nonfinite_unresolved": 88, "false_accept_count": 0, "tightness_median": 1.000000000008304, "gen_ms_median": 0.4577545332722366, "below_dense_count": 0} |
| `F_quantization_aware` | {"false_accepts_across_formats": 0, "quant_topology_shape_failures_fp16": 0, "quant_topology_shapes": 7} |
| `G_conservative_sign` | {"sign_certificate_test_points": 400, "sign_false_certifications": 0, "safe_step_points": 400, "safe_step_violations": 0, "native_selftest_ok": true, "topology_suite_exact_match_rate": 0.9642857142857143} |
| `H_topology_aware_policy` | {"geometry_exact_match_rate_48": 0.9642857142857143, "topological_exact": "9/9", "adversarial_exact": "12/13", "resolution_sensitive_shapes": 1, "topology_counterexamples": 6, "counterexamples_with_topology_failure_at_small_error": 6} |
| `I_gradient_regularity` | {"gradient_interval_false_enclosures": 0, "gradient_samples_tested": 600, "gradient_probe_time_sec": 0.010287215991411358, "isotopy_conditional_count": 9, "isotopy_certified_count": 9, "isotopy_rejected_on_violation_count": 9} |
| `J_boundary_lod` | {"blend_fd_max_error": 0.00011999892796143996, "blend_gradient_formula_verified": true, "lod_endpoint_equal_topology": true, "lod_intermediate_topology_differs": true, "lod_interpolation_value_bound": 0.02, "gpu_none_budget_dominates": true} |
| `K_complete_certification_aware` | {"requires_failure_free_decode": true, "local_false_accepts": 0, "unresolved_reported": 344, "cert_record_bytes": 32, "certificate_overhead_vs_20B_poly": 1.6, "mesh_audit_detects_all_synthetic_invalid_cases": true, "not_claimed": "No global topology proof for arbitrary triangle meshes; strict profiles reject unresolved regions rather than promoting empirical samples."} |

## Figures

- `docs/report/figures/prototypes/certtopo_geometry_suite.png`
- `docs/report/figures/prototypes/certtopo_methods.png`
- `docs/report/figures/prototypes/certtopo_ablation.png`
- `docs/report/figures/prototypes/certtopo_quantization_topology.png`
- `docs/report/figures/prototypes/certtopo_lod_isotopy.png`
- `docs/report/figures/prototypes/certtopo_quantization_formats.png`

## Limitations

- Global topology proofs for arbitrary triangle-mesh SDFs are not provided; reference convention (trilinear grid vs analytic SDF) must be declared per certificate.
- The local-cell benchmark uses 256 synthetic + 48 rabbit surface-band cells; rabbit cells are a surface-band subset, not the entire production hierarchy.
- Taylor models are evaluated on smooth analytic references (sphere/torus/plane); box/sharp edges are non-smooth and not Taylor-certified.
- Full cubical persistent homology in degrees 1 and 2 is not implemented; 0D sublevel/superlevel diagnostics are provided as feature-persistence evidence only.
- Mesh self-intersection detection is exact only for the small invalid fixtures; rabbit.obj 69k-triangle exhaustive self-intersection is not checked.
- GPU validation measures compiled Vulkan shader output against CPU float64 trilinear evaluation and an FP32 arithmetic budget; it does not formally prove FMA/transcendental/device behavior.
- Strict/topology certification profiles reject candidates without the required evidence; unresolved fallback regions are explicit and may make strict builds fail when budgets are tight.
