# CPU Prototype: Conservative Octree Traversal vs Sphere Tracing

This directory contains a reproducible **CPU Python prototype** for the ideas in
`docs/report/intelligent_sdf_traversal.tex` (conservative spatial classification and
hierarchy-first ray traversal).  All numbers below are measured by this prototype;
they are **not** GPU/Vulkan timings of the C++ runtime.

## Reproduce

```bash
python3 tools/report_prototypes/traversal/run_prototype.py
```

Outputs:
- `assets/prototypes/traversal_results.json`
- `docs/report/figures/prototypes/traversal_*.png`
- `tools/report_prototypes/traversal/RESULTS.md`

## Method

- **Asset / field:** `assets/algorithms/none.sdfc` (NoCompression, dense FP32 128³ grid, trilinear interpolation). Root/grid bounds `[-0.6200000047683716, -0.6200000047683716, -0.6200000047683716]` to `[0.6200000047683716, 0.6200000047683716, 0.6200000047683716]`.
- **Resolution / camera:** 640×480 primary rays, yaw 35.0°, pitch 18.0°, distance 2.2, FOV 45.0°, target (0,0,0); camera position `(1.200108, 0.679837, 1.713932)`.
- **Tracing parameters (both algorithms):** max steps 192, step scale 0.85, hit epsilon 0.00015, field evaluated in FP64 trilinear arithmetic over the decoded FP32 grid. CPU trace timings are medians of 3 complete single-thread runs per tracer.
- **Timing runs (CPU process time, s):** baseline [2.706757933, 2.6932066530000007, 1.8176944469999992]; hierarchy [5.7013853139999995, 5.383600467000001, 5.359556854000001].
- **Octree:** adaptive bounded octree over the root AABB, max depth 6 (leaf side 0.019375), 28,185 nodes (24,662 leaves: 6,957 certified exterior, 4,139 certified interior, 13,566 potential surface). Octree build time 1.03 s (excluded from trace times).
- **Conservative interval certificate:** each node stores `[f_min, f_max]`, the min/max over all grid samples of the trilinear cells overlapping its AABB.  Because a trilinear function attains extrema at cell corners, this conservatively encloses the field on the node.  Nodes with `f_min > eps_hit` are certified exterior, nodes with `f_max < -eps_hit` certified interior; all other nodes are potential and are subdivided (or locally marched at leaves).
- **Baseline:** full-field sphere tracing from the root AABB entry using `d*stepScale` (clamped by `0.5*eps_hit`), matching the runtime's dense-grid march loop.
- **Hierarchy-first:** front-to-back octree traversal with an explicit stack, ray-AABB slab tests, conservative node classification, skipping of certified exterior/interior nodes by advancing the ray interval, and clipped local sphere tracing only inside potential leaves. Traversal stops at the first certified local hit; per-ray local evaluation budget matches the baseline max steps.

## Measured results

| Metric | Baseline sphere tracing | Hierarchy-first octree traversal | Reduction / change |
|---|---:|---:|---:|
| Hit pixels (of 307,200) | 44,663 | 44,662 | -1 |
| Hit rate (all pixels) | 14.54% | 14.54% | -0.0003 pp |
| Hit rate (root-box rays) | 25.36% | 25.36% | — |
| Root-box intersecting rays | 176,129 | 176,129 | — |
| Total field evaluations | 1,158,507 | 648,673 | 44.01% |
| Total march steps | 1,158,507 | 648,673 | 44.01% |
| Avg steps / all pixels | 3.771 | 2.112 | 0.560× |
| Avg steps / root-box ray | 6.578 | 3.683 | 0.560× |
| Avg steps / hit ray | 10.891 | 11.053 | 1.015× |
| Avg steps / root-box miss ray | 5.112 | 1.179 | — |
| CPU trace time (single thread, process time) | 2.693 s | 5.384 s | 2.00× baseline time (0.50× speedup) |
| CPU trace time / frame | 2693.2 ms | 5383.6 ms | 2.00× baseline time |
| Field eval throughput | 430,159/s | 120,491/s | — |
| Budget-exhausted rays (max 192 steps) | 4 | 6 | — |

Note: in this interpreted Python prototype the hierarchy-first tracer takes 2.00× the baseline CPU process time (0.50× speedup) even though it performs 44.0% fewer field evaluations, because per-node slab tests and classifications in Python are expensive. This CPU timing is not a GPU/runtime claim.

### Field-evaluation work by ray outcome

| Ray group | Baseline evals | Hierarchy-first evals | Reduction |
|---|---:|---:|---:|
| Hit rays | 486,427 | 493,662 | -1.49% |
| Root-box intersect, miss rays | 672,080 | 155,011 | 76.94% |
| Background rays (root-box miss) | 0 | 0 | — |

The large overall reduction is driven by root-box miss rays, which skip certified exterior leaves without field evaluation; hit rays perform slightly more local evaluations in the hierarchy-first tracer because marching is clipped/re-evaluated at potential-leaf boundaries.

### Hierarchy-first traversal / classification counts

| Counter | Measured count | Per all 307,200 rays | Per root-box ray |
|---|---:|---:|---:|
| Ray-AABB slab tests | 11,211,872 | 36.497 | 63.657 |
| Nodes classified | 2,740,639 | 8.921 | 15.560 |
| Certified exterior classifications / skips | 1,193,948 | 3.887 | 6.779 |
| Certified interior classifications / skips | 0 | 0.000 | 0.000 |
| Potential internal classifications | 1,363,084 | 4.437 | 7.739 |
| Potential leaf classifications | 183,607 | 0.598 | 1.042 |
| Certified region skips (total) | 1,193,948 | 3.887 | 6.779 |
| Child AABB candidates culled (slab/interval miss) | 8,088,859 | 26.331 | 45.926 |
| Potential leaf entries | 183,607 | 0.598 | 1.042 |

- Avg nodes visited: 8.921 per all pixel; 15.560 per root-box ray; 21.846 per hit ray; 13.425 per root-box miss ray.

## Correctness / validation

- **Conservative certificate sampling:** 60,000 random interior points sampled across 11,096 skipped leaves; violations = 0 (minimum margin to threshold 3.195e-03).
- **Hit-mask parity:** 1 differing pixels out of 307,200 (99.9997% agreement); baseline-only 1, hierarchy-only 0.
- **Hit distance (both-hit pixels):** mean |Δt| = 4.159e-05, max |Δt| = 1.269e-04 world units.
- **Rendered image difference:** PSNR 61.25 dB, max absolute channel difference 5.391e-01.

## Figures

- `docs/report/figures/prototypes/traversal_cpu_renders.png` — Side-by-side CPU prototype renders (baseline vs hierarchy-first).
- `docs/report/figures/prototypes/traversal_cpu_difference.png` — Hit-mask agreement, hit-distance difference, and amplified render difference.
- `docs/report/figures/prototypes/traversal_cpu_work_maps.png` — Per-pixel field-evaluation work maps and saved evaluations.
- `docs/report/figures/prototypes/traversal_cpu_octree.png` — Conservative octree leaf classification on the z = 0 slice with F = 0 contour.
- `docs/report/figures/prototypes/traversal_cpu_metrics.png` — Measured work, timing, and traversal/classification count charts.

## Limitations

- CPU Python prototype only; timing is single-threaded Python 3.12 scalar tracing, not comparable in absolute terms to GPU Vulkan shader timings.
- Decoded reference field is the uncompressed 128^3 FP32 grid from none.sdfc with trilinear interpolation; no compressed codec, LOD switching, secondary rays, shadows or normals-by-traversal are exercised.
- The octree is built from conservative per-node min/max sample intervals (exact for trilinear cell corner bounds) at max depth 6; deeper octrees or tighter interval/derivative bounds would change traversal counts and work reduction.
- Local sphere tracing inside potential leaves uses the same standard d*0.85 step as the baseline and clips stepping to leaf boundaries; it assumes the trilinear field behaves like a conservative distance field, as the production dense-grid march does.
- The presented timing includes only primary-ray tracing; the octree build time and CPU render shading are reported separately and excluded from trace time.
- In this interpreted Python prototype, hierarchy-first traversal is slower in CPU time than the baseline sphere trace despite 44% fewer field evaluations, because millions of per-node AABB slab tests and classifications in Python dominate; a compiled/GPU implementation is not benchmarked here.
- Interior-region skipping is implemented and certified, but primary rays from the outside camera hit the surface before crossing certified interior leaves, so the measured interior-skip count is 0.
- Primary camera rays originate outside the root box; inside-origin/refraction and secondary-ray semantics of the report were not benchmarked.
