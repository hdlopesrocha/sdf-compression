# SDF Runtime Scheduler & Execution Planner — Results (Prompt 10)

Research prototype only; production runtime, shaders, codecs and `.sdfc` compatibility are unchanged.

## Environment and protocol

- CPU: AMD Ryzen 9 6900HX with Radeon Graphics; GPU: AMD Radeon Graphics (RADV REMBRANDT) (radv, timestamp period 10 ns)
- Tools: shaderc v2023.8 unknown hash, 2025-04-29; SPIRV-Tools v2025.1 unknown hash, 2026-05-13T06:03:38+00:00; g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0
- Controlled protocol: 10 procedural scenes, 256×192, 3-frame sequence (stable, identical static camera, rapid camera), real Vulkan timestamp GPU pass timing + host wall timing; RADV shader compiler register/spill stats; 8-frame smooth-camera temporal study.
- Total prototype runtime: 161.2 s

## Headline metrics

- **Scenes / strategies:** 10 scenes / 10 strategies (3-frame stable+static+rapid sequences)
- **Baseline mean GPU ms/frame (frame0):** 1.9358
- **Best mean GPU frame0 strategy:** frame_budget (0.8377 ms, x2.07 geomean)
- **Best >=40 dB mean GPU strategy:** hierarchical_pruning (0.9362 ms, PSNR 54.21 dB, x1.82)
- **Hierarchical pruning mean GPU / speedup:** 0.9362 ms / x1.82
- **Adaptive LOD mean GPU / speedup:** 0.9900 ms / x1.73
- **Active compaction mean GPU / speedup:** 1.1361 ms / x1.52
- **Persistent queue mean GPU / speedup:** 2.9045 ms / x0.69
- **Wavefront mean GPU / speedup:** 1.2103 ms / x1.40
- **Temporal mean GPU / rapid worst:** 1.0107 ms / 1.1872 ms
- **Combined mean GPU / speedup:** 1.1936 ms / x1.44
- **Frame-budget mean GPU / PSNR:** 0.8377 ms / 36.28 dB
- **Budget sweep compliant / total:** 14 / 20 within 5%
- **Plan cost model heldout R2 / MAE (ms):** 0.420 / 0.1561
- **Pass cost model heldout R2 / MAE (ms):** 0.699 / 0.3370
- **Max VGPRs / spilled VGPRs:** 168 / 0
- **Adversarial overflow checks passed:** 2 / 2
- **Workgroup / persistent mapping rows:** 36 (WG 32/64/128 + persistent groups 16/64/256)
- **Total prototype runtime (s):** 161.2

## Strategy summary (mean over 10 scenes)

| Strategy | Stable GPU ms | Rapid GPU ms | Geomean speedup | Host overhead ms | PSNR dB | Hit IoU | Field evals/frame | Prim evals/frame | Max VGPRs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 1.9358 | 1.9539 | 1.00× | 0.1442 | 120.00 | 1.0000 | 624,876 | 41,920,501 | 56 |
| front_to_back | 0.9977 | 1.2083 | 1.73× | 0.1146 | 54.21 | 0.9998 | 141,104 | 503,162 | 168 |
| hierarchical_pruning | 0.9362 | 1.1214 | 1.82× | 0.1075 | 54.21 | 0.9998 | 117,553 | 469,860 | 168 |
| adaptive_lod | 0.9900 | 1.1702 | 1.73× | 0.1948 | 42.11 | 0.9985 | 117,381 | 443,053 | 168 |
| active_compaction | 1.1361 | 1.3108 | 1.52× | 0.2571 | 54.21 | 0.9998 | 117,553 | 469,860 | 168 |
| persistent_queue | 2.9045 | 3.6161 | 0.69× | 0.1827 | 120.00 | 1.0000 | 624,876 | 41,920,501 | 64 |
| wavefront | 1.2103 | 1.3733 | 1.40× | 0.4052 | 54.21 | 0.9998 | 117,553 | 469,860 | 168 |
| temporal | 1.0107 | 1.1872 | 1.69× | 0.1993 | 42.11 | 0.9985 | 117,381 | 443,053 | 168 |
| frame_budget | 0.8377 | 1.0218 | 2.07× | 0.2032 | 36.28 | 0.9799 | 105,757 | 420,281 | 168 |
| combined | 1.1936 | 1.3754 | 1.44× | 0.2913 | 42.11 | 0.9985 | 117,381 | 443,053 | 168 |

## Production runtime audit (separate protocol context)

- `none` rabbit 640×480: finest/best march 5.36 ms, total 5.37 ms, hit rate 0.1454, avg steps 3.77
- `hybrid` rabbit 640×480: finest/best march 14.85 ms, total 15.24 ms, hit rate 0.1450, avg steps 3.79
- `adaptive` rabbit 640×480: finest/best march 81.24 ms, total 81.28 ms, hit rate 0.1418, avg steps 19.14
- `xdf` rabbit 640×480: finest/best march 36.57 ms, total 36.82 ms, hit rate 0.1450, avg steps 6.16

## Temporal stability

- mechanical: baseline flicker 0.01162; adaptive_no_hysteresis: LOD changes 85, flicker 0.01167, PSNR 40.60 dB; adaptive_hysteresis: LOD changes 0, flicker 0.01167, PSNR 40.67 dB; temporal_hysteresis: LOD changes 0, flicker 0.01167, PSNR 40.67 dB
- transparent_reflective: baseline flicker 0.00788; adaptive_no_hysteresis: LOD changes 15, flicker 0.00791, PSNR 43.86 dB; adaptive_hysteresis: LOD changes 0, flicker 0.00791, PSNR 43.86 dB; temporal_hysteresis: LOD changes 0, flicker 0.00791, PSNR 43.86 dB
- high_detail_foreground: baseline flicker 0.00805; adaptive_no_hysteresis: LOD changes 63, flicker 0.00806, PSNR 37.32 dB; adaptive_hysteresis: LOD changes 0, flicker 0.00805, PSNR 37.52 dB; temporal_hysteresis: LOD changes 0, flicker 0.00805, PSNR 37.52 dB
- rapid_camera: baseline flicker 0.00893; adaptive_no_hysteresis: LOD changes 50, flicker 0.00894, PSNR 48.51 dB; adaptive_hysteresis: LOD changes 0, flicker 0.00893, PSNR 48.73 dB; temporal_hysteresis: LOD changes 0, flicker 0.00893, PSNR 48.73 dB

## Frame-budget sweep

- transparent_reflective budget 0.116 ms (35% baseline): plan lod0_no_shadow_no_reflection, predicted 0.631, actual 0.798 ms, exhausted=True, PSNR 24.47 dB
- transparent_reflective budget 0.165 ms (50% baseline): plan lod0_no_shadow_no_reflection, predicted 0.631, actual 0.800 ms, exhausted=True, PSNR 24.47 dB
- transparent_reflective budget 0.215 ms (65% baseline): plan lod0_no_shadow_no_reflection, predicted 0.631, actual 0.808 ms, exhausted=True, PSNR 24.47 dB
- transparent_reflective budget 0.264 ms (80% baseline): plan lod0_no_shadow_no_reflection, predicted 0.631, actual 0.797 ms, exhausted=True, PSNR 24.47 dB
- transparent_reflective budget 0.330 ms (100% baseline): plan lod0_no_shadow_no_reflection, predicted 0.631, actual 0.796 ms, exhausted=True, PSNR 24.47 dB
- high_detail_foreground budget 1.320 ms (35% baseline): plan full_lod2_shadow_reflection, predicted 1.077, actual 1.223 ms, exhausted=False, PSNR 37.45 dB
- high_detail_foreground budget 1.886 ms (50% baseline): plan full_lod2_shadow_reflection, predicted 1.077, actual 1.217 ms, exhausted=False, PSNR 37.45 dB
- high_detail_foreground budget 2.452 ms (65% baseline): plan full_lod2_shadow_reflection, predicted 1.077, actual 1.217 ms, exhausted=False, PSNR 37.45 dB
- high_detail_foreground budget 3.018 ms (80% baseline): plan full_lod2_shadow_reflection, predicted 1.077, actual 1.230 ms, exhausted=False, PSNR 37.45 dB
- high_detail_foreground budget 3.772 ms (100% baseline): plan full_lod2_shadow_reflection, predicted 1.077, actual 1.204 ms, exhausted=False, PSNR 37.45 dB
- large_distant budget 0.435 ms (35% baseline): plan lod0_no_shadow_no_reflection, predicted 0.620, actual 0.405 ms, exhausted=True, PSNR 31.26 dB
- large_distant budget 0.622 ms (50% baseline): plan lod1_no_shadow_no_reflection, predicted 0.594, actual 0.396 ms, exhausted=False, PSNR 33.92 dB
- large_distant budget 0.808 ms (65% baseline): plan lod2_shadow_no_reflection, predicted 0.754, actual 0.551 ms, exhausted=False, PSNR 38.57 dB
- large_distant budget 0.995 ms (80% baseline): plan full_lod2_shadow_reflection, predicted 0.857, actual 0.609 ms, exhausted=False, PSNR 39.10 dB
- large_distant budget 1.243 ms (100% baseline): plan full_lod2_shadow_reflection, predicted 0.857, actual 0.617 ms, exhausted=False, PSNR 39.10 dB
- rapid_camera budget 0.439 ms (35% baseline): plan lod0_no_shadow_no_reflection, predicted 0.642, actual 0.584 ms, exhausted=True, PSNR 24.87 dB
- rapid_camera budget 0.627 ms (50% baseline): plan lod1_no_shadow_no_reflection, predicted 0.615, actual 0.593 ms, exhausted=False, PSNR 25.23 dB
- rapid_camera budget 0.815 ms (65% baseline): plan lod2_shadow_no_reflection, predicted 0.781, actual 0.751 ms, exhausted=False, PSNR 31.28 dB
- rapid_camera budget 1.003 ms (80% baseline): plan full_lod2_shadow_reflection, predicted 0.888, actual 0.878 ms, exhausted=False, PSNR 48.96 dB
- rapid_camera budget 1.254 ms (100% baseline): plan full_lod2_shadow_reflection, predicted 0.888, actual 0.895 ms, exhausted=False, PSNR 48.96 dB

## Adversarial checks

- active_compaction_queue_overflow_capacity16: overflow=4967, preserved=True, quality=54.02 dB, IoU=0.9998
- wavefront_secondary_queue_overflow_capacity8: overflow=7742, preserved=True, quality=50.44 dB, IoU=1.0000

## GPU mapping sweep (actual GPU times)

- terrain / baseline / WG 32: 1.6482 ms (frame0)
- terrain / baseline / WG 64: 1.6230 ms (frame0)
- terrain / baseline / WG 128: 1.6024 ms (frame0)
- terrain / hierarchical_pruning / WG 32: 0.5184 ms (frame0)
- terrain / hierarchical_pruning / WG 64: 0.6835 ms (frame0)
- terrain / hierarchical_pruning / WG 128: 0.7033 ms (frame0)
- terrain / adaptive_lod / WG 32: 0.5942 ms (frame0)
- terrain / adaptive_lod / WG 64: 0.6843 ms (frame0)
- terrain / adaptive_lod / WG 128: 0.7347 ms (frame0)
- terrain / persistent groups 16: 7.4600 ms, hit IoU 1.0000
- terrain / persistent groups 64: 2.0443 ms, hit IoU 1.0000
- terrain / persistent groups 256: 1.7510 ms, hit IoU 1.0000
- vegetation / baseline / WG 32: 3.2873 ms (frame0)
- vegetation / baseline / WG 64: 3.2598 ms (frame0)
- vegetation / baseline / WG 128: 3.4183 ms (frame0)
- vegetation / hierarchical_pruning / WG 32: 0.8530 ms (frame0)
- vegetation / hierarchical_pruning / WG 64: 1.1059 ms (frame0)
- vegetation / hierarchical_pruning / WG 128: 1.2244 ms (frame0)
- vegetation / adaptive_lod / WG 32: 0.9073 ms (frame0)
- vegetation / adaptive_lod / WG 64: 1.1899 ms (frame0)
- vegetation / adaptive_lod / WG 128: 1.3089 ms (frame0)
- vegetation / persistent groups 16: 19.2872 ms, hit IoU 1.0000
- vegetation / persistent groups 64: 5.7949 ms, hit IoU 1.0000
- vegetation / persistent groups 256: 3.6671 ms, hit IoU 1.0000
- high_detail_foreground / baseline / WG 32: 3.9208 ms (frame0)
- high_detail_foreground / baseline / WG 64: 3.7105 ms (frame0)
- high_detail_foreground / baseline / WG 128: 4.0052 ms (frame0)
- high_detail_foreground / hierarchical_pruning / WG 32: 0.9129 ms (frame0)
- high_detail_foreground / hierarchical_pruning / WG 64: 1.1530 ms (frame0)
- high_detail_foreground / hierarchical_pruning / WG 128: 1.3065 ms (frame0)
- high_detail_foreground / adaptive_lod / WG 32: 0.9386 ms (frame0)
- high_detail_foreground / adaptive_lod / WG 64: 1.2106 ms (frame0)
- high_detail_foreground / adaptive_lod / WG 128: 1.3611 ms (frame0)
- high_detail_foreground / persistent groups 16: 20.4275 ms, hit IoU 1.0000
- high_detail_foreground / persistent groups 64: 6.0260 ms, hit IoU 1.0000
- high_detail_foreground / persistent groups 256: 4.1299 ms, hit IoU 1.0000

## Figures

![Runtime scheduler architecture: work decomposition, priority/temporal/budget planning, GPU work distribution and ten controlled strategies.](../../../docs/report/figures/prototypes/runtime_scheduler_architecture.png)

*Runtime scheduler architecture: work decomposition, priority/temporal/budget planning, GPU work distribution and ten controlled strategies.*

![Main matrix performance: mean stable/rapid GPU times, geomean speedup versus baseline and measured host/scheduling overhead.](../../../docs/report/figures/prototypes/runtime_scheduler_main_performance.png)

*Main matrix performance: mean stable/rapid GPU times, geomean speedup versus baseline and measured host/scheduling overhead.*

![Per-scene × strategy GPU time and log2 speedup versus baseline, highlighting strategy/scene dependence.](../../../docs/report/figures/prototypes/runtime_scheduler_scene_matrix.png)

*Per-scene × strategy GPU time and log2 speedup versus baseline, highlighting strategy/scene dependence.*

![Work counters (field/primitive evaluations) and image quality/visibility validation for every strategy.](../../../docs/report/figures/prototypes/runtime_scheduler_work_quality.png)

*Work counters (field/primitive evaluations) and image quality/visibility validation for every strategy.*

![Temporal stability: LOD changes, frame-to-frame flicker and GPU cost with/without hysteresis on smooth-camera sequences.](../../../docs/report/figures/prototypes/runtime_scheduler_temporal.png)

*Temporal stability: LOD changes, frame-to-frame flicker and GPU cost with/without hysteresis on smooth-camera sequences.*

![Cost model measured-vs-predicted plan/pass GPU costs and actual RADV register pressure statistics.](../../../docs/report/figures/prototypes/runtime_scheduler_cost_model.png)

*Cost model measured-vs-predicted plan/pass GPU costs and actual RADV register pressure statistics.*

![Frame-budget sweep on held-out scenes: actual versus configured budget, quality/time trade-off and selected priority plans.](../../../docs/report/figures/prototypes/runtime_scheduler_budget.png)

*Frame-budget sweep on held-out scenes: actual versus configured budget, quality/time trade-off and selected priority plans.*

![Controlled scene library: baseline renders of the ten procedural benchmark scenes.](../../../docs/report/figures/prototypes/runtime_scheduler_scene_gallery.png)

*Controlled scene library: baseline renders of the ten procedural benchmark scenes.*

![Representative baseline renders and amplified absolute difference maps for adaptive LOD, combined and frame-budget strategies with measured PSNR/hit IoU.](../../../docs/report/figures/prototypes/runtime_scheduler_quality_diffs.png)

*Representative baseline renders and amplified absolute difference maps for adaptive LOD, combined and frame-budget strategies with measured PSNR/hit IoU.*

![Auxiliary GPU-mapping experiments: workgroup-size and persistent-pool sweeps, active/queued pixel fractions and per-pixel divergence proxies.](../../../docs/report/figures/prototypes/runtime_scheduler_mapping.png)

*Auxiliary GPU-mapping experiments: workgroup-size and persistent-pool sweeps, active/queued pixel fractions and per-pixel divergence proxies.*

## Notes

- All controlled experiment GPU numbers are real Vulkan timestamp measurements of generated compute kernels from the standalone research runner; CPU planning/cost-model code is isolated under tools/report_prototypes/runtime_scheduler/.
- The controlled scenes are procedural exact SDF primitive unions/subtractions; the production runtime audit uses existing .sdfc assets and is reported separately with a different protocol.
- Baseline is one-ray-per-pixel direct primitive field evaluation with inline secondary queries; hierarchical strategies use the occupied octree with leaf-local primitive lists and conservative interval bounds from 1-Lipschitz scene fields.
- Register counts (VGPRs/SGPRs/spills/code size) are actual RADV compiler statistics captured with RADV_DEBUG=shaderstats at pipeline creation; timing excludes pipeline compilation.
- The temporal strategy reuses a previous frame's hit/depth buffer ONLY when scene identity and the complete camera basis match bitwise within tolerance; any rapid camera change invalidates the cache and retraces (reported in frame2). LOD history is a hint revalidated every frame against projected error.
- Frame-budget planner always executes mandatory primary visibility and transmission; it defers optional shadows/detail/reflection under the priority plan, records budget exhaustion/overrun honestly instead of silently violating the budget.
- Negative results are retained: persistent queues and wavefront multi-pass scheduling are slower on several scenes; active compaction adds broad-phase/host-sync overhead when active rays are a large fraction or per-ray work dominates; hierarchy can lose to brute force on tiny primitive counts due node traversal/register pressure.
- Conservative visibility/transparency guarantees are enforced in the prototype: active-ray compaction only rejects rays that miss every occupied node (never opaque/transparent surface rays); queue overflow traces inline; the frame-budget planner always executes primary visibility and transmission for transparent materials; hierarchical pruning only drops nodes whose conservative 1-Lipschitz interval cannot contain the zero set.
- GPU mappings compared include one-ray-per-pixel baseline, active-ray compaction, persistent workgroups, wavefront secondary passes, combined hybrid passes, plus auxiliary workgroup-size (32/64/128) and persistent-group (16/64/256) sweeps. Subgroup intrinsics and batched multi-ray evaluation remain future work and are not claimed.
- No production codec, shader, runtime implementation or .sdfc/FLDD format was modified; production integration is deliberately gated on demonstrated benefits.

## Limitations

- The controlled scenes use exact short analytical primitive lists (10-145 primitives) with representative procedural geometry, not committed production assets; absolute timings are not comparable to the 640x480 production rabbit benchmark.
- The GPU kernels are standalone research shaders with one large common include; compiler register allocation (up to ~168 VGPRs) and local stack arrays may differ from a hand-tuned production shader. Register pressure is measured via RADV shaderstats, but hardware occupancy is not directly exposed. Subgroup-level warp primitives and batched multi-ray tensor evaluation were not implemented; workgroup sizes 32/64/128 and persistent group-pool sizes 16/64/256 are measured instead.
- Secondary shading is a simplified single-bounce model (diffuse + shadow, mirror reflection, transmission through glass) rather than full production PBR material lab / multi-bounce refraction; images validate scheduling correctness, not final production appearance.
- The adaptive LOD uses empirical projected-error samples per leaf and hysteresis, not formal global error certificates; coarse LOD levels intentionally trade image/detail error for cost and are measured against baseline.
- Temporal reuse caches only exact-camera hit/depth results plus LOD history hints; reprojected motion-vector hit reuse, shadow-map caching and structural subexpression cache across frames are investigated/listed but not implemented in the GPU prototype.
- Frame-budget decisions use a calibrated host-side linear surrogate; predicted plan costs can differ from measured GPU time on held-out scenes (overruns and exhaustions are reported). A real production implementation would need GPU-side timestamp feedback and tighter calibration.
- Wavefront secondary queues and active-ray compaction require host dispatch boundaries in this prototype; queue overhead and host waits are included in wall time and reported separately from GPU timestamp time. Queue overflow falls back inline for correctness, but a production queue would need device-side continuation.
- Only one GPU (AMD Radeon RADV Rembrandt) and one resolution (256x192) are measured; power/clock state and background desktop GPU load can affect absolute timestamps, mitigated with warmup/repeats/medians.

Raw measurements: [`assets/prototypes/runtime_scheduler_results.json`](../../../assets/prototypes/runtime_scheduler_results.json) · Cost model: [`assets/prototypes/runtime_scheduler_cost_model.json`](../../../assets/prototypes/runtime_scheduler_cost_model.json) · Report: [`docs/report/sdf_runtime_scheduler_execution_planner.tex`](../../../docs/report/sdf_runtime_scheduler_execution_planner.tex)
