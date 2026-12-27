# Runtime OER Prototype Results

Experiment from `docs/report/self_optimizing_sdf_runtime.tex`: tensor-train (evaluator type 12) canonical direct contraction OER vs prepared per-LOD FP16 cache OER.

- Status: **ok**
- Generated (UTC): 2026-12-27T13:50:28Z
- Hardware GPU (CLI): `AMD Radeon Graphics (RADV REMBRANDT) (type=1, api=1.4.318, timestamps=1)`
- Repository: `/home/hdlrocha/sdf-compression`; binary: `/tmp/opencode/sdf_runtime_clean/build/sdfc`
- Measurement build note: The recorded run used the clean HEAD snapshot binary listed in metrics.binary (built from git HEAD with the repository Makefile) because the shared working-tree build/ was concurrently being modified by other prototype work; run_prototype.py defaults to build/sdfc + build/shaders on a clean checkout and accepts --bin/--shader-dir.
- No source, shader, report or web files were modified by the prototype.

## Method

1. Generate matched canonical assets with `build/sdfc compress --algorithm tensor_train --preset balanced --validation-samples 12000` once with `--tensor-runtime direct` and once with `--tensor-runtime cache` (only the runtime mode differs).
2. Parse `sdfc info` for serialized/stored/runtime bytes, mode, LOD and validation metadata; measure actual `.sdfc` file bytes and SHA-256.
3. Run real GPU renders with `build/sdfc render --profile-batches 3 --profile-frames 5` on both assets for five workload/render profiles (manual/auto LOD, neutral/glass material, 320×240–640×480), parsing GPU ray-march time, total pass time, GPU asset/total buffer memory and GPU device string.
4. Measure host runtime preparation via repeated `sdfc info` wall time and cold start/upload via repeated tiny 8×8 renders; derive the cache one-time overhead `C0` from actual timings.
5. Compare direct/cache rendered PNGs for visual equivalence and optionally probe random-access query dispatch via `sdfc query`.
6. Evaluate a deterministic host-side break-even policy across expected lifetime, change period, VRAM budget and safety-factor threshold sweeps; produce figures and this JSON/Markdown summary.

## Commands

```bash
# compress_direct
/tmp/opencode/sdf_runtime_clean/build/sdfc compress --input rabbit.obj --output /tmp/opencode/sdf_runtime_prototype_work/tt_direct.sdfc --algorithm tensor_train --preset balanced --tensor-runtime direct --validation-samples 12000 --shader-dir /tmp/opencode/sdf_runtime_clean/build/shaders
# compress_cache
/tmp/opencode/sdf_runtime_clean/build/sdfc compress --input rabbit.obj --output /tmp/opencode/sdf_runtime_prototype_work/tt_cache.sdfc --algorithm tensor_train --preset balanced --tensor-runtime cache --validation-samples 12000 --shader-dir /tmp/opencode/sdf_runtime_clean/build/shaders
# info_direct
/tmp/opencode/sdf_runtime_clean/build/sdfc info /tmp/opencode/sdf_runtime_prototype_work/tt_direct.sdfc
# info_cache
/tmp/opencode/sdf_runtime_clean/build/sdfc info /tmp/opencode/sdf_runtime_prototype_work/tt_cache.sdfc
# reproduce everything
python3 tools/report_prototypes/runtime/run_prototype.py
```

## Measured results

### Serialized bytes and GPU memory

| Asset | `.sdfc` file (bytes) | Stored field (KiB, info) | Runtime field (KiB, info) | GPU asset (KiB, render) | GPU total 640×480 (KiB) | Mode |
|---|---:|---:|---:|---:|---:|---|
| direct | 981367 | 578.6 | 965.2 | 966.6 | 3366.7 | `direct` |
| cache | 981367 | 578.6 | 8192.1 | 8193.5 | 10593.6 | `cache` |

- Cache GPU asset overhead over direct: **7226.9 KiB (7.06 MiB)**; runtime field ratio 8.49×.
- Serialized `.sdfc` files are identical in size (981367 bytes); the canonical field payload is unchanged in size (mode flag/string differs).

### GPU profile timing (`--profile-batches 3 --profile-frames 5`)

| Workload | Direct ray-march (ms) | Cache ray-march (ms) | Saving (ms) | Speed-up | Direct total (ms) | Cache total (ms) | Hit rate diff | Avg steps diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| neutral, manual LOD1, 640x480 | 14.394 | 4.546 | 9.848 | 3.17× | 14.403 | 4.556 | 0.000000 | 0.0001 |
| neutral, manual LOD1, 320x240 | 4.856 | 1.213 | 3.644 | 4.00× | 4.867 | 1.218 | 0.000000 | 0.0001 |
| neutral, auto LOD, 480x360 | 9.168 | 2.765 | 6.402 | 3.32× | 9.175 | 2.777 | 0.000000 | 0.0000 |
| neutral, auto LOD, 320x240 | 4.882 | 1.485 | 3.398 | 3.29× | 4.893 | 1.495 | 0.000000 | 0.0001 |
| glass transmission, auto LOD, 320x240 | 25.408 | 4.736 | 20.672 | 5.36× | 25.415 | 4.746 | 0.000000 | 0.0001 |

- All GPU numbers are hardware timestamp measurements from the actual render runs; `--profile-batches` takes the best 3 batches of 5 frames after warm-up. Shared-machine load can still cause run-to-run variation.

### Host prepare, cold start, and update overhead

- `sdfc info` process wall median: direct **82.19 ms**, cache **180.59 ms** → host runtime-preparation delta **98.40 ms** (n=7).
- Tiny 8×8 cold-start render median: direct **87.86 ms**, cache **156.43 ms** → cold-start/upload delta **68.57 ms** (n=7).
- Policy one-time overhead `C0 = max(prepare_delta, cold_start_delta)` = **98.40 ms**.

| Workload | Direct non-march ms | Cache non-march ms |
|---|---:|---:|
| neutral_finest_640x480 | 0.0088 | 0.0100 |
| neutral_finest_320x240 | 0.0101 | 0.0059 |
| neutral_auto_480x360 | 0.0070 | 0.0119 |
| neutral_auto_320x240 | 0.0106 | 0.0106 |
| glass_auto_320x240 | 0.0071 | 0.0103 |

- Non-march pass overhead is `bestTotalMs - bestMarchMs` (LOD select/activate/update and submission overhead). The CLI has no runtime hot-swap command; `--tensor-runtime cache|direct` is selected at compression/load time, so update/prepare cost is measured as host prepare/cold-start + per-frame non-march passes. No runtime OER update mechanism exists to time separately.

### Random-access query probe (`sdfc query`, operation 5 collision)

- Evaluated 4096 deterministic random points in [-1,1]^3; direct vs cache SDF values: max |Δ| **0.000241**, RMS **0.000067** (FP16 cache quantization).

- Process-wall derived dispatch (+print) estimate: direct **0.08 ms** (0.02 µs/point), cache **0.43 ms** (0.10 µs/point). This subtracts the 1-point process run and includes output formatting/printing to `/dev/null` and GPU upload/readback; treat as a coarse CLI-level random-access comparison, not a pure per-evaluation microbenchmark.

### Visual equivalence of rendered outputs

| Workload | Max channel diff | Mean abs diff | Fraction pixels >2/255 |
|---|---:|---:|---:|
| neutral_finest_640x480 | 1 | 0.0004 | 0.0000% |
| neutral_finest_320x240 | 1 | 0.0004 | 0.0000% |
| neutral_auto_480x360 | 1 | 0.0004 | 0.0000% |
| neutral_auto_320x240 | 1 | 0.0004 | 0.0000% |
| glass_auto_320x240 | 174 | 0.0743 | 0.4115% |

## Deterministic break-even policy

Deterministic host-side break-even policy implemented in run_prototype.py: choose cache OER iff saving>0, cache GPU asset memory <= budget, remaining effective frames (min(expected_frames, change_period_frames)-observed) >= safety_factor * C0 / saving, and net benefit > 0. No online ML or bandit.

With measured `C0 = 98.40 ms`, default safety factor 1.25, and default VRAM budget 16 MiB:

| Workload | Δ per frame (ms) | Break-even frames | Required frames (1.25×) | Cache GPU asset (MiB) |
|---|---:|---:|---:|---:|
| neutral, manual LOD1, 640x480 | 9.848 | 9.99 | 12.49 | 8.00 |
| neutral, manual LOD1, 320x240 | 3.644 | 27.00 | 33.75 | 8.00 |
| neutral, auto LOD, 480x360 | 6.402 | 15.37 | 19.21 | 8.00 |
| neutral, auto LOD, 320x240 | 3.398 | 28.96 | 36.20 | 8.00 |
| glass transmission, auto LOD, 320x240 | 20.672 | 4.76 | 5.95 | 8.00 |

### Scenario decisions

| Scenario | Workload | Expected frames | Change period | Memory budget (MiB) | Decision | Reason |
|---|---|---:|---:|---:|---|---|
| short_preview | neutral_finest_640x480 | 5.0 | 5 | 16.0 | **direct** | lifetime_below_break_even_or_net_benefit_nonpositive |
| stable_neutral_session | neutral_finest_640x480 | 600.0 | ∞ | 16.0 | **cache** | measured_net_benefit_positive_within_memory_budget |
| stable_neutral_lowres | neutral_auto_320x240 | 600.0 | ∞ | 16.0 | **cache** | measured_net_benefit_positive_within_memory_budget |
| stable_glass_session | glass_auto_320x240 | 600.0 | ∞ | 16.0 | **cache** | measured_net_benefit_positive_within_memory_budget |
| memory_tight | neutral_finest_640x480 | 600.0 | ∞ | 6.0 | **direct** | cache_asset_memory_exceeds_budget |
| rapid_changes | neutral_auto_480x360 | 600.0 | 3 | 16.0 | **direct** | lifetime_below_break_even_or_net_benefit_nonpositive |

- Threshold sweeps (expected lifetime, change period, memory budget, safety factor, and an online trigger-threshold simulation) are stored in `assets/prototypes/runtime_results.json` under `metrics.policy.sweeps` and plotted in `docs/report/figures/prototypes/runtime_threshold_sweeps.png`.
- Key observed thresholds: cache VRAM footprint is ~8.0 MiB, so budgets below that select direct; break-even is around a few frames for the measured workloads but safety/lifetime/change-period thresholds select direct for very short sessions, frequent changes, or memory-tight scenes.

## Figures

- `docs/report/figures/prototypes/runtime_break_even.png` — Cumulative ray-march cost curves, measured break-even frames and per-workload saving.
- `docs/report/figures/prototypes/runtime_profile_timing.png` — Measured GPU --profile-batches direct vs cache timing and non-march/update pass overhead across five workload/resolution profiles.
- `docs/report/figures/prototypes/runtime_memory_storage.png` — Serialized bytes vs runtime field/GPU asset memory and host prepare/cold-start overhead.
- `docs/report/figures/prototypes/runtime_threshold_sweeps.png` — Deterministic cost-model threshold sweeps over expected frames, change period, safety factor and online trigger threshold.
- `docs/report/figures/prototypes/runtime_storyboard.png` — Storyboard-style comparison: direct/cache renders, amplified pixel difference, memory/timing charts and policy pipeline.

## Limitations

- Single GPU/driver (RADV/REMBRANDT) and one canonical tensor-train rabbit asset; results are not universal hardware claims.
- GPU timings are timestamp measurements from --profile-batches (best of 3 batches of 5 frames after warm-up) on a shared machine; transient load can cause run-to-run variation.
- Host prepare/cold-start timings are subprocess wall-time medians and include process startup, file load and Vulkan/shader initialization; only the direct-vs-cache delta is used.
- No in-engine runtime OER manager, buffer versioning, double-buffered activation, validation gate, persistence profile or rollback are implemented or timed; the policy is a host-side deterministic decision script.
- No pure per-evaluation random-access microbenchmark: `sdfc query` timing is CLI process-wall based (if available) and includes printing/upload/readback; it is not a hardware counter measurement.
- Policy threshold sweeps assume the measured per-frame saving stays constant over the session; real workloads with mixed camera/material/LOD changes would require periodic re-profiling and invalidating/changing conditions is represented only by the change_period_frames sweep parameter.
- No energy, thermal or multi-asset sharing measurements; validation cost is not separated from loadAsset.
- FP16 cache quantization is not bit-exact vs direct FP32 dequantized cores: random query SDF values differ slightly (max ~2e-4 in this run) and glass refractive pixels can diverge on rare paths despite near-identical neutral renders.

