# Continuous-Time Rigid / Similarity Motion GPU Prototype — Results

**Status:** measured GPU prototype (`assets/prototypes/temporal_results.json`), paired with the proposal in `docs/report/temporal_sdf_compression.tex`.

## What was implemented

- Optional motion configuration is **separate from `.sdfc` serialization**:
  - sidecar files: `assets/prototypes/temporal_rigid.motion` (185 B) and
    `assets/prototypes/temporal_similarity.motion` (191 B), or
  - CLI flags accepted by `render` and `query`:
    `--motion`, `--motion-sidecar FILE`, `--motion-t T`, `--motion-frequency F`,
    `--motion-phase P`, `--motion-translate x,y,z`, `--motion-rotate-axis x,y,z`,
    `--motion-rotate-deg D`, `--motion-scale A`.
- Closed-form oscillator trajectory around the asset root center `c`:
  - `osc = sin(2*pi*frequency*t + phase)`
  - translation `b(t) = translate * osc`
  - rotation `theta(t) = rotate_deg * osc` about normalized `rotate_axis`
  - uniform scale `s(t) = max(1 + scale_amp * osc, 0.05)`
  - Forward world transform `x = c + s(t) R(theta) (y - c) + b(t)`.
  - At any timestamp `t` the runtime computes `R(-theta)/s` and uploads the inverse
    similarity affine `y = A x + t` in `RuntimeParams` (random access, no frame state).
- `RuntimeParams` ABI extended from 656 to **720 bytes** (`+64 B`): timestamp/scale/active
  fields plus 3 `vec4` inverse-affine rows (`motionTime`, `motionInvRow0..2`).
- `shaders/common/motion.glsl` applies `inverseMotionPoint()` before all static field
  evaluation (via `foldWorld` in `raymarch.comp` and `field_query.comp`), returns `s * d_local`
  for similarity scaling, transforms ray-AABB intersection into local space for a tight moving
  bound, and scales direct fallback evaluations. Normals are evaluated with the existing
  world-space finite-difference stencil over the transformed evaluator (exact similarity
  gradient; uniform scale cancels in the normalized normal).
- Existing 24 algorithm payloads and serialization format are untouched. Static mode
  (`motionEnabled=false`) and identity timestamps (`osc=0`, e.g. `t=0`, `t=1` with 0.5 Hz)
  short-circuit to exact identity.

### Files changed/added

- `src/core/Config.hpp` — `RuntimeConfig` motion fields.
- `src/runtime/Runtime.hpp`, `src/runtime/Runtime.cpp` — `RuntimeParams` ABI (720 B) and
  closed-form transform upload in `buildParams`.
- `src/app/main.cpp` — sidecar loader + CLI motion flags, usage text.
- `shaders/common/runtime_params.glsl` — motion ABI fields.
- `shaders/common/motion.glsl` — new shared inverse-transform helpers.
- `shaders/raymarch.comp`, `shaders/field_query.comp` — inverse transform before field
  evaluation, scaling and moving AABB in the raymarcher.
- `tools/report_prototypes/temporal/run_temporal_prototype.py` — reproducible benchmark,
  validation, random-access, storage and figure generator.
- `assets/prototypes/temporal_*.motion`, `assets/prototypes/temporal_results.json`.
- `docs/report/figures/prototypes/temporal_*.png`.

## Commands

From repository root:

```bash
make -j$(nproc)
python3 tools/report_prototypes/temporal/run_temporal_prototype.py
./build/sdfc selftest rabbit.sdfc
```

Individual examples:

```bash
./build/sdfc render --asset rabbit.sdfc --out /tmp/frame.png \
  --width 640 --height 480 --material neutral --sky gradient --eval-effort 1 \
  --motion-sidecar assets/prototypes/temporal_rigid.motion --motion-t 0.5 \
  --profile-batches 3 --profile-frames 5

./build/sdfc query --asset assets/algorithms/analytical.sdfc \
  --points "0.1,0.2,0.3" --manual-lod 0 --operation 5 \
  --motion-sidecar assets/prototypes/temporal_rigid.motion --motion-t 0.5
```

(Note: on RADV, the first pipeline compile after changing `raymarch.comp`/`field_query.comp`
was a cold-cache outlier taking ~155 s; subsequent runs use the driver cache and the
warmup in the script excludes it from timing.)

## Measured results

**GPU device:** `AMD Radeon Graphics (RADV REMBRANDT)`.
**Timing protocol:** `render --profile-batches 3 --profile-frames 5`, 640×480,
`yaw=35 pitch=18 distance=2.2 fov=45`, `material=neutral`, `sky=gradient`, `eval-effort=1`;
best GPU-timestamp batch, best of three batches after warmup.

### GPU timings (measured)

| Asset | Mode | t=0.00 | t=0.25 | t=0.50 | t=0.75 | t=1.00 | t=1.50 |
|---|---|---:|---:|---:|---:|---:|---:|
| `rabbit.sdfc` (hybrid, 60,641 nodes, 5 LODs) | static baseline | 9.337 ms | — | — | — | — | — |
| | rigid march ms (total ms) | 9.328 (9.745) | 9.580 (9.935) | 9.866 (10.207) | 9.701 (10.092) | 9.271 (9.659) | 8.634 (9.006) |
| | similarity march ms (total ms) | 9.154 (9.496) | 10.830 (11.237) | 11.366 (11.747) | 10.607 (10.993) | 9.253 (9.646) | 7.324 (7.666) |
| `assets/algorithms/analytical.sdfc` (analytical primitives, 1 LOD) | static baseline | 7.534 ms | — | — | — | — | — |
| | rigid march ms (total ms) | 7.887 (7.899) | 7.684 (7.691) | 8.084 (8.095) | 7.968 (7.979) | 7.549 (7.556) | 7.220 (7.231) |
| | similarity march ms (total ms) | 7.867 (7.879) | 8.501 (8.508) | 9.420 (9.431) | 8.794 (8.806) | 7.854 (7.865) | 6.251 (6.258) |

At identity timestamps (`t=0`, `t=1`) rigid/similarity timings match the static baseline within
run-to-run noise (e.g. rabbit static 9.337 ms vs rigid t=0 9.328 ms). At non-identity timestamps
the time changes with screen coverage / hit rate / average ray steps (e.g. similarity t=0.5:
hit rate 0.1974, avg steps 4.99 vs static 0.1450, avg steps 3.79), not merely transform cost.
Measured `gpuAssetKB` is unchanged by motion (rabbit 15,300.8 KB static and motion;
analytical 2.9 KB static and motion).

### Storage (measured bytes vs modeled K-frame baseline)

Measured sidecar files: rigid **185 B**, similarity **191 B**. The static core is still
required; total temporal storage = core + sidecar. `K * core` is **modeled** using
`K=6` independent copies of the actual static asset file size (no independent frame assets
were generated).

| Asset | Actual static file bytes | 6-frame modeled baseline | Sidecar bytes | Total core+sidecar | Reduction vs 6-frame modeled baseline |
|---|---:|---:|---:|---:|---:|
| `rabbit.sdfc` | 15,821,616 | 94,929,696 | 185 (rigid) / 191 (similarity) | 15,821,801 / 15,821,807 | 6.000× (both) |
| `analytical.sdfc` | 391,188 | 2,347,128 | 185 / 191 | 391,373 / 391,379 | 5.997× / 5.997× |

Sidecar-only bytes are ~2.0e-6 of the modeled 6-frame baseline for rabbit and ~1.6e-4 for
analytical (i.e. the sidecar itself is negligible; the reduction comes from reusing one core
instead of six independent frames). Runtime ABI bytes: 720 B vs 656 B baseline (+64 B in the
existing host-visible params buffer; no new GPU asset buffer).

### Validation (measured)

Field validation compares the GPU `query` result with motion at world point `p` against the
GPU `query` result of the same static asset at the explicit CPU inverse-transformed point
`q = c + (1/s) R(-theta)(p - c - b)`, multiplied by world scale `s` (64 deterministic random
points inside 78% of the root half-extent). Values come from the CLI's 6-decimal output, so
`1e-6` is at print quantisation.

| Asset | Motion | Max abs error | Mean abs error (max over t) | Sign mismatches |
|---|---|---:|---:|---:|
| rabbit hybrid | rigid | 1.0e-6 | 6.3e-8 | 0 |
| rabbit hybrid | similarity | 9.6e-7 | 3.8e-7 | 0 |
| analytical primitives | rigid | 1.0e-6 | 7.8e-8 | 0 |
| analytical primitives | similarity | 1.1e-6 | 3.5e-7 | 0 |

Normal validation compares finite-difference GPU motion-field normals at `p` against the
forward-rotated (`R(theta)`) static local finite-difference gradient at `q` (20 probes,
h=0.01, 2 timestamps; scale cancels in normalized normals):

| Asset | Motion | t=0.50 mean / max deg | t=0.75 mean / max deg |
|---|---|---:|---:|
| rabbit hybrid | rigid | 1.42° / 11.81° | 0.69° / 3.88° |
| rabbit hybrid | similarity | 1.38° / 10.38° | 0.48° / 3.23° |
| analytical primitives | rigid | 0.57° / 5.37° | 0.21° / 1.43° |
| analytical primitives | similarity | 0.47° / 2.37° | 0.30° / 2.25° |

Static/identity checks: motion at `t=0` and `t=1.0` (oscillator zero) is pixel-identical to the
static render (`max_abs_pixel_diff=0`, changed fraction 0 for analytical 320×240); static
render after the change is also pixel-identical to the pre-change baseline captured before
editing. Sidecar-driven render and equivalent CLI-flag render at `t=0.5` are pixel-identical.
Random-access checks: rendering timestamps in order `[0.25, 0.50, 0.75, 1.50]` vs shuffled
`[1.50, 0.75, 0.25, 0.50]` gives identical PNG SHA-256 hashes for each timestamp; querying in
reverse order gives max abs difference 0.0. Alternate grid codec (`none.sdfc`) also responds to
motion (19% changed pixels at `t=0.5`, 160×120).

## Figures

- `docs/report/figures/prototypes/temporal_storyboard_rabbit.png` — 5-frame rabbit hybrid
  storyboard at t = 0, 0.25, 0.5, 0.75, 1.0 s (rigid).
- `docs/report/figures/prototypes/temporal_storyboard_analytical.png` — same for the
  analytical primitive asset.
- `docs/report/figures/prototypes/temporal_rigid_vs_similarity.png` — static vs rigid vs
  similarity (`scale_amp=0.08`) at t=0.5 on rabbit.
- `docs/report/figures/prototypes/temporal_gpu_timing.png` — measured GPU raymarch ms vs
  timestamp with static baseline.
- `docs/report/figures/prototypes/temporal_field_normal_error.png` — measured field and
  normal validation errors.

## Limitations

- One global rigid/similarity transform around the asset root center; no per-instance or
  articulated hierarchy, skinning, non-rigid deformation, temporal residual, or topology
  events.
- Trajectory is a single closed-form sinusoidal oscillator for translation/rotation/uniform
  scale; offline motion fitting, splines/Fourier bases, and motion-aware LOD/temporal error
  bounds are not implemented.
- Rigid/similarity motion preserves the static field's distance/approximation error exactly
  up to world scale; normal validation max errors on the hybrid asset include finite-difference
  stencil and piecewise residual-cell effects. No independent re-meshed frame sequence was
  compared frame-by-frame.
- Storage baseline `K * core` for K=6 independent static frames is modeled from actual file
  sizes; independent frame assets were not generated/measured.
- `analytical.sdfc` has no residuals, so the generic `selftest` residual-term check is not
  applicable to it; `rabbit.sdfc` selftest passes (0 failures).
