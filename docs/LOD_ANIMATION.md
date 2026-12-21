# Continuous LOD interpolation and MP4 animations

The runtime exposes a continuous LOD timeline in seconds. For an asset with `N` exported LODs the
time domain is `t in [0, N-1]` and every adjacent pair of LOD fields is linearly interpolated for one
second:

```
t in [0, 1)   : D(p,t) = (1 - t)     * D_0(p) + t       * D_1(p)
t in [1, 2)   : D(p,t) = (2 - t)     * D_1(p) + (t - 1) * D_2(p)
...
t in [N-2,N-1]: D(p,t) = (N-1 - t)   * D_{N-2}(p) + (t-(N-2)) * D_{N-1}(p)
t >= N-1      : D(p,t) = D_{N-1}(p)       (clamped)
t < 0         : D(p,t) = D_0(p)           (clamped)
```

The blend is applied to the **SDF field itself**, not by cross-fading two rendered images. In
`lod_select.comp` mode `3`, the host supplies the adjacent LOD indices (packed into the reserved
`lodInfo.w` lane) and the fraction `alpha` (in the unused `refInfo.y` lane, keeping `RuntimeParams`
at 656 bytes). The pass writes `prevLod = floor(t)`, `selectedLod = floor(t)+1` and
`transition = alpha`; the existing evaluation paths then evaluate the exact convex combination:

- hybrid/expression residuals and additive FLDD hierarchies (recursive, self-optimizing) activate
  residual/model nodes at depths in `(cutoff_A, cutoff_B]` with weight `alpha`;
- absolute-model hierarchies (symbol dictionary, adaptive multi-codec, neural FLDD type 14 — including
  the neural-evolutionary, neural-LOD-mimic, normal-aware and Lipschitz variants) use their fractional
  parent/fine activation blend `(1 - alpha) parent + alpha fine subtree`;
- progressive grid codecs (wavelet, predictive, block transform, lifting wavelet, tensor train, and
  adaptive cache nodes) evaluate both LOD field values and linearly mix them in the shader
  (`raymarch.comp` and `field_query.comp`).

Ray marching, tetrahedral normals, fallback classification, shadows and reflections therefore all see
the interpolated SDF. Ray steps are conservatively scaled while interpolating. Single-LOD codecs hold
LOD 0. GPU field queries verify that `D(p, k+alpha)` equals `(1-alpha) D_k(p) + alpha D_{k+1}(p)` to
float32 precision (`< 1e-6` in the current measurements across all 20 codecs).

## App / editor

The GLFW/Vulkan/ImGui editor's **Global LOD & Runtime** panel contains a **Continuous LOD interpolation
(time)** group:

- **Linear LOD field interpolation** checkbox;
- **Play L0 -> Ln / Pause**, **Reset L0**, **Finest Ln** buttons;
- **LOD time (s)** slider from `0` to `N-1` with live `t = … s -> LOD A -> LOD B (alpha …)` readout;
- a viewport overlay and runtime statistics line with the current time, LOD pair and alpha;
- playback advances in real time, loops at the finest LOD, and works for the active single/split/wipe
  A/B comparison runtimes (each clamps to its own available LOD count).

While enabled, the interpolation timeline overrides auto/manual LOD selection (the underlying LOD
selection/pick state remains on the lower endpoint).

## CLI

```bash
# Single interpolated frame (time in seconds; 1 s per adjacent LOD transition)
./build/sdfc render --asset assets/algorithms/hybrid.sdfc --out hybrid_t1p5.png \
    --lod-time 1.5 --width 640 --height 480 --material neutral --sky photosphere --eval-effort 1

# Field query at an interpolated time
./build/sdfc query assets/algorithms/neural_lod_mimic_lipschitz.sdfc \
    --points "0,0,0;0.12,0.2,0.05" --lod-time 2.5

# Export one algorithm animation to MP4 (H.264 yuv420p + faststart, via ffmpeg)
./build/sdfc animate --asset assets/algorithms/neural_lod_mimic_lipschitz.sdfc \
    --out neural_lod_mimic_lipschitz_lod.mp4 \
    --width 480 --height 360 --fps 24 --lod-seconds 1.0 --crf 23 \
    --material neutral --sky photosphere --eval-effort 1

# Export all 20 codec animations, metrics JSON and storyboard (resumable; --force re-renders)
python3 scripts/render_lod_animations.py
```

`sdfc animate` renders `round(((N-1) * --lod-seconds + --hold) * fps)` frames (or `1 s` at LOD 0 for
single-LOD assets), using the same Vulkan compute pipeline as `sdfc render`, and writes raw RGBA frames
to ffmpeg's stdin. Useful flags: `--width`, `--height` (must be even for yuv420p), `--fps` (default 24),
`--lod-seconds` (default 1.0), `--hold` (extra final hold seconds, default 0), `--crf` (default 23),
`--material`, `--sky`, `--eval-effort`, `--debug`.

## Exported media

All twenty videos live in [`docs/web/media/animations/`](web/media/animations/) and are synced into
`web/public/media/animations/` by `web/scripts/sync-assets.mjs`. The web unified viewer exposes them
in the **LOD animation** tab with native MP4 controls, a synchronized time/LOD overlay, timeline
ticks, and per-algorithm poster frames (`media/lod/<name>_lod0.webp`). Per-video metadata (LOD count,
duration, fps, frames, resolution, bytes, render wall time) is recorded in
[`assets/algorithms/lod_animation_metrics.json`](../assets/algorithms/lod_animation_metrics.json), and
the storyboard figure is committed at `docs/report/figures/lod_animation_storyboard.png` (WebP:
`docs/web/media/figures/lod_animation_storyboard.webp`).

Metrics in `scripts/render_lod_animations.py`: 480×360, 24 fps, H.264 CRF 23, opaque neutral material,
photosphere sky, primary rays, debug mode 1, 1.0 s per adjacent LOD transition (0 extra hold); single-LOD
codecs export a static 1 s LOD 0 clip. Video rendering uses the exact field-interpolation timeline, not
frame blending.

## Automation

- `sdfc selftest` checks `D(p, 0.5) = 0.5 (D_0 + D_1)` and `D(p, 1.25) = 0.75 D_1 + 0.25 D_2`, plus
  clamping at `t < 0` and `t -> infinity`.
- `tests/run_tests.py` verifies exact cross-codec query blends across evaluator families, endpoint
  clamping, a rendered midpoint differing from both endpoints, and valid MP4 export with expected
  frame count/duration for both multi-LOD and single-LOD assets.
