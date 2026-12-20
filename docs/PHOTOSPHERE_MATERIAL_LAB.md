# Photosphere & Material Lab

The viewer now includes a render-only **Photosphere & Material Lab**: a procedural interstellar
environment with a detailed luminous photosphere, a library of 13 physically based procedural
materials, bounded multi-step glass/water/ice refraction with multi-bounce self-reflection, and a
live two-layer material mixer. The loaded
compressed SDF asset is unchanged: every material, lighting and environment edit is render-time GPU
state, updates immediately, and never recompresses or reloads the asset.

Design and final implementation report: `docs/report/photosphere_material_lab_design.tex` / `.pdf`.

## Implementation map

| Layer | Files |
|---|---|
| Material presets and CPU params | `src/render/Materials.hpp` |
| Render-only config + exact 528-byte GPU layout | `src/render/RenderSettings.hpp` |
| Shared GPU settings binding (binding 14) | `shaders/common/render_settings.glsl` |
| Deterministic hash-based noise + analytic derivative fBm | `shaders/common/proc_noise.glsl` |
| Procedural deep space, stars, nebula, dust, photosphere, corona, prominences | `shaders/common/sky.glsl` |
| GGX/Smith/Schlick PBR, material-specific procedural detail, normal perturbation | `shaders/common/materials.glsl` |
| Mixer, multi-bounce reflection, multi-step refraction, TIR, Beer–Lambert, tone mapping, lab stats | `shaders/common/material_lab.glsl` |
| Primary shading integration and counters | `shaders/raymarch.comp` |
| Persistent buffer, binding 14 lifecycle, frame stats | `src/runtime/Runtime.hpp`, `src/runtime/Runtime.cpp` |
| CLI flags and headless reporting | `src/app/main.cpp` |
| ImGui Environment / Material / Mixer / Lighting / Quality panels | `src/app/Interactive.cpp`, `src/app/Interactive.hpp` |

`RuntimeParams` remains unchanged at 656 bytes and the `.sdfc` format is unchanged. The lab adds one
persistent host-visible storage buffer (`RenderSettingsGpu`, 528 bytes, binding 14) created in
`GpuRuntime::init` and destroyed in `destroy`; the binding is refreshed in `loadAsset`,
`ensureRenderTargets` and `updateLodDescriptors`. The GPU struct is byte-for-byte mirrored in C++
and GLSL with `static_assert` checks (two 96-byte `Material` blocks at offsets 336 and 432). The
previously reserved `info2.w` lane carries refraction steps (0–8) and `starParams.w` carries traced
reflection steps (0–32), so the buffer size and layout remain exactly 528 bytes. Both A/B
comparison runtimes receive the same packed render settings every frame.

## Environment and photosphere

* **Deep space:** dark blue/purple/magenta gradients, coherent domain-warped fBm nebula with
  editable colours/scale/contrast, coherent dark dust lanes, and three deterministic cell-hashed
  star layers (different density, depth, brightness and size distributions).
* **Photosphere:** angular-disc detection from the camera ray direction, limb darkening, multi-octave
  procedural granulation/convection with analytic-like 3D noise, warm yellow/orange/white thermal
  variation, surface detail contrast and a smooth limb fade. Positioned at an independent unit
  direction behind the model; never affects SDF marching or intersection.
* **Corona/prominences:** multi-scale inner/outer bounded glow, angular and radial irregularity,
  plus limb prominences/flares. No single-Gaussian approximation.
* **Reusable sampling:** `evaluateSky(rayDirection, SkySettings)` drives primary misses,
  reflection-ray misses, transmission-ray misses and environment specular lookups; a subtle
  distance-atmosphere blend uses the ray's environment sample.
* **Background modes:** Photosphere, Deep Space, Simple Gradient, Solid Background; an environment
  enable toggle falls back to the safe legacy gradient. Deterministic; no time or frame dependence.

## Material presets

All 13 presets are procedurally shaded without textures, UVs or mesh tangents. Parameters remain
editable after preset selection and can be reset to the preset. The Material Library panel can edit
either the primary or secondary layer with the same parameter set.

| Preset | Albedo / identity | Roughness | Metallic | IOR | Transmission | Characteristic procedural detail |
|---|---|---:|---:|---:|---:|---|
| Neutral | warm light grey `0.72,0.69,0.64` | 0.55 | 0 | 1.50 | 0 | reference surface, optional subtle micro-detail |
| Glass | pale cyan-white `0.92,0.97,0.98` | 0.035 | 0 | 1.50 | 0.94 | micro-imperfections, sparse scratches, clearcoat |
| Water | cool blue `0.66,0.84,0.92` | 0.04 | 0 | 1.333 | 0.92 | multi-scale analytic wave/ripple field, absorption |
| Stone | brown-grey `0.46,0.43,0.39` | 0.82 | 0 | 1.48 | 0 | layered mineral noise, pores, fracture veins |
| Earth / Soil | brown `0.30,0.20,0.12` | 0.88 | 0 | 1.45 | 0 | clumpy layers, grains, small cavities |
| Sand | warm tan `0.74,0.58,0.34` | 0.72 | 0 | 1.50 | 0 | fine grains + directional ripples |
| Mud | dark brown `0.18,0.14,0.10` | 0.55 | 0 | 1.42 | 0 | wet/dry roughness, irregular cracks |
| Metal | cool silver `0.72,0.72,0.76` | 0.22 | 1 | dielectric | 0 | brushed directionality, scratches, anisotropy 0.65 |
| Wood | brown `0.46,0.29,0.16` | 0.55 | 0 | 1.50 | 0 | growth-ring bands, fibre relief |
| Ceramic | off-white `0.82,0.80,0.76` | 0.12 | 0 | 1.58 | 0 | glaze variation, sparse speckle, clearcoat |
| Ice | blue-white `0.72,0.86,0.95` | 0.10 | 0 | 1.31 | 0.72 | crystalline frost facets, cloudy tint, absorption |
| Snow | bright white `0.86,0.88,0.92` | 0.84 | 0 | 1.31 | 0 | granular clumps, sparkle, wrap/subsurface scattering |
| Grass / Vegetation | green `0.16,0.36,0.12` | 0.82 | 0 | 1.42 | 0 | organic clumps, blade-like streaks, colour variation |

Per material parameters: linear base colour, roughness, metallic, specular reflectance, IOR,
transmission, absorption/tint colour, absorption strength, normal-detail strength, detail scale,
detail intensity, emission + emission colour, clearcoat + clearcoat roughness, anisotropy and a
subsurface scattering approximation. Material patterns use world/object-space coordinates and
analytic noise gradients; perturbation is applied only to the shading normal (clamped and projected
onto the tangent plane). The geometric tetrahedral normal remains the sole normal used for SDF
marching, ray offsets, classification, collision/physics and transmission entry/exit handling.

## Shading, reflection and transmission

* GGX NDF, Smith masking-shadowing, Schlick Fresnel, energy-conserving diffuse/specular composition,
  metallic workflow, dielectric F0 from IOR/reflectance, optional clearcoat and anisotropic GGX,
  emission, snow/ice wrap-diffuse approximation. Linear lighting throughout; exposure and tone
  mapping (ACES, Reinhard, filmic) plus gamma applied once at final output.
* Configurable key-light direction/colour/intensity, shadows and ambient environment contribution;
  the same normalized light direction is used by shading and shadow rays.
* **Reflection:** controlled sky approximation for rough/opaque materials; quality >= 1 enables
  environment specular Fresnel response; quality 2 with reflection steps (`--reflection-steps
  0..32`, default 8) traces an iterative bounded reflection path for smooth/metallic/transmissive
  materials (all materials at sampling effort 3). Each bounce uses the reflection evaluation
  configuration and `--max-secondary-steps` cap, evaluates the actual material surface at the hit,
  adds local PBR shading, approximates thin transmission for transmissive hits, and continues the
  reflected ray with Fresnel × specular-occlusion throughput until the step budget, throughput cutoff
  or a sky miss. This lets concave and multiple surfaces reflect themselves over many bounces.
  Reflection steps 0 keeps the environment approximation without traced rays; reflection misses
  sample the actual procedural sky. The implementation is an explicit bounded loop (no recursion).
* **Transmission / refraction:** glass/water/ice use Fresnel-diëlectric reflection/transmission
  with Snell refraction from the geometric normal. `--refraction-steps 0..8` (editor slider,
  default 4) controls the refraction path budget: 0 disables refraction, 1 is the single-step
  thin-surface preview, 2 enters and exits one medium, and 2–8 allow bounded multi-step internal
  TIR segments and re-entry through additional transmissive surfaces. Quality 1 requests the
  single-step preview regardless of the step count; quality 2 uses the configured count. Interior
  traversal starts inside the closed field, marches with the refraction evaluation config to the
  exit crossing (bisection-refined), orients the exit normal, handles TIR, applies per-segment
  Beer–Lambert absorption using `-ln(absorptionColor) * strength * distance`, and after exiting
  traces the outside ray to the next surface (shading opaque hits or re-entering glass while steps
  remain). Failed exits/step exhaustion fall back gracefully to the thin approximation and increment
  `transFallbacks`; all rays are bounded and finite-checked. Total field steps per transmitted path
  are capped by `maxSecondarySteps`.
* **Quality mapping:** environment specular, shadows and traced reflection require sampling effort
  >= 1.5; traced reflection is enabled for smooth/metallic/transmissive materials at effort 2 and
  for all materials at effort 3. Refraction follows the configured refraction quality/steps
  independently of the reflection/shadow effort gate (quality 0 disables it, quality 1 uses the
  one-step preview, quality 2 uses the multi-step count). `--max-secondary-steps` caps reflection,
  shadow, interior refraction and outside/below-surface traversal steps. Default editor/CLI effort
  is 2. Reflection quality 1 always uses the sky approximation; transmission quality 1 always uses
  the one-step preview.

## Material mixer

Two independently configurable material layers (primary/secondary) with blend weight, transition
width, mask scale/contrast/threshold, world-height threshold, slope threshold and noise seed.
Modes: **Uniform**, **Height**, **Slope**, **Curvature** (bounded 6-tap SDF Laplacian proxy) and
**Procedural noise** (deterministic 3D fBm). Transitions use `smoothstep` with a controllable width.
The mixer blends raw optical parameters and both layers' detailed albedo/roughness/bump results, so
e.g. stone+sand shows both characteristic surfaces. The blend mask is evaluated only for primary
surface hits (secondary hit shading uses a fast raw-material approximation).

## Interactive editor controls

New collapsible panels in the existing left sidebar:

* **Environment / Photosphere:** environment enable, background mode, deep base/gradient colours,
  nebula intensity/scale/contrast/colours, dust density, star density/brightness/size variation,
  solid colour, photosphere enable/direction/angular radius/intensity/tint, limb darkening,
  granulation scale/intensity, surface detail contrast, corona intensity/size/colour, prominence
  intensity/detail scale, exposure/tone mapping/background exposure/background intensity/overall
  environment brightness, and reset-to-default.
* **Material Library:** edit-layer selector (primary/secondary), preset dropdown, description, all
  physical/procedural/transmission parameters, emission/clearcoat/anisotropy/subsurface, reset to
  preset.
* **Material Mixer:** enable mixer, primary/secondary presets, blend weight, blend mode, transition
  width, mask scale/contrast/threshold, height threshold, slope threshold, noise seed, reset mixer.
* **Lighting:** key-light direction/colour/intensity, shadow contribution, shadow enable, ambient
  colour/environment contribution, reset lighting.
* **Rendering Quality:** material toggle, detail/reflection/transmission quality 0–2, refraction
  steps 0–8, reflection steps 0–32, maximum secondary-ray steps, procedural
  detail/reflection/transmission toggles, live secondary-ray, TIR-bounce and material counters.

Every control changes render-time state, marks the viewport dirty and re-renders immediately.
A/B split/wipe comparison shares the same `rcfg.render` across both `GpuRuntime` instances. Debug
modes 2–35 retain their diagnostic colours and avoid material/sky shading (mode 11 keeps its
checkerboard); only mode 1 uses the material lab.

## CLI examples

```bash
# Procedural photosphere + glass
./build/sdfc render --asset rabbit.sdfc --out rabbit_glass.png \
  --material glass --sky photosphere --width 1280 --height 720

# Water with full transmission quality
./build/sdfc render --asset rabbit.sdfc --out rabbit_water.png \
  --material water --sky photosphere --eval-effort 3

# Stone + sand mixer with noise mask (40% secondary)
./build/sdfc render --asset rabbit.sdfc --out rabbit_mixed.png \
  --material stone --material-secondary sand --material-blend 0.4 \
  --material-blend-mode noise --sky photosphere

# Multi-bounce glass (8 refraction interfaces, 16 reflection bounces)
./build/sdfc render --asset rabbit.sdfc --out glass_bounces.png \
  --material glass --refraction-steps 8 --reflection-steps 16 --sky photosphere

# Preview quality (thin transmission, environment-only reflection)
./build/sdfc render --asset rabbit.sdfc --out preview.png \
  --material glass --reflection-quality 1 --transmission-quality 1 --max-secondary-steps 16

# Launch editor with initial lab state
./build/sdfc view --asset rabbit.sdfc --material water --sky photosphere --frames 4
```

Additional flags: `--tone-map aces|reinhard|filmic`, `--exposure`, `--photosphere-intensity`,
`--corona-intensity`, `--nebula-intensity`, `--star-radius`, `--star-direction x,y,z`,
`--photosphere-tint r,g,b`, `--limb-darkening`, `--granulation-scale`, `--granulation-intensity`,
`--surface-contrast`, `--corona-color r,g,b`, `--prominence-intensity`, `--nebula-color r,g,b`,
`--nebula-color2 r,g,b`, `--dust-density`, `--star-density`, `--star-brightness`,
`--background-exposure`, `--background-intensity`, `--environment-brightness`, `--light-dir x,y,z`,
`--light-color r,g,b`, `--light-intensity`, `--shadow-strength`, `--ambient-color r,g,b`,
`--ambient-contribution`, `--material-transition`, `--material-mask-scale`,
`--material-mask-contrast`, `--material-mask-threshold`, `--material-height-threshold`,
`--material-slope-threshold`, `--material-noise-seed`, material parameter overrides
(`--material-albedo r,g,b`, `--material-roughness`, `--material-metallic`, `--material-specular`,
`--material-ior`, `--material-transmission`, `--material-absorption-color r,g,b`,
`--material-absorption-strength`, `--material-detail-strength`, `--material-detail-scale`,
`--material-detail-intensity`, `--material-emission`, `--material-emission-color r,g,b`,
`--material-clearcoat`, `--material-clearcoat-roughness`, `--material-anisotropy`,
`--material-subsurface`), refraction/reflection step controls (`--refraction-steps 0..8` /
alias `--transmission-steps`, `--reflection-steps 0..32` / alias `--reflection-bounces`), and
toggles `--no-environment`, `--no-photosphere`, `--no-materials`, `--no-material-detail`,
`--no-transmission`, `--no-reflection`, `--no-shadows`, `--no-material-mixer`. Unknown material,
sky or blend-mode names fail with a descriptive error.

## Validation

The full suite currently reports **217 passed, 0 failed** checks (24 rendering/material checks were added while
preserving all 154 prior checks and the v1.5 compressor/adaptive checks; later runs extended coverage to all nineteen codecs including normal-aware Neural LOD Mimic and glass 8+8 rendering). New coverage includes:
miss-ray sky modes, environment toggle, determinism, photosphere/corona/nebula/radius/exposure
controls; all 13 material presets rendering distinct finite images; queries and asset bytes unchanged
by render settings; custom parameter and emission edits; glass reflection/transmission toggles,
water IOR/absorption, bounded refraction step cap and fallbacks, high-IOR TIR-safe path with TIR
bounce accounting, open-field fallback, refraction steps 0/1/2..8 semantics and output progression,
multi-bounce reflection steps for glass and metal including 0=environment-only and alias handling,
finite output checks; uniform/height/slope/curvature/noise mixer behavior, determinism, seed and
transition width; preserved debug mode output; unchanged geometric LOD selection; material/secondary
stats counters; interactive editor initial lab settings and synchronized A/B comparison. The report
figures were rendered with the final implementation into `docs/report/figures/material_lab/`.

## Measured performance

Environment: AMD Radeon Graphics (RADV REMBRANDT), 640×480, manual finest LOD 4, `hybrid.sdfc`,
camera yaw 35°/pitch 18°/distance 2.2, `--settle 5`, GPU hardware timestamps, best of three runs
per configuration (shared machine; run-to-run variation remains possible). "Ray-march" is the
raymarch compute pass (contains surface material/secondary work); total includes LOD select,
activation and raymarch. Average primary steps are 3.80 across every row; average reflection/
transmission steps are total traced steps divided by traced rays (all hit pixels tracing them).

| Configuration | Total GPU (ms) | Ray-march (ms) | Avg primary steps | Avg refl steps/ray | Avg trans steps/ray | Refl rays | Trans rays | Trans fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Neutral + simple gradient (detail/reflection/transmission off), effort 1 | 8.09 | 7.88 | 3.80 | 0.00 | 0.00 | 0 | 0 | 0 |
| Neutral + simple gradient, effort 2 | 11.14 | 10.92 | 3.80 | 0.00 | 0.00 | 0 | 0 | 0 |
| Neutral + photosphere, effort 1 | 9.98 | 9.77 | 3.80 | 0.00 | 0.00 | 0 | 0 | 0 |
| **Neutral + photosphere, effort 2 (default)** | **13.41** | **13.19** | 3.80 | 0.00 | 0.00 | 0 | 0 | 0 |
| Neutral + photosphere, effort 3 | 21.03 | 20.82 | 3.80 | 8.11 | 0.00 | 64,705 | 0 | 0 |
| Stone + photosphere, effort 2 | 13.47 | 13.26 | 3.80 | 0.00 | 0.00 | 0 | 0 | 0 |
| Metal + photosphere, effort 2 | 23.02 | 22.80 | 3.80 | 5.53 | 0.00 | 102,788 | 0 | 0 |
| Mixer 60% stone / 40% sand (noise) + photosphere, effort 2 | 13.57 | 13.36 | 3.80 | 0.00 | 0.00 | 0 | 0 | 0 |
| Glass + photosphere, effort 2 (default: refraction 4, reflection 8) | 58.42 | 58.21 | 3.80 | 7.78 | 35.98 | 68,095 | 44,542 | 16,436 |
| Water + photosphere, effort 2 | 55.96 | 55.74 | 3.80 | 8.79 | 35.66 | 61,001 | 44,542 | 14,439 |
| Glass, reflection disabled, effort 2 | 48.54 | 48.32 | 3.80 | 0.00 | 35.98 | 0 | 44,542 | 16,436 |
| Glass, transmission disabled, effort 2 | 21.39 | 21.18 | 3.80 | 7.78 | 0.00 | 68,095 | 0 | 0 |
| Glass, reflection Q1 + transmission Q1, effort 2 | 13.86 | 13.65 | 3.80 | 0.00 | 1.00 | 0 | 44,542 | 0 |
| Glass, max secondary steps 8, effort 2 | 23.17 | 22.95 | 3.80 | 5.05 | 7.99 | 63,520 | 44,542 | 39,801 |
| Glass, refraction steps 0, effort 2 | 21.41 | 21.19 | 3.80 | 7.78 | 0.00 | 68,095 | 0 | 0 |
| Glass, refraction steps 1, effort 2 | 22.88 | 22.67 | 3.80 | 7.78 | 1.00 | 68,095 | 44,542 | 0 |
| Glass, refraction steps 8, effort 2 | 69.13 | 68.92 | 3.80 | 7.78 | 40.98 | 68,095 | 44,542 | 17,001 |
| Glass, reflection steps 1, effort 2 | 53.70 | 53.48 | 3.80 | 10.36 | 35.98 | 44,542 | 44,542 | 16,436 |
| Glass, reflection steps 32, effort 2 | 61.81 | 61.59 | 3.80 | 7.48 | 35.98 | 71,520 | 44,542 | 16,436 |
| Metal, reflection steps 1, effort 2 | 17.66 | 17.45 | 3.80 | 10.36 | 0.00 | 44,542 | 0 | 0 |

Derived costs (fresh multi-step measurement): opaque neutral avoids all secondary rays and costs
13.41 ms; default glass/water cost 58.42/55.96 ms (4.2–4.4× neutral), with transmission accounting
for 37.03 ms (58.42 vs. 21.39 ms with transmission disabled) and traced multi-bounce reflection for
9.88 ms (58.42 vs. 48.54 ms with reflection disabled). Glass preview quality 1 costs 13.86 ms;
refraction steps 0/1/8 cost 21.41/22.88/69.13 ms, and reflection steps 1/32 cost 53.70/61.81 ms.
Glass at default steps traces 16,436 fallbacks and 20,160 TIR bounces; max secondary steps 8 bounds
every path to 8 field steps and raises fallbacks to 39,801. In this run stone procedural detail and
two-layer mixing add little over neutral (13.47 and 13.57 ms), while the procedural photosphere
adds ~1.89 ms over the simple gradient at effort 1 and ~2.27 ms at effort 2; multi-bounce effort-3
reflection raises neutral from 13.41 to 21.03 ms. Shared-machine loads can shift these values.

Side-by-side baseline against the pre-implementation parent commit (`9f741d7`, rebuilt and measured
under the same conditions):

| Renderer | Effort | Total GPU (ms) | Ray-march (ms) | Avg primary steps |
|---|---:|---:|---:|---:|
| Parent commit (legacy flat shading/background) | 1 | 8.44 | 8.21 | 3.80 |
| Parent commit (legacy shadow + reflection path) | 3 | 17.55 | 17.32 | 3.80 |
| New lab, neutral + simple gradient | 1 | 8.09 | 7.88 | 3.80 |
| New lab, neutral + photosphere | 1 | 9.98 | 9.77 | 3.80 |
| New lab, neutral + photosphere (default) | 2 | 13.41 | 13.19 | 3.80 |
| New lab, neutral + photosphere | 3 | 21.03 | 20.82 | 3.80 |

The neutral simple-background path matches the parent commit within run-to-run noise (8.09 vs.
8.44 ms), while the default lab adds ~5.0 ms over the primary-only parent baseline; at effort 3 the
multi-bounce lab adds ~3.5 ms over the parent commit's effort-3 path (parent baseline rows come from
the earlier measurement series). No speed-up is claimed beyond these measured configurations.

GPU memory: `gpuAssetKB=7108.7`, `gpuTotalKB=9508.8` at 640×480 for the hybrid asset. Render-lab
persistent overhead is one 528-byte `RenderSettingsGpu` buffer plus 32 bytes added to the stats
buffer (64 vs 32 bytes) = **560 bytes**, plus one extra descriptor binding (14); no new descriptor
sets, images or per-frame allocations.

## Glass 8+8 material experiment and Basic/Glass toggle

`scripts/measure_glass_experiment.py` renders all 19 algorithm variants at their finest LOD with
`--material glass --reflection-steps 8 --refraction-steps 8 --eval-effort 2`, photosphere sky,
640×480, and records the measured GPU-timestamp ray times plus reflection/transmission ray and
step counters in `assets/algorithms/comparison.json` (`glassExperiment` and per-algorithm `glass`).
Representative glass times: Deflate16 10.73 ms, Tensor train 12.37 ms, Tensor train/transform
codecs 12–43 ms, Hybrid 84.76 ms, Adaptive 188.31 ms, Symbol 357.13 ms, Neural evolutionary
1926.21 ms, Neural LOD mimic 2452.30 ms and Neural LOD mimic + normal 2412.52 ms. The Vue showcase aggregates all interactive views into one unified viewer panel: Render,
Difference map, LOD map and Material Lab modes, a Basic material / Glass · 8+8 bounces switch,
per-LOD controls and the 13 material presets plus photosphere/refraction/mixer demos as
interactive chips — no separate image grids or lists. The full table and montage are in
`docs/ALGORITHM_BENCHMARK.md` section 3b and the consolidated technical report.

## Limitations

* Secondary reflection/transmission surface hits evaluate the mixed raw material surface at detail
  quality 0 (no secondary procedural noise, no secondary shadow rays); primary hits use the full
  mixer and procedural detail. Thin transmission from reflection-path hits samples the refracted
  environment rather than launching another full interior march.
* Transmission quality 2 assumes a reasonably closed signed field; open/inexact fields and failed
  exits use the bounded thin-surface fallback and count `transFallbacks`. Multi-interface refraction
  is iterative (not recursive) and bounded by `--refraction-steps` (0–8), `--max-secondary-steps`
  and the fixed shader loop limits; reflection is likewise iterative and bounded by
  `--reflection-steps` (0–32).
* Emission/clearcoat/anisotropy/subsurface are practical real-time approximations, not spectral or
  path-traced transport; ambient/environment light is not full global illumination.
* Curvature blend mode adds six bounded SDF field evaluations only when selected; procedural detail
  quality 0–2 controls octave count.
* Shared-machine GPU timings vary under external load; performance tables report measured values
  for the stated configuration and are not absolute guarantees.
