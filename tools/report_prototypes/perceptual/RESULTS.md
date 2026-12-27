# PRDL Prototype — Perceptual Rate-Distortion Layer over Existing SDF Codecs

Status: **measured complete** (real renders, real PNG metrics, real runtime; no hand-edited numbers).
Report: `docs/report/perceptual_sdf_compression.tex`
Results JSON: `assets/prototypes/perceptual_results.json` (top-level keys: `report`, `algorithm`, `status`, `metrics`, `notes`, `figures`, `limitations`)
Code: `tools/report_prototypes/perceptual/run_perceptual_prototype.py`

## Method

This prototype implements an offline **Perceptual Rate-Distortion Layer (PRDL)** over existing
`assets/algorithms/*.sdfc` assets without changing any codec, shader, format, runtime or web file.

1. **Multi-view / multi-material rendering through the existing CLI (`sdfc render`)**
   - Reference: `none.sdfc` (128³ FP32 trilinear grid).
   - 11 candidate codecs ranked/selected: `uniform16`, `narrowband`, `wavelet`,
     `lifting_wavelet`, `block_transform`, `tensor_train`, `symbol`, `adaptive`,
     `neural_evolutionary`, `neural_lod_mimic_lipschitz_interp`, `analytical`.
   - 6 camera views at 320×240, finest manual LOD (`--lod manual --manual-lod Lmax`):
     ```
     front    yaw  35° pitch 18° d=2.20 fov 45°
     side     yaw 100° pitch  8° d=2.20 fov 45°
     back     yaw 170° pitch 20° d=2.20 fov 45°
     opposite yaw 250° pitch 12° d=2.20 fov 45°
     high     yaw  60° pitch 55° d=2.00 fov 45°
     close    yaw  35° pitch 10° d=1.55 fov 45°
     ```
   - Conditions:
     - `neutral`: neutral opaque material, photosphere sky, `--eval-effort 1` (all 6 views)
     - `stone`: rough diffuse stone, photosphere, `--eval-effort 2` (shadows; all 6 views)
     - `metal`: smooth metal, photosphere, `--eval-effort 2` (traced reflections + shadows; all 6 views)
     - `glass` (held-out secondary-ray condition): glass, photosphere, `--eval-effort 2`
       (default 8 reflection / 4 refraction steps; 2 views: `front`, `side`)
   - Plus one solid-background neutral render per asset/view (`--sky solid --eval-effort 1`) to
     extract foreground/silhouette masks. Total: **312 renders** (12 assets × 26 renders each).

2. **Display-referred image metrics** computed on 8-bit tone-mapped sRGB PNGs (values 0..1):
   - Full-frame and reference-mask RGB MSE / PSNR (peak 1.0)
   - Single-scale SSIM on Rec.709 luminance, 11×11 Gaussian window σ=1.5, C1=0.01², C2=0.03²
   - Masked luminance L1 and **structural-importance-weighted L1**
   - Sobel gradient magnitude relative error; importance-weighted gradient error
   - Silhouette IoU and XOR fraction from solid-background visibility masks
   - **PQS** (heuristic bounded perceptual quality score, higher better):
     `0.30·SSIM + 0.20·clip(PSNR_mask/50) + 0.20·IoU + 0.15·exp(-grad_err) + 0.15·exp(-wL1/0.05)`
   - Tail/worst-case: 10th-percentile PQS and PSNR across all view/condition pairs.

3. **Visibility / structural importance maps** computed per view/condition from the reference
   render: `0.40` Sobel edge energy + `0.30` 4-px silhouette band + `0.20` local luminance
   contrast (σ=4 blur) + `0.10` uniform anti-erasure floor, normalized to mean 1 over the object.
   Also a 6-view screen-space visibility envelope (mean reference mask across views).
   Reference front-view stats: object fraction `0.145`, silhouette-band fraction of object
   `0.294`, mean gradient `0.147`, mean local contrast `0.0289`.

4. **Perceptual weighted RD allocation / ranking**
   - Normalize geometric distortion `surfaceRms` (from `comparison.json`) and perceptual
     distortion `1 - mean_PQS` to `[0,1]`; normalize rate to `coreBytes / max(coreBytes)`.
   - Sweep λ and choose `argmin(D + λ·rate)` for geometric-only vs perceptual distortion.
   - Equal-byte-budget comparison: under each `coreBytes` cap, geometric-best = min `surfaceRms`,
     perceptual-best = max `mean_PQS`.
   - Constrained selection: min bytes under geometric floor (`surfaceRms ≤ 0.0009`,
     `normalMeanDeg ≤ 12`) vs min bytes at the geometric pick's measured perceptual quality.
   - Representative visual RD pick uses λ=3 (geometric pick vs perceptual pick).

## Reproduce

```bash
# Fresh run (uses build/sdfc and build/shaders by default):
python3 tools/report_prototypes/perceptual/run_perceptual_prototype.py \
  --work-dir /tmp/opencode/perceptual_prototype_final --force

# Exact run recorded in results JSON (byte-identical snapshot of the built CLI/shaders,
# used because concurrent repository rebuilds were replacing build/sdfc during the session):
python3 tools/report_prototypes/perceptual/run_perceptual_prototype.py \
  --bin /tmp/opencode/perceptual_bin/sdfc \
  --shader-dir /tmp/opencode/perceptual_bin/shaders \
  --work-dir /tmp/opencode/perceptual_prototype_final

# Cached rerun for metrics/figures only (reuses PNGs/meta in work-dir): ~9 s
python3 tools/report_prototypes/perceptual/run_perceptual_prototype.py \
  --bin /tmp/opencode/perceptual_bin/sdfc \
  --shader-dir /tmp/opencode/perceptual_bin/shaders \
  --work-dir /tmp/opencode/perceptual_prototype_final
```

Recorded binary: `/tmp/opencode/perceptual_bin/sdfc`
SHA-256 `eb9cae984284a4580ef86666a2c543834fbd5e94ce4e2443da9f10a649ca49a4`;
`raymarch.spv` SHA-256 `8c8d49b40da9fef39ef46daf3a2479bc5ddc9b381faf3a48ac769f638fc6ba65`.
**Fresh measured runtime: 106.9 s total** (99.6 s rendering / 102.5 s rendering phase wall,
312 renders; metrics + 8 figures ~9 s) — under the 8-minute budget. Runtime excludes one-time
Mesa/RADV shader-cache compilation after a shader rebuild.

## Measured candidate results (mean over all 20 view/condition pairs)

`worst pair` is the minimum-PQS pair; `gpu ms` is the mean CLI-reported GPU/CPU render time
per 320×240 frame (excluding mask renders).

| codec | core KB | surface RMS | normal ° | PQS ↑ | PSNR mask dB | SSIM | IoU | grad err | wL1 | tail PQS p10 | worst pair | gpu ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| uniform16 | 4097.1 | 0.000300 | 4.47 | 0.9862 | 60.64 | 0.9994 | 1.0000 | 0.0114 | 0.0006 | 0.9734 | side/glass | 4.6 |
| narrowband | 2337.1 | 0.000300 | 4.47 | 0.9659 | 52.50 | 0.9979 | 1.0000 | 0.0292 | 0.0017 | 0.9188 | side/glass | 20.2 |
| tensor_train | 579.7 | 0.000430 | 5.44 | 0.8717 | 33.53 | 0.9839 | 0.9979 | 0.1410 | 0.0104 | 0.7826 | side/glass | 22.1 |
| block_transform | 505.4 | 0.000530 | 6.08 | 0.8633 | 33.14 | 0.9829 | 0.9974 | 0.1549 | 0.0122 | 0.7644 | side/glass | 16.7 |
| lifting_wavelet | 584.2 | 0.000670 | 6.78 | 0.8510 | 32.64 | 0.9808 | 0.9964 | 0.1832 | 0.0145 | 0.7503 | side/glass | 21.7 |
| wavelet | 1911.1 | 0.001060 | 5.35 | 0.8324 | 30.84 | 0.9784 | 0.9934 | 0.2029 | 0.0176 | 0.7307 | side/glass | 48.9 |
| neural_lod_mimic_lipschitz_interp | 345.1 | 0.001547 | 10.36 | 0.7582 | 26.72 | 0.9655 | 0.9910 | 0.3578 | 0.0372 | 0.6498 | front/glass | 824.3 |
| adaptive | 1239.0 | 0.001116 | 7.56 | 0.7498 | 25.07 | 0.9684 | 0.9751 | 0.3297 | 0.0343 | 0.6857 | side/glass | 128.8 |
| symbol | 650.9 | 0.001540 | 9.87 | 0.7064 | 23.33 | 0.9601 | 0.9619 | 0.4382 | 0.0454 | 0.6353 | side/glass | 209.9 |
| neural_evolutionary | 471.6 | 0.001121 | 9.45 | 0.6916 | 22.89 | 0.9503 | 0.9899 | 0.5093 | 0.0600 | 0.5510 | front/glass | 382.8 |
| analytical | 2.5 | 0.028710 | 42.60 | 0.4920 | 16.05 | 0.8800 | 0.8330 | 0.9793 | 0.1435 | 0.4514 | front/glass | 69.0 |

Reference `none` (`coreBytes` 8,389,696; `surfaceRms` 0.000300; `normalMeanDeg` 4.47;
`finestRayMs` 5.32) is the image reference anchor, not a ranked candidate.

### Per-condition mean PSNR (masked dB) and PQS

| codec | neutral PSNR / PQS | stone PSNR / PQS | metal PSNR / PQS | glass PSNR / PQS (2 views) |
|---|---|---|---|---|
| uniform16 | 74.17 / 0.9998 | 69.49 / 0.9997 | 47.37 / 0.9855 | 33.34 / 0.9065 |
| narrowband | 67.55 / 0.9994 | 59.78 / 0.9986 | 38.17 / 0.9367 | 28.48 / 0.8545 |
| tensor_train | 38.18 / 0.9331 | 38.40 / 0.9335 | 28.05 / 0.8109 | 21.45 / 0.6845 |
| block_transform | 38.07 / 0.9280 | 37.89 / 0.9267 | 27.47 / 0.7975 | 21.14 / 0.6764 |
| lifting_wavelet | 37.64 / 0.9189 | 37.37 / 0.9174 | 27.01 / 0.7830 | 20.34 / 0.6516 |
| wavelet | 35.03 / 0.8994 | 34.80 / 0.8962 | 26.37 / 0.7679 | 19.79 / 0.6338 |
| neural_lod_mimic_lipschitz_interp | 31.27 / 0.8393 | 29.85 / 0.8287 | 22.77 / 0.6801 | 15.53 / 0.5381 |
| adaptive | 26.82 / 0.7885 | 26.58 / 0.7944 | 23.77 / 0.7110 | 19.25 / 0.6162 |
| symbol | 24.86 / 0.7436 | 24.69 / 0.7513 | 22.22 / 0.6678 | 18.01 / 0.5763 |
| neural_evolutionary | 32.56 / 0.8563 | 20.86 / 0.6920 | 18.02 / 0.5885 | 14.60 / 0.5057 |
| analytical | 16.84 / 0.5236 | 17.26 / 0.5134 | 15.05 / 0.4597 | 13.06 / 0.4297 |

## Geometric-only vs perceptual ranking

- Geometric order (ascending `surfaceRms`, tie-break bytes):
  `narrowband < uniform16 < tensor_train < block_transform < lifting_wavelet < wavelet < adaptive < neural_evolutionary < symbol < neural_lod_mimic_lipschitz_interp < analytical`
- Perceptual order (descending measured multi-view `mean_PQS`):
  `uniform16 < narrowband < tensor_train < block_transform < lifting_wavelet < wavelet < neural_lod_mimic_lipschitz_interp < adaptive < symbol < neural_evolutionary < analytical`
- Spearman rank correlations across 11 codecs:
  - `surfaceRms` vs `mean_PQS`: **−0.934**
  - `surfaceRms` vs `mean_SSIM`: **−0.961**
  - `surfaceRms` vs `mean_PSNR_mask`: **−0.934**
  - `normalMeanDeg` vs `mean_PQS`: **−0.879**
  - `coreBytes` vs `mean_PQS`: **+0.618**
- Largest rank disagreements:
  - `neural_lod_mimic_lipschitz_interp`: geometric rank **10** → perceptual rank **7**
    (worse `surfaceRms` 0.001547 but higher measured PQS 0.758 and 345 KB)
  - `neural_evolutionary`: geometric rank **8** → perceptual rank **10**
    (`surfaceRms` 0.001121 but lower measured PQS 0.692; neutral PSNR 32.6 dB collapses
    to 20.9 dB under stone and 18.0 dB under metal)
  - `narrowband` vs `uniform16`: geometric rank swaps to narrowband first (same `surfaceRms`
    0.000300, fewer bytes 2.34 MB vs 4.10 MB), while perceptual rank puts uniform16 first
    (PQS 0.986 vs 0.966; metal PSNR 47.4 vs 38.2 dB; glass 33.3 vs 28.5 dB).

## Perceptual weighted RD allocation results

### λ sweep (`argmin(D + λ·rate)`, rate and distortions normalized)

| λ | geometric-only pick | perceptual pick |
|---:|---|---|
| 0.001 | narrowband | uniform16 |
| 0.01 | narrowband | uniform16 |
| 0.1 | tensor_train | narrowband |
| 0.3 | block_transform | narrowband |
| 1.0 | neural_lod_mimic_lipschitz_interp | block_transform |
| 3.0 | neural_lod_mimic_lipschitz_interp | block_transform |
| 10.0 | neural_lod_mimic_lipschitz_interp | analytical |
| ≥30 | analytical | analytical |

Pareto fronts over the 11 codecs:
- geometric front: `analytical, neural_lod_mimic_lipschitz_interp, neural_evolutionary, block_transform, tensor_train, narrowband`
- perceptual front: `analytical, neural_lod_mimic_lipschitz_interp, block_transform, tensor_train, narrowband, uniform16`

### Equal-byte-budget selection (`coreBytes` cap)

| budget | geometric-best (min RMS) | its PQS | perceptual-best (max PQS) | its PQS | perceptual pick RMS |
|---:|---|---:|---|---:|---:|
| ≤400 KB | neural_lod_mimic_lipschitz_interp | 0.758 | neural_lod_mimic_lipschitz_interp | 0.758 | 0.001547 |
| ≤450 KB | neural_lod_mimic_lipschitz_interp | 0.758 | neural_lod_mimic_lipschitz_interp | 0.758 | 0.001547 |
| ≤500 KB | **neural_evolutionary** | **0.692** | **neural_lod_mimic_lipschitz_interp** | **0.758** | 0.001547 |
| ≤700 KB | tensor_train | 0.872 | tensor_train | 0.872 | 0.000430 |
| ≤1000 KB | tensor_train | 0.872 | tensor_train | 0.872 | 0.000430 |
| ≤1500 KB | tensor_train | 0.872 | tensor_train | 0.872 | 0.000430 |
| ≤2500 KB | narrowband | 0.966 | narrowband | 0.966 | 0.000300 |
| ≤5000 KB | uniform16 | 0.986 | uniform16 | 0.986 | 0.000300 |

At the **500 KB** cap, geometric-only selection picks `neural_evolutionary` (471.6 KB,
RMS 0.001121, measured PQS 0.692), whereas perceptual selection picks
`neural_lod_mimic_lipschitz_interp` (345.1 KB, RMS 0.001547, measured PQS 0.758) — **126.5 KB
smaller AND +0.067 PQS**, while staying within the same budget. Note the perceptual pick has
higher geometric RMS; the geometric-only metric cannot see its better rendered appearance
(e.g. metal PSNR 22.8 vs 18.0 dB) and its lower render cost is not part of the geometric model.

### Constrained selection

- Geometric floor `surfaceRms ≤ 0.0009` and `normalMeanDeg ≤ 12`: feasible
  `{uniform16, narrowband, lifting_wavelet, block_transform, tensor_train}`; min bytes =
  **block_transform** (505.4 KB, PQS 0.863).
- Minimum bytes at equal measured perceptual quality (`mean_PQS ≥ 0.863`): feasible
  `{uniform16, narrowband, block_transform, tensor_train}`; selected **block_transform** —
  **0 KB saved** in this constrained setting. Honest null result: for the strict geometric
  floor used here, perceptual selection matches but does not beat geometric selection.
- At λ=3 the two RD policies diverge visually:
  geometric-only picks `neural_lod_mimic_lipschitz_interp` (345 KB),
  perceptual-weighted picks `block_transform` (505 KB, higher PQS 0.863 vs 0.758).

## Runtime

- 312 renders at 320×240, 11 candidates + reference, 6 views, 4 conditions + masks:
  **99.6 s render phase** (summed CLI wall 99.4 s), **106.9 s total** including metrics/figures.
- Measured mean GPU/CPU time per frame (320×240, CLI timestamps): uniform16 4.6 ms,
  narrowband 20.2, block_transform 16.7, lifting_wavelet 21.7, tensor_train 22.1, wavelet 48.9,
  analytical 69.0, adaptive 128.8, symbol 209.9, neural_evolutionary 382.8,
  neural_lod_mimic_lipschitz_interp 824.3 ms; reference `none` mean 19.0 ms.
  Per-asset total measured GPU ms across 20 pairs is in `metrics.runtime.per_asset_runtime` /
  `metrics.candidates[*].runtime`.

## Figures generated

All under `docs/report/figures/prototypes/`:

- `perceptual_multiview_reference.png` — reference none renders, 6 views × neutral/stone/metal
  + glass front/side.
- `perceptual_importance_maps.png` — reference render, silhouette mask, structural importance
  heatmap for front/side/high, plus multi-view screen visibility envelope and mean importance.
- `perceptual_codec_renders.png` — reference + uniform16/tensor_train/symbol/analytical renders
  and |Δluma| error maps at front neutral and front metal.
- `perceptual_error_importance.png` — |Δluma| vs importance-weighted |Δluma| for
  tensor_train/symbol/analytical, front neutral.
- `perceptual_ranking_comparison.png` — geometric RMS vs mean PQS scatter, geometric vs
  perceptual rank bars, normalized per-metric profile heatmap.
- `perceptual_view_metrics_heatmap.png` — candidate × view/condition heatmaps of masked PSNR
  and PQS (neutral/stone/metal 6 views + held-out glass 2 views).
- `perceptual_rd_allocation.png` — geometric and perceptual Pareto fronts + λ picks and
  equal-byte-budget geometric vs perceptual selection bars.
- `perceptual_selected_comparison.png` — RD-selected codecs at λ=3 (geometric
  `neural_lod_mimic_lipschitz_interp` vs perceptual `block_transform`) rendered on four
  view/condition pairs with per-pair PSNR/PQS.

## Limitations

- PQS and the structural importance weights are fixed heuristics, not human-calibrated; SSIM/PSNR
  are imperfect proxies for synthetic SDF renders, specular highlights and glass. Raw metrics
  and per-pair values are included in the JSON so alternative rankings can be recomputed.
- Reference is the rendered 128³ FP32 grid `none.sdfc` (same ray marcher), not the source mesh or
  analytic ground truth; reference bias is possible at silhouettes/grazing angles.
- Finite sampling: 6 views × 3 material/lighting conditions + 2 held-out glass views at
  320×240; no adaptive worst-case viewpoint search, no full lighting sweep, no temporal/LOD
  transition flicker metric.
- Importance maps are 2D view/condition screen-space proxies, not a per-volume 3D importance
  field; the multi-view screen-space envelope is not a 3D visibility guarantee.
- Only 11 pre-existing codecs are compared; no codec/bitstream/format/runtime metadata was
  modified. Selection is offline over existing assets.
- Glass uses bounded default secondary steps at effort 2; fallback/absorption/high-fidelity
  secondary paths were not exhaustively swept.
- GPU timings are from one integrated AMD RADV device at 320×240 and are noisy; offline
  rendering cost (106.9 s) is reported separately from online runtime cost.
- The recorded run used a byte-identical snapshot of `build/sdfc` and `build/shaders` because
  concurrent repository rebuilds were replacing the binary during the session; the script
  defaults to `build/sdfc` and records both hashes in `metrics.runtime`.
