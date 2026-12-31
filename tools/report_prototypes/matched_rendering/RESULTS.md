# Matched-Cost GPU Rendering Benchmark — Results

Isolated benchmark-design study. Production codecs, shaders, runtime and `.sdfc` assets are unchanged.

Raw measurements: `assets/prototypes/matched_rendering_results.json` (schema `matched-rendering-results-v1`, GPU `None`, runtime `86.5 s`).

## Headline (isolated matched legacy shading)

- Rabbit 69,674 triangles, 640x480 medium: mesh raster **0.0828 ms**, SDF manual buffer **0.6077 ms**, SDF hardware texture F16 **0.1054 ms**; texture/buffer speedup **5.77x**; texture/mesh ratio **1.27x**; texture upload **5.96 ms**.

- Rabbit quality: mesh vs SDF texture PSNR **34.48 dB**, silhouette IoU **0.9982**; buffer vs texture PSNR **55.56 dB**.

- Torus 1,048,576 triangles, 640x480: mesh **0.4115 ms** vs analytic SDF **0.0756 ms** (**5.45x** SDF faster); mesh storage **18,892,812 B** vs analytic **32 B** parameters; quality vs 1M mesh **46.08 dB PSNR**, IoU **0.9990**; crossover **~118065 triangles** at 640x480.

- Production existing codec context: 25 codecs, core bytes from 2,546 B (analytical, inaccurate) to 8.39 MB; finest GPU render times from 3.98 ms (deflate16) to 3,630.9 ms (rabbit-skeleton neural+NLM). See `assets/algorithms/comparison.json` and Table 1 of the report; production timings include Material Lab shading and are not directly comparable to isolated legacy shading.


## Figures

- `docs/report/figures/prototypes/matched_rendering_frontier.png` — Production codec frontier and isolated matched-rendering points.
- `docs/report/figures/prototypes/matched_rendering_rabbit_cameras.png` — Rabbit matched GPU timings across cameras and resolutions.
- `docs/report/figures/prototypes/matched_rendering_torus_scaling.png` — Torus analytic SDF versus mesh raster triangle scaling and image agreement.
- `docs/report/figures/prototypes/matched_rendering_quality.png` — Matched image comparison: rabbit mesh vs SDF texture and torus mesh vs analytic SDF, with 4x difference maps.
- `docs/report/figures/prototypes/matched_rendering_architecture.png` — Three-layer architecture and measured decision evidence.

## Key limitations / gaps

- Isolated benchmark uses identical simplified legacy diagnostic shading for mesh and SDF; full Material Lab PBR shading is not yet implemented in the mesh rasterizer, so production codec timings (from comparison.json) are context only and not directly time-comparable.
- RADV hardware counters for bandwidth/cache/occupancy/divergence are not exposed; RADV compiler register/code-size stats are captured instead.
- Torus analytic SDF is exact for the generated torus family; rabbit dense SDF uses the committed 128^3 FLDD grid and is not an exact analytical distance field.
- Resolution/camera timings are best-of-batches on one integrated AMD RADV GPU under shared-machine load; absolute sub-0.5 ms values have measurement noise (3-run medians and 5 batches used).
- Evolved Prompt 16 typed-graph candidates are not yet compiled into full 640x480 shaded shaders; only surrogate GPU costs and earlier 48x36 scalar/march checks exist.
- Mesh rasterization uses no culling and no shadows; this is a controlled baseline, not a production rasterizer.

## Takeaways

- Storage compactness is not execution compactness: generic production SDF shaders cost 4–3631 ms, while a specialized hardware-texture execution representation costs 0.105 ms for the same dense field at 640x480 (shading caveat).
- Hardware texture filtering is ~5.8x faster than manual storage-buffer trilinear sampling with negligible image error; it brings SDF near mesh rasterization on rabbit.
- Analytic/very-high-poly geometry (1M-triangle torus) is a decisive simultaneous storage/runtime win for analytic SDF; low/medium-poly meshes such as rabbit are faster with hardware rasterization at 640x480 and 1280x720.
- Recommended production direction: three-layer persistent / GPU execution / visibility-LOD architecture with a measured adaptive selector; first implement full PBR-matched mesh rasterizer and evolved-graph shaded benchmarks, then compact-to-texture reconstruction and analytic/CSG kernels.
