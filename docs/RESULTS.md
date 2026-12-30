# SDF Compression — Complete Results: All Algorithms and All LODs

This page is the direct visual results index for the benchmark: it contains the comparison table for all 25 algorithms, every algorithm's basic and glass 8+8 renders, signed difference map and auto-LOD map, and **all 98 exported LODs** across basic render, difference-map and glass 8+8 views with their measured metrics. Every image also reports its GPU ray-march render time, measured compression time and estimated FLOPs per 640×480 frame. It also links all 50 continuous linear LOD interpolation MP4 animations (25 Basic material + 25 Glass 8+8; seamless ping-pong loop L0→L1→…→Ln→L0, one second per transition).

- **Single unified PDF paper:** [`report/technical_report.pdf`](report/technical_report.pdf) (one title, abstract, table of contents and bibliography; all specialist designs/benchmarks integrated as internal sections plus the full 394-image gallery)
- **Continuous LOD interpolation animations:** 50 ping-pong MP4 videos (25 Basic material + 25 Glass 8+8; field blend L0→L1→…→Ln→L0, 1 s per transition; 10.3 MB total) under [`web/media/animations/`](web/media/animations/) with storyboards [`report/figures/lod_animation_storyboard.png`](report/figures/lod_animation_storyboard.png) and [`report/figures/lod_animation_storyboard_glass.png`](report/figures/lod_animation_storyboard_glass.png)
- **Full benchmark tables:** [`ALGORITHM_BENCHMARK.md`](ALGORITHM_BENCHMARK.md) · source [`../assets/algorithms/comparison.json`](../assets/algorithms/comparison.json)
- **Live showcase:** <https://hdlopesrocha.github.io/sdf-compression/>

## Comparison of all 25 algorithms (finest LOD)

| Algorithm | Description | Core KB | × vs grid | Surface RMS | Surface max | Normal° | IoU | LODs | Finest ray | Glass 8+8 ray | Compress s | Est. FLOPs/frame | Thresholds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `none` | No compression — dense FP32 grid | 8193.1 | 1.00× | 0.000300 | 0.004590 | 4.47 | 1.0000 | 1 | 4.22 ms | 14.44 ms | 0.88 s | ~128 MFLOP | SATISFIED |
| `uniform16` | Dense FP16 grid | 4097.1 | 2.00× | 0.000300 | 0.004590 | 4.47 | 1.0000 | 1 | 4.20 ms | 14.08 ms | 0.79 s | ~128 MFLOP | SATISFIED |
| `deflate16` | Deflate-compressed FP16 grid | 3182.5 | 2.57× | 0.000300 | 0.004590 | 4.47 | 1.0000 | 1 | 4.24 ms | 14.14 ms | 1.08 s | ~128 MFLOP | SATISFIED |
| `narrowband` | Sparse narrow-band bricks | 2337.1 | 3.51× | 0.000300 | 0.004590 | 4.47 | 1.0000 | 1 | 4.35 ms | 15.61 ms | 0.75 s | ~189 MFLOP | SATISFIED |
| `wavelet` | Sparse Haar / Walsh–Hadamard wavelets | 1911.1 | 4.29× | 0.001057 | 0.006452 | 5.35 | 0.9907 | 5 | 26.34 ms | 124.11 ms | 0.90 s | ~984 MFLOP | SATISFIED |
| `recursive` | Recursive parent-predicted octree | 3573.2 | 2.29× | 0.001164 | 0.006015 | 10.75 | 0.9887 | 5 | 61.80 ms | 387.09 ms | 6.40 s | ~589 MFLOP | SATISFIED |
| `self_optimizing` | Self-optimizing function discovery | 4070.8 | 2.01× | 0.000922 | 0.006015 | 8.69 | 0.9930 | 5 | 133.49 ms | 584.23 ms | 10.10 s | ~986 MFLOP | SATISFIED |
| `symbol` | Learned symbol dictionary | 650.9 | 12.58× | 0.001540 | 0.008353 | 9.87 | 0.9870 | 5 | 150.84 ms | 397.09 ms | 5.20 s | ~658 MFLOP | SATISFIED |
| `analytical` | Analytical CSG expression graph | 2.5 | 3294.82× | 0.028705 | 0.123166 | 42.60 | 0.6900 | 1 | 10.21 ms | 51.85 ms | 0.72 s | ~376 MFLOP | UNSATISFIED |
| `hybrid` | Analytical base + adaptive trilinear residuals | 6753.2 | 1.21× | 0.001511 | 0.013071 | 9.13 | 0.9898 | 5 | 12.12 ms | 94.14 ms | 1.01 s | ~452 MFLOP | SATISFIED |
| `predictive` | Predictive block vector coding | 3256.6 | 2.52× | 0.000300 | 0.004590 | 4.47 | 0.9999 | 2 | 4.64 ms | 15.61 ms | 3.35 s | ~150 MFLOP | SATISFIED |
| `block_transform` | Block transform (DCT / Haar / lifting) | 505.4 | 16.21× | 0.000526 | 0.005066 | 6.08 | 0.9964 | 3 | 4.57 ms | 15.77 ms | 3.45 s | ~150 MFLOP | SATISFIED |
| `gpu_texture` | Direct BC4 texture | 1025.1 | 7.99× | 0.000740 | 0.004749 | 9.27 | 0.9942 | 1 | 6.25 ms | 30.65 ms | 1.00 s | ~425 MFLOP | SATISFIED |
| `lifting_wavelet` | CDF lifting wavelets | 584.2 | 14.02× | 0.000670 | 0.005465 | 6.78 | 0.9955 | 3 | 4.41 ms | 16.05 ms | 6.57 s | ~150 MFLOP | SATISFIED |
| `tensor_train` | Tensor-train low-rank blocks | 579.7 | 14.13× | 0.000430 | 0.005133 | 5.44 | 0.9984 | 2 | 4.61 ms | 16.17 ms | 0.73 s | ~150 MFLOP | SATISFIED |
| `adaptive` | Adaptive 2.0 calibrated multi-objective hierarchy | 596.4 | 13.74× | 0.001735 | 0.009043 | 8.81 | 0.9826 | 5 | 67.64 ms | 177.66 ms | 10.62 s | ~644 MFLOP | SATISFIED |
| `neural_evolutionary` | Neural-evolutionary analytical hierarchy | 471.6 | 17.37× | 0.001121 | 0.009030 | 9.45 | 0.9910 | 6 | 631.91 ms | 1649.76 ms | 0.68 s | ~1.52 GFLOP | SATISFIED |
| `neural_lod_mimic` | Neural LOD mimic — per-octree-LOD neural SDF distillation | 345.1 | 23.74× | 0.001693 | 0.008400 | 10.92 | 0.9860 | 6 | 657.09 ms | 2063.24 ms | 0.80 s | ~1.27 GFLOP | SATISFIED |
| `neural_lod_mimic_normal` | Neural LOD mimic + normal — normal-aware per-octree-LOD neural SDF distillation | 345.1 | 23.74× | 0.001486 | 0.008984 | 9.79 | 0.9884 | 6 | 669.89 ms | 2079.21 ms | 0.85 s | ~1.27 GFLOP | SATISFIED |
| `neural_lod_mimic_lipschitz` | Neural LOD mimic + normal + Lipschitz — 1-Lipschitz/eikonal-constrained normal-aware per-octree-LOD neural SDF distillation | 345.1 | 23.74× | 0.004765 | 0.017872 | 11.39 | 0.9552 | 6 | 695.86 ms | 3114.02 ms | 1.03 s | ~1.35 GFLOP | SATISFIED |
| `neural_lod_mimic_lipschitz_interp` | Interpolation-aware Neural LOD mimic + normal + Lipschitz — interpolation-optimized LOD cutoff schedule (0/2/3/4/5/6), smoothstep octree blending, coupled adjacent-LOD blend loss and four-pass endpoint/interpolation residual refit over 1-Lipschitz-constrained analytical FLDD type 14 | 345.1 | 23.74× | 0.001555 | 0.007987 | 9.09 | 0.9862 | 6 | 945.75 ms | 3763.22 ms | 1.02 s | ~1.79 GFLOP | SATISFIED |
| `neural_evolutionary_lod_mimic` | Neural evolutionary + NLM — evolved octree warm start + NLM multi-ellipsoid root distillation with all NLM techniques (normal-aware Lipschitz/eikonal students, conservative root, smoothstep blending, six-pass interpolation-aware refit and descriptor lip) in FLDD type 14 | 472.1 | 17.35× | 0.001200 | 0.007047 | 9.22 | 0.9889 | 6 | 1947.01 ms | 5487.52 ms | 0.96 s | ~2.20 GFLOP | SATISFIED |
| `neural_evolutionary_mixed_lod_mimic` | Neural evolutionary + mixed-shape NLM — evolved octree warm start + mixed-shape LOD-0 root using all nine basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with optimized non-uniform scale and quaternion rotations + all NLM techniques in FLDD type 14 | 472.8 | 17.33× | 0.001444 | 0.009850 | 10.60 | 0.9878 | 6 | 2827.09 ms | 9841.75 ms | 1.31 s | ~1.64 GFLOP | SATISFIED |
| `neural_evolutionary_skeleton_lod_mimic` | Neural evolutionary + rabbit-skeleton NLM — evolved octree warm start + detailed 69-joint/68-bone rabbit skeleton-anchored LOD-0 root (19-vertebra vertebral column, five rib pairs, rotated head and arms/legs, 25 shapes placed around bones using all nine basic SDF primitive types with non-uniform scale and quaternion rotations) + all NLM techniques in FLDD type 14; skeleton overlay shown in renders/videos | 473.4 | 17.30× | 0.001318 | 0.008707 | 9.90 | 0.9890 | 6 | 3631.95 ms | 14803.52 ms | 1.54 s | ~1.63 GFLOP | SATISFIED |
| `xdf` | XDF — paged execution-aware predictive cell hierarchy: Morton-ordered cells, page-shared quantized sparse quadratic residuals, state-carrying bounded GPU traversal, analytic gradients and certified bounds (FLDD type 15) | 2875.1 | 2.85× | 0.001274 | 0.006283 | 9.58 | 0.9889 | 4 | 32.80 ms | 131.38 ms | 4.77 s | ~38 MFLOP | SATISFIED |

## Continuous LOD interpolation animations (MP4, Basic + Glass 8+8)

Every algorithm is exported as H.264 MP4 loops in two materials by `sdfc animate`: **Basic material** (opaque neutral, primary rays, effort 1) and **Glass 8+8** (dielectric glass, 8 reflection + 8 refraction steps, photosphere sky, effort 2). Time in seconds blends adjacent LOD SDFs linearly — `L0 -> L1` in the first second, `L1 -> L2` in the second, ..., `Ln-1 -> Ln` — with one second per transition; multi-LOD clips are seamless ping-pong loops (`L0 -> Ln -> L0`) and single-LOD codecs export a static 1 s LOD 0 clip. The interpolated field itself is ray-marched (normals and shading evaluate the blended SDF, not a cross-fade of images). In the web viewer the video is the default view for each material, and clicking a LOD pauses at that LOD frame.

| Algorithm | LODs | Timeline | Clip | Resolution / fps | Frames | Basic material MP4 | Glass 8+8 MP4 |
|---|---:|---|---:|---|---:|---|---|
| `none` | 1 | static LOD 0 | static 1 s | 480×360 @ 24 fps | 24 | [MP4](web/media/animations/none_lod.mp4) · 22.9 KB · [poster](web/media/lod/none_lod0.webp) | [MP4](web/media/animations/none_lod_glass.mp4) · 30.3 KB · [poster](web/media/algorithms/none_glass.webp) |
| `uniform16` | 1 | static LOD 0 | static 1 s | 480×360 @ 24 fps | 24 | [MP4](web/media/animations/uniform16_lod.mp4) · 22.9 KB · [poster](web/media/lod/uniform16_lod0.webp) | [MP4](web/media/animations/uniform16_lod_glass.mp4) · 30.4 KB · [poster](web/media/algorithms/uniform16_glass.webp) |
| `deflate16` | 1 | static LOD 0 | static 1 s | 480×360 @ 24 fps | 24 | [MP4](web/media/animations/deflate16_lod.mp4) · 22.9 KB · [poster](web/media/lod/deflate16_lod0.webp) | [MP4](web/media/animations/deflate16_lod_glass.mp4) · 30.4 KB · [poster](web/media/algorithms/deflate16_glass.webp) |
| `narrowband` | 1 | static LOD 0 | static 1 s | 480×360 @ 24 fps | 24 | [MP4](web/media/animations/narrowband_lod.mp4) · 23.0 KB · [poster](web/media/lod/narrowband_lod0.webp) | [MP4](web/media/animations/narrowband_lod_glass.mp4) · 30.3 KB · [poster](web/media/algorithms/narrowband_glass.webp) |
| `wavelet` | 5 | 4 × 1.00 s LOD blends | 8.00 s ping-pong | 480×360 @ 24 fps | 192 | [MP4](web/media/animations/wavelet_lod.mp4) · 161.7 KB · [poster](web/media/lod/wavelet_lod0.webp) | [MP4](web/media/animations/wavelet_lod_glass.mp4) · 928.0 KB · [poster](web/media/lod/wavelet_lod0_glass.webp) |
| `recursive` | 5 | 4 × 1.00 s LOD blends | 8.00 s ping-pong | 480×360 @ 24 fps | 192 | [MP4](web/media/animations/recursive_lod.mp4) · 105.7 KB · [poster](web/media/lod/recursive_lod0.webp) | [MP4](web/media/animations/recursive_lod_glass.mp4) · 537.6 KB · [poster](web/media/lod/recursive_lod0_glass.webp) |
| `self_optimizing` | 5 | 4 × 1.00 s LOD blends | 8.00 s ping-pong | 480×360 @ 24 fps | 192 | [MP4](web/media/animations/self_optimizing_lod.mp4) · 116.9 KB · [poster](web/media/lod/self_optimizing_lod0.webp) | [MP4](web/media/animations/self_optimizing_lod_glass.mp4) · 581.1 KB · [poster](web/media/lod/self_optimizing_lod0_glass.webp) |
| `symbol` | 5 | 4 × 1.00 s LOD blends | 8.00 s ping-pong | 480×360 @ 24 fps | 192 | [MP4](web/media/animations/symbol_lod.mp4) · 70.2 KB · [poster](web/media/lod/symbol_lod0.webp) | [MP4](web/media/animations/symbol_lod_glass.mp4) · 297.3 KB · [poster](web/media/lod/symbol_lod0_glass.webp) |
| `analytical` | 1 | static LOD 0 | static 1 s | 480×360 @ 24 fps | 24 | [MP4](web/media/animations/analytical_lod.mp4) · 22.8 KB · [poster](web/media/lod/analytical_lod0.webp) | [MP4](web/media/animations/analytical_lod_glass.mp4) · 30.5 KB · [poster](web/media/algorithms/analytical_glass.webp) |
| `hybrid` | 5 | 4 × 1.00 s LOD blends | 8.00 s ping-pong | 480×360 @ 24 fps | 192 | [MP4](web/media/animations/hybrid_lod.mp4) · 101.7 KB · [poster](web/media/lod/hybrid_lod0.webp) | [MP4](web/media/animations/hybrid_lod_glass.mp4) · 583.7 KB · [poster](web/media/lod/hybrid_lod0_glass.webp) |
| `predictive` | 2 | 1 × 1.00 s LOD blends | 2.00 s ping-pong | 480×360 @ 24 fps | 48 | [MP4](web/media/animations/predictive_lod.mp4) · 27.7 KB · [poster](web/media/lod/predictive_lod0.webp) | [MP4](web/media/animations/predictive_lod_glass.mp4) · 88.1 KB · [poster](web/media/lod/predictive_lod0_glass.webp) |
| `block_transform` | 3 | 2 × 1.00 s LOD blends | 4.00 s ping-pong | 480×360 @ 24 fps | 96 | [MP4](web/media/animations/block_transform_lod.mp4) · 35.5 KB · [poster](web/media/lod/block_transform_lod0.webp) | [MP4](web/media/animations/block_transform_lod_glass.mp4) · 185.5 KB · [poster](web/media/lod/block_transform_lod0_glass.webp) |
| `gpu_texture` | 1 | static LOD 0 | static 1 s | 480×360 @ 24 fps | 24 | [MP4](web/media/animations/gpu_texture_lod.mp4) · 23.0 KB · [poster](web/media/lod/gpu_texture_lod0.webp) | [MP4](web/media/animations/gpu_texture_lod_glass.mp4) · 30.9 KB · [poster](web/media/algorithms/gpu_texture_glass.webp) |
| `lifting_wavelet` | 3 | 2 × 1.00 s LOD blends | 4.00 s ping-pong | 480×360 @ 24 fps | 96 | [MP4](web/media/animations/lifting_wavelet_lod.mp4) · 40.9 KB · [poster](web/media/lod/lifting_wavelet_lod0.webp) | [MP4](web/media/animations/lifting_wavelet_lod_glass.mp4) · 214.9 KB · [poster](web/media/lod/lifting_wavelet_lod0_glass.webp) |
| `tensor_train` | 2 | 1 × 1.00 s LOD blends | 2.00 s ping-pong | 480×360 @ 24 fps | 48 | [MP4](web/media/animations/tensor_train_lod.mp4) · 37.0 KB · [poster](web/media/lod/tensor_train_lod0.webp) | [MP4](web/media/animations/tensor_train_lod_glass.mp4) · 141.5 KB · [poster](web/media/lod/tensor_train_lod0_glass.webp) |
| `adaptive` | 5 | 4 × 1.00 s LOD blends | 8.00 s ping-pong | 480×360 @ 24 fps | 192 | [MP4](web/media/animations/adaptive_lod.mp4) · 105.8 KB · [poster](web/media/lod/adaptive_lod0.webp) | [MP4](web/media/animations/adaptive_lod_glass.mp4) · 424.4 KB · [poster](web/media/lod/adaptive_lod0_glass.webp) |
| `neural_evolutionary` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_evolutionary_lod.mp4) · 135.5 KB · [poster](web/media/lod/neural_evolutionary_lod0.webp) | [MP4](web/media/animations/neural_evolutionary_lod_glass.mp4) · 785.1 KB · [poster](web/media/lod/neural_evolutionary_lod0_glass.webp) |
| `neural_lod_mimic` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_lod_mimic_lod.mp4) · 80.8 KB · [poster](web/media/lod/neural_lod_mimic_lod0.webp) | [MP4](web/media/animations/neural_lod_mimic_lod_glass.mp4) · 445.1 KB · [poster](web/media/lod/neural_lod_mimic_lod0_glass.webp) |
| `neural_lod_mimic_normal` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_lod_mimic_normal_lod.mp4) · 80.8 KB · [poster](web/media/lod/neural_lod_mimic_normal_lod0.webp) | [MP4](web/media/animations/neural_lod_mimic_normal_lod_glass.mp4) · 445.6 KB · [poster](web/media/lod/neural_lod_mimic_normal_lod0_glass.webp) |
| `neural_lod_mimic_lipschitz` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_lod_mimic_lipschitz_lod.mp4) · 72.8 KB · [poster](web/media/lod/neural_lod_mimic_lipschitz_lod0.webp) | [MP4](web/media/animations/neural_lod_mimic_lipschitz_lod_glass.mp4) · 389.6 KB · [poster](web/media/lod/neural_lod_mimic_lipschitz_lod0_glass.webp) |
| `neural_lod_mimic_lipschitz_interp` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_lod_mimic_lipschitz_interp_lod.mp4) · 82.8 KB · [poster](web/media/lod/neural_lod_mimic_lipschitz_interp_lod0.webp) | [MP4](web/media/animations/neural_lod_mimic_lipschitz_interp_lod_glass.mp4) · 471.0 KB · [poster](web/media/lod/neural_lod_mimic_lipschitz_interp_lod0_glass.webp) |
| `neural_evolutionary_lod_mimic` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_evolutionary_lod_mimic_lod.mp4) · 106.6 KB · [poster](web/media/lod/neural_evolutionary_lod_mimic_lod0.webp) | [MP4](web/media/animations/neural_evolutionary_lod_mimic_lod_glass.mp4) · 647.9 KB · [poster](web/media/lod/neural_evolutionary_lod_mimic_lod0_glass.webp) |
| `neural_evolutionary_mixed_lod_mimic` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_evolutionary_mixed_lod_mimic_lod.mp4) · 94.3 KB · [poster](web/media/lod/neural_evolutionary_mixed_lod_mimic_lod0.webp) | [MP4](web/media/animations/neural_evolutionary_mixed_lod_mimic_lod_glass.mp4) · 630.9 KB · [poster](web/media/lod/neural_evolutionary_mixed_lod_mimic_lod0_glass.webp) |
| `neural_evolutionary_skeleton_lod_mimic` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_evolutionary_skeleton_lod_mimic_lod.mp4) · 89.8 KB · [poster](web/media/lod/neural_evolutionary_skeleton_lod_mimic_lod0.webp) | [MP4](web/media/animations/neural_evolutionary_skeleton_lod_mimic_lod_glass.mp4) · 528.8 KB · [poster](web/media/lod/neural_evolutionary_skeleton_lod_mimic_lod0_glass.webp) |
| `xdf` | 4 | 3 × 1.00 s LOD blends | 6.00 s ping-pong | 480×360 @ 24 fps | 144 | [MP4](web/media/animations/xdf_lod.mp4) · 78.5 KB · [poster](web/media/lod/xdf_lod0.webp) | [MP4](web/media/animations/xdf_lod_glass.mp4) · 302.3 KB · [poster](web/media/lod/xdf_lod0_glass.webp) |

Total: 50 MP4 animations (25 Basic + 25 Glass 8+8), 10573.5 KB; rendered by `scripts/render_lod_animations.py` and measured in `lod_animation_metrics.json`.

![LOD interpolation storyboard (Basic material)](report/figures/lod_animation_storyboard.png)

![LOD interpolation storyboard (Glass 8+8 material)](report/figures/lod_animation_storyboard_glass.png)


## Every algorithm: results and all LOD screenshots

### `none` — No compression — dense FP32 grid

Core payload **8193.1 KB** (1.00× vs grid) · surface RMS **0.000300** · surface max **0.004590** · normal mean **4.47°** · IoU **1.0000** · compression time **0.88 s** · **1 exported LOD**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/none_lod.mp4) · 22.9 KB · [Glass 8+8 MP4](web/media/animations/none_lod_glass.mp4) · 30.3 KB · 1 LOD · 24 frames · 480×360 @ 24 fps · single LOD · static 1 s clip

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/none_render.png)<br>4.22 ms render · 0.88 s compress · ~128 MFLOP est. | ![difference](report/figures/algorithms/none_diff.png)<br>4.22 ms render · 0.88 s compress · ~128 MFLOP est. | ![LOD map](report/figures/algorithms/none_lodmap.png)<br>1.67 ms render · 0.88 s compress · ~128 MFLOP est. |![glass](report/figures/algorithms/none_glass.png)<br>14.44 ms render · 0.88 s compress · ~506 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/none_lod0.png)<br>4.22 ms render · 0.88 s compress · ~128 MFLOP est. | ![LOD 0 difference](report/figures/algorithms/none_diff.png)<br>4.22 ms render · 0.88 s compress · ~128 MFLOP est. | ![LOD 0 glass](report/figures/algorithms/none_glass.png)<br>14.44 ms render · 0.88 s compress · ~506 MFLOP est. | 0.000300 | 0.004590 | 4.47 | 1.0000 |

### `uniform16` — Dense FP16 grid

Core payload **4097.1 KB** (2.00× vs grid) · surface RMS **0.000300** · surface max **0.004590** · normal mean **4.47°** · IoU **1.0000** · compression time **0.79 s** · **1 exported LOD**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/uniform16_lod.mp4) · 22.9 KB · [Glass 8+8 MP4](web/media/animations/uniform16_lod_glass.mp4) · 30.4 KB · 1 LOD · 24 frames · 480×360 @ 24 fps · single LOD · static 1 s clip

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/uniform16_render.png)<br>4.20 ms render · 0.79 s compress · ~128 MFLOP est. | ![difference](report/figures/algorithms/uniform16_diff.png)<br>4.20 ms render · 0.79 s compress · ~128 MFLOP est. | ![LOD map](report/figures/algorithms/uniform16_lodmap.png)<br>1.65 ms render · 0.79 s compress · ~128 MFLOP est. |![glass](report/figures/algorithms/uniform16_glass.png)<br>14.08 ms render · 0.79 s compress · ~506 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/uniform16_lod0.png)<br>4.20 ms render · 0.79 s compress · ~128 MFLOP est. | ![LOD 0 difference](report/figures/algorithms/uniform16_diff.png)<br>4.20 ms render · 0.79 s compress · ~128 MFLOP est. | ![LOD 0 glass](report/figures/algorithms/uniform16_glass.png)<br>14.08 ms render · 0.79 s compress · ~506 MFLOP est. | 0.000300 | 0.004590 | 4.47 | 1.0000 |

### `deflate16` — Deflate-compressed FP16 grid

Core payload **3182.5 KB** (2.57× vs grid) · surface RMS **0.000300** · surface max **0.004590** · normal mean **4.47°** · IoU **1.0000** · compression time **1.08 s** · **1 exported LOD**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/deflate16_lod.mp4) · 22.9 KB · [Glass 8+8 MP4](web/media/animations/deflate16_lod_glass.mp4) · 30.4 KB · 1 LOD · 24 frames · 480×360 @ 24 fps · single LOD · static 1 s clip

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/deflate16_render.png)<br>4.24 ms render · 1.08 s compress · ~128 MFLOP est. | ![difference](report/figures/algorithms/deflate16_diff.png)<br>4.24 ms render · 1.08 s compress · ~128 MFLOP est. | ![LOD map](report/figures/algorithms/deflate16_lodmap.png)<br>1.31 ms render · 1.08 s compress · ~128 MFLOP est. |![glass](report/figures/algorithms/deflate16_glass.png)<br>14.14 ms render · 1.08 s compress · ~506 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/deflate16_lod0.png)<br>4.24 ms render · 1.08 s compress · ~128 MFLOP est. | ![LOD 0 difference](report/figures/algorithms/deflate16_diff.png)<br>4.24 ms render · 1.08 s compress · ~128 MFLOP est. | ![LOD 0 glass](report/figures/algorithms/deflate16_glass.png)<br>14.14 ms render · 1.08 s compress · ~506 MFLOP est. | 0.000300 | 0.004590 | 4.47 | 1.0000 |

### `narrowband` — Sparse narrow-band bricks

Core payload **2337.1 KB** (3.51× vs grid) · surface RMS **0.000300** · surface max **0.004590** · normal mean **4.47°** · IoU **1.0000** · compression time **0.75 s** · **1 exported LOD**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/narrowband_lod.mp4) · 23.0 KB · [Glass 8+8 MP4](web/media/animations/narrowband_lod_glass.mp4) · 30.3 KB · 1 LOD · 24 frames · 480×360 @ 24 fps · single LOD · static 1 s clip

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/narrowband_render.png)<br>4.35 ms render · 0.75 s compress · ~189 MFLOP est. | ![difference](report/figures/algorithms/narrowband_diff.png)<br>4.35 ms render · 0.75 s compress · ~189 MFLOP est. | ![LOD map](report/figures/algorithms/narrowband_lodmap.png)<br>2.13 ms render · 0.75 s compress · ~189 MFLOP est. |![glass](report/figures/algorithms/narrowband_glass.png)<br>15.61 ms render · 0.75 s compress · ~730 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/narrowband_lod0.png)<br>4.35 ms render · 0.75 s compress · ~189 MFLOP est. | ![LOD 0 difference](report/figures/algorithms/narrowband_diff.png)<br>4.35 ms render · 0.75 s compress · ~189 MFLOP est. | ![LOD 0 glass](report/figures/algorithms/narrowband_glass.png)<br>15.61 ms render · 0.75 s compress · ~730 MFLOP est. | 0.000300 | 0.004590 | 4.47 | 1.0000 |

### `wavelet` — Sparse Haar / Walsh–Hadamard wavelets

Core payload **1911.1 KB** (4.29× vs grid) · surface RMS **0.001057** · surface max **0.006452** · normal mean **5.35°** · IoU **0.9907** · compression time **0.90 s** · **5 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/wavelet_lod.mp4) · 161.7 KB · [Glass 8+8 MP4](web/media/animations/wavelet_lod_glass.mp4) · 928.0 KB · 5 LODs · 192 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 8.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/wavelet_render.png)<br>26.34 ms render · 0.90 s compress · ~984 MFLOP est. | ![difference](report/figures/algorithms/wavelet_diff.png)<br>26.34 ms render · 0.90 s compress · ~984 MFLOP est. | ![LOD map](report/figures/algorithms/wavelet_lodmap.png)<br>23.62 ms render · 0.90 s compress · ~984 MFLOP est. |![glass](report/figures/algorithms/wavelet_glass.png)<br>124.11 ms render · 0.90 s compress · ~3.89 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/wavelet_lod0.png)<br>~12.60 ms render · 0.90 s compress · ~470 MFLOP est. | ![LOD 0 difference](report/figures/lod/wavelet_lod0_diff.png)<br>5.27 ms render · 0.90 s compress · ~470 MFLOP est. | ![LOD 0 glass](report/figures/lod/wavelet_lod0_glass.png)<br>82.72 ms render · 0.90 s compress · ~3.19 GFLOP est. | 0.045630 | 0.125656 | 84.26 | 0.6925 |
| 1 | ![LOD 1 basic](report/figures/lod/wavelet_lod1.png)<br>~16.03 ms render · 0.90 s compress · ~599 MFLOP est. | ![LOD 1 difference](report/figures/lod/wavelet_lod1_diff.png)<br>7.94 ms render · 0.90 s compress · ~599 MFLOP est. | ![LOD 1 glass](report/figures/lod/wavelet_lod1_glass.png)<br>124.52 ms render · 0.90 s compress · ~3.18 GFLOP est. | 0.020148 | 0.057681 | 78.36 | 0.8159 |
| 2 | ![LOD 2 basic](report/figures/lod/wavelet_lod2.png)<br>~19.47 ms render · 0.90 s compress · ~727 MFLOP est. | ![LOD 2 difference](report/figures/lod/wavelet_lod2_diff.png)<br>13.19 ms render · 0.90 s compress · ~727 MFLOP est. | ![LOD 2 glass](report/figures/lod/wavelet_lod2_glass.png)<br>169.73 ms render · 0.90 s compress · ~3.39 GFLOP est. | 0.008496 | 0.025702 | 67.76 | 0.9253 |
| 3 | ![LOD 3 basic](report/figures/lod/wavelet_lod3.png)<br>~22.90 ms render · 0.90 s compress · ~855 MFLOP est. | ![LOD 3 difference](report/figures/lod/wavelet_lod3_diff.png)<br>18.03 ms render · 0.90 s compress · ~855 MFLOP est. | ![LOD 3 glass](report/figures/lod/wavelet_lod3_glass.png)<br>168.36 ms render · 0.90 s compress · ~3.61 GFLOP est. | 0.003024 | 0.009479 | 42.10 | 0.9745 |
| 4 | ![LOD 4 basic](report/figures/lod/wavelet_lod4.png)<br>26.34 ms render · 0.90 s compress · ~984 MFLOP est. | ![LOD 4 difference](report/figures/algorithms/wavelet_diff.png)<br>26.34 ms render · 0.90 s compress · ~984 MFLOP est. | ![LOD 4 glass](report/figures/algorithms/wavelet_glass.png)<br>124.11 ms render · 0.90 s compress · ~3.89 GFLOP est. | 0.001057 | 0.006452 | 5.35 | 0.9907 |

### `recursive` — Recursive parent-predicted octree

Core payload **3573.2 KB** (2.29× vs grid) · surface RMS **0.001164** · surface max **0.006015** · normal mean **10.75°** · IoU **0.9887** · compression time **6.40 s** · **5 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/recursive_lod.mp4) · 105.7 KB · [Glass 8+8 MP4](web/media/animations/recursive_lod_glass.mp4) · 537.6 KB · 5 LODs · 192 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 8.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/recursive_render.png)<br>61.80 ms render · 6.40 s compress · ~589 MFLOP est. | ![difference](report/figures/algorithms/recursive_diff.png)<br>61.80 ms render · 6.40 s compress · ~589 MFLOP est. | ![LOD map](report/figures/algorithms/recursive_lodmap.png)<br>59.69 ms render · 6.40 s compress · ~566 MFLOP est. |![glass](report/figures/algorithms/recursive_glass.png)<br>387.09 ms render · 6.40 s compress · ~1.87 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/recursive_lod0.png)<br>~42.76 ms render · 6.40 s compress · ~407 MFLOP est. | ![LOD 0 difference](report/figures/lod/recursive_lod0_diff.png)<br>9.56 ms render · 6.40 s compress · ~407 MFLOP est. | ![LOD 0 glass](report/figures/lod/recursive_lod0_glass.png)<br>58.51 ms render · 6.40 s compress · ~2.08 GFLOP est. | 0.028705 | 0.123166 | 42.60 | 0.6900 |
| 1 | ![LOD 1 basic](report/figures/lod/recursive_lod1.png)<br>~49.10 ms render · 6.40 s compress · ~468 MFLOP est. | ![LOD 1 difference](report/figures/lod/recursive_lod1_diff.png)<br>23.00 ms render · 6.40 s compress · ~468 MFLOP est. | ![LOD 1 glass](report/figures/lod/recursive_lod1_glass.png)<br>142.09 ms render · 6.40 s compress · ~2.01 GFLOP est. | 0.019980 | 0.078948 | 34.67 | 0.8350 |
| 2 | ![LOD 2 basic](report/figures/lod/recursive_lod2.png)<br>~52.28 ms render · 6.40 s compress · ~498 MFLOP est. | ![LOD 2 difference](report/figures/lod/recursive_lod2_diff.png)<br>32.25 ms render · 6.40 s compress · ~498 MFLOP est. | ![LOD 2 glass](report/figures/lod/recursive_lod2_glass.png)<br>196.52 ms render · 6.40 s compress · ~1.87 GFLOP est. | 0.009395 | 0.037253 | 25.26 | 0.9217 |
| 3 | ![LOD 3 basic](report/figures/lod/recursive_lod3.png)<br>~58.63 ms render · 6.40 s compress · ~559 MFLOP est. | ![LOD 3 difference](report/figures/lod/recursive_lod3_diff.png)<br>57.96 ms render · 6.40 s compress · ~559 MFLOP est. | ![LOD 3 glass](report/figures/lod/recursive_lod3_glass.png)<br>362.90 ms render · 6.40 s compress · ~1.88 GFLOP est. | 0.001347 | 0.006691 | 11.19 | 0.9870 |
| 4 | ![LOD 4 basic](report/figures/lod/recursive_lod4.png)<br>61.80 ms render · 6.40 s compress · ~589 MFLOP est. | ![LOD 4 difference](report/figures/algorithms/recursive_diff.png)<br>61.80 ms render · 6.40 s compress · ~589 MFLOP est. | ![LOD 4 glass](report/figures/algorithms/recursive_glass.png)<br>387.09 ms render · 6.40 s compress · ~1.87 GFLOP est. | 0.001164 | 0.006015 | 10.75 | 0.9887 |

### `self_optimizing` — Self-optimizing function discovery

Core payload **4070.8 KB** (2.01× vs grid) · surface RMS **0.000922** · surface max **0.006015** · normal mean **8.69°** · IoU **0.9930** · compression time **10.10 s** · **5 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/self_optimizing_lod.mp4) · 116.9 KB · [Glass 8+8 MP4](web/media/animations/self_optimizing_lod_glass.mp4) · 581.1 KB · 5 LODs · 192 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 8.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/self_optimizing_render.png)<br>133.49 ms render · 10.10 s compress · ~986 MFLOP est. | ![difference](report/figures/algorithms/self_optimizing_diff.png)<br>133.49 ms render · 10.10 s compress · ~986 MFLOP est. | ![LOD map](report/figures/algorithms/self_optimizing_lodmap.png)<br>131.29 ms render · 10.10 s compress · ~912 MFLOP est. |![glass](report/figures/algorithms/self_optimizing_glass.png)<br>584.23 ms render · 10.10 s compress · ~2.58 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/self_optimizing_lod0.png)<br>~52.91 ms render · 10.10 s compress · ~391 MFLOP est. | ![LOD 0 difference](report/figures/lod/self_optimizing_lod0_diff.png)<br>19.73 ms render · 10.10 s compress · ~391 MFLOP est. | ![LOD 0 glass](report/figures/lod/self_optimizing_lod0_glass.png)<br>77.73 ms render · 10.10 s compress · ~2.64 GFLOP est. | 0.028705 | 0.123166 | 42.60 | 0.6900 |
| 1 | ![LOD 1 basic](report/figures/lod/self_optimizing_lod1.png)<br>~79.77 ms render · 10.10 s compress · ~589 MFLOP est. | ![LOD 1 difference](report/figures/lod/self_optimizing_lod1_diff.png)<br>58.26 ms render · 10.10 s compress · ~589 MFLOP est. | ![LOD 1 glass](report/figures/lod/self_optimizing_lod1_glass.png)<br>216.89 ms render · 10.10 s compress · ~2.84 GFLOP est. | 0.020470 | 0.081950 | 35.20 | 0.8284 |
| 2 | ![LOD 2 basic](report/figures/lod/self_optimizing_lod2.png)<br>~93.20 ms render · 10.10 s compress · ~689 MFLOP est. | ![LOD 2 difference](report/figures/lod/self_optimizing_lod2_diff.png)<br>86.22 ms render · 10.10 s compress · ~689 MFLOP est. | ![LOD 2 glass](report/figures/lod/self_optimizing_lod2_glass.png)<br>327.20 ms render · 10.10 s compress · ~2.59 GFLOP est. | 0.009644 | 0.040619 | 25.91 | 0.9203 |
| 3 | ![LOD 3 basic](report/figures/lod/self_optimizing_lod3.png)<br>~120.06 ms render · 10.10 s compress · ~887 MFLOP est. | ![LOD 3 difference](report/figures/lod/self_optimizing_lod3_diff.png)<br>142.89 ms render · 10.10 s compress · ~887 MFLOP est. | ![LOD 3 glass](report/figures/lod/self_optimizing_lod3_glass.png)<br>560.04 ms render · 10.10 s compress · ~2.56 GFLOP est. | 0.001253 | 0.007417 | 10.36 | 0.9891 |
| 4 | ![LOD 4 basic](report/figures/lod/self_optimizing_lod4.png)<br>133.49 ms render · 10.10 s compress · ~986 MFLOP est. | ![LOD 4 difference](report/figures/algorithms/self_optimizing_diff.png)<br>133.49 ms render · 10.10 s compress · ~986 MFLOP est. | ![LOD 4 glass](report/figures/algorithms/self_optimizing_glass.png)<br>584.23 ms render · 10.10 s compress · ~2.58 GFLOP est. | 0.000922 | 0.006015 | 8.69 | 0.9930 |

### `symbol` — Learned symbol dictionary

Core payload **650.9 KB** (12.58× vs grid) · surface RMS **0.001540** · surface max **0.008353** · normal mean **9.87°** · IoU **0.9870** · compression time **5.20 s** · **5 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/symbol_lod.mp4) · 70.2 KB · [Glass 8+8 MP4](web/media/animations/symbol_lod_glass.mp4) · 297.3 KB · 5 LODs · 192 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 8.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/symbol_render.png)<br>150.84 ms render · 5.20 s compress · ~658 MFLOP est. | ![difference](report/figures/algorithms/symbol_diff.png)<br>150.84 ms render · 5.20 s compress · ~658 MFLOP est. | ![LOD map](report/figures/algorithms/symbol_lodmap.png)<br>147.65 ms render · 5.20 s compress · ~519 MFLOP est. |![glass](report/figures/algorithms/symbol_glass.png)<br>397.09 ms render · 5.20 s compress · ~1.41 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/symbol_lod0.png)<br>~15.11 ms render · 5.20 s compress · ~66 MFLOP est. | ![LOD 0 difference](report/figures/lod/symbol_lod0_diff.png)<br>9.07 ms render · 5.20 s compress · ~66 MFLOP est. | ![LOD 0 glass](report/figures/lod/symbol_lod0_glass.png)<br>28.54 ms render · 5.20 s compress · ~784 MFLOP est. | 0.009053 | 0.039097 | 18.90 | 0.9167 |
| 1 | ![LOD 1 basic](report/figures/lod/symbol_lod1.png)<br>~96.55 ms render · 5.20 s compress · ~421 MFLOP est. | ![LOD 1 difference](report/figures/lod/symbol_lod1_diff.png)<br>122.89 ms render · 5.20 s compress · ~421 MFLOP est. | ![LOD 1 glass](report/figures/lod/symbol_lod1_glass.png)<br>274.23 ms render · 5.20 s compress · ~1.18 GFLOP est. | 0.003701 | 0.020017 | 13.44 | 0.9685 |
| 2 | ![LOD 2 basic](report/figures/lod/symbol_lod2.png)<br>~123.70 ms render · 5.20 s compress · ~540 MFLOP est. | ![LOD 2 difference](report/figures/lod/symbol_lod2_diff.png)<br>155.60 ms render · 5.20 s compress · ~540 MFLOP est. | ![LOD 2 glass](report/figures/lod/symbol_lod2_glass.png)<br>390.22 ms render · 5.20 s compress · ~1.29 GFLOP est. | 0.001653 | 0.008353 | 10.12 | 0.9851 |
| 3 | ![LOD 3 basic](report/figures/lod/symbol_lod3.png)<br>~150.84 ms render · 5.20 s compress · ~658 MFLOP est. | ![LOD 3 difference](report/figures/lod/symbol_lod3_diff.png)<br>148.52 ms render · 5.20 s compress · ~658 MFLOP est. | ![LOD 3 glass](report/figures/lod/symbol_lod3_glass.png)<br>397.74 ms render · 5.20 s compress · ~1.41 GFLOP est. | 0.001540 | 0.008353 | 9.87 | 0.9870 |
| 4 | ![LOD 4 basic](report/figures/lod/symbol_lod4.png)<br>150.84 ms render · 5.20 s compress · ~658 MFLOP est. | ![LOD 4 difference](report/figures/algorithms/symbol_diff.png)<br>150.84 ms render · 5.20 s compress · ~658 MFLOP est. | ![LOD 4 glass](report/figures/algorithms/symbol_glass.png)<br>397.09 ms render · 5.20 s compress · ~1.41 GFLOP est. | 0.001540 | 0.008353 | 9.87 | 0.9870 |

### `analytical` — Analytical CSG expression graph

Core payload **2.5 KB** (3294.82× vs grid) · surface RMS **0.028705** · surface max **0.123166** · normal mean **42.60°** · IoU **0.6900** · compression time **0.72 s** · **1 exported LOD**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/analytical_lod.mp4) · 22.8 KB · [Glass 8+8 MP4](web/media/animations/analytical_lod_glass.mp4) · 30.5 KB · 1 LOD · 24 frames · 480×360 @ 24 fps · single LOD · static 1 s clip

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/analytical_render.png)<br>10.21 ms render · 0.72 s compress · ~376 MFLOP est. | ![difference](report/figures/algorithms/analytical_diff.png)<br>10.21 ms render · 0.72 s compress · ~376 MFLOP est. | ![LOD map](report/figures/algorithms/analytical_lodmap.png)<br>7.58 ms render · 0.72 s compress · ~376 MFLOP est. |![glass](report/figures/algorithms/analytical_glass.png)<br>51.85 ms render · 0.72 s compress · ~1.48 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/analytical_lod0.png)<br>10.21 ms render · 0.72 s compress · ~376 MFLOP est. | ![LOD 0 difference](report/figures/algorithms/analytical_diff.png)<br>10.21 ms render · 0.72 s compress · ~376 MFLOP est. | ![LOD 0 glass](report/figures/algorithms/analytical_glass.png)<br>51.85 ms render · 0.72 s compress · ~1.48 GFLOP est. | 0.028705 | 0.123166 | 42.60 | 0.6900 |

### `hybrid` — Analytical base + adaptive trilinear residuals

Core payload **6753.2 KB** (1.21× vs grid) · surface RMS **0.001511** · surface max **0.013071** · normal mean **9.13°** · IoU **0.9898** · compression time **1.01 s** · **5 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/hybrid_lod.mp4) · 101.7 KB · [Glass 8+8 MP4](web/media/animations/hybrid_lod_glass.mp4) · 583.7 KB · 5 LODs · 192 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 8.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/hybrid_render.png)<br>12.12 ms render · 1.01 s compress · ~452 MFLOP est. | ![difference](report/figures/algorithms/hybrid_diff.png)<br>12.12 ms render · 1.01 s compress · ~452 MFLOP est. | ![LOD map](report/figures/algorithms/hybrid_lodmap.png)<br>9.18 ms render · 1.01 s compress · ~403 MFLOP est. |![glass](report/figures/algorithms/hybrid_glass.png)<br>94.14 ms render · 1.01 s compress · ~1.70 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/hybrid_lod0.png)<br>~9.37 ms render · 1.01 s compress · ~350 MFLOP est. | ![LOD 0 difference](report/figures/lod/hybrid_lod0_diff.png)<br>9.66 ms render · 1.01 s compress · ~350 MFLOP est. | ![LOD 0 glass](report/figures/lod/hybrid_lod0_glass.png)<br>65.81 ms render · 1.01 s compress · ~1.78 GFLOP est. | 0.028705 | 0.123166 | 42.60 | 0.6900 |
| 1 | ![LOD 1 basic](report/figures/lod/hybrid_lod1.png)<br>~9.90 ms render · 1.01 s compress · ~370 MFLOP est. | ![LOD 1 difference](report/figures/lod/hybrid_lod1_diff.png)<br>9.40 ms render · 1.01 s compress · ~370 MFLOP est. | ![LOD 1 glass](report/figures/lod/hybrid_lod1_glass.png)<br>80.15 ms render · 1.01 s compress · ~1.65 GFLOP est. | 0.022375 | 0.092747 | 35.90 | 0.8026 |
| 2 | ![LOD 2 basic](report/figures/lod/hybrid_lod2.png)<br>~10.15 ms render · 1.01 s compress · ~379 MFLOP est. | ![LOD 2 difference](report/figures/lod/hybrid_lod2_diff.png)<br>9.01 ms render · 1.01 s compress · ~379 MFLOP est. | ![LOD 2 glass](report/figures/lod/hybrid_lod2_glass.png)<br>84.04 ms render · 1.01 s compress · ~1.63 GFLOP est. | 0.012158 | 0.062120 | 25.25 | 0.8990 |
| 3 | ![LOD 3 basic](report/figures/lod/hybrid_lod3.png)<br>~10.66 ms render · 1.01 s compress · ~398 MFLOP est. | ![LOD 3 difference](report/figures/lod/hybrid_lod3_diff.png)<br>8.96 ms render · 1.01 s compress · ~398 MFLOP est. | ![LOD 3 glass](report/figures/lod/hybrid_lod3_glass.png)<br>89.99 ms render · 1.01 s compress · ~1.64 GFLOP est. | 0.004824 | 0.028934 | 15.60 | 0.9654 |
| 4 | ![LOD 4 basic](report/figures/lod/hybrid_lod4.png)<br>12.12 ms render · 1.01 s compress · ~452 MFLOP est. | ![LOD 4 difference](report/figures/algorithms/hybrid_diff.png)<br>12.12 ms render · 1.01 s compress · ~452 MFLOP est. | ![LOD 4 glass](report/figures/algorithms/hybrid_glass.png)<br>94.14 ms render · 1.01 s compress · ~1.70 GFLOP est. | 0.001511 | 0.013071 | 9.13 | 0.9898 |

### `predictive` — Predictive block vector coding

Core payload **3256.6 KB** (2.52× vs grid) · surface RMS **0.000300** · surface max **0.004590** · normal mean **4.47°** · IoU **0.9999** · compression time **3.35 s** · **2 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/predictive_lod.mp4) · 27.7 KB · [Glass 8+8 MP4](web/media/animations/predictive_lod_glass.mp4) · 88.1 KB · 2 LODs · 48 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 2.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/predictive_render.png)<br>4.64 ms render · 3.35 s compress · ~150 MFLOP est. | ![difference](report/figures/algorithms/predictive_diff.png)<br>4.64 ms render · 3.35 s compress · ~150 MFLOP est. | ![LOD map](report/figures/algorithms/predictive_lodmap.png)<br>1.69 ms render · 3.35 s compress · ~150 MFLOP est. |![glass](report/figures/algorithms/predictive_glass.png)<br>15.61 ms render · 3.35 s compress · ~590 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/predictive_lod0.png)<br>~4.64 ms render · 3.35 s compress · ~150 MFLOP est. | ![LOD 0 difference](report/figures/lod/predictive_lod0_diff.png)<br>2.05 ms render · 3.35 s compress · ~150 MFLOP est. | ![LOD 0 glass](report/figures/lod/predictive_lod0_glass.png)<br>16.55 ms render · 3.35 s compress · ~590 MFLOP est. | 0.000681 | 0.007760 | 6.18 | 0.9973 |
| 1 | ![LOD 1 basic](report/figures/lod/predictive_lod1.png)<br>4.64 ms render · 3.35 s compress · ~150 MFLOP est. | ![LOD 1 difference](report/figures/algorithms/predictive_diff.png)<br>4.64 ms render · 3.35 s compress · ~150 MFLOP est. | ![LOD 1 glass](report/figures/algorithms/predictive_glass.png)<br>15.61 ms render · 3.35 s compress · ~590 MFLOP est. | 0.000300 | 0.004590 | 4.47 | 0.9999 |

### `block_transform` — Block transform (DCT / Haar / lifting)

Core payload **505.4 KB** (16.21× vs grid) · surface RMS **0.000526** · surface max **0.005066** · normal mean **6.08°** · IoU **0.9964** · compression time **3.45 s** · **3 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/block_transform_lod.mp4) · 35.5 KB · [Glass 8+8 MP4](web/media/animations/block_transform_lod_glass.mp4) · 185.5 KB · 3 LODs · 96 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 4.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/block_transform_render.png)<br>4.57 ms render · 3.45 s compress · ~150 MFLOP est. | ![difference](report/figures/algorithms/block_transform_diff.png)<br>4.57 ms render · 3.45 s compress · ~150 MFLOP est. | ![LOD map](report/figures/algorithms/block_transform_lodmap.png)<br>1.98 ms render · 3.45 s compress · ~150 MFLOP est. |![glass](report/figures/algorithms/block_transform_glass.png)<br>15.77 ms render · 3.45 s compress · ~590 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/block_transform_lod0.png)<br>~4.57 ms render · 3.45 s compress · ~150 MFLOP est. | ![LOD 0 difference](report/figures/lod/block_transform_lod0_diff.png)<br>1.96 ms render · 3.45 s compress · ~150 MFLOP est. | ![LOD 0 glass](report/figures/lod/block_transform_lod0_glass.png)<br>17.81 ms render · 3.45 s compress · ~589 MFLOP est. | 0.001764 | 0.014185 | 11.91 | 0.9851 |
| 1 | ![LOD 1 basic](report/figures/lod/block_transform_lod1.png)<br>~4.57 ms render · 3.45 s compress · ~150 MFLOP est. | ![LOD 1 difference](report/figures/lod/block_transform_lod1_diff.png)<br>2.16 ms render · 3.45 s compress · ~150 MFLOP est. | ![LOD 1 glass](report/figures/lod/block_transform_lod1_glass.png)<br>16.27 ms render · 3.45 s compress · ~590 MFLOP est. | 0.000661 | 0.005341 | 6.70 | 0.9956 |
| 2 | ![LOD 2 basic](report/figures/lod/block_transform_lod2.png)<br>4.57 ms render · 3.45 s compress · ~150 MFLOP est. | ![LOD 2 difference](report/figures/algorithms/block_transform_diff.png)<br>4.57 ms render · 3.45 s compress · ~150 MFLOP est. | ![LOD 2 glass](report/figures/algorithms/block_transform_glass.png)<br>15.77 ms render · 3.45 s compress · ~590 MFLOP est. | 0.000526 | 0.005066 | 6.08 | 0.9964 |

### `gpu_texture` — Direct BC4 texture

Core payload **1025.1 KB** (7.99× vs grid) · surface RMS **0.000740** · surface max **0.004749** · normal mean **9.27°** · IoU **0.9942** · compression time **1.00 s** · **1 exported LOD**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/gpu_texture_lod.mp4) · 23.0 KB · [Glass 8+8 MP4](web/media/animations/gpu_texture_lod_glass.mp4) · 30.9 KB · 1 LOD · 24 frames · 480×360 @ 24 fps · single LOD · static 1 s clip

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/gpu_texture_render.png)<br>6.25 ms render · 1.00 s compress · ~425 MFLOP est. | ![difference](report/figures/algorithms/gpu_texture_diff.png)<br>6.25 ms render · 1.00 s compress · ~425 MFLOP est. | ![LOD map](report/figures/algorithms/gpu_texture_lodmap.png)<br>3.58 ms render · 1.00 s compress · ~425 MFLOP est. |![glass](report/figures/algorithms/gpu_texture_glass.png)<br>30.65 ms render · 1.00 s compress · ~1.68 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/gpu_texture_lod0.png)<br>6.25 ms render · 1.00 s compress · ~425 MFLOP est. | ![LOD 0 difference](report/figures/algorithms/gpu_texture_diff.png)<br>6.25 ms render · 1.00 s compress · ~425 MFLOP est. | ![LOD 0 glass](report/figures/algorithms/gpu_texture_glass.png)<br>30.65 ms render · 1.00 s compress · ~1.68 GFLOP est. | 0.000740 | 0.004749 | 9.27 | 0.9942 |

### `lifting_wavelet` — CDF lifting wavelets

Core payload **584.2 KB** (14.02× vs grid) · surface RMS **0.000670** · surface max **0.005465** · normal mean **6.78°** · IoU **0.9955** · compression time **6.57 s** · **3 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/lifting_wavelet_lod.mp4) · 40.9 KB · [Glass 8+8 MP4](web/media/animations/lifting_wavelet_lod_glass.mp4) · 214.9 KB · 3 LODs · 96 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 4.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/lifting_wavelet_render.png)<br>4.41 ms render · 6.57 s compress · ~150 MFLOP est. | ![difference](report/figures/algorithms/lifting_wavelet_diff.png)<br>4.41 ms render · 6.57 s compress · ~150 MFLOP est. | ![LOD map](report/figures/algorithms/lifting_wavelet_lodmap.png)<br>2.09 ms render · 6.57 s compress · ~150 MFLOP est. |![glass](report/figures/algorithms/lifting_wavelet_glass.png)<br>16.05 ms render · 6.57 s compress · ~589 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/lifting_wavelet_lod0.png)<br>~4.41 ms render · 6.57 s compress · ~150 MFLOP est. | ![LOD 0 difference](report/figures/lod/lifting_wavelet_lod0_diff.png)<br>2.01 ms render · 6.57 s compress · ~150 MFLOP est. | ![LOD 0 glass](report/figures/lod/lifting_wavelet_lod0_glass.png)<br>19.11 ms render · 6.57 s compress · ~593 MFLOP est. | 0.003090 | 0.022349 | 15.74 | 0.9733 |
| 1 | ![LOD 1 basic](report/figures/lod/lifting_wavelet_lod1.png)<br>~4.41 ms render · 6.57 s compress · ~150 MFLOP est. | ![LOD 1 difference](report/figures/lod/lifting_wavelet_lod1_diff.png)<br>1.94 ms render · 6.57 s compress · ~150 MFLOP est. | ![LOD 1 glass](report/figures/lod/lifting_wavelet_lod1_glass.png)<br>16.33 ms render · 6.57 s compress · ~589 MFLOP est. | 0.000913 | 0.006649 | 7.80 | 0.9927 |
| 2 | ![LOD 2 basic](report/figures/lod/lifting_wavelet_lod2.png)<br>4.41 ms render · 6.57 s compress · ~150 MFLOP est. | ![LOD 2 difference](report/figures/algorithms/lifting_wavelet_diff.png)<br>4.41 ms render · 6.57 s compress · ~150 MFLOP est. | ![LOD 2 glass](report/figures/algorithms/lifting_wavelet_glass.png)<br>16.05 ms render · 6.57 s compress · ~589 MFLOP est. | 0.000670 | 0.005465 | 6.78 | 0.9955 |

### `tensor_train` — Tensor-train low-rank blocks

Core payload **579.7 KB** (14.13× vs grid) · surface RMS **0.000430** · surface max **0.005133** · normal mean **5.44°** · IoU **0.9984** · compression time **0.73 s** · **2 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/tensor_train_lod.mp4) · 37.0 KB · [Glass 8+8 MP4](web/media/animations/tensor_train_lod_glass.mp4) · 141.5 KB · 2 LODs · 48 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 2.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/tensor_train_render.png)<br>4.61 ms render · 0.73 s compress · ~150 MFLOP est. | ![difference](report/figures/algorithms/tensor_train_diff.png)<br>4.61 ms render · 0.73 s compress · ~150 MFLOP est. | ![LOD map](report/figures/algorithms/tensor_train_lodmap.png)<br>2.09 ms render · 0.73 s compress · ~150 MFLOP est. |![glass](report/figures/algorithms/tensor_train_glass.png)<br>16.17 ms render · 0.73 s compress · ~590 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/tensor_train_lod0.png)<br>~4.61 ms render · 0.73 s compress · ~150 MFLOP est. | ![LOD 0 difference](report/figures/lod/tensor_train_lod0_diff.png)<br>2.13 ms render · 0.73 s compress · ~150 MFLOP est. | ![LOD 0 glass](report/figures/lod/tensor_train_lod0_glass.png)<br>20.51 ms render · 0.73 s compress · ~588 MFLOP est. | 0.004590 | 0.026985 | 15.81 | 0.9661 |
| 1 | ![LOD 1 basic](report/figures/lod/tensor_train_lod1.png)<br>4.61 ms render · 0.73 s compress · ~150 MFLOP est. | ![LOD 1 difference](report/figures/algorithms/tensor_train_diff.png)<br>4.61 ms render · 0.73 s compress · ~150 MFLOP est. | ![LOD 1 glass](report/figures/algorithms/tensor_train_glass.png)<br>16.17 ms render · 0.73 s compress · ~590 MFLOP est. | 0.000430 | 0.005133 | 5.44 | 0.9984 |

### `adaptive` — Adaptive 2.0 calibrated multi-objective hierarchy

Core payload **596.4 KB** (13.74× vs grid) · surface RMS **0.001735** · surface max **0.009043** · normal mean **8.81°** · IoU **0.9826** · compression time **10.62 s** · **5 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/adaptive_lod.mp4) · 105.8 KB · [Glass 8+8 MP4](web/media/animations/adaptive_lod_glass.mp4) · 424.4 KB · 5 LODs · 192 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 8.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/adaptive_render.png)<br>67.64 ms render · 10.62 s compress · ~644 MFLOP est. | ![difference](report/figures/algorithms/adaptive_diff.png)<br>67.64 ms render · 10.62 s compress · ~644 MFLOP est. | ![LOD map](report/figures/algorithms/adaptive_lodmap.png)<br>64.92 ms render · 10.62 s compress · ~579 MFLOP est. |![glass](report/figures/algorithms/adaptive_glass.png)<br>177.66 ms render · 10.62 s compress · ~1.32 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/adaptive_lod0.png)<br>~20.51 ms render · 10.62 s compress · ~195 MFLOP est. | ![LOD 0 difference](report/figures/lod/adaptive_lod0_diff.png)<br>26.71 ms render · 10.62 s compress · ~195 MFLOP est. | ![LOD 0 glass](report/figures/lod/adaptive_lod0_glass.png)<br>90.69 ms render · 10.62 s compress · ~965 MFLOP est. | 0.028705 | 0.123166 | 42.60 | 0.6900 |
| 1 | ![LOD 1 basic](report/figures/lod/adaptive_lod1.png)<br>~39.37 ms render · 10.62 s compress · ~375 MFLOP est. | ![LOD 1 difference](report/figures/lod/adaptive_lod1_diff.png)<br>57.18 ms render · 10.62 s compress · ~375 MFLOP est. | ![LOD 1 glass](report/figures/lod/adaptive_lod1_glass.png)<br>179.31 ms render · 10.62 s compress · ~1.14 GFLOP est. | 0.027107 | 0.123166 | 39.38 | 0.7323 |
| 2 | ![LOD 2 basic](report/figures/lod/adaptive_lod2.png)<br>~48.79 ms render · 10.62 s compress · ~464 MFLOP est. | ![LOD 2 difference](report/figures/lod/adaptive_lod2_diff.png)<br>62.66 ms render · 10.62 s compress · ~464 MFLOP est. | ![LOD 2 glass](report/figures/lod/adaptive_lod2_glass.png)<br>203.00 ms render · 10.62 s compress · ~1.16 GFLOP est. | 0.010811 | 0.066195 | 19.45 | 0.9186 |
| 3 | ![LOD 3 basic](report/figures/lod/adaptive_lod3.png)<br>~58.22 ms render · 10.62 s compress · ~554 MFLOP est. | ![LOD 3 difference](report/figures/lod/adaptive_lod3_diff.png)<br>65.33 ms render · 10.62 s compress · ~554 MFLOP est. | ![LOD 3 glass](report/figures/lod/adaptive_lod3_glass.png)<br>177.06 ms render · 10.62 s compress · ~1.23 GFLOP est. | 0.002019 | 0.018437 | 9.53 | 0.9788 |
| 4 | ![LOD 4 basic](report/figures/lod/adaptive_lod4.png)<br>67.64 ms render · 10.62 s compress · ~644 MFLOP est. | ![LOD 4 difference](report/figures/algorithms/adaptive_diff.png)<br>67.64 ms render · 10.62 s compress · ~644 MFLOP est. | ![LOD 4 glass](report/figures/algorithms/adaptive_glass.png)<br>177.66 ms render · 10.62 s compress · ~1.32 GFLOP est. | 0.001735 | 0.009043 | 8.81 | 0.9826 |

### `neural_evolutionary` — Neural-evolutionary analytical hierarchy

Core payload **471.6 KB** (17.37× vs grid) · surface RMS **0.001121** · surface max **0.009030** · normal mean **9.45°** · IoU **0.9910** · compression time **0.68 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_evolutionary_lod.mp4) · 135.5 KB · [Glass 8+8 MP4](web/media/animations/neural_evolutionary_lod_glass.mp4) · 785.1 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_evolutionary_render.png)<br>631.91 ms render · 0.68 s compress · ~1.52 GFLOP est. | ![difference](report/figures/algorithms/neural_evolutionary_diff.png)<br>631.91 ms render · 0.68 s compress · ~1.52 GFLOP est. | ![LOD map](report/figures/algorithms/neural_evolutionary_lodmap.png)<br>629.77 ms render · 0.68 s compress · ~1.33 GFLOP est. |![glass](report/figures/algorithms/neural_evolutionary_glass.png)<br>1649.76 ms render · 0.68 s compress · ~2.94 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_evolutionary_lod0.png)<br>~84.70 ms render · 0.68 s compress · ~204 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_evolutionary_lod0_diff.png)<br>29.00 ms render · 0.68 s compress · ~204 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_evolutionary_lod0_glass.png)<br>89.14 ms render · 0.68 s compress · ~1.24 GFLOP est. | 0.103794 | 0.345392 | 58.41 | 0.3232 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_evolutionary_lod1.png)<br>~194.14 ms render · 0.68 s compress · ~467 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_evolutionary_lod1_diff.png)<br>105.47 ms render · 0.68 s compress · ~467 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_evolutionary_lod1_glass.png)<br>346.76 ms render · 0.68 s compress · ~2.35 GFLOP est. | 0.061179 | 0.345392 | 56.04 | 0.4311 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_evolutionary_lod2.png)<br>~303.59 ms render · 0.68 s compress · ~730 MFLOP est. | ![LOD 2 difference](report/figures/lod/neural_evolutionary_lod2_diff.png)<br>234.00 ms render · 0.68 s compress · ~730 MFLOP est. | ![LOD 2 glass](report/figures/lod/neural_evolutionary_lod2_glass.png)<br>693.02 ms render · 0.68 s compress · ~2.59 GFLOP est. | 0.010099 | 0.122124 | 34.37 | 0.8181 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_evolutionary_lod3.png)<br>~413.03 ms render · 0.68 s compress · ~993 MFLOP est. | ![LOD 3 difference](report/figures/lod/neural_evolutionary_lod3_diff.png)<br>370.75 ms render · 0.68 s compress · ~993 MFLOP est. | ![LOD 3 glass](report/figures/lod/neural_evolutionary_lod3_glass.png)<br>1076.33 ms render · 0.68 s compress · ~2.66 GFLOP est. | 0.004349 | 0.071458 | 18.24 | 0.9546 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_evolutionary_lod4.png)<br>~522.47 ms render · 0.68 s compress · ~1.26 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_evolutionary_lod4_diff.png)<br>555.68 ms render · 0.68 s compress · ~1.26 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_evolutionary_lod4_glass.png)<br>1474.18 ms render · 0.68 s compress · ~2.72 GFLOP est. | 0.001863 | 0.035653 | 11.40 | 0.9892 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_evolutionary_lod5.png)<br>631.91 ms render · 0.68 s compress · ~1.52 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_evolutionary_diff.png)<br>631.91 ms render · 0.68 s compress · ~1.52 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_evolutionary_glass.png)<br>1649.76 ms render · 0.68 s compress · ~2.94 GFLOP est. | 0.001121 | 0.009030 | 9.45 | 0.9910 |

### `neural_lod_mimic` — Neural LOD mimic — per-octree-LOD neural SDF distillation

Core payload **345.1 KB** (23.74× vs grid) · surface RMS **0.001693** · surface max **0.008400** · normal mean **10.92°** · IoU **0.9860** · compression time **0.80 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_lod_mimic_lod.mp4) · 80.8 KB · [Glass 8+8 MP4](web/media/animations/neural_lod_mimic_lod_glass.mp4) · 445.1 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_lod_mimic_render.png)<br>657.09 ms render · 0.80 s compress · ~1.27 GFLOP est. | ![difference](report/figures/algorithms/neural_lod_mimic_diff.png)<br>657.09 ms render · 0.80 s compress · ~1.27 GFLOP est. | ![LOD map](report/figures/algorithms/neural_lod_mimic_lodmap.png)<br>655.18 ms render · 0.80 s compress · ~1.01 GFLOP est. |![glass](report/figures/algorithms/neural_lod_mimic_glass.png)<br>2063.24 ms render · 0.80 s compress · ~2.76 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_lod_mimic_lod0.png)<br>~91.66 ms render · 0.80 s compress · ~177 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_lod_mimic_lod0_diff.png)<br>46.31 ms render · 0.80 s compress · ~177 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_lod_mimic_lod0_glass.png)<br>141.83 ms render · 0.80 s compress · ~1.08 GFLOP est. | 0.025712 | 0.115519 | 29.87 | 0.7696 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_lod_mimic_lod1.png)<br>~185.90 ms render · 0.80 s compress · ~359 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_lod_mimic_lod1_diff.png)<br>85.14 ms render · 0.80 s compress · ~359 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_lod_mimic_lod1_glass.png)<br>260.28 ms render · 0.80 s compress · ~1.33 GFLOP est. | 0.025231 | 0.115519 | 29.82 | 0.7751 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_lod_mimic_lod2.png)<br>~280.13 ms render · 0.80 s compress · ~541 MFLOP est. | ![LOD 2 difference](report/figures/lod/neural_lod_mimic_lod2_diff.png)<br>214.78 ms render · 0.80 s compress · ~541 MFLOP est. | ![LOD 2 glass](report/figures/lod/neural_lod_mimic_lod2_glass.png)<br>745.86 ms render · 0.80 s compress · ~1.99 GFLOP est. | 0.011956 | 0.069269 | 26.14 | 0.8815 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_lod_mimic_lod3.png)<br>~468.61 ms render · 0.80 s compress · ~905 MFLOP est. | ![LOD 3 difference](report/figures/lod/neural_lod_mimic_lod3_diff.png)<br>578.03 ms render · 0.80 s compress · ~905 MFLOP est. | ![LOD 3 glass](report/figures/lod/neural_lod_mimic_lod3_glass.png)<br>1795.39 ms render · 0.80 s compress · ~2.41 GFLOP est. | 0.002246 | 0.013786 | 12.45 | 0.9826 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_lod_mimic_lod4.png)<br>~562.85 ms render · 0.80 s compress · ~1.09 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_lod_mimic_lod4_diff.png)<br>653.21 ms render · 0.80 s compress · ~1.09 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_lod_mimic_lod4_glass.png)<br>2056.52 ms render · 0.80 s compress · ~2.58 GFLOP est. | 0.001716 | 0.010709 | 11.02 | 0.9860 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_lod_mimic_lod5.png)<br>657.09 ms render · 0.80 s compress · ~1.27 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_lod_mimic_diff.png)<br>657.09 ms render · 0.80 s compress · ~1.27 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_lod_mimic_glass.png)<br>2063.24 ms render · 0.80 s compress · ~2.76 GFLOP est. | 0.001693 | 0.008400 | 10.92 | 0.9860 |

### `neural_lod_mimic_normal` — Neural LOD mimic + normal — normal-aware per-octree-LOD neural SDF distillation

Core payload **345.1 KB** (23.74× vs grid) · surface RMS **0.001486** · surface max **0.008984** · normal mean **9.79°** · IoU **0.9884** · compression time **0.85 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_lod_mimic_normal_lod.mp4) · 80.8 KB · [Glass 8+8 MP4](web/media/animations/neural_lod_mimic_normal_lod_glass.mp4) · 445.6 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_lod_mimic_normal_render.png)<br>669.89 ms render · 0.85 s compress · ~1.27 GFLOP est. | ![difference](report/figures/algorithms/neural_lod_mimic_normal_diff.png)<br>669.89 ms render · 0.85 s compress · ~1.27 GFLOP est. | ![LOD map](report/figures/algorithms/neural_lod_mimic_normal_lodmap.png)<br>666.84 ms render · 0.85 s compress · ~1.01 GFLOP est. |![glass](report/figures/algorithms/neural_lod_mimic_normal_glass.png)<br>2079.21 ms render · 0.85 s compress · ~2.77 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_lod_mimic_normal_lod0.png)<br>~93.44 ms render · 0.85 s compress · ~177 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_lod_mimic_normal_lod0_diff.png)<br>46.26 ms render · 0.85 s compress · ~177 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_lod_mimic_normal_lod0_glass.png)<br>141.41 ms render · 0.85 s compress · ~1.08 GFLOP est. | 0.025712 | 0.115519 | 29.87 | 0.7696 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_lod_mimic_normal_lod1.png)<br>~189.51 ms render · 0.85 s compress · ~360 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_lod_mimic_normal_lod1_diff.png)<br>84.69 ms render · 0.85 s compress · ~360 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_lod_mimic_normal_lod1_glass.png)<br>260.02 ms render · 0.85 s compress · ~1.33 GFLOP est. | 0.025231 | 0.115519 | 29.82 | 0.7751 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_lod_mimic_normal_lod2.png)<br>~285.59 ms render · 0.85 s compress · ~542 MFLOP est. | ![LOD 2 difference](report/figures/lod/neural_lod_mimic_normal_lod2_diff.png)<br>214.52 ms render · 0.85 s compress · ~542 MFLOP est. | ![LOD 2 glass](report/figures/lod/neural_lod_mimic_normal_lod2_glass.png)<br>744.13 ms render · 0.85 s compress · ~2.00 GFLOP est. | 0.011956 | 0.069269 | 26.14 | 0.8815 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_lod_mimic_normal_lod3.png)<br>~477.74 ms render · 0.85 s compress · ~907 MFLOP est. | ![LOD 3 difference](report/figures/lod/neural_lod_mimic_normal_lod3_diff.png)<br>587.75 ms render · 0.85 s compress · ~907 MFLOP est. | ![LOD 3 glass](report/figures/lod/neural_lod_mimic_normal_lod3_glass.png)<br>1812.43 ms render · 0.85 s compress · ~2.42 GFLOP est. | 0.002116 | 0.013786 | 11.79 | 0.9844 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_lod_mimic_normal_lod4.png)<br>~573.81 ms render · 0.85 s compress · ~1.09 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_lod_mimic_normal_lod4_diff.png)<br>665.84 ms render · 0.85 s compress · ~1.09 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_lod_mimic_normal_lod4_glass.png)<br>2070.03 ms render · 0.85 s compress · ~2.59 GFLOP est. | 0.001511 | 0.010709 | 9.90 | 0.9884 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_lod_mimic_normal_lod5.png)<br>669.89 ms render · 0.85 s compress · ~1.27 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_lod_mimic_normal_diff.png)<br>669.89 ms render · 0.85 s compress · ~1.27 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_lod_mimic_normal_glass.png)<br>2079.21 ms render · 0.85 s compress · ~2.77 GFLOP est. | 0.001486 | 0.008984 | 9.79 | 0.9884 |

### `neural_lod_mimic_lipschitz` — Neural LOD mimic + normal + Lipschitz — 1-Lipschitz/eikonal-constrained normal-aware per-octree-LOD neural SDF distillation

Core payload **345.1 KB** (23.74× vs grid) · surface RMS **0.004765** · surface max **0.017872** · normal mean **11.39°** · IoU **0.9552** · compression time **1.03 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_lod_mimic_lipschitz_lod.mp4) · 72.8 KB · [Glass 8+8 MP4](web/media/animations/neural_lod_mimic_lipschitz_lod_glass.mp4) · 389.6 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_lod_mimic_lipschitz_render.png)<br>695.86 ms render · 1.03 s compress · ~1.35 GFLOP est. | ![difference](report/figures/algorithms/neural_lod_mimic_lipschitz_diff.png)<br>695.86 ms render · 1.03 s compress · ~1.35 GFLOP est. | ![LOD map](report/figures/algorithms/neural_lod_mimic_lipschitz_lodmap.png)<br>693.17 ms render · 1.03 s compress · ~1.04 GFLOP est. |![glass](report/figures/algorithms/neural_lod_mimic_lipschitz_glass.png)<br>3114.02 ms render · 1.03 s compress · ~3.71 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_lod_mimic_lipschitz_lod0.png)<br>~43.75 ms render · 1.03 s compress · ~85 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_lod_mimic_lipschitz_lod0_diff.png)<br>85.75 ms render · 1.03 s compress · ~85 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_lod_mimic_lipschitz_lod0_glass.png)<br>209.47 ms render · 1.03 s compress · ~3.74 GFLOP est. | 0.020853 | 0.064079 | 31.10 | 0.7492 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_lod_mimic_lipschitz_lod1.png)<br>~152.43 ms render · 1.03 s compress · ~295 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_lod_mimic_lipschitz_lod1_diff.png)<br>159.08 ms render · 1.03 s compress · ~295 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_lod_mimic_lipschitz_lod1_glass.png)<br>396.58 ms render · 1.03 s compress · ~3.78 GFLOP est. | 0.020783 | 0.064079 | 30.97 | 0.7523 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_lod_mimic_lipschitz_lod2.png)<br>~261.12 ms render · 1.03 s compress · ~506 MFLOP est. | ![LOD 2 difference](report/figures/lod/neural_lod_mimic_lipschitz_lod2_diff.png)<br>275.31 ms render · 1.03 s compress · ~506 MFLOP est. | ![LOD 2 glass](report/figures/lod/neural_lod_mimic_lipschitz_lod2_glass.png)<br>774.35 ms render · 1.03 s compress · ~3.41 GFLOP est. | 0.013331 | 0.046778 | 23.79 | 0.8562 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_lod_mimic_lipschitz_lod3.png)<br>~478.49 ms render · 1.03 s compress · ~927 MFLOP est. | ![LOD 3 difference](report/figures/lod/neural_lod_mimic_lipschitz_lod3_diff.png)<br>597.38 ms render · 1.03 s compress · ~927 MFLOP est. | ![LOD 3 glass](report/figures/lod/neural_lod_mimic_lipschitz_lod3_glass.png)<br>2552.74 ms render · 1.03 s compress · ~3.32 GFLOP est. | 0.005026 | 0.018629 | 12.52 | 0.9527 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_lod_mimic_lipschitz_lod4.png)<br>~587.17 ms render · 1.03 s compress · ~1.14 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_lod_mimic_lipschitz_lod4_diff.png)<br>692.74 ms render · 1.03 s compress · ~1.14 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_lod_mimic_lipschitz_lod4_glass.png)<br>3089.19 ms render · 1.03 s compress · ~3.50 GFLOP est. | 0.004766 | 0.017787 | 11.39 | 0.9552 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_lod_mimic_lipschitz_lod5.png)<br>695.86 ms render · 1.03 s compress · ~1.35 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_lod_mimic_lipschitz_diff.png)<br>695.86 ms render · 1.03 s compress · ~1.35 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_lod_mimic_lipschitz_glass.png)<br>3114.02 ms render · 1.03 s compress · ~3.71 GFLOP est. | 0.004765 | 0.017872 | 11.39 | 0.9552 |

### `neural_lod_mimic_lipschitz_interp` — Interpolation-aware Neural LOD mimic + normal + Lipschitz — interpolation-optimized LOD cutoff schedule (0/2/3/4/5/6), smoothstep octree blending, coupled adjacent-LOD blend loss and four-pass endpoint/interpolation residual refit over 1-Lipschitz-constrained analytical FLDD type 14

Core payload **345.1 KB** (23.74× vs grid) · surface RMS **0.001555** · surface max **0.007987** · normal mean **9.09°** · IoU **0.9862** · compression time **1.02 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_lod_mimic_lipschitz_interp_lod.mp4) · 82.8 KB · [Glass 8+8 MP4](web/media/animations/neural_lod_mimic_lipschitz_interp_lod_glass.mp4) · 471.0 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_lod_mimic_lipschitz_interp_render.png)<br>945.75 ms render · 1.02 s compress · ~1.79 GFLOP est. | ![difference](report/figures/algorithms/neural_lod_mimic_lipschitz_interp_diff.png)<br>945.75 ms render · 1.02 s compress · ~1.79 GFLOP est. | ![LOD map](report/figures/algorithms/neural_lod_mimic_lipschitz_interp_lodmap.png)<br>943.61 ms render · 1.02 s compress · ~1.35 GFLOP est. |![glass](report/figures/algorithms/neural_lod_mimic_lipschitz_interp_glass.png)<br>3763.22 ms render · 1.02 s compress · ~4.53 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod0.png)<br>~60.97 ms render · 1.02 s compress · ~116 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod0_diff.png)<br>117.70 ms render · 1.02 s compress · ~116 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod0_glass.png)<br>267.69 ms render · 1.02 s compress · ~4.87 GFLOP est. | 0.020853 | 0.064079 | 31.10 | 0.7492 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod1.png)<br>~355.90 ms render · 1.02 s compress · ~675 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod1_diff.png)<br>367.32 ms render · 1.02 s compress · ~675 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod1_glass.png)<br>1028.35 ms render · 1.02 s compress · ~4.48 GFLOP est. | 0.011081 | 0.047077 | 22.59 | 0.8794 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod2.png)<br>~503.36 ms render · 1.02 s compress · ~955 MFLOP est. | ![LOD 2 difference](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod2_diff.png)<br>611.30 ms render · 1.02 s compress · ~955 MFLOP est. | ![LOD 2 glass](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod2_glass.png)<br>2028.43 ms render · 1.02 s compress · ~4.23 GFLOP est. | 0.004170 | 0.021646 | 14.80 | 0.9564 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod3.png)<br>~650.82 ms render · 1.02 s compress · ~1.23 GFLOP est. | ![LOD 3 difference](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod3_diff.png)<br>840.68 ms render · 1.02 s compress · ~1.23 GFLOP est. | ![LOD 3 glass](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod3_glass.png)<br>3103.75 ms render · 1.02 s compress · ~4.03 GFLOP est. | 0.001999 | 0.011435 | 10.29 | 0.9828 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod4.png)<br>~798.29 ms render · 1.02 s compress · ~1.51 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod4_diff.png)<br>943.86 ms render · 1.02 s compress · ~1.51 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod4_glass.png)<br>3744.87 ms render · 1.02 s compress · ~4.25 GFLOP est. | 0.001552 | 0.007987 | 9.09 | 0.9864 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod5.png)<br>945.75 ms render · 1.02 s compress · ~1.79 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_lod_mimic_lipschitz_interp_diff.png)<br>945.75 ms render · 1.02 s compress · ~1.79 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_lod_mimic_lipschitz_interp_glass.png)<br>3763.22 ms render · 1.02 s compress · ~4.53 GFLOP est. | 0.001555 | 0.007987 | 9.09 | 0.9862 |

### `neural_evolutionary_lod_mimic` — Neural evolutionary + NLM — evolved octree warm start + NLM multi-ellipsoid root distillation with all NLM techniques (normal-aware Lipschitz/eikonal students, conservative root, smoothstep blending, six-pass interpolation-aware refit and descriptor lip) in FLDD type 14

Core payload **472.1 KB** (17.35× vs grid) · surface RMS **0.001200** · surface max **0.007047** · normal mean **9.22°** · IoU **0.9889** · compression time **0.96 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_evolutionary_lod_mimic_lod.mp4) · 106.6 KB · [Glass 8+8 MP4](web/media/animations/neural_evolutionary_lod_mimic_lod_glass.mp4) · 647.9 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_evolutionary_lod_mimic_render.png)<br>1947.01 ms render · 0.96 s compress · ~2.20 GFLOP est. | ![difference](report/figures/algorithms/neural_evolutionary_lod_mimic_diff.png)<br>1947.01 ms render · 0.96 s compress · ~2.20 GFLOP est. | ![LOD map](report/figures/algorithms/neural_evolutionary_lod_mimic_lodmap.png)<br>1944.94 ms render · 0.96 s compress · ~1.92 GFLOP est. |![glass](report/figures/algorithms/neural_evolutionary_lod_mimic_glass.png)<br>5487.52 ms render · 0.96 s compress · ~4.71 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_evolutionary_lod_mimic_lod0.png)<br>~197.66 ms render · 0.96 s compress · ~224 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_evolutionary_lod_mimic_lod0_diff.png)<br>501.96 ms render · 0.96 s compress · ~224 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_evolutionary_lod_mimic_lod0_glass.png)<br>1003.91 ms render · 0.96 s compress · ~6.35 GFLOP est. | 0.016739 | 0.063390 | 34.00 | 0.7181 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_evolutionary_lod_mimic_lod1.png)<br>~547.53 ms render · 0.96 s compress · ~619 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_evolutionary_lod_mimic_lod1_diff.png)<br>672.59 ms render · 0.96 s compress · ~619 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_evolutionary_lod_mimic_lod1_glass.png)<br>1446.30 ms render · 0.96 s compress · ~5.53 GFLOP est. | 0.015321 | 0.065614 | 34.14 | 0.7803 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_evolutionary_lod_mimic_lod2.png)<br>~897.40 ms render · 0.96 s compress · ~1.02 GFLOP est. | ![LOD 2 difference](report/figures/lod/neural_evolutionary_lod_mimic_lod2_diff.png)<br>930.97 ms render · 0.96 s compress · ~1.02 GFLOP est. | ![LOD 2 glass](report/figures/lod/neural_evolutionary_lod_mimic_lod2_glass.png)<br>2010.66 ms render · 0.96 s compress · ~4.79 GFLOP est. | 0.008919 | 0.040475 | 25.43 | 0.8752 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_evolutionary_lod_mimic_lod3.png)<br>~1247.27 ms render · 0.96 s compress · ~1.41 GFLOP est. | ![LOD 3 difference](report/figures/lod/neural_evolutionary_lod_mimic_lod3_diff.png)<br>1312.19 ms render · 0.96 s compress · ~1.41 GFLOP est. | ![LOD 3 glass](report/figures/lod/neural_evolutionary_lod_mimic_lod3_glass.png)<br>3324.16 ms render · 0.96 s compress · ~4.57 GFLOP est. | 0.004101 | 0.022303 | 17.40 | 0.9527 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_evolutionary_lod_mimic_lod4.png)<br>~1597.14 ms render · 0.96 s compress · ~1.81 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_evolutionary_lod_mimic_lod4_diff.png)<br>1739.79 ms render · 0.96 s compress · ~1.81 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_evolutionary_lod_mimic_lod4_glass.png)<br>4722.71 ms render · 0.96 s compress · ~4.42 GFLOP est. | 0.001840 | 0.013905 | 11.12 | 0.9843 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_evolutionary_lod_mimic_lod5.png)<br>1947.01 ms render · 0.96 s compress · ~2.20 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_evolutionary_lod_mimic_diff.png)<br>1947.01 ms render · 0.96 s compress · ~2.20 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_evolutionary_lod_mimic_glass.png)<br>5487.52 ms render · 0.96 s compress · ~4.71 GFLOP est. | 0.001200 | 0.007047 | 9.22 | 0.9889 |

### `neural_evolutionary_mixed_lod_mimic` — Neural evolutionary + mixed-shape NLM — evolved octree warm start + mixed-shape LOD-0 root using all nine basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with optimized non-uniform scale and quaternion rotations + all NLM techniques in FLDD type 14

Core payload **472.8 KB** (17.33× vs grid) · surface RMS **0.001444** · surface max **0.009850** · normal mean **10.60°** · IoU **0.9878** · compression time **1.31 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_evolutionary_mixed_lod_mimic_lod.mp4) · 94.3 KB · [Glass 8+8 MP4](web/media/animations/neural_evolutionary_mixed_lod_mimic_lod_glass.mp4) · 630.9 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_evolutionary_mixed_lod_mimic_render.png)<br>2827.09 ms render · 1.31 s compress · ~1.64 GFLOP est. | ![difference](report/figures/algorithms/neural_evolutionary_mixed_lod_mimic_diff.png)<br>2827.09 ms render · 1.31 s compress · ~1.64 GFLOP est. | ![LOD map](report/figures/algorithms/neural_evolutionary_mixed_lod_mimic_lodmap.png)<br>2827.43 ms render · 1.31 s compress · ~1.43 GFLOP est. |![glass](report/figures/algorithms/neural_evolutionary_mixed_lod_mimic_glass.png)<br>9841.75 ms render · 1.31 s compress · ~3.83 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod0.png)<br>~257.13 ms render · 1.31 s compress · ~149 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod0_diff.png)<br>592.72 ms render · 1.31 s compress · ~149 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod0_glass.png)<br>1505.11 ms render · 1.31 s compress · ~4.31 GFLOP est. | 0.010202 | 0.043597 | 22.33 | 0.8875 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod1.png)<br>~771.12 ms render · 1.31 s compress · ~447 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod1_diff.png)<br>874.41 ms render · 1.31 s compress · ~447 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod1_glass.png)<br>2372.01 ms render · 1.31 s compress · ~4.32 GFLOP est. | 0.010375 | 0.043557 | 22.16 | 0.8921 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod2.png)<br>~1285.11 ms render · 1.31 s compress · ~745 MFLOP est. | ![LOD 2 difference](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod2_diff.png)<br>1296.34 ms render · 1.31 s compress · ~745 MFLOP est. | ![LOD 2 glass](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod2_glass.png)<br>3786.33 ms render · 1.31 s compress · ~4.13 GFLOP est. | 0.007686 | 0.042245 | 20.58 | 0.9163 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod3.png)<br>~1799.11 ms render · 1.31 s compress · ~1.04 GFLOP est. | ![LOD 3 difference](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod3_diff.png)<br>1917.09 ms render · 1.31 s compress · ~1.04 GFLOP est. | ![LOD 3 glass](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod3_glass.png)<br>5861.05 ms render · 1.31 s compress · ~3.90 GFLOP est. | 0.004214 | 0.027120 | 16.84 | 0.9583 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod4.png)<br>~2313.10 ms render · 1.31 s compress · ~1.34 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod4_diff.png)<br>2494.21 ms render · 1.31 s compress · ~1.34 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod4_glass.png)<br>8059.50 ms render · 1.31 s compress · ~3.65 GFLOP est. | 0.002032 | 0.013711 | 12.12 | 0.9837 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod5.png)<br>2827.09 ms render · 1.31 s compress · ~1.64 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_evolutionary_mixed_lod_mimic_diff.png)<br>2827.09 ms render · 1.31 s compress · ~1.64 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_evolutionary_mixed_lod_mimic_glass.png)<br>9841.75 ms render · 1.31 s compress · ~3.83 GFLOP est. | 0.001444 | 0.009850 | 10.60 | 0.9878 |

### `neural_evolutionary_skeleton_lod_mimic` — Neural evolutionary + rabbit-skeleton NLM — evolved octree warm start + detailed 69-joint/68-bone rabbit skeleton-anchored LOD-0 root (19-vertebra vertebral column, five rib pairs, rotated head and arms/legs, 25 shapes placed around bones using all nine basic SDF primitive types with non-uniform scale and quaternion rotations) + all NLM techniques in FLDD type 14; skeleton overlay shown in renders/videos

Core payload **473.4 KB** (17.30× vs grid) · surface RMS **0.001318** · surface max **0.008707** · normal mean **9.90°** · IoU **0.9890** · compression time **1.54 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_evolutionary_skeleton_lod_mimic_lod.mp4) · 89.8 KB · [Glass 8+8 MP4](web/media/animations/neural_evolutionary_skeleton_lod_mimic_lod_glass.mp4) · 528.8 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_evolutionary_skeleton_lod_mimic_render.png)<br>3631.95 ms render · 1.54 s compress · ~1.63 GFLOP est. | ![difference](report/figures/algorithms/neural_evolutionary_skeleton_lod_mimic_diff.png)<br>3631.95 ms render · 1.54 s compress · ~1.63 GFLOP est. | ![LOD map](report/figures/algorithms/neural_evolutionary_skeleton_lod_mimic_lodmap.png)<br>3630.26 ms render · 1.54 s compress · ~1.41 GFLOP est. |![glass](report/figures/algorithms/neural_evolutionary_skeleton_lod_mimic_glass.png)<br>14803.52 ms render · 1.54 s compress · ~3.93 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod0.png)<br>~292.72 ms render · 1.54 s compress · ~131 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod0_diff.png)<br>762.65 ms render · 1.54 s compress · ~131 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod0_glass.png)<br>2100.82 ms render · 1.54 s compress · ~4.35 GFLOP est. | 0.010385 | 0.045211 | 20.50 | 0.9029 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod1.png)<br>~960.57 ms render · 1.54 s compress · ~431 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod1_diff.png)<br>1149.84 ms render · 1.54 s compress · ~431 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod1_glass.png)<br>3550.96 ms render · 1.54 s compress · ~4.61 GFLOP est. | 0.009844 | 0.043963 | 20.48 | 0.8984 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod2.png)<br>~1628.41 ms render · 1.54 s compress · ~730 MFLOP est. | ![LOD 2 difference](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod2_diff.png)<br>1647.99 ms render · 1.54 s compress · ~730 MFLOP est. | ![LOD 2 glass](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod2_glass.png)<br>5504.63 ms render · 1.54 s compress · ~4.24 GFLOP est. | 0.007436 | 0.038668 | 19.46 | 0.9155 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod3.png)<br>~2296.26 ms render · 1.54 s compress · ~1.03 GFLOP est. | ![LOD 3 difference](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod3_diff.png)<br>2277.07 ms render · 1.54 s compress · ~1.03 GFLOP est. | ![LOD 3 glass](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod3_glass.png)<br>8583.90 ms render · 1.54 s compress · ~3.98 GFLOP est. | 0.004192 | 0.026900 | 16.22 | 0.9580 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod4.png)<br>~2964.11 ms render · 1.54 s compress · ~1.33 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod4_diff.png)<br>3253.68 ms render · 1.54 s compress · ~1.33 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod4_glass.png)<br>12410.70 ms render · 1.54 s compress · ~3.74 GFLOP est. | 0.001892 | 0.018989 | 11.56 | 0.9852 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod5.png)<br>3631.95 ms render · 1.54 s compress · ~1.63 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_evolutionary_skeleton_lod_mimic_diff.png)<br>3631.95 ms render · 1.54 s compress · ~1.63 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_evolutionary_skeleton_lod_mimic_glass.png)<br>14803.52 ms render · 1.54 s compress · ~3.93 GFLOP est. | 0.001318 | 0.008707 | 9.90 | 0.9890 |

### `xdf` — XDF — paged execution-aware predictive cell hierarchy: Morton-ordered cells, page-shared quantized sparse quadratic residuals, state-carrying bounded GPU traversal, analytic gradients and certified bounds (FLDD type 15)

Core payload **2875.1 KB** (2.85× vs grid) · surface RMS **0.001274** · surface max **0.006283** · normal mean **9.58°** · IoU **0.9889** · compression time **4.77 s** · **4 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/xdf_lod.mp4) · 78.5 KB · [Glass 8+8 MP4](web/media/animations/xdf_lod_glass.mp4) · 302.3 KB · 4 LODs · 144 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 6.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/xdf_render.png)<br>32.80 ms render · 4.77 s compress · ~38 MFLOP est. | ![difference](report/figures/algorithms/xdf_diff.png)<br>32.80 ms render · 4.77 s compress · ~38 MFLOP est. | ![LOD map](report/figures/algorithms/xdf_lodmap.png)<br>~40.48 ms render · 4.77 s compress · ~38 MFLOP est. |![glass](report/figures/algorithms/xdf_glass.png)<br>131.38 ms render · 4.77 s compress · ~126 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/xdf_lod0.png)<br>~32.80 ms render · 4.77 s compress · ~38 MFLOP est. | ![LOD 0 difference](report/figures/lod/xdf_lod0_diff.png)<br>31.86 ms render · 4.77 s compress · ~38 MFLOP est. | ![LOD 0 glass](report/figures/lod/xdf_lod0_glass.png)<br>98.27 ms render · 4.77 s compress · ~119 MFLOP est. | 0.006654 | 0.028328 | 17.96 | 0.9388 |
| 1 | ![LOD 1 basic](report/figures/lod/xdf_lod1.png)<br>~32.80 ms render · 4.77 s compress · ~38 MFLOP est. | ![LOD 1 difference](report/figures/lod/xdf_lod1_diff.png)<br>34.94 ms render · 4.77 s compress · ~38 MFLOP est. | ![LOD 1 glass](report/figures/lod/xdf_lod1_glass.png)<br>121.13 ms render · 4.77 s compress · ~124 MFLOP est. | 0.002395 | 0.015622 | 11.62 | 0.9815 |
| 2 | ![LOD 2 basic](report/figures/lod/xdf_lod2.png)<br>~32.80 ms render · 4.77 s compress · ~38 MFLOP est. | ![LOD 2 difference](report/figures/lod/xdf_lod2_diff.png)<br>32.17 ms render · 4.77 s compress · ~38 MFLOP est. | ![LOD 2 glass](report/figures/lod/xdf_lod2_glass.png)<br>131.06 ms render · 4.77 s compress · ~126 MFLOP est. | 0.001313 | 0.007217 | 9.59 | 0.9884 |
| 3 | ![LOD 3 basic](report/figures/lod/xdf_lod3.png)<br>32.80 ms render · 4.77 s compress · ~38 MFLOP est. | ![LOD 3 difference](report/figures/algorithms/xdf_diff.png)<br>32.80 ms render · 4.77 s compress · ~38 MFLOP est. | ![LOD 3 glass](report/figures/algorithms/xdf_glass.png)<br>131.38 ms render · 4.77 s compress · ~126 MFLOP est. | 0.001274 | 0.006283 | 9.58 | 0.9889 |

## Totals

- **25 algorithms** compared on the same `rabbit.obj` mesh and GPU validation pipeline
- **98 exported LOD levels** included above
- **100 result images** (25 basic renders + 25 glass 8+8 renders + 25 signed difference maps + 25 auto-LOD maps) + **294 per-LOD variant images** (98 basic renders + 98 difference maps + 98 glass 8+8 renders) = **394 individual gallery images** also embedded in the unified paper appendix
- **50 continuous LOD interpolation MP4 animations** (25 Basic material + 25 Glass 8+8; 10573.5 KB total) under `web/media/animations/`; multi-LOD clips are seamless ping-pong loops (L0→Ln→L0, 1 s field-blend transitions), single-LOD clips are static 1 s loops

## Cost model notes

- **Render time:** finest-LOD basic ray-march times are measured GPU hardware timestamps from `assets/algorithms/comparison.json` (640×480, camera distance 2.2, primary rays, best of three 5-frame batches). Glass 8+8 render times are measured with material=glass, reflectionSteps=8, refractionSteps=8, photosphere sky and effort 2 on the same protocol, except `neural_evolutionary_skeleton_lod_mimic`, whose slowest 640×480 glass frame can exceed the RADV ~10 s per-submission watchdog, so its glass image/timing uses exact horizontal GPU bands (`--tile-bands`, C++ off-axis frustum projection) when the full frame submission is rejected. Finest-LOD difference maps reuse the finest ray-march pass; non-finest per-LOD difference maps and glass 8+8 passes are measured in `assets/algorithms/lod_variant_metrics.json` on the same GPU-timestamp protocol. Auto-LOD map times use measured 640×480 values where available (`neural_lod_mimic`, `neural_lod_mimic_normal`, `neural_lod_mimic_lipschitz`, `neural_lod_mimic_lipschitz_interp`, `neural_evolutionary_lod_mimic`, `neural_evolutionary_mixed_lod_mimic`, `neural_evolutionary_skeleton_lod_mimic`, and the six single-LOD maps) and otherwise scale the measured 480×360 auto-LOD time to 640×480 by pixel count. Manual-LOD basic times are measured for all eight neural FLDD type-14 variants and otherwise estimated by scaling the measured finest-LOD time by the modelled LOD workload ratio; single-LOD images and finest levels report measured values. Neural FLDD type-14 renders enforce extended primary/secondary convergence budgets (1024 primary steps, up to 256 secondary steps) so conservative analytical bounds reach complete surfaces. Basic/neutral renders are strictly opaque (transmission 0, no sky show-through or distance fade); glass 8+8 uses dielectric transmission 1.0, Fresnel/Snell entry-exit refraction, Beer–Lambert absorption and TIR within the loop and secondary-step caps.
- **Compression time:** measured wall-clock time to build each compressed `.sdfc` asset (reference preprocessing, compression/fitting and validation) from `assets/algorithms/comparison.json`; shared by all images and LOD levels of that algorithm.
- **Estimated FLOPs:** 307,200 pixels × modelled operations per pixel: `avgSteps + 4×hitRate + hitRate×fallbackHitFrac` field evaluations per pixel weighted by per-codec shader operation counts (dense/cache trilinear lookup, sparse wavelet levels, expression graph, measured octree traversal/model/residual counts, BC4 direct decode). These are relative operation-count estimates, not hardware performance counters. Generated by `scripts/generate_image_metrics.py` into `assets/algorithms/image_metrics.json`.
