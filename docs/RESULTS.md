# SDF Compression — Complete Results: All Algorithms and All LODs

This page is the direct visual results index for the benchmark: it contains the comparison table for all 24 algorithms, every algorithm's basic and glass 8+8 renders, signed difference map and auto-LOD map, and **all 94 exported LODs** across basic render, difference-map and glass 8+8 views with their measured metrics. Every image also reports its GPU ray-march render time, measured compression time and estimated FLOPs per 640×480 frame. It also links all 48 continuous linear LOD interpolation MP4 animations (24 Basic material + 24 Glass 8+8; seamless ping-pong loop L0→L1→…→Ln→L0, one second per transition).

- **Single unified PDF paper:** [`report/technical_report.pdf`](report/technical_report.pdf) (one title, abstract, table of contents and bibliography; all specialist designs/benchmarks integrated as internal sections plus the full 378-image gallery)
- **Continuous LOD interpolation animations:** 48 ping-pong MP4 videos (24 Basic material + 24 Glass 8+8; field blend L0→L1→…→Ln→L0, 1 s per transition; 9.9 MB total) under [`web/media/animations/`](web/media/animations/) with storyboards [`report/figures/lod_animation_storyboard.png`](report/figures/lod_animation_storyboard.png) and [`report/figures/lod_animation_storyboard_glass.png`](report/figures/lod_animation_storyboard_glass.png)
- **Full benchmark tables:** [`ALGORITHM_BENCHMARK.md`](ALGORITHM_BENCHMARK.md) · source [`../assets/algorithms/comparison.json`](../assets/algorithms/comparison.json)
- **Live showcase:** <https://hdlopesrocha.github.io/sdf-compression/>

## Comparison of all 24 algorithms (finest LOD)

| Algorithm | Description | Core KB | × vs grid | Surface RMS | Surface max | Normal° | IoU | LODs | Finest ray | Glass 8+8 ray | Compress s | Est. FLOPs/frame | Thresholds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `none` | No compression — dense FP32 grid | 8193.1 | 1.00× | 0.000300 | 0.004590 | 4.47 | 1.0000 | 1 | 5.32 ms | 23.63 ms | 1.23 s | ~128 MFLOP | SATISFIED |
| `uniform16` | Dense FP16 grid | 4097.1 | 2.00× | 0.000300 | 0.004590 | 4.47 | 1.0000 | 1 | 6.00 ms | 18.28 ms | 1.13 s | ~128 MFLOP | SATISFIED |
| `deflate16` | Deflate-compressed FP16 grid | 3182.5 | 2.57× | 0.000300 | 0.004590 | 4.47 | 1.0000 | 1 | 5.35 ms | 18.02 ms | 1.31 s | ~128 MFLOP | SATISFIED |
| `narrowband` | Sparse narrow-band bricks | 2337.1 | 3.51× | 0.000300 | 0.004590 | 4.47 | 1.0000 | 1 | 6.28 ms | 24.79 ms | 1.17 s | ~189 MFLOP | SATISFIED |
| `wavelet` | Sparse Haar / Walsh–Hadamard wavelets | 1911.1 | 4.29× | 0.001057 | 0.006452 | 5.35 | 0.9907 | 5 | 39.76 ms | 130.64 ms | 1.33 s | ~984 MFLOP | SATISFIED |
| `recursive` | Recursive parent-predicted octree | 3573.2 | 2.29× | 0.001164 | 0.006015 | 10.75 | 0.9887 | 5 | 93.24 ms | 391.27 ms | 5.67 s | ~589 MFLOP | SATISFIED |
| `self_optimizing` | Self-optimizing function discovery | 4070.8 | 2.01× | 0.000922 | 0.006015 | 8.69 | 0.9930 | 5 | 202.19 ms | 595.82 ms | 12.73 s | ~986 MFLOP | SATISFIED |
| `symbol` | Learned symbol dictionary | 650.9 | 12.58× | 0.001540 | 0.008353 | 9.87 | 0.9870 | 5 | 239.18 ms | 404.02 ms | 4.59 s | ~658 MFLOP | SATISFIED |
| `analytical` | Analytical CSG expression graph | 2.5 | 3294.82× | 0.028705 | 0.123166 | 42.60 | 0.6900 | 1 | 25.02 ms | 53.66 ms | 1.12 s | ~376 MFLOP | UNSATISFIED |
| `hybrid` | Analytical base + adaptive trilinear residuals | 6753.2 | 1.21× | 0.001511 | 0.013071 | 9.13 | 0.9898 | 5 | 28.78 ms | 98.09 ms | 1.61 s | ~452 MFLOP | SATISFIED |
| `predictive` | Predictive block vector coding | 3256.6 | 2.52× | 0.000300 | 0.004590 | 4.47 | 0.9999 | 2 | 10.89 ms | 19.96 ms | 2.76 s | ~150 MFLOP | SATISFIED |
| `block_transform` | Block transform (DCT / Haar / lifting) | 505.4 | 16.21× | 0.000526 | 0.005066 | 6.08 | 0.9964 | 3 | 14.16 ms | 19.44 ms | 3.78 s | ~150 MFLOP | SATISFIED |
| `gpu_texture` | Direct BC4 texture | 1025.1 | 7.99× | 0.000740 | 0.004749 | 9.27 | 0.9942 | 1 | 17.40 ms | 34.54 ms | 1.61 s | ~425 MFLOP | SATISFIED |
| `lifting_wavelet` | CDF lifting wavelets | 584.2 | 14.02× | 0.000670 | 0.005465 | 6.78 | 0.9955 | 3 | 14.44 ms | 23.56 ms | 6.95 s | ~150 MFLOP | SATISFIED |
| `tensor_train` | Tensor-train low-rank blocks | 579.7 | 14.13× | 0.000430 | 0.005133 | 5.44 | 0.9984 | 2 | 13.68 ms | 22.98 ms | 1.85 s | ~150 MFLOP | SATISFIED |
| `adaptive` | Adaptive multi-codec hierarchy | 1239.0 | 6.61× | 0.001116 | 0.005866 | 7.56 | 0.9898 | 5 | 134.37 ms | 232.69 ms | 20.37 s | ~645 MFLOP | SATISFIED |
| `neural_evolutionary` | Neural-evolutionary analytical hierarchy | 471.6 | 17.37× | 0.001121 | 0.009030 | 9.45 | 0.9910 | 6 | 618.76 ms | 1636.48 ms | 15.87 s | ~1.52 GFLOP | SATISFIED |
| `neural_lod_mimic` | Neural LOD mimic — per-octree-LOD neural SDF distillation | 345.1 | 23.74× | 0.001700 | 0.007521 | 11.40 | 0.9983 | 6 | 644.73 ms | 2049.63 ms | 10.16 s | ~1.27 GFLOP | SATISFIED |
| `neural_lod_mimic_normal` | Neural LOD mimic + normal — normal-aware per-octree-LOD neural SDF distillation | 345.1 | 23.74× | 0.001477 | 0.006808 | 9.63 | 1.0000 | 6 | 655.23 ms | 2064.60 ms | 37.80 s | ~1.27 GFLOP | SATISFIED |
| `neural_lod_mimic_lipschitz` | Neural LOD mimic + normal + Lipschitz — 1-Lipschitz/eikonal-constrained normal-aware per-octree-LOD neural SDF distillation | 345.1 | 23.74× | 0.004779 | 0.017240 | 12.70 | 0.9884 | 6 | 693.97 ms | 3122.59 ms | 107.72 s | ~1.35 GFLOP | SATISFIED |
| `neural_lod_mimic_lipschitz_interp` | Interpolation-aware Neural LOD mimic + normal + Lipschitz — interpolation-optimized LOD cutoff schedule (0/2/3/4/5/6), smoothstep octree blending, coupled adjacent-LOD blend loss and four-pass endpoint/interpolation residual refit over 1-Lipschitz-constrained analytical FLDD type 14 | 345.1 | 23.74× | 0.001547 | 0.007482 | 10.36 | 0.9983 | 6 | 944.73 ms | 3776.49 ms | 297.41 s | ~1.79 GFLOP | SATISFIED |
| `neural_evolutionary_lod_mimic` | Neural evolutionary + NLM — evolved octree warm start + NLM multi-ellipsoid root distillation with all NLM techniques (normal-aware Lipschitz/eikonal students, conservative root, smoothstep blending, six-pass interpolation-aware refit and descriptor lip) in FLDD type 14 | 472.1 | 17.35× | 0.001244 | 0.009887 | 9.67 | 1.0000 | 6 | 1947.22 ms | 5520.04 ms | 384.05 s | ~2.20 GFLOP | SATISFIED |
| `neural_evolutionary_mixed_lod_mimic` | Neural evolutionary + mixed-shape NLM — evolved octree warm start + mixed-shape LOD-0 root using all nine basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with optimized non-uniform scale and quaternion rotations + all NLM techniques in FLDD type 14 | 472.8 | 17.33× | 0.001441 | 0.008127 | 12.94 | 1.0000 | 6 | 2828.75 ms | 9878.38 ms | 803.23 s | ~1.64 GFLOP | SATISFIED |
| `neural_evolutionary_skeleton_lod_mimic` | Neural evolutionary + rabbit-skeleton NLM — evolved octree warm start + detailed 69-joint/68-bone rabbit skeleton-anchored LOD-0 root (19-vertebra vertebral column, five rib pairs, rotated head and arms/legs, 25 shapes placed around bones using all nine basic SDF primitive types with non-uniform scale and quaternion rotations) + all NLM techniques in FLDD type 14; skeleton overlay shown in renders/videos | 473.4 | 17.30× | 0.001323 | 0.007760 | 10.08 | 0.9983 | 6 | 3629.60 ms | 13858.14 ms | 815.67 s | ~1.63 GFLOP | SATISFIED |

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
| `adaptive` | 5 | 4 × 1.00 s LOD blends | 8.00 s ping-pong | 480×360 @ 24 fps | 192 | [MP4](web/media/animations/adaptive_lod.mp4) · 96.8 KB · [poster](web/media/lod/adaptive_lod0.webp) | [MP4](web/media/animations/adaptive_lod_glass.mp4) · 417.4 KB · [poster](web/media/lod/adaptive_lod0_glass.webp) |
| `neural_evolutionary` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_evolutionary_lod.mp4) · 135.5 KB · [poster](web/media/lod/neural_evolutionary_lod0.webp) | [MP4](web/media/animations/neural_evolutionary_lod_glass.mp4) · 785.1 KB · [poster](web/media/lod/neural_evolutionary_lod0_glass.webp) |
| `neural_lod_mimic` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_lod_mimic_lod.mp4) · 80.8 KB · [poster](web/media/lod/neural_lod_mimic_lod0.webp) | [MP4](web/media/animations/neural_lod_mimic_lod_glass.mp4) · 445.1 KB · [poster](web/media/lod/neural_lod_mimic_lod0_glass.webp) |
| `neural_lod_mimic_normal` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_lod_mimic_normal_lod.mp4) · 80.8 KB · [poster](web/media/lod/neural_lod_mimic_normal_lod0.webp) | [MP4](web/media/animations/neural_lod_mimic_normal_lod_glass.mp4) · 445.6 KB · [poster](web/media/lod/neural_lod_mimic_normal_lod0_glass.webp) |
| `neural_lod_mimic_lipschitz` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_lod_mimic_lipschitz_lod.mp4) · 72.8 KB · [poster](web/media/lod/neural_lod_mimic_lipschitz_lod0.webp) | [MP4](web/media/animations/neural_lod_mimic_lipschitz_lod_glass.mp4) · 389.6 KB · [poster](web/media/lod/neural_lod_mimic_lipschitz_lod0_glass.webp) |
| `neural_lod_mimic_lipschitz_interp` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_lod_mimic_lipschitz_interp_lod.mp4) · 82.8 KB · [poster](web/media/lod/neural_lod_mimic_lipschitz_interp_lod0.webp) | [MP4](web/media/animations/neural_lod_mimic_lipschitz_interp_lod_glass.mp4) · 471.0 KB · [poster](web/media/lod/neural_lod_mimic_lipschitz_interp_lod0_glass.webp) |
| `neural_evolutionary_lod_mimic` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_evolutionary_lod_mimic_lod.mp4) · 106.6 KB · [poster](web/media/lod/neural_evolutionary_lod_mimic_lod0.webp) | [MP4](web/media/animations/neural_evolutionary_lod_mimic_lod_glass.mp4) · 647.9 KB · [poster](web/media/lod/neural_evolutionary_lod_mimic_lod0_glass.webp) |
| `neural_evolutionary_mixed_lod_mimic` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_evolutionary_mixed_lod_mimic_lod.mp4) · 94.3 KB · [poster](web/media/lod/neural_evolutionary_mixed_lod_mimic_lod0.webp) | [MP4](web/media/animations/neural_evolutionary_mixed_lod_mimic_lod_glass.mp4) · 630.9 KB · [poster](web/media/lod/neural_evolutionary_mixed_lod_mimic_lod0_glass.webp) |
| `neural_evolutionary_skeleton_lod_mimic` | 6 | 5 × 1.00 s LOD blends | 10.00 s ping-pong | 480×360 @ 24 fps | 240 | [MP4](web/media/animations/neural_evolutionary_skeleton_lod_mimic_lod.mp4) · 89.8 KB · [poster](web/media/lod/neural_evolutionary_skeleton_lod_mimic_lod0.webp) | [MP4](web/media/animations/neural_evolutionary_skeleton_lod_mimic_lod_glass.mp4) · 528.8 KB · [poster](web/media/lod/neural_evolutionary_skeleton_lod_mimic_lod0_glass.webp) |

Total: 48 MP4 animations (24 Basic + 24 Glass 8+8), 10176.7 KB; rendered by `scripts/render_lod_animations.py` and measured in `lod_animation_metrics.json`.

![LOD interpolation storyboard (Basic material)](report/figures/lod_animation_storyboard.png)

![LOD interpolation storyboard (Glass 8+8 material)](report/figures/lod_animation_storyboard_glass.png)


## Every algorithm: results and all LOD screenshots

### `none` — No compression — dense FP32 grid

Core payload **8193.1 KB** (1.00× vs grid) · surface RMS **0.000300** · surface max **0.004590** · normal mean **4.47°** · IoU **1.0000** · compression time **1.23 s** · **1 exported LOD**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/none_lod.mp4) · 22.9 KB · [Glass 8+8 MP4](web/media/animations/none_lod_glass.mp4) · 30.3 KB · 1 LOD · 24 frames · 480×360 @ 24 fps · single LOD · static 1 s clip

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/none_render.png)<br>5.32 ms render · 1.23 s compress · ~128 MFLOP est. | ![difference](report/figures/algorithms/none_diff.png)<br>5.32 ms render · 1.23 s compress · ~128 MFLOP est. | ![LOD map](report/figures/algorithms/none_lodmap.png)<br>1.86 ms render · 1.23 s compress · ~128 MFLOP est. |![glass](report/figures/algorithms/none_glass.png)<br>23.63 ms render · 1.23 s compress · ~506 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/none_lod0.png)<br>5.32 ms render · 1.23 s compress · ~128 MFLOP est. | ![LOD 0 difference](report/figures/algorithms/none_diff.png)<br>5.32 ms render · 1.23 s compress · ~128 MFLOP est. | ![LOD 0 glass](report/figures/algorithms/none_glass.png)<br>23.63 ms render · 1.23 s compress · ~506 MFLOP est. | 0.000300 | 0.004590 | 4.47 | 1.0000 |

### `uniform16` — Dense FP16 grid

Core payload **4097.1 KB** (2.00× vs grid) · surface RMS **0.000300** · surface max **0.004590** · normal mean **4.47°** · IoU **1.0000** · compression time **1.13 s** · **1 exported LOD**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/uniform16_lod.mp4) · 22.9 KB · [Glass 8+8 MP4](web/media/animations/uniform16_lod_glass.mp4) · 30.4 KB · 1 LOD · 24 frames · 480×360 @ 24 fps · single LOD · static 1 s clip

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/uniform16_render.png)<br>6.00 ms render · 1.13 s compress · ~128 MFLOP est. | ![difference](report/figures/algorithms/uniform16_diff.png)<br>6.00 ms render · 1.13 s compress · ~128 MFLOP est. | ![LOD map](report/figures/algorithms/uniform16_lodmap.png)<br>1.88 ms render · 1.13 s compress · ~128 MFLOP est. |![glass](report/figures/algorithms/uniform16_glass.png)<br>18.28 ms render · 1.13 s compress · ~506 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/uniform16_lod0.png)<br>6.00 ms render · 1.13 s compress · ~128 MFLOP est. | ![LOD 0 difference](report/figures/algorithms/uniform16_diff.png)<br>6.00 ms render · 1.13 s compress · ~128 MFLOP est. | ![LOD 0 glass](report/figures/algorithms/uniform16_glass.png)<br>18.28 ms render · 1.13 s compress · ~506 MFLOP est. | 0.000300 | 0.004590 | 4.47 | 1.0000 |

### `deflate16` — Deflate-compressed FP16 grid

Core payload **3182.5 KB** (2.57× vs grid) · surface RMS **0.000300** · surface max **0.004590** · normal mean **4.47°** · IoU **1.0000** · compression time **1.31 s** · **1 exported LOD**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/deflate16_lod.mp4) · 22.9 KB · [Glass 8+8 MP4](web/media/animations/deflate16_lod_glass.mp4) · 30.4 KB · 1 LOD · 24 frames · 480×360 @ 24 fps · single LOD · static 1 s clip

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/deflate16_render.png)<br>5.35 ms render · 1.31 s compress · ~128 MFLOP est. | ![difference](report/figures/algorithms/deflate16_diff.png)<br>5.35 ms render · 1.31 s compress · ~128 MFLOP est. | ![LOD map](report/figures/algorithms/deflate16_lodmap.png)<br>1.76 ms render · 1.31 s compress · ~128 MFLOP est. |![glass](report/figures/algorithms/deflate16_glass.png)<br>18.02 ms render · 1.31 s compress · ~506 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/deflate16_lod0.png)<br>5.35 ms render · 1.31 s compress · ~128 MFLOP est. | ![LOD 0 difference](report/figures/algorithms/deflate16_diff.png)<br>5.35 ms render · 1.31 s compress · ~128 MFLOP est. | ![LOD 0 glass](report/figures/algorithms/deflate16_glass.png)<br>18.02 ms render · 1.31 s compress · ~506 MFLOP est. | 0.000300 | 0.004590 | 4.47 | 1.0000 |

### `narrowband` — Sparse narrow-band bricks

Core payload **2337.1 KB** (3.51× vs grid) · surface RMS **0.000300** · surface max **0.004590** · normal mean **4.47°** · IoU **1.0000** · compression time **1.17 s** · **1 exported LOD**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/narrowband_lod.mp4) · 23.0 KB · [Glass 8+8 MP4](web/media/animations/narrowband_lod_glass.mp4) · 30.3 KB · 1 LOD · 24 frames · 480×360 @ 24 fps · single LOD · static 1 s clip

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/narrowband_render.png)<br>6.28 ms render · 1.17 s compress · ~189 MFLOP est. | ![difference](report/figures/algorithms/narrowband_diff.png)<br>6.28 ms render · 1.17 s compress · ~189 MFLOP est. | ![LOD map](report/figures/algorithms/narrowband_lodmap.png)<br>2.25 ms render · 1.17 s compress · ~189 MFLOP est. |![glass](report/figures/algorithms/narrowband_glass.png)<br>24.79 ms render · 1.17 s compress · ~730 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/narrowband_lod0.png)<br>6.28 ms render · 1.17 s compress · ~189 MFLOP est. | ![LOD 0 difference](report/figures/algorithms/narrowband_diff.png)<br>6.28 ms render · 1.17 s compress · ~189 MFLOP est. | ![LOD 0 glass](report/figures/algorithms/narrowband_glass.png)<br>24.79 ms render · 1.17 s compress · ~730 MFLOP est. | 0.000300 | 0.004590 | 4.47 | 1.0000 |

### `wavelet` — Sparse Haar / Walsh–Hadamard wavelets

Core payload **1911.1 KB** (4.29× vs grid) · surface RMS **0.001057** · surface max **0.006452** · normal mean **5.35°** · IoU **0.9907** · compression time **1.33 s** · **5 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/wavelet_lod.mp4) · 161.7 KB · [Glass 8+8 MP4](web/media/animations/wavelet_lod_glass.mp4) · 928.0 KB · 5 LODs · 192 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 8.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/wavelet_render.png)<br>39.76 ms render · 1.33 s compress · ~984 MFLOP est. | ![difference](report/figures/algorithms/wavelet_diff.png)<br>39.76 ms render · 1.33 s compress · ~984 MFLOP est. | ![LOD map](report/figures/algorithms/wavelet_lodmap.png)<br>26.41 ms render · 1.33 s compress · ~984 MFLOP est. |![glass](report/figures/algorithms/wavelet_glass.png)<br>130.64 ms render · 1.33 s compress · ~3.89 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/wavelet_lod0.png)<br>~19.01 ms render · 1.33 s compress · ~470 MFLOP est. | ![LOD 0 difference](report/figures/lod/wavelet_lod0_diff.png)<br>12.75 ms render · 1.33 s compress · ~470 MFLOP est. | ![LOD 0 glass](report/figures/lod/wavelet_lod0_glass.png)<br>89.75 ms render · 1.33 s compress · ~3.19 GFLOP est. | 0.045630 | 0.125656 | 84.26 | 0.6925 |
| 1 | ![LOD 1 basic](report/figures/lod/wavelet_lod1.png)<br>~24.20 ms render · 1.33 s compress · ~599 MFLOP est. | ![LOD 1 difference](report/figures/lod/wavelet_lod1_diff.png)<br>14.03 ms render · 1.33 s compress · ~599 MFLOP est. | ![LOD 1 glass](report/figures/lod/wavelet_lod1_glass.png)<br>127.41 ms render · 1.33 s compress · ~3.18 GFLOP est. | 0.020148 | 0.057681 | 78.36 | 0.8159 |
| 2 | ![LOD 2 basic](report/figures/lod/wavelet_lod2.png)<br>~29.38 ms render · 1.33 s compress · ~727 MFLOP est. | ![LOD 2 difference](report/figures/lod/wavelet_lod2_diff.png)<br>20.71 ms render · 1.33 s compress · ~727 MFLOP est. | ![LOD 2 glass](report/figures/lod/wavelet_lod2_glass.png)<br>172.06 ms render · 1.33 s compress · ~3.39 GFLOP est. | 0.008496 | 0.025702 | 67.76 | 0.9253 |
| 3 | ![LOD 3 basic](report/figures/lod/wavelet_lod3.png)<br>~34.57 ms render · 1.33 s compress · ~855 MFLOP est. | ![LOD 3 difference](report/figures/lod/wavelet_lod3_diff.png)<br>23.33 ms render · 1.33 s compress · ~855 MFLOP est. | ![LOD 3 glass](report/figures/lod/wavelet_lod3_glass.png)<br>171.51 ms render · 1.33 s compress · ~3.61 GFLOP est. | 0.003024 | 0.009479 | 42.10 | 0.9745 |
| 4 | ![LOD 4 basic](report/figures/lod/wavelet_lod4.png)<br>39.76 ms render · 1.33 s compress · ~984 MFLOP est. | ![LOD 4 difference](report/figures/algorithms/wavelet_diff.png)<br>39.76 ms render · 1.33 s compress · ~984 MFLOP est. | ![LOD 4 glass](report/figures/algorithms/wavelet_glass.png)<br>130.64 ms render · 1.33 s compress · ~3.89 GFLOP est. | 0.001057 | 0.006452 | 5.35 | 0.9907 |

### `recursive` — Recursive parent-predicted octree

Core payload **3573.2 KB** (2.29× vs grid) · surface RMS **0.001164** · surface max **0.006015** · normal mean **10.75°** · IoU **0.9887** · compression time **5.67 s** · **5 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/recursive_lod.mp4) · 105.7 KB · [Glass 8+8 MP4](web/media/animations/recursive_lod_glass.mp4) · 537.6 KB · 5 LODs · 192 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 8.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/recursive_render.png)<br>93.24 ms render · 5.67 s compress · ~589 MFLOP est. | ![difference](report/figures/algorithms/recursive_diff.png)<br>93.24 ms render · 5.67 s compress · ~589 MFLOP est. | ![LOD map](report/figures/algorithms/recursive_lodmap.png)<br>63.23 ms render · 5.67 s compress · ~566 MFLOP est. |![glass](report/figures/algorithms/recursive_glass.png)<br>391.27 ms render · 5.67 s compress · ~1.87 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/recursive_lod0.png)<br>~64.50 ms render · 5.67 s compress · ~407 MFLOP est. | ![LOD 0 difference](report/figures/lod/recursive_lod0_diff.png)<br>13.09 ms render · 5.67 s compress · ~407 MFLOP est. | ![LOD 0 glass](report/figures/lod/recursive_lod0_glass.png)<br>62.09 ms render · 5.67 s compress · ~2.08 GFLOP est. | 0.028705 | 0.123166 | 42.60 | 0.6900 |
| 1 | ![LOD 1 basic](report/figures/lod/recursive_lod1.png)<br>~74.08 ms render · 5.67 s compress · ~468 MFLOP est. | ![LOD 1 difference](report/figures/lod/recursive_lod1_diff.png)<br>28.04 ms render · 5.67 s compress · ~468 MFLOP est. | ![LOD 1 glass](report/figures/lod/recursive_lod1_glass.png)<br>146.95 ms render · 5.67 s compress · ~2.01 GFLOP est. | 0.019980 | 0.078948 | 34.67 | 0.8350 |
| 2 | ![LOD 2 basic](report/figures/lod/recursive_lod2.png)<br>~78.87 ms render · 5.67 s compress · ~498 MFLOP est. | ![LOD 2 difference](report/figures/lod/recursive_lod2_diff.png)<br>32.19 ms render · 5.67 s compress · ~498 MFLOP est. | ![LOD 2 glass](report/figures/lod/recursive_lod2_glass.png)<br>199.42 ms render · 5.67 s compress · ~1.87 GFLOP est. | 0.009395 | 0.037253 | 25.26 | 0.9217 |
| 3 | ![LOD 3 basic](report/figures/lod/recursive_lod3.png)<br>~88.45 ms render · 5.67 s compress · ~559 MFLOP est. | ![LOD 3 difference](report/figures/lod/recursive_lod3_diff.png)<br>59.41 ms render · 5.67 s compress · ~559 MFLOP est. | ![LOD 3 glass](report/figures/lod/recursive_lod3_glass.png)<br>369.93 ms render · 5.67 s compress · ~1.88 GFLOP est. | 0.001347 | 0.006691 | 11.19 | 0.9870 |
| 4 | ![LOD 4 basic](report/figures/lod/recursive_lod4.png)<br>93.24 ms render · 5.67 s compress · ~589 MFLOP est. | ![LOD 4 difference](report/figures/algorithms/recursive_diff.png)<br>93.24 ms render · 5.67 s compress · ~589 MFLOP est. | ![LOD 4 glass](report/figures/algorithms/recursive_glass.png)<br>391.27 ms render · 5.67 s compress · ~1.87 GFLOP est. | 0.001164 | 0.006015 | 10.75 | 0.9887 |

### `self_optimizing` — Self-optimizing function discovery

Core payload **4070.8 KB** (2.01× vs grid) · surface RMS **0.000922** · surface max **0.006015** · normal mean **8.69°** · IoU **0.9930** · compression time **12.73 s** · **5 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/self_optimizing_lod.mp4) · 116.9 KB · [Glass 8+8 MP4](web/media/animations/self_optimizing_lod_glass.mp4) · 581.1 KB · 5 LODs · 192 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 8.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/self_optimizing_render.png)<br>202.19 ms render · 12.73 s compress · ~986 MFLOP est. | ![difference](report/figures/algorithms/self_optimizing_diff.png)<br>202.19 ms render · 12.73 s compress · ~986 MFLOP est. | ![LOD map](report/figures/algorithms/self_optimizing_lodmap.png)<br>134.56 ms render · 12.73 s compress · ~912 MFLOP est. |![glass](report/figures/algorithms/self_optimizing_glass.png)<br>595.82 ms render · 12.73 s compress · ~2.58 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/self_optimizing_lod0.png)<br>~80.13 ms render · 12.73 s compress · ~391 MFLOP est. | ![LOD 0 difference](report/figures/lod/self_optimizing_lod0_diff.png)<br>23.88 ms render · 12.73 s compress · ~391 MFLOP est. | ![LOD 0 glass](report/figures/lod/self_optimizing_lod0_glass.png)<br>78.13 ms render · 12.73 s compress · ~2.64 GFLOP est. | 0.028705 | 0.123166 | 42.60 | 0.6900 |
| 1 | ![LOD 1 basic](report/figures/lod/self_optimizing_lod1.png)<br>~120.82 ms render · 12.73 s compress · ~589 MFLOP est. | ![LOD 1 difference](report/figures/lod/self_optimizing_lod1_diff.png)<br>67.94 ms render · 12.73 s compress · ~589 MFLOP est. | ![LOD 1 glass](report/figures/lod/self_optimizing_lod1_glass.png)<br>249.70 ms render · 12.73 s compress · ~2.84 GFLOP est. | 0.020470 | 0.081950 | 35.20 | 0.8284 |
| 2 | ![LOD 2 basic](report/figures/lod/self_optimizing_lod2.png)<br>~141.16 ms render · 12.73 s compress · ~689 MFLOP est. | ![LOD 2 difference](report/figures/lod/self_optimizing_lod2_diff.png)<br>101.35 ms render · 12.73 s compress · ~689 MFLOP est. | ![LOD 2 glass](report/figures/lod/self_optimizing_lod2_glass.png)<br>349.11 ms render · 12.73 s compress · ~2.59 GFLOP est. | 0.009644 | 0.040619 | 25.91 | 0.9203 |
| 3 | ![LOD 3 basic](report/figures/lod/self_optimizing_lod3.png)<br>~181.84 ms render · 12.73 s compress · ~887 MFLOP est. | ![LOD 3 difference](report/figures/lod/self_optimizing_lod3_diff.png)<br>151.03 ms render · 12.73 s compress · ~887 MFLOP est. | ![LOD 3 glass](report/figures/lod/self_optimizing_lod3_glass.png)<br>707.40 ms render · 12.73 s compress · ~2.56 GFLOP est. | 0.001253 | 0.007417 | 10.36 | 0.9891 |
| 4 | ![LOD 4 basic](report/figures/lod/self_optimizing_lod4.png)<br>202.19 ms render · 12.73 s compress · ~986 MFLOP est. | ![LOD 4 difference](report/figures/algorithms/self_optimizing_diff.png)<br>202.19 ms render · 12.73 s compress · ~986 MFLOP est. | ![LOD 4 glass](report/figures/algorithms/self_optimizing_glass.png)<br>595.82 ms render · 12.73 s compress · ~2.58 GFLOP est. | 0.000922 | 0.006015 | 8.69 | 0.9930 |

### `symbol` — Learned symbol dictionary

Core payload **650.9 KB** (12.58× vs grid) · surface RMS **0.001540** · surface max **0.008353** · normal mean **9.87°** · IoU **0.9870** · compression time **4.59 s** · **5 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/symbol_lod.mp4) · 70.2 KB · [Glass 8+8 MP4](web/media/animations/symbol_lod_glass.mp4) · 297.3 KB · 5 LODs · 192 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 8.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/symbol_render.png)<br>239.18 ms render · 4.59 s compress · ~658 MFLOP est. | ![difference](report/figures/algorithms/symbol_diff.png)<br>239.18 ms render · 4.59 s compress · ~658 MFLOP est. | ![LOD map](report/figures/algorithms/symbol_lodmap.png)<br>201.87 ms render · 4.59 s compress · ~519 MFLOP est. |![glass](report/figures/algorithms/symbol_glass.png)<br>404.02 ms render · 4.59 s compress · ~1.41 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/symbol_lod0.png)<br>~23.96 ms render · 4.59 s compress · ~66 MFLOP est. | ![LOD 0 difference](report/figures/lod/symbol_lod0_diff.png)<br>19.10 ms render · 4.59 s compress · ~66 MFLOP est. | ![LOD 0 glass](report/figures/lod/symbol_lod0_glass.png)<br>34.42 ms render · 4.59 s compress · ~784 MFLOP est. | 0.009053 | 0.039097 | 18.90 | 0.9167 |
| 1 | ![LOD 1 basic](report/figures/lod/symbol_lod1.png)<br>~153.09 ms render · 4.59 s compress · ~421 MFLOP est. | ![LOD 1 difference](report/figures/lod/symbol_lod1_diff.png)<br>134.78 ms render · 4.59 s compress · ~421 MFLOP est. | ![LOD 1 glass](report/figures/lod/symbol_lod1_glass.png)<br>289.43 ms render · 4.59 s compress · ~1.18 GFLOP est. | 0.003701 | 0.020017 | 13.44 | 0.9685 |
| 2 | ![LOD 2 basic](report/figures/lod/symbol_lod2.png)<br>~196.13 ms render · 4.59 s compress · ~540 MFLOP est. | ![LOD 2 difference](report/figures/lod/symbol_lod2_diff.png)<br>238.76 ms render · 4.59 s compress · ~540 MFLOP est. | ![LOD 2 glass](report/figures/lod/symbol_lod2_glass.png)<br>571.43 ms render · 4.59 s compress · ~1.29 GFLOP est. | 0.001653 | 0.008353 | 10.12 | 0.9851 |
| 3 | ![LOD 3 basic](report/figures/lod/symbol_lod3.png)<br>~239.18 ms render · 4.59 s compress · ~658 MFLOP est. | ![LOD 3 difference](report/figures/lod/symbol_lod3_diff.png)<br>208.36 ms render · 4.59 s compress · ~658 MFLOP est. | ![LOD 3 glass](report/figures/lod/symbol_lod3_glass.png)<br>401.52 ms render · 4.59 s compress · ~1.41 GFLOP est. | 0.001540 | 0.008353 | 9.87 | 0.9870 |
| 4 | ![LOD 4 basic](report/figures/lod/symbol_lod4.png)<br>239.18 ms render · 4.59 s compress · ~658 MFLOP est. | ![LOD 4 difference](report/figures/algorithms/symbol_diff.png)<br>239.18 ms render · 4.59 s compress · ~658 MFLOP est. | ![LOD 4 glass](report/figures/algorithms/symbol_glass.png)<br>404.02 ms render · 4.59 s compress · ~1.41 GFLOP est. | 0.001540 | 0.008353 | 9.87 | 0.9870 |

### `analytical` — Analytical CSG expression graph

Core payload **2.5 KB** (3294.82× vs grid) · surface RMS **0.028705** · surface max **0.123166** · normal mean **42.60°** · IoU **0.6900** · compression time **1.12 s** · **1 exported LOD**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/analytical_lod.mp4) · 22.8 KB · [Glass 8+8 MP4](web/media/animations/analytical_lod_glass.mp4) · 30.5 KB · 1 LOD · 24 frames · 480×360 @ 24 fps · single LOD · static 1 s clip

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/analytical_render.png)<br>25.02 ms render · 1.12 s compress · ~376 MFLOP est. | ![difference](report/figures/algorithms/analytical_diff.png)<br>25.02 ms render · 1.12 s compress · ~376 MFLOP est. | ![LOD map](report/figures/algorithms/analytical_lodmap.png)<br>7.25 ms render · 1.12 s compress · ~376 MFLOP est. |![glass](report/figures/algorithms/analytical_glass.png)<br>53.66 ms render · 1.12 s compress · ~1.48 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/analytical_lod0.png)<br>25.02 ms render · 1.12 s compress · ~376 MFLOP est. | ![LOD 0 difference](report/figures/algorithms/analytical_diff.png)<br>25.02 ms render · 1.12 s compress · ~376 MFLOP est. | ![LOD 0 glass](report/figures/algorithms/analytical_glass.png)<br>53.66 ms render · 1.12 s compress · ~1.48 GFLOP est. | 0.028705 | 0.123166 | 42.60 | 0.6900 |

### `hybrid` — Analytical base + adaptive trilinear residuals

Core payload **6753.2 KB** (1.21× vs grid) · surface RMS **0.001511** · surface max **0.013071** · normal mean **9.13°** · IoU **0.9898** · compression time **1.61 s** · **5 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/hybrid_lod.mp4) · 101.7 KB · [Glass 8+8 MP4](web/media/animations/hybrid_lod_glass.mp4) · 583.7 KB · 5 LODs · 192 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 8.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/hybrid_render.png)<br>28.78 ms render · 1.61 s compress · ~452 MFLOP est. | ![difference](report/figures/algorithms/hybrid_diff.png)<br>28.78 ms render · 1.61 s compress · ~452 MFLOP est. | ![LOD map](report/figures/algorithms/hybrid_lodmap.png)<br>8.81 ms render · 1.61 s compress · ~403 MFLOP est. |![glass](report/figures/algorithms/hybrid_glass.png)<br>98.09 ms render · 1.61 s compress · ~1.70 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/hybrid_lod0.png)<br>~22.26 ms render · 1.61 s compress · ~350 MFLOP est. | ![LOD 0 difference](report/figures/lod/hybrid_lod0_diff.png)<br>9.75 ms render · 1.61 s compress · ~350 MFLOP est. | ![LOD 0 glass](report/figures/lod/hybrid_lod0_glass.png)<br>65.38 ms render · 1.61 s compress · ~1.78 GFLOP est. | 0.028705 | 0.123166 | 42.60 | 0.6900 |
| 1 | ![LOD 1 basic](report/figures/lod/hybrid_lod1.png)<br>~23.51 ms render · 1.61 s compress · ~370 MFLOP est. | ![LOD 1 difference](report/figures/lod/hybrid_lod1_diff.png)<br>9.10 ms render · 1.61 s compress · ~370 MFLOP est. | ![LOD 1 glass](report/figures/lod/hybrid_lod1_glass.png)<br>79.74 ms render · 1.61 s compress · ~1.65 GFLOP est. | 0.022375 | 0.092747 | 35.90 | 0.8026 |
| 2 | ![LOD 2 basic](report/figures/lod/hybrid_lod2.png)<br>~24.10 ms render · 1.61 s compress · ~379 MFLOP est. | ![LOD 2 difference](report/figures/lod/hybrid_lod2_diff.png)<br>8.54 ms render · 1.61 s compress · ~379 MFLOP est. | ![LOD 2 glass](report/figures/lod/hybrid_lod2_glass.png)<br>83.46 ms render · 1.61 s compress · ~1.63 GFLOP est. | 0.012158 | 0.062120 | 25.25 | 0.8990 |
| 3 | ![LOD 3 basic](report/figures/lod/hybrid_lod3.png)<br>~25.31 ms render · 1.61 s compress · ~398 MFLOP est. | ![LOD 3 difference](report/figures/lod/hybrid_lod3_diff.png)<br>8.79 ms render · 1.61 s compress · ~398 MFLOP est. | ![LOD 3 glass](report/figures/lod/hybrid_lod3_glass.png)<br>89.17 ms render · 1.61 s compress · ~1.64 GFLOP est. | 0.004824 | 0.028934 | 15.60 | 0.9654 |
| 4 | ![LOD 4 basic](report/figures/lod/hybrid_lod4.png)<br>28.78 ms render · 1.61 s compress · ~452 MFLOP est. | ![LOD 4 difference](report/figures/algorithms/hybrid_diff.png)<br>28.78 ms render · 1.61 s compress · ~452 MFLOP est. | ![LOD 4 glass](report/figures/algorithms/hybrid_glass.png)<br>98.09 ms render · 1.61 s compress · ~1.70 GFLOP est. | 0.001511 | 0.013071 | 9.13 | 0.9898 |

### `predictive` — Predictive block vector coding

Core payload **3256.6 KB** (2.52× vs grid) · surface RMS **0.000300** · surface max **0.004590** · normal mean **4.47°** · IoU **0.9999** · compression time **2.76 s** · **2 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/predictive_lod.mp4) · 27.7 KB · [Glass 8+8 MP4](web/media/animations/predictive_lod_glass.mp4) · 88.1 KB · 2 LODs · 48 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 2.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/predictive_render.png)<br>10.89 ms render · 2.76 s compress · ~150 MFLOP est. | ![difference](report/figures/algorithms/predictive_diff.png)<br>10.89 ms render · 2.76 s compress · ~150 MFLOP est. | ![LOD map](report/figures/algorithms/predictive_lodmap.png)<br>1.62 ms render · 2.76 s compress · ~150 MFLOP est. |![glass](report/figures/algorithms/predictive_glass.png)<br>19.96 ms render · 2.76 s compress · ~590 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/predictive_lod0.png)<br>~10.89 ms render · 2.76 s compress · ~150 MFLOP est. | ![LOD 0 difference](report/figures/lod/predictive_lod0_diff.png)<br>1.40 ms render · 2.76 s compress · ~150 MFLOP est. | ![LOD 0 glass](report/figures/lod/predictive_lod0_glass.png)<br>15.35 ms render · 2.76 s compress · ~590 MFLOP est. | 0.000681 | 0.007760 | 6.18 | 0.9973 |
| 1 | ![LOD 1 basic](report/figures/lod/predictive_lod1.png)<br>10.89 ms render · 2.76 s compress · ~150 MFLOP est. | ![LOD 1 difference](report/figures/algorithms/predictive_diff.png)<br>10.89 ms render · 2.76 s compress · ~150 MFLOP est. | ![LOD 1 glass](report/figures/algorithms/predictive_glass.png)<br>19.96 ms render · 2.76 s compress · ~590 MFLOP est. | 0.000300 | 0.004590 | 4.47 | 0.9999 |

### `block_transform` — Block transform (DCT / Haar / lifting)

Core payload **505.4 KB** (16.21× vs grid) · surface RMS **0.000526** · surface max **0.005066** · normal mean **6.08°** · IoU **0.9964** · compression time **3.78 s** · **3 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/block_transform_lod.mp4) · 35.5 KB · [Glass 8+8 MP4](web/media/animations/block_transform_lod_glass.mp4) · 185.5 KB · 3 LODs · 96 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 4.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/block_transform_render.png)<br>14.16 ms render · 3.78 s compress · ~150 MFLOP est. | ![difference](report/figures/algorithms/block_transform_diff.png)<br>14.16 ms render · 3.78 s compress · ~150 MFLOP est. | ![LOD map](report/figures/algorithms/block_transform_lodmap.png)<br>1.43 ms render · 3.78 s compress · ~150 MFLOP est. |![glass](report/figures/algorithms/block_transform_glass.png)<br>19.44 ms render · 3.78 s compress · ~590 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/block_transform_lod0.png)<br>~14.16 ms render · 3.78 s compress · ~150 MFLOP est. | ![LOD 0 difference](report/figures/lod/block_transform_lod0_diff.png)<br>1.62 ms render · 3.78 s compress · ~150 MFLOP est. | ![LOD 0 glass](report/figures/lod/block_transform_lod0_glass.png)<br>15.97 ms render · 3.78 s compress · ~589 MFLOP est. | 0.001764 | 0.014185 | 11.91 | 0.9851 |
| 1 | ![LOD 1 basic](report/figures/lod/block_transform_lod1.png)<br>~14.16 ms render · 3.78 s compress · ~150 MFLOP est. | ![LOD 1 difference](report/figures/lod/block_transform_lod1_diff.png)<br>1.69 ms render · 3.78 s compress · ~150 MFLOP est. | ![LOD 1 glass](report/figures/lod/block_transform_lod1_glass.png)<br>15.40 ms render · 3.78 s compress · ~590 MFLOP est. | 0.000661 | 0.005341 | 6.70 | 0.9956 |
| 2 | ![LOD 2 basic](report/figures/lod/block_transform_lod2.png)<br>14.16 ms render · 3.78 s compress · ~150 MFLOP est. | ![LOD 2 difference](report/figures/algorithms/block_transform_diff.png)<br>14.16 ms render · 3.78 s compress · ~150 MFLOP est. | ![LOD 2 glass](report/figures/algorithms/block_transform_glass.png)<br>19.44 ms render · 3.78 s compress · ~590 MFLOP est. | 0.000526 | 0.005066 | 6.08 | 0.9964 |

### `gpu_texture` — Direct BC4 texture

Core payload **1025.1 KB** (7.99× vs grid) · surface RMS **0.000740** · surface max **0.004749** · normal mean **9.27°** · IoU **0.9942** · compression time **1.61 s** · **1 exported LOD**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/gpu_texture_lod.mp4) · 23.0 KB · [Glass 8+8 MP4](web/media/animations/gpu_texture_lod_glass.mp4) · 30.9 KB · 1 LOD · 24 frames · 480×360 @ 24 fps · single LOD · static 1 s clip

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/gpu_texture_render.png)<br>17.40 ms render · 1.61 s compress · ~425 MFLOP est. | ![difference](report/figures/algorithms/gpu_texture_diff.png)<br>17.40 ms render · 1.61 s compress · ~425 MFLOP est. | ![LOD map](report/figures/algorithms/gpu_texture_lodmap.png)<br>3.06 ms render · 1.61 s compress · ~425 MFLOP est. |![glass](report/figures/algorithms/gpu_texture_glass.png)<br>34.54 ms render · 1.61 s compress · ~1.68 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/gpu_texture_lod0.png)<br>17.40 ms render · 1.61 s compress · ~425 MFLOP est. | ![LOD 0 difference](report/figures/algorithms/gpu_texture_diff.png)<br>17.40 ms render · 1.61 s compress · ~425 MFLOP est. | ![LOD 0 glass](report/figures/algorithms/gpu_texture_glass.png)<br>34.54 ms render · 1.61 s compress · ~1.68 GFLOP est. | 0.000740 | 0.004749 | 9.27 | 0.9942 |

### `lifting_wavelet` — CDF lifting wavelets

Core payload **584.2 KB** (14.02× vs grid) · surface RMS **0.000670** · surface max **0.005465** · normal mean **6.78°** · IoU **0.9955** · compression time **6.95 s** · **3 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/lifting_wavelet_lod.mp4) · 40.9 KB · [Glass 8+8 MP4](web/media/animations/lifting_wavelet_lod_glass.mp4) · 214.9 KB · 3 LODs · 96 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 4.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/lifting_wavelet_render.png)<br>14.44 ms render · 6.95 s compress · ~150 MFLOP est. | ![difference](report/figures/algorithms/lifting_wavelet_diff.png)<br>14.44 ms render · 6.95 s compress · ~150 MFLOP est. | ![LOD map](report/figures/algorithms/lifting_wavelet_lodmap.png)<br>1.52 ms render · 6.95 s compress · ~150 MFLOP est. |![glass](report/figures/algorithms/lifting_wavelet_glass.png)<br>23.56 ms render · 6.95 s compress · ~589 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/lifting_wavelet_lod0.png)<br>~14.44 ms render · 6.95 s compress · ~150 MFLOP est. | ![LOD 0 difference](report/figures/lod/lifting_wavelet_lod0_diff.png)<br>1.65 ms render · 6.95 s compress · ~150 MFLOP est. | ![LOD 0 glass](report/figures/lod/lifting_wavelet_lod0_glass.png)<br>17.99 ms render · 6.95 s compress · ~593 MFLOP est. | 0.003090 | 0.022349 | 15.74 | 0.9733 |
| 1 | ![LOD 1 basic](report/figures/lod/lifting_wavelet_lod1.png)<br>~14.44 ms render · 6.95 s compress · ~150 MFLOP est. | ![LOD 1 difference](report/figures/lod/lifting_wavelet_lod1_diff.png)<br>1.61 ms render · 6.95 s compress · ~150 MFLOP est. | ![LOD 1 glass](report/figures/lod/lifting_wavelet_lod1_glass.png)<br>15.34 ms render · 6.95 s compress · ~589 MFLOP est. | 0.000913 | 0.006649 | 7.80 | 0.9927 |
| 2 | ![LOD 2 basic](report/figures/lod/lifting_wavelet_lod2.png)<br>14.44 ms render · 6.95 s compress · ~150 MFLOP est. | ![LOD 2 difference](report/figures/algorithms/lifting_wavelet_diff.png)<br>14.44 ms render · 6.95 s compress · ~150 MFLOP est. | ![LOD 2 glass](report/figures/algorithms/lifting_wavelet_glass.png)<br>23.56 ms render · 6.95 s compress · ~589 MFLOP est. | 0.000670 | 0.005465 | 6.78 | 0.9955 |

### `tensor_train` — Tensor-train low-rank blocks

Core payload **579.7 KB** (14.13× vs grid) · surface RMS **0.000430** · surface max **0.005133** · normal mean **5.44°** · IoU **0.9984** · compression time **1.85 s** · **2 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/tensor_train_lod.mp4) · 37.0 KB · [Glass 8+8 MP4](web/media/animations/tensor_train_lod_glass.mp4) · 141.5 KB · 2 LODs · 48 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 2.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/tensor_train_render.png)<br>13.68 ms render · 1.85 s compress · ~150 MFLOP est. | ![difference](report/figures/algorithms/tensor_train_diff.png)<br>13.68 ms render · 1.85 s compress · ~150 MFLOP est. | ![LOD map](report/figures/algorithms/tensor_train_lodmap.png)<br>1.57 ms render · 1.85 s compress · ~150 MFLOP est. |![glass](report/figures/algorithms/tensor_train_glass.png)<br>22.98 ms render · 1.85 s compress · ~590 MFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/tensor_train_lod0.png)<br>~13.68 ms render · 1.85 s compress · ~150 MFLOP est. | ![LOD 0 difference](report/figures/lod/tensor_train_lod0_diff.png)<br>1.41 ms render · 1.85 s compress · ~150 MFLOP est. | ![LOD 0 glass](report/figures/lod/tensor_train_lod0_glass.png)<br>19.48 ms render · 1.85 s compress · ~588 MFLOP est. | 0.004590 | 0.026985 | 15.81 | 0.9661 |
| 1 | ![LOD 1 basic](report/figures/lod/tensor_train_lod1.png)<br>13.68 ms render · 1.85 s compress · ~150 MFLOP est. | ![LOD 1 difference](report/figures/algorithms/tensor_train_diff.png)<br>13.68 ms render · 1.85 s compress · ~150 MFLOP est. | ![LOD 1 glass](report/figures/algorithms/tensor_train_glass.png)<br>22.98 ms render · 1.85 s compress · ~590 MFLOP est. | 0.000430 | 0.005133 | 5.44 | 0.9984 |

### `adaptive` — Adaptive multi-codec hierarchy

Core payload **1239.0 KB** (6.61× vs grid) · surface RMS **0.001116** · surface max **0.005866** · normal mean **7.56°** · IoU **0.9898** · compression time **20.37 s** · **5 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/adaptive_lod.mp4) · 96.8 KB · [Glass 8+8 MP4](web/media/animations/adaptive_lod_glass.mp4) · 417.4 KB · 5 LODs · 192 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 8.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/adaptive_render.png)<br>134.37 ms render · 20.37 s compress · ~645 MFLOP est. | ![difference](report/figures/algorithms/adaptive_diff.png)<br>134.37 ms render · 20.37 s compress · ~645 MFLOP est. | ![LOD map](report/figures/algorithms/adaptive_lodmap.png)<br>81.46 ms render · 20.37 s compress · ~570 MFLOP est. |![glass](report/figures/algorithms/adaptive_glass.png)<br>232.69 ms render · 20.37 s compress · ~1.36 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/adaptive_lod0.png)<br>~39.96 ms render · 20.37 s compress · ~192 MFLOP est. | ![LOD 0 difference](report/figures/lod/adaptive_lod0_diff.png)<br>27.72 ms render · 20.37 s compress · ~192 MFLOP est. | ![LOD 0 glass](report/figures/lod/adaptive_lod0_glass.png)<br>94.94 ms render · 20.37 s compress · ~927 MFLOP est. | 0.031499 | 0.131336 | 42.39 | 0.6843 |
| 1 | ![LOD 1 basic](report/figures/lod/adaptive_lod1.png)<br>~77.72 ms render · 20.37 s compress · ~373 MFLOP est. | ![LOD 1 difference](report/figures/lod/adaptive_lod1_diff.png)<br>26.35 ms render · 20.37 s compress · ~373 MFLOP est. | ![LOD 1 glass](report/figures/lod/adaptive_lod1_glass.png)<br>62.67 ms render · 20.37 s compress · ~1.04 GFLOP est. | 0.013576 | 0.052984 | 22.05 | 0.8752 |
| 2 | ![LOD 2 basic](report/figures/lod/adaptive_lod2.png)<br>~96.60 ms render · 20.37 s compress · ~464 MFLOP est. | ![LOD 2 difference](report/figures/lod/adaptive_lod2_diff.png)<br>46.44 ms render · 20.37 s compress · ~464 MFLOP est. | ![LOD 2 glass](report/figures/lod/adaptive_lod2_glass.png)<br>115.82 ms render · 20.37 s compress · ~1.18 GFLOP est. | 0.004360 | 0.022191 | 13.48 | 0.9577 |
| 3 | ![LOD 3 basic](report/figures/lod/adaptive_lod3.png)<br>~115.49 ms render · 20.37 s compress · ~554 MFLOP est. | ![LOD 3 difference](report/figures/lod/adaptive_lod3_diff.png)<br>71.38 ms render · 20.37 s compress · ~554 MFLOP est. | ![LOD 3 glass](report/figures/lod/adaptive_lod3_glass.png)<br>185.06 ms render · 20.37 s compress · ~1.27 GFLOP est. | 0.001564 | 0.009925 | 8.62 | 0.9823 |
| 4 | ![LOD 4 basic](report/figures/lod/adaptive_lod4.png)<br>134.37 ms render · 20.37 s compress · ~645 MFLOP est. | ![LOD 4 difference](report/figures/algorithms/adaptive_diff.png)<br>134.37 ms render · 20.37 s compress · ~645 MFLOP est. | ![LOD 4 glass](report/figures/algorithms/adaptive_glass.png)<br>232.69 ms render · 20.37 s compress · ~1.36 GFLOP est. | 0.001116 | 0.005866 | 7.56 | 0.9898 |

### `neural_evolutionary` — Neural-evolutionary analytical hierarchy

Core payload **471.6 KB** (17.37× vs grid) · surface RMS **0.001121** · surface max **0.009030** · normal mean **9.45°** · IoU **0.9910** · compression time **15.87 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_evolutionary_lod.mp4) · 135.5 KB · [Glass 8+8 MP4](web/media/animations/neural_evolutionary_lod_glass.mp4) · 785.1 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_evolutionary_render.png)<br>618.77 ms render · 15.87 s compress · ~1.52 GFLOP est. | ![difference](report/figures/algorithms/neural_evolutionary_diff.png)<br>618.77 ms render · 15.87 s compress · ~1.52 GFLOP est. | ![LOD map](report/figures/algorithms/neural_evolutionary_lodmap.png)<br>618.59 ms render · 15.87 s compress · ~1.33 GFLOP est. |![glass](report/figures/algorithms/neural_evolutionary_glass.png)<br>1636.48 ms render · 15.87 s compress · ~2.94 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_evolutionary_lod0.png)<br>30.97 ms render · 15.87 s compress · ~204 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_evolutionary_lod0_diff.png)<br>28.23 ms render · 15.87 s compress · ~204 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_evolutionary_lod0_glass.png)<br>85.26 ms render · 15.87 s compress · ~1.24 GFLOP est. | 0.103794 | 0.345392 | 58.41 | 0.3232 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_evolutionary_lod1.png)<br>105.75 ms render · 15.87 s compress · ~467 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_evolutionary_lod1_diff.png)<br>103.40 ms render · 15.87 s compress · ~467 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_evolutionary_lod1_glass.png)<br>334.61 ms render · 15.87 s compress · ~2.35 GFLOP est. | 0.061179 | 0.345392 | 56.04 | 0.4311 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_evolutionary_lod2.png)<br>231.20 ms render · 15.87 s compress · ~730 MFLOP est. | ![LOD 2 difference](report/figures/lod/neural_evolutionary_lod2_diff.png)<br>229.57 ms render · 15.87 s compress · ~730 MFLOP est. | ![LOD 2 glass](report/figures/lod/neural_evolutionary_lod2_glass.png)<br>672.45 ms render · 15.87 s compress · ~2.59 GFLOP est. | 0.010099 | 0.122124 | 34.37 | 0.8181 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_evolutionary_lod3.png)<br>365.44 ms render · 15.87 s compress · ~993 MFLOP est. | ![LOD 3 difference](report/figures/lod/neural_evolutionary_lod3_diff.png)<br>364.36 ms render · 15.87 s compress · ~993 MFLOP est. | ![LOD 3 glass](report/figures/lod/neural_evolutionary_lod3_glass.png)<br>1049.11 ms render · 15.87 s compress · ~2.66 GFLOP est. | 0.004349 | 0.071458 | 18.24 | 0.9546 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_evolutionary_lod4.png)<br>545.68 ms render · 15.87 s compress · ~1.26 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_evolutionary_lod4_diff.png)<br>545.83 ms render · 15.87 s compress · ~1.26 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_evolutionary_lod4_glass.png)<br>1439.37 ms render · 15.87 s compress · ~2.72 GFLOP est. | 0.001863 | 0.035653 | 11.40 | 0.9892 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_evolutionary_lod5.png)<br>618.77 ms render · 15.87 s compress · ~1.52 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_evolutionary_diff.png)<br>618.77 ms render · 15.87 s compress · ~1.52 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_evolutionary_glass.png)<br>1636.48 ms render · 15.87 s compress · ~2.94 GFLOP est. | 0.001121 | 0.009030 | 9.45 | 0.9910 |

### `neural_lod_mimic` — Neural LOD mimic — per-octree-LOD neural SDF distillation

Core payload **345.1 KB** (23.74× vs grid) · surface RMS **0.001700** · surface max **0.007521** · normal mean **11.40°** · IoU **0.9983** · compression time **10.16 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_lod_mimic_lod.mp4) · 80.8 KB · [Glass 8+8 MP4](web/media/animations/neural_lod_mimic_lod_glass.mp4) · 445.1 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_lod_mimic_render.png)<br>644.64 ms render · 10.16 s compress · ~1.27 GFLOP est. | ![difference](report/figures/algorithms/neural_lod_mimic_diff.png)<br>644.64 ms render · 10.16 s compress · ~1.27 GFLOP est. | ![LOD map](report/figures/algorithms/neural_lod_mimic_lodmap.png)<br>643.47 ms render · 10.16 s compress · ~1.01 GFLOP est. |![glass](report/figures/algorithms/neural_lod_mimic_glass.png)<br>2049.63 ms render · 10.16 s compress · ~2.76 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_lod_mimic_lod0.png)<br>47.73 ms render · 10.16 s compress · ~177 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_lod_mimic_lod0_diff.png)<br>45.16 ms render · 10.16 s compress · ~177 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_lod_mimic_lod0_glass.png)<br>137.89 ms render · 10.16 s compress · ~1.08 GFLOP est. | 0.025758 | 0.098580 | 33.71 | 0.8439 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_lod_mimic_lod1.png)<br>85.54 ms render · 10.16 s compress · ~359 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_lod_mimic_lod1_diff.png)<br>83.41 ms render · 10.16 s compress · ~359 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_lod_mimic_lod1_glass.png)<br>254.32 ms render · 10.16 s compress · ~1.33 GFLOP est. | 0.025210 | 0.098580 | 32.92 | 0.8405 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_lod_mimic_lod2.png)<br>213.00 ms render · 10.16 s compress · ~541 MFLOP est. | ![LOD 2 difference](report/figures/lod/neural_lod_mimic_lod2_diff.png)<br>210.66 ms render · 10.16 s compress · ~541 MFLOP est. | ![LOD 2 glass](report/figures/lod/neural_lod_mimic_lod2_glass.png)<br>727.07 ms render · 10.16 s compress · ~1.99 GFLOP est. | 0.012021 | 0.063666 | 29.27 | 0.9120 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_lod_mimic_lod3.png)<br>567.72 ms render · 10.16 s compress · ~905 MFLOP est. | ![LOD 3 difference](report/figures/lod/neural_lod_mimic_lod3_diff.png)<br>567.41 ms render · 10.16 s compress · ~905 MFLOP est. | ![LOD 3 glass](report/figures/lod/neural_lod_mimic_lod3_glass.png)<br>1757.36 ms render · 10.16 s compress · ~2.41 GFLOP est. | 0.002273 | 0.016493 | 15.97 | 0.9950 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_lod_mimic_lod4.png)<br>641.80 ms render · 10.16 s compress · ~1.09 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_lod_mimic_lod4_diff.png)<br>642.09 ms render · 10.16 s compress · ~1.09 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_lod_mimic_lod4_glass.png)<br>2017.04 ms render · 10.16 s compress · ~2.58 GFLOP est. | 0.001717 | 0.008157 | 11.17 | 0.9983 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_lod_mimic_lod5.png)<br>644.64 ms render · 10.16 s compress · ~1.27 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_lod_mimic_diff.png)<br>644.64 ms render · 10.16 s compress · ~1.27 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_lod_mimic_glass.png)<br>2049.63 ms render · 10.16 s compress · ~2.76 GFLOP est. | 0.001700 | 0.007521 | 11.40 | 0.9983 |

### `neural_lod_mimic_normal` — Neural LOD mimic + normal — normal-aware per-octree-LOD neural SDF distillation

Core payload **345.1 KB** (23.74× vs grid) · surface RMS **0.001477** · surface max **0.006808** · normal mean **9.63°** · IoU **1.0000** · compression time **37.80 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_lod_mimic_normal_lod.mp4) · 80.8 KB · [Glass 8+8 MP4](web/media/animations/neural_lod_mimic_normal_lod_glass.mp4) · 445.6 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_lod_mimic_normal_render.png)<br>655.94 ms render · 37.80 s compress · ~1.27 GFLOP est. | ![difference](report/figures/algorithms/neural_lod_mimic_normal_diff.png)<br>655.94 ms render · 37.80 s compress · ~1.27 GFLOP est. | ![LOD map](report/figures/algorithms/neural_lod_mimic_normal_lodmap.png)<br>656.24 ms render · 37.80 s compress · ~1.01 GFLOP est. |![glass](report/figures/algorithms/neural_lod_mimic_normal_glass.png)<br>2064.60 ms render · 37.80 s compress · ~2.77 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_lod_mimic_normal_lod0.png)<br>47.62 ms render · 37.80 s compress · ~177 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_lod_mimic_normal_lod0_diff.png)<br>45.23 ms render · 37.80 s compress · ~177 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_lod_mimic_normal_lod0_glass.png)<br>138.03 ms render · 37.80 s compress · ~1.08 GFLOP est. | 0.025758 | 0.098580 | 33.71 | 0.8439 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_lod_mimic_normal_lod1.png)<br>85.19 ms render · 37.80 s compress · ~360 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_lod_mimic_normal_lod1_diff.png)<br>83.54 ms render · 37.80 s compress · ~360 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_lod_mimic_normal_lod1_glass.png)<br>254.72 ms render · 37.80 s compress · ~1.33 GFLOP est. | 0.025210 | 0.098580 | 32.92 | 0.8405 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_lod_mimic_normal_lod2.png)<br>212.46 ms render · 37.80 s compress · ~542 MFLOP est. | ![LOD 2 difference](report/figures/lod/neural_lod_mimic_normal_lod2_diff.png)<br>211.66 ms render · 37.80 s compress · ~542 MFLOP est. | ![LOD 2 glass](report/figures/lod/neural_lod_mimic_normal_lod2_glass.png)<br>726.71 ms render · 37.80 s compress · ~2.00 GFLOP est. | 0.012021 | 0.063666 | 29.27 | 0.9120 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_lod_mimic_normal_lod3.png)<br>577.55 ms render · 37.80 s compress · ~907 MFLOP est. | ![LOD 3 difference](report/figures/lod/neural_lod_mimic_normal_lod3_diff.png)<br>578.74 ms render · 37.80 s compress · ~907 MFLOP est. | ![LOD 3 glass](report/figures/lod/neural_lod_mimic_normal_lod3_glass.png)<br>1777.94 ms render · 37.80 s compress · ~2.42 GFLOP est. | 0.002140 | 0.016493 | 15.02 | 0.9967 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_lod_mimic_normal_lod4.png)<br>654.48 ms render · 37.80 s compress · ~1.09 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_lod_mimic_normal_lod4_diff.png)<br>654.44 ms render · 37.80 s compress · ~1.09 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_lod_mimic_normal_lod4_glass.png)<br>2031.41 ms render · 37.80 s compress · ~2.59 GFLOP est. | 0.001496 | 0.008157 | 8.98 | 1.0000 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_lod_mimic_normal_lod5.png)<br>655.94 ms render · 37.80 s compress · ~1.27 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_lod_mimic_normal_diff.png)<br>655.94 ms render · 37.80 s compress · ~1.27 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_lod_mimic_normal_glass.png)<br>2064.60 ms render · 37.80 s compress · ~2.77 GFLOP est. | 0.001477 | 0.006808 | 9.63 | 1.0000 |

### `neural_lod_mimic_lipschitz` — Neural LOD mimic + normal + Lipschitz — 1-Lipschitz/eikonal-constrained normal-aware per-octree-LOD neural SDF distillation

Core payload **345.1 KB** (23.74× vs grid) · surface RMS **0.004779** · surface max **0.017240** · normal mean **12.70°** · IoU **0.9884** · compression time **107.72 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_lod_mimic_lipschitz_lod.mp4) · 72.8 KB · [Glass 8+8 MP4](web/media/animations/neural_lod_mimic_lipschitz_lod_glass.mp4) · 389.6 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_lod_mimic_lipschitz_render.png)<br>693.77 ms render · 107.72 s compress · ~1.35 GFLOP est. | ![difference](report/figures/algorithms/neural_lod_mimic_lipschitz_diff.png)<br>693.77 ms render · 107.72 s compress · ~1.35 GFLOP est. | ![LOD map](report/figures/algorithms/neural_lod_mimic_lipschitz_lodmap.png)<br>694.18 ms render · 107.72 s compress · ~1.04 GFLOP est. |![glass](report/figures/algorithms/neural_lod_mimic_lipschitz_glass.png)<br>3122.59 ms render · 107.72 s compress · ~3.71 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_lod_mimic_lipschitz_lod0.png)<br>88.23 ms render · 107.72 s compress · ~85 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_lod_mimic_lipschitz_lod0_diff.png)<br>85.12 ms render · 107.72 s compress · ~85 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_lod_mimic_lipschitz_lod0_glass.png)<br>207.09 ms render · 107.72 s compress · ~3.74 GFLOP est. | 0.020528 | 0.062614 | 34.40 | 0.8488 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_lod_mimic_lipschitz_lod1.png)<br>161.11 ms render · 107.72 s compress · ~295 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_lod_mimic_lipschitz_lod1_diff.png)<br>158.53 ms render · 107.72 s compress · ~295 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_lod_mimic_lipschitz_lod1_glass.png)<br>395.15 ms render · 107.72 s compress · ~3.78 GFLOP est. | 0.020440 | 0.062614 | 34.12 | 0.8505 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_lod_mimic_lipschitz_lod2.png)<br>276.07 ms render · 107.72 s compress · ~506 MFLOP est. | ![LOD 2 difference](report/figures/lod/neural_lod_mimic_lipschitz_lod2_diff.png)<br>273.99 ms render · 107.72 s compress · ~506 MFLOP est. | ![LOD 2 glass](report/figures/lod/neural_lod_mimic_lipschitz_lod2_glass.png)<br>775.39 ms render · 107.72 s compress · ~3.41 GFLOP est. | 0.013219 | 0.044979 | 28.40 | 0.8953 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_lod_mimic_lipschitz_lod3.png)<br>598.71 ms render · 107.72 s compress · ~927 MFLOP est. | ![LOD 3 difference](report/figures/lod/neural_lod_mimic_lipschitz_lod3_diff.png)<br>596.26 ms render · 107.72 s compress · ~927 MFLOP est. | ![LOD 3 glass](report/figures/lod/neural_lod_mimic_lipschitz_lod3_glass.png)<br>2558.08 ms render · 107.72 s compress · ~3.32 GFLOP est. | 0.005032 | 0.017592 | 13.95 | 0.9834 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_lod_mimic_lipschitz_lod4.png)<br>693.18 ms render · 107.72 s compress · ~1.14 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_lod_mimic_lipschitz_lod4_diff.png)<br>691.05 ms render · 107.72 s compress · ~1.14 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_lod_mimic_lipschitz_lod4_glass.png)<br>3097.96 ms render · 107.72 s compress · ~3.50 GFLOP est. | 0.004780 | 0.016999 | 12.73 | 0.9884 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_lod_mimic_lipschitz_lod5.png)<br>693.77 ms render · 107.72 s compress · ~1.35 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_lod_mimic_lipschitz_diff.png)<br>693.77 ms render · 107.72 s compress · ~1.35 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_lod_mimic_lipschitz_glass.png)<br>3122.59 ms render · 107.72 s compress · ~3.71 GFLOP est. | 0.004779 | 0.017240 | 12.70 | 0.9884 |

### `neural_lod_mimic_lipschitz_interp` — Interpolation-aware Neural LOD mimic + normal + Lipschitz — interpolation-optimized LOD cutoff schedule (0/2/3/4/5/6), smoothstep octree blending, coupled adjacent-LOD blend loss and four-pass endpoint/interpolation residual refit over 1-Lipschitz-constrained analytical FLDD type 14

Core payload **345.1 KB** (23.74× vs grid) · surface RMS **0.001547** · surface max **0.007482** · normal mean **10.36°** · IoU **0.9983** · compression time **297.41 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_lod_mimic_lipschitz_interp_lod.mp4) · 82.8 KB · [Glass 8+8 MP4](web/media/animations/neural_lod_mimic_lipschitz_interp_lod_glass.mp4) · 471.0 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_lod_mimic_lipschitz_interp_render.png)<br>945.63 ms render · 297.41 s compress · ~1.79 GFLOP est. | ![difference](report/figures/algorithms/neural_lod_mimic_lipschitz_interp_diff.png)<br>945.63 ms render · 297.41 s compress · ~1.79 GFLOP est. | ![LOD map](report/figures/algorithms/neural_lod_mimic_lipschitz_interp_lodmap.png)<br>940.76 ms render · 297.41 s compress · ~1.35 GFLOP est. |![glass](report/figures/algorithms/neural_lod_mimic_lipschitz_interp_glass.png)<br>3776.49 ms render · 297.41 s compress · ~4.53 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod0.png)<br>119.92 ms render · 297.41 s compress · ~116 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod0_diff.png)<br>116.93 ms render · 297.41 s compress · ~116 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod0_glass.png)<br>264.73 ms render · 297.41 s compress · ~4.87 GFLOP est. | 0.020528 | 0.062614 | 34.40 | 0.8488 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod1.png)<br>369.23 ms render · 297.41 s compress · ~675 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod1_diff.png)<br>365.53 ms render · 297.41 s compress · ~675 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod1_glass.png)<br>1029.50 ms render · 297.41 s compress · ~4.48 GFLOP est. | 0.011090 | 0.045118 | 25.43 | 0.9086 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod2.png)<br>612.51 ms render · 297.41 s compress · ~955 MFLOP est. | ![LOD 2 difference](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod2_diff.png)<br>609.25 ms render · 297.41 s compress · ~955 MFLOP est. | ![LOD 2 glass](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod2_glass.png)<br>2037.00 ms render · 297.41 s compress · ~4.23 GFLOP est. | 0.004110 | 0.020338 | 16.59 | 0.9651 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod3.png)<br>841.53 ms render · 297.41 s compress · ~1.23 GFLOP est. | ![LOD 3 difference](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod3_diff.png)<br>839.17 ms render · 297.41 s compress · ~1.23 GFLOP est. | ![LOD 3 glass](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod3_glass.png)<br>3113.74 ms render · 297.41 s compress · ~4.03 GFLOP est. | 0.002047 | 0.016108 | 12.27 | 0.9950 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod4.png)<br>945.31 ms render · 297.41 s compress · ~1.51 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod4_diff.png)<br>940.91 ms render · 297.41 s compress · ~1.51 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod4_glass.png)<br>3754.66 ms render · 297.41 s compress · ~4.25 GFLOP est. | 0.001544 | 0.007482 | 10.38 | 0.9983 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_lod_mimic_lipschitz_interp_lod5.png)<br>945.63 ms render · 297.41 s compress · ~1.79 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_lod_mimic_lipschitz_interp_diff.png)<br>945.63 ms render · 297.41 s compress · ~1.79 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_lod_mimic_lipschitz_interp_glass.png)<br>3776.49 ms render · 297.41 s compress · ~4.53 GFLOP est. | 0.001547 | 0.007482 | 10.36 | 0.9983 |

### `neural_evolutionary_lod_mimic` — Neural evolutionary + NLM — evolved octree warm start + NLM multi-ellipsoid root distillation with all NLM techniques (normal-aware Lipschitz/eikonal students, conservative root, smoothstep blending, six-pass interpolation-aware refit and descriptor lip) in FLDD type 14

Core payload **472.1 KB** (17.35× vs grid) · surface RMS **0.001244** · surface max **0.009887** · normal mean **9.67°** · IoU **1.0000** · compression time **384.05 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_evolutionary_lod_mimic_lod.mp4) · 106.6 KB · [Glass 8+8 MP4](web/media/animations/neural_evolutionary_lod_mimic_lod_glass.mp4) · 647.9 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_evolutionary_lod_mimic_render.png)<br>1948.09 ms render · 384.05 s compress · ~2.20 GFLOP est. | ![difference](report/figures/algorithms/neural_evolutionary_lod_mimic_diff.png)<br>1948.09 ms render · 384.05 s compress · ~2.20 GFLOP est. | ![LOD map](report/figures/algorithms/neural_evolutionary_lod_mimic_lodmap.png)<br>1944.05 ms render · 384.05 s compress · ~1.92 GFLOP est. |![glass](report/figures/algorithms/neural_evolutionary_lod_mimic_glass.png)<br>5520.04 ms render · 384.05 s compress · ~4.71 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_evolutionary_lod_mimic_lod0.png)<br>684.11 ms render · 384.05 s compress · ~224 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_evolutionary_lod_mimic_lod0_diff.png)<br>500.29 ms render · 384.05 s compress · ~224 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_evolutionary_lod_mimic_lod0_glass.png)<br>1002.44 ms render · 384.05 s compress · ~6.35 GFLOP est. | 0.017003 | 0.061877 | 42.54 | 0.8289 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_evolutionary_lod_mimic_lod1.png)<br>719.21 ms render · 384.05 s compress · ~619 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_evolutionary_lod_mimic_lod1_diff.png)<br>671.37 ms render · 384.05 s compress · ~619 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_evolutionary_lod_mimic_lod1_glass.png)<br>1449.85 ms render · 384.05 s compress · ~5.53 GFLOP est. | 0.015748 | 0.065607 | 39.35 | 0.8272 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_evolutionary_lod_mimic_lod2.png)<br>931.08 ms render · 384.05 s compress · ~1.02 GFLOP est. | ![LOD 2 difference](report/figures/lod/neural_evolutionary_lod_mimic_lod2_diff.png)<br>929.67 ms render · 384.05 s compress · ~1.02 GFLOP est. | ![LOD 2 glass](report/figures/lod/neural_evolutionary_lod_mimic_lod2_glass.png)<br>2016.57 ms render · 384.05 s compress · ~4.79 GFLOP est. | 0.009016 | 0.038635 | 32.01 | 0.8920 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_evolutionary_lod_mimic_lod3.png)<br>1311.86 ms render · 384.05 s compress · ~1.41 GFLOP est. | ![LOD 3 difference](report/figures/lod/neural_evolutionary_lod_mimic_lod3_diff.png)<br>1310.33 ms render · 384.05 s compress · ~1.41 GFLOP est. | ![LOD 3 glass](report/figures/lod/neural_evolutionary_lod_mimic_lod3_glass.png)<br>3338.12 ms render · 384.05 s compress · ~4.57 GFLOP est. | 0.003943 | 0.018126 | 22.42 | 0.9651 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_evolutionary_lod_mimic_lod4.png)<br>1740.81 ms render · 384.05 s compress · ~1.81 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_evolutionary_lod_mimic_lod4_diff.png)<br>1737.05 ms render · 384.05 s compress · ~1.81 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_evolutionary_lod_mimic_lod4_glass.png)<br>4741.73 ms render · 384.05 s compress · ~4.42 GFLOP est. | 0.001921 | 0.021090 | 13.46 | 0.9934 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_evolutionary_lod_mimic_lod5.png)<br>1948.09 ms render · 384.05 s compress · ~2.20 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_evolutionary_lod_mimic_diff.png)<br>1948.09 ms render · 384.05 s compress · ~2.20 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_evolutionary_lod_mimic_glass.png)<br>5520.04 ms render · 384.05 s compress · ~4.71 GFLOP est. | 0.001244 | 0.009887 | 9.67 | 1.0000 |

### `neural_evolutionary_mixed_lod_mimic` — Neural evolutionary + mixed-shape NLM — evolved octree warm start + mixed-shape LOD-0 root using all nine basic SDF primitive types (sphere, ellipsoid, box, rounded box, capsule, cylinder, cone, torus, plane) with optimized non-uniform scale and quaternion rotations + all NLM techniques in FLDD type 14

Core payload **472.8 KB** (17.33× vs grid) · surface RMS **0.001441** · surface max **0.008127** · normal mean **12.94°** · IoU **1.0000** · compression time **803.23 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_evolutionary_mixed_lod_mimic_lod.mp4) · 94.3 KB · [Glass 8+8 MP4](web/media/animations/neural_evolutionary_mixed_lod_mimic_lod_glass.mp4) · 630.9 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_evolutionary_mixed_lod_mimic_render.png)<br>2828.03 ms render · 803.23 s compress · ~1.64 GFLOP est. | ![difference](report/figures/algorithms/neural_evolutionary_mixed_lod_mimic_diff.png)<br>2828.03 ms render · 803.23 s compress · ~1.64 GFLOP est. | ![LOD map](report/figures/algorithms/neural_evolutionary_mixed_lod_mimic_lodmap.png)<br>2827.14 ms render · 803.23 s compress · ~1.43 GFLOP est. |![glass](report/figures/algorithms/neural_evolutionary_mixed_lod_mimic_glass.png)<br>9878.38 ms render · 803.23 s compress · ~3.83 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod0.png)<br>597.37 ms render · 803.23 s compress · ~149 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod0_diff.png)<br>594.98 ms render · 803.23 s compress · ~149 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod0_glass.png)<br>1512.09 ms render · 803.23 s compress · ~4.31 GFLOP est. | 0.010257 | 0.040160 | 23.84 | 0.9203 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod1.png)<br>879.66 ms render · 803.23 s compress · ~447 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod1_diff.png)<br>877.65 ms render · 803.23 s compress · ~447 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod1_glass.png)<br>2386.94 ms render · 803.23 s compress · ~4.32 GFLOP est. | 0.010499 | 0.039993 | 23.90 | 0.9103 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod2.png)<br>1299.48 ms render · 803.23 s compress · ~745 MFLOP est. | ![LOD 2 difference](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod2_diff.png)<br>1297.95 ms render · 803.23 s compress · ~745 MFLOP est. | ![LOD 2 glass](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod2_glass.png)<br>3809.86 ms render · 803.23 s compress · ~4.13 GFLOP est. | 0.007876 | 0.038690 | 23.07 | 0.9369 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod3.png)<br>1919.10 ms render · 803.23 s compress · ~1.04 GFLOP est. | ![LOD 3 difference](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod3_diff.png)<br>1918.29 ms render · 803.23 s compress · ~1.04 GFLOP est. | ![LOD 3 glass](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod3_glass.png)<br>5891.61 ms render · 803.23 s compress · ~3.90 GFLOP est. | 0.004200 | 0.020610 | 22.44 | 0.9751 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod4.png)<br>2498.25 ms render · 803.23 s compress · ~1.34 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod4_diff.png)<br>2494.55 ms render · 803.23 s compress · ~1.34 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod4_glass.png)<br>8084.48 ms render · 803.23 s compress · ~3.65 GFLOP est. | 0.002050 | 0.018878 | 16.94 | 0.9934 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_evolutionary_mixed_lod_mimic_lod5.png)<br>2828.03 ms render · 803.23 s compress · ~1.64 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_evolutionary_mixed_lod_mimic_diff.png)<br>2828.03 ms render · 803.23 s compress · ~1.64 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_evolutionary_mixed_lod_mimic_glass.png)<br>9878.38 ms render · 803.23 s compress · ~3.83 GFLOP est. | 0.001441 | 0.008127 | 12.94 | 1.0000 |

### `neural_evolutionary_skeleton_lod_mimic` — Neural evolutionary + rabbit-skeleton NLM — evolved octree warm start + detailed 69-joint/68-bone rabbit skeleton-anchored LOD-0 root (19-vertebra vertebral column, five rib pairs, rotated head and arms/legs, 25 shapes placed around bones using all nine basic SDF primitive types with non-uniform scale and quaternion rotations) + all NLM techniques in FLDD type 14; skeleton overlay shown in renders/videos

Core payload **473.4 KB** (17.30× vs grid) · surface RMS **0.001323** · surface max **0.007760** · normal mean **10.08°** · IoU **0.9983** · compression time **815.67 s** · **6 exported LODs**.

**LOD animations (default per material):** [Basic material MP4](web/media/animations/neural_evolutionary_skeleton_lod_mimic_lod.mp4) · 89.8 KB · [Glass 8+8 MP4](web/media/animations/neural_evolutionary_skeleton_lod_mimic_lod_glass.mp4) · 528.8 KB · 6 LODs · 240 frames · 480×360 @ 24 fps · ping-pong loop (1.00 s per transition · 10.00 s clip)

| Finest-LOD render (basic) | Signed difference map | Auto-LOD map | Glass 8+8 render |
|---|---|---|---|
| ![render](report/figures/algorithms/neural_evolutionary_skeleton_lod_mimic_render.png)<br>3631.75 ms render · 815.67 s compress · ~1.63 GFLOP est. | ![difference](report/figures/algorithms/neural_evolutionary_skeleton_lod_mimic_diff.png)<br>3631.75 ms render · 815.67 s compress · ~1.63 GFLOP est. | ![LOD map](report/figures/algorithms/neural_evolutionary_skeleton_lod_mimic_lodmap.png)<br>3630.15 ms render · 815.67 s compress · ~1.41 GFLOP est. |![glass](report/figures/algorithms/neural_evolutionary_skeleton_lod_mimic_glass.png)<br>13858.14 ms render · 815.67 s compress · ~3.93 GFLOP est. |

| LOD | Basic render | Difference map | Glass 8+8 | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | ![LOD 0 basic](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod0.png)<br>767.20 ms render · 815.67 s compress · ~131 MFLOP est. | ![LOD 0 difference](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod0_diff.png)<br>765.14 ms render · 815.67 s compress · ~131 MFLOP est. | ![LOD 0 glass](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod0_glass.png)<br>1993.21 ms render · 815.67 s compress · ~4.35 GFLOP est. | 0.010341 | 0.042944 | 22.64 | 0.9186 |
| 1 | ![LOD 1 basic](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod1.png)<br>1153.54 ms render · 815.67 s compress · ~431 MFLOP est. | ![LOD 1 difference](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod1_diff.png)<br>1151.46 ms render · 815.67 s compress · ~431 MFLOP est. | ![LOD 1 glass](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod1_glass.png)<br>3287.14 ms render · 815.67 s compress · ~4.61 GFLOP est. | 0.009794 | 0.043815 | 22.84 | 0.9219 |
| 2 | ![LOD 2 basic](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod2.png)<br>1650.97 ms render · 815.67 s compress · ~730 MFLOP est. | ![LOD 2 difference](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod2_diff.png)<br>1649.09 ms render · 815.67 s compress · ~730 MFLOP est. | ![LOD 2 glass](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod2_glass.png)<br>5003.28 ms render · 815.67 s compress · ~4.24 GFLOP est. | 0.007477 | 0.036469 | 21.33 | 0.9402 |
| 3 | ![LOD 3 basic](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod3.png)<br>2279.72 ms render · 815.67 s compress · ~1.03 GFLOP est. | ![LOD 3 difference](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod3_diff.png)<br>2277.43 ms render · 815.67 s compress · ~1.03 GFLOP est. | ![LOD 3 glass](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod3_glass.png)<br>7995.55 ms render · 815.67 s compress · ~3.98 GFLOP est. | 0.004152 | 0.025180 | 19.08 | 0.9801 |
| 4 | ![LOD 4 basic](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod4.png)<br>3256.36 ms render · 815.67 s compress · ~1.33 GFLOP est. | ![LOD 4 difference](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod4_diff.png)<br>3253.77 ms render · 815.67 s compress · ~1.33 GFLOP est. | ![LOD 4 glass](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod4_glass.png)<br>11544.24 ms render · 815.67 s compress · ~3.74 GFLOP est. | 0.001917 | 0.017316 | 13.95 | 0.9934 |
| 5 | ![LOD 5 basic](report/figures/lod/neural_evolutionary_skeleton_lod_mimic_lod5.png)<br>3631.75 ms render · 815.67 s compress · ~1.63 GFLOP est. | ![LOD 5 difference](report/figures/algorithms/neural_evolutionary_skeleton_lod_mimic_diff.png)<br>3631.75 ms render · 815.67 s compress · ~1.63 GFLOP est. | ![LOD 5 glass](report/figures/algorithms/neural_evolutionary_skeleton_lod_mimic_glass.png)<br>13858.14 ms render · 815.67 s compress · ~3.93 GFLOP est. | 0.001323 | 0.007760 | 10.08 | 0.9983 |

## Totals

- **24 algorithms** compared on the same `rabbit.obj` mesh and GPU validation pipeline
- **94 exported LOD levels** included above
- **96 result images** (24 basic renders + 24 glass 8+8 renders + 24 signed difference maps + 24 auto-LOD maps) + **282 per-LOD variant images** (94 basic renders + 94 difference maps + 94 glass 8+8 renders) = **378 individual gallery images** also embedded in the unified paper appendix
- **48 continuous LOD interpolation MP4 animations** (24 Basic material + 24 Glass 8+8; 10176.7 KB total) under `web/media/animations/`; multi-LOD clips are seamless ping-pong loops (L0→Ln→L0, 1 s field-blend transitions), single-LOD clips are static 1 s loops

## Cost model notes

- **Render time:** finest-LOD basic ray-march times are measured GPU hardware timestamps from `assets/algorithms/comparison.json` (640×480, camera distance 2.2, primary rays, best of three 5-frame batches). Glass 8+8 render times are measured with material=glass, reflectionSteps=8, refractionSteps=8, photosphere sky and effort 2 on the same protocol, except `neural_evolutionary_skeleton_lod_mimic`: its ~13.86 s full 640×480 glass frame exceeds the RADV ~10 s per-submission watchdog, so its glass image/timing (best of three deterministic two-band renders, 13858.14/13864.52/13868.20 ms summed band timestamps, counters combined) and LOD-4 glass variant use exact horizontal GPU bands (`--tile-bands 2`, C++ off-axis frustum projection). Finest-LOD difference maps reuse the finest ray-march pass; non-finest per-LOD difference maps and glass 8+8 passes are measured in `assets/algorithms/lod_variant_metrics.json` on the same GPU-timestamp protocol. Auto-LOD map times use measured 640×480 values where available (`neural_lod_mimic`, `neural_lod_mimic_normal`, `neural_lod_mimic_lipschitz`, `neural_lod_mimic_lipschitz_interp`, `neural_evolutionary_lod_mimic`, `neural_evolutionary_mixed_lod_mimic`, `neural_evolutionary_skeleton_lod_mimic`, and the six single-LOD maps) and otherwise scale the measured 480×360 auto-LOD time to 640×480 by pixel count. Manual-LOD basic times are measured for all eight neural FLDD type-14 variants and otherwise estimated by scaling the measured finest-LOD time by the modelled LOD workload ratio; single-LOD images and finest levels report measured values. Neural FLDD type-14 renders enforce extended primary/secondary convergence budgets (1024 primary steps, up to 256 secondary steps) so conservative analytical bounds reach complete surfaces. Basic/neutral renders are strictly opaque (transmission 0, no sky show-through or distance fade); glass 8+8 uses dielectric transmission 1.0, Fresnel/Snell entry-exit refraction, Beer–Lambert absorption and TIR within the loop and secondary-step caps.
- **Compression time:** measured wall-clock time to build each compressed `.sdfc` asset (reference preprocessing, compression/fitting and validation) from `assets/algorithms/comparison.json`; shared by all images and LOD levels of that algorithm.
- **Estimated FLOPs:** 307,200 pixels × modelled operations per pixel: `avgSteps + 4×hitRate + hitRate×fallbackHitFrac` field evaluations per pixel weighted by per-codec shader operation counts (dense/cache trilinear lookup, sparse wavelet levels, expression graph, measured octree traversal/model/residual counts, BC4 direct decode). These are relative operation-count estimates, not hardware performance counters. Generated by `scripts/generate_image_metrics.py` into `assets/algorithms/image_metrics.json`.
