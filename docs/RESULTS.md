# SDF Compression — Complete Results: All Algorithms and All LODs

This page is the direct visual results index for the benchmark: it contains the comparison table for all 17 algorithms, every algorithm's render, signed difference map and auto-LOD map, and **all 52 exported LOD screenshots** for all algorithms with their measured metrics.

- **Single consolidated PDF report:** [`report/technical_report.pdf`](report/technical_report.pdf) (155 pages, compact 4.2 MB; includes all specialist reports and the full 97-image gallery)
- **Full benchmark tables:** [`ALGORITHM_BENCHMARK.md`](ALGORITHM_BENCHMARK.md) · source [`../assets/algorithms/comparison.json`](../assets/algorithms/comparison.json)
- **Live showcase:** <https://hdlopesrocha.github.io/sdf-compression/>

## Comparison of all 17 algorithms (finest LOD)

| Algorithm | Description | Core KB | × vs grid | Surface RMS | Surface max | Normal° | IoU | LODs | Thresholds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `none` | No compression — dense FP32 grid | 8193.1 | 1.00× | 0.000300 | 0.004590 | 4.47 | 1.0000 | 1 | SATISFIED |
| `uniform16` | Dense FP16 grid | 4097.1 | 2.00× | 0.000300 | 0.004590 | 4.47 | 1.0000 | 1 | SATISFIED |
| `deflate16` | Deflate-compressed FP16 grid | 3182.5 | 2.57× | 0.000300 | 0.004590 | 4.47 | 1.0000 | 1 | SATISFIED |
| `narrowband` | Sparse narrow-band bricks | 2337.1 | 3.51× | 0.000300 | 0.004590 | 4.47 | 1.0000 | 1 | SATISFIED |
| `wavelet` | Sparse Haar / Walsh–Hadamard wavelets | 1911.1 | 4.29× | 0.001057 | 0.006452 | 5.35 | 0.9907 | 5 | SATISFIED |
| `recursive` | Recursive parent-predicted octree | 3573.2 | 2.29× | 0.001164 | 0.006015 | 10.75 | 0.9887 | 5 | SATISFIED |
| `self_optimizing` | Self-optimizing function discovery | 4070.8 | 2.01× | 0.000922 | 0.006015 | 8.69 | 0.9930 | 5 | SATISFIED |
| `symbol` | Learned symbol dictionary | 650.9 | 12.58× | 0.001540 | 0.008353 | 9.87 | 0.9870 | 5 | SATISFIED |
| `analytical` | Analytical CSG expression graph | 2.5 | 3294.82× | 0.028705 | 0.123166 | 42.60 | 0.6900 | 1 | UNSATISFIED |
| `hybrid` | Analytical base + adaptive trilinear residuals | 6753.2 | 1.21× | 0.001511 | 0.013071 | 9.13 | 0.9898 | 5 | SATISFIED |
| `predictive` | Predictive block vector coding | 3256.6 | 2.52× | 0.000300 | 0.004590 | 4.47 | 0.9999 | 2 | SATISFIED |
| `block_transform` | Block transform (DCT / Haar / lifting) | 505.4 | 16.21× | 0.000526 | 0.005066 | 6.08 | 0.9964 | 3 | SATISFIED |
| `gpu_texture` | Direct BC4 texture | 1025.1 | 7.99× | 0.000740 | 0.004749 | 9.27 | 0.9942 | 1 | SATISFIED |
| `lifting_wavelet` | CDF lifting wavelets | 584.2 | 14.02× | 0.000670 | 0.005465 | 6.78 | 0.9955 | 3 | SATISFIED |
| `tensor_train` | Tensor-train low-rank blocks | 579.7 | 14.13× | 0.000430 | 0.005133 | 5.44 | 0.9984 | 2 | SATISFIED |
| `adaptive` | Adaptive multi-codec hierarchy | 1239.0 | 6.61× | 0.001116 | 0.005866 | 7.56 | 0.9898 | 5 | SATISFIED |
| `neural_evolutionary` | Neural-evolutionary analytical hierarchy | 471.6 | 17.37× | 0.001121 | 0.009030 | 9.45 | 0.9910 | 6 | SATISFIED |

## Every algorithm: results and all LOD screenshots

### `none` — No compression — dense FP32 grid

Core payload **8193.1 KB** (1.00× vs grid) · surface RMS **0.000300** · surface max **0.004590** · normal mean **4.47°** · IoU **1.0000** · **1 exported LOD**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/none_render.png) | ![difference](report/figures/algorithms/none_diff.png) | — |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/none_lod0.png) | 0.000300 | 0.004590 | 4.47 | 1.0000 |

### `uniform16` — Dense FP16 grid

Core payload **4097.1 KB** (2.00× vs grid) · surface RMS **0.000300** · surface max **0.004590** · normal mean **4.47°** · IoU **1.0000** · **1 exported LOD**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/uniform16_render.png) | ![difference](report/figures/algorithms/uniform16_diff.png) | — |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/uniform16_lod0.png) | 0.000300 | 0.004590 | 4.47 | 1.0000 |

### `deflate16` — Deflate-compressed FP16 grid

Core payload **3182.5 KB** (2.57× vs grid) · surface RMS **0.000300** · surface max **0.004590** · normal mean **4.47°** · IoU **1.0000** · **1 exported LOD**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/deflate16_render.png) | ![difference](report/figures/algorithms/deflate16_diff.png) | — |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/deflate16_lod0.png) | 0.000300 | 0.004590 | 4.47 | 1.0000 |

### `narrowband` — Sparse narrow-band bricks

Core payload **2337.1 KB** (3.51× vs grid) · surface RMS **0.000300** · surface max **0.004590** · normal mean **4.47°** · IoU **1.0000** · **1 exported LOD**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/narrowband_render.png) | ![difference](report/figures/algorithms/narrowband_diff.png) | — |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/narrowband_lod0.png) | 0.000300 | 0.004590 | 4.47 | 1.0000 |

### `wavelet` — Sparse Haar / Walsh–Hadamard wavelets

Core payload **1911.1 KB** (4.29× vs grid) · surface RMS **0.001057** · surface max **0.006452** · normal mean **5.35°** · IoU **0.9907** · **5 exported LODs**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/wavelet_render.png) | ![difference](report/figures/algorithms/wavelet_diff.png) | ![LOD map](report/figures/algorithms/wavelet_lodmap.png) |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/wavelet_lod0.png) | 0.045630 | 0.125656 | 84.26 | 0.6925 |
| 1 | ![LOD 1](report/figures/lod/wavelet_lod1.png) | 0.020148 | 0.057681 | 78.36 | 0.8159 |
| 2 | ![LOD 2](report/figures/lod/wavelet_lod2.png) | 0.008496 | 0.025702 | 67.76 | 0.9253 |
| 3 | ![LOD 3](report/figures/lod/wavelet_lod3.png) | 0.003024 | 0.009479 | 42.10 | 0.9745 |
| 4 | ![LOD 4](report/figures/lod/wavelet_lod4.png) | 0.001057 | 0.006452 | 5.35 | 0.9907 |

### `recursive` — Recursive parent-predicted octree

Core payload **3573.2 KB** (2.29× vs grid) · surface RMS **0.001164** · surface max **0.006015** · normal mean **10.75°** · IoU **0.9887** · **5 exported LODs**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/recursive_render.png) | ![difference](report/figures/algorithms/recursive_diff.png) | ![LOD map](report/figures/algorithms/recursive_lodmap.png) |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/recursive_lod0.png) | 0.028705 | 0.123166 | 42.60 | 0.6900 |
| 1 | ![LOD 1](report/figures/lod/recursive_lod1.png) | 0.019980 | 0.078948 | 34.67 | 0.8350 |
| 2 | ![LOD 2](report/figures/lod/recursive_lod2.png) | 0.009395 | 0.037253 | 25.26 | 0.9217 |
| 3 | ![LOD 3](report/figures/lod/recursive_lod3.png) | 0.001347 | 0.006691 | 11.19 | 0.9870 |
| 4 | ![LOD 4](report/figures/lod/recursive_lod4.png) | 0.001164 | 0.006015 | 10.75 | 0.9887 |

### `self_optimizing` — Self-optimizing function discovery

Core payload **4070.8 KB** (2.01× vs grid) · surface RMS **0.000922** · surface max **0.006015** · normal mean **8.69°** · IoU **0.9930** · **5 exported LODs**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/self_optimizing_render.png) | ![difference](report/figures/algorithms/self_optimizing_diff.png) | ![LOD map](report/figures/algorithms/self_optimizing_lodmap.png) |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/self_optimizing_lod0.png) | 0.028705 | 0.123166 | 42.60 | 0.6900 |
| 1 | ![LOD 1](report/figures/lod/self_optimizing_lod1.png) | 0.020470 | 0.081950 | 35.20 | 0.8284 |
| 2 | ![LOD 2](report/figures/lod/self_optimizing_lod2.png) | 0.009644 | 0.040619 | 25.91 | 0.9203 |
| 3 | ![LOD 3](report/figures/lod/self_optimizing_lod3.png) | 0.001253 | 0.007417 | 10.36 | 0.9891 |
| 4 | ![LOD 4](report/figures/lod/self_optimizing_lod4.png) | 0.000922 | 0.006015 | 8.69 | 0.9930 |

### `symbol` — Learned symbol dictionary

Core payload **650.9 KB** (12.58× vs grid) · surface RMS **0.001540** · surface max **0.008353** · normal mean **9.87°** · IoU **0.9870** · **5 exported LODs**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/symbol_render.png) | ![difference](report/figures/algorithms/symbol_diff.png) | ![LOD map](report/figures/algorithms/symbol_lodmap.png) |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/symbol_lod0.png) | 0.009053 | 0.039097 | 18.90 | 0.9167 |
| 1 | ![LOD 1](report/figures/lod/symbol_lod1.png) | 0.003701 | 0.020017 | 13.44 | 0.9685 |
| 2 | ![LOD 2](report/figures/lod/symbol_lod2.png) | 0.001653 | 0.008353 | 10.12 | 0.9851 |
| 3 | ![LOD 3](report/figures/lod/symbol_lod3.png) | 0.001540 | 0.008353 | 9.87 | 0.9870 |
| 4 | ![LOD 4](report/figures/lod/symbol_lod4.png) | 0.001540 | 0.008353 | 9.87 | 0.9870 |

### `analytical` — Analytical CSG expression graph

Core payload **2.5 KB** (3294.82× vs grid) · surface RMS **0.028705** · surface max **0.123166** · normal mean **42.60°** · IoU **0.6900** · **1 exported LOD**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/analytical_render.png) | ![difference](report/figures/algorithms/analytical_diff.png) | — |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/analytical_lod0.png) | 0.028705 | 0.123166 | 42.60 | 0.6900 |

### `hybrid` — Analytical base + adaptive trilinear residuals

Core payload **6753.2 KB** (1.21× vs grid) · surface RMS **0.001511** · surface max **0.013071** · normal mean **9.13°** · IoU **0.9898** · **5 exported LODs**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/hybrid_render.png) | ![difference](report/figures/algorithms/hybrid_diff.png) | ![LOD map](report/figures/algorithms/hybrid_lodmap.png) |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/hybrid_lod0.png) | 0.028705 | 0.123166 | 42.60 | 0.6900 |
| 1 | ![LOD 1](report/figures/lod/hybrid_lod1.png) | 0.022375 | 0.092747 | 35.90 | 0.8026 |
| 2 | ![LOD 2](report/figures/lod/hybrid_lod2.png) | 0.012158 | 0.062120 | 25.25 | 0.8990 |
| 3 | ![LOD 3](report/figures/lod/hybrid_lod3.png) | 0.004824 | 0.028934 | 15.60 | 0.9654 |
| 4 | ![LOD 4](report/figures/lod/hybrid_lod4.png) | 0.001511 | 0.013071 | 9.13 | 0.9898 |

### `predictive` — Predictive block vector coding

Core payload **3256.6 KB** (2.52× vs grid) · surface RMS **0.000300** · surface max **0.004590** · normal mean **4.47°** · IoU **0.9999** · **2 exported LODs**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/predictive_render.png) | ![difference](report/figures/algorithms/predictive_diff.png) | ![LOD map](report/figures/algorithms/predictive_lodmap.png) |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/predictive_lod0.png) | 0.000681 | 0.007760 | 6.18 | 0.9973 |
| 1 | ![LOD 1](report/figures/lod/predictive_lod1.png) | 0.000300 | 0.004590 | 4.47 | 0.9999 |

### `block_transform` — Block transform (DCT / Haar / lifting)

Core payload **505.4 KB** (16.21× vs grid) · surface RMS **0.000526** · surface max **0.005066** · normal mean **6.08°** · IoU **0.9964** · **3 exported LODs**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/block_transform_render.png) | ![difference](report/figures/algorithms/block_transform_diff.png) | ![LOD map](report/figures/algorithms/block_transform_lodmap.png) |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/block_transform_lod0.png) | 0.001764 | 0.014185 | 11.91 | 0.9851 |
| 1 | ![LOD 1](report/figures/lod/block_transform_lod1.png) | 0.000661 | 0.005341 | 6.70 | 0.9956 |
| 2 | ![LOD 2](report/figures/lod/block_transform_lod2.png) | 0.000526 | 0.005066 | 6.08 | 0.9964 |

### `gpu_texture` — Direct BC4 texture

Core payload **1025.1 KB** (7.99× vs grid) · surface RMS **0.000740** · surface max **0.004749** · normal mean **9.27°** · IoU **0.9942** · **1 exported LOD**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/gpu_texture_render.png) | ![difference](report/figures/algorithms/gpu_texture_diff.png) | — |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/gpu_texture_lod0.png) | 0.000740 | 0.004749 | 9.27 | 0.9942 |

### `lifting_wavelet` — CDF lifting wavelets

Core payload **584.2 KB** (14.02× vs grid) · surface RMS **0.000670** · surface max **0.005465** · normal mean **6.78°** · IoU **0.9955** · **3 exported LODs**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/lifting_wavelet_render.png) | ![difference](report/figures/algorithms/lifting_wavelet_diff.png) | ![LOD map](report/figures/algorithms/lifting_wavelet_lodmap.png) |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/lifting_wavelet_lod0.png) | 0.003090 | 0.022349 | 15.74 | 0.9733 |
| 1 | ![LOD 1](report/figures/lod/lifting_wavelet_lod1.png) | 0.000913 | 0.006649 | 7.80 | 0.9927 |
| 2 | ![LOD 2](report/figures/lod/lifting_wavelet_lod2.png) | 0.000670 | 0.005465 | 6.78 | 0.9955 |

### `tensor_train` — Tensor-train low-rank blocks

Core payload **579.7 KB** (14.13× vs grid) · surface RMS **0.000430** · surface max **0.005133** · normal mean **5.44°** · IoU **0.9984** · **2 exported LODs**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/tensor_train_render.png) | ![difference](report/figures/algorithms/tensor_train_diff.png) | ![LOD map](report/figures/algorithms/tensor_train_lodmap.png) |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/tensor_train_lod0.png) | 0.004590 | 0.026985 | 15.81 | 0.9661 |
| 1 | ![LOD 1](report/figures/lod/tensor_train_lod1.png) | 0.000430 | 0.005133 | 5.44 | 0.9984 |

### `adaptive` — Adaptive multi-codec hierarchy

Core payload **1239.0 KB** (6.61× vs grid) · surface RMS **0.001116** · surface max **0.005866** · normal mean **7.56°** · IoU **0.9898** · **5 exported LODs**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/adaptive_render.png) | ![difference](report/figures/algorithms/adaptive_diff.png) | ![LOD map](report/figures/algorithms/adaptive_lodmap.png) |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/adaptive_lod0.png) | 0.031499 | 0.131336 | 42.39 | 0.6843 |
| 1 | ![LOD 1](report/figures/lod/adaptive_lod1.png) | 0.013576 | 0.052984 | 22.05 | 0.8752 |
| 2 | ![LOD 2](report/figures/lod/adaptive_lod2.png) | 0.004360 | 0.022191 | 13.48 | 0.9577 |
| 3 | ![LOD 3](report/figures/lod/adaptive_lod3.png) | 0.001564 | 0.009925 | 8.62 | 0.9823 |
| 4 | ![LOD 4](report/figures/lod/adaptive_lod4.png) | 0.001116 | 0.005866 | 7.56 | 0.9898 |

### `neural_evolutionary` — Neural-evolutionary analytical hierarchy

Core payload **471.6 KB** (17.37× vs grid) · surface RMS **0.001121** · surface max **0.009030** · normal mean **9.45°** · IoU **0.9910** · **6 exported LODs**.

| Finest-LOD render | Signed difference map | Auto-LOD map |
|---|---|---|
| ![render](report/figures/algorithms/neural_evolutionary_render.png) | ![difference](report/figures/algorithms/neural_evolutionary_diff.png) | ![LOD map](report/figures/algorithms/neural_evolutionary_lodmap.png) |

| LOD | Render | Surface RMS | Surface max | Normal° | IoU |
|---:|---|---:|---:|---:|---:|
| 0 | ![LOD 0](report/figures/lod/neural_evolutionary_lod0.png) | 0.103794 | 0.345392 | 58.41 | 0.3232 |
| 1 | ![LOD 1](report/figures/lod/neural_evolutionary_lod1.png) | 0.061179 | 0.345392 | 56.04 | 0.4311 |
| 2 | ![LOD 2](report/figures/lod/neural_evolutionary_lod2.png) | 0.010099 | 0.122124 | 34.37 | 0.8181 |
| 3 | ![LOD 3](report/figures/lod/neural_evolutionary_lod3.png) | 0.004349 | 0.071458 | 18.24 | 0.9546 |
| 4 | ![LOD 4](report/figures/lod/neural_evolutionary_lod4.png) | 0.001863 | 0.035653 | 11.40 | 0.9892 |
| 5 | ![LOD 5](report/figures/lod/neural_evolutionary_lod5.png) | 0.001121 | 0.009030 | 9.45 | 0.9910 |

## Totals

- **17 algorithms** compared on the same `rabbit.obj` mesh and GPU validation pipeline
- **52 exported LOD screenshots** included above
- **17 renders + 17 signed difference maps + 11 auto-LOD maps + 52 per-LOD renders = 97 individual images** also embedded in the consolidated report appendix
