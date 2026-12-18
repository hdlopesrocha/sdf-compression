# Algorithm Comparison Report — SDF Compression Methods

Generated automatically on `rabbit.obj` (preset `balanced`, validation samples 12000). All measurements are from this GPU.

## Setup

- GPU: `AMD Radeon Graphics (RADV REMBRANDT)`
- Source mesh: `rabbit.obj` (35952 vertices, 69674 triangles, 2352.0 KB OBJ file)
- No-compression SDF reference: dense 128^3 FP32 grid = 8192.0 KB (stored trilinearly as algorithm `none`)
- Algorithms compared: 10 (including the uncompressed `none` baseline)
- Rendering benchmark: 640x480, camera distance 2.2, primary rays only (sampling effort 1), finest LOD; auto-LOD column uses 480x360, target 1.0 px.

## 1. Compression and storage comparison

| Algorithm | Description | Core payload (KB) | Ratio vs uncompressed grid | Ratio vs OBJ | On-disk file (KB) | Stored field (KB) | Runtime field (KB) | Runtime GPU asset buffers (MB) | Compress time (s) | LODs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | Uncompressed dense FP32 SDF grid (trilinear interpolation) — no-compression baseline | 8193.1 | 1.00x | 0.29x | 8570.5 | 8192.1 | 8192.1 | 8.00 | 1.21 | 1 |
| `uniform16` | Dense FP16 uniform SDF grid with trilinear interpolation | 4097.1 | 2.00x | 0.57x | 4474.5 | 4096.1 | 4096.1 | 4.00 | 1.23 | 1 |
| `deflate16` | Dense FP16 grid entropy-coded with zlib/deflate on disk and inflated into a GPU grid at load time | 3182.5 | 2.57x | 0.74x | 3559.9 | 3181.5 | 4096.1 | 4.00 | 1.40 | 1 |
| `narrowband` | Sparse narrow-band level set: 8^3-cell bricks around the zero isosurface stored as FP16 + brick sign bits | 2337.1 | 3.51x | 1.01x | 2714.6 | 2336.1 | 2336.1 | 2.28 | 1.13 | 1 |
| `wavelet` | Sparse 3D Haar/Walsh-Hadamard wavelet transform with 26-neighbour detail-cell dilation: per-level presence bitsets + popcount prefix ranks + per-level int8 quantized coefficients; progressive reconstruction LODs | 1911.1 | 4.29x | 1.23x | 2290.2 | 1910.1 | 1910.1 | 1.87 | 1.32 | 5 |
| `recursive` | Recursive parent-predicted hierarchical SDF: per-region compact local polynomial/spectral/classification approximations, children store quantized corrections relative to parent, smooth hierarchical blending, certified conservative classification and explicit empirical/certified error bounds | 3573.2 | 2.29x | 0.66x | 3954.0 | 1235.6 | 1235.6 | 3.66 | 5.46 | 5 |
| `self_optimizing` | Self-optimizing hierarchical SDF: automatic per-region mathematical function discovery (analytic primitives, composed analytical functions, linear/quadratic, local spectral, wavelet/trilinear cells, parent-predicted residuals), rate-distortion/Pareto selection, bounded global hierarchy optimization, shared/symmetry reuse, certified vs empirical bounds and GPU compact type-tagged evaluation | 4070.8 | 2.01x | 0.58x | 4451.9 | 1691.5 | 1691.5 | 4.14 | 13.79 | 5 |
| `symbol` | JPEG-inspired learned SDF symbol dictionary: automatically discovers reusable normalized local SDF patterns (reconstructed 4^3 blocks and sparse 3D cosine coefficients), encodes octree regions as symbol references with signed-axis-permutation rotations/reflections, offsets, amplitude scaling and optional progressive residual layers, with local block/polynomial fallbacks and global dictionary pruning/merging/reassignment | 650.9 | 12.58x | 3.61x | 1031.2 | 350.0 | 435.1 | 0.74 | 4.93 | 5 |
| `analytical` | Procedural analytical SDF: shared primitive dictionary + postfix CSG expression graph, no residual storage | 2.5 | 3294.82x | 945.96x | 381.4 | 0.0 | 0.0 | 0.00 | 1.32 | 1 |
| `hybrid` | Analytical primitive expression graph (LOD 0) + adaptive octree with progressive shared-vertex trilinear residuals (higher LODs) | 6753.2 | 1.21x | 0.35x | 7134.1 | 0.0 | 0.0 | 6.94 | 1.90 | 5 |

Notes: *core payload* is the compressed representation proper (field payload, expression/octree/residuals plus a 1 KB header allowance; optional validation samples/reference grid excluded). *Stored field* is the algorithm payload on disk/in the `.sdfc` field chunk; for `deflate16` it is the zlib-compressed size while *runtime field* is the inflated FP16 grid uploaded to the GPU. On-disk file size additionally includes validation samples (375.0 KB for 12000 samples) and metadata.

## 2. Accuracy comparison (finest LOD, GPU validation against source mesh)

| Algorithm | Volume SDF RMS | Volume SDF max | Surface mean | Surface RMS | Surface max | Normal mean (deg) | Grad dev | IoU | Components ref/comp | Thin recall | Thresholds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `none` | 0.000000 | 0.000000 | 0.000180 | 0.000300 | 0.004590 | 4.47 | 0.018 | 1.0000 | 2/2 | 1.000 | SATISFIED |
| `uniform16` | 0.000056 | 0.000244 | 0.000180 | 0.000300 | 0.004590 | 4.47 | 0.018 | 1.0000 | 2/2 | 1.000 | SATISFIED |
| `deflate16` | 0.000056 | 0.000244 | 0.000180 | 0.000300 | 0.004590 | 4.47 | 0.018 | 1.0000 | 2/2 | 1.000 | SATISFIED |
| `narrowband` | 0.020101 | 0.132252 | 0.000180 | 0.000300 | 0.004590 | 4.47 | 0.018 | 1.0000 | 2/2 | 1.000 | SATISFIED |
| `wavelet` | 0.002284 | 0.010825 | 0.000823 | 0.001057 | 0.006452 | 5.35 | 0.031 | 0.9907 | 2/2 | 0.991 | SATISFIED |
| `recursive` | 0.000967 | 0.006457 | 0.000899 | 0.001164 | 0.006015 | 10.75 | 0.093 | 0.9887 | 2/3 | 0.988 | SATISFIED |
| `self_optimizing` | 0.000813 | 0.017286 | 0.000667 | 0.000922 | 0.006015 | 8.69 | 0.064 | 0.9930 | 2/2 | 0.992 | SATISFIED |
| `symbol` | 0.001218 | 0.017733 | 0.001145 | 0.001540 | 0.008353 | 9.87 | 0.081 | 0.9870 | 2/2 | 0.982 | SATISFIED |
| `analytical` | 0.034996 | 0.173055 | 0.022759 | 0.028704 | 0.123166 | 42.60 | 0.036 | 0.6900 | 2/5 | 0.705 | UNSATISFIED |
| `hybrid` | 0.014711 | 0.108672 | 0.000908 | 0.001511 | 0.013071 | 9.13 | 0.063 | 0.9898 | 2/2 | 0.989 | SATISFIED |

- `none` threshold report: geometry: surface max=0.00459 (limit 0.02500), rms=0.00030, sdf rms=0.00000 | normal: mean=4.47 deg (limit 35.00), max=173.15 deg | topology: components ref=2 comp=2, IoU=1.0000, thinRecall=1.0000 | conservative bound: surface max x1.15=0.00528 (target 0.00400 -> met), volume max=0.00000 | measured thresholds SATISFIED
- `uniform16` threshold report: geometry: surface max=0.00459 (limit 0.02500), rms=0.00030, sdf rms=0.00006 | normal: mean=4.47 deg (limit 35.00), max=173.15 deg | topology: components ref=2 comp=2, IoU=1.0000, thinRecall=1.0000 | conservative bound: surface max x1.15=0.00528 (target 0.00400 -> met), volume max=0.00024 | measured thresholds SATISFIED
- `deflate16` threshold report: geometry: surface max=0.00459 (limit 0.02500), rms=0.00030, sdf rms=0.00006 | normal: mean=4.47 deg (limit 35.00), max=173.15 deg | topology: components ref=2 comp=2, IoU=1.0000, thinRecall=1.0000 | conservative bound: surface max x1.15=0.00528 (target 0.00400 -> met), volume max=0.00024 | measured thresholds SATISFIED
- `narrowband` threshold report: geometry: surface max=0.00459 (limit 0.02500), rms=0.00030, sdf rms=0.02010 | normal: mean=4.47 deg (limit 35.00), max=173.15 deg | topology: components ref=2 comp=2, IoU=1.0000, thinRecall=1.0000 | conservative bound: surface max x1.15=0.00528 (target 0.00400 -> met), volume max=0.13225 | measured thresholds SATISFIED
- `wavelet` threshold report: geometry: surface max=0.00645 (limit 0.02500), rms=0.00106, sdf rms=0.00228 | normal: mean=5.35 deg (limit 35.00), max=169.62 deg | topology: components ref=2 comp=2, IoU=0.9907, thinRecall=0.9908 | conservative bound: surface max x1.15=0.00742 (target 0.00400 -> NOT met), volume max=0.01082 | measured thresholds SATISFIED | conservative refinement target NOT MET
- `recursive` threshold report: geometry: surface max=0.00602 (limit 0.02500), rms=0.00116, sdf rms=0.00097 | normal: mean=10.75 deg (limit 35.00), max=169.24 deg | topology: components ref=2 comp=3, IoU=0.9887, thinRecall=0.9880 | topology component count differs (ref=2 comp=3); certified leaf bounds (Lipschitz+covering, leaves 13528 near/11988 far, classified=18928): near-surface max=0.09127 (target 0.00400 -> NOT met), far-field max=0.09984 | empirical leaf max near=0.00495 far=0.00410 | measured thresholds SATISFIED | conservative refinement target NOT MET
- `self_optimizing` threshold report: geometry: surface max=0.00602 (limit 0.02500), rms=0.00092, sdf rms=0.00081 | normal: mean=8.69 deg (limit 35.00), max=168.80 deg | topology: components ref=2 comp=2, IoU=0.9930, thinRecall=0.9920 | certified leaf bounds (Lipschitz+covering / empirical-root classified separately, leaves 13630 near/12341 far, classified=21211): near-surface max=0.09044 (target 0.00400 -> NOT met), far-field max=0.09984 | empirical leaf max near=0.01042 far=0.00943 | measured thresholds SATISFIED | conservative refinement target NOT MET
- `symbol` threshold report: geometry: surface max=0.00835 (limit 0.02500), rms=0.00154, sdf rms=0.00122 | normal: mean=9.87 deg (limit 35.00), max=168.02 deg | topology: components ref=2 comp=2, IoU=0.9870, thinRecall=0.9824 | certified leaf bounds (Lipschitz+covering certified (symbol dictionary), leaves 1731 near/1546 far, classified=2167): near-surface max=0.25643 (target 0.00400 -> NOT met), far-field max=0.20966 | empirical leaf max near=0.00400 far=0.00399 | measured thresholds SATISFIED | conservative refinement target NOT MET
- `analytical` threshold report: geometry: surface max=0.12317 (limit 0.02500), rms=0.02870, sdf rms=0.03500 | normal: mean=42.60 deg (limit 35.00), max=178.08 deg | topology: components ref=2 comp=5, IoU=0.6900, thinRecall=0.7045 | topology component count differs (ref=2 comp=5); conservative bound: surface max x1.15=0.14164 (target 0.00400 -> NOT met), volume max=0.17305 | UNSATISFIED: surface max displacement 0.12317 exceeds geometry threshold 0.02500; mean normal error 42.60 deg exceeds threshold 35.00 deg; | conservative refinement target NOT MET
- `hybrid` threshold report: geometry: surface max=0.01307 (limit 0.02500), rms=0.00151, sdf rms=0.01471 | normal: mean=9.13 deg (limit 35.00), max=166.15 deg | topology: components ref=2 comp=2, IoU=0.9898, thinRecall=0.9886 | conservative leaf bounds: near-surface max=0.02327 (14646 leaves, target 0.00400 -> NOT met), far-field max=0.14553 (38415 leaves) | measured thresholds SATISFIED | conservative refinement target NOT MET

## 3. Rendering performance (640x480, camera distance 2.2, primary rays only)

| Algorithm | Finest LOD hit rate | Avg march steps | Avg correction/model evaluations | Avg traversal steps | Fallback hit frac | Est. traffic (MB/frame) | Est. evaluator bandwidth (GB/s) | Ray time finest (ms) | Total GPU pass finest (ms) | Auto-LOD avg (480x360, 1 px) | Auto ray time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.27 | 2.65 | 8.83 | 8.86 | 0.00 | 5.97 |
| `uniform16` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.27 | 4.33 | 5.39 | 5.41 | 0.00 | 5.77 |
| `deflate16` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.27 | 3.18 | 7.34 | 7.37 | 0.00 | 3.57 |
| `narrowband` | 14.5% | 3.94 | 0.00 | 1.62 | 0.000 | 22.82 | 3.23 | 7.41 | 7.43 | 0.00 | 4.62 |
| `wavelet` | 14.6% | 3.77 | 0.00 | 1.59 | 0.000 | 22.34 | 0.59 | 39.59 | 39.60 | 4.00 | 22.57 |
| `recursive` | 14.5% | 4.52 | 14.18 | 16.15 | 0.000 | 407.34 | 5.17 | 82.68 | 82.87 | 3.24 | 39.39 |
| `self_optimizing` | 14.5% | 8.36 | 33.66 | 38.13 | 1.000 | 1032.70 | 9.59 | 112.87 | 113.04 | 3.25 | 111.35 |
| `symbol` | 14.2% | 17.18 | 15.70 | 61.20 | 1.000 | 1334.32 | 6.87 | 203.53 | 203.56 | 1.83 | 156.67 |
| `analytical` | 15.0% | 4.10 | 0.00 | 1.75 | 0.000 | 24.56 | 1.24 | 20.82 | 20.84 | 0.00 | 11.98 |
| `hybrid` | 14.5% | 3.80 | 8.74 | 10.29 | 0.000 | 226.69 | 13.34 | 17.82 | 18.19 | 3.09 | 11.47 |

*GPU times are hardware timestamp measurements averaged over 5-frame batches after warm-up, taking the best of three batches to suppress transient shared-machine load; run-to-run variation remains possible under sustained external load. Correction/model evaluations count active residual cells (hybrid) or active non-root recursive models; traversal steps count visited tree nodes per pixel. Traffic/bandwidth are estimates from decisions × runtime node/record sizes (caches ignored) and are reported to compare relative access volume, not as a hardware-counter measurement.*

## 4. Progressive LOD accuracy

| Algorithm | LOD | Surface RMS | Surface max | Normal mean (deg) | Grad dev | IoU | Thin recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | 0 | 0.000300 | 0.004590 | 4.47 | 0.018 | 1.0000 | 1.000 |
| `uniform16` | 0 | 0.000300 | 0.004590 | 4.47 | 0.018 | 1.0000 | 1.000 |
| `deflate16` | 0 | 0.000300 | 0.004590 | 4.47 | 0.018 | 1.0000 | 1.000 |
| `narrowband` | 0 | 0.000300 | 0.004590 | 4.47 | 0.018 | 1.0000 | 1.000 |
| `wavelet` | 0 | 0.045630 | 0.125656 | 84.26 | 1.790 | 0.6924 | 0.546 |
| `wavelet` | 1 | 0.020148 | 0.057681 | 78.36 | 1.527 | 0.8159 | 0.718 |
| `wavelet` | 2 | 0.008496 | 0.025702 | 67.76 | 1.128 | 0.9253 | 0.892 |
| `wavelet` | 3 | 0.003023 | 0.009479 | 42.10 | 0.654 | 0.9745 | 0.965 |
| `wavelet` | 4 | 0.001057 | 0.006452 | 5.35 | 0.031 | 0.9907 | 0.991 |
| `recursive` | 0 | 0.028704 | 0.123166 | 42.60 | 0.036 | 0.6900 | 0.705 |
| `recursive` | 1 | 0.019980 | 0.078947 | 34.67 | 0.179 | 0.8350 | 0.785 |
| `recursive` | 2 | 0.009395 | 0.037253 | 25.26 | 0.200 | 0.9217 | 0.894 |
| `recursive` | 3 | 0.001347 | 0.006691 | 11.19 | 0.098 | 0.9870 | 0.987 |
| `recursive` | 4 | 0.001164 | 0.006015 | 10.75 | 0.093 | 0.9887 | 0.988 |
| `self_optimizing` | 0 | 0.028704 | 0.123166 | 42.60 | 0.036 | 0.6900 | 0.705 |
| `self_optimizing` | 1 | 0.020471 | 0.081950 | 35.20 | 0.176 | 0.8284 | 0.781 |
| `self_optimizing` | 2 | 0.009644 | 0.040619 | 25.91 | 0.196 | 0.9203 | 0.894 |
| `self_optimizing` | 3 | 0.001253 | 0.007417 | 10.36 | 0.082 | 0.9891 | 0.987 |
| `self_optimizing` | 4 | 0.000922 | 0.006015 | 8.69 | 0.064 | 0.9930 | 0.992 |
| `symbol` | 0 | 0.009053 | 0.039097 | 18.90 | 0.127 | 0.9167 | 0.830 |
| `symbol` | 1 | 0.003701 | 0.020017 | 13.44 | 0.099 | 0.9685 | 0.952 |
| `symbol` | 2 | 0.001653 | 0.008353 | 10.12 | 0.085 | 0.9851 | 0.979 |
| `symbol` | 3 | 0.001540 | 0.008353 | 9.87 | 0.081 | 0.9870 | 0.982 |
| `symbol` | 4 | 0.001540 | 0.008353 | 9.87 | 0.081 | 0.9870 | 0.982 |
| `analytical` | 0 | 0.028704 | 0.123166 | 42.60 | 0.036 | 0.6900 | 0.705 |
| `hybrid` | 0 | 0.028704 | 0.123166 | 42.60 | 0.036 | 0.6900 | 0.705 |
| `hybrid` | 1 | 0.022375 | 0.092747 | 35.90 | 0.125 | 0.8026 | 0.724 |
| `hybrid` | 2 | 0.012158 | 0.062120 | 25.25 | 0.146 | 0.8990 | 0.850 |
| `hybrid` | 3 | 0.004824 | 0.028934 | 15.60 | 0.111 | 0.9654 | 0.957 |
| `hybrid` | 4 | 0.001511 | 0.013071 | 9.13 | 0.063 | 0.9898 | 0.989 |

## 4b. Error bounds and transition stability

| Algorithm | Bound kind | Near-surface bound | Far-field bound | Near-far leaves | Classified leaves | Transition safe | Notes |
|---|---|---:|---:|---:|---:|---|---|
| `none` | 1.15x measured surface max / volume max | 0.00528 | 0.00000 | 1/0 | 0 | single LOD | empirical leaf max 0.00459 near / 0.00000 far |
| `uniform16` | 1.15x measured surface max / volume max | 0.00528 | 0.00024 | 1/0 | 0 | single LOD | empirical leaf max 0.00459 near / 0.00024 far |
| `deflate16` | 1.15x measured surface max / volume max | 0.00528 | 0.00024 | 1/0 | 0 | single LOD | empirical leaf max 0.00459 near / 0.00024 far |
| `narrowband` | 1.15x measured surface max / volume max | 0.00528 | 0.13225 | 1/0 | 0 | single LOD | empirical leaf max 0.00459 near / 0.13225 far |
| `wavelet` | 1.15x measured surface max / volume max | 0.00742 | 0.01082 | 1/0 | 0 | yes | empirical leaf max 0.00645 near / 0.01082 far |
| `recursive` | Lipschitz+covering certified leaf bound | 0.09127 | 0.09984 | 13528/11988 | 18928 | yes | empirical leaf max 0.00495 near / 0.00410 far |
| `self_optimizing` | Lipschitz+covering certified / empirical-root (self-optimizing) | 0.09044 | 0.09984 | 13630/12341 | 21211 | yes | empirical leaf max 0.01042 near / 0.00943 far |
| `symbol` | Lipschitz+covering certified (symbol dictionary) | 0.25643 | 0.20966 | 1731/1546 | 2167 | yes | empirical leaf max 0.00400 near / 0.00399 far |
| `analytical` | 1.15x measured surface max / volume max | 0.14164 | 0.17305 | 1/0 | 0 | single LOD | empirical leaf max 0.12317 near / 0.17305 far |
| `hybrid` | sampled leaf empirical max | 0.02327 | 0.14553 | 14646/38415 | 0 | yes | empirical leaf max 0.02327 near / 0.14553 far |

## 4c. Auto-LOD sensitivity across resolution, distance and target error

| Algorithm | Resolution | Distance | Target px | Avg selected LOD | Hit rate | Avg steps | Ray time (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `none` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 8.25 |
| `none` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 3.01 |
| `none` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 18.51 |
| `none` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 8.37 |
| `uniform16` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 8.66 |
| `uniform16` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 4.17 |
| `uniform16` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 16.66 |
| `uniform16` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 8.61 |
| `deflate16` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 6.58 |
| `deflate16` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 4.19 |
| `deflate16` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 18.76 |
| `deflate16` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 8.74 |
| `narrowband` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 6.0 | 9.18 |
| `narrowband` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.8 | 4.90 |
| `narrowband` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 6.0 | 22.09 |
| `narrowband` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.8 | 11.86 |
| `wavelet` | 480x360 | 1.8 | 1.0 | 4.00 | 22.0% | 5.8 | 38.40 |
| `wavelet` | 480x360 | 3.2 | 2.5 | 3.00 | 6.9% | 1.6 | 18.58 |
| `wavelet` | 800x600 | 1.8 | 1.0 | 4.00 | 22.0% | 5.8 | 107.72 |
| `wavelet` | 800x600 | 3.2 | 2.5 | 4.00 | 6.8% | 1.7 | 54.34 |
| `recursive` | 480x360 | 1.8 | 1.0 | 3.48 | 22.0% | 6.9 | 46.62 |
| `recursive` | 480x360 | 3.2 | 2.5 | 2.70 | 6.8% | 2.1 | 17.53 |
| `recursive` | 800x600 | 1.8 | 1.0 | 3.82 | 22.0% | 6.9 | 94.23 |
| `recursive` | 800x600 | 3.2 | 2.5 | 2.90 | 6.8% | 2.1 | 37.14 |
| `self_optimizing` | 480x360 | 1.8 | 1.0 | 3.49 | 21.9% | 12.8 | 149.05 |
| `self_optimizing` | 480x360 | 3.2 | 2.5 | 2.71 | 6.7% | 4.7 | 77.38 |
| `self_optimizing` | 800x600 | 1.8 | 1.0 | 3.69 | 21.9% | 12.8 | 311.68 |
| `self_optimizing` | 800x600 | 3.2 | 2.5 | 2.89 | 6.8% | 4.4 | 171.28 |
| `symbol` | 480x360 | 1.8 | 1.0 | 2.15 | 21.3% | 26.5 | 187.62 |
| `symbol` | 480x360 | 3.2 | 2.5 | 1.00 | 6.2% | 9.5 | 86.41 |
| `symbol` | 800x600 | 1.8 | 1.0 | 2.81 | 21.4% | 26.2 | 388.32 |
| `symbol` | 800x600 | 3.2 | 2.5 | 1.16 | 6.3% | 9.4 | 184.78 |
| `analytical` | 480x360 | 1.8 | 1.0 | 0.00 | 22.5% | 6.3 | 19.65 |
| `analytical` | 480x360 | 3.2 | 2.5 | 0.00 | 7.1% | 1.9 | 18.21 |
| `analytical` | 800x600 | 1.8 | 1.0 | 0.00 | 22.5% | 6.3 | 47.77 |
| `analytical` | 800x600 | 3.2 | 2.5 | 0.00 | 7.1% | 1.9 | 26.07 |
| `hybrid` | 480x360 | 1.8 | 1.0 | 3.24 | 21.9% | 5.8 | 23.68 |
| `hybrid` | 480x360 | 3.2 | 2.5 | 1.75 | 6.7% | 1.7 | 10.66 |
| `hybrid` | 800x600 | 1.8 | 1.0 | 3.56 | 21.9% | 5.8 | 53.78 |
| `hybrid` | 800x600 | 3.2 | 2.5 | 2.36 | 6.8% | 1.7 | 26.56 |

## 5. Observations

- `none` is the uncompressed dense FP32 SDF grid (trilinear interpolation). It defines the accuracy baseline and costs 8192.1 KB of field storage (ratio 1.00x vs itself).
- `analytical` is a purely procedural primitive expression graph (a few KB) with no residual data; it is very small but fails the geometry/normal thresholds on the complex bunny mesh, demonstrating the need for residual/correction data.
- `uniform16` halves the dense grid to FP16 with negligible accuracy change; `deflate16` adds entropy coding of the FP16 grid (smaller stored file, but the GPU still needs the inflated dense grid at runtime).
- `narrowband` stores only 8^3-cell bricks intersecting the surface band as FP16 plus brick sign bits; surface metrics remain at the dense-grid baseline while far-field volume error (volume SDF RMS) reflects the band clamping.
- `wavelet` is a sparse 3D Haar/Walsh-Hadamard wavelet representation with per-level int8 quantized details and bitset/prefix-rank indexing. It supports progressive LOD reconstruction and achieves a compact, accurate surface; its per-sample cost is higher than dense trilinear lookup because of the multi-level sparse traversal.
- `hybrid` is the analytical primitive base plus adaptive octree shared-vertex trilinear residuals; it provides the richest LOD hierarchy (5 LODs on the balanced preset) and the most accurate normals.
- `self_optimizing` automatically discovers per-region models among analytical primitives, composed analytical functions, linear/quadratic polynomials, local cosine spectral, wavelet/trilinear cells and parent-predicted residuals: 272238 logical coefficients (544816 B unique pool), 29681 descriptors, 153291 candidate evaluations, 133013 Pareto-frontier evaluations, shared nodes=0 (saved 0 B), symmetry/repetition reuse transformed nodes=0, decisions leaf=25971 subdiv=3710 globalCompare=49 globalSubdiv=0 depth-limited=43 budget-limited=0, global status=bounded_dp, fit 7.982s, optimize 4.043s, spectral prediction MAE=0.000222 (30073 spectral candidates); models const=138 linear=840 quad=19440 spectral=3219 wavelet=6011 primitive=26 composed=6 expr=1; certified-bound nodes=29680, empirical-only=1.
- `symbol` learns a shared dictionary of normalized local SDF patterns from the reference field (reconstructed 4^3 blocks and sparse 3D cosine symbols) and encodes regions via dictionary references, signed-axis-permutation rotations/reflections, local offsets/amplitude, optional progressive cosine residuals and local block/polynomial fallbacks: 52 entries (block=30 cosine=22, 6.1 KB headers+coeffs), 3745 node descriptors, 600 patches, 41647 candidate matches, nodes block=1255 cosine=136 residual=1391 fallbackBlock=1200 fallbackPoly=1154, residual layers L1/L2/L3=4/187/1200, decisions leaf=3277 subdiv=468 depthLim=0 budgetLim=0, certified=3745 empirical=0 classified=2167, pruned=12 merged=0 split=16 reassigned=15, entropy 2.22 bits/node, status=bounded_greedy, fit 15.843s optimize 0.034s; 16-bit quantized, blend 0.040, stored field 350.0 KB vs runtime 435.1 KB (zlib-compressed disk payload inflated once at load).
- `recursive` stores per-region compact models selected among constant/linear/quadratic/windowed-spectral/analytical-root candidates in a parent-predicted octree: 156757 coefficients (324.2 KB coefficient words), 29161 node descriptors, classified leaves=18928, budget-limited=0, 16-bit quantized, smooth blend delta 0.040; memory is dominated by octree metadata (2391202 bytes) and descriptors/coefficients (1265216 bytes). Its certified Lipschitz+covering bounds are conservative and reported separately from empirical errors.
- Visual renders and reference-vs-compressed difference maps for each algorithm are in `docs/report/figures/algorithms` (`<name>_render.png`, `<name>_diff.png`, and `<name>_lodmap.png` for multi-LOD representations).

