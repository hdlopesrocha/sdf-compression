# Algorithm Comparison Report — SDF Compression Methods

Generated automatically on `rabbit.obj` (preset `balanced`, validation samples 12000). All measurements are from this GPU.

## Setup

- GPU: `AMD Radeon Graphics (RADV REMBRANDT)`
- Source mesh: `rabbit.obj` (35952 vertices, 69674 triangles, 2352.0 KB OBJ file)
- No-compression SDF reference: dense 128^3 FP32 grid = 8192.0 KB (stored trilinearly as algorithm `none`)
- Algorithms compared: 8 (including the uncompressed `none` baseline)
- Rendering benchmark: 640x480, camera distance 2.2, primary rays only (sampling effort 1), finest LOD; auto-LOD column uses 480x360, target 1.0 px.

## 1. Compression and storage comparison

| Algorithm | Description | Core payload (KB) | Ratio vs uncompressed grid | Ratio vs OBJ | On-disk file (KB) | Stored field (KB) | Runtime field (KB) | Runtime GPU asset buffers (MB) | Compress time (s) | LODs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | Uncompressed dense FP32 SDF grid (trilinear interpolation) — no-compression baseline | 8193.1 | 1.00x | 0.29x | 8570.1 | 8192.1 | 8192.1 | 8.00 | 0.92 | 1 |
| `uniform16` | Dense FP16 uniform SDF grid with trilinear interpolation | 4097.1 | 2.00x | 0.57x | 4474.1 | 4096.1 | 4096.1 | 4.00 | 0.81 | 1 |
| `deflate16` | Dense FP16 grid entropy-coded with zlib/deflate on disk and inflated into a GPU grid at load time | 3182.5 | 2.57x | 0.74x | 3559.6 | 3181.5 | 4096.1 | 4.00 | 1.12 | 1 |
| `narrowband` | Sparse narrow-band level set: 8^3-cell bricks around the zero isosurface stored as FP16 + brick sign bits | 2337.1 | 3.51x | 1.01x | 2714.3 | 2336.1 | 2336.1 | 2.28 | 0.94 | 1 |
| `wavelet` | Sparse 3D Haar/Walsh-Hadamard wavelet transform with 26-neighbour detail-cell dilation: per-level presence bitsets + popcount prefix ranks + per-level int8 quantized coefficients; progressive reconstruction LODs | 1911.1 | 4.29x | 1.23x | 2289.8 | 1910.1 | 1910.1 | 1.87 | 1.06 | 5 |
| `recursive` | Recursive parent-predicted hierarchical SDF: per-region compact local polynomial/spectral/classification approximations, children store quantized corrections relative to parent, smooth hierarchical blending, certified conservative classification and explicit empirical/certified error bounds | 3573.2 | 2.29x | 0.66x | 3953.7 | 1235.6 | 1235.6 | 3.66 | 7.29 | 5 |
| `analytical` | Procedural analytical SDF: shared primitive dictionary + postfix CSG expression graph, no residual storage | 2.5 | 3294.82x | 945.96x | 381.1 | 0.0 | 0.0 | 0.00 | 1.56 | 1 |
| `hybrid` | Analytical primitive expression graph (LOD 0) + adaptive octree with progressive shared-vertex trilinear residuals (higher LODs) | 6753.2 | 1.21x | 0.35x | 7133.8 | 0.0 | 0.0 | 6.94 | 1.98 | 5 |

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
| `analytical` | 0.034996 | 0.173055 | 0.022759 | 0.028704 | 0.123166 | 42.60 | 0.036 | 0.6900 | 2/5 | 0.705 | UNSATISFIED |
| `hybrid` | 0.014711 | 0.108672 | 0.000908 | 0.001511 | 0.013071 | 9.13 | 0.063 | 0.9898 | 2/2 | 0.989 | SATISFIED |

- `none` threshold report: geometry: surface max=0.00459 (limit 0.02500), rms=0.00030, sdf rms=0.00000 | normal: mean=4.47 deg (limit 35.00), max=173.15 deg | topology: components ref=2 comp=2, IoU=1.0000, thinRecall=1.0000 | conservative bound: surface max x1.15=0.00528 (target 0.00400 -> met), volume max=0.00000 | measured thresholds SATISFIED
- `uniform16` threshold report: geometry: surface max=0.00459 (limit 0.02500), rms=0.00030, sdf rms=0.00006 | normal: mean=4.47 deg (limit 35.00), max=173.15 deg | topology: components ref=2 comp=2, IoU=1.0000, thinRecall=1.0000 | conservative bound: surface max x1.15=0.00528 (target 0.00400 -> met), volume max=0.00024 | measured thresholds SATISFIED
- `deflate16` threshold report: geometry: surface max=0.00459 (limit 0.02500), rms=0.00030, sdf rms=0.00006 | normal: mean=4.47 deg (limit 35.00), max=173.15 deg | topology: components ref=2 comp=2, IoU=1.0000, thinRecall=1.0000 | conservative bound: surface max x1.15=0.00528 (target 0.00400 -> met), volume max=0.00024 | measured thresholds SATISFIED
- `narrowband` threshold report: geometry: surface max=0.00459 (limit 0.02500), rms=0.00030, sdf rms=0.02010 | normal: mean=4.47 deg (limit 35.00), max=173.15 deg | topology: components ref=2 comp=2, IoU=1.0000, thinRecall=1.0000 | conservative bound: surface max x1.15=0.00528 (target 0.00400 -> met), volume max=0.13225 | measured thresholds SATISFIED
- `wavelet` threshold report: geometry: surface max=0.00645 (limit 0.02500), rms=0.00106, sdf rms=0.00228 | normal: mean=5.35 deg (limit 35.00), max=169.62 deg | topology: components ref=2 comp=2, IoU=0.9907, thinRecall=0.9908 | conservative bound: surface max x1.15=0.00742 (target 0.00400 -> NOT met), volume max=0.01082 | measured thresholds SATISFIED | conservative refinement target NOT MET
- `recursive` threshold report: geometry: surface max=0.00602 (limit 0.02500), rms=0.00116, sdf rms=0.00097 | normal: mean=10.75 deg (limit 35.00), max=169.24 deg | topology: components ref=2 comp=3, IoU=0.9887, thinRecall=0.9880 | topology component count differs (ref=2 comp=3); certified leaf bounds (Lipschitz+covering, leaves 13528 near/11988 far, classified=18928): near-surface max=0.09127 (target 0.00400 -> NOT met), far-field max=0.09984 | empirical leaf max near=0.00495 far=0.00410 | measured thresholds SATISFIED | conservative refinement target NOT MET
- `analytical` threshold report: geometry: surface max=0.12317 (limit 0.02500), rms=0.02870, sdf rms=0.03500 | normal: mean=42.60 deg (limit 35.00), max=178.08 deg | topology: components ref=2 comp=5, IoU=0.6900, thinRecall=0.7045 | topology component count differs (ref=2 comp=5); conservative bound: surface max x1.15=0.14164 (target 0.00400 -> NOT met), volume max=0.17305 | UNSATISFIED: surface max displacement 0.12317 exceeds geometry threshold 0.02500; mean normal error 42.60 deg exceeds threshold 35.00 deg; | conservative refinement target NOT MET
- `hybrid` threshold report: geometry: surface max=0.01307 (limit 0.02500), rms=0.00151, sdf rms=0.01471 | normal: mean=9.13 deg (limit 35.00), max=166.15 deg | topology: components ref=2 comp=2, IoU=0.9898, thinRecall=0.9886 | conservative leaf bounds: near-surface max=0.02327 (14646 leaves, target 0.00400 -> NOT met), far-field max=0.14553 (38415 leaves) | measured thresholds SATISFIED | conservative refinement target NOT MET

## 3. Rendering performance (640x480, camera distance 2.2, primary rays only)

| Algorithm | Finest LOD hit rate | Avg march steps | Avg correction/model evaluations | Avg traversal steps | Fallback hit frac | Est. traffic (MB/frame) | Est. evaluator bandwidth (GB/s) | Ray time finest (ms) | Total GPU pass finest (ms) | Auto-LOD avg (480x360, 1 px) | Auto ray time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.27 | 11.06 | 2.11 | 2.13 | 0.00 | 1.42 |
| `uniform16` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.27 | 11.14 | 2.10 | 2.11 | 0.00 | 1.43 |
| `deflate16` | 14.5% | 3.77 | 0.00 | 1.58 | 0.000 | 22.27 | 11.35 | 2.06 | 2.07 | 0.00 | 1.64 |
| `narrowband` | 14.5% | 3.94 | 0.00 | 1.62 | 0.000 | 22.82 | 7.17 | 3.34 | 3.36 | 0.00 | 1.31 |
| `wavelet` | 14.6% | 3.77 | 0.00 | 1.59 | 0.000 | 22.34 | 0.95 | 24.77 | 24.78 | 4.00 | 16.42 |
| `recursive` | 14.5% | 4.52 | 14.18 | 16.15 | 0.000 | 407.34 | 8.09 | 52.78 | 52.97 | 3.24 | 37.33 |
| `analytical` | 15.0% | 4.10 | 0.00 | 1.75 | 0.000 | 24.56 | 2.16 | 11.94 | 11.95 | 0.00 | 7.25 |
| `hybrid` | 14.5% | 3.80 | 8.74 | 10.29 | 0.000 | 226.69 | 17.44 | 13.63 | 14.00 | 3.09 | 9.11 |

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
| `analytical` | 1.15x measured surface max / volume max | 0.14164 | 0.17305 | 1/0 | 0 | single LOD | empirical leaf max 0.12317 near / 0.17305 far |
| `hybrid` | sampled leaf empirical max | 0.02327 | 0.14553 | 14646/38415 | 0 | yes | empirical leaf max 0.02327 near / 0.14553 far |

## 4c. Auto-LOD sensitivity across resolution, distance and target error

| Algorithm | Resolution | Distance | Target px | Avg selected LOD | Hit rate | Avg steps | Ray time (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `none` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 4.26 |
| `none` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 1.02 |
| `none` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 4.43 |
| `none` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 1.85 |
| `uniform16` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 3.85 |
| `uniform16` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 2.67 |
| `uniform16` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 4.88 |
| `uniform16` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 3.96 |
| `deflate16` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 3.85 |
| `deflate16` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 2.67 |
| `deflate16` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 5.8 | 4.95 |
| `deflate16` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.7 | 2.69 |
| `narrowband` | 480x360 | 1.8 | 1.0 | 0.00 | 22.0% | 6.0 | 6.52 |
| `narrowband` | 480x360 | 3.2 | 2.5 | 0.00 | 6.8% | 1.8 | 1.11 |
| `narrowband` | 800x600 | 1.8 | 1.0 | 0.00 | 22.0% | 6.0 | 6.08 |
| `narrowband` | 800x600 | 3.2 | 2.5 | 0.00 | 6.8% | 1.8 | 2.49 |
| `wavelet` | 480x360 | 1.8 | 1.0 | 4.00 | 22.0% | 5.8 | 26.22 |
| `wavelet` | 480x360 | 3.2 | 2.5 | 3.00 | 6.9% | 1.6 | 8.93 |
| `wavelet` | 800x600 | 1.8 | 1.0 | 4.00 | 22.0% | 5.8 | 63.45 |
| `wavelet` | 800x600 | 3.2 | 2.5 | 4.00 | 6.8% | 1.7 | 30.16 |
| `recursive` | 480x360 | 1.8 | 1.0 | 3.48 | 22.0% | 6.9 | 55.62 |
| `recursive` | 480x360 | 3.2 | 2.5 | 2.70 | 6.8% | 2.1 | 24.75 |
| `recursive` | 800x600 | 1.8 | 1.0 | 3.82 | 22.0% | 6.9 | 121.58 |
| `recursive` | 800x600 | 3.2 | 2.5 | 2.90 | 6.8% | 2.1 | 70.87 |
| `analytical` | 480x360 | 1.8 | 1.0 | 0.00 | 22.5% | 6.3 | 10.14 |
| `analytical` | 480x360 | 3.2 | 2.5 | 0.00 | 7.1% | 1.9 | 10.61 |
| `analytical` | 800x600 | 1.8 | 1.0 | 0.00 | 22.5% | 6.3 | 30.48 |
| `analytical` | 800x600 | 3.2 | 2.5 | 0.00 | 7.1% | 1.9 | 18.41 |
| `hybrid` | 480x360 | 1.8 | 1.0 | 3.24 | 21.9% | 5.8 | 22.84 |
| `hybrid` | 480x360 | 3.2 | 2.5 | 1.75 | 6.7% | 1.7 | 23.05 |
| `hybrid` | 800x600 | 1.8 | 1.0 | 3.56 | 21.9% | 5.8 | 48.77 |
| `hybrid` | 800x600 | 3.2 | 2.5 | 2.36 | 6.8% | 1.7 | 32.30 |

## 5. Observations

- `none` is the uncompressed dense FP32 SDF grid (trilinear interpolation). It defines the accuracy baseline and costs 8192.1 KB of field storage (ratio 1.00x vs itself).
- `analytical` is a purely procedural primitive expression graph (a few KB) with no residual data; it is very small but fails the geometry/normal thresholds on the complex bunny mesh, demonstrating the need for residual/correction data.
- `uniform16` halves the dense grid to FP16 with negligible accuracy change; `deflate16` adds entropy coding of the FP16 grid (smaller stored file, but the GPU still needs the inflated dense grid at runtime).
- `narrowband` stores only 8^3-cell bricks intersecting the surface band as FP16 plus brick sign bits; surface metrics remain at the dense-grid baseline while far-field volume error (volume SDF RMS) reflects the band clamping.
- `wavelet` is a sparse 3D Haar/Walsh-Hadamard wavelet representation with per-level int8 quantized details and bitset/prefix-rank indexing. It supports progressive LOD reconstruction and achieves a compact, accurate surface; its per-sample cost is higher than dense trilinear lookup because of the multi-level sparse traversal.
- `hybrid` is the analytical primitive base plus adaptive octree shared-vertex trilinear residuals; it provides the richest LOD hierarchy (5 LODs on the balanced preset) and the most accurate normals.
- `recursive` stores per-region compact models selected among constant/linear/quadratic/windowed-spectral/analytical-root candidates in a parent-predicted octree: 156757 coefficients (324.2 KB coefficient words), 29161 node descriptors, classified leaves=18928, budget-limited=0, 16-bit quantized, smooth blend delta 0.040; memory is dominated by octree metadata (2391202 bytes) and descriptors/coefficients (1265216 bytes). Its certified Lipschitz+covering bounds are conservative and reported separately from empirical errors.
- Visual renders and reference-vs-compressed difference maps for each algorithm are in `docs/report/figures/algorithms` (`<name>_render.png`, `<name>_diff.png`, and `<name>_lodmap.png` for multi-LOD representations).

