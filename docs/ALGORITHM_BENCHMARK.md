# Algorithm Comparison Report — SDF Compression Methods

Generated automatically on `rabbit.obj` (preset `balanced`, validation samples 12000). All measurements are from this GPU.

## Setup

- GPU: `AMD Radeon Graphics (RADV REMBRANDT)`
- Source mesh: `rabbit.obj` (35952 vertices, 69674 triangles, 2352.0 KB OBJ file)
- No-compression SDF reference: dense 128^3 FP32 grid = 8192.0 KB (stored trilinearly as algorithm `none`)
- Algorithms compared: 7 (including the uncompressed `none` baseline)
- Rendering benchmark: 640x480, camera distance 2.2, primary rays only (sampling effort 1), finest LOD; auto-LOD column uses 480x360, target 1.0 px.

## 1. Compression and storage comparison

| Algorithm | Description | Core payload (KB) | Ratio vs uncompressed grid | Ratio vs OBJ | On-disk file (KB) | Stored field (KB) | Runtime field (KB) | Runtime GPU asset buffers (MB) | Compress time (s) | LODs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | Uncompressed dense FP32 SDF grid (trilinear interpolation) — no-compression baseline | 8193.1 | 1.00x | 0.29x | 8570.1 | 8192.1 | 8192.1 | 8.00 | 0.73 | 1 |
| `uniform16` | Dense FP16 uniform SDF grid with trilinear interpolation | 4097.1 | 2.00x | 0.57x | 4474.1 | 4096.1 | 4096.1 | 4.00 | 0.68 | 1 |
| `deflate16` | Dense FP16 grid entropy-coded with zlib/deflate on disk and inflated into a GPU grid at load time | 3182.5 | 2.57x | 0.74x | 3559.5 | 3181.5 | 4096.1 | 4.00 | 1.06 | 1 |
| `narrowband` | Sparse narrow-band level set: 8^3-cell bricks around the zero isosurface stored as FP16 + brick sign bits | 2337.1 | 3.51x | 1.01x | 2714.2 | 2336.1 | 2336.1 | 2.28 | 0.77 | 1 |
| `wavelet` | Sparse 3D Haar/Walsh-Hadamard wavelet transform with 26-neighbour detail-cell dilation: per-level presence bitsets + popcount prefix ranks + per-level int8 quantized coefficients; progressive reconstruction LODs | 1911.1 | 4.29x | 1.23x | 2289.8 | 1910.1 | 1910.1 | 1.87 | 0.86 | 5 |
| `analytical` | Procedural analytical SDF: shared primitive dictionary + postfix CSG expression graph, no residual storage | 2.5 | 3294.82x | 945.96x | 381.0 | 0.0 | 0.0 | 0.00 | 0.69 | 1 |
| `hybrid` | Analytical primitive expression graph (LOD 0) + adaptive octree with progressive shared-vertex trilinear residuals (higher LODs) | 6753.2 | 1.21x | 0.35x | 7133.8 | 0.0 | 0.0 | 6.94 | 0.88 | 5 |

Notes: *core payload* is the compressed representation proper (field payload, expression/octree/residuals plus a 1 KB header allowance; optional validation samples/reference grid excluded). *Stored field* is the algorithm payload on disk/in the `.sdfc` field chunk; for `deflate16` it is the zlib-compressed size while *runtime field* is the inflated FP16 grid uploaded to the GPU. On-disk file size additionally includes validation samples (375.0 KB for 12000 samples) and metadata.

## 2. Accuracy comparison (finest LOD, GPU validation against source mesh)

| Algorithm | Volume SDF RMS | Volume SDF max | Surface mean | Surface RMS | Surface max | Normal mean (deg) | Grad dev | IoU | Components ref/comp | Thin recall | Thresholds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `none` | 0.000000 | 0.000000 | 0.000180 | 0.000300 | 0.004590 | 4.47 | 0.018 | 1.0000 | 2/2 | 1.000 | SATISFIED |
| `uniform16` | 0.000056 | 0.000244 | 0.000180 | 0.000300 | 0.004590 | 4.47 | 0.018 | 1.0000 | 2/2 | 1.000 | SATISFIED |
| `deflate16` | 0.000056 | 0.000244 | 0.000180 | 0.000300 | 0.004590 | 4.47 | 0.018 | 1.0000 | 2/2 | 1.000 | SATISFIED |
| `narrowband` | 0.020101 | 0.132252 | 0.000180 | 0.000300 | 0.004590 | 4.47 | 0.018 | 1.0000 | 2/2 | 1.000 | SATISFIED |
| `wavelet` | 0.002284 | 0.010825 | 0.000823 | 0.001057 | 0.006452 | 5.35 | 0.031 | 0.9907 | 2/2 | 0.991 | SATISFIED |
| `analytical` | 0.034996 | 0.173055 | 0.022759 | 0.028704 | 0.123166 | 42.60 | 0.036 | 0.6900 | 2/5 | 0.705 | UNSATISFIED |
| `hybrid` | 0.014711 | 0.108672 | 0.000908 | 0.001511 | 0.013071 | 9.13 | 0.063 | 0.9898 | 2/2 | 0.989 | SATISFIED |

- `none` threshold report: geometry: surface max=0.00459 (limit 0.02500), rms=0.00030, sdf rms=0.00000 | normal: mean=4.47 deg (limit 35.00), max=173.15 deg | topology: components ref=2 comp=2, IoU=1.0000, thinRecall=1.0000 | conservative bound: surface max x1.15=0.00528 (target 0.00400 -> met), volume max=0.00000 | measured thresholds SATISFIED
- `uniform16` threshold report: geometry: surface max=0.00459 (limit 0.02500), rms=0.00030, sdf rms=0.00006 | normal: mean=4.47 deg (limit 35.00), max=173.15 deg | topology: components ref=2 comp=2, IoU=1.0000, thinRecall=1.0000 | conservative bound: surface max x1.15=0.00528 (target 0.00400 -> met), volume max=0.00024 | measured thresholds SATISFIED
- `deflate16` threshold report: geometry: surface max=0.00459 (limit 0.02500), rms=0.00030, sdf rms=0.00006 | normal: mean=4.47 deg (limit 35.00), max=173.15 deg | topology: components ref=2 comp=2, IoU=1.0000, thinRecall=1.0000 | conservative bound: surface max x1.15=0.00528 (target 0.00400 -> met), volume max=0.00024 | measured thresholds SATISFIED
- `narrowband` threshold report: geometry: surface max=0.00459 (limit 0.02500), rms=0.00030, sdf rms=0.02010 | normal: mean=4.47 deg (limit 35.00), max=173.15 deg | topology: components ref=2 comp=2, IoU=1.0000, thinRecall=1.0000 | conservative bound: surface max x1.15=0.00528 (target 0.00400 -> met), volume max=0.13225 | measured thresholds SATISFIED
- `wavelet` threshold report: geometry: surface max=0.00645 (limit 0.02500), rms=0.00106, sdf rms=0.00228 | normal: mean=5.35 deg (limit 35.00), max=169.62 deg | topology: components ref=2 comp=2, IoU=0.9907, thinRecall=0.9908 | conservative bound: surface max x1.15=0.00742 (target 0.00400 -> NOT met), volume max=0.01082 | measured thresholds SATISFIED | conservative refinement target NOT MET
- `analytical` threshold report: geometry: surface max=0.12317 (limit 0.02500), rms=0.02870, sdf rms=0.03500 | normal: mean=42.60 deg (limit 35.00), max=178.08 deg | topology: components ref=2 comp=5, IoU=0.6900, thinRecall=0.7045 | topology component count differs (ref=2 comp=5); conservative bound: surface max x1.15=0.14164 (target 0.00400 -> NOT met), volume max=0.17305 | UNSATISFIED: surface max displacement 0.12317 exceeds geometry threshold 0.02500; mean normal error 42.60 deg exceeds threshold 35.00 deg; | conservative refinement target NOT MET
- `hybrid` threshold report: geometry: surface max=0.01307 (limit 0.02500), rms=0.00151, sdf rms=0.01471 | normal: mean=9.13 deg (limit 35.00), max=166.15 deg | topology: components ref=2 comp=2, IoU=0.9898, thinRecall=0.9886 | conservative leaf bounds: near-surface max=0.02327 (14646 leaves, target 0.00400 -> NOT met), far-field max=0.14553 (38415 leaves) | measured thresholds SATISFIED | conservative refinement target NOT MET

## 3. Rendering performance (640x480, camera distance 2.2, primary rays only)

| Algorithm | Finest LOD hit rate | Avg steps | Avg residual accesses | Ray time finest (ms) | Total GPU pass finest (ms) | Auto-LOD avg (480x360, 1 px) | Auto ray time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | 14.5% | 3.77 | 0.00 | 0.52 | 0.53 | 0.00 | 0.61 |
| `uniform16` | 14.5% | 3.77 | 0.00 | 0.62 | 0.63 | 0.00 | 0.27 |
| `deflate16` | 14.5% | 3.77 | 0.00 | 0.33 | 0.33 | 0.00 | 0.41 |
| `narrowband` | 14.5% | 3.94 | 0.00 | 0.51 | 0.52 | 0.00 | 0.30 |
| `wavelet` | 14.6% | 3.77 | 0.00 | 6.96 | 6.97 | 4.00 | 4.86 |
| `analytical` | 15.0% | 4.10 | 0.00 | 2.13 | 2.13 | 0.00 | 1.39 |
| `hybrid` | 14.5% | 3.80 | 8.74 | 2.52 | 2.74 | 3.09 | 1.79 |

*(GPU times are hardware timestamp measurements averaged over 5-frame batches after warm-up, taking the best of three batches to suppress transient shared-machine load; run-to-run variation remains possible under sustained external load.)*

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
| `analytical` | 0 | 0.028704 | 0.123166 | 42.60 | 0.036 | 0.6900 | 0.705 |
| `hybrid` | 0 | 0.028704 | 0.123166 | 42.60 | 0.036 | 0.6900 | 0.705 |
| `hybrid` | 1 | 0.022375 | 0.092747 | 35.90 | 0.125 | 0.8026 | 0.724 |
| `hybrid` | 2 | 0.012158 | 0.062120 | 25.25 | 0.146 | 0.8990 | 0.850 |
| `hybrid` | 3 | 0.004824 | 0.028934 | 15.60 | 0.111 | 0.9654 | 0.957 |
| `hybrid` | 4 | 0.001511 | 0.013071 | 9.13 | 0.063 | 0.9898 | 0.989 |

## 5. Observations

- `none` is the uncompressed dense FP32 SDF grid (trilinear interpolation). It defines the accuracy baseline and costs 8192.1 KB of field storage (ratio 1.00x vs itself).
- `analytical` is a purely procedural primitive expression graph (a few KB) with no residual data; it is very small but fails the geometry/normal thresholds on the complex bunny mesh, demonstrating the need for residual/correction data.
- `uniform16` halves the dense grid to FP16 with negligible accuracy change; `deflate16` adds entropy coding of the FP16 grid (smaller stored file, but the GPU still needs the inflated dense grid at runtime).
- `narrowband` stores only 8^3-cell bricks intersecting the surface band as FP16 plus brick sign bits; surface metrics remain at the dense-grid baseline while far-field volume error (volume SDF RMS) reflects the band clamping.
- `wavelet` is a sparse 3D Haar/Walsh-Hadamard wavelet representation with per-level int8 quantized details and bitset/prefix-rank indexing. It supports progressive LOD reconstruction and achieves a compact, accurate surface; its per-sample cost is higher than dense trilinear lookup because of the multi-level sparse traversal.
- `hybrid` is the analytical primitive base plus adaptive octree shared-vertex trilinear residuals; it provides the richest LOD hierarchy (5 LODs on the balanced preset) and the most accurate normals.
- Visual renders and reference-vs-compressed difference maps for each algorithm are in `docs/report/figures/algorithms` (`<name>_render.png`, `<name>_diff.png`, and `<name>_lodmap.png` for multi-LOD representations).

